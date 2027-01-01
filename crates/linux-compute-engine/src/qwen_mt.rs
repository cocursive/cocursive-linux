// /crates/linux-compute-engine/src/qwen_mt.rs
#![forbid(unsafe_code)]

use crate::fwht_split::{
    f16_bits_to_f32, f32_to_f16_bits, CompressedResidualPacket, DeterministicRng,
    FwhtErrorFeedbackCodec, QuantBits,
};
use linux_crypto_trust::blake3_pure::{blake3_hash_hex, constant_time_eq, Blake3Streamer};
use linux_hardware_guard::cgroups_ram::ResidentLease;
use linux_hardware_guard::os_affinity::{
    apply_unprivileged_nice_hint, pin_current_thread_to_cores,
};
use linux_hardware_guard::simd_kernels::{
    active_simd_backend_name, simd_dot_f32, simd_dot_i8_32,
};
use linux_hardware_guard::topology::compute_duty_cycle_sleep_ms;
use linux_hardware_guard::LinuxHardwareSupervisor;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const SHARD_EMBED_MAGIC: &[u8; 8] = b"AMESHEMB";
const SHARD_LAYER_MAGIC: &[u8; 8] = b"AMESHLYR";
const SHARD_LMHEAD_MAGIC: &[u8; 8] = b"AMESHLMH";
const MAX_DYNAMIC_MODEL_LAYERS: usize = 256;
const MAX_DYNAMIC_LMHEAD_PARTS: usize = 64;
const MAX_SHARD_VOCAB_SIZE: usize = 524_288;
const MAX_SHARD_HIDDEN_SIZE: usize = 16_384;
const MAX_SHARD_INTERMEDIATE_SIZE: usize = 65_536;
const MAX_TOKENIZER_JSON_BYTES: usize = 24 * 1024 * 1024;
const MAX_SINGLE_SHARD_FILE_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(GgmlType::F32),
            1 => Ok(GgmlType::F16),
            2 => Ok(GgmlType::Q4_0),
            6 => Ok(GgmlType::Q5_0),
            8 => Ok(GgmlType::Q8_0),
            12 => Ok(GgmlType::Q4K),
            14 => Ok(GgmlType::Q6K),
            other => Err(format!("unsupported ggml_type id {other}")),
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 => 1,
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => 32,
            GgmlType::Q4K | GgmlType::Q6K => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q5_0 => 22,
            GgmlType::Q8_0 => 34,
            GgmlType::Q4K => 144,
            GgmlType::Q6K => 210,
        }
    }

    pub fn row_bytes(self, ne0: usize) -> Result<usize, String> {
        let blk = self.block_elements();
        if ne0 == 0 || !ne0.is_multiple_of(blk) {
            return Err(format!("dimension {ne0} must be > 0 and divisible by block {blk}"));
        }
        (ne0 / blk)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| format!("row_bytes arithmetic overflow for dimension {ne0}"))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; 32],
}

impl Default for BlockQ8_0 {
    fn default() -> Self {
        Self { d: 0.0, qs: [0; 32] }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }
    }
}

pub fn quantize_slice_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    for (idx, chunk) in x.as_chunks::<32>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out[idx].d = d;
        for j in 0..32 {
            out[idx].qs[j] = (chunk[j] * id).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

pub fn quantize_slice_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    for (idx, chunk) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut max_val = 0.0f32;
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_val = v;
            }
        }
        let dst = &mut out[idx];
        if amax == 0.0 {
            *dst = BlockQ8K::default();
            continue;
        }
        let iscale = -127.0f32 / max_val;
        dst.d = 1.0 / iscale;
        for j in 0..256 {
            dst.qs[j] = (chunk[j] * iscale).round().clamp(-127.0, 127.0) as i8;
        }
        for b in 0..16 {
            let mut sum = 0i16;
            for k in 0..16 {
                sum += dst.qs[b * 16 + k] as i16;
            }
            dst.bsums[b] = sum;
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// SIMD-accelerated (`AVX2` / `ARM-NEON`) `Q4_K x Q8_K` dot product (bit-identical integer inner sum).
pub fn vec_dot_q4_k_q8_k(weight_row: &[u8], act_q8k: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk_bytes, x_blk) in weight_row.as_chunks::<144>().0.iter().zip(act_q8k.iter()) {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk_bytes[0], blk_bytes[1]])) * x_blk.d;
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk_bytes[2], blk_bytes[3]])) * x_blk.d;
        let scales = &blk_bytes[4..16];
        let qs = &blk_bytes[16..144];
        let x_chunks = x_blk.qs.as_chunks::<32>().0;
        let mut isum = 0i32;
        let mut msum = 0i32;

        for (chunk, q_chunk) in qs.as_chunks::<32>().0.iter().enumerate() {
            let sb0 = chunk * 2;
            let sb1 = sb0 + 1;
            let (sc0, m0) = get_scale_min_k4(sb0, scales);
            let (sc1, m1) = get_scale_min_k4(sb1, scales);
            let bsum0 = (x_blk.bsums[sb0 * 2] as i32) + (x_blk.bsums[sb0 * 2 + 1] as i32);
            let bsum1 = (x_blk.bsums[sb1 * 2] as i32) + (x_blk.bsums[sb1 * 2 + 1] as i32);
            msum += (m0 as i32) * bsum0 + (m1 as i32) * bsum1;

            let mut q_lo = [0i8; 32];
            let mut q_hi = [0i8; 32];
            for l in 0..32 {
                let qb = q_chunk[l];
                q_lo[l] = (qb & 0x0F) as i8;
                q_hi[l] = (qb >> 4) as i8;
            }
            let dot0 = simd_dot_i8_32(&q_lo, &x_chunks[sb0]);
            let dot1 = simd_dot_i8_32(&q_hi, &x_chunks[sb1]);
            isum += (sc0 as i32) * dot0 + (sc1 as i32) * dot1;
        }
        sumf += d * (isum as f32) - dmin * (msum as f32);
    }
    sumf
}

/// SIMD-accelerated (`AVX2` / `ARM-NEON`) `Q6_K x Q8_K` dot product.
pub fn vec_dot_q6_k_q8_k(weight_row: &[u8], act_q8k: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk_bytes, x_blk) in weight_row.as_chunks::<210>().0.iter().zip(act_q8k.iter()) {
        let ql = &blk_bytes[0..128];
        let qh = &blk_bytes[128..192];
        let sc = &blk_bytes[192..208];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk_bytes[208], blk_bytes[209]])) * x_blk.d;
        let x_chunks = x_blk.qs.as_chunks::<32>().0;
        let mut block_int = 0i32;

        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &sc[half * 8..(half + 1) * 8];
            let mut q1_arr = [0i8; 32];
            let mut q2_arr = [0i8; 32];
            let mut q3_arr = [0i8; 32];
            let mut q4_arr = [0i8; 32];

            for l in 0..32 {
                let h = qh_h[l];
                let ql0 = ql_h[l];
                let ql32 = ql_h[l + 32];
                q1_arr[l] = ((((ql0 & 0x0F) | ((h & 3) << 4)) as i32) - 32) as i8;
                q2_arr[l] = ((((ql32 & 0x0F) | (((h >> 2) & 3) << 4)) as i32) - 32) as i8;
                q3_arr[l] = ((((ql0 >> 4) | (((h >> 4) & 3) << 4)) as i32) - 32) as i8;
                q4_arr[l] = ((((ql32 >> 4) | (((h >> 6) & 3) << 4)) as i32) - 32) as i8;
            }

            // When both sub-16 scales in a 32-lane slice match, run one full 32-lane SIMD dot; otherwise split 16+16.
            let xc_base = half * 4;
            for (arr, off, sc_idx) in [
                (&q1_arr, 0usize, 0usize),
                (&q2_arr, 1, 2),
                (&q3_arr, 2, 4),
                (&q4_arr, 3, 6),
            ] {
                let s_lo = sc_h[sc_idx] as i8 as i32;
                let s_hi = sc_h[sc_idx + 1] as i8 as i32;
                let x32 = &x_chunks[xc_base + off];
                if s_lo == s_hi {
                    block_int += s_lo * simd_dot_i8_32(arr, x32);
                } else {
                    let mut lo32 = [0i8; 32];
                    let mut hi32 = [0i8; 32];
                    lo32[..16].copy_from_slice(&arr[..16]);
                    hi32[16..].copy_from_slice(&arr[16..]);
                    block_int += s_lo * simd_dot_i8_32(&lo32, x32)
                        + s_hi * simd_dot_i8_32(&hi32, x32);
                }
            }
        }
        sumf += d * (block_int as f32);
    }
    sumf
}

pub fn vec_dot_q4_0_q8_0(weight_row: &[u8], act_q8: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, x) in weight_row.as_chunks::<18>().0.iter().zip(act_q8.iter()) {
        let d_w = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let mut unpacked = [0i8; 32];
        for j in 0..16 {
            let b = qs[j];
            unpacked[j] = ((b & 0x0F) as i8) - 8;
            unpacked[j + 16] = ((b >> 4) as i8) - 8;
        }
        let sumi = simd_dot_i8_32(&unpacked, &x.qs);
        sumf += (d_w * x.d) * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_q5_0_q8_0(weight_row: &[u8], act_q8: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, x) in weight_row.as_chunks::<22>().0.iter().zip(act_q8.iter()) {
        let d_w = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let mut unpacked = [0i8; 32];
        for j in 0..16 {
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let b = qs[j];
            unpacked[j] = (((b & 0x0F) | xh_0) as i8) - 16;
            unpacked[j + 16] = (((b >> 4) | xh_1) as i8) - 16;
        }
        let sumi = simd_dot_i8_32(&unpacked, &x.qs);
        sumf += (d_w * x.d) * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_q8_0_q8_0(weight_row: &[u8], act_q8: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, x) in weight_row.as_chunks::<34>().0.iter().zip(act_q8.iter()) {
        let d_w = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut w_i8 = [0i8; 32];
        for j in 0..32 {
            w_i8[j] = blk[2 + j] as i8;
        }
        let sumi = simd_dot_i8_32(&w_i8, &x.qs);
        sumf += (d_w * x.d) * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_f16_f32(weight_row: &[u8], act_f32: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (pair, &x) in weight_row.as_chunks::<2>().0.iter().zip(act_f32.iter()) {
        acc += f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])) * x;
    }
    acc
}

pub fn vec_dot_f32_f32(weight_row: &[u8], act_f32: &[f32]) -> f32 {
    let quads = weight_row.as_chunks::<4>().0;
    let total = act_f32.len().min(quads.len());
    let mut acc = 0.0f32;
    let mut offset = 0usize;
    let mut w_chunk = [0.0f32; 64];
    while offset < total {
        let take = (total - offset).min(64);
        for (dst, q) in w_chunk[..take]
            .iter_mut()
            .zip(quads[offset..offset + take].iter())
        {
            *dst = f32::from_le_bytes([q[0], q[1], q[2], q[3]]);
        }
        acc += simd_dot_f32(&w_chunk[..take], &act_f32[offset..offset + take]);
        offset += take;
    }
    acc
}

pub fn dequantize_row(ggml_type: GgmlType, row_bytes: &[u8], out: &mut [f32]) {
    match ggml_type {
        GgmlType::F32 => {
            for (quad, dst) in row_bytes.as_chunks::<4>().0.iter().zip(out.iter_mut()) {
                *dst = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
            }
        }
        GgmlType::F16 => {
            for (pair, dst) in row_bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
                *dst = f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
            }
        }
        GgmlType::Q4_0 => {
            for (blk, dst) in row_bytes
                .as_chunks::<18>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    let b = blk[2 + j];
                    dst[j] = (((b & 0x0F) as i32) - 8) as f32 * d;
                    dst[j + 16] = (((b >> 4) as i32) - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (blk, dst) in row_bytes
                .as_chunks::<22>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for j in 0..16 {
                    let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
                    let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
                    let b = blk[6 + j];
                    dst[j] = ((((b & 0x0F) | xh_0) as i32) - 16) as f32 * d;
                    dst[j + 16] = ((((b >> 4) | xh_1) as i32) - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (blk, dst) in row_bytes
                .as_chunks::<34>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    dst[j] = (blk[2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4K => {
            for (blk, dst) in row_bytes
                .as_chunks::<144>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0)
            {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(chunk * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, scales);
                    let (d0, min0) = (d * (sc0 as f32), dmin * (m0 as f32));
                    let (d1, min1) = (d * (sc1 as f32), dmin * (m1 as f32));
                    let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
                    let base = chunk * 64;
                    for l in 0..32 {
                        dst[base + l] = d0 * ((q_slice[l] & 0x0F) as f32) - min0;
                        dst[base + 32 + l] = d1 * ((q_slice[l] >> 4) as f32) - min1;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for (blk, dst) in row_bytes
                .as_chunks::<210>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0)
            {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &sc[half * 8..(half + 1) * 8];
                    let dst_h = &mut dst[half * 128..(half + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let h = qh_h[l];
                        let q1 = (((ql_h[l] & 0x0F) | ((h & 3) << 4)) as i32) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0F) | (((h >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((h >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32) - 32;
                        dst_h[l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                        dst_h[l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                        dst_h[l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                        dst_h[l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TensorSliceDesc {
    pub ggml_type: GgmlType,
    pub in_dim: usize,
    pub out_dim: usize,
    pub row_stride: usize,
    pub offset: usize,
    pub len: usize,
}

impl TensorSliceDesc {
    #[inline]
    pub fn row_bytes<'a>(&self, blob: &'a [u8], row: usize) -> &'a [u8] {
        let start = self.offset + row * self.row_stride;
        &blob[start..start + self.row_stride]
    }
}

#[inline]
pub fn compute_single_row_dot(
    ggml_type: GgmlType,
    w_row: &[u8],
    x_f32: &[f32],
    q8: &[BlockQ8_0],
    q8k: &[BlockQ8K],
) -> f32 {
    match ggml_type {
        GgmlType::Q4_0 => vec_dot_q4_0_q8_0(w_row, q8),
        GgmlType::Q5_0 => vec_dot_q5_0_q8_0(w_row, q8),
        GgmlType::Q8_0 => vec_dot_q8_0_q8_0(w_row, q8),
        GgmlType::Q4K => vec_dot_q4_k_q8_k(w_row, q8k),
        GgmlType::Q6K => vec_dot_q6_k_q8_k(w_row, q8k),
        GgmlType::F16 => vec_dot_f16_f32(w_row, x_f32),
        GgmlType::F32 => vec_dot_f32_f32(w_row, x_f32),
    }
}

// ============================================================================
// PERSISTENT ZERO-THRASHING WORKER THREAD POOL (`#![forbid(unsafe_code)]`)
// ============================================================================

#[derive(Default)]
struct SharedInputBuffer {
    x_f32: Vec<f32>,
    q8: Vec<BlockQ8_0>,
    q8k: Vec<BlockQ8K>,
    in_dim: usize,
}

impl SharedInputBuffer {
    fn prepare(&mut self, ggml_type: GgmlType, x: &[f32]) {
        self.in_dim = x.len();
        if self.x_f32.len() < x.len() {
            self.x_f32.resize(x.len(), 0.0);
        }
        self.x_f32[..x.len()].copy_from_slice(x);

        match ggml_type {
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => {
                let nb = x.len() / 32;
                if self.q8.len() < nb {
                    self.q8.resize(nb, BlockQ8_0::default());
                }
                quantize_slice_q8_0(x, &mut self.q8[..nb]);
            }
            GgmlType::Q4K | GgmlType::Q6K => {
                let nb = x.len() / 256;
                if self.q8k.len() < nb {
                    self.q8k.resize(nb, BlockQ8K::default());
                }
                quantize_slice_q8_k(x, &mut self.q8k[..nb]);
            }
            GgmlType::F16 | GgmlType::F32 => {}
        }
    }

    #[inline]
    fn slices(&self) -> (&[f32], &[BlockQ8_0], &[BlockQ8K]) {
        let q8_len = (self.in_dim / 32).min(self.q8.len());
        let q8k_len = (self.in_dim / 256).min(self.q8k.len());
        (
            &self.x_f32[..self.in_dim.min(self.x_f32.len())],
            &self.q8[..q8_len],
            &self.q8k[..q8k_len],
        )
    }
}

#[derive(Clone)]
enum PoolTaskKind {
    Idle,
    Matvec {
        desc: TensorSliceDesc,
        blob: Arc<Vec<u8>>,
        bias: Option<Arc<Vec<f32>>>,
    },
    LmHeadArgmax {
        desc: TensorSliceDesc,
        blob: Arc<Vec<u8>>,
        vocab_start: usize,
    },
    LmHeadTopK {
        desc: TensorSliceDesc,
        blob: Arc<Vec<u8>>,
        vocab_start: usize,
        k: usize,
    },
}

#[inline]
fn push_topk_candidate(buf: &mut Vec<(u32, f32)>, cap: usize, id: u32, logit: f32) {
    if !logit.is_finite() || cap == 0 {
        return;
    }
    if buf.len() < cap {
        buf.push((id, logit));
        if buf.len() == cap {
            buf.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        return;
    }
    if logit <= buf[cap - 1].1 {
        return;
    }
    buf[cap - 1] = (id, logit);
    let mut i = cap - 1;
    while i > 0 && buf[i].1 > buf[i - 1].1 {
        buf.swap(i, i - 1);
        i -= 1;
    }
}

struct PoolState {
    generation: u64,
    completed_workers: usize,
    shutdown: bool,
    task: PoolTaskKind,
}

struct PoolShared {
    state: Mutex<PoolState>,
    start_cv: Condvar,
    done_cv: Condvar,
    input: RwLock<SharedInputBuffer>,
    worker_matvec_outs: Vec<Mutex<Vec<f32>>>,
    worker_argmax_outs: Vec<Mutex<(u32, f32)>>,
    worker_topk_outs: Vec<Mutex<Vec<(u32, f32)>>>,
    num_threads: usize,
    pin_cpus: Vec<usize>,
    nice_increment: i32,
}

/// Persistent worker pool spawning `N` pinned/niced Linux threads ONCE at initialization.
/// Eliminates the `124 x N` per-token `pthread_create` / `clone` kernel overhead completely.
pub struct PersistentWorkerPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl PersistentWorkerPool {
    pub fn new(num_threads: usize, pin_cpus: &[usize], nice_increment: i32) -> Self {
        let threads = num_threads.clamp(1, 128);
        if threads == 1 {
            // Single-thread fast path requires zero background threads!
            let shared = Arc::new(PoolShared {
                state: Mutex::new(PoolState {
                    generation: 0,
                    completed_workers: 0,
                    shutdown: false,
                    task: PoolTaskKind::Idle,
                }),
                start_cv: Condvar::new(),
                done_cv: Condvar::new(),
                input: RwLock::new(SharedInputBuffer::default()),
                worker_matvec_outs: Vec::new(),
                worker_argmax_outs: Vec::new(),
                worker_topk_outs: Vec::new(),
                num_threads: 1,
                pin_cpus: pin_cpus.to_vec(),
                nice_increment,
            });
            return Self {
                shared,
                handles: Vec::new(),
            };
        }

        let mut worker_matvec_outs = Vec::with_capacity(threads);
        let mut worker_argmax_outs = Vec::with_capacity(threads);
        let mut worker_topk_outs = Vec::with_capacity(threads);
        for _ in 0..threads {
            worker_matvec_outs.push(Mutex::new(Vec::with_capacity(4096)));
            worker_argmax_outs.push(Mutex::new((0u32, f32::NEG_INFINITY)));
            worker_topk_outs.push(Mutex::new(Vec::with_capacity(32)));
        }

        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                completed_workers: 0,
                shutdown: false,
                task: PoolTaskKind::Idle,
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
            input: RwLock::new(SharedInputBuffer::default()),
            worker_matvec_outs,
            worker_argmax_outs,
            worker_topk_outs,
            num_threads: threads,
            pin_cpus: pin_cpus.to_vec(),
            nice_increment,
        });

        let mut handles = Vec::with_capacity(threads);
        for worker_idx in 0..threads {
            let sh = Arc::clone(&shared);
            let pin_core = pin_cpus.get(worker_idx).copied();
            handles.push(std::thread::spawn(move || {
                if let Some(core_id) = pin_core {
                    let _ = pin_current_thread_to_cores(&[core_id]);
                }
                let _ = apply_unprivileged_nice_hint(nice_increment);

                let mut seen_gen = 0u64;
                loop {
                    let task = {
                        let mut guard = sh.state.lock().expect("pool lock");
                        while !guard.shutdown && guard.generation == seen_gen {
                            guard = sh.start_cv.wait(guard).expect("pool wait");
                        }
                        if guard.shutdown {
                            return;
                        }
                        seen_gen = guard.generation;
                        guard.task.clone()
                    };

                    match task {
                        PoolTaskKind::Idle => {}
                        PoolTaskKind::Matvec { desc, blob, bias } => {
                            let chunk_rows = desc.out_dim.div_ceil(sh.num_threads).max(1);
                            let start_r = worker_idx * chunk_rows;
                            let end_r = (start_r + chunk_rows).min(desc.out_dim);
                            if start_r < end_r {
                                let inp = sh.input.read().expect("input read lock");
                                let (x_slice, q8_slice, q8k_slice) = inp.slices();
                                let mut out_slot = sh.worker_matvec_outs[worker_idx]
                                    .lock()
                                    .expect("worker out lock");
                                let count = end_r - start_r;
                                if out_slot.len() < count {
                                    out_slot.resize(count, 0.0);
                                }
                                let blob_bytes = blob.as_slice();
                                for (local_i, row) in (start_r..end_r).enumerate() {
                                    let w_row = desc.row_bytes(blob_bytes, row);
                                    let dot = compute_single_row_dot(
                                        desc.ggml_type,
                                        w_row,
                                        x_slice,
                                        q8_slice,
                                        q8k_slice,
                                    );
                                    out_slot[local_i] = dot + bias.as_ref().map_or(0.0, |b| b[row]);
                                }
                            }
                        }
                        PoolTaskKind::LmHeadArgmax {
                            desc,
                            blob,
                            vocab_start,
                        } => {
                            let chunk_rows = desc.out_dim.div_ceil(sh.num_threads).max(1);
                            let start_r = worker_idx * chunk_rows;
                            let end_r = (start_r + chunk_rows).min(desc.out_dim);
                            let mut best_id = (vocab_start + start_r) as u32;
                            let mut best_val = f32::NEG_INFINITY;
                            if start_r < end_r {
                                let inp = sh.input.read().expect("input read lock");
                                let (x_slice, q8_slice, q8k_slice) = inp.slices();
                                let blob_bytes = blob.as_slice();
                                for row in start_r..end_r {
                                    let w_row = desc.row_bytes(blob_bytes, row);
                                    let logit = compute_single_row_dot(
                                        desc.ggml_type,
                                        w_row,
                                        x_slice,
                                        q8_slice,
                                        q8k_slice,
                                    );
                                    if logit > best_val {
                                        best_val = logit;
                                        best_id = (vocab_start + row) as u32;
                                    }
                                }
                            }
                            *sh.worker_argmax_outs[worker_idx]
                                .lock()
                                .expect("worker argmax lock") = (best_id, best_val);
                        }
                        PoolTaskKind::LmHeadTopK {
                            desc,
                            blob,
                            vocab_start,
                            k,
                        } => {
                            let chunk_rows = desc.out_dim.div_ceil(sh.num_threads).max(1);
                            let start_r = worker_idx * chunk_rows;
                            let end_r = (start_r + chunk_rows).min(desc.out_dim);
                            let mut local_top = Vec::with_capacity(k);
                            if start_r < end_r {
                                let inp = sh.input.read().expect("input read lock");
                                let (x_slice, q8_slice, q8k_slice) = inp.slices();
                                let blob_bytes = blob.as_slice();
                                for row in start_r..end_r {
                                    let w_row = desc.row_bytes(blob_bytes, row);
                                    let logit = compute_single_row_dot(
                                        desc.ggml_type,
                                        w_row,
                                        x_slice,
                                        q8_slice,
                                        q8k_slice,
                                    );
                                    push_topk_candidate(
                                        &mut local_top,
                                        k,
                                        (vocab_start + row) as u32,
                                        logit,
                                    );
                                }
                            }
                            local_top.sort_by(|a, b| b.1.total_cmp(&a.1));
                            *sh.worker_topk_outs[worker_idx]
                                .lock()
                                .expect("worker topk lock") = local_top;
                        }
                    }

                    let mut guard = sh.state.lock().expect("pool done lock");
                    guard.completed_workers += 1;
                    if guard.completed_workers == sh.num_threads {
                        sh.done_cv.notify_one();
                    }
                }
            }));
        }

        Self { shared, handles }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    pub fn matches_config(&self, num_threads: usize, pin_cpus: &[usize], nice_inc: i32) -> bool {
        self.shared.num_threads == num_threads
            && self.shared.pin_cpus.as_slice() == pin_cpus
            && self.shared.nice_increment == nice_inc
    }

    pub fn schedule_snapshot(&self) -> (usize, Vec<usize>, i32) {
        (
            self.shared.num_threads,
            self.shared.pin_cpus.clone(),
            self.shared.nice_increment,
        )
    }

    pub fn execute_matvec(
        &self,
        desc: &TensorSliceDesc,
        blob: &Arc<Vec<u8>>,
        x_f32: &[f32],
        bias: Option<&Arc<Vec<f32>>>,
        out: &mut [f32],
    ) {
        assert_eq!(desc.in_dim, x_f32.len());
        assert_eq!(desc.out_dim, out.len());

        {
            let mut inp = self.shared.input.write().expect("input write lock");
            inp.prepare(desc.ggml_type, x_f32);
        }

        if self.shared.num_threads == 1 || desc.out_dim < 512 {
            let inp = self.shared.input.read().expect("input read lock");
            let (x_slice, q8_slice, q8k_slice) = inp.slices();
            let blob_bytes = blob.as_slice();
            for (row, dst) in out.iter_mut().enumerate() {
                let w_row = desc.row_bytes(blob_bytes, row);
                let dot =
                    compute_single_row_dot(desc.ggml_type, w_row, x_slice, q8_slice, q8k_slice);
                *dst = dot + bias.map_or(0.0, |b| b[row]);
            }
            return;
        }

        {
            let mut guard = self.shared.state.lock().expect("pool dispatch lock");
            guard.completed_workers = 0;
            guard.task = PoolTaskKind::Matvec {
                desc: *desc,
                blob: Arc::clone(blob),
                bias: bias.cloned(),
            };
            guard.generation = guard.generation.wrapping_add(1);
            self.shared.start_cv.notify_all();
            while guard.completed_workers < self.shared.num_threads {
                guard = self.shared.done_cv.wait(guard).expect("pool done wait");
            }
            guard.task = PoolTaskKind::Idle;
        }

        let chunk_rows = desc.out_dim.div_ceil(self.shared.num_threads).max(1);
        for (worker_idx, out_mutex) in self
            .shared
            .worker_matvec_outs
            .iter()
            .enumerate()
            .take(self.shared.num_threads)
        {
            let start_r = worker_idx * chunk_rows;
            let end_r = (start_r + chunk_rows).min(desc.out_dim);
            if start_r < end_r {
                let slot = out_mutex.lock().expect("collect out");
                out[start_r..end_r].copy_from_slice(&slot[..(end_r - start_r)]);
            }
        }
    }

    pub fn execute_lm_head_argmax(
        &self,
        desc: &TensorSliceDesc,
        blob: &Arc<Vec<u8>>,
        vocab_start: usize,
        h_norm: &[f32],
    ) -> (u32, f32) {
        {
            let mut inp = self.shared.input.write().expect("input write lock");
            inp.prepare(desc.ggml_type, h_norm);
        }

        if self.shared.num_threads == 1 || desc.out_dim < 512 {
            let inp = self.shared.input.read().expect("input read lock");
            let (x_slice, q8_slice, q8k_slice) = inp.slices();
            let blob_bytes = blob.as_slice();
            let mut best_id = vocab_start as u32;
            let mut best_val = f32::NEG_INFINITY;
            for r in 0..desc.out_dim {
                let w_row = desc.row_bytes(blob_bytes, r);
                let logit =
                    compute_single_row_dot(desc.ggml_type, w_row, x_slice, q8_slice, q8k_slice);
                if logit > best_val {
                    best_val = logit;
                    best_id = (vocab_start + r) as u32;
                }
            }
            return (best_id, best_val);
        }

        {
            let mut guard = self.shared.state.lock().expect("pool dispatch lock");
            guard.completed_workers = 0;
            guard.task = PoolTaskKind::LmHeadArgmax {
                desc: *desc,
                blob: Arc::clone(blob),
                vocab_start,
            };
            guard.generation = guard.generation.wrapping_add(1);
            self.shared.start_cv.notify_all();
            while guard.completed_workers < self.shared.num_threads {
                guard = self.shared.done_cv.wait(guard).expect("pool done wait");
            }
            guard.task = PoolTaskKind::Idle;
        }

        let mut best_id = vocab_start as u32;
        let mut best_val = f32::NEG_INFINITY;
        for argmax_mutex in self
            .shared
            .worker_argmax_outs
            .iter()
            .take(self.shared.num_threads)
        {
            let (wid, wval) = *argmax_mutex.lock().expect("collect argmax");
            if wval > best_val {
                best_val = wval;
                best_id = wid;
            }
        }
        (best_id, best_val)
    }

    pub fn execute_lm_head_topk(
        &self,
        desc: &TensorSliceDesc,
        blob: &Arc<Vec<u8>>,
        vocab_start: usize,
        h_norm: &[f32],
        k: usize,
    ) -> Vec<(u32, f32)> {
        let cap = k.clamp(1, 64);
        {
            let mut inp = self.shared.input.write().expect("input write lock");
            inp.prepare(desc.ggml_type, h_norm);
        }

        if self.shared.num_threads == 1 || desc.out_dim < 512 {
            let inp = self.shared.input.read().expect("input read lock");
            let (x_slice, q8_slice, q8k_slice) = inp.slices();
            let blob_bytes = blob.as_slice();
            let mut top = Vec::with_capacity(cap);
            for r in 0..desc.out_dim {
                let w_row = desc.row_bytes(blob_bytes, r);
                let logit =
                    compute_single_row_dot(desc.ggml_type, w_row, x_slice, q8_slice, q8k_slice);
                push_topk_candidate(&mut top, cap, (vocab_start + r) as u32, logit);
            }
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            return top;
        }

        {
            let mut guard = self.shared.state.lock().expect("pool dispatch lock");
            guard.completed_workers = 0;
            guard.task = PoolTaskKind::LmHeadTopK {
                desc: *desc,
                blob: Arc::clone(blob),
                vocab_start,
                k: cap,
            };
            guard.generation = guard.generation.wrapping_add(1);
            self.shared.start_cv.notify_all();
            while guard.completed_workers < self.shared.num_threads {
                guard = self.shared.done_cv.wait(guard).expect("pool done wait");
            }
            guard.task = PoolTaskKind::Idle;
        }

        let mut merged = Vec::with_capacity(cap);
        for topk_mutex in self
            .shared
            .worker_topk_outs
            .iter()
            .take(self.shared.num_threads)
        {
            let local = topk_mutex.lock().expect("collect topk");
            for &(tid, lgt) in local.iter() {
                push_topk_candidate(&mut merged, cap, tid, lgt);
            }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1));
        merged
    }
}

impl Drop for PersistentWorkerPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let mut guard = self.shared.state.lock().expect("pool shutdown lock");
            guard.shutdown = true;
            self.shared.start_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline]
pub fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = 1.0 / (((sum_sq / (x.len().max(1) as f64)) as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] * inv_rms) * weight[i];
    }
}

#[derive(Clone, Debug)]
pub struct QwenEmbeddings {
    vocab_size: usize,
    hidden_size: usize,
    ggml_type: GgmlType,
    row_bytes: usize,
    blob: Arc<Vec<u8>>,
}

impl QwenEmbeddings {
    pub fn from_shard_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.len() < 24 || &bytes[0..8] != SHARD_EMBED_MAGIC {
            return Err("invalid embed_tokens.bin magic header".to_string());
        }
        let vocab_size = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let hidden_size =
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if vocab_size == 0
            || vocab_size > MAX_SHARD_VOCAB_SIZE
            || hidden_size == 0
            || hidden_size > MAX_SHARD_HIDDEN_SIZE
        {
            return Err(format!(
                "embed_tokens.bin dimensions ({vocab_size}x{hidden_size}) exceed safety bounds"
            ));
        }
        let ggml_type =
            GgmlType::from_u32(u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]))?;
        let data_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let row_bytes = ggml_type.row_bytes(hidden_size)?;
        let expected_data = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| "embed_tokens.bin byte length overflow".to_string())?;
        let expected_total = 24usize
            .checked_add(expected_data)
            .ok_or_else(|| "embed_tokens.bin total length overflow".to_string())?;
        if expected_data != data_len || bytes.len() != expected_total {
            return Err("embed_tokens.bin payload length mismatch".to_string());
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            ggml_type,
            row_bytes,
            blob: Arc::new(bytes),
        })
    }

    pub fn embed_token_into(&self, token_id: u32, out: &mut [f32]) {
        let idx = (token_id as usize).min(self.vocab_size.saturating_sub(1));
        let start = 24 + idx * self.row_bytes;
        dequantize_row(
            self.ggml_type,
            &self.blob[start..start + self.row_bytes],
            &mut out[..self.hidden_size],
        );
    }
}

#[derive(Clone, Debug)]
pub struct QwenLayerWeights {
    pub layer_index: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    blob: Arc<Vec<u8>>,
    attn_norm: Vec<f32>,
    attn_q_bias: Arc<Vec<f32>>,
    attn_k_bias: Arc<Vec<f32>>,
    attn_v_bias: Arc<Vec<f32>>,
    ffn_norm: Vec<f32>,
    attn_q_w: TensorSliceDesc,
    attn_k_w: TensorSliceDesc,
    attn_v_w: TensorSliceDesc,
    attn_out_w: TensorSliceDesc,
    ffn_gate_w: TensorSliceDesc,
    ffn_up_w: TensorSliceDesc,
    ffn_down_w: TensorSliceDesc,
    rope_inv_freq: Vec<f32>,
}

impl QwenLayerWeights {
    pub fn from_shard_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let min_hdr = 44 + 12 * 20;
        if bytes.len() < min_hdr || &bytes[0..8] != SHARD_LAYER_MAGIC {
            return Err("invalid layer_XX.bin magic header".to_string());
        }
        let rd_u32 = |off: usize| {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rd_f32 = |off: usize| {
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        let layer_index = rd_u32(8) as usize;
        let hidden_size = rd_u32(12) as usize;
        let intermediate_size = rd_u32(16) as usize;
        let num_q_heads = rd_u32(20) as usize;
        let num_kv_heads = rd_u32(24) as usize;
        let head_dim = rd_u32(28) as usize;
        if hidden_size == 0
            || hidden_size > MAX_SHARD_HIDDEN_SIZE
            || intermediate_size == 0
            || intermediate_size > MAX_SHARD_INTERMEDIATE_SIZE
            || num_q_heads == 0
            || num_kv_heads == 0
            || num_kv_heads > num_q_heads
            || head_dim == 0
            || head_dim > 1024
            || num_q_heads.checked_mul(head_dim) != Some(hidden_size)
        {
            return Err(format!(
                "layer_{layer_index:02}.bin geometry ({hidden_size}/{intermediate_size}/{num_q_heads}q/{num_kv_heads}kv/{head_dim}hd) failed safety bounds"
            ));
        }
        let rms_norm_eps = rd_f32(32);
        let rope_theta = rd_f32(36);
        if rd_u32(40) != 12 {
            return Err("expected 12 tensors in layer shard".to_string());
        }

        let mut descs = [TensorSliceDesc {
            ggml_type: GgmlType::F32,
            in_dim: 1,
            out_dim: 1,
            row_stride: 4,
            offset: 0,
            len: 0,
        }; 12];

        for (idx, slot) in descs.iter_mut().enumerate() {
            let base = 44 + idx * 20;
            let ggml_type = GgmlType::from_u32(rd_u32(base))?;
            let in_dim = rd_u32(base + 4) as usize;
            let out_dim = rd_u32(base + 8) as usize;
            let offset = rd_u32(base + 12) as usize;
            let len = rd_u32(base + 16) as usize;
            if in_dim == 0
                || in_dim > MAX_SHARD_INTERMEDIATE_SIZE
                || out_dim == 0
                || out_dim > MAX_SHARD_INTERMEDIATE_SIZE
            {
                return Err(format!(
                    "tensor {idx} dimensions ({in_dim}x{out_dim}) out of bounds in layer_{layer_index:02}.bin"
                ));
            }
            let row_stride = ggml_type.row_bytes(in_dim)?;
            let expected_len = row_stride.checked_mul(out_dim).ok_or_else(|| {
                format!("tensor {idx} byte size overflow in layer_{layer_index:02}.bin")
            })?;
            let end_offset = offset.checked_add(len).ok_or_else(|| {
                format!("tensor {idx} offset overflow in layer_{layer_index:02}.bin")
            })?;
            if expected_len != len || offset < min_hdr || end_offset > bytes.len() {
                return Err(format!("malformed tensor {idx} in layer_{layer_index:02}.bin"));
            }
            *slot = TensorSliceDesc {
                ggml_type,
                in_dim,
                out_dim,
                row_stride,
                offset,
                len,
            };
        }

        let decode_1d = |d: &TensorSliceDesc| -> Result<Vec<f32>, String> {
            let elem_cnt = d
                .in_dim
                .checked_mul(d.out_dim)
                .filter(|&n| n > 0 && n <= MAX_SHARD_INTERMEDIATE_SIZE)
                .ok_or_else(|| "1D layer vector exceeds safety bounds".to_string())?;
            let mut v = vec![0.0f32; elem_cnt];
            dequantize_row(d.ggml_type, &bytes[d.offset..d.offset + d.len], &mut v);
            Ok(v)
        };

        let attn_norm = decode_1d(&descs[0])?;
        let attn_q_bias = Arc::new(decode_1d(&descs[2])?);
        let attn_k_bias = Arc::new(decode_1d(&descs[4])?);
        let attn_v_bias = Arc::new(decode_1d(&descs[6])?);
        let ffn_norm = decode_1d(&descs[8])?;

        let half = head_dim / 2;
        let rope_inv_freq = (0..half)
            .map(|i| 1.0 / rope_theta.powf(((2 * i) as f32) / (head_dim as f32)))
            .collect();

        Ok(Self {
            layer_index,
            hidden_size,
            intermediate_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            blob: Arc::new(bytes),
            attn_norm,
            attn_q_bias,
            attn_k_bias,
            attn_v_bias,
            ffn_norm,
            attn_q_w: descs[1],
            attn_k_w: descs[3],
            attn_v_w: descs[5],
            attn_out_w: descs[7],
            ffn_gate_w: descs[9],
            ffn_up_w: descs[10],
            ffn_down_w: descs[11],
            rope_inv_freq,
        })
    }
}

#[derive(Clone, Debug)]
pub struct PartitionedLmHead {
    pub part_index: usize,
    pub vocab_start: usize,
    pub vocab_end: usize,
    pub hidden_size: usize,
    pub rms_norm_eps: f32,
    output_norm: Vec<f32>,
    weight_desc: TensorSliceDesc,
    blob: Arc<Vec<u8>>,
}

impl PartitionedLmHead {
    pub fn from_shard_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.len() < 40 || &bytes[0..8] != SHARD_LMHEAD_MAGIC {
            return Err("invalid norm_lm_head_part.bin magic header".to_string());
        }
        let rd_u32 = |off: usize| {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let part_index = rd_u32(8) as usize;
        let vocab_start = rd_u32(16) as usize;
        let vocab_end = rd_u32(20) as usize;
        let hidden_size = rd_u32(24) as usize;
        if vocab_end <= vocab_start
            || vocab_end > MAX_SHARD_VOCAB_SIZE
            || hidden_size == 0
            || hidden_size > MAX_SHARD_HIDDEN_SIZE
        {
            return Err("norm_lm_head_part.bin dimensions exceed safety bounds".to_string());
        }
        let rms_norm_eps = f32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let ggml_type = GgmlType::from_u32(rd_u32(32))?;
        let slice_len = rd_u32(36) as usize;
        let norm_bytes = hidden_size
            .checked_mul(4)
            .ok_or_else(|| "norm_lm_head_part.bin norm_bytes overflow".to_string())?;
        let rows = vocab_end - vocab_start;
        let row_stride = ggml_type.row_bytes(hidden_size)?;
        let expected_slice = row_stride
            .checked_mul(rows)
            .ok_or_else(|| "norm_lm_head_part.bin slice_len overflow".to_string())?;
        let expected_total = 40usize
            .checked_add(norm_bytes)
            .and_then(|n| n.checked_add(slice_len))
            .ok_or_else(|| "norm_lm_head_part.bin total byte overflow".to_string())?;
        if expected_slice != slice_len || bytes.len() != expected_total {
            return Err("norm_lm_head_part.bin payload mismatch".to_string());
        }
        let mut output_norm = vec![0.0f32; hidden_size];
        dequantize_row(GgmlType::F32, &bytes[40..40 + norm_bytes], &mut output_norm);
        Ok(Self {
            part_index,
            vocab_start,
            vocab_end,
            hidden_size,
            rms_norm_eps,
            output_norm,
            weight_desc: TensorSliceDesc {
                ggml_type,
                in_dim: hidden_size,
                out_dim: rows,
                row_stride,
                offset: 40 + norm_bytes,
                len: slice_len,
            },
            blob: Arc::new(bytes),
        })
    }

    pub fn greedy_best_token_pooled(
        &self,
        h_final: &[f32],
        norm_scratch: &mut [f32],
        pool: &PersistentWorkerPool,
    ) -> (u32, f32) {
        rms_norm_into(
            h_final,
            &self.output_norm,
            self.rms_norm_eps,
            &mut norm_scratch[..self.hidden_size],
        );
        pool.execute_lm_head_argmax(
            &self.weight_desc,
            &self.blob,
            self.vocab_start,
            &norm_scratch[..self.hidden_size],
        )
    }

    pub fn top_k_tokens_pooled(
        &self,
        h_final: &[f32],
        norm_scratch: &mut [f32],
        pool: &PersistentWorkerPool,
        k: usize,
    ) -> Vec<(u32, f32)> {
        rms_norm_into(
            h_final,
            &self.output_norm,
            self.rms_norm_eps,
            &mut norm_scratch[..self.hidden_size],
        );
        pool.execute_lm_head_topk(
            &self.weight_desc,
            &self.blob,
            self.vocab_start,
            &norm_scratch[..self.hidden_size],
            k,
        )
    }
}

#[derive(Clone, Debug, Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    eos_token_id: Option<u32>,
    tokens: Vec<String>,
    merges: Vec<String>,
}

/// Byte-level GPT-2 / Qwen2 BPE Tokenizer matching `aethermesh-core` and `worker.js`.
pub struct QwenBpeTokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub eos_token_id: u32,
}

impl QwenBpeTokenizer {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() || bytes.len() > MAX_TOKENIZER_JSON_BYTES {
            return Err(format!(
                "tokenizer.json byte size ({}) exceeds safety cap ({MAX_TOKENIZER_JSON_BYTES} B)",
                bytes.len()
            ));
        }
        let raw: RawTokenizerJson = serde_json::from_slice(bytes)
            .map_err(|e| format!("failed parsing tokenizer.json: {e}"))?;
        if raw.tokens.is_empty() || raw.tokens.len() > MAX_SHARD_VOCAB_SIZE {
            return Err(format!(
                "tokenizer.json vocabulary size ({}) outside valid bounds",
                raw.tokens.len()
            ));
        }
        if raw.merges.len() > MAX_SHARD_VOCAB_SIZE * 2 {
            return Err("tokenizer.json merge table exceeds safety bounds".to_string());
        }
        let mut byte_to_char = ['\0'; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        let mut extra = 0u32;
        for b in 0u16..256 {
            let direct =
                (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            let cp = if direct { b as u32 } else { 256 + extra };
            if !direct {
                extra += 1;
            }
            let ch = char::from_u32(cp).unwrap_or('?');
            byte_to_char[b as usize] = ch;
            char_to_byte.insert(ch, b as u8);
        }
        let mut token_to_id = HashMap::with_capacity(raw.tokens.len());
        for (i, t) in raw.tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let mut merge_ranks = HashMap::with_capacity(raw.merges.len());
        for (rank, m) in raw.merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }
        Ok(Self {
            tokens: raw.tokens,
            token_to_id,
            merge_ranks,
            byte_to_char,
            char_to_byte,
            eos_token_id: raw.eos_token_id.unwrap_or(151_645),
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut ids = Vec::new();
        for chunk in split_gpt2_pieces(text) {
            let mut mapped = String::with_capacity(chunk.len());
            for &b in chunk.as_bytes() {
                mapped.push(self.byte_to_char[b as usize]);
            }
            if let Some(&direct) = self.token_to_id.get(&mapped) {
                ids.push(direct);
                continue;
            }
            let mut parts: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
            while parts.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for i in 0..parts.len() - 1 {
                    let key = (parts[i].clone(), parts[i + 1].clone());
                    if let Some(&r) = self.merge_ranks.get(&key) {
                        if r < best_rank {
                            best_rank = r;
                            best_pair = Some(key);
                        }
                    }
                }
                let Some((pa, pb)) = best_pair else { break };
                let mut next = Vec::with_capacity(parts.len());
                let mut i = 0usize;
                while i < parts.len() {
                    if i + 1 < parts.len() && parts[i] == pa && parts[i + 1] == pb {
                        next.push(format!("{pa}{pb}"));
                        i += 2;
                    } else {
                        next.push(parts[i].clone());
                        i += 1;
                    }
                }
                parts = next;
            }
            for p in parts {
                if let Some(&tid) = self.token_to_id.get(&p) {
                    ids.push(tid);
                }
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &tid in ids {
            let Some(tok) = self.tokens.get(tid as usize) else {
                continue;
            };
            if tok.starts_with("<|") && tok.ends_with("|>") {
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_stop_token(&self, token_id: u32) -> bool {
        if token_id == self.eos_token_id {
            return true;
        }
        matches!(
            self.tokens.get(token_id as usize).map(String::as_str),
            Some("<|endoftext|>" | "<|im_end|>")
        )
    }
}

fn split_gpt2_pieces(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        if b == b'\r' || b == b'\n' {
            while i < bytes.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            i += 1;
        } else if b == b' ' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
            i += 2;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
        } else if b.is_ascii_alphabetic() {
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
        } else if b.is_ascii_whitespace() {
            while i < bytes.len()
                && bytes[i].is_ascii_whitespace()
                && bytes[i] != b'\r'
                && bytes[i] != b'\n'
            {
                i += 1;
            }
        } else {
            let ch_len = text[i..].chars().next().map(char::len_utf8).unwrap_or(1);
            i += ch_len;
        }
        out.push(&text[start..i]);
    }
    out
}

fn apply_rope(buf: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, inv_freq: &[f32]) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for h in 0..num_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let (sin_a, cos_a) = (pos_f * inv_freq[i]).sin_cos();
            let (x0, x1) = (head[i], head[i + half]);
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Pre-allocated activation buffers eliminating 100% of per-token heap allocations in `forward_hidden_only`.
struct QwenScratchBuffers {
    h_buf: Vec<f32>,
    norm_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_concat: Vec<f32>,
    attn_proj: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    mlp_down: Vec<f32>,
    scores: Vec<f32>,
    lm_norm_buf: Vec<f32>,
}

impl QwenScratchBuffers {
    fn new(hidden: usize, inter: usize, kv_dim: usize, ring_cap: usize) -> Self {
        Self {
            h_buf: vec![0.0f32; hidden],
            norm_buf: vec![0.0f32; hidden],
            q_buf: vec![0.0f32; hidden],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_concat: vec![0.0f32; hidden],
            attn_proj: vec![0.0f32; hidden],
            gate_buf: vec![0.0f32; inter],
            up_buf: vec![0.0f32; inter],
            mlp_down: vec![0.0f32; hidden],
            scores: vec![0.0f32; ring_cap],
            lm_norm_buf: vec![0.0f32; hidden],
        }
    }
}

pub const DEFAULT_SESSION_RING_CAP: usize = 256;
pub const MAX_CONCURRENT_KV_SESSIONS: usize = 4;
pub const SESSION_IDLE_TTL_SECS: u64 = 60;
/// Distinct-token autoregressive LLM split inference defaults to memoryless orthonormal
/// Dyadic FWHT (`beta = 0.0`) so cross-token quantization error never leaks into subsequent tokens.
pub const DEFAULT_SPLIT_FWHT_BETA: f32 = 0.0;
const LOCAL_CLI_SESSION_ID: &str = "__local_cli__";

/// Layer-range loading policy (`--layers auto | 0..24 | 6..18`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerSliceSpec {
    Auto,
    Range { start: usize, end: usize },
}

impl LayerSliceSpec {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let t = raw.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let (a_str, b_str) = t
            .split_once("..")
            .or_else(|| t.split_once('-'))
            .ok_or_else(|| {
                format!("invalid --layers '{raw}' (expected 'auto' or 'START..END', e.g. '0..12')")
            })?;
        let start: usize = a_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid layer start in '{raw}'"))?;
        let end: usize = b_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid layer end in '{raw}'"))?;
        if start >= end || end > MAX_DYNAMIC_MODEL_LAYERS {
            return Err(format!(
                "invalid layer range {start}..{end} (require start < end <= {MAX_DYNAMIC_MODEL_LAYERS})"
            ));
        }
        Ok(Self::Range { start, end })
    }
}

/// Derives the canonical platform-agnostic `model_id` (e.g. `"qwen2.5-coder-0.5b"`) from `manifest.json`.
pub fn canonical_model_id_from_source(source_gguf: &str) -> String {
    let low = source_gguf.trim().to_ascii_lowercase();
    if low == "0.5b" || low.contains("qwen2.5-coder-0.5b") {
        "qwen2.5-coder-0.5b".to_string()
    } else if low == "1.5b"
        || low.contains("qwen2.5-coder-1.5b")
        || (low.contains("qwen2.5-coder") && low.contains("1.5b"))
    {
        "qwen2.5-coder-1.5b".to_string()
    } else if low == "3b"
        || low.contains("qwen2.5-coder-3b")
        || (low.contains("qwen2.5-coder") && low.contains("3b"))
    {
        "qwen2.5-coder-3b".to_string()
    } else if low.is_empty() || low.contains("qwen2.5-coder") {
        if low.contains("7b") {
            "qwen2.5-coder-7b".to_string()
        } else if low.contains("14b") {
            "qwen2.5-coder-14b".to_string()
        } else {
            "qwen2.5-coder-0.5b".to_string()
        }
    } else {
        low.trim_end_matches(".gguf").to_string()
    }
}

#[derive(Deserialize)]
struct OptionalLocalShardEntry {
    filename: String,
    byte_size: u64,
    blake3: String,
}

#[derive(Deserialize, Default)]
struct OptionalLocalManifest {
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    source_gguf: Option<String>,
    #[serde(default)]
    config: Option<OptionalManifestConfig>,
    #[serde(default)]
    shards: Vec<OptionalLocalShardEntry>,
}

#[derive(Deserialize)]
struct OptionalManifestConfig {
    #[serde(default)]
    num_layers: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    eos_token_id: Option<u32>,
}

/// Per-request isolated KV-cache, FWHT error-feedback state, and streaming BLAKE3 I/O commitments.
struct KvSessionEntry {
    k_caches: Vec<Vec<u16>>,
    v_caches: Vec<Vec<u16>>,
    out_codec: FwhtErrorFeedbackCodec,
    input_hasher: Blake3Streamer,
    output_hasher: Blake3Streamer,
    next_pos: usize,
    last_active: Instant,
}

impl KvSessionEntry {
    fn new(num_hosted_layers: usize, ring_cap: usize, kv_dim: usize, hidden_size: usize) -> Self {
        Self {
            k_caches: vec![vec![0u16; ring_cap * kv_dim]; num_hosted_layers],
            v_caches: vec![vec![0u16; ring_cap * kv_dim]; num_hosted_layers],
            out_codec: FwhtErrorFeedbackCodec::new(hidden_size, DEFAULT_SPLIT_FWHT_BETA),
            input_hasher: Blake3Streamer::new(),
            output_hasher: Blake3Streamer::new(),
            next_pos: 0,
            last_active: Instant::now(),
        }
    }

    fn reset(&mut self, hidden_size: usize) {
        for k in &mut self.k_caches {
            k.fill(0);
        }
        for v in &mut self.v_caches {
            v.fill(0);
        }
        self.out_codec = FwhtErrorFeedbackCodec::new(hidden_size, DEFAULT_SPLIT_FWHT_BETA);
        self.input_hasher = Blake3Streamer::new();
        self.output_hasher = Blake3Streamer::new();
        self.next_pos = 0;
        self.last_active = Instant::now();
    }
}

pub enum StageInputTokensOrHidden<'a> {
    Tokens(&'a [u32]),
    FwhtWireBytes {
        concat_bytes: &'a [u8],
        batch_len: usize,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum StageOutputAction {
    EmitFwhtPackets { quant_bits: QuantBits },
    PrefillKvOnly,
    SampleNextToken { temperature: f32, seed: u64 },
}

#[derive(Clone, Debug)]
pub struct StageBatchExecutionOutput {
    pub fwht_wire_bytes: Vec<u8>,
    pub packet_wire_len: usize,
    pub sampled_token_id: Option<u32>,
    pub is_eos: bool,
    pub cumulative_input_blake3: String,
    pub cumulative_output_blake3: String,
}

/// Multi-threaded native Linux Qwen/Transformer runtime backed by a `PersistentWorkerPool`,
/// pre-allocated scratch buffers, bounded layer-slice loading (`0..24` or `start..end`),
/// bounded session-keyed KV-cache isolation (`max_sessions = 4`, `ring_cap = 256`), and
/// `LinuxHardwareSupervisor` RAM/thermal enforcement.
pub struct MultiThreadQwenEngine {
    model_id: String,
    total_model_layers: usize,
    hosted_layer_start: usize,
    hosted_layer_end: usize,
    eos_token_id: u32,
    embeddings: Option<QwenEmbeddings>,
    layers: Vec<QwenLayerWeights>,
    lm_heads: Vec<PartitionedLmHead>,
    pub tokenizer: Option<QwenBpeTokenizer>,
    ring_cap: usize,
    max_sessions: usize,
    sessions: HashMap<String, KvSessionEntry>,
    scratch: QwenScratchBuffers,
    pool: PersistentWorkerPool,
    _ram_lease: Option<ResidentLease>,
}

fn read_and_verify_shard_file(
    shards_dir: &Path,
    filename: &str,
    manifest_hashes: &HashMap<String, (u64, String)>,
) -> Result<Vec<u8>, String> {
    let path = shards_dir.join(filename);
    let file_len = fs::metadata(&path)
        .map_err(|e| format!("stat {filename}: {e}"))?
        .len();
    if file_len == 0 || file_len > MAX_SINGLE_SHARD_FILE_BYTES {
        return Err(format!(
            "shard {filename} size ({file_len} B) outside safety bounds (1..={MAX_SINGLE_SHARD_FILE_BYTES} B)"
        ));
    }
    let bytes = fs::read(&path).map_err(|e| format!("read {filename}: {e}"))?;
    if let Some((exp_len, exp_b3)) = manifest_hashes.get(filename) {
        if (bytes.len() as u64) != *exp_len {
            return Err(format!(
                "shard integrity failure on {filename}: expected {exp_len} B, got {} B",
                bytes.len()
            ));
        }
        let actual_b3 = blake3_hash_hex(&bytes);
        if !constant_time_eq(actual_b3.as_bytes(), exp_b3.as_bytes()) {
            return Err(format!(
                "BLAKE3 integrity violation on {filename}: expected {exp_b3}, got {actual_b3}"
            ));
        }
    }
    Ok(bytes)
}

impl MultiThreadQwenEngine {
    pub fn load_from_shards_dir(shards_dir: &Path, ring_cap: usize) -> Result<Self, String> {
        Self::load_slice_from_shards_dir_supervised(
            shards_dir,
            LayerSliceSpec::Auto,
            ring_cap,
            None,
        )
    }

    pub fn load_from_shards_dir_supervised(
        shards_dir: &Path,
        ring_cap: usize,
        supervisor: Option<&LinuxHardwareSupervisor>,
    ) -> Result<Self, String> {
        Self::load_slice_from_shards_dir_supervised(
            shards_dir,
            LayerSliceSpec::Auto,
            ring_cap,
            supervisor,
        )
    }

    pub fn load_slice_from_shards_dir_supervised(
        shards_dir: &Path,
        slice_spec: LayerSliceSpec,
        ring_cap: usize,
        supervisor: Option<&LinuxHardwareSupervisor>,
    ) -> Result<Self, String> {
        let manifest_opt = fs::read_to_string(shards_dir.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<OptionalLocalManifest>(&s).ok());

        let mut manifest_hashes: HashMap<String, (u64, String)> = HashMap::new();
        if let Some(ref m) = manifest_opt {
            for s in &m.shards {
                manifest_hashes.insert(
                    s.filename.clone(),
                    (s.byte_size, s.blake3.trim().to_ascii_lowercase()),
                );
            }
        }

        let model_id = manifest_opt
            .as_ref()
            .and_then(|m| m.model_id.as_deref())
            .filter(|s| !s.trim().is_empty())
            .map(canonical_model_id_from_source)
            .or_else(|| {
                manifest_opt
                    .as_ref()
                    .and_then(|m| m.source_gguf.as_deref())
                    .map(canonical_model_id_from_source)
            })
            .unwrap_or_else(|| "qwen2.5-coder-0.5b".to_string());

        let manifest_num_layers = manifest_opt
            .as_ref()
            .and_then(|m| m.config.as_ref())
            .and_then(|c| c.num_layers);

        let manifest_eos = manifest_opt
            .as_ref()
            .and_then(|m| m.config.as_ref())
            .and_then(|c| c.eos_token_id)
            .unwrap_or(151_645);

        let total_model_layers = if let Some(nl) = manifest_num_layers {
            nl.clamp(1, MAX_DYNAMIC_MODEL_LAYERS)
        } else {
            let mut max_seen = 0usize;
            for l in 0..MAX_DYNAMIC_MODEL_LAYERS {
                if shards_dir.join(format!("layer_{l:02}.bin")).exists() {
                    max_seen = l + 1;
                } else if max_seen > 0 {
                    break;
                }
            }
            if max_seen == 0 {
                return Err(format!(
                    "no layer_XX.bin shard files found in {}",
                    shards_dir.display()
                ));
            }
            max_seen
        };

        let (hosted_layer_start, hosted_layer_end) = match slice_spec {
            LayerSliceSpec::Range { start, end } => {
                if start >= end || end > total_model_layers {
                    return Err(format!(
                        "requested layer slice {start}..{end} out of bounds for model with {total_model_layers} layers"
                    ));
                }
                (start, end)
            }
            LayerSliceSpec::Auto => {
                // Auto-discover contiguous layer files present on disk
                let mut first_present = None;
                let mut end_present = 0usize;
                for l in 0..total_model_layers {
                    let exists = shards_dir.join(format!("layer_{l:02}.bin")).exists();
                    if exists {
                        if first_present.is_none() {
                            first_present = Some(l);
                        }
                        end_present = l + 1;
                    } else if first_present.is_some() {
                        break;
                    }
                }
                let Some(s) = first_present else {
                    return Err(format!(
                        "no layer_XX.bin shards present in {}",
                        shards_dir.display()
                    ));
                };
                if manifest_num_layers.is_some()
                    && s == 0
                    && end_present < total_model_layers
                    && shards_dir.join("embed_tokens.bin").exists()
                    && shards_dir.join("norm_lm_head_part0.bin").exists()
                {
                    return Err(format!(
                        "incomplete shard set: manifest specifies {total_model_layers} layers, but layer_{end_present:02}.bin is missing"
                    ));
                }
                (s, end_present)
            }
        };

        let need_embed = hosted_layer_start == 0;
        let need_lm_head = hosted_layer_end == total_model_layers;

        // Pre-scan byte sizes of ONLY the required slice shards BEFORE allocating RAM!
        let mut total_disk_bytes = 0u64;
        if need_embed {
            let p = shards_dir.join("embed_tokens.bin");
            total_disk_bytes = total_disk_bytes.saturating_add(
                fs::metadata(&p)
                    .map_err(|e| format!("missing embed_tokens.bin for stage-0 slice: {e}"))?
                    .len(),
            );
        }

        let mut layer_filenames = Vec::with_capacity(hosted_layer_end - hosted_layer_start);
        for l in hosted_layer_start..hosted_layer_end {
            let fname = format!("layer_{l:02}.bin");
            let p = shards_dir.join(&fname);
            let meta = fs::metadata(&p)
                .map_err(|e| format!("missing {fname} in {}: {e}", shards_dir.display()))?;
            total_disk_bytes = total_disk_bytes.saturating_add(meta.len());
            layer_filenames.push((l, fname));
        }

        let mut lm_head_filenames = Vec::new();
        if need_lm_head {
            for part in 0..MAX_DYNAMIC_LMHEAD_PARTS {
                let fname = format!("norm_lm_head_part{part}.bin");
                let p = shards_dir.join(&fname);
                if !p.exists() {
                    break;
                }
                total_disk_bytes = total_disk_bytes
                    .saturating_add(fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
                lm_head_filenames.push(fname);
            }
            if lm_head_filenames.is_empty() {
                return Err(
                    "no norm_lm_head_part*.bin files found for final-stage slice".to_string(),
                );
            }
            let tok_p = shards_dir.join("tokenizer.json");
            total_disk_bytes = total_disk_bytes.saturating_add(
                fs::metadata(&tok_p)
                    .map_err(|e| format!("missing tokenizer.json for final-stage slice: {e}"))?
                    .len(),
            );
        }

        let cap = ring_cap.max(64);
        let slice_layers_count = hosted_layer_end - hosted_layer_start;
        // Dynamically inspect `kv_dim = num_kv_heads * head_dim` from the first hosted layer shard header
        // (or manifest config) so 0.5B (`128`), 1.5B (`256`), and 3B (`256..512`) reserve exact KV bytes.
        let est_kv_dim = layer_filenames
            .first()
            .and_then(|(_, fname)| {
                use std::io::Read;
                let mut f = fs::File::open(shards_dir.join(fname)).ok()?;
                let mut hdr = [0u8; 32];
                f.read_exact(&mut hdr).ok()?;
                if &hdr[0..8] != SHARD_LAYER_MAGIC {
                    return None;
                }
                let nkv = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]) as usize;
                let hd = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]) as usize;
                let prod = nkv.saturating_mul(hd);
                (prod > 0 && prod <= 16_384).then_some(prod)
            })
            .or_else(|| {
                let cfg = manifest_opt.as_ref()?.config.as_ref()?;
                let prod = cfg.num_key_value_heads?.saturating_mul(cfg.head_dim?);
                (prod > 0 && prod <= 16_384).then_some(prod)
            })
            .unwrap_or(256);

        // Reserve exact slice shard bytes + bounded 4-session KV-cache pool + scratch buffers
        let kv_pool_est = MAX_CONCURRENT_KV_SESSIONS
            .saturating_mul(slice_layers_count)
            .saturating_mul(2)
            .saturating_mul(cap)
            .saturating_mul(est_kv_dim)
            .saturating_mul(2);
        let ram_lease = if let Some(sup) = supervisor {
            let meter = sup.memory_meter();
            let est_bytes = (total_disk_bytes as usize)
                .saturating_add(kv_pool_est)
                .saturating_add(4 * 1024 * 1024);
            Some(meter.try_acquire(est_bytes)?)
        } else {
            None
        };

        let embeddings = if need_embed {
            let emb_bytes =
                read_and_verify_shard_file(shards_dir, "embed_tokens.bin", &manifest_hashes)?;
            Some(QwenEmbeddings::from_shard_bytes(emb_bytes)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(layer_filenames.len());
        for (expected_l, fname) in layer_filenames {
            let lb = read_and_verify_shard_file(shards_dir, &fname, &manifest_hashes)?;
            let parsed = QwenLayerWeights::from_shard_bytes(lb)?;
            if parsed.layer_index != expected_l {
                return Err(format!(
                    "layer index mismatch in {fname}: header has {}, expected {expected_l}",
                    parsed.layer_index
                ));
            }
            layers.push(parsed);
        }

        let (lm_heads, tokenizer) = if need_lm_head {
            let mut heads = Vec::with_capacity(lm_head_filenames.len());
            for fname in lm_head_filenames {
                let pb = read_and_verify_shard_file(shards_dir, &fname, &manifest_hashes)?;
                heads.push(PartitionedLmHead::from_shard_bytes(pb)?);
            }
            let tok_bytes =
                read_and_verify_shard_file(shards_dir, "tokenizer.json", &manifest_hashes)?;
            let tok = QwenBpeTokenizer::from_json_bytes(&tok_bytes)?;
            (heads, Some(tok))
        } else {
            (Vec::new(), None)
        };

        let eos_token_id = tokenizer
            .as_ref()
            .map(|t| t.eos_token_id)
            .unwrap_or(manifest_eos);

        let hidden = layers[0].hidden_size;
        let inter = layers[0].intermediate_size;
        let kv_dim = layers[0].num_kv_heads * layers[0].head_dim;
        let scratch = QwenScratchBuffers::new(hidden, inter, kv_dim, cap);

        let (threads, pins, nice_inc) = if let Some(sup) = supervisor {
            (
                sup.thread_plan.active_threads,
                sup.thread_plan.target_pin_cpus.as_slice(),
                sup.thread_plan.nice_increment,
            )
        } else {
            (
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(1, 32),
                &[][..],
                0,
            )
        };
        let pool = PersistentWorkerPool::new(threads, pins, nice_inc);

        Ok(Self {
            model_id,
            total_model_layers,
            hosted_layer_start,
            hosted_layer_end,
            eos_token_id,
            embeddings,
            layers,
            lm_heads,
            tokenizer,
            ring_cap: cap,
            max_sessions: MAX_CONCURRENT_KV_SESSIONS,
            sessions: HashMap::with_capacity(MAX_CONCURRENT_KV_SESSIONS),
            scratch,
            pool,
            _ram_lease: ram_lease,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn total_model_layers(&self) -> usize {
        self.total_model_layers
    }

    pub fn hosted_layer_start(&self) -> usize {
        self.hosted_layer_start
    }

    pub fn hosted_layer_end(&self) -> usize {
        self.hosted_layer_end
    }

    pub fn has_embeddings(&self) -> bool {
        self.embeddings.is_some()
    }

    pub fn has_lm_head(&self) -> bool {
        !self.lm_heads.is_empty() && self.tokenizer.is_some()
    }

    pub fn ring_cap(&self) -> usize {
        self.ring_cap
    }

    pub fn active_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn pool_schedule_snapshot(&self) -> (usize, Vec<usize>, i32) {
        self.pool.schedule_snapshot()
    }

    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    pub fn session_codec_beta(&self, request_id: &str) -> Option<f32> {
        self.sessions.get(request_id).map(|s| s.out_codec.beta())
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn release_session(&mut self, request_id: &str) -> bool {
        self.sessions.remove(request_id).is_some()
    }

    fn evict_stale_sessions(&mut self) {
        let ttl = Duration::from_secs(SESSION_IDLE_TTL_SECS);
        self.sessions.retain(|_, s| s.last_active.elapsed() <= ttl);
    }

    fn ensure_session_slot(&mut self, request_id: &str, reset_to_zero: bool) {
        self.evict_stale_sessions();
        let hidden = self.layers[0].hidden_size;
        let kv_dim = self.layers[0].num_kv_heads * self.layers[0].head_dim;
        let num_hosted = self.layers.len();

        if let Some(existing) = self.sessions.get_mut(request_id) {
            if reset_to_zero {
                existing.reset(hidden);
            } else {
                existing.last_active = Instant::now();
            }
            return;
        }

        if self.sessions.len() >= self.max_sessions {
            if let Some(oldest_key) = self
                .sessions
                .iter()
                .min_by_key(|(_, v)| v.last_active)
                .map(|(k, _)| k.clone())
            {
                self.sessions.remove(&oldest_key);
            }
        }

        self.sessions.insert(
            request_id.to_string(),
            KvSessionEntry::new(num_hosted, self.ring_cap, kv_dim, hidden),
        );
    }

    pub fn ensure_pool_threads(&mut self, num_threads: usize, pin_cpus: &[usize], nice_inc: i32) {
        let wanted = num_threads.clamp(1, 128);
        if !self.pool.matches_config(wanted, pin_cpus, nice_inc) {
            self.pool = PersistentWorkerPool::new(wanted, pin_cpus, nice_inc);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layers_on_h_buf(
        layers: &[QwenLayerWeights],
        local_start: usize,
        local_end: usize,
        pos: usize,
        ring_cap: usize,
        k_caches: &mut [Vec<u16>],
        v_caches: &mut [Vec<u16>],
        scratch: &mut QwenScratchBuffers,
        pool: &PersistentWorkerPool,
    ) {
        let hidden = layers[0].hidden_size;
        let inter = layers[0].intermediate_size;
        let kv_dim = layers[0].num_kv_heads * layers[0].head_dim;

        for l_idx in local_start..local_end {
            let layer = &layers[l_idx];
            rms_norm_into(
                &scratch.h_buf,
                &layer.attn_norm,
                layer.rms_norm_eps,
                &mut scratch.norm_buf,
            );

            pool.execute_matvec(
                &layer.attn_q_w,
                &layer.blob,
                &scratch.norm_buf,
                Some(&layer.attn_q_bias),
                &mut scratch.q_buf,
            );
            pool.execute_matvec(
                &layer.attn_k_w,
                &layer.blob,
                &scratch.norm_buf,
                Some(&layer.attn_k_bias),
                &mut scratch.k_buf,
            );
            pool.execute_matvec(
                &layer.attn_v_w,
                &layer.blob,
                &scratch.norm_buf,
                Some(&layer.attn_v_bias),
                &mut scratch.v_buf,
            );

            apply_rope(
                &mut scratch.q_buf,
                layer.num_q_heads,
                layer.head_dim,
                pos,
                &layer.rope_inv_freq,
            );
            apply_rope(
                &mut scratch.k_buf,
                layer.num_kv_heads,
                layer.head_dim,
                pos,
                &layer.rope_inv_freq,
            );

            let slot = (pos % ring_cap) * kv_dim;
            for i in 0..kv_dim {
                k_caches[l_idx][slot + i] = f32_to_f16_bits(scratch.k_buf[i]);
                v_caches[l_idx][slot + i] = f32_to_f16_bits(scratch.v_buf[i]);
            }

            let q_per_kv = (layer.num_q_heads / layer.num_kv_heads.max(1)).max(1);
            let hd = layer.head_dim;
            let scale = 1.0 / (hd as f32).sqrt();
            let win_start = (pos + 1).saturating_sub(ring_cap);
            let win_len = (pos + 1) - win_start;

            for qh in 0..layer.num_q_heads {
                let kvh = (qh / q_per_kv).min(layer.num_kv_heads - 1);
                let q_head = &scratch.q_buf[qh * hd..(qh + 1) * hd];
                let kv_off = kvh * hd;

                let mut max_s = f32::NEG_INFINITY;
                for (si, score_slot) in scratch.scores[..win_len].iter_mut().enumerate() {
                    let sb = ((win_start + si) % ring_cap) * kv_dim + kv_off;
                    let ks = &k_caches[l_idx][sb..sb + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_head[d] * f16_bits_to_f32(ks[d]);
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for score_slot in &mut scratch.scores[..win_len] {
                    let w = (*score_slot - max_s).exp();
                    *score_slot = w;
                    sum_e += w;
                }
                let inv_e = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                let out_h = &mut scratch.attn_concat[qh * hd..(qh + 1) * hd];
                out_h.fill(0.0);
                for (si, &sc_val) in scratch.scores[..win_len].iter().enumerate() {
                    let prob = sc_val * inv_e;
                    let sb = ((win_start + si) % ring_cap) * kv_dim + kv_off;
                    let vs = &v_caches[l_idx][sb..sb + hd];
                    for d in 0..hd {
                        out_h[d] += prob * f16_bits_to_f32(vs[d]);
                    }
                }
            }

            pool.execute_matvec(
                &layer.attn_out_w,
                &layer.blob,
                &scratch.attn_concat,
                None,
                &mut scratch.attn_proj,
            );
            for i in 0..hidden {
                scratch.h_buf[i] += scratch.attn_proj[i];
            }

            rms_norm_into(
                &scratch.h_buf,
                &layer.ffn_norm,
                layer.rms_norm_eps,
                &mut scratch.norm_buf,
            );
            pool.execute_matvec(
                &layer.ffn_gate_w,
                &layer.blob,
                &scratch.norm_buf,
                None,
                &mut scratch.gate_buf,
            );
            pool.execute_matvec(
                &layer.ffn_up_w,
                &layer.blob,
                &scratch.norm_buf,
                None,
                &mut scratch.up_buf,
            );
            for r in 0..inter {
                let g = scratch.gate_buf[r];
                scratch.gate_buf[r] = (g / (1.0 + (-g).exp())) * scratch.up_buf[r];
            }
            pool.execute_matvec(
                &layer.ffn_down_w,
                &layer.blob,
                &scratch.gate_buf,
                None,
                &mut scratch.mlp_down,
            );
            for i in 0..hidden {
                scratch.h_buf[i] += scratch.mlp_down[i];
            }
        }
    }

    pub fn sample_token_with_temperature(&mut self, temperature: f32, seed: u64) -> u32 {
        if !temperature.is_finite() || temperature <= 1e-5 {
            return self.sample_greedy_token();
        }
        const TOP_K: usize = 32;
        const TOP_P: f32 = 0.90;
        let temp = temperature.clamp(1e-4, 2.0);
        let mut merged = Vec::with_capacity(TOP_K);
        for part in &self.lm_heads {
            let local = part.top_k_tokens_pooled(
                &self.scratch.h_buf,
                &mut self.scratch.lm_norm_buf,
                &self.pool,
                TOP_K,
            );
            for (tid, lgt) in local {
                push_topk_candidate(&mut merged, TOP_K, tid, lgt);
            }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1));
        if merged.is_empty() {
            return 0;
        }
        let max_logit = merged[0].1;
        let mut weights = Vec::with_capacity(merged.len());
        let mut sum_w = 0.0f32;
        for &(_, lgt) in &merged {
            let w = ((lgt - max_logit) / temp).exp();
            weights.push(w);
            sum_w += w;
        }
        if sum_w <= 0.0 || !sum_w.is_finite() {
            return merged[0].0;
        }
        let mut cum = 0.0f32;
        let mut kept = 0usize;
        for &w in &weights {
            cum += w / sum_w;
            kept += 1;
            if cum >= TOP_P {
                break;
            }
        }
        let kept = kept.clamp(1, merged.len());
        let kept_sum: f32 = weights[..kept].iter().sum();
        let mut rng = DeterministicRng::new(if seed == 0 { 0xAE74_2026 } else { seed });
        let draw = rng.next_f32() * kept_sum;
        let mut acc = 0.0f32;
        for i in 0..kept {
            acc += weights[i];
            if draw <= acc {
                return merged[i].0;
            }
        }
        merged[0].0
    }

    /// Executes a micro-batch of tokens or 4/6/8-bit FWHT hidden-state packets across
    /// `layer_start..layer_end` for `request_id` using the session-isolated KV-cache pool
    /// and `PersistentWorkerPool`, skipping `lm_head` on all prefill tokens except the final token.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_stage_step_batch(
        &mut self,
        request_id: &str,
        layer_start: usize,
        layer_end: usize,
        start_pos: usize,
        input: StageInputTokensOrHidden<'_>,
        output_action: StageOutputAction,
        supervisor: Option<&mut LinuxHardwareSupervisor>,
    ) -> Result<StageBatchExecutionOutput, String> {
        self.execute_stage_step_batch_with_beta(
            request_id,
            layer_start,
            layer_end,
            start_pos,
            input,
            output_action,
            None,
            supervisor,
        )
    }

    /// Executes a stage micro-batch while dynamically applying an optional Policy-VM-evolved
    /// `error_beta` gain (`0.0..=0.98`) to the session's `FwhtErrorFeedbackCodec`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_stage_step_batch_with_beta(
        &mut self,
        request_id: &str,
        layer_start: usize,
        layer_end: usize,
        start_pos: usize,
        input: StageInputTokensOrHidden<'_>,
        output_action: StageOutputAction,
        error_beta: Option<f32>,
        mut supervisor: Option<&mut LinuxHardwareSupervisor>,
    ) -> Result<StageBatchExecutionOutput, String> {
        if request_id.trim().is_empty() || request_id.len() > 96 {
            return Err("invalid request_id".to_string());
        }
        if layer_start >= layer_end
            || layer_start < self.hosted_layer_start
            || layer_end > self.hosted_layer_end
        {
            return Err(format!(
                "requested stage {layer_start}..{layer_end} outside hosted layers {}..{}",
                self.hosted_layer_start, self.hosted_layer_end
            ));
        }

        if let Some(ref mut sup) = supervisor {
            let verdict = sup.evaluate_cycle(false);
            if !verdict.allow_compute {
                return Err(format!(
                    "hardware supervisor paused stage execution ({:?})",
                    verdict.thermal_state
                ));
            }
            self.ensure_pool_threads(
                verdict.active_threads.max(1),
                &sup.thread_plan.target_pin_cpus,
                sup.thread_plan.nice_increment,
            );
        }

        let batch_len = match &input {
            StageInputTokensOrHidden::Tokens(tids) => {
                if layer_start != 0 {
                    return Err(format!(
                        "Tokens input requires layer_start == 0, got {layer_start}"
                    ));
                }
                if self.embeddings.is_none() {
                    return Err("embed_tokens.bin not loaded on this node".to_string());
                }
                tids.len()
            }
            StageInputTokensOrHidden::FwhtWireBytes {
                concat_bytes,
                batch_len,
            } => {
                if layer_start == 0 {
                    return Err("Stage 0 (layer_start == 0) requires Tokens input".to_string());
                }
                if *batch_len == 0 || !concat_bytes.len().is_multiple_of(*batch_len) {
                    return Err("FWHT batch byte length not divisible by batch_len".to_string());
                }
                *batch_len
            }
        };

        if batch_len == 0 || batch_len > 64 {
            return Err(format!("invalid stage micro-batch length {batch_len}"));
        }
        if start_pos.saturating_add(batch_len) > self.ring_cap {
            return Err(format!(
                "context position {} exceeds session KV ring capacity {}",
                start_pos + batch_len,
                self.ring_cap
            ));
        }
        if matches!(output_action, StageOutputAction::SampleNextToken { .. }) && self.lm_heads.is_empty()
        {
            return Err("norm_lm_head_part*.bin not loaded on this node".to_string());
        }

        self.ensure_session_slot(request_id, start_pos == 0);
        if let Some(beta) = error_beta {
            if beta.is_finite() {
                if let Some(sess) = self.sessions.get_mut(request_id) {
                    sess.out_codec.set_beta(beta);
                }
            }
        }
        let local_start = layer_start - self.hosted_layer_start;
        let local_end = layer_end - self.hosted_layer_start;
        let hidden = self.layers[0].hidden_size;

        {
            let sess = self
                .sessions
                .get_mut(request_id)
                .ok_or_else(|| "session slot missing".to_string())?;
            if sess.next_pos != start_pos {
                return Err(format!(
                    "out-of-order stage batch for {request_id}: expected start_pos={}, got {start_pos}",
                    sess.next_pos
                ));
            }
        }

        let mut fwht_wire_bytes = Vec::new();
        let mut packet_wire_len = 0usize;

        for step_i in 0..batch_len {
            let pos = start_pos + step_i;
            match &input {
                StageInputTokensOrHidden::Tokens(tids) => {
                    let tid = tids[step_i];
                    {
                        let sess = self.sessions.get_mut(request_id).expect("session");
                        sess.input_hasher.update(&tid.to_le_bytes());
                    }
                    self.embeddings
                        .as_ref()
                        .expect("embeddings checked")
                        .embed_token_into(tid, &mut self.scratch.h_buf);
                }
                StageInputTokensOrHidden::FwhtWireBytes {
                    concat_bytes,
                    batch_len: bl,
                } => {
                    let stride = concat_bytes.len() / *bl;
                    let pkt_slice = &concat_bytes[step_i * stride..(step_i + 1) * stride];
                    let pkt = CompressedResidualPacket::from_wire_bytes(pkt_slice)
                        .map_err(|e| format!("invalid FWHT packet at step {step_i}: {e}"))?;
                    if pkt.orig_dim != hidden {
                        return Err(format!(
                            "FWHT packet dim {} != model hidden_size {hidden}",
                            pkt.orig_dim
                        ));
                    }
                    {
                        let sess = self.sessions.get_mut(request_id).expect("session");
                        sess.input_hasher.update(pkt_slice);
                    }
                    let decoded = FwhtErrorFeedbackCodec::decode_residual(&pkt);
                    self.scratch.h_buf[..hidden].copy_from_slice(&decoded);
                }
            }

            {
                let sess = self.sessions.get_mut(request_id).expect("session");
                Self::forward_layers_on_h_buf(
                    &self.layers,
                    local_start,
                    local_end,
                    pos,
                    self.ring_cap,
                    &mut sess.k_caches,
                    &mut sess.v_caches,
                    &mut self.scratch,
                    &self.pool,
                );
            }

            if let StageOutputAction::EmitFwhtPackets { quant_bits } = output_action {
                let sess = self.sessions.get_mut(request_id).expect("session");
                let (pkt, _) = sess.out_codec.encode_residual(&self.scratch.h_buf, quant_bits);
                let wire = pkt.to_wire_bytes();
                packet_wire_len = wire.len();
                sess.output_hasher.update(&wire);
                fwht_wire_bytes.extend_from_slice(&wire);
            }
        }

        let mut sampled_token_id = None;
        let mut is_eos = false;
        if let StageOutputAction::SampleNextToken { temperature, seed } = output_action {
            let step_seed = seed ^ ((start_pos + batch_len) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let tok = self.sample_token_with_temperature(temperature, step_seed);
            is_eos = self
                .tokenizer
                .as_ref()
                .map(|t| t.is_stop_token(tok))
                .unwrap_or(tok == self.eos_token_id);
            let sess = self.sessions.get_mut(request_id).expect("session");
            sess.output_hasher.update(&tok.to_le_bytes());
            sampled_token_id = Some(tok);
        }

        let (cumulative_input_blake3, cumulative_output_blake3) = {
            let sess = self.sessions.get_mut(request_id).expect("session");
            sess.next_pos = start_pos + batch_len;
            sess.last_active = Instant::now();
            (
                sess.input_hasher.clone().finalize_hex(),
                sess.output_hasher.clone().finalize_hex(),
            )
        };

        Ok(StageBatchExecutionOutput {
            fwht_wire_bytes,
            packet_wire_len,
            sampled_token_id,
            is_eos,
            cumulative_input_blake3,
            cumulative_output_blake3,
        })
    }

    /// Runs all hosted transformer layers `0..num_layers` on the local CLI session with zero heap
    /// allocations and without running the 151,936-row `lm_head` (saving ~50% FLOPs during prefill!).
    pub fn forward_hidden_only(&mut self, token_id: u32, pos: usize) {
        self.ensure_session_slot(LOCAL_CLI_SESSION_ID, pos == 0);
        if let Some(ref emb) = self.embeddings {
            emb.embed_token_into(token_id, &mut self.scratch.h_buf);
        }
        let num_hosted = self.layers.len();
        let sess = self
            .sessions
            .get_mut(LOCAL_CLI_SESSION_ID)
            .expect("local cli session");
        Self::forward_layers_on_h_buf(
            &self.layers,
            0,
            num_hosted,
            pos,
            self.ring_cap,
            &mut sess.k_caches,
            &mut sess.v_caches,
            &mut self.scratch,
            &self.pool,
        );
        sess.next_pos = pos + 1;
        sess.last_active = Instant::now();
    }

    pub fn sample_greedy_token(&mut self) -> u32 {
        let mut best_tok = 0u32;
        let mut best_logit = f32::NEG_INFINITY;
        for part in &self.lm_heads {
            let (tid, logit) = part.greedy_best_token_pooled(
                &self.scratch.h_buf,
                &mut self.scratch.lm_norm_buf,
                &self.pool,
            );
            if logit > best_logit {
                best_logit = logit;
                best_tok = tid;
            }
        }
        best_tok
    }

    pub fn forward_step(&mut self, token_id: u32, pos: usize, num_threads: usize) -> u32 {
        self.ensure_pool_threads(num_threads, &[], 0);
        self.forward_hidden_only(token_id, pos);
        self.sample_greedy_token()
    }

    pub fn generate_greedy(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        num_threads: usize,
    ) -> Result<(String, usize, f64), String> {
        self.generate_greedy_supervised(prompt, max_new_tokens, num_threads, None)
    }

    pub fn generate_greedy_supervised(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        num_threads: usize,
        mut supervisor: Option<&mut LinuxHardwareSupervisor>,
    ) -> Result<(String, usize, f64), String> {
        if !self.has_embeddings() || !self.has_lm_head() || self.hosted_layer_start != 0 || self.hosted_layer_end != self.total_model_layers {
            return Err(format!(
                "local full generation requires full model shards (0..{}), currently hosting {}..{}",
                self.total_model_layers, self.hosted_layer_start, self.hosted_layer_end
            ));
        }
        let prompt_ids = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| "tokenizer not loaded".to_string())?
            .encode(prompt);
        if prompt_ids.is_empty() {
            return Err("prompt produced zero BPE tokens".to_string());
        }

        if let Some(ref mut sup) = supervisor {
            let v = sup.evaluate_cycle(false);
            if !v.allow_compute {
                return Err(format!(
                    "Thermal guard paused inference ({:?})",
                    v.thermal_reading
                ));
            }
            self.ensure_pool_threads(
                v.active_threads.max(1),
                &sup.thread_plan.target_pin_cpus,
                sup.thread_plan.nice_increment,
            );
        } else {
            self.ensure_pool_threads(num_threads, &[], 0);
        }

        // Prefill: skip 151,936-row `lm_head` on all prompt tokens except the final position!
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            self.forward_hidden_only(tid, pos);
        }
        let mut next_tok = self.sample_greedy_token();

        let t_decode = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        for pos in (prompt_ids.len()..).take(max_new_tokens) {
            let stop = self
                .tokenizer
                .as_ref()
                .map(|t| t.is_stop_token(next_tok))
                .unwrap_or(next_tok == self.eos_token_id);
            if stop {
                break;
            }
            let step_t0 = Instant::now();
            generated.push(next_tok);
            if generated.len() >= max_new_tokens {
                break;
            }
            self.forward_hidden_only(next_tok, pos);
            next_tok = self.sample_greedy_token();

            if let Some(ref mut sup) = supervisor {
                let verdict = sup.evaluate_cycle(false);
                if !verdict.allow_compute {
                    break;
                }
                if verdict.cpu_limit_pct < 100 {
                    let work_ms = step_t0.elapsed().as_millis() as u64;
                    let sleep_ms = compute_duty_cycle_sleep_ms(work_ms.max(1), verdict.cpu_limit_pct);
                    if sleep_ms > 0 {
                        std::thread::sleep(Duration::from_millis(sleep_ms));
                    }
                }
            }
        }
        let elapsed_s = t_decode.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = (generated.len() as f64) / elapsed_s;
        let decoded_text = self
            .tokenizer
            .as_ref()
            .map(|t| t.decode(&generated))
            .unwrap_or_default();
        let _ = self.release_session(LOCAL_CLI_SESSION_ID);
        Ok((decoded_text, generated.len(), decode_tps))
    }
}

/// Runs a deterministic multi-thread `Q4_K x Q8_K` quantized MatMul benchmark (`1024 x 4096`,
/// `4 x 256` `Q4_K` super-blocks) over `PersistentWorkerPool` + runtime SIMD (`AVX2` / `ARM-NEON`),
/// returning `(gflops_equiv, steps_per_sec, checksum)`.
pub fn benchmark_quantized_matmul_scaling(num_threads: usize, iterations: usize) -> (f64, f64, f32) {
    let _simd_name = active_simd_backend_name();
    let in_dim = 1024usize;
    let out_dim = 4096usize;
    let row_stride = GgmlType::Q4K.row_bytes(in_dim).expect("row stride");
    let mut rng = DeterministicRng::new(0xAE74_2026);
    let mut raw_blob = vec![0u8; row_stride * out_dim];
    for chunk in raw_blob.as_chunks_mut::<144>().0 {
        let d_h = f32_to_f16_bits(0.02);
        let m_h = f32_to_f16_bits(0.005);
        chunk[0..2].copy_from_slice(&d_h.to_le_bytes());
        chunk[2..4].copy_from_slice(&m_h.to_le_bytes());
        for b in &mut chunk[4..144] {
            *b = (rng.next_u32() & 0xFF) as u8;
        }
    }
    let blob = Arc::new(raw_blob);
    let desc = TensorSliceDesc {
        ggml_type: GgmlType::Q4K,
        in_dim,
        out_dim,
        row_stride,
        offset: 0,
        len: blob.len(),
    };
    let x: Vec<f32> = (0..in_dim).map(|_| rng.next_signed_f32()).collect();
    let mut out = vec![0.0f32; out_dim];
    let pool = PersistentWorkerPool::new(num_threads.clamp(1, 128), &[], 0);

    let iters = iterations.max(1);
    let t0 = Instant::now();
    for _ in 0..iters {
        pool.execute_matvec(&desc, &blob, &x, None, &mut out);
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-6);
    let total_macs = (in_dim as f64) * (out_dim as f64) * 2.0 * (iters as f64);
    let gflops = (total_macs / secs) / 1e9;
    let steps_per_sec = (iters as f64) / secs;
    let checksum: f32 = out.iter().take(64).sum();
    (gflops, steps_per_sec, checksum)
}
