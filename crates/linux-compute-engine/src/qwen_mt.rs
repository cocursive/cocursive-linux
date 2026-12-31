// /crates/linux-compute-engine/src/qwen_mt.rs
#![forbid(unsafe_code)]

use crate::fwht_split::{f16_bits_to_f32, f32_to_f16_bits, DeterministicRng};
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
        if !ne0.is_multiple_of(blk) {
            return Err(format!("dimension {ne0} not divisible by block {blk}"));
        }
        Ok((ne0 / blk) * self.block_bytes())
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
        for _ in 0..threads {
            worker_matvec_outs.push(Mutex::new(Vec::with_capacity(4096)));
            worker_argmax_outs.push(Mutex::new((0u32, f32::NEG_INFINITY)));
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
        let ggml_type =
            GgmlType::from_u32(u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]))?;
        let data_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let row_bytes = ggml_type.row_bytes(hidden_size)?;
        if vocab_size * row_bytes != data_len || bytes.len() != 24 + data_len {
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
            let row_stride = ggml_type.row_bytes(in_dim)?;
            if row_stride * out_dim != len || offset + len > bytes.len() {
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

        let decode_1d = |d: &TensorSliceDesc| -> Vec<f32> {
            let mut v = vec![0.0f32; d.in_dim * d.out_dim];
            dequantize_row(d.ggml_type, &bytes[d.offset..d.offset + d.len], &mut v);
            v
        };

        let attn_norm = decode_1d(&descs[0]);
        let attn_q_bias = Arc::new(decode_1d(&descs[2]));
        let attn_k_bias = Arc::new(decode_1d(&descs[4]));
        let attn_v_bias = Arc::new(decode_1d(&descs[6]));
        let ffn_norm = decode_1d(&descs[8]);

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
        let rms_norm_eps = f32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let ggml_type = GgmlType::from_u32(rd_u32(32))?;
        let slice_len = rd_u32(36) as usize;
        let norm_bytes = hidden_size * 4;
        let rows = vocab_end.saturating_sub(vocab_start);
        let row_stride = ggml_type.row_bytes(hidden_size)?;
        if row_stride * rows != slice_len || bytes.len() != 40 + norm_bytes + slice_len {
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
        let raw: RawTokenizerJson = serde_json::from_slice(bytes)
            .map_err(|e| format!("failed parsing tokenizer.json: {e}"))?;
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

#[derive(Deserialize)]
struct OptionalLocalManifest {
    #[serde(default)]
    config: Option<OptionalManifestConfig>,
}

#[derive(Deserialize)]
struct OptionalManifestConfig {
    #[serde(default)]
    num_layers: Option<usize>,
}

/// Multi-threaded native Linux Qwen/Transformer runtime backed by a `PersistentWorkerPool`,
/// pre-allocated scratch buffers, dynamic multi-model layer discovery (0.5B..32B+), and
/// `LinuxHardwareSupervisor` RAM/thermal enforcement.
pub struct MultiThreadQwenEngine {
    embeddings: QwenEmbeddings,
    layers: Vec<QwenLayerWeights>,
    lm_heads: Vec<PartitionedLmHead>,
    pub tokenizer: QwenBpeTokenizer,
    ring_cap: usize,
    k_caches: Vec<Vec<u16>>,
    v_caches: Vec<Vec<u16>>,
    scratch: QwenScratchBuffers,
    pool: PersistentWorkerPool,
    _ram_lease: Option<ResidentLease>,
}

impl MultiThreadQwenEngine {
    pub fn load_from_shards_dir(shards_dir: &Path, ring_cap: usize) -> Result<Self, String> {
        Self::load_from_shards_dir_supervised(shards_dir, ring_cap, None)
    }

    pub fn load_from_shards_dir_supervised(
        shards_dir: &Path,
        ring_cap: usize,
        supervisor: Option<&LinuxHardwareSupervisor>,
    ) -> Result<Self, String> {
        let expected_layers_hint = fs::read_to_string(shards_dir.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<OptionalLocalManifest>(&s).ok())
            .and_then(|m| m.config)
            .and_then(|c| c.num_layers);

        let max_scan_layers = expected_layers_hint
            .unwrap_or(MAX_DYNAMIC_MODEL_LAYERS)
            .clamp(1, MAX_DYNAMIC_MODEL_LAYERS);

        // Pre-scan byte sizes BEFORE loading into RAM so `ResidentMemoryMeter` prevents OOM!
        let mut total_disk_bytes = fs::metadata(shards_dir.join("embed_tokens.bin"))
            .map_err(|e| format!("missing embed_tokens.bin in {}: {e}", shards_dir.display()))?
            .len();

        let mut layer_paths = Vec::new();
        for l in 0..max_scan_layers {
            let fname = format!("layer_{l:02}.bin");
            let p = shards_dir.join(&fname);
            if !p.exists() {
                if l == 0 {
                    return Err(format!("missing layer_00.bin in {}", shards_dir.display()));
                }
                if let Some(exp) = expected_layers_hint {
                    if l < exp {
                        return Err(format!(
                            "incomplete shard set: manifest specifies {exp} layers, but {fname} is missing"
                        ));
                    }
                }
                break;
            }
            total_disk_bytes = total_disk_bytes
                .saturating_add(fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
            layer_paths.push((fname, p));
        }

        let mut lm_head_paths = Vec::new();
        for part in 0..MAX_DYNAMIC_LMHEAD_PARTS {
            let fname = format!("norm_lm_head_part{part}.bin");
            let p = shards_dir.join(&fname);
            if !p.exists() {
                break;
            }
            total_disk_bytes = total_disk_bytes
                .saturating_add(fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
            lm_head_paths.push((fname, p));
        }
        if lm_head_paths.is_empty() {
            return Err("no norm_lm_head_part*.bin files found in shards directory".to_string());
        }

        let cap = ring_cap.max(64);
        // Reserve shard bytes + ~32 MiB KV/scratch allowance inside `ResidentMemoryMeter`
        let ram_lease = if let Some(sup) = supervisor {
            let meter = sup.memory_meter();
            let est_bytes = (total_disk_bytes as usize).saturating_add(32 * 1024 * 1024);
            Some(meter.try_acquire(est_bytes)?)
        } else {
            None
        };

        let emb_bytes = fs::read(shards_dir.join("embed_tokens.bin"))
            .map_err(|e| format!("read embed_tokens.bin: {e}"))?;
        let embeddings = QwenEmbeddings::from_shard_bytes(emb_bytes)?;

        let mut layers = Vec::with_capacity(layer_paths.len());
        for (fname, p) in layer_paths {
            let lb = fs::read(&p).map_err(|e| format!("read {fname}: {e}"))?;
            layers.push(QwenLayerWeights::from_shard_bytes(lb)?);
        }

        let mut lm_heads = Vec::with_capacity(lm_head_paths.len());
        for (fname, p) in lm_head_paths {
            let pb = fs::read(&p).map_err(|e| format!("read {fname}: {e}"))?;
            lm_heads.push(PartitionedLmHead::from_shard_bytes(pb)?);
        }

        let tok_bytes = fs::read(shards_dir.join("tokenizer.json"))
            .map_err(|e| format!("missing tokenizer.json: {e}"))?;
        let tokenizer = QwenBpeTokenizer::from_json_bytes(&tok_bytes)?;

        let hidden = layers[0].hidden_size;
        let inter = layers[0].intermediate_size;
        let kv_dim = layers[0].num_kv_heads * layers[0].head_dim;
        let k_caches = vec![vec![0u16; cap * kv_dim]; layers.len()];
        let v_caches = vec![vec![0u16; cap * kv_dim]; layers.len()];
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
            embeddings,
            layers,
            lm_heads,
            tokenizer,
            ring_cap: cap,
            k_caches,
            v_caches,
            scratch,
            pool,
            _ram_lease: ram_lease,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn ensure_pool_threads(&mut self, num_threads: usize, pin_cpus: &[usize], nice_inc: i32) {
        let wanted = num_threads.clamp(1, 128);
        if !self.pool.matches_config(wanted, pin_cpus, nice_inc) {
            self.pool = PersistentWorkerPool::new(wanted, pin_cpus, nice_inc);
        }
    }

    /// Runs all transformer layers `0..num_layers` with zero heap allocations and without running
    /// the 151,936-row `lm_head` (saving ~50% FLOPs during prompt prefill!).
    pub fn forward_hidden_only(&mut self, token_id: u32, pos: usize) {
        let hidden = self.layers[0].hidden_size;
        let inter = self.layers[0].intermediate_size;
        let kv_dim = self.layers[0].num_kv_heads * self.layers[0].head_dim;

        self.embeddings
            .embed_token_into(token_id, &mut self.scratch.h_buf);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            rms_norm_into(
                &self.scratch.h_buf,
                &layer.attn_norm,
                layer.rms_norm_eps,
                &mut self.scratch.norm_buf,
            );

            self.pool.execute_matvec(
                &layer.attn_q_w,
                &layer.blob,
                &self.scratch.norm_buf,
                Some(&layer.attn_q_bias),
                &mut self.scratch.q_buf,
            );
            self.pool.execute_matvec(
                &layer.attn_k_w,
                &layer.blob,
                &self.scratch.norm_buf,
                Some(&layer.attn_k_bias),
                &mut self.scratch.k_buf,
            );
            self.pool.execute_matvec(
                &layer.attn_v_w,
                &layer.blob,
                &self.scratch.norm_buf,
                Some(&layer.attn_v_bias),
                &mut self.scratch.v_buf,
            );

            apply_rope(
                &mut self.scratch.q_buf,
                layer.num_q_heads,
                layer.head_dim,
                pos,
                &layer.rope_inv_freq,
            );
            apply_rope(
                &mut self.scratch.k_buf,
                layer.num_kv_heads,
                layer.head_dim,
                pos,
                &layer.rope_inv_freq,
            );

            let slot = (pos % self.ring_cap) * kv_dim;
            for i in 0..kv_dim {
                self.k_caches[l_idx][slot + i] = f32_to_f16_bits(self.scratch.k_buf[i]);
                self.v_caches[l_idx][slot + i] = f32_to_f16_bits(self.scratch.v_buf[i]);
            }

            let q_per_kv = (layer.num_q_heads / layer.num_kv_heads.max(1)).max(1);
            let hd = layer.head_dim;
            let scale = 1.0 / (hd as f32).sqrt();
            let win_start = (pos + 1).saturating_sub(self.ring_cap);
            let win_len = (pos + 1) - win_start;

            for qh in 0..layer.num_q_heads {
                let kvh = (qh / q_per_kv).min(layer.num_kv_heads - 1);
                let q_head = &self.scratch.q_buf[qh * hd..(qh + 1) * hd];
                let kv_off = kvh * hd;

                let mut max_s = f32::NEG_INFINITY;
                for (si, score_slot) in self.scratch.scores[..win_len].iter_mut().enumerate() {
                    let sb = ((win_start + si) % self.ring_cap) * kv_dim + kv_off;
                    let ks = &self.k_caches[l_idx][sb..sb + hd];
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
                for score_slot in &mut self.scratch.scores[..win_len] {
                    let w = (*score_slot - max_s).exp();
                    *score_slot = w;
                    sum_e += w;
                }
                let inv_e = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                let out_h = &mut self.scratch.attn_concat[qh * hd..(qh + 1) * hd];
                out_h.fill(0.0);
                for (si, &sc_val) in self.scratch.scores[..win_len].iter().enumerate() {
                    let prob = sc_val * inv_e;
                    let sb = ((win_start + si) % self.ring_cap) * kv_dim + kv_off;
                    let vs = &self.v_caches[l_idx][sb..sb + hd];
                    for d in 0..hd {
                        out_h[d] += prob * f16_bits_to_f32(vs[d]);
                    }
                }
            }

            self.pool.execute_matvec(
                &layer.attn_out_w,
                &layer.blob,
                &self.scratch.attn_concat,
                None,
                &mut self.scratch.attn_proj,
            );
            for i in 0..hidden {
                self.scratch.h_buf[i] += self.scratch.attn_proj[i];
            }

            rms_norm_into(
                &self.scratch.h_buf,
                &layer.ffn_norm,
                layer.rms_norm_eps,
                &mut self.scratch.norm_buf,
            );
            self.pool.execute_matvec(
                &layer.ffn_gate_w,
                &layer.blob,
                &self.scratch.norm_buf,
                None,
                &mut self.scratch.gate_buf,
            );
            self.pool.execute_matvec(
                &layer.ffn_up_w,
                &layer.blob,
                &self.scratch.norm_buf,
                None,
                &mut self.scratch.up_buf,
            );
            for r in 0..inter {
                let g = self.scratch.gate_buf[r];
                self.scratch.gate_buf[r] = (g / (1.0 + (-g).exp())) * self.scratch.up_buf[r];
            }
            self.pool.execute_matvec(
                &layer.ffn_down_w,
                &layer.blob,
                &self.scratch.gate_buf,
                None,
                &mut self.scratch.mlp_down,
            );
            for i in 0..hidden {
                self.scratch.h_buf[i] += self.scratch.mlp_down[i];
            }
        }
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
        let prompt_ids = self.tokenizer.encode(prompt);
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
            if next_tok == self.tokenizer.eos_token_id {
                break;
            }
            let step_t0 = Instant::now();
            generated.push(next_tok);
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
        Ok((
            self.tokenizer.decode(&generated),
            generated.len(),
            decode_tps,
        ))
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
