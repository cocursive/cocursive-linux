// /crates/linux-compute-engine/src/fwht_split.rs
#![forbid(unsafe_code)]

use linux_crypto_trust::blake3_pure::bytes_to_hex;
use linux_hardware_guard::simd_kernels::{
    simd_fwht_block32_normalized, simd_fwht_block32_unnormalized,
};
use serde::{Deserialize, Serialize};

pub const DETERMINISTIC_SEED: u64 = 0xAE74_2026;
pub const BLOCK_SIZE: usize = 32;
pub const QWEN_05B_HIDDEN: usize = 896;
pub const IMMUTABLE_ANCHOR_MIN_COSINE: f32 = 0.965;

/// Bit-identical SplitMix64 + Xoshiro256** PRNG matching `aethermesh-core`.
#[derive(Clone, Debug)]
pub struct DeterministicRng {
    state: [u64; 4],
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [0u64; 4];
        for slot in &mut state {
            *slot = Self::splitmix64(&mut sm);
        }
        Self { state }
    }

    #[inline]
    fn splitmix64(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[1].wrapping_mul(5))
            .rotate_left(7)
            .wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    pub fn next_signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    #[inline]
    pub fn next_gaussian_f32(&mut self) -> f32 {
        let mut acc = 0.0f32;
        for _ in 0..12 {
            acc += self.next_f32();
        }
        acc - 6.0
    }

    #[inline]
    pub fn next_range_usize(&mut self, low: usize, high: usize) -> usize {
        if high <= low {
            return low;
        }
        let span = (high - low) as u64;
        low + ((self.next_u64() % span) as usize)
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    if norm_a <= 1e-24 || norm_b <= 1e-24 {
        return 0.0;
    }
    let denom = (norm_a.sqrt() * norm_b.sqrt()).max(1e-24);
    ((dot / denom) as f32).clamp(-1.0, 1.0)
}

pub fn generate_outlier_residual(
    rng: &mut DeterministicRng,
    dim: usize,
    outlier_fraction: f32,
    outlier_scale: f32,
) -> Vec<f32> {
    let mut vec = Vec::with_capacity(dim);
    for _ in 0..dim {
        vec.push(rng.next_gaussian_f32());
    }
    if dim > 0 && outlier_fraction > 0.0 {
        let outlier_count = ((dim as f32) * outlier_fraction).round().max(1.0) as usize;
        let stride = (dim / outlier_count.max(1)).max(1);
        let offset = rng.next_range_usize(0, stride);
        for k in 0..outlier_count.min(dim) {
            let idx = (offset + k * stride) % dim;
            let sign = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
            vec[idx] = sign * outlier_scale * (0.9 + 0.2 * rng.next_f32());
        }
    }
    vec
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantBits {
    Bits2 = 2,
    Bits4 = 4,
    Bits6 = 6,
    Bits8 = 8,
}

impl QuantBits {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(bits: u8) -> Option<Self> {
        match bits {
            2 => Some(QuantBits::Bits2),
            4 => Some(QuantBits::Bits4),
            6 => Some(QuantBits::Bits6),
            8 => Some(QuantBits::Bits8),
            _ => None,
        }
    }

    pub fn snap_from_f32(val: f32) -> Self {
        if val < 3.0 {
            QuantBits::Bits2
        } else if val < 5.0 {
            QuantBits::Bits4
        } else if val < 7.0 {
            QuantBits::Bits6
        } else {
            QuantBits::Bits8
        }
    }

    #[inline]
    pub fn levels(self) -> u8 {
        ((1u16 << (self as u8)) - 1) as u8
    }

    #[inline]
    pub fn packed_bytes_per_block(self) -> usize {
        (BLOCK_SIZE * (self as usize)) / 8
    }
}

#[inline]
pub fn dyadic_block_dim(orig_dim: usize) -> usize {
    orig_dim.max(1).div_ceil(BLOCK_SIZE) * BLOCK_SIZE
}

pub fn dyadic_fwht_inplace(buf: &mut [f32]) {
    let total = buf.len();
    debug_assert!(total.is_multiple_of(BLOCK_SIZE));
    let mut offset = 0usize;
    while offset < total {
        let rem = total - offset;
        let seg = 1usize << (usize::BITS - 1 - rem.leading_zeros());
        fwht_inplace(&mut buf[offset..offset + seg]);
        offset += seg;
    }
}

pub fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    if n == 32 {
        let block: &mut [f32; 32] = buf.try_into().expect("exact 32-lane block");
        simd_fwht_block32_normalized(block);
        return;
    }
    let norm = 1.0 / (n as f32).sqrt();
    // Execute the inner 5 butterfly stages (`s = 1, 2, 4, 8, 16`) via 0-ULP bit-exact `AVX2`/`NEON`
    // across all 32-float sub-blocks when `n >= 64` (covers `128, 256, 512, 1024`).
    let mut s = if n >= 64 {
        for block in buf.as_chunks_mut::<32>().0 {
            simd_fwht_block32_unnormalized(block);
        }
        32usize
    } else {
        1usize
    };
    while s * 4 <= n {
        let step4 = s * 4;
        let gain = if step4 == n { norm } else { 1.0 };
        let mut base = 0usize;
        while base < n {
            for off in 0..s {
                let (i0, i1, i2, i3) = (base + off, base + off + s, base + off + 2 * s, base + off + 3 * s);
                let (a0, a1) = (buf[i0] + buf[i1], buf[i0] - buf[i1]);
                let (a2, a3) = (buf[i2] + buf[i3], buf[i2] - buf[i3]);
                buf[i0] = (a0 + a2) * gain;
                buf[i1] = (a1 + a3) * gain;
                buf[i2] = (a0 - a2) * gain;
                buf[i3] = (a1 - a3) * gain;
            }
            base += step4;
        }
        s = step4;
    }
    if s < n {
        let mut base = 0usize;
        while base < n {
            for off in 0..s {
                let (u, v) = (buf[base + off], buf[base + off + s]);
                buf[base + off] = (u + v) * norm;
                buf[base + off + s] = (u - v) * norm;
            }
            base += s * 2;
        }
    }
}

#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant != 0 { 0 } else { sign | 0x7BFF };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7BFF;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shift = (14 - half_exp) as u32;
        let sub_mant = (((mant | 0x0080_0000) + (1u32 << (shift - 1))) >> shift) as u16;
        return sign | sub_mant.min(0x03FF);
    }
    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if rounded >= 0x0080_0000 {
        return if half_exp + 1 >= 31 {
            sign | 0x7BFF
        } else {
            sign | (((half_exp + 1) as u16) << 10)
        };
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
pub fn f16_bits_to_f32(half: u16) -> f32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let exp = ((half >> 10) & 0x1F) as u32;
    let mant = (half & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let (mut m, mut e) = (mant, -14i32);
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | ((15 + 127) << 23) | (0x03FFu32 << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompressedResidualPacket {
    pub orig_dim: usize,
    pub padded_dim: usize,
    pub bits: QuantBits,
    pub block_mins: Vec<f32>,
    pub block_scales: Vec<f32>,
    pub packed_payload: Vec<u8>,
}

impl CompressedResidualPacket {
    pub fn wire_bytes(&self) -> usize {
        8 + self.block_mins.len() * 4 + self.packed_payload.len()
    }

    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let num_blocks = self.block_mins.len();
        let mut out = Vec::with_capacity(self.wire_bytes());
        out.extend_from_slice(&(self.orig_dim as u32).to_le_bytes());
        out.push(self.bits.as_u8());
        out.push(1u8);
        out.extend_from_slice(&(num_blocks as u16).to_le_bytes());
        for (&mn, &sc) in self.block_mins.iter().zip(self.block_scales.iter()) {
            out.extend_from_slice(&f32_to_f16_bits(mn).to_le_bytes());
            out.extend_from_slice(&f32_to_f16_bits(sc).to_le_bytes());
        }
        out.extend_from_slice(&self.packed_payload);
        out
    }

    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 8 {
            return Err("packet shorter than 8-byte header");
        }
        let orig_dim = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        if orig_dim == 0 || orig_dim > (1 << 20) {
            return Err("invalid orig_dim in packet header");
        }
        let bits = QuantBits::from_u8(bytes[4]).ok_or("unsupported quantization bit width")?;
        let num_blocks = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let padded_dim = dyadic_block_dim(orig_dim);
        if num_blocks * BLOCK_SIZE != padded_dim {
            return Err("block count mismatch against dyadic Hadamard dimension");
        }
        let expected = 8 + num_blocks * (4 + bits.packed_bytes_per_block());
        if bytes.len() != expected {
            return Err("packet byte length does not match header geometry");
        }
        let mut block_mins = Vec::with_capacity(num_blocks);
        let mut block_scales = Vec::with_capacity(num_blocks);
        let mut cursor = 8usize;
        for _ in 0..num_blocks {
            block_mins.push(f16_bits_to_f32(u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]])));
            block_scales.push(f16_bits_to_f32(u16::from_le_bytes([bytes[cursor + 2], bytes[cursor + 3]])));
            cursor += 4;
        }
        Ok(Self {
            orig_dim,
            padded_dim,
            bits,
            block_mins,
            block_scales,
            packed_payload: bytes[cursor..].to_vec(),
        })
    }
}

pub fn estimate_packet_wire_bytes(orig_dim: usize, bits: QuantBits) -> usize {
    let num_blocks = dyadic_block_dim(orig_dim) / BLOCK_SIZE;
    8 + num_blocks * (4 + bits.packed_bytes_per_block())
}

#[inline]
fn pack_block_codes(codes: &[u8; BLOCK_SIZE], bits: QuantBits, out: &mut Vec<u8>) {
    let b = bits.as_u8() as u32;
    let mask = (1u32 << b) - 1;
    let n_bytes = (b as usize) / 2;
    for q in codes.as_chunks::<4>().0 {
        let acc = ((q[0] as u32) & mask)
            | (((q[1] as u32) & mask) << b)
            | (((q[2] as u32) & mask) << (2 * b))
            | (((q[3] as u32) & mask) << (3 * b));
        out.extend_from_slice(&acc.to_le_bytes()[..n_bytes]);
    }
}

#[inline]
fn unpack_block_codes(packed: &[u8], bits: QuantBits) -> [u8; BLOCK_SIZE] {
    let mut codes = [0u8; BLOCK_SIZE];
    let b = bits.as_u8() as u32;
    let mask = (1u32 << b) - 1;
    let n_bytes = (b as usize) / 2;
    for (i, chunk) in packed.chunks_exact(n_bytes).take(8).enumerate() {
        let mut raw = [0u8; 4];
        raw[..n_bytes].copy_from_slice(chunk);
        let acc = u32::from_le_bytes(raw);
        let base = i * 4;
        codes[base] = (acc & mask) as u8;
        codes[base + 1] = ((acc >> b) & mask) as u8;
        codes[base + 2] = ((acc >> (2 * b)) & mask) as u8;
        codes[base + 3] = ((acc >> (3 * b)) & mask) as u8;
    }
    codes
}

#[derive(Clone, Debug)]
pub struct FwhtErrorFeedbackCodec {
    orig_dim: usize,
    beta: f32,
    error_buf: Vec<f32>,
    prev_input: Vec<f32>,
}

impl FwhtErrorFeedbackCodec {
    pub fn new(orig_dim: usize, beta: f32) -> Self {
        let dim = orig_dim.max(1);
        Self {
            orig_dim: dim,
            beta: beta.clamp(0.0, 0.98),
            error_buf: vec![0.0; dim],
            prev_input: vec![0.0; dim],
        }
    }

    #[inline]
    pub fn beta(&self) -> f32 {
        self.beta
    }

    #[inline]
    pub fn set_beta(&mut self, beta: f32) {
        if beta.is_finite() {
            self.beta = beta.clamp(0.0, 0.98);
        }
    }

    pub fn encode_residual(
        &mut self,
        delta_h: &[f32],
        bits: QuantBits,
    ) -> (CompressedResidualPacket, Vec<f32>) {
        assert_eq!(delta_h.len(), self.orig_dim);
        let padded_dim = dyadic_block_dim(self.orig_dim);
        let num_blocks = padded_dim / BLOCK_SIZE;

        let mut work = vec![0.0f32; padded_dim];
        for i in 0..self.orig_dim {
            let x = delta_h[i];
            let p = self.prev_input[i];
            let w = if x * p > 0.0 {
                let ax = x.abs();
                ax / (ax + 1.25 * (x - p).abs() + 1e-7)
            } else {
                0.0
            };
            let u_val = x + (self.beta * w) * self.error_buf[i];
            self.prev_input[i] = x;
            self.error_buf[i] = u_val;
            work[i] = u_val;
        }

        dyadic_fwht_inplace(&mut work);

        let levels_f = bits.levels() as f32;
        let mut block_mins = Vec::with_capacity(num_blocks);
        let mut block_scales = Vec::with_capacity(num_blocks);
        let mut packed_payload = Vec::with_capacity(num_blocks * bits.packed_bytes_per_block());

        for slice in work.as_chunks_mut::<BLOCK_SIZE>().0 {
            let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
            for &x in slice.iter() {
                mn = mn.min(x);
                mx = mx.max(x);
            }
            let mn = f16_bits_to_f32(f32_to_f16_bits(mn));
            let range = (mx - mn).max(0.0);
            let scale = f16_bits_to_f32(f32_to_f16_bits(if range > 1e-7 {
                range / levels_f
            } else {
                0.0
            }));
            let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

            let mut codes = [0u8; BLOCK_SIZE];
            for (k, slot) in slice.iter_mut().enumerate() {
                let q = if scale > 0.0 {
                    ((*slot - mn) * inv_scale).round().clamp(0.0, levels_f) as u8
                } else {
                    0u8
                };
                codes[k] = q;
                *slot = mn + (q as f32) * scale;
            }
            block_mins.push(mn);
            block_scales.push(scale);
            pack_block_codes(&codes, bits, &mut packed_payload);
        }

        dyadic_fwht_inplace(&mut work);
        work.truncate(self.orig_dim);
        for i in 0..self.orig_dim {
            self.error_buf[i] -= work[i];
        }

        (
            CompressedResidualPacket {
                orig_dim: self.orig_dim,
                padded_dim,
                bits,
                block_mins,
                block_scales,
                packed_payload,
            },
            work,
        )
    }

    pub fn decode_residual(packet: &CompressedResidualPacket) -> Vec<f32> {
        let stride = packet.bits.packed_bytes_per_block();
        let mut work = vec![0.0f32; packet.padded_dim];
        for (blk, dst) in work.as_chunks_mut::<BLOCK_SIZE>().0.iter_mut().enumerate() {
            let (mn, sc) = (packet.block_mins[blk], packet.block_scales[blk]);
            let codes = unpack_block_codes(
                &packet.packed_payload[blk * stride..(blk + 1) * stride],
                packet.bits,
            );
            for k in 0..BLOCK_SIZE {
                dst[k] = mn + (codes[k] as f32) * sc;
            }
        }
        dyadic_fwht_inplace(&mut work);
        work.truncate(packet.orig_dim);
        work
    }
}

// ============================================================================
// EXACT SERVER-COMPATIBLE SPLIT-CHALLENGE & `/ws/signal` QUORUM PROOF KERNELS
// ============================================================================

pub fn deterministic_challenge_shard(layer_index: usize) -> [u8; 4096] {
    let mut arr = [0u8; 4096];
    let prod = ((layer_index as u32).wrapping_add(1)).wrapping_mul(0x9E37_79B1);
    let mut x: u32 = 0xAE74_2026 ^ prod;
    for slot in &mut arr {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *slot = (x & 0xFF) as u8;
    }
    arr
}

pub fn deterministic_challenge_input(challenge_seed: u32) -> Vec<f32> {
    let mut x = challenge_seed ^ 0xA5A5_5A5A;
    if x == 0 {
        x = 0xAE74_2026;
    }
    let mut out = Vec::with_capacity(QWEN_05B_HIDDEN);
    for _ in 0..QWEN_05B_HIDDEN {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let norm = ((x & 0xFFFF) as f32) * (1.0 / 32768.0) - 1.0;
        out.push(norm);
    }
    out
}

pub fn compute_expected_layer_delta(challenge_seed: u32, layer_index: usize) -> Vec<f32> {
    let h_in = deterministic_challenge_input(challenge_seed);
    let weights = deterministic_challenge_shard(layer_index);
    let dim = QWEN_05B_HIDDEN;
    let shard_len = weights.len();
    let mut delta_out = vec![0.0f32; dim];
    for i in 0..dim {
        let w_a = (weights[i % shard_len] as i8 as f32) * (1.0 / 128.0);
        let w_b = (weights[(i * 7 + 13) % shard_len] as i8 as f32) * (1.0 / 128.0);
        let neighbor = h_in[(i + 1) % dim];
        let gated = (h_in[i] * w_a + neighbor * w_b).tanh();
        let gain = if i % 100 == 7 { 14.0 } else { 0.45 };
        delta_out[i] = gated * gain;
    }
    delta_out
}

pub fn derive_ws_quorum_challenge(peer_id: &str) -> (u32, usize) {
    let mut h: u32 = 0x811C_9DC5;
    for &b in b"cocursive:ws_quorum:v1:"
        .iter()
        .chain(peer_id.as_bytes().iter())
    {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    let seed = if h == 0 { 0xAE74_2026 } else { h };
    let layer_index = (seed as usize) % 24;
    (seed, layer_index)
}

/// Generates the 4-bit FWHT quorum compute proof hex required by `/ws/signal` active workers.
pub fn build_ws_quorum_compute_proof_hex(peer_id: &str) -> (String, f32) {
    let (seed, layer_index) = derive_ws_quorum_challenge(peer_id);
    let (hex, _wire_len, cos) = execute_split_challenge(seed, layer_index, 4, 0.15);
    (hex, cos)
}

/// Executes a `GET /api/miner/split-challenge` job and returns `(wire_hex, wire_bytes_len, local_cosine)`.
pub fn execute_split_challenge(
    challenge_seed: u32,
    layer_index: usize,
    quant_bits: u8,
    error_beta: f32,
) -> (String, usize, f32) {
    let bits = match QuantBits::from_u8(quant_bits) {
        Some(QuantBits::Bits6) => QuantBits::Bits6,
        Some(QuantBits::Bits8) => QuantBits::Bits8,
        _ => QuantBits::Bits4,
    };
    let delta = compute_expected_layer_delta(challenge_seed, layer_index);
    let mut codec = FwhtErrorFeedbackCodec::new(QWEN_05B_HIDDEN, error_beta);
    let (pkt, recon) = codec.encode_residual(&delta, bits);
    let cos = cosine_similarity(&delta, &recon);
    let wire = pkt.to_wire_bytes();
    let hex = bytes_to_hex(&wire);
    (hex, wire.len(), cos)
}
