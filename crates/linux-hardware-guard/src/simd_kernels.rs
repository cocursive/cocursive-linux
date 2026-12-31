// /crates/linux-hardware-guard/src/simd_kernels.rs
// Isolated, auditable runtime-dispatched SIMD acceleration module (`AVX2 + FMA` on `x86_64`,
// `NEON` on `aarch64`) with deterministic scalar fallbacks.
// All public functions take safe fixed-size array references or length-checked slices so callers
// in `linux-compute-engine` retain `#![forbid(unsafe_code)]`.

/// Returns the active SIMD backend selected at runtime on the current CPU.
pub fn active_simd_backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "AVX2+FMA";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "AVX2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "ARM-NEON";
        }
    }
    "SCALAR"
}

/// Exact scalar reference for 32-lane `i8 * i8 -> i32` dot product.
#[inline]
pub fn dot_i8_32_scalar(a: &[i8; 32], b: &[i8; 32]) -> i32 {
    let mut sum = 0i32;
    for i in 0..32 {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

/// Computes `sum_{i=0..31} (a[i] as i32) * (b[i] as i32)` using `AVX2` (`x86_64`) or `NEON` (`aarch64`).
/// Integer accumulation is 100% bit-identical to `dot_i8_32_scalar` across all architectures.
#[inline]
pub fn simd_dot_i8_32(a: &[i8; 32], b: &[i8; 32]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` was verified dynamically and both `a` and `b` are valid 32-byte arrays.
            return unsafe { dot_i8_32_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: `neon` was verified dynamically and both `a` and `b` are valid 32-byte arrays.
            return unsafe { dot_i8_32_neon(a, b) };
        }
    }
    dot_i8_32_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_32_avx2(a: &[i8; 32], b: &[i8; 32]) -> i32 {
    use core::arch::x86_64::*;
    let a_lo = _mm_loadu_si128(a.as_ptr() as *const __m128i);
    let b_lo = _mm_loadu_si128(b.as_ptr() as *const __m128i);
    let a_hi = _mm_loadu_si128(a.as_ptr().add(16) as *const __m128i);
    let b_hi = _mm_loadu_si128(b.as_ptr().add(16) as *const __m128i);

    let a_lo_16 = _mm256_cvtepi8_epi16(a_lo);
    let b_lo_16 = _mm256_cvtepi8_epi16(b_lo);
    let a_hi_16 = _mm256_cvtepi8_epi16(a_hi);
    let b_hi_16 = _mm256_cvtepi8_epi16(b_hi);

    // `_mm256_madd_epi16` multiplies 16 pairs of i16 and sums adjacent products into 8 x i32 lanes without overflow.
    let prod_lo = _mm256_madd_epi16(a_lo_16, b_lo_16);
    let prod_hi = _mm256_madd_epi16(a_hi_16, b_hi_16);
    let sum256 = _mm256_add_epi32(prod_lo, prod_hi);

    let sum128 = _mm_add_epi32(
        _mm256_castsi256_si128(sum256),
        _mm256_extracti128_si256(sum256, 1),
    );
    let shuf64 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0b01_00_11_10));
    let shuf32 = _mm_add_epi32(shuf64, _mm_shuffle_epi32(shuf64, 0b10_11_00_01));
    _mm_cvtsi128_si32(shuf32)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_32_neon(a: &[i8; 32], b: &[i8; 32]) -> i32 {
    use core::arch::aarch64::*;
    let p0 = vmull_s8(vld1_s8(a.as_ptr()), vld1_s8(b.as_ptr()));
    let p1 = vmull_s8(vld1_s8(a.as_ptr().add(8)), vld1_s8(b.as_ptr().add(8)));
    let p2 = vmull_s8(vld1_s8(a.as_ptr().add(16)), vld1_s8(b.as_ptr().add(16)));
    let p3 = vmull_s8(vld1_s8(a.as_ptr().add(24)), vld1_s8(b.as_ptr().add(24)));

    let s01 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
    let s23 = vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));
    vaddvq_s32(vaddq_s32(s01, s23))
}

/// Scalar reference for `f32` dot product.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Runtime-dispatched `f32` dot product (`AVX2+FMA` on `x86_64`, `NEON` on `aarch64`).
#[inline]
pub fn simd_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: `avx2` + `fma` verified at runtime; slices `a` and `b` have equal length `n`.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: `neon` verified at runtime; slices `a` and `b` have equal length `n`.
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    while i + 32 <= n {
        let pa = a.as_ptr().add(i);
        let pb = b.as_ptr().add(i);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(8)), _mm256_loadu_ps(pb.add(8)), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(16)), _mm256_loadu_ps(pb.add(16)), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(24)), _mm256_loadu_ps(pb.add(24)), acc3);
        i += 32;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        i += 8;
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum256 = _mm256_add_ps(sum01, sum23);
    let sum128 = _mm_add_ps(
        _mm256_castps256_ps128(sum256),
        _mm256_extractf128_ps(sum256, 1),
    );
    let shuf64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let shuf32 = _mm_add_ss(shuf64, _mm_shuffle_ps(shuf64, shuf64, 0x55));
    let mut total = _mm_cvtss_f32(shuf32);
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);

    while i + 8 <= n {
        let pa = a.as_ptr().add(i);
        let pb = b.as_ptr().add(i);
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa), vld1q_f32(pb));
        acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4)));
        i += 8;
    }
    let mut total = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

/// Scalar Radix-4 + Radix-2 unnormalized 32-element Fast Walsh-Hadamard Transform (`h = 1, 2, 4, 8, 16`).
#[inline]
pub fn fwht_block32_unnormalized_scalar(buf: &mut [f32; 32]) {
    for step in [1usize, 4usize] {
        let span = step * 4;
        let mut base = 0usize;
        while base < 32 {
            for j in 0..step {
                let i0 = base + j;
                let i1 = i0 + step;
                let i2 = i1 + step;
                let i3 = i2 + step;
                let (x0, x1, x2, x3) = (buf[i0], buf[i1], buf[i2], buf[i3]);
                let s0 = x0 + x1;
                let d0 = x0 - x1;
                let s1 = x2 + x3;
                let d1 = x2 - x3;
                buf[i0] = s0 + s1;
                buf[i1] = d0 + d1;
                buf[i2] = s0 - s1;
                buf[i3] = d0 - d1;
            }
            base += span;
        }
    }
    for j in 0..16 {
        let a = buf[j];
        let b = buf[j + 16];
        buf[j] = a + b;
        buf[j + 16] = a - b;
    }
}

/// Scalar Radix-4 + Radix-2 orthonormal 32-element Fast Walsh-Hadamard Transform (`1 / sqrt(32)`).
#[inline]
pub fn fwht_block32_normalized_scalar(buf: &mut [f32; 32]) {
    fwht_block32_unnormalized_scalar(buf);
    let scale = 1.0 / (32.0f32).sqrt();
    for v in buf.iter_mut() {
        *v *= scale;
    }
}

/// Runtime-dispatched unnormalized 32-element Fast Walsh-Hadamard Transform (`AVX2` / `NEON`),
/// executing butterfly stages in ascending stride order (`h = 1, 2, 4, 8, 16`) so IEEE-754 results
/// are 100% `0-ULP` bit-identical (`f32::to_bits()`) to `aethermesh-core`'s scalar Radix-4 transform.
#[inline]
pub fn simd_fwht_block32_unnormalized(buf: &mut [f32; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` verified at runtime and `buf` is an exact 32-float array.
            unsafe { fwht_block32_avx2(buf, false) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: `neon` verified at runtime and `buf` is an exact 32-float array.
            unsafe { fwht_block32_neon(buf, false) };
            return;
        }
    }
    fwht_block32_unnormalized_scalar(buf);
}

/// Runtime-dispatched orthonormal 32-element Fast Walsh-Hadamard Transform (`AVX2` on `x86_64`, `NEON` on `aarch64`).
#[inline]
pub fn simd_fwht_block32_normalized(buf: &mut [f32; 32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` verified at runtime and `buf` is an exact 32-float array.
            unsafe { fwht_block32_avx2(buf, true) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: `neon` verified at runtime and `buf` is an exact 32-float array.
            unsafe { fwht_block32_neon(buf, true) };
            return;
        }
    }
    fwht_block32_normalized_scalar(buf);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht_block32_avx2(buf: &mut [f32; 32], normalize: bool) {
    use core::arch::x86_64::*;
    let p = buf.as_mut_ptr();
    let mask_h1 = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    let mask_h2 = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
    let mask_h4 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0);

    #[inline(always)]
    unsafe fn intra8_h1_h2_h4(
        v: __m256,
        mask_h1: __m256,
        mask_h2: __m256,
        mask_h4: __m256,
    ) -> __m256 {
        // Stage h = 1
        let e1 = _mm256_moveldup_ps(v);
        let o1 = _mm256_xor_ps(_mm256_movehdup_ps(v), mask_h1);
        let w1 = _mm256_add_ps(e1, o1);
        // Stage h = 2
        let e2 = _mm256_permute_ps(w1, 0b01_00_01_00);
        let o2 = _mm256_xor_ps(_mm256_permute_ps(w1, 0b11_10_11_10), mask_h2);
        let w2 = _mm256_add_ps(e2, o2);
        // Stage h = 4
        let e4 = _mm256_permute2f128_ps(w2, w2, 0x00);
        let o4 = _mm256_xor_ps(_mm256_permute2f128_ps(w2, w2, 0x11), mask_h4);
        _mm256_add_ps(e4, o4)
    }

    let w0 = intra8_h1_h2_h4(_mm256_loadu_ps(p), mask_h1, mask_h2, mask_h4);
    let w1 = intra8_h1_h2_h4(_mm256_loadu_ps(p.add(8)), mask_h1, mask_h2, mask_h4);
    let w2 = intra8_h1_h2_h4(_mm256_loadu_ps(p.add(16)), mask_h1, mask_h2, mask_h4);
    let w3 = intra8_h1_h2_h4(_mm256_loadu_ps(p.add(24)), mask_h1, mask_h2, mask_h4);

    // Stage h = 8
    let u0 = _mm256_add_ps(w0, w1);
    let u1 = _mm256_sub_ps(w0, w1);
    let u2 = _mm256_add_ps(w2, w3);
    let u3 = _mm256_sub_ps(w2, w3);

    // Stage h = 16
    let mut r0 = _mm256_add_ps(u0, u2);
    let mut r1 = _mm256_add_ps(u1, u3);
    let mut r2 = _mm256_sub_ps(u0, u2);
    let mut r3 = _mm256_sub_ps(u1, u3);

    if normalize {
        let scale = _mm256_set1_ps(1.0 / (32.0f32).sqrt());
        r0 = _mm256_mul_ps(r0, scale);
        r1 = _mm256_mul_ps(r1, scale);
        r2 = _mm256_mul_ps(r2, scale);
        r3 = _mm256_mul_ps(r3, scale);
    }

    _mm256_storeu_ps(p, r0);
    _mm256_storeu_ps(p.add(8), r1);
    _mm256_storeu_ps(p.add(16), r2);
    _mm256_storeu_ps(p.add(24), r3);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fwht_block32_neon(buf: &mut [f32; 32], normalize: bool) {
    use core::arch::aarch64::*;
    // Stages h = 1 and h = 2 (ascending stride order matching scalar Radix-4 bit-for-bit)
    for base in (0..32).step_by(4) {
        let (u0, u1, u2, u3) = (buf[base], buf[base + 1], buf[base + 2], buf[base + 3]);
        let s0 = u0 + u1;
        let d0 = u0 - u1;
        let s1 = u2 + u3;
        let d1 = u2 - u3;
        buf[base] = s0 + s1;
        buf[base + 1] = d0 + d1;
        buf[base + 2] = s0 - s1;
        buf[base + 3] = d0 - d1;
    }
    let p = buf.as_mut_ptr();
    // Stages h = 4 and h = 8 across 4-float NEON registers
    for base in [0usize, 16] {
        let x0 = vld1q_f32(p.add(base));
        let x1 = vld1q_f32(p.add(base + 4));
        let x2 = vld1q_f32(p.add(base + 8));
        let x3 = vld1q_f32(p.add(base + 12));
        let s0 = vaddq_f32(x0, x1);
        let d0 = vsubq_f32(x0, x1);
        let s1 = vaddq_f32(x2, x3);
        let d1 = vsubq_f32(x2, x3);
        vst1q_f32(p.add(base), vaddq_f32(s0, s1));
        vst1q_f32(p.add(base + 4), vaddq_f32(d0, d1));
        vst1q_f32(p.add(base + 8), vsubq_f32(s0, s1));
        vst1q_f32(p.add(base + 12), vsubq_f32(d0, d1));
    }
    // Stage h = 16 (+ optional `1 / sqrt(32)` normalization)
    let scale_v = vdupq_n_f32(1.0 / (32.0f32).sqrt());
    for k in (0..16).step_by(4) {
        let lo = vld1q_f32(p.add(k));
        let hi = vld1q_f32(p.add(k + 16));
        let mut r_lo = vaddq_f32(lo, hi);
        let mut r_hi = vsubq_f32(lo, hi);
        if normalize {
            r_lo = vmulq_f32(r_lo, scale_v);
            r_hi = vmulq_f32(r_hi, scale_v);
        }
        vst1q_f32(p.add(k), r_lo);
        vst1q_f32(p.add(k + 16), r_hi);
    }
}
