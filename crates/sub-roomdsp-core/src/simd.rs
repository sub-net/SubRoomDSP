//! Portable SIMD primitives with zero-`unsafe` scalar fallbacks.
//!
//! When `--features simd` is disabled, every helper compiles under
//! `#![forbid(unsafe_code)]` portable scalar Rust.
//! When enabled:
//! - `x86_64` + `std`: runtime dispatch across AVX-512F, AVX2, SSE4.2, SSE4.1, SSE2
//! - `x86_64` `no_std`: compile-time kernels gated on `target_feature = "sse2"`
//! - `aarch64`: NEON (`target_feature = "neon"`)
//! - `wasm32`: SIMD128 (`target_feature = "simd128"`)
//!
//! Float reductions keep left-to-right scalar order so results stay bit-exact
//! versus the scalar reference (no FMA contraction).

/// Cached x86 SIMD ISA level: 2=SSE2, 3=AVX2, 4=AVX-512F.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
pub(crate) fn x86_isa_level() -> u8 {
    #[cfg(feature = "std")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static LEVEL: AtomicU8 = AtomicU8::new(0);
        let cached = LEVEL.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        let detected = if has_avx512f() {
            4
        } else if has_avx2() {
            3
        } else {
            2
        };
        LEVEL.store(detected, Ordering::Relaxed);
        detected
    }
    #[cfg(not(feature = "std"))]
    {
        if has_avx512f() {
            4
        } else if has_avx2() {
            3
        } else {
            2
        }
    }
}

/// Element-wise dot product matching strict left-to-right scalar accumulation order.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        match x86_isa_level() {
            4 => {
                // SAFETY: cached ISA level verified AVX-512F support on this CPU.
                unsafe { x86::dot_product_avx512(a, b) }
            }
            3 => {
                // SAFETY: cached ISA level verified AVX2 support on this CPU.
                unsafe { x86::dot_product_avx2(a, b) }
            }
            _ => {
                // SAFETY: `target_feature = "sse2"` is enabled at compile time.
                unsafe { x86::dot_product_sse2(a, b) }
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::dot_product_neon(a, b) }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::dot_product_simd128(a, b)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dot_product_scalar(a, b)
    }
}

/// Fused left/right FIR dots that load each history sample once.
#[inline]
pub fn dot_product_stereo(hist: &[f32], fir_l: &[f32], fir_r: &[f32]) -> (f32, f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if x86_isa_level() >= 3 {
            // SAFETY: cached ISA level verified AVX2 support on this CPU.
            return unsafe { x86::dot_product_stereo_avx2(hist, fir_l, fir_r) };
        }
        // SAFETY: `target_feature = "sse2"` is enabled at compile time.
        unsafe { x86::dot_product_stereo_sse2(hist, fir_l, fir_r) }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::dot_product_stereo_neon(hist, fir_l, fir_r) }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::dot_product_stereo_simd128(hist, fir_l, fir_r)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dot_product_stereo_scalar(hist, fir_l, fir_r)
    }
}

/// Accumulate `dst[k] += scale * weights[k]` for every lane with exact scalar parity.
#[inline]
pub fn axpy_in_place(dst: &mut [f32], weights: &[f32], scale: f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        match x86_isa_level() {
            4 => {
                // SAFETY: cached ISA level verified AVX-512F support on this CPU.
                unsafe { x86::axpy_avx512(dst, weights, scale) };
            }
            3 => {
                // SAFETY: cached ISA level verified AVX2 support on this CPU.
                unsafe { x86::axpy_avx2(dst, weights, scale) };
            }
            _ => {
                // SAFETY: `target_feature = "sse2"` is enabled at compile time.
                unsafe { x86::axpy_sse2(dst, weights, scale) };
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::axpy_neon(dst, weights, scale) };
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::axpy_simd128(dst, weights, scale);
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        axpy_in_place_scalar(dst, weights, scale);
    }
}

/// Apply an in-place normalized Fast Walsh-Hadamard transform to a power-of-two slice.
#[inline]
pub fn fwht_in_place(buf: &mut [f32]) {
    fwht_in_place_scalar(buf);
}

/// Row-major GEMV `out = mat * x` with ordered scalar reductions.
#[inline]
pub fn gemv(n: usize, mat: &[f32], x: &[f32], out: &mut [f32]) {
    let n = n.min(x.len()).min(out.len());
    if mat.len() < n * n {
        return;
    }
    for i in 0..n {
        out[i] = dot_product(&mat[i * n..i * n + n], &x[..n]);
    }
}

/// Contiguous 3-band complementary absorption across delay-line states.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn shape_delay_lines(
    samples: &[f32],
    low_state: &mut [f32],
    lp_state: &mut [f32],
    hp_state: &mut [f32],
    low_alpha: f32,
    high_alpha: f32,
    dc_alpha: f32,
    g_low: f32,
    g_mid: f32,
    g_high: f32,
    out: &mut [f32],
) {
    let n = samples
        .len()
        .min(low_state.len())
        .min(lp_state.len())
        .min(hp_state.len())
        .min(out.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if x86_isa_level() >= 3 {
            // SAFETY: cached ISA level verified AVX2 support on this CPU.
            unsafe {
                x86::shape_delay_lines_avx2(
                    &samples[..n],
                    &mut low_state[..n],
                    &mut lp_state[..n],
                    &mut hp_state[..n],
                    low_alpha,
                    high_alpha,
                    dc_alpha,
                    g_low,
                    g_mid,
                    g_high,
                    &mut out[..n],
                )
            };
            return;
        }
        // SAFETY: `target_feature = "sse2"` is enabled at compile time.
        unsafe {
            x86::shape_delay_lines_sse2(
                &samples[..n],
                &mut low_state[..n],
                &mut lp_state[..n],
                &mut hp_state[..n],
                low_alpha,
                high_alpha,
                dc_alpha,
                g_low,
                g_mid,
                g_high,
                &mut out[..n],
            )
        };
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    {
        shape_delay_lines_scalar(
            &samples[..n],
            &mut low_state[..n],
            &mut lp_state[..n],
            &mut hp_state[..n],
            low_alpha,
            high_alpha,
            dc_alpha,
            g_low,
            g_mid,
            g_high,
            &mut out[..n],
        );
    }
}

/// Scalar CRC-32C update used as the portable fallback.
#[inline]
pub fn crc32c_update_scalar(initial: u32, data: &[u8], table: &[u32; 256]) -> u32 {
    let mut crc = !initial;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = table[idx] ^ (crc >> 8);
    }
    !crc
}

/// Hardware-accelerated CRC-32C update when SSE4.2 is available.
#[inline]
pub fn crc32c_update(initial: u32, data: &[u8], table: &[u32; 256]) -> u32 {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        any(target_feature = "sse4.2", feature = "std")
    ))]
    {
        if has_sse42() {
            // SAFETY: `has_sse42()` verified SSE4.2 CRC32 support.
            return unsafe { x86::crc32c_sse42(initial, data) };
        }
    }
    crc32c_update_scalar(initial, data, table)
}

/// Human-readable name of the active SIMD backend.
#[inline]
pub fn simd_backend_name() -> &'static str {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        match x86_isa_level() {
            4 => "avx512",
            3 => "avx2",
            _ if has_sse42() => "sse4.2",
            _ if has_sse41() => "sse4.1",
            _ => "sse2",
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        "neon"
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        "wasm-simd128"
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        "scalar"
    }
}

/// Scalar reference for `dot_product`.
#[inline]
pub fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

/// Scalar reference for `dot_product_stereo`.
#[inline]
pub fn dot_product_stereo_scalar(hist: &[f32], fir_l: &[f32], fir_r: &[f32]) -> (f32, f32) {
    (
        dot_product_scalar(hist, fir_l),
        dot_product_scalar(hist, fir_r),
    )
}

/// Scalar reference for `axpy_in_place`.
#[inline]
pub fn axpy_in_place_scalar(dst: &mut [f32], weights: &[f32], scale: f32) {
    let n = dst.len().min(weights.len());
    for i in 0..n {
        dst[i] += weights[i] * scale;
    }
}

/// Scalar reference for `fwht_in_place`.
#[inline]
pub fn fwht_in_place_scalar(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut step = 1usize;
    while step < n {
        let jump = step << 1;
        let mut base = 0usize;
        while base < n {
            for k in 0..step {
                let a = buf[base + k];
                let b = buf[base + k + step];
                buf[base + k] = a + b;
                buf[base + k + step] = a - b;
            }
            base += jump;
        }
        step = jump;
    }
    let norm = 1.0 / libm::sqrtf(n as f32);
    for x in buf.iter_mut() {
        *x *= norm;
    }
}

/// Scalar reference for `shape_delay_lines`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn shape_delay_lines_scalar(
    samples: &[f32],
    low_state: &mut [f32],
    lp_state: &mut [f32],
    hp_state: &mut [f32],
    low_alpha: f32,
    high_alpha: f32,
    dc_alpha: f32,
    g_low: f32,
    g_mid: f32,
    g_high: f32,
    out: &mut [f32],
) {
    let n = samples.len();
    for i in 0..n {
        let s = samples[i];
        low_state[i] += (s - low_state[i]) * low_alpha;
        lp_state[i] += (s - lp_state[i]) * high_alpha;
        let low = low_state[i];
        let mid = lp_state[i] - low;
        let high = s - lp_state[i];
        let shaped = low * g_low + mid * g_mid + high * g_high;
        hp_state[i] += (shaped - hp_state[i]) * dc_alpha;
        out[i] = shaped - hp_state[i];
    }
}

#[inline]
#[allow(dead_code)]
fn has_avx512f() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx512f"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "avx512f"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "avx512f"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "avx512f"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
#[allow(dead_code)]
fn has_avx2() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "avx2"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "avx2"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
#[allow(dead_code)]
fn has_sse42() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.2"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "sse4.2"),
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("sse4.2")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "sse4.2"),
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
#[allow(dead_code)]
fn has_sse41() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "sse4.1"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "sse4.1"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use core::arch::x86_64::*;

    #[inline]
    unsafe fn hsum_ordered_sse(v: __m128, acc: &mut f32) {
        let mut lanes = [0.0f32; 4];
        // SAFETY: `lanes` is a 16-byte stack array; storeu is unaligned-safe.
        unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), v) };
        *acc += lanes[0];
        *acc += lanes[1];
        *acc += lanes[2];
        *acc += lanes[3];
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn dot_product_sse2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = 0.0f32;
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` and both slices have length >= n; loadu is unaligned-safe.
            let va = unsafe { _mm_loadu_ps(a.as_ptr().add(i)) };
            let vb = unsafe { _mm_loadu_ps(b.as_ptr().add(i)) };
            let vp = _mm_mul_ps(va, vb);
            unsafe { hsum_ordered_sse(vp, &mut acc) };
            i += 4;
        }
        while i < n {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_product_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = 0.0f32;
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`; loadu is unaligned-safe.
            let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
            let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
            let vp = _mm256_mul_ps(va, vb);
            let mut lanes = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), vp) };
            for lane in lanes {
                acc += lane;
            }
            i += 8;
        }
        if i + 4 <= n {
            // SAFETY: `i + 4 <= n`; loadu is unaligned-safe.
            let va = unsafe { _mm_loadu_ps(a.as_ptr().add(i)) };
            let vb = unsafe { _mm_loadu_ps(b.as_ptr().add(i)) };
            unsafe { hsum_ordered_sse(_mm_mul_ps(va, vb), &mut acc) };
            i += 4;
        }
        while i < n {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dot_product_avx512(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = 0.0f32;
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`; loadu is unaligned-safe.
            let va = unsafe { _mm512_loadu_ps(a.as_ptr().add(i)) };
            let vb = unsafe { _mm512_loadu_ps(b.as_ptr().add(i)) };
            let vp = _mm512_mul_ps(va, vb);
            let mut lanes = [0.0f32; 16];
            unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), vp) };
            for lane in lanes {
                acc += lane;
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`; loadu is unaligned-safe.
            let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
            let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
            let vp = _mm256_mul_ps(va, vb);
            let mut lanes = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), vp) };
            for lane in lanes {
                acc += lane;
            }
            i += 8;
        }
        if i + 4 <= n {
            // SAFETY: `i + 4 <= n`; loadu is unaligned-safe.
            let va = unsafe { _mm_loadu_ps(a.as_ptr().add(i)) };
            let vb = unsafe { _mm_loadu_ps(b.as_ptr().add(i)) };
            unsafe { hsum_ordered_sse(_mm_mul_ps(va, vb), &mut acc) };
            i += 4;
        }
        while i < n {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn dot_product_stereo_sse2(
        hist: &[f32],
        fir_l: &[f32],
        fir_r: &[f32],
    ) -> (f32, f32) {
        let n_l = hist.len().min(fir_l.len());
        let n_r = hist.len().min(fir_r.len());
        let n = n_l.min(n_r);
        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` for hist and both FIR rows.
            let vh = unsafe { _mm_loadu_ps(hist.as_ptr().add(i)) };
            let vl = unsafe { _mm_loadu_ps(fir_l.as_ptr().add(i)) };
            let vr = unsafe { _mm_loadu_ps(fir_r.as_ptr().add(i)) };
            // SAFETY: mul results are valid SSE registers; storeu writes a 16-byte stack array.
            unsafe { hsum_ordered_sse(_mm_mul_ps(vh, vl), &mut acc_l) };
            // SAFETY: mul results are valid SSE registers; storeu writes a 16-byte stack array.
            unsafe { hsum_ordered_sse(_mm_mul_ps(vh, vr), &mut acc_r) };
            i += 4;
        }
        while i < n {
            acc_l += hist[i] * fir_l[i];
            acc_r += hist[i] * fir_r[i];
            i += 1;
        }
        while i < n_l {
            acc_l += hist[i] * fir_l[i];
            i += 1;
        }
        let mut j = n;
        while j < n_r {
            acc_r += hist[j] * fir_r[j];
            j += 1;
        }
        (acc_l, acc_r)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_product_stereo_avx2(
        hist: &[f32],
        fir_l: &[f32],
        fir_r: &[f32],
    ) -> (f32, f32) {
        let n_l = hist.len().min(fir_l.len());
        let n_r = hist.len().min(fir_r.len());
        let n = n_l.min(n_r);
        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` for hist and both FIR rows.
            let vh = unsafe { _mm256_loadu_ps(hist.as_ptr().add(i)) };
            let vl = unsafe { _mm256_loadu_ps(fir_l.as_ptr().add(i)) };
            let vr = unsafe { _mm256_loadu_ps(fir_r.as_ptr().add(i)) };
            let pl = _mm256_mul_ps(vh, vl);
            let pr = _mm256_mul_ps(vh, vr);
            let mut ll = [0.0f32; 8];
            let mut rr = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(ll.as_mut_ptr(), pl) };
            unsafe { _mm256_storeu_ps(rr.as_mut_ptr(), pr) };
            for k in 0..8 {
                acc_l += ll[k];
                acc_r += rr[k];
            }
            i += 8;
        }
        if i + 4 <= n {
            // SAFETY: `i + 4 <= n` for hist and both FIR rows.
            let vh = unsafe { _mm_loadu_ps(hist.as_ptr().add(i)) };
            let vl = unsafe { _mm_loadu_ps(fir_l.as_ptr().add(i)) };
            let vr = unsafe { _mm_loadu_ps(fir_r.as_ptr().add(i)) };
            unsafe { hsum_ordered_sse(_mm_mul_ps(vh, vl), &mut acc_l) };
            unsafe { hsum_ordered_sse(_mm_mul_ps(vh, vr), &mut acc_r) };
            i += 4;
        }
        while i < n {
            acc_l += hist[i] * fir_l[i];
            acc_r += hist[i] * fir_r[i];
            i += 1;
        }
        while i < n_l {
            acc_l += hist[i] * fir_l[i];
            i += 1;
        }
        let mut j = n;
        while j < n_r {
            acc_r += hist[j] * fir_r[j];
            j += 1;
        }
        (acc_l, acc_r)
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn axpy_sse2(dst: &mut [f32], weights: &[f32], scale: f32) {
        let n = dst.len().min(weights.len());
        let vs = _mm_set1_ps(scale);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`; dst is uniquely borrowed.
            let vd = unsafe { _mm_loadu_ps(dst.as_ptr().add(i)) };
            let vw = unsafe { _mm_loadu_ps(weights.as_ptr().add(i)) };
            let out = _mm_add_ps(vd, _mm_mul_ps(vw, vs));
            unsafe { _mm_storeu_ps(dst.as_mut_ptr().add(i), out) };
            i += 4;
        }
        while i < n {
            dst[i] += weights[i] * scale;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn axpy_avx2(dst: &mut [f32], weights: &[f32], scale: f32) {
        let n = dst.len().min(weights.len());
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`; dst is uniquely borrowed.
            let vd = unsafe { _mm256_loadu_ps(dst.as_ptr().add(i)) };
            let vw = unsafe { _mm256_loadu_ps(weights.as_ptr().add(i)) };
            let out = _mm256_add_ps(vd, _mm256_mul_ps(vw, vs));
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(i), out) };
            i += 8;
        }
        if i + 4 <= n {
            let vs4 = _mm_set1_ps(scale);
            // SAFETY: `i + 4 <= n`; dst is uniquely borrowed.
            let vd = unsafe { _mm_loadu_ps(dst.as_ptr().add(i)) };
            let vw = unsafe { _mm_loadu_ps(weights.as_ptr().add(i)) };
            let out = _mm_add_ps(vd, _mm_mul_ps(vw, vs4));
            unsafe { _mm_storeu_ps(dst.as_mut_ptr().add(i), out) };
            i += 4;
        }
        while i < n {
            dst[i] += weights[i] * scale;
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn axpy_avx512(dst: &mut [f32], weights: &[f32], scale: f32) {
        let n = dst.len().min(weights.len());
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`; dst is uniquely borrowed.
            let vd = unsafe { _mm512_loadu_ps(dst.as_ptr().add(i)) };
            let vw = unsafe { _mm512_loadu_ps(weights.as_ptr().add(i)) };
            let out = _mm512_add_ps(vd, _mm512_mul_ps(vw, vs));
            unsafe { _mm512_storeu_ps(dst.as_mut_ptr().add(i), out) };
            i += 16;
        }
        while i + 8 <= n {
            let vs8 = _mm256_set1_ps(scale);
            // SAFETY: `i + 8 <= n`; dst is uniquely borrowed.
            let vd = unsafe { _mm256_loadu_ps(dst.as_ptr().add(i)) };
            let vw = unsafe { _mm256_loadu_ps(weights.as_ptr().add(i)) };
            let out = _mm256_add_ps(vd, _mm256_mul_ps(vw, vs8));
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(i), out) };
            i += 8;
        }
        if i + 4 <= n {
            let vs4 = _mm_set1_ps(scale);
            // SAFETY: `i + 4 <= n`; dst is uniquely borrowed.
            let vd = unsafe { _mm_loadu_ps(dst.as_ptr().add(i)) };
            let vw = unsafe { _mm_loadu_ps(weights.as_ptr().add(i)) };
            let out = _mm_add_ps(vd, _mm_mul_ps(vw, vs4));
            unsafe { _mm_storeu_ps(dst.as_mut_ptr().add(i), out) };
            i += 4;
        }
        while i < n {
            dst[i] += weights[i] * scale;
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn shape_delay_lines_sse2(
        samples: &[f32],
        low_state: &mut [f32],
        lp_state: &mut [f32],
        hp_state: &mut [f32],
        low_alpha: f32,
        high_alpha: f32,
        dc_alpha: f32,
        g_low: f32,
        g_mid: f32,
        g_high: f32,
        out: &mut [f32],
    ) {
        let n = samples.len();
        let va_lo = _mm_set1_ps(low_alpha);
        let va_hi = _mm_set1_ps(high_alpha);
        let va_dc = _mm_set1_ps(dc_alpha);
        let vg_lo = _mm_set1_ps(g_low);
        let vg_md = _mm_set1_ps(g_mid);
        let vg_hg = _mm_set1_ps(g_high);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: all slices have length >= n and `i + 4 <= n`.
            let s = unsafe { _mm_loadu_ps(samples.as_ptr().add(i)) };
            let mut low = unsafe { _mm_loadu_ps(low_state.as_ptr().add(i)) };
            let mut lp = unsafe { _mm_loadu_ps(lp_state.as_ptr().add(i)) };
            let mut hp = unsafe { _mm_loadu_ps(hp_state.as_ptr().add(i)) };
            low = _mm_add_ps(low, _mm_mul_ps(_mm_sub_ps(s, low), va_lo));
            lp = _mm_add_ps(lp, _mm_mul_ps(_mm_sub_ps(s, lp), va_hi));
            let mid = _mm_sub_ps(lp, low);
            let high = _mm_sub_ps(s, lp);
            let shaped = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(low, vg_lo), _mm_mul_ps(mid, vg_md)),
                _mm_mul_ps(high, vg_hg),
            );
            hp = _mm_add_ps(hp, _mm_mul_ps(_mm_sub_ps(shaped, hp), va_dc));
            let y = _mm_sub_ps(shaped, hp);
            unsafe { _mm_storeu_ps(low_state.as_mut_ptr().add(i), low) };
            unsafe { _mm_storeu_ps(lp_state.as_mut_ptr().add(i), lp) };
            unsafe { _mm_storeu_ps(hp_state.as_mut_ptr().add(i), hp) };
            unsafe { _mm_storeu_ps(out.as_mut_ptr().add(i), y) };
            i += 4;
        }
        while i < n {
            let s = samples[i];
            low_state[i] += (s - low_state[i]) * low_alpha;
            lp_state[i] += (s - lp_state[i]) * high_alpha;
            let low = low_state[i];
            let mid = lp_state[i] - low;
            let high = s - lp_state[i];
            let shaped = low * g_low + mid * g_mid + high * g_high;
            hp_state[i] += (shaped - hp_state[i]) * dc_alpha;
            out[i] = shaped - hp_state[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn shape_delay_lines_avx2(
        samples: &[f32],
        low_state: &mut [f32],
        lp_state: &mut [f32],
        hp_state: &mut [f32],
        low_alpha: f32,
        high_alpha: f32,
        dc_alpha: f32,
        g_low: f32,
        g_mid: f32,
        g_high: f32,
        out: &mut [f32],
    ) {
        let n = samples.len();
        let va_lo = _mm256_set1_ps(low_alpha);
        let va_hi = _mm256_set1_ps(high_alpha);
        let va_dc = _mm256_set1_ps(dc_alpha);
        let vg_lo = _mm256_set1_ps(g_low);
        let vg_md = _mm256_set1_ps(g_mid);
        let vg_hg = _mm256_set1_ps(g_high);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: all slices have length >= n and `i + 8 <= n`.
            let s = unsafe { _mm256_loadu_ps(samples.as_ptr().add(i)) };
            let mut low = unsafe { _mm256_loadu_ps(low_state.as_ptr().add(i)) };
            let mut lp = unsafe { _mm256_loadu_ps(lp_state.as_ptr().add(i)) };
            let mut hp = unsafe { _mm256_loadu_ps(hp_state.as_ptr().add(i)) };
            low = _mm256_add_ps(low, _mm256_mul_ps(_mm256_sub_ps(s, low), va_lo));
            lp = _mm256_add_ps(lp, _mm256_mul_ps(_mm256_sub_ps(s, lp), va_hi));
            let mid = _mm256_sub_ps(lp, low);
            let high = _mm256_sub_ps(s, lp);
            let shaped = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(low, vg_lo), _mm256_mul_ps(mid, vg_md)),
                _mm256_mul_ps(high, vg_hg),
            );
            hp = _mm256_add_ps(hp, _mm256_mul_ps(_mm256_sub_ps(shaped, hp), va_dc));
            let y = _mm256_sub_ps(shaped, hp);
            unsafe { _mm256_storeu_ps(low_state.as_mut_ptr().add(i), low) };
            unsafe { _mm256_storeu_ps(lp_state.as_mut_ptr().add(i), lp) };
            unsafe { _mm256_storeu_ps(hp_state.as_mut_ptr().add(i), hp) };
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), y) };
            i += 8;
        }
        if i < n {
            unsafe {
                shape_delay_lines_sse2(
                    &samples[i..],
                    &mut low_state[i..],
                    &mut lp_state[i..],
                    &mut hp_state[i..],
                    low_alpha,
                    high_alpha,
                    dc_alpha,
                    g_low,
                    g_mid,
                    g_high,
                    &mut out[i..],
                )
            };
        }
    }

    #[cfg(any(target_feature = "sse4.2", feature = "std"))]
    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn crc32c_sse42(initial: u32, data: &[u8]) -> u32 {
        let mut crc = !initial;
        let mut i = 0usize;
        while i + 8 <= data.len() {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&data[i..i + 8]);
            let v = u64::from_le_bytes(chunk);
            crc = _mm_crc32_u64(crc as u64, v) as u32;
            i += 8;
        }
        while i < data.len() {
            crc = _mm_crc32_u8(crc, data[i]);
            i += 1;
        }
        !crc
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::*;

    #[inline]
    unsafe fn hsum_ordered(v: float32x4_t, acc: &mut f32) {
        let mut lanes = [0.0f32; 4];
        unsafe { vst1q_f32(lanes.as_mut_ptr(), v) };
        *acc += lanes[0];
        *acc += lanes[1];
        *acc += lanes[2];
        *acc += lanes[3];
    }

    pub(super) unsafe fn dot_product_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = 0.0f32;
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`; NEON load is unaligned-safe on aarch64.
            let va = unsafe { vld1q_f32(a.as_ptr().add(i)) };
            let vb = unsafe { vld1q_f32(b.as_ptr().add(i)) };
            unsafe { hsum_ordered(vmulq_f32(va, vb), &mut acc) };
            i += 4;
        }
        while i < n {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    }

    pub(super) unsafe fn dot_product_stereo_neon(
        hist: &[f32],
        fir_l: &[f32],
        fir_r: &[f32],
    ) -> (f32, f32) {
        let n_l = hist.len().min(fir_l.len());
        let n_r = hist.len().min(fir_r.len());
        let n = n_l.min(n_r);
        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` for hist and both FIR rows.
            let vh = unsafe { vld1q_f32(hist.as_ptr().add(i)) };
            let vl = unsafe { vld1q_f32(fir_l.as_ptr().add(i)) };
            let vr = unsafe { vld1q_f32(fir_r.as_ptr().add(i)) };
            unsafe { hsum_ordered(vmulq_f32(vh, vl), &mut acc_l) };
            unsafe { hsum_ordered(vmulq_f32(vh, vr), &mut acc_r) };
            i += 4;
        }
        while i < n {
            acc_l += hist[i] * fir_l[i];
            acc_r += hist[i] * fir_r[i];
            i += 1;
        }
        while i < n_l {
            acc_l += hist[i] * fir_l[i];
            i += 1;
        }
        let mut j = n;
        while j < n_r {
            acc_r += hist[j] * fir_r[j];
            j += 1;
        }
        (acc_l, acc_r)
    }

    pub(super) unsafe fn axpy_neon(dst: &mut [f32], weights: &[f32], scale: f32) {
        let n = dst.len().min(weights.len());
        let vs = unsafe { vdupq_n_f32(scale) };
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`; dst is uniquely borrowed.
            let vd = unsafe { vld1q_f32(dst.as_ptr().add(i)) };
            let vw = unsafe { vld1q_f32(weights.as_ptr().add(i)) };
            let out = unsafe { vaddq_f32(vd, vmulq_f32(vw, vs)) };
            unsafe { vst1q_f32(dst.as_mut_ptr().add(i), out) };
            i += 4;
        }
        while i < n {
            dst[i] += weights[i] * scale;
            i += 1;
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use core::arch::wasm32::*;

    pub(super) fn dot_product_simd128(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = 0.0f32;
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`; wasm load is unaligned-safe.
            let va = unsafe { v128_load(a.as_ptr().add(i) as *const v128) };
            let vb = unsafe { v128_load(b.as_ptr().add(i) as *const v128) };
            let vp = f32x4_mul(va, vb);
            let mut lanes = [0.0f32; 4];
            unsafe { v128_store(lanes.as_mut_ptr() as *mut v128, vp) };
            acc += lanes[0];
            acc += lanes[1];
            acc += lanes[2];
            acc += lanes[3];
            i += 4;
        }
        while i < n {
            acc += a[i] * b[i];
            i += 1;
        }
        acc
    }

    pub(super) fn dot_product_stereo_simd128(
        hist: &[f32],
        fir_l: &[f32],
        fir_r: &[f32],
    ) -> (f32, f32) {
        (
            dot_product_simd128(hist, fir_l),
            dot_product_simd128(hist, fir_r),
        )
    }

    pub(super) fn axpy_simd128(dst: &mut [f32], weights: &[f32], scale: f32) {
        let n = dst.len().min(weights.len());
        let vs = f32x4_splat(scale);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`; dst is uniquely borrowed.
            let vd = unsafe { v128_load(dst.as_ptr().add(i) as *const v128) };
            let vw = unsafe { v128_load(weights.as_ptr().add(i) as *const v128) };
            let out = f32x4_add(vd, f32x4_mul(vw, vs));
            unsafe { v128_store(dst.as_mut_ptr().add(i) as *mut v128, out) };
            i += 4;
        }
        while i < n {
            dst[i] += weights[i] * scale;
            i += 1;
        }
    }
}

// A lane is one HOA channel. Keep the two history segments and the order of
// both reductions identical to the single-channel scalar convolution.
#[inline(always)]
fn convolve_channels<const CH: usize>(
    hist: &[[f32; CH]],
    left: &[[f32; CH]],
    right: &[[f32; CH]],
    split: usize,
    channels: usize,
) -> (f32, f32) {
    let (new, old) = hist.split_at(split);
    let (lo, ln) = left.split_at(old.len());
    let (ro, rn) = right.split_at(old.len());
    let mut l = [0.0; CH];
    let mut r = [0.0; CH];
    for (samples, ls, rs) in [(old, lo, ro), (new, ln, rn)] {
        let mut l_part = [0.0; CH];
        let mut r_part = [0.0; CH];
        for ((x, a), b) in samples.iter().zip(ls).zip(rs) {
            for i in 0..CH {
                l_part[i] += x[i] * a[i];
                r_part[i] += x[i] * b[i];
            }
        }
        for i in 0..CH {
            l[i] += l_part[i];
            r[i] += r_part[i];
        }
    }
    let mut sum = (0.0, 0.0);
    for i in 0..channels {
        sum.0 += l[i];
        sum.1 += r[i];
    }
    sum
}

pub(crate) fn convolve_stereo<const CH: usize>(
    hist: &[[f32; CH]],
    left: &[[f32; CH]],
    right: &[[f32; CH]],
    split: usize,
    channels: usize,
) -> (f32, f32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[target_feature(enable = "avx2")]
        fn wide<const CH: usize>(
            hist: &[[f32; CH]],
            left: &[[f32; CH]],
            right: &[[f32; CH]],
            split: usize,
            channels: usize,
        ) -> (f32, f32) {
            convolve_channels(hist, left, right, split, channels)
        }
        if CH >= 8 && x86_isa_level() >= 3 {
            // SAFETY: cached feature detection checked AVX2.
            return unsafe { wide(hist, left, right, split, channels) };
        }
    }
    convolve_channels(hist, left, right, split, channels)
}
