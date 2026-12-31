//! Optional SIMD-accelerated kernels with scalar-matching summation order.
//!
//! When `--features simd` is disabled, every helper compiles to `#![forbid(unsafe_code)]`
//! portable scalar Rust. When enabled, architecture intrinsics accelerate lane-wise
//! multiplies while keeping reduction order identical so output bytes stay bit-exact.

/// Element-wise dot product matching strict left-to-right scalar accumulation order.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use core::arch::x86_64::{_mm_loadu_ps, _mm_mul_ps, _mm_storeu_ps};
        while i + 4 <= n {
            let va = _mm_loadu_ps(a.as_ptr().add(i));
            let vb = _mm_loadu_ps(b.as_ptr().add(i));
            let vp = _mm_mul_ps(va, vb);
            let mut prods = [0.0f32; 4];
            _mm_storeu_ps(prods.as_mut_ptr(), vp);
            acc += prods[0];
            acc += prods[1];
            acc += prods[2];
            acc += prods[3];
            i += 4;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::{vld1q_f32, vmulq_f32, vst1q_f32};
        while i + 4 <= n {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            let vp = vmulq_f32(va, vb);
            let mut prods = [0.0f32; 4];
            vst1q_f32(prods.as_mut_ptr(), vp);
            acc += prods[0];
            acc += prods[1];
            acc += prods[2];
            acc += prods[3];
            i += 4;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::{f32x4_mul, v128_load, v128_store};
        while i + 4 <= n {
            let va = v128_load(a.as_ptr().add(i) as *const _);
            let vb = v128_load(b.as_ptr().add(i) as *const _);
            let vp = f32x4_mul(va, vb);
            let mut prods = [0.0f32; 4];
            v128_store(prods.as_mut_ptr() as *mut _, vp);
            acc += prods[0];
            acc += prods[1];
            acc += prods[2];
            acc += prods[3];
            i += 4;
        }
    }

    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

/// Accumulate `dst[k] += scale * weights[k]` for every lane with exact scalar parity.
#[inline]
pub fn axpy_in_place(dst: &mut [f32], weights: &[f32], scale: f32) {
    let n = dst.len().min(weights.len());
    let mut i = 0usize;

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use core::arch::x86_64::{
            _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps,
        };
        let vs = _mm_set1_ps(scale);
        while i + 4 <= n {
            let vd = _mm_loadu_ps(dst.as_ptr().add(i));
            let vw = _mm_loadu_ps(weights.as_ptr().add(i));
            let out = _mm_add_ps(vd, _mm_mul_ps(vw, vs));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), out);
            i += 4;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
        let vs = vdupq_n_f32(scale);
        while i + 4 <= n {
            let vd = vld1q_f32(dst.as_ptr().add(i));
            let vw = vld1q_f32(weights.as_ptr().add(i));
            let out = vaddq_f32(vd, vmulq_f32(vw, vs));
            vst1q_f32(dst.as_mut_ptr().add(i), out);
            i += 4;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_splat, v128_load, v128_store};
        let vs = f32x4_splat(scale);
        while i + 4 <= n {
            let vd = v128_load(dst.as_ptr().add(i) as *const _);
            let vw = v128_load(weights.as_ptr().add(i) as *const _);
            let out = f32x4_add(vd, f32x4_mul(vw, vs));
            v128_store(dst.as_mut_ptr().add(i) as *mut _, out);
            i += 4;
        }
    }

    while i < n {
        dst[i] += weights[i] * scale;
        i += 1;
    }
}

/// Apply an in-place normalized Fast Walsh-Hadamard transform to a power-of-two slice.
#[inline]
pub fn fwht_in_place(buf: &mut [f32]) {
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
