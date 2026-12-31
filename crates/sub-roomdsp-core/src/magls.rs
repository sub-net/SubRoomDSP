//! CPU Masked-MagLS baker: SH projection of a spherical-head HRTF magnitude model.

use alloc::vec;
use alloc::vec::Vec;

use crate::hoa::{hoa_weights, HoaOrder};
use crate::{
    RoomError, DEFAULT_HEAD_RADIUS_M, DEFAULT_SPEED_OF_SOUND_MPS, MAX_HRTF_TAPS,
    MAX_SAMPLE_RATE_HZ, MIN_SAMPLE_RATE_HZ,
};

fn fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = if inverse {
            core::f32::consts::TAU / (len as f32)
        } else {
            -core::f32::consts::TAU / (len as f32)
        };
        let (wlen_re, wlen_im) = (libm::cosf(ang), libm::sinf(ang));
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..(len / 2) {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im;
                let v_im = re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + len / 2] = u_re - v_re;
                im[i + k + len / 2] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv = 1.0 / (n as f32);
        for i in 0..n {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}

fn fibonacci_dirs(count: usize) -> Vec<[f32; 3]> {
    let mut dirs = Vec::with_capacity(count);
    let golden = core::f32::consts::PI * (3.0 - libm::sqrtf(5.0));
    for i in 0..count {
        let z = 1.0 - 2.0 * ((i as f32) + 0.5) / (count as f32);
        let r = libm::sqrtf((1.0 - z * z).max(0.0));
        let theta = golden * (i as f32);
        dirs.push([libm::cosf(theta) * r, libm::sinf(theta) * r, z]);
    }
    dirs
}

fn woodworth_hrtf(dir: [f32; 3], sample_rate_hz: f32, taps: usize) -> (Vec<f32>, Vec<f32>) {
    let mut left = vec![0.0f32; taps];
    let mut right = vec![0.0f32; taps];
    let sin_lat = dir[1].clamp(-1.0, 1.0);
    let itd_s =
        (DEFAULT_HEAD_RADIUS_M / DEFAULT_SPEED_OF_SOUND_MPS) * (sin_lat + libm::asinf(sin_lat));
    let itd = itd_s * sample_rate_hz;
    let base = 4.0f32;
    let dl = (base + 0.5 * itd).clamp(1.0, (taps - 2) as f32);
    let dr = (base - 0.5 * itd).clamp(1.0, (taps - 2) as f32);
    let shadow_l = (sin_lat.max(0.0) * 0.45).clamp(0.0, 0.65);
    let shadow_r = ((-sin_lat).max(0.0) * 0.45).clamp(0.0, 0.65);
    let gl = 0.68 + 0.22 * dir[0] + 0.18 * dir[1];
    let gr = 0.68 + 0.22 * dir[0] - 0.18 * dir[1];
    let write_frac = |buf: &mut [f32], delay: f32, gain: f32| {
        let d0 = libm::floorf(delay) as usize;
        let frac = delay - (d0 as f32);
        if d0 < buf.len() {
            buf[d0] += gain * (1.0 - frac);
        }
        if d0 + 1 < buf.len() {
            buf[d0 + 1] += gain * frac;
        }
    };
    write_frac(&mut left, dl, gl * (1.0 - 0.35 * shadow_l));
    write_frac(&mut right, dr, gr * (1.0 - 0.35 * shadow_r));
    (left, right)
}

/// Bake planar `[ch][ear][taps]` Masked-MagLS FIR coefficients from a Woodworth HRTF grid.
pub fn bake_masked_magls_fir(
    order: HoaOrder,
    taps: usize,
    sample_rate_hz: f32,
    crossover_hz: f32,
) -> Result<Vec<f32>, RoomError> {
    if !sample_rate_hz.is_finite()
        || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
    {
        return Err(RoomError::InvalidSampleRate);
    }
    if !(16..=MAX_HRTF_TAPS).contains(&taps) || !taps.is_power_of_two() {
        return Err(RoomError::InvalidHrtfConfig);
    }
    if !crossover_hz.is_finite() || !(200.0..=10_000.0).contains(&crossover_hz) {
        return Err(RoomError::InvalidHeader);
    }

    let ch = order.channels();
    let dirs = fibonacci_dirs(64.max(ch * 4));
    let bins = taps / 2 + 1;
    let crossover_bin = libm::roundf((crossover_hz / sample_rate_hz) * (taps as f32))
        .clamp(1.0, (bins - 1) as f32) as usize;

    let mut sh_basis = vec![0.0f32; dirs.len() * ch];
    let mut mag_l = vec![0.0f32; dirs.len() * bins];
    let mut mag_r = vec![0.0f32; dirs.len() * bins];
    let mut phase_l = vec![0.0f32; dirs.len() * bins];
    let mut phase_r = vec![0.0f32; dirs.len() * bins];

    for (d, dir) in dirs.iter().enumerate() {
        let w = hoa_weights::<16>(order, *dir);
        sh_basis[d * ch..d * ch + ch].copy_from_slice(&w[..ch]);
        let (hl, hr) = woodworth_hrtf(*dir, sample_rate_hz, taps);
        let mut re_l = hl;
        let mut im_l = vec![0.0f32; taps];
        let mut re_r = hr;
        let mut im_r = vec![0.0f32; taps];
        fft_radix2(&mut re_l, &mut im_l, false);
        fft_radix2(&mut re_r, &mut im_r, false);
        for b in 0..bins {
            mag_l[d * bins + b] = libm::sqrtf(re_l[b] * re_l[b] + im_l[b] * im_l[b]);
            mag_r[d * bins + b] = libm::sqrtf(re_r[b] * re_r[b] + im_r[b] * im_r[b]);
            phase_l[d * bins + b] = libm::atan2f(im_l[b], re_l[b]);
            phase_r[d * bins + b] = libm::atan2f(im_r[b], re_r[b]);
        }
    }

    let mut coeff_l_re = vec![0.0f32; ch * taps];
    let mut coeff_l_im = vec![0.0f32; ch * taps];
    let mut coeff_r_re = vec![0.0f32; ch * taps];
    let mut coeff_r_im = vec![0.0f32; ch * taps];

    for b in 0..bins {
        let use_mask = b >= crossover_bin;
        for c in 0..ch {
            let mut num_l_re = 0.0f32;
            let mut num_l_im = 0.0f32;
            let mut num_r_re = 0.0f32;
            let mut num_r_im = 0.0f32;
            let mut den = 1e-6f32;
            for d in 0..dirs.len() {
                let y = sh_basis[d * ch + c];
                let w = 1.0;
                let ml = mag_l[d * bins + b];
                let mr = mag_r[d * bins + b];
                let (pl_re, pl_im) = if use_mask {
                    (ml, 0.0)
                } else {
                    let p = phase_l[d * bins + b];
                    (ml * libm::cosf(p), ml * libm::sinf(p))
                };
                let (pr_re, pr_im) = if use_mask {
                    (mr, 0.0)
                } else {
                    let p = phase_r[d * bins + b];
                    (mr * libm::cosf(p), mr * libm::sinf(p))
                };
                num_l_re += w * y * pl_re;
                num_l_im += w * y * pl_im;
                num_r_re += w * y * pr_re;
                num_r_im += w * y * pr_im;
                den += w * y * y;
            }
            let inv = 1.0 / den;
            coeff_l_re[c * taps + b] = num_l_re * inv;
            coeff_l_im[c * taps + b] = num_l_im * inv;
            coeff_r_re[c * taps + b] = num_r_re * inv;
            coeff_r_im[c * taps + b] = num_r_im * inv;
            if b > 0 && b < taps - b {
                coeff_l_re[c * taps + (taps - b)] = coeff_l_re[c * taps + b];
                coeff_l_im[c * taps + (taps - b)] = -coeff_l_im[c * taps + b];
                coeff_r_re[c * taps + (taps - b)] = coeff_r_re[c * taps + b];
                coeff_r_im[c * taps + (taps - b)] = -coeff_r_im[c * taps + b];
            }
        }
    }

    let mut fir = vec![0.0f32; ch * 2 * taps];
    for c in 0..ch {
        let mut re = coeff_l_re[c * taps..(c + 1) * taps].to_vec();
        let mut im = coeff_l_im[c * taps..(c + 1) * taps].to_vec();
        fft_radix2(&mut re, &mut im, true);
        for k in 0..taps {
            fir[(c * 2) * taps + k] = re[k];
        }
        let mut re = coeff_r_re[c * taps..(c + 1) * taps].to_vec();
        let mut im = coeff_r_im[c * taps..(c + 1) * taps].to_vec();
        fft_radix2(&mut re, &mut im, true);
        for k in 0..taps {
            fir[(c * 2 + 1) * taps + k] = re[k];
        }
    }
    if fir.iter().any(|v| !v.is_finite()) {
        return Err(RoomError::NonFiniteValue);
    }
    Ok(fir)
}
