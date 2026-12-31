//! CPU Masked-MagLS baker: SH projection of a spherical-head HRTF magnitude model.

use alloc::vec;
use alloc::vec::Vec;

use crate::hoa::{hoa_weights, HoaOrder};
use crate::{
    RoomError, DEFAULT_HEAD_RADIUS_M, DEFAULT_SPEED_OF_SOUND_MPS, MAX_HRTF_TAPS,
    MAX_SAMPLE_RATE_HZ, MIN_SAMPLE_RATE_HZ,
};

const MAGLS_ITERS: usize = 12;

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
    // Ambisonic +Y is left. A left source makes the left ear ipsilateral (earlier).
    let sin_lat = dir[1].clamp(-1.0, 1.0);
    let itd_s =
        (DEFAULT_HEAD_RADIUS_M / DEFAULT_SPEED_OF_SOUND_MPS) * (sin_lat + libm::asinf(sin_lat));
    let mut itd = itd_s * sample_rate_hz;
    let max_span = ((taps.saturating_sub(3)) as f32).max(0.0);
    if itd.abs() > max_span && max_span > 0.0 {
        itd *= max_span / itd.abs();
    }
    let half = 0.5 * itd;
    let base = (1.0 + half.abs()).max(4.0);
    let max_delay = ((taps.saturating_sub(2)) as f32).max(1.0);
    let mut dl = base - half;
    let mut dr = base + half;
    let peak = dl.max(dr);
    if peak > max_delay {
        let shift = peak - max_delay;
        dl -= shift;
        dr -= shift;
    }
    if dl < 1.0 {
        let shift = 1.0 - dl;
        dl += shift;
        dr += shift;
    }
    if dr < 1.0 {
        let shift = 1.0 - dr;
        dl += shift;
        dr += shift;
    }
    let shadow_l = ((-sin_lat).max(0.0) * 0.45).clamp(0.0, 0.65);
    let shadow_r = (sin_lat.max(0.0) * 0.45).clamp(0.0, 0.65);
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

fn project_ls(
    sh_basis: &[f32],
    dirs: usize,
    ch: usize,
    tgt_re: &[f32],
    tgt_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
) {
    for c in 0..ch {
        let mut num_re = 0.0f32;
        let mut num_im = 0.0f32;
        let mut den = 1e-6f32;
        for d in 0..dirs {
            let y = sh_basis[d * ch + c];
            num_re += y * tgt_re[d];
            num_im += y * tgt_im[d];
            den += y * y;
        }
        let inv = 1.0 / den;
        out_re[c] = num_re * inv;
        out_im[c] = num_im * inv;
    }
}

fn reconstruct(
    sh_basis: &[f32],
    dirs: usize,
    ch: usize,
    coeff_re: &[f32],
    coeff_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
) {
    for d in 0..dirs {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for c in 0..ch {
            let y = sh_basis[d * ch + c];
            re += y * coeff_re[c];
            im += y * coeff_im[c];
        }
        out_re[d] = re;
        out_im[d] = im;
    }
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
    let n_dirs = dirs.len();
    let mut tgt_l_re = vec![0.0f32; n_dirs];
    let mut tgt_l_im = vec![0.0f32; n_dirs];
    let mut tgt_r_re = vec![0.0f32; n_dirs];
    let mut tgt_r_im = vec![0.0f32; n_dirs];
    let mut hat_re = vec![0.0f32; n_dirs];
    let mut hat_im = vec![0.0f32; n_dirs];
    let mut bin_l_re = vec![0.0f32; ch];
    let mut bin_l_im = vec![0.0f32; ch];
    let mut bin_r_re = vec![0.0f32; ch];
    let mut bin_r_im = vec![0.0f32; ch];

    for b in 0..bins {
        let use_magls = b >= crossover_bin;
        for d in 0..n_dirs {
            let ml = mag_l[d * bins + b];
            let mr = mag_r[d * bins + b];
            let pl = phase_l[d * bins + b];
            let pr = phase_r[d * bins + b];
            tgt_l_re[d] = ml * libm::cosf(pl);
            tgt_l_im[d] = ml * libm::sinf(pl);
            tgt_r_re[d] = mr * libm::cosf(pr);
            tgt_r_im[d] = mr * libm::sinf(pr);
        }
        project_ls(
            &sh_basis,
            n_dirs,
            ch,
            &tgt_l_re,
            &tgt_l_im,
            &mut bin_l_re,
            &mut bin_l_im,
        );
        project_ls(
            &sh_basis,
            n_dirs,
            ch,
            &tgt_r_re,
            &tgt_r_im,
            &mut bin_r_re,
            &mut bin_r_im,
        );
        if use_magls {
            for _ in 0..MAGLS_ITERS {
                reconstruct(
                    &sh_basis,
                    n_dirs,
                    ch,
                    &bin_l_re,
                    &bin_l_im,
                    &mut hat_re,
                    &mut hat_im,
                );
                for d in 0..n_dirs {
                    let mag = mag_l[d * bins + b];
                    let (pr, pi) = {
                        let nrm = libm::sqrtf(hat_re[d] * hat_re[d] + hat_im[d] * hat_im[d]);
                        if nrm > 1e-12 {
                            (hat_re[d] / nrm, hat_im[d] / nrm)
                        } else {
                            (1.0, 0.0)
                        }
                    };
                    tgt_l_re[d] = mag * pr;
                    tgt_l_im[d] = mag * pi;
                }
                reconstruct(
                    &sh_basis,
                    n_dirs,
                    ch,
                    &bin_r_re,
                    &bin_r_im,
                    &mut hat_re,
                    &mut hat_im,
                );
                for d in 0..n_dirs {
                    let mag = mag_r[d * bins + b];
                    let nrm = libm::sqrtf(hat_re[d] * hat_re[d] + hat_im[d] * hat_im[d]);
                    let (pr, pi) = if nrm > 1e-12 {
                        (hat_re[d] / nrm, hat_im[d] / nrm)
                    } else {
                        (1.0, 0.0)
                    };
                    tgt_r_re[d] = mag * pr;
                    tgt_r_im[d] = mag * pi;
                }
                project_ls(
                    &sh_basis,
                    n_dirs,
                    ch,
                    &tgt_l_re,
                    &tgt_l_im,
                    &mut bin_l_re,
                    &mut bin_l_im,
                );
                project_ls(
                    &sh_basis,
                    n_dirs,
                    ch,
                    &tgt_r_re,
                    &tgt_r_im,
                    &mut bin_r_re,
                    &mut bin_r_im,
                );
            }
        }
        if b == 0 || b == taps - b {
            for c in 0..ch {
                bin_l_im[c] = 0.0;
                bin_r_im[c] = 0.0;
            }
        }
        for c in 0..ch {
            coeff_l_re[c * taps + b] = bin_l_re[c];
            coeff_l_im[c * taps + b] = bin_l_im[c];
            coeff_r_re[c * taps + b] = bin_r_re[c];
            coeff_r_im[c * taps + b] = bin_r_im[c];
            if b > 0 && b < taps - b {
                coeff_l_re[c * taps + (taps - b)] = bin_l_re[c];
                coeff_l_im[c * taps + (taps - b)] = -bin_l_im[c];
                coeff_r_re[c * taps + (taps - b)] = bin_r_re[c];
                coeff_r_im[c * taps + (taps - b)] = -bin_r_im[c];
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

#[cfg(test)]
mod tests {
    use super::*;

    fn onset(ir: &[f32]) -> usize {
        let peak = ir.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let thr = peak * 0.2;
        ir.iter()
            .position(|v| v.abs() >= thr)
            .unwrap_or(ir.len().saturating_sub(1))
    }

    fn xcorr_lag(a: &[f32], b: &[f32]) -> i32 {
        let n = a.len().min(b.len()) as i32;
        let mut best = 0i32;
        let mut best_v = f32::NEG_INFINITY;
        for lag in -n + 1..n {
            let mut acc = 0.0f32;
            for i in 0..n {
                let j = i + lag;
                if j >= 0 && j < n {
                    acc += a[i as usize] * b[j as usize];
                }
            }
            if acc > best_v {
                best_v = acc;
                best = lag;
            }
        }
        best
    }

    #[test]
    fn woodworth_left_source_arrives_first_at_left_ear() {
        let taps = 128usize;
        let sr = 48_000.0f32;
        let (left, right) = woodworth_hrtf([0.0, 1.0, 0.0], sr, taps);
        assert!(
            onset(&left) < onset(&right),
            "left onset {} right onset {}",
            onset(&left),
            onset(&right)
        );
        let (left_r, right_r) = woodworth_hrtf([0.0, -1.0, 0.0], sr, taps);
        assert!(
            onset(&right_r) < onset(&left_r),
            "right-source right onset {} left onset {}",
            onset(&right_r),
            onset(&left_r)
        );
    }

    #[test]
    fn woodworth_itd_matches_formula_without_premature_clip() {
        let taps = 128usize;
        let sr = 48_000.0f32;
        let (left, right) = woodworth_hrtf([0.0, 1.0, 0.0], sr, taps);
        let itd_s = (DEFAULT_HEAD_RADIUS_M / DEFAULT_SPEED_OF_SOUND_MPS) * (1.0 + libm::asinf(1.0));
        let expect = itd_s * sr;
        let lag = xcorr_lag(&left, &right) as f32;
        assert!(
            (lag - expect).abs() < 1.5,
            "ITD lag {lag} expected {expect}"
        );
        let peak_l = left
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        let peak_r = right
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        assert!(
            peak_l >= 1 && peak_r + 1 < taps,
            "peaks clipped {peak_l} {peak_r}"
        );
        assert!(((peak_r as f32) - (peak_l as f32) - expect).abs() < 1.5);
    }

    #[test]
    fn magls_high_frequency_magnitude_fit() {
        let order = HoaOrder::Order2;
        let taps = 64usize;
        let sr = 48_000.0f32;
        let crossover = 1_500.0f32;
        let fir = bake_masked_magls_fir(order, taps, sr, crossover).unwrap();
        let ch = order.channels();
        let dirs = [
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let bins = taps / 2 + 1;
        let crossover_bin = libm::roundf((crossover / sr) * (taps as f32)) as usize;
        let mut err_acc = 0.0f32;
        let mut ref_acc = 0.0f32;
        for dir in dirs {
            let w = hoa_weights::<16>(order, dir);
            let mut ir_l = vec![0.0f32; taps];
            let mut ir_r = vec![0.0f32; taps];
            for c in 0..ch {
                for k in 0..taps {
                    ir_l[k] += w[c] * fir[(c * 2) * taps + k];
                    ir_r[k] += w[c] * fir[(c * 2 + 1) * taps + k];
                }
            }
            let mut re_l = ir_l;
            let mut im_l = vec![0.0f32; taps];
            let mut re_r = ir_r;
            let mut im_r = vec![0.0f32; taps];
            fft_radix2(&mut re_l, &mut im_l, false);
            fft_radix2(&mut re_r, &mut im_r, false);
            let (hl, hr) = woodworth_hrtf(dir, sr, taps);
            let mut tre_l = hl;
            let mut tim_l = vec![0.0f32; taps];
            let mut tre_r = hr;
            let mut tim_r = vec![0.0f32; taps];
            fft_radix2(&mut tre_l, &mut tim_l, false);
            fft_radix2(&mut tre_r, &mut tim_r, false);
            for b in crossover_bin..bins {
                let ml = libm::sqrtf(re_l[b] * re_l[b] + im_l[b] * im_l[b]);
                let mr = libm::sqrtf(re_r[b] * re_r[b] + im_r[b] * im_r[b]);
                let tl = libm::sqrtf(tre_l[b] * tre_l[b] + tim_l[b] * tim_l[b]);
                let tr = libm::sqrtf(tre_r[b] * tre_r[b] + tim_r[b] * tim_r[b]);
                err_acc += (ml - tl).abs() + (mr - tr).abs();
                ref_acc += tl + tr;
            }
        }
        let rel = err_acc / ref_acc.max(1e-6);
        assert!(rel < 0.45, "HF magnitude relative error {rel}");
    }
}
