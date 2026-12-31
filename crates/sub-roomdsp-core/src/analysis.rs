//! Offline room-acoustics analysis: Schroeder EDC RT60, matrix orthogonality,
//! spectral-radius stability bounds, and direct SH-domain image-source ARIR baking.

use crate::hoa::{hoa_weights_slice, HoaOrder};
use crate::{RoomError, DEFAULT_SPEED_OF_SOUND_MPS, MAX_SAMPLE_RATE_HZ, MIN_SAMPLE_RATE_HZ};

/// One geometric image-source reflection for offline SH-domain ARIR generation.
#[derive(Clone, Copy, Debug)]
pub struct ImageSourceTap {
    pub dist_m: f32,
    pub amb_dir: [f32; 3],
    pub reflection_gain: f32,
}

/// Estimate RT60 (seconds) from an impulse response via Schroeder backward integration (T30).
///
/// Fits a linear slope to the Energy Decay Curve between `-5 dB` and `-35 dB` (falling back
/// to `-5 dB .. -25 dB` T20 if the tail is shorter), then extrapolates to `-60 dB`.
pub fn compute_rt60_edc(ir: &[f32], sample_rate_hz: f32) -> Result<f32, RoomError> {
    if !sample_rate_hz.is_finite()
        || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
    {
        return Err(RoomError::InvalidSampleRate);
    }
    if ir.len() < 64 {
        return Err(RoomError::InsufficientData);
    }
    if ir.iter().any(|v| !v.is_finite()) {
        return Err(RoomError::NonFiniteValue);
    }
    let mut total_energy = 0.0f64;
    for &x in ir {
        total_energy += (x as f64) * (x as f64);
    }
    if total_energy <= 1e-18 {
        return Err(RoomError::InsufficientData);
    }
    let inv_total = 1.0 / total_energy;

    // Two-pass backward accumulation avoids allocating an EDC buffer on no_std.
    for (lo_db, hi_db) in [(-5.0f64, -35.0f64), (-5.0f64, -25.0f64)] {
        let mut cum = 0.0f64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut sum_xx = 0.0f64;
        let mut sum_xy = 0.0f64;
        let mut count = 0u64;

        for (rev_idx, &sample) in ir.iter().rev().enumerate() {
            cum += (sample as f64) * (sample as f64);
            let frac = (cum * inv_total).max(1e-24);
            let db = 10.0 * libm::log10(frac);
            if db >= hi_db && db <= lo_db {
                let idx = (ir.len() - 1 - rev_idx) as f64;
                let t = idx / (sample_rate_hz as f64);
                sum_x += t;
                sum_y += db;
                sum_xx += t * t;
                sum_xy += t * db;
                count += 1;
            }
        }
        if count >= 8 {
            let n = count as f64;
            let denom = n * sum_xx - sum_x * sum_x;
            if denom.abs() > 1e-18 {
                let slope = (n * sum_xy - sum_x * sum_y) / denom;
                if slope < -1e-6 {
                    return Ok((-60.0 / slope) as f32);
                }
            }
        }
    }
    Err(RoomError::InsufficientData)
}

/// Return `||U^T U - I||_inf` for a row-major `n × n` matrix.
pub fn check_matrix_orthogonality(n: usize, mat: &[f32]) -> Result<f32, RoomError> {
    if n == 0 || mat.len() < n * n {
        return Err(RoomError::BufferTooSmall);
    }
    if mat[..n * n].iter().any(|v| !v.is_finite()) {
        return Err(RoomError::NonFiniteValue);
    }
    let mut max_err = 0.0f32;
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0f32;
            for k in 0..n {
                dot += mat[k * n + i] * mat[k * n + j];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            let err = (dot - expected).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    Ok(max_err)
}

/// Conservative upper bound on the spectral radius of `U * diag(g)` using the induced 2-norm
/// `rho(U * diag(g)) <= ||U||_2 * max_i |g_i|`. The 2-norm of a near-orthogonal `U` is bounded
/// from the orthogonality residual; this function does not run power iteration.
pub fn estimate_spectral_radius(n: usize, mat: &[f32], gains: &[f32]) -> Result<f32, RoomError> {
    if n == 0 || mat.len() < n * n || gains.len() < n {
        return Err(RoomError::BufferTooSmall);
    }
    if gains[..n].iter().any(|v| !v.is_finite()) {
        return Err(RoomError::NonFiniteValue);
    }
    let mut max_g = 0.0f32;
    for &g in &gains[..n] {
        let a = g.abs();
        if a > max_g {
            max_g = a;
        }
    }
    let ortho_err = check_matrix_orthogonality(n, mat)?;
    // If U is nearly orthogonal, its 2-norm is within sqrt(1 + n * ortho_err) of 1.0.
    let norm_bound = libm::sqrtf(1.0 + (n as f32) * ortho_err);
    Ok(norm_bound * max_g)
}

/// Bake a direct Spherical-Harmonic Ambisonic Room Impulse Response (ARIR) from image sources
/// without intermediate format conversions. Output layout is planar `[ch * frame_count + t]`.
pub fn bake_arir_sh(
    order: HoaOrder,
    sample_rate_hz: f32,
    speed_of_sound_mps: f32,
    sources: &[ImageSourceTap],
    frame_count: usize,
    out_planar: &mut [f32],
) -> Result<(), RoomError> {
    if !sample_rate_hz.is_finite()
        || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
    {
        return Err(RoomError::InvalidSampleRate);
    }
    let ch = order.channels();
    if out_planar.len() < ch * frame_count {
        return Err(RoomError::BufferTooSmall);
    }
    let c_mps = if speed_of_sound_mps.is_finite() && speed_of_sound_mps > 100.0 {
        speed_of_sound_mps
    } else {
        DEFAULT_SPEED_OF_SOUND_MPS
    };
    out_planar[..ch * frame_count].fill(0.0);
    let mut sh = [0.0f32; 16];
    for tap in sources {
        if !tap.dist_m.is_finite()
            || !tap.reflection_gain.is_finite()
            || tap.dist_m < 0.0
            || tap.amb_dir.iter().any(|v| !v.is_finite())
        {
            return Err(RoomError::NonFiniteValue);
        }
        let delay_f = (tap.dist_m / c_mps) * sample_rate_hz;
        let idx = libm::floorf(delay_f) as usize;
        let frac = delay_f - (idx as f32);
        if idx >= frame_count {
            continue;
        }
        hoa_weights_slice(order, tap.amb_dir, &mut sh)?;
        let g0 = tap.reflection_gain * (1.0 - frac);
        let g1 = tap.reflection_gain * frac;
        for (c_idx, &w) in sh.iter().take(ch).enumerate() {
            let base = c_idx * frame_count;
            out_planar[base + idx] += g0 * w;
            if idx + 1 < frame_count {
                out_planar[base + idx + 1] += g1 * w;
            }
        }
    }
    Ok(())
}
