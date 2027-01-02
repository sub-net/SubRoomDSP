//! Per-line, three-band decay calibration for the GFDN feedback loop.
//!
//! Each delay line runs two cascaded first-order shelving filters. A shelf
//! built from a trapezoidal one-pole has a power response
//! `(lo^2 + hi^2 u) / (1 + u)`, which is monotonic in frequency. The cascade
//! gain is therefore bounded by `max(lo1, hi1) * max(lo2, hi2)`, and that
//! bound survives linear interpolation between two valid coefficient sets.

use crate::finite;

/// Frequencies (Hz) at which the low, mid and high decay times are matched.
/// The high anchor drops to 35% of the sample rate below about 17 kHz.
pub const DECAY_ANCHORS_HZ: [f32; 3] = [200.0, 1_000.0, 6_000.0];

/// Upper bound on the per-pass loop gain of any line at any frequency.
pub(crate) const MAX_LOOP_GAIN: f64 = 0.999_9;
/// Largest per-pass difference between bands, in nepers of power (about 12 dB).
/// First-order shelves cannot follow steeper contrasts, which only occur when
/// a delay line is long compared with the requested decay time.
const MAX_CONTRAST: f64 = 2.76;
const MIN_SHELF_POWER: f64 = 0.01;
const MAX_SHELF_POWER: f64 = 16.0;
/// `-ln(10^-6)`: power loss in nepers over one RT60.
const RT60_NEPERS: f64 = 13.815_510_557_964_274;

/// Map wall absorption coefficients to `[low, mid, high]` decay-time ratios.
///
/// The mid band always equals the requested RT60. The outer bands follow a
/// softened Eyring ratio, and the high band gets extra air damping. Equal
/// zero absorption gives a flat decay.
pub fn decay_band_ratios(abs_low: f32, abs_mid: f32, abs_high: f32) -> [f32; 3] {
    let clean = |a: f32| finite(a).clamp(0.0, 1.0);
    let loss = |a: f32| 0.05 - libm::logf(1.0 - a.min(0.95));
    let (lo, mid, hi) = (clean(abs_low), clean(abs_mid), clean(abs_high));
    let mid_loss = loss(mid);
    let low_ratio = libm::sqrtf(mid_loss / loss(lo)).clamp(0.7, 1.4);
    let air = 1.0 - 0.15 * (hi * 10.0).min(1.0);
    let high_ratio = (libm::sqrtf(mid_loss / loss(hi)) * air).clamp(0.5, 1.0);
    [low_ratio, 1.0, high_ratio]
}

/// Anchor frequencies actually used at `sample_rate_hz`.
pub fn decay_anchors_hz(sample_rate_hz: f32) -> [f32; 3] {
    let sr = crate::clamped_gfdn_sample_rate(sample_rate_hz);
    let [lo, mid, hi] = DECAY_ANCHORS_HZ;
    [lo, mid, hi.min(0.35 * sr)]
}

/// Coefficients of one line: `[hi1, lo1 - hi1, hi2, lo2 - hi2]`.
pub(crate) type ShelfCoeffs = [f32; 4];

/// Sample-rate dependent constants shared by every line's fit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShelfDesign {
    /// Trapezoidal one-pole coefficients for the two shelves.
    pub alpha: [f32; 2],
    /// Squared normalized frequency of each anchor for each shelf.
    low_u: [f64; 3],
    high_u: [f64; 3],
}

fn low_shape(l: f64, u: f64) -> f64 {
    (l + u) / (1.0 + u)
}

fn high_shape(h: f64, u: f64) -> f64 {
    (1.0 + h * u) / (1.0 + u)
}

impl ShelfDesign {
    pub fn new(sample_rate_hz: f32) -> Self {
        let sr = sample_rate_hz as f64;
        let anchors = decay_anchors_hz(sample_rate_hz).map(|f| f as f64);
        let warp = |f: f64| libm::tan(core::f64::consts::PI * f / sr);
        let corners = [420.0, libm::sqrt(anchors[1] * anchors[2])];
        let alpha = corners.map(|fc| {
            let g = warp(fc);
            (g / (1.0 + g)) as f32
        });
        // Fit against the rounded coefficients the audio path really uses.
        let table = alpha.map(|a| {
            let g = a as f64 / (1.0 - a as f64);
            anchors.map(|f| {
                let r = warp(f) / g;
                r * r
            })
        });
        Self {
            alpha,
            low_u: table[0],
            high_u: table[1],
        }
    }

    /// Fit one line of `tau_s` seconds to a mid-band `rt60_s` and band ratios.
    pub fn fit(&self, tau_s: f64, rt60_s: f64, ratios: [f32; 3], max_gain: f64) -> ShelfCoeffs {
        let mid = -RT60_NEPERS * tau_s / rt60_s;
        let mut d_low = mid / ratios[0] as f64 - mid;
        let mut d_high = mid / ratios[2] as f64 - mid;
        let contrast = d_low.abs().max(d_high.abs());
        if contrast > MAX_CONTRAST {
            d_low *= MAX_CONTRAST / contrast;
            d_high *= MAX_CONTRAST / contrast;
        }
        let (u, v) = (&self.low_u, &self.high_u);
        let (mut l, mut h) = (1.0f64, 1.0f64);
        if contrast > 1e-12 {
            let want_low = libm::exp(d_low);
            let want_high = libm::exp(d_high);
            // Each shelf has a closed-form solution once the other is fixed.
            for _ in 0..8 {
                let q = want_low * high_shape(h, v[1]) / high_shape(h, v[0]) * (1.0 + u[0])
                    / (1.0 + u[1]);
                l = if q < 1.0 - 1e-12 {
                    ((q * u[1] - u[0]) / (1.0 - q)).clamp(MIN_SHELF_POWER, MAX_SHELF_POWER)
                } else {
                    MAX_SHELF_POWER
                };
                let s = want_high * low_shape(l, u[1]) / low_shape(l, u[2]) * (1.0 + v[2])
                    / (1.0 + v[1]);
                let den = v[2] - s * v[1];
                h = if den > 1e-12 {
                    ((s - 1.0) / den).clamp(MIN_SHELF_POWER, MAX_SHELF_POWER)
                } else {
                    MAX_SHELF_POWER
                };
            }
        }
        let mid_gain = libm::exp(0.5 * mid.max(-60.0));
        let gain = mid_gain / libm::sqrt(low_shape(l, u[1]) * high_shape(h, v[1]));
        let (kl, kh) = (libm::sqrt(l), libm::sqrt(h));
        // Normalize the first shelf to unity peak and fold the rest into the second.
        let peak1 = kl.max(1.0);
        let (lo1, hi1) = (kl / peak1, 1.0 / peak1);
        let mut g2 = gain * peak1;
        let bound = g2 * kh.max(1.0);
        if bound > max_gain {
            g2 *= max_gain / bound;
        }
        let (lo2, hi2) = (g2, g2 * kh);
        [
            hi1 as f32,
            (lo1 - hi1) as f32,
            hi2 as f32,
            (lo2 - hi2) as f32,
        ]
    }
}

/// Run one frame through every line's two shelves. `c` is stored per coefficient.
#[inline(always)]
pub(crate) fn shelf_lines<const N: usize>(
    x: &[f32; N],
    c: &[[f32; N]; 4],
    alpha: [f32; 2],
    s1: &mut [f32; N],
    s2: &mut [f32; N],
    out: &mut [f32; N],
) {
    for i in 0..N {
        let v1 = (x[i] - s1[i]) * alpha[0];
        let lp1 = v1 + s1[i];
        s1[i] = lp1 + v1;
        let y1 = c[0][i] * x[i] + c[1][i] * lp1;
        let v2 = (y1 - s2[i]) * alpha[1];
        let lp2 = v2 + s2[i];
        s2[i] = lp2 + v2;
        out[i] = c[2][i] * y1 + c[3][i] * lp2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(d: &ShelfDesign, c: &ShelfCoeffs, sr: f64, f: f64) -> f64 {
        let w = libm::tan(core::f64::consts::PI * f / sr);
        let mut mag = 1.0;
        for k in 0..2 {
            let a = d.alpha[k] as f64;
            let r = w * (1.0 - a) / a;
            let hi = c[2 * k] as f64;
            let lo = hi + c[2 * k + 1] as f64;
            mag *= libm::sqrt((lo * lo + hi * hi * r * r) / (1.0 + r * r));
        }
        mag
    }

    #[test]
    fn fit_matches_all_anchors() {
        for sr in [8_000.0f32, 44_100.0, 48_000.0, 192_000.0, 768_000.0] {
            let d = ShelfDesign::new(sr);
            for ratios in [[1.0, 1.0, 1.0], [1.3, 1.0, 0.6], [0.8, 1.0, 0.7]] {
                for (tau, rt) in [(0.02, 0.6), (0.05, 1.5), (0.03, 6.0)] {
                    let c = d.fit(tau, rt, ratios, MAX_LOOP_GAIN);
                    for (f, r) in decay_anchors_hz(sr).iter().zip(ratios) {
                        let g = response(&d, &c, sr as f64, *f as f64);
                        let got = -3.0 * tau / libm::log10(g);
                        let want = rt * r as f64;
                        assert!(
                            (got / want - 1.0).abs() < 0.01,
                            "{sr} {tau} {rt} {f}: {got}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fit_is_stable_over_extremes() {
        let abs = [0.0f32, 0.02, 0.3, 1.0];
        for sr in [8_000.0f32, 11_025.0, 48_000.0, 768_000.0] {
            let d = ShelfDesign::new(sr);
            let min_tau = crate::min_gfdn_delay_samples(sr) as f64 / sr as f64;
            let max_tau = (crate::MAX_DELAY_SAMPLES - 1) as f64 / sr as f64;
            for tau in [min_tau, 0.005, 0.05, 0.3, max_tau] {
                for rt in [0.1, 0.25, 1.0, 10.0] {
                    for &a in &abs {
                        for &b in &abs {
                            for &e in &abs {
                                let c = d.fit(tau, rt, decay_band_ratios(a, b, e), MAX_LOOP_GAIN);
                                assert!(c.iter().all(|v| v.is_finite()));
                                let p1 = c[0].max(c[0] + c[1]);
                                let p2 = c[2].max(c[2] + c[3]);
                                assert!(p1 <= 1.0 && p1 * p2 < 0.999_95, "{c:?}");
                                assert!(c[0] > 0.0 && c[0] + c[1] > 0.0);
                            }
                        }
                    }
                }
            }
        }
    }
}
