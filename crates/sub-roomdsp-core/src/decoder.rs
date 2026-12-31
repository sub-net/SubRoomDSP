//! Zero-allocation HOA1–HOA3 decoders:
//! - Analytical super-cardioid + Woodworth spherical-head ITD (ring sized for `768 kHz`)
//! - Pre-optimized Masked-MagLS / MagLS / iMagLS SH-domain FIR convolution
//! - Configurable `C_hoa × M_spk` VBAP speaker matrix

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::hoa::{HoaOrder, SpeakerLayout};
use crate::simd::dot_product;
use crate::{
    finite, rescale_alpha, RoomError, DEFAULT_HEAD_RADIUS_M, DEFAULT_SPEED_OF_SOUND_MPS,
    MAX_SAMPLE_RATE_HZ, MAX_SPEAKERS, MIN_SAMPLE_RATE_HZ,
};

/// Power-of-two ITD history that covers Woodworth delays up to `768 kHz`.
const ITD_RING_LEN: usize = 2048;

/// Head-Related Transfer Function (HRTF) decoding strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HrtfMode {
    AnalyticalWoodworth = 0,
    MagLs = 1,
    IMagLs = 2,
    MaskedMagLs = 3,
}

impl HrtfMode {
    pub const fn from_u8(v: u8) -> Result<Self, RoomError> {
        match v {
            0 => Ok(Self::AnalyticalWoodworth),
            1 => Ok(Self::MagLs),
            2 => Ok(Self::IMagLs),
            3 => Ok(Self::MaskedMagLs),
            _ => Err(RoomError::InvalidHrtfConfig),
        }
    }
}

/// Zero-allocation master Ambisonics decoder supporting analytical Woodworth ITD,
/// SH-domain FIR (`MagLS`/`iMagLS`/`Masked-MagLS`), and VBAP speaker layouts.
pub struct HoaDecoder<const CH: usize, const MAX_TAPS: usize> {
    order: HoaOrder,
    sample_rate: f32,
    speed_of_sound_mps: f32,
    head_radius_m: f32,
    hrtf_mode: HrtfMode,
    // Analytical Woodworth binaural state (ITD rings sized for 768 kHz).
    ring_l: [f32; ITD_RING_LEN],
    ring_r: [f32; ITD_RING_LEN],
    itd_cursor: usize,
    w_energy: f32,
    wy_cross: f32,
    wx_cross: f32,
    wz_cross: f32,
    cur_delay_l: f32,
    cur_delay_r: f32,
    shadow_lp_l: f32,
    shadow_lp_r: f32,
    elev_lp_l: f32,
    elev_lp_r: f32,
    env_alpha: f32,
    delay_slew: f32,
    shadow_alpha: f32,
    elev_alpha: f32,
    // Optional SH-domain FIR state: reversed taps allow contiguous SIMD dot_product
    // against a doubled circular history ring `[write_pos..write_pos + taps]`.
    hrtf_taps: usize,
    hrtf_loaded: bool,
    #[cfg(not(feature = "alloc"))]
    fir_l_rev: [[f32; MAX_TAPS]; CH],
    #[cfg(not(feature = "alloc"))]
    fir_r_rev: [[f32; MAX_TAPS]; CH],
    #[cfg(not(feature = "alloc"))]
    hist: [[f32; MAX_TAPS]; CH],
    #[cfg(feature = "alloc")]
    fir_l_rev: Vec<f32>,
    #[cfg(feature = "alloc")]
    fir_r_rev: Vec<f32>,
    #[cfg(feature = "alloc")]
    hist: Vec<f32>,
    hist_cursor: usize,
    // Configurable VBAP matrix stored row-major [ch * spk_count + s].
    spk_count: usize,
    vbap_matrix: [f32; 16 * MAX_SPEAKERS],
}

impl<const CH: usize, const MAX_TAPS: usize> HoaDecoder<CH, MAX_TAPS> {
    /// Construct a decoder initialized to analytical Woodworth binaural mode and ±30° stereo VBAP.
    pub fn new(order: HoaOrder, sample_rate_hz: f32) -> Result<Self, RoomError> {
        if CH < order.channels() {
            return Err(RoomError::InvalidOrder);
        }
        if !sample_rate_hz.is_finite()
            || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
        {
            return Err(RoomError::InvalidSampleRate);
        }
        let mut vbap_matrix = [0.0f32; 16 * MAX_SPEAKERS];
        let _ = crate::hoa::build_vbap_matrix(
            order,
            SpeakerLayout::Stereo30.directions(),
            true,
            &mut vbap_matrix,
        );
        let center_delay = Self::base_itd_delay(sample_rate_hz);
        let mut dec = Self {
            order,
            sample_rate: sample_rate_hz,
            speed_of_sound_mps: DEFAULT_SPEED_OF_SOUND_MPS,
            head_radius_m: DEFAULT_HEAD_RADIUS_M,
            hrtf_mode: HrtfMode::AnalyticalWoodworth,
            ring_l: [0.0; ITD_RING_LEN],
            ring_r: [0.0; ITD_RING_LEN],
            itd_cursor: 0,
            w_energy: 1e-6,
            wy_cross: 0.0,
            wx_cross: 0.0,
            wz_cross: 0.0,
            cur_delay_l: center_delay,
            cur_delay_r: center_delay,
            shadow_lp_l: 0.0,
            shadow_lp_r: 0.0,
            elev_lp_l: 0.0,
            elev_lp_r: 0.0,
            env_alpha: 0.001,
            delay_slew: 0.002,
            shadow_alpha: 0.35,
            elev_alpha: 0.50,
            hrtf_taps: 0,
            hrtf_loaded: false,
            #[cfg(not(feature = "alloc"))]
            fir_l_rev: [[0.0; MAX_TAPS]; CH],
            #[cfg(not(feature = "alloc"))]
            fir_r_rev: [[0.0; MAX_TAPS]; CH],
            #[cfg(not(feature = "alloc"))]
            hist: [[0.0; MAX_TAPS]; CH],
            #[cfg(feature = "alloc")]
            fir_l_rev: vec![0.0; CH * MAX_TAPS],
            #[cfg(feature = "alloc")]
            fir_r_rev: vec![0.0; CH * MAX_TAPS],
            #[cfg(feature = "alloc")]
            hist: vec![0.0; CH * MAX_TAPS],
            hist_cursor: 0,
            spk_count: 2,
            vbap_matrix,
        };
        dec.update_filter_coeffs();
        Ok(dec)
    }

    #[inline]
    fn base_itd_delay(sample_rate_hz: f32) -> f32 {
        let scaled = 20.0 * (sample_rate_hz / 48_000.0);
        let max_d = (ITD_RING_LEN - 4) as f32;
        scaled.clamp(2.0, max_d)
    }

    #[inline]
    fn fir_l_row(&self, c: usize) -> &[f32] {
        #[cfg(not(feature = "alloc"))]
        {
            &self.fir_l_rev[c]
        }
        #[cfg(feature = "alloc")]
        {
            &self.fir_l_rev[c * MAX_TAPS..(c + 1) * MAX_TAPS]
        }
    }

    #[inline]
    fn fir_r_row(&self, c: usize) -> &[f32] {
        #[cfg(not(feature = "alloc"))]
        {
            &self.fir_r_rev[c]
        }
        #[cfg(feature = "alloc")]
        {
            &self.fir_r_rev[c * MAX_TAPS..(c + 1) * MAX_TAPS]
        }
    }

    #[inline]
    fn hist_row(&self, c: usize) -> &[f32] {
        #[cfg(not(feature = "alloc"))]
        {
            &self.hist[c]
        }
        #[cfg(feature = "alloc")]
        {
            &self.hist[c * MAX_TAPS..(c + 1) * MAX_TAPS]
        }
    }

    #[inline]
    fn hist_row_mut(&mut self, c: usize) -> &mut [f32] {
        #[cfg(not(feature = "alloc"))]
        {
            &mut self.hist[c]
        }
        #[cfg(feature = "alloc")]
        {
            &mut self.hist[c * MAX_TAPS..(c + 1) * MAX_TAPS]
        }
    }

    fn update_filter_coeffs(&mut self) {
        let sr = self.sample_rate;
        self.env_alpha = (1.0 / (0.012 * sr)).clamp(0.000_5, 0.05);
        self.delay_slew = (1.0 / (0.008 * sr)).clamp(0.001, 0.05);
        self.shadow_alpha = (core::f32::consts::TAU * 3_200.0 / sr).clamp(0.05, 0.65);
        self.elev_alpha = (core::f32::consts::TAU * 5_000.0 / sr).clamp(0.10, 0.72);
    }

    /// Update acoustic constants (head radius in m, speed of sound in m/s).
    pub fn set_acoustics(&mut self, speed_of_sound_mps: f32, head_radius_m: f32) {
        self.speed_of_sound_mps = finite(speed_of_sound_mps).clamp(200.0, 500.0);
        self.head_radius_m = finite(head_radius_m).clamp(0.04, 0.20);
    }

    /// Switch decoding strategy. FIR modes require `load_hrtf_fir` to have succeeded.
    pub fn set_hrtf_mode(&mut self, mode: HrtfMode) -> Result<(), RoomError> {
        if mode != HrtfMode::AnalyticalWoodworth && !self.hrtf_loaded {
            return Err(RoomError::InvalidHrtfConfig);
        }
        self.hrtf_mode = mode;
        Ok(())
    }

    /// Drop loaded FIR coefficients and return to analytical Woodworth decoding.
    pub fn clear_hrtf(&mut self) {
        self.hrtf_loaded = false;
        self.hrtf_taps = 0;
        self.hrtf_mode = HrtfMode::AnalyticalWoodworth;
        #[cfg(not(feature = "alloc"))]
        {
            for row in &mut self.fir_l_rev {
                row.fill(0.0);
            }
            for row in &mut self.fir_r_rev {
                row.fill(0.0);
            }
            for row in &mut self.hist {
                row.fill(0.0);
            }
        }
        #[cfg(feature = "alloc")]
        {
            self.fir_l_rev.fill(0.0);
            self.fir_r_rev.fill(0.0);
            self.hist.fill(0.0);
        }
        self.hist_cursor = 0;
    }

    /// Return the active Ambisonics order.
    pub fn order(&self) -> HoaOrder {
        self.order
    }

    /// Return whether SH-domain FIR coefficients are loaded.
    pub fn hrtf_loaded(&self) -> bool {
        self.hrtf_loaded
    }

    /// Load planar SH-domain HRTF FIR coefficients (`[ch][ear][taps]`, ear 0=L, 1=R).
    pub fn load_hrtf_fir(
        &mut self,
        mode: HrtfMode,
        taps: usize,
        planar_ch_ear_taps: &[f32],
    ) -> Result<(), RoomError> {
        let ch = self.order.channels();
        if taps == 0 || taps > MAX_TAPS {
            return Err(RoomError::InvalidHrtfConfig);
        }
        if planar_ch_ear_taps.len() < ch * 2 * taps {
            return Err(RoomError::BufferTooSmall);
        }
        if planar_ch_ear_taps[..ch * 2 * taps]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(RoomError::NonFiniteValue);
        }
        for c in 0..ch {
            let base_l = (c * 2) * taps;
            let base_r = (c * 2 + 1) * taps;
            for k in 0..taps {
                #[cfg(not(feature = "alloc"))]
                {
                    self.fir_l_rev[c][taps - 1 - k] = planar_ch_ear_taps[base_l + k];
                    self.fir_r_rev[c][taps - 1 - k] = planar_ch_ear_taps[base_r + k];
                }
                #[cfg(feature = "alloc")]
                {
                    self.fir_l_rev[c * MAX_TAPS + (taps - 1 - k)] = planar_ch_ear_taps[base_l + k];
                    self.fir_r_rev[c * MAX_TAPS + (taps - 1 - k)] = planar_ch_ear_taps[base_r + k];
                }
            }
            self.hist_row_mut(c).fill(0.0);
        }
        self.hist_cursor = 0;
        self.hrtf_taps = taps;
        self.hrtf_loaded = true;
        self.hrtf_mode = mode;
        Ok(())
    }

    /// Load a row-major `order.channels() × spk_count` VBAP decoding matrix.
    pub fn load_vbap_matrix(&mut self, spk_count: usize, matrix: &[f32]) -> Result<(), RoomError> {
        let ch = self.order.channels();
        if spk_count == 0 || spk_count > MAX_SPEAKERS {
            return Err(RoomError::InvalidSpeakerCount);
        }
        let needed = ch * spk_count;
        if matrix.len() < needed {
            return Err(RoomError::BufferTooSmall);
        }
        if matrix[..needed].iter().any(|v| !v.is_finite()) {
            return Err(RoomError::NonFiniteValue);
        }
        self.vbap_matrix[..needed].copy_from_slice(&matrix[..needed]);
        self.spk_count = spk_count;
        Ok(())
    }

    /// Return active speaker count for VBAP output.
    pub fn speaker_count(&self) -> usize {
        self.spk_count
    }

    /// Reset internal filter and delay history cleanly.
    pub fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.itd_cursor = 0;
        self.w_energy = 1e-6;
        self.wy_cross = 0.0;
        self.wx_cross = 0.0;
        self.wz_cross = 0.0;
        self.shadow_lp_l = 0.0;
        self.shadow_lp_r = 0.0;
        self.elev_lp_l = 0.0;
        self.elev_lp_r = 0.0;
        #[cfg(not(feature = "alloc"))]
        {
            for row in &mut self.hist {
                row.fill(0.0);
            }
        }
        #[cfg(feature = "alloc")]
        {
            self.hist.fill(0.0);
        }
        self.hist_cursor = 0;
    }

    /// Update sample rate outside the real-time callback.
    pub fn set_sample_rate(&mut self, sr: f32) -> Result<(), RoomError> {
        if !sr.is_finite() || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sr) {
            return Err(RoomError::InvalidSampleRate);
        }
        self.sample_rate = sr;
        let _ = rescale_alpha(0.01, sr);
        self.update_filter_coeffs();
        let center_delay = Self::base_itd_delay(sr);
        self.cur_delay_l = center_delay;
        self.cur_delay_r = center_delay;
        Ok(())
    }

    /// Compute the theoretical Woodworth spherical-head ITD (seconds) for lateral sine `sin_lat`.
    #[inline]
    pub fn woodworth_itd_s(&self, sin_lat: f32) -> f32 {
        let s = finite(sin_lat).clamp(-1.0, 1.0);
        (self.head_radius_m / self.speed_of_sound_mps) * (s + libm::asinf(s))
    }

    #[inline]
    fn read_frac(ring: &[f32; ITD_RING_LEN], write_cur: usize, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, (ITD_RING_LEN - 3) as f32);
        let d0 = libm::floorf(d) as usize;
        let frac = d - (d0 as f32);
        let i0 = (write_cur + ITD_RING_LEN - d0) & (ITD_RING_LEN - 1);
        let i1 = (write_cur + ITD_RING_LEN - d0 - 1) & (ITD_RING_LEN - 1);
        let s0 = ring[i0];
        let s1 = ring[i1];
        s0 + (s1 - s0) * frac
    }

    /// Decode one HOA frame into binaural stereo `(left, right)` with zero heap allocation.
    #[inline]
    pub fn decode_binaural(&mut self, hoa: &[f32; CH]) -> (f32, f32) {
        if self.hrtf_mode != HrtfMode::AnalyticalWoodworth && self.hrtf_loaded {
            return self.decode_binaural_fir(hoa);
        }
        let w = finite(hoa[0]);
        let y = if CH > 1 { finite(hoa[1]) } else { 0.0 };
        let z = if CH > 2 { finite(hoa[2]) } else { 0.0 };
        let x = if CH > 3 { finite(hoa[3]) } else { 0.0 };
        let u = if CH > 8 { finite(hoa[8]) } else { 0.0 };

        // Flat-magnitude super-cardioid virtual ears (0.00 dB comb ripple).
        let raw_l = 0.68 * w + 0.34 * y + 0.13 * x + 0.045 * u;
        let raw_r = 0.68 * w - 0.34 * y + 0.13 * x + 0.045 * u;

        let a = self.env_alpha;
        self.w_energy += (w * w - self.w_energy) * a;
        self.wy_cross += (w * y - self.wy_cross) * a;
        self.wx_cross += (w * x - self.wx_cross) * a;
        self.wz_cross += (w * z - self.wz_cross) * a;

        for st in [
            &mut self.w_energy,
            &mut self.wy_cross,
            &mut self.wx_cross,
            &mut self.wz_cross,
        ] {
            if st.abs() < 1e-20 || !st.is_finite() {
                *st = 0.0;
            }
        }
        let inv_e = 1.0 / (self.w_energy + 1e-6);
        let sin_lat = (-self.wy_cross * inv_e).clamp(-1.0, 1.0);
        let frontness = (self.wx_cross * inv_e).clamp(-1.0, 1.0);
        let elevation = (self.wz_cross * inv_e).clamp(-1.0, 1.0);

        let itd_taps = self.woodworth_itd_s(sin_lat) * self.sample_rate;
        let base_delay = Self::base_itd_delay(self.sample_rate);
        let max_d = (ITD_RING_LEN - 4) as f32;
        let target_dl = (base_delay + 0.5 * itd_taps).clamp(2.0, max_d);
        let target_dr = (base_delay - 0.5 * itd_taps).clamp(2.0, max_d);
        self.cur_delay_l += (target_dl - self.cur_delay_l) * self.delay_slew;
        self.cur_delay_r += (target_dr - self.cur_delay_r) * self.delay_slew;

        let cur = self.itd_cursor;
        self.ring_l[cur] = raw_l;
        self.ring_r[cur] = raw_r;
        let mut dl = Self::read_frac(&self.ring_l, cur, self.cur_delay_l);
        let mut dr = Self::read_frac(&self.ring_r, cur, self.cur_delay_r);
        self.itd_cursor = (cur + 1) & (ITD_RING_LEN - 1);

        let rear_amt = ((-frontness).max(0.0) * 0.32).clamp(0.0, 0.32);
        let shadow_l = (sin_lat.max(0.0) * 0.45 + rear_amt).clamp(0.0, 0.65);
        let shadow_r = ((-sin_lat).max(0.0) * 0.45 + rear_amt).clamp(0.0, 0.65);
        self.shadow_lp_l += (dl - self.shadow_lp_l) * self.shadow_alpha;
        self.shadow_lp_r += (dr - self.shadow_lp_r) * self.shadow_alpha;
        dl = dl * (1.0 - shadow_l) + self.shadow_lp_l * shadow_l;
        dr = dr * (1.0 - shadow_r) + self.shadow_lp_r * shadow_r;

        self.elev_lp_l += (dl - self.elev_lp_l) * self.elev_alpha;
        self.elev_lp_r += (dr - self.elev_lp_r) * self.elev_alpha;
        if elevation.abs() > 0.02 {
            let shelf = elevation * 0.44;
            dl += (dl - self.elev_lp_l) * shelf;
            dr += (dr - self.elev_lp_r) * shelf;
        }
        if !dl.is_finite() || !dr.is_finite() {
            self.reset();
            return (0.0, 0.0);
        }
        (dl, dr)
    }

    #[inline]
    fn decode_binaural_fir(&mut self, hoa: &[f32; CH]) -> (f32, f32) {
        let ch = self.order.channels().min(CH);
        let taps = self.hrtf_taps;
        let cur = self.hist_cursor;
        let mut out_l = 0.0f32;
        let mut out_r = 0.0f32;
        for (c, &sample) in hoa.iter().enumerate().take(ch) {
            let x = finite(sample);
            // Oldest sample sits at `cur + 1`, newest sample sits at `cur + taps`.
            // Contiguous slice `[0..taps]` when `cur == taps - 1`, else split into two
            // reversed-tap-aligned segments so SIMD matches scalar lag order bit-for-bit.
            self.hist_row_mut(c)[cur] = x;
            let tail_len = taps - 1 - cur;
            let (l_part, r_part) = if tail_len == 0 {
                (
                    dot_product(&self.hist_row(c)[..taps], &self.fir_l_row(c)[..taps]),
                    dot_product(&self.hist_row(c)[..taps], &self.fir_r_row(c)[..taps]),
                )
            } else {
                let oldest = &self.hist_row(c)[cur + 1..taps];
                let newest = &self.hist_row(c)[..cur + 1];
                let fl_old = &self.fir_l_row(c)[..tail_len];
                let fl_new = &self.fir_l_row(c)[tail_len..taps];
                let fr_old = &self.fir_r_row(c)[..tail_len];
                let fr_new = &self.fir_r_row(c)[tail_len..taps];
                (
                    dot_product(oldest, fl_old) + dot_product(newest, fl_new),
                    dot_product(oldest, fr_old) + dot_product(newest, fr_new),
                )
            };
            out_l += l_part;
            out_r += r_part;
        }
        self.hist_cursor = if cur + 1 == taps { 0 } else { cur + 1 };
        if !out_l.is_finite() || !out_r.is_finite() {
            self.reset();
            return (0.0, 0.0);
        }
        (out_l, out_r)
    }

    /// Decode one HOA frame into a fixed-size VBAP speaker array with zero heap allocation.
    #[inline]
    pub fn decode_vbap<const SPK: usize>(&self, hoa: &[f32; CH], out: &mut [f32; SPK]) {
        let ch = self.order.channels().min(CH);
        let spk = self.spk_count.min(SPK);
        out.fill(0.0);
        for (c, &h_raw) in hoa.iter().take(ch).enumerate() {
            let h = finite(h_raw);
            let row = &self.vbap_matrix[c * self.spk_count..c * self.spk_count + spk];
            for (dst, &gain) in out[..spk].iter_mut().zip(row) {
                *dst += h * gain;
            }
        }
    }
}
