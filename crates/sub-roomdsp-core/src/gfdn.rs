//! Zero-allocation coupled N-group GFDN reverberator, SDN scattering junction,
//! and 1st-order directional early reflections into a shared HOA bus.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::hoa::{hoa_weights, HoaOrder};
use crate::simd::{axpy_in_place_scalar, fwht_in_place, shape_delay_lines};
use crate::{
    finite, gfdn_delay_storage_samples, gfdn_line_is_modulated, gfdn_mod_pad_samples,
    min_gfdn_delay_samples, rescale_alpha, RoomError, DEFAULT_SPEED_OF_SOUND_MPS, LFO_MODULATION_S,
    MAX_DELAY_LINES, MAX_DELAY_SAMPLES, MAX_ENGINE_DELAY_BUF, MAX_GROUPS, MAX_SAMPLE_RATE_HZ,
    MIN_SAMPLE_RATE_HZ, REF_SAMPLE_RATE_HZ,
};

/// Default 12 mutually co-prime delay lengths at `48 kHz` (`19.0..=53.0 ms`).
pub const DEFAULT_DELAYS_12_48K: [usize; 12] = [
    911,  // Group A: 19.0 ms
    1031, // 21.5 ms
    1153, // 24.0 ms
    1289, // 26.9 ms
    1433, // 29.9 ms
    1579, // 32.9 ms
    1723, // Group B: 35.9 ms
    1879, // 39.1 ms
    2039, // 42.5 ms
    2179, // 45.4 ms
    2357, // 49.1 ms
    2543, // 53.0 ms
];

/// Default early-reflection buffer length (`341 ms` at `48 kHz`, covers `30 m` walls).
pub const DEFAULT_ER_BUF_LEN: usize = 16_384;
/// Maximum early-reflection taps supported in one scene parameter block.
pub const MAX_ER_TAPS: usize = 32;

/// Lossless or unitary feedback matrix topology for `CoupledGfdn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MatrixKind {
    HouseholderCoupled = 0,
    Hadamard = 1,
    Sdn = 2,
    CustomOrtho = 3,
}

impl MatrixKind {
    pub const fn from_u8(v: u8) -> Result<Self, RoomError> {
        match v {
            0 => Ok(Self::HouseholderCoupled),
            1 => Ok(Self::Hadamard),
            2 => Ok(Self::Sdn),
            3 => Ok(Self::CustomOrtho),
            _ => Err(RoomError::InvalidMatrixKind),
        }
    }
}

/// Fractional delay interpolation mode for LFO-modulated lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpMode {
    Linear,
    ThiranAllPass,
}

/// One 1st-order directional early-reflection tap projected onto the HOA bus.
#[derive(Clone, Copy, Debug)]
pub struct EarlyReflectionTap {
    pub delay_samples_48k: usize,
    pub gain: f32,
    pub hf_damp: f32,
    pub hoa_weights: [f32; 16],
}

impl Default for EarlyReflectionTap {
    fn default() -> Self {
        Self {
            delay_samples_48k: 240,
            gain: 0.0,
            hf_damp: 0.3,
            hoa_weights: [0.0; 16],
        }
    }
}

impl EarlyReflectionTap {
    /// Build a tap from physical wall distance (m), Ambisonic unit direction, and absorption.
    pub fn from_wall(
        order: HoaOrder,
        amb_dir: [f32; 3],
        dist_m: f32,
        wall_abs_mid: f32,
        wall_abs_high: f32,
        speed_of_sound_mps: f32,
    ) -> Self {
        let c = finite(speed_of_sound_mps).clamp(200.0, 500.0);
        let d = finite(dist_m).clamp(0.8, 30.0);
        let round_trip_s = (d * 2.0) / c;
        let delay_samples_48k =
            ((round_trip_s * REF_SAMPLE_RATE_HZ) as usize).clamp(48, DEFAULT_ER_BUF_LEN - 2);
        let refl = (1.0 - finite(wall_abs_mid)).clamp(0.05, 0.96);
        let dist_atten = 1.0 / (1.0 + d * 0.22);
        Self {
            delay_samples_48k,
            gain: (refl * dist_atten * 0.34).clamp(0.0, 0.48),
            hf_damp: finite(wall_abs_high).clamp(0.05, 0.92),
            hoa_weights: hoa_weights::<16>(order, amb_dir),
        }
    }
}

/// Dynamic room acoustics parameters sent to the audio thread without allocation.
#[derive(Clone, Copy, Debug)]
pub struct ReverbSceneParams {
    pub sky_openness: f32,
    pub mfp_m: f32,
    pub abs_low: f32,
    pub abs_mid: f32,
    pub abs_high: f32,
    pub coupling: f32,
    pub rt60_s: f32,
    pub group_rt60_s: [f32; MAX_GROUPS],
    pub use_group_rt60: bool,
    pub intensity: f32,
    pub er_count: usize,
    pub er_taps: [EarlyReflectionTap; MAX_ER_TAPS],
}

impl Default for ReverbSceneParams {
    fn default() -> Self {
        Self {
            sky_openness: 1.0,
            mfp_m: 32.0,
            abs_low: 0.25,
            abs_mid: 0.35,
            abs_high: 0.50,
            coupling: 0.20,
            rt60_s: 1.0,
            group_rt60_s: [1.0; MAX_GROUPS],
            use_group_rt60: false,
            intensity: 1.0,
            er_count: 0,
            er_taps: [EarlyReflectionTap::default(); MAX_ER_TAPS],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ReverbGains {
    wet: f32,
    fb: [f32; MAX_GROUPS],
    lf: f32,
    mf: f32,
    hf: f32,
    coupling: f32,
    slap_boost: f32,
}

impl Default for ReverbGains {
    fn default() -> Self {
        Self {
            wet: 0.25,
            fb: [0.5; MAX_GROUPS],
            lf: 0.25,
            mf: 0.35,
            hf: 0.50,
            coupling: 0.20,
            slap_boost: 1.0,
        }
    }
}

#[inline]
const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Return true if all delay lengths are `>= 4` and pairwise co-prime.
pub fn is_coprime_set(delays: &[usize]) -> bool {
    for (i, &a) in delays.iter().enumerate() {
        if a < 4 {
            return false;
        }
        for &b in &delays[i + 1..] {
            if gcd_usize(a, b) != 1 {
                return false;
            }
        }
    }
    true
}

/// Scale reference `48 kHz` delays to `sample_rate_hz`, picking distinct co-prime integers.
pub fn rescale_coprime_delays(
    delays_48k: &[usize],
    sample_rate_hz: f32,
    out: &mut [usize],
) -> Result<(), RoomError> {
    if !sample_rate_hz.is_finite()
        || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
    {
        return Err(RoomError::InvalidSampleRate);
    }
    if delays_48k.is_empty() || out.len() < delays_48k.len() {
        return Err(RoomError::InvalidDelayConfig);
    }
    let scale = sample_rate_hz / REF_SAMPLE_RATE_HZ;
    for (i, &d_ref) in delays_48k.iter().enumerate() {
        let mut cand = (libm::roundf((d_ref as f32) * scale) as usize)
            .max(min_gfdn_delay_samples(sample_rate_hz));
        if cand.is_multiple_of(2) {
            cand += 1;
        }
        while out[..i].iter().any(|&prev| gcd_usize(prev, cand) != 1) {
            cand += 2;
            if cand >= MAX_DELAY_SAMPLES {
                return Err(RoomError::InvalidDelayConfig);
            }
        }
        out[i] = cand;
    }
    Ok(())
}

/// Zero-allocation coupled N-group GFDN + directional early reflections processor.
///
/// `N` is the delay-line count (`4..=64`). `MAX_BUF` is the total flat sample storage
/// across all `N` lines (plus LFO guard margins).
pub struct CoupledGfdn<const N: usize, const MAX_BUF: usize> {
    sample_rate: f32,
    hoa_order: HoaOrder,
    matrix_kind: MatrixKind,
    interp_mode: InterpMode,
    group_count: usize,
    group_ids: [u8; N],
    group_counts: [usize; MAX_GROUPS],
    group_members: [[u8; N]; MAX_GROUPS],
    #[cfg(not(feature = "alloc"))]
    delay_mem: [f32; MAX_BUF],
    #[cfg(feature = "alloc")]
    delay_mem: Vec<f32>,
    offsets: [usize; N],
    lengths: [usize; N],
    delays: [usize; N],
    cursors: [usize; N],
    custom_matrix_active: bool,
    custom_full: [[f32; N]; N],
    low_alpha: f32,
    high_alpha: f32,
    dc_alpha: f32,
    slew: f32,
    lp_state: [f32; N],
    low_state: [f32; N],
    hp_state: [f32; N],
    thiran_state: [f32; 4],
    lfo_phase: [f32; 4],
    lfo_inc: [f32; 4],
    lfo_enabled: bool,
    modulation_samples: f32,
    line_hoa: [[f32; 16]; N],
    er_buf: [f32; DEFAULT_ER_BUF_LEN],
    er_len: usize,
    er_cursor: usize,
    er_delays: [usize; MAX_ER_TAPS],
    er_alpha: [f32; MAX_ER_TAPS],
    er_lp: [f32; MAX_ER_TAPS],
    target: ReverbSceneParams,
    gains: ReverbGains,
    cur_wet: f32,
    cur_fb: [f32; MAX_GROUPS],
    cur_lf_damp: f32,
    cur_mf_damp: f32,
    cur_hf_damp: f32,
    cur_coupling: f32,
    cur_slap_boost: f32,
    speed_of_sound_mps: f32,
    configured: bool,
}

impl<const N: usize, const MAX_BUF: usize> Default for CoupledGfdn<N, MAX_BUF> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, const MAX_BUF: usize> CoupledGfdn<N, MAX_BUF> {
    /// Construct an unconfigured zero-allocation processor. Call `configure` before audio runs.
    pub fn new() -> Self {
        let mut group_ids = [0u8; N];
        let half = N / 2;
        for (i, gid) in group_ids.iter_mut().enumerate() {
            *gid = if i < half { 0 } else { 1 };
        }
        let mut custom_full = [[0.0f32; N]; N];
        for (i, row) in custom_full.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self {
            sample_rate: REF_SAMPLE_RATE_HZ,
            hoa_order: HoaOrder::Order2,
            matrix_kind: MatrixKind::HouseholderCoupled,
            interp_mode: InterpMode::Linear,
            group_count: if N >= 8 { 2 } else { 1 },
            group_ids,
            group_counts: [0; MAX_GROUPS],
            group_members: [[0; N]; MAX_GROUPS],
            #[cfg(not(feature = "alloc"))]
            delay_mem: [0.0; MAX_BUF],
            #[cfg(feature = "alloc")]
            delay_mem: Vec::new(),
            offsets: [0; N],
            lengths: [0; N],
            delays: [0; N],
            cursors: [0; N],
            custom_matrix_active: false,
            custom_full,
            low_alpha: 0.0448,
            high_alpha: 0.308,
            dc_alpha: 0.0045,
            slew: 0.000_25,
            lp_state: [0.0; N],
            low_state: [0.0; N],
            hp_state: [0.0; N],
            thiran_state: [0.0; 4],
            lfo_phase: [
                0.0,
                core::f32::consts::FRAC_PI_2,
                core::f32::consts::PI,
                3.0 * core::f32::consts::FRAC_PI_2,
            ],
            lfo_inc: [0.0; 4],
            lfo_enabled: true,
            modulation_samples: 0.0,
            line_hoa: [[0.0; 16]; N],
            er_buf: [0.0; DEFAULT_ER_BUF_LEN],
            er_len: DEFAULT_ER_BUF_LEN,
            er_cursor: 0,
            er_delays: [1; MAX_ER_TAPS],
            er_alpha: [0.25; MAX_ER_TAPS],
            er_lp: [0.0; MAX_ER_TAPS],
            target: ReverbSceneParams::default(),
            gains: ReverbGains::default(),
            cur_wet: 0.25,
            cur_fb: [0.5; MAX_GROUPS],
            cur_lf_damp: 0.25,
            cur_mf_damp: 0.35,
            cur_hf_damp: 0.50,
            cur_coupling: 0.20,
            cur_slap_boost: 1.0,
            speed_of_sound_mps: DEFAULT_SPEED_OF_SOUND_MPS,
            configured: false,
        }
    }

    /// Enable or disable LFO chorus delay modulation (`±0.29 ms` on 4 lines).
    pub fn set_lfo_enabled(&mut self, enabled: bool) {
        self.lfo_enabled = enabled;
    }

    /// Select linear or 1st-order Thiran all-pass fractional delay interpolation.
    pub fn set_interp_mode(&mut self, mode: InterpMode) {
        self.interp_mode = mode;
    }

    /// Set the Ambisonics output order used when projecting diffuse lines into HOA.
    pub fn set_hoa_order(&mut self, order: HoaOrder) {
        self.hoa_order = order;
        self.rebuild_line_hoa();
    }

    /// Configure delay lines, group topology, and feedback matrix outside the audio thread.
    pub fn configure(
        &mut self,
        sample_rate_hz: f32,
        delays: &[usize; N],
        matrix: MatrixKind,
    ) -> Result<(), RoomError> {
        let mut group_ids = [0u8; N];
        let groups = if N >= 8 { 2 } else { 1 };
        let half = N / 2;
        for (i, gid) in group_ids.iter_mut().enumerate() {
            *gid = if groups == 2 && i >= half { 1 } else { 0 };
        }
        self.configure_grouped(sample_rate_hz, delays, groups, &group_ids, matrix)
    }

    /// Configure with explicit group assignments (`1..=4` groups).
    pub fn configure_grouped(
        &mut self,
        sample_rate_hz: f32,
        delays: &[usize; N],
        group_count: usize,
        group_ids: &[u8; N],
        matrix: MatrixKind,
    ) -> Result<(), RoomError> {
        if !(4..=MAX_DELAY_LINES).contains(&N) {
            return Err(RoomError::InvalidDelayConfig);
        }
        if !sample_rate_hz.is_finite()
            || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
        {
            return Err(RoomError::InvalidSampleRate);
        }
        if group_count == 0 || group_count > MAX_GROUPS {
            return Err(RoomError::InvalidDelayConfig);
        }
        if matrix == MatrixKind::Hadamard && !N.is_power_of_two() {
            return Err(RoomError::InvalidDelayConfig);
        }
        for &gid in group_ids {
            if (gid as usize) >= group_count {
                return Err(RoomError::InvalidDelayConfig);
            }
        }
        let mod_samples = LFO_MODULATION_S * sample_rate_hz;
        let mod_pad = gfdn_mod_pad_samples(sample_rate_hz);
        let min_delay = min_gfdn_delay_samples(sample_rate_hz);
        for &d in delays {
            if d < min_delay || d >= MAX_DELAY_SAMPLES {
                return Err(RoomError::InvalidDelayConfig);
            }
        }
        let needed = gfdn_delay_storage_samples(delays, sample_rate_hz)?;
        if needed > MAX_BUF || needed > MAX_ENGINE_DELAY_BUF {
            return Err(RoomError::BufferTooSmall);
        }
        // Compute the replacement layout before touching live delay storage.
        let mut next_offsets = [0usize; N];
        let mut next_lengths = [0usize; N];
        let mut cursor = 0usize;
        for i in 0..N {
            let d = delays[i];
            // Always reserve LFO headroom so enabling modulation later cannot
            // form a negative tap or wrap past the nominal delay.
            let extra = if Self::is_modulated_line(i) {
                mod_pad
            } else {
                0
            };
            let line_len = d.checked_add(extra).ok_or(RoomError::BufferTooSmall)?;
            let next = cursor
                .checked_add(line_len)
                .ok_or(RoomError::BufferTooSmall)?;
            if next > needed || next > MAX_BUF {
                return Err(RoomError::BufferTooSmall);
            }
            next_offsets[i] = cursor;
            next_lengths[i] = line_len;
            cursor = next;
        }
        // Allocate the replacement buffer first. A failed reserve must leave
        // the previously configured engine able to process audio.
        #[cfg(feature = "alloc")]
        let next_mem = {
            let mut mem = Vec::new();
            mem.try_reserve_exact(needed)
                .map_err(|_| RoomError::BufferTooSmall)?;
            mem.resize(needed, 0.0);
            mem
        };
        #[cfg(feature = "alloc")]
        {
            self.delay_mem = next_mem;
        }
        self.offsets = next_offsets;
        self.lengths = next_lengths;
        self.delays = *delays;
        self.sample_rate = sample_rate_hz;
        self.matrix_kind = matrix;
        self.group_count = group_count;
        self.group_ids = *group_ids;
        self.rebuild_group_tables();
        self.modulation_samples = mod_samples;
        self.lfo_inc =
            [0.23, 0.31, 0.41, 0.53].map(|hz| core::f32::consts::TAU * hz / sample_rate_hz);
        self.low_alpha = rescale_alpha(0.0448, sample_rate_hz);
        self.high_alpha = rescale_alpha(0.308, sample_rate_hz);
        self.dc_alpha = rescale_alpha(0.0045, sample_rate_hz);
        self.slew = rescale_alpha(0.000_25, sample_rate_hz);
        self.er_len = DEFAULT_ER_BUF_LEN.min(
            (libm::roundf((DEFAULT_ER_BUF_LEN as f32) * (sample_rate_hz / REF_SAMPLE_RATE_HZ))
                as usize)
                .max(64),
        );
        self.rebuild_line_hoa();
        self.reset_state();
        self.configured = true;
        let params = self.target;
        self.set_params(&params);
        Ok(())
    }

    /// Install a validated orthogonal feedback matrix (`||U^T U - I||_inf < 1e-4`).
    pub fn set_custom_matrix(&mut self, mat: &[[f32; N]; N]) -> Result<(), RoomError> {
        for i in 0..N {
            for j in 0..N {
                if !mat[i][j].is_finite() {
                    return Err(RoomError::NonFiniteValue);
                }
                let mut dot = 0.0f32;
                for row in mat.iter().take(N) {
                    dot += row[i] * row[j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                if (dot - expected).abs() > 1e-4 {
                    return Err(RoomError::NonOrthogonalMatrix);
                }
            }
        }
        self.custom_full = *mat;
        self.custom_matrix_active = true;
        self.matrix_kind = MatrixKind::CustomOrtho;
        Ok(())
    }

    /// Reset all delay buffers and filter states to zero without allocating.
    pub fn reset_state(&mut self) {
        self.delay_mem.fill(0.0);
        self.cursors.fill(0);
        self.lp_state.fill(0.0);
        self.low_state.fill(0.0);
        self.hp_state.fill(0.0);
        self.thiran_state.fill(0.0);
        self.er_buf.fill(0.0);
        self.er_cursor = 0;
        self.er_lp.fill(0.0);
    }

    /// Distribute diffuse delay-line outputs uniformly over the sphere using a Fibonacci spiral.
    fn rebuild_line_hoa(&mut self) {
        let golden = core::f32::consts::PI * (3.0 - libm::sqrtf(5.0));
        let denom = ((N.max(2) - 1) as f32).max(1.0);
        for (i, slot) in self.line_hoa.iter_mut().enumerate() {
            let z = (1.0 - (i as f32 / denom) * 1.4).clamp(-0.6, 0.8);
            let r = libm::sqrtf((1.0 - z * z).max(0.0));
            let theta = golden * (i as f32);
            let dir = [libm::cosf(theta) * r, libm::sinf(theta) * r, z];
            *slot = hoa_weights::<16>(self.hoa_order, dir);
        }
    }

    fn rebuild_group_tables(&mut self) {
        self.group_counts = [0; MAX_GROUPS];
        self.group_members = [[0; N]; MAX_GROUPS];
        for i in 0..N {
            let g = (self.group_ids[i] as usize).min(MAX_GROUPS - 1);
            let slot = self.group_counts[g];
            if slot < N {
                self.group_members[g][slot] = i as u8;
                self.group_counts[g] = slot + 1;
            }
        }
    }

    #[inline]
    fn is_modulated_line(i: usize) -> bool {
        gfdn_line_is_modulated(i) && i < N
    }

    #[inline]
    fn lfo_slot(i: usize) -> usize {
        (i / 3) & 3
    }

    /// Update speed of sound used when deriving taps (m/s).
    pub fn set_speed_of_sound(&mut self, c_mps: f32) {
        self.speed_of_sound_mps = finite(c_mps).clamp(200.0, 500.0);
    }

    /// Snap smoothed gains immediately to the current targets (useful in offline IR bakes).
    pub fn snap_gains(&mut self) {
        self.cur_wet = self.gains.wet;
        self.cur_fb = self.gains.fb;
        self.cur_lf_damp = self.gains.lf;
        self.cur_mf_damp = self.gains.mf;
        self.cur_hf_damp = self.gains.hf;
        self.cur_coupling = self.gains.coupling;
        self.cur_slap_boost = self.gains.slap_boost;
    }

    /// Update live acoustic scene targets (zero heap allocations, smooth slewing).
    pub fn set_params(&mut self, params: &ReverbSceneParams) {
        let mut p = *params;
        p.intensity = finite(p.intensity).clamp(0.0, 1.5);
        p.sky_openness = finite(p.sky_openness).clamp(0.0, 1.0);
        p.mfp_m = finite(p.mfp_m).max(0.0);
        p.abs_low = finite(p.abs_low).clamp(0.0, 1.0);
        p.abs_mid = finite(p.abs_mid).clamp(0.0, 1.0);
        p.abs_high = finite(p.abs_high).clamp(0.0, 1.0);
        p.coupling = finite(p.coupling).clamp(0.0, 1.0);
        p.rt60_s = finite(p.rt60_s).clamp(0.10, 10.0);
        p.er_count = p.er_count.min(MAX_ER_TAPS);

        let scale = self.sample_rate / REF_SAMPLE_RATE_HZ;
        for (i, tap) in p.er_taps[..p.er_count].iter_mut().enumerate() {
            let d = (tap.delay_samples_48k as f32) * scale;
            self.er_delays[i] = (libm::roundf(d) as usize).clamp(1, self.er_len.saturating_sub(1));
            tap.gain = finite(tap.gain).clamp(0.0, 1.0);
            tap.hf_damp = finite(tap.hf_damp).clamp(0.0, 1.0);
            let alpha = (1.0 - tap.hf_damp * 0.72).clamp(0.15, 0.95);
            self.er_alpha[i] = rescale_alpha(alpha, self.sample_rate);
            for w in &mut tap.hoa_weights {
                *w = finite(*w).clamp(-2.0, 2.0);
            }
        }
        self.target = p;

        let enclosed = (1.0 - p.sky_openness).clamp(0.0, 1.0);
        let hall_factor = ((p.mfp_m - 5.0) / 14.0).clamp(0.0, 1.0)
            * ((0.35 - p.sky_openness) / 0.35).clamp(0.0, 1.0);
        let stone_bright = (1.0 - p.abs_high).clamp(0.0, 1.0);
        self.gains.slap_boost = 1.0 + hall_factor * (0.45 + 0.55 * stone_bright);
        self.gains.wet =
            ((0.06 + enclosed * 0.24 + hall_factor * 0.22) * p.intensity).clamp(0.0, 0.72);
        self.gains.lf = (p.abs_low * (1.0 - 0.18 * hall_factor)).clamp(0.0, 0.95);
        self.gains.mf = (p.abs_mid * (1.0 - 0.20 * hall_factor)).clamp(0.0, 0.95);
        self.gains.hf = (p.abs_high * (1.0 - 0.22 * hall_factor)).clamp(0.0, 0.95);
        self.gains.coupling = p.coupling.clamp(0.0, 0.65);

        let mut g_sum = [0.0f32; MAX_GROUPS];
        let mut g_cnt = [0u32; MAX_GROUPS];
        for i in 0..N {
            let gid = (self.group_ids[i] as usize).min(MAX_GROUPS - 1);
            g_sum[gid] += self.delays[i] as f32;
            g_cnt[gid] += 1;
        }
        for gid in 0..MAX_GROUPS {
            let rt60 = if p.use_group_rt60 {
                finite(p.group_rt60_s[gid]).clamp(0.10, 10.0)
            } else {
                p.rt60_s
            };
            let mean_tau = if g_cnt[gid] > 0 {
                (g_sum[gid] / (g_cnt[gid] as f32)) / self.sample_rate
            } else {
                0.03
            };
            let fb = libm::powf(10.0, -3.0 * mean_tau / rt60);
            self.gains.fb[gid] = fb.clamp(0.05, 0.995);
        }
    }

    /// Process one mono send sample, injecting directional early reflections and
    /// coupled GFDN tail directly into the shared `hoa` bus.
    #[inline]
    pub fn process_into_hoa<const CH: usize>(&mut self, send_mono: f32, hoa: &mut [f32; CH]) {
        if !self.configured {
            return;
        }
        let send = finite(send_mono);
        self.cur_wet += (self.gains.wet - self.cur_wet) * self.slew;
        for g in 0..self.group_count {
            self.cur_fb[g] += (self.gains.fb[g] - self.cur_fb[g]) * self.slew;
        }
        self.cur_lf_damp += (self.gains.lf - self.cur_lf_damp) * self.slew;
        self.cur_mf_damp += (self.gains.mf - self.cur_mf_damp) * self.slew;
        self.cur_hf_damp += (self.gains.hf - self.cur_hf_damp) * self.slew;
        self.cur_coupling += (self.gains.coupling - self.cur_coupling) * self.slew;
        self.cur_slap_boost += (self.gains.slap_boost - self.cur_slap_boost) * self.slew;

        let intensity = self.target.intensity;
        let muted = intensity <= 0.000_1 && self.cur_wet < 1e-4;

        // 1. Directional 1st-order early reflections into the HOA bus.
        let ec = self.er_cursor;
        self.er_buf[ec] = send;
        self.er_cursor = if ec + 1 == self.er_len { 0 } else { ec + 1 };
        let er_n = self.target.er_count;
        for t in 0..er_n {
            let tap = &self.target.er_taps[t];
            if tap.gain <= 1e-5 {
                continue;
            }
            let delay = self.er_delays[t];
            let ridx = if ec < delay {
                ec + self.er_len - delay
            } else {
                ec - delay
            };
            let raw = self.er_buf[ridx];
            self.er_lp[t] += (raw - self.er_lp[t]) * self.er_alpha[t];
            if !muted {
                let refl = self.er_lp[t] * tap.gain * self.cur_slap_boost * intensity.min(1.3);
                axpy_in_place_scalar(hoa, &tap.hoa_weights[..CH.min(16)], refl);
            }
        }

        // 2. Advance LFO phases and read all N delay lines with 3-band complementary absorption.
        if self.lfo_enabled {
            for (phase, inc) in self.lfo_phase.iter_mut().zip(self.lfo_inc) {
                *phase += inc;
                if *phase >= core::f32::consts::TAU {
                    *phase -= core::f32::consts::TAU;
                }
            }
        }
        let g_low = (1.0 - self.cur_lf_damp * 0.42).clamp(0.55, 1.0);
        let g_mid = (1.0 - self.cur_mf_damp * 0.34).clamp(0.62, 1.0);
        let g_high = (1.0 - self.cur_hf_damp * 0.62).clamp(0.28, 1.0);

        let mut y = [0.0f32; N];
        let mut taps = [0.0f32; N];
        for (i, tap) in taps.iter_mut().enumerate() {
            let base = self.offsets[i];
            let len = self.lengths[i];
            let idx = self.cursors[i];
            *tap = if self.lfo_enabled && Self::is_modulated_line(i) {
                let lfo_idx = Self::lfo_slot(i);
                let mut mod_tap = (self.delays[i] as f32)
                    + self.modulation_samples * libm::sinf(self.lfo_phase[lfo_idx]);
                let max_tap = (len.saturating_sub(2)) as f32;
                mod_tap = mod_tap.clamp(1.0, max_tap.max(1.0));
                let d0 = libm::floorf(mod_tap) as usize;
                let frac = (mod_tap - (d0 as f32)).clamp(0.0, 0.999);
                let p0 = (idx + len - (d0 % len)) % len;
                let p1 = (idx + len - ((d0 + 1) % len)) % len;
                let a = self.delay_mem[base + p0];
                let b = self.delay_mem[base + p1];
                match self.interp_mode {
                    InterpMode::Linear => a + (b - a) * frac,
                    InterpMode::ThiranAllPass => {
                        let coeff = (1.0 - frac) / (1.0 + frac);
                        let out = coeff * (a - self.thiran_state[lfo_idx]) + b;
                        self.thiran_state[lfo_idx] = out;
                        out
                    }
                }
            } else {
                // Read the configured delay, not the padded circular length.
                let d = self.delays[i];
                let ridx = if idx >= d { idx - d } else { idx + len - d };
                self.delay_mem[base + ridx]
            };
        }
        shape_delay_lines(
            &taps,
            &mut self.low_state,
            &mut self.lp_state,
            &mut self.hp_state,
            self.low_alpha,
            self.high_alpha,
            self.dc_alpha,
            g_low,
            g_mid,
            g_high,
            &mut y,
        );

        // 3. Apply unitary/orthogonal feedback matrix.
        let mut mixed = [0.0f32; N];
        match self.matrix_kind {
            MatrixKind::HouseholderCoupled => {
                let mut g_sum = [0.0f32; MAX_GROUPS];
                for g in 0..self.group_count {
                    let mut sum = 0.0f32;
                    for m in 0..self.group_counts[g] {
                        sum += y[self.group_members[g][m] as usize];
                    }
                    g_sum[g] = sum;
                }
                for i in 0..N {
                    let g = self.group_ids[i] as usize;
                    let scale = 2.0 / (self.group_counts[g].max(1) as f32);
                    mixed[i] = y[i] - g_sum[g] * scale;
                }
                let theta = (self.cur_coupling * 0.65).clamp(0.0, core::f32::consts::FRAC_PI_4);
                let c_keep = libm::cosf(theta);
                let c_cross = libm::sinf(theta);
                let mut pair = 0usize;
                while pair + 1 < self.group_count {
                    let ga = pair;
                    let gb = pair + 1;
                    let n_pair = self.group_counts[ga].min(self.group_counts[gb]);
                    for k in 0..n_pair {
                        let ia = self.group_members[ga][k] as usize;
                        let ib = self.group_members[gb][k] as usize;
                        let ma = mixed[ia];
                        let mb = mixed[ib];
                        mixed[ia] = ma * c_keep + mb * c_cross;
                        mixed[ib] = mb * c_keep - ma * c_cross;
                    }
                    pair += 2;
                }
            }
            MatrixKind::Hadamard => {
                mixed = y;
                fwht_in_place(&mut mixed);
            }
            MatrixKind::Sdn => {
                // Isotropic scattering junction matrix S = (2/N) 1 1^T - I.
                let mut sum = 0.0f32;
                for &yi in &y {
                    sum += yi;
                }
                let coeff = 2.0 / (N as f32);
                for (dst, &yi) in mixed.iter_mut().zip(&y) {
                    *dst = sum * coeff - yi;
                }
            }
            MatrixKind::CustomOrtho => {
                if self.custom_matrix_active {
                    for i in 0..N {
                        mixed[i] = crate::simd::dot_product(&self.custom_full[i], &y);
                    }
                } else {
                    mixed = y;
                }
            }
        }

        // 4. Write per-line feedback + input excitation and recover cleanly from non-finite values.
        let in_scale = 1.0 / libm::sqrtf(N as f32);
        let mut contaminated = false;
        for (i, &mi) in mixed.iter().enumerate() {
            let gid = self.group_ids[i] as usize;
            let boost = if gid > 0 {
                1.0 + 0.25 * self.cur_coupling
            } else {
                1.0
            };
            let next = mi * self.cur_fb[gid] + send * in_scale * boost;
            let base = self.offsets[i];
            let cur = self.cursors[i];
            if !next.is_finite() {
                contaminated = true;
                self.delay_mem[base + cur] = 0.0;
            } else {
                self.delay_mem[base + cur] = next.clamp(-8.0, 8.0);
            }
            self.cursors[i] = if cur + 1 >= self.lengths[i] {
                0
            } else {
                cur + 1
            };
        }
        if contaminated {
            self.reset_state();
            return;
        }

        // 5. Inject diffuse coupled tail into the shared HOA bus.
        if !muted {
            let out_scale = self.cur_wet * (0.24 / libm::sqrtf((N as f32) / 12.0));
            let ch_n = CH.min(16);
            for (&val, weights) in y.iter().zip(&self.line_hoa) {
                axpy_in_place_scalar(hoa, &weights[..ch_n], val * out_scale);
            }
        }
    }

    /// Process a block of mono send samples into planar/interleaved HOA frames with zero alloc.
    pub fn process_block<const CH: usize>(&mut self, send: &[f32], hoa_frames: &mut [[f32; CH]]) {
        let count = send.len().min(hoa_frames.len());
        for i in 0..count {
            self.process_into_hoa(send[i], &mut hoa_frames[i]);
        }
    }

    /// Compute the exact configured delay line lengths (samples).
    pub fn delays(&self) -> &[usize; N] {
        &self.delays
    }

    /// Return the active feedback-matrix topology.
    pub fn matrix_kind(&self) -> MatrixKind {
        self.matrix_kind
    }

    /// Return the circular buffer length of line `i` (includes LFO padding).
    pub fn line_length(&self, i: usize) -> usize {
        self.lengths[i]
    }

    /// Return whether LFO chorus modulation is enabled.
    pub fn lfo_enabled(&self) -> bool {
        self.lfo_enabled
    }
}
