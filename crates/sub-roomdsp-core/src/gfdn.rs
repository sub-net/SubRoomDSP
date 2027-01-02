//! Zero-allocation coupled N-group GFDN reverberator, SDN scattering junction,
//! and 1st-order directional early reflections into a shared HOA bus.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::decay::{decay_band_ratios, shelf_lines, ShelfDesign, MAX_LOOP_GAIN};
use crate::hoa::{hoa_weights, HoaOrder};
use crate::simd::{axpy_in_place_scalar, fwht_in_place};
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
    /// Cheaper, but its in-loop low-pass shortens the high-frequency decay.
    Linear,
    /// Lossless first-order all-pass (default).
    ThiranAllPass,
}

/// Explicit per-group routing that replaces the automatic two-slope routing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupRouting {
    /// Relative input amplitude per group (`0..=4`). The total input energy
    /// is normalized, so only the proportions matter.
    pub input: [f32; MAX_GROUPS],
    /// Output amplitude per group (`0..=4`).
    pub output: [f32; MAX_GROUPS],
    /// Givens coupling angle in radians (`0..=pi/4`).
    pub angle_rad: f32,
}

/// Default tail width: lateral (Y) RMS relative to W for the diffuse tail.
pub const DEFAULT_TAIL_WIDTH: f32 = 1.6;

/// Input diffuser stage lengths at `48 kHz` (18.9 ms in total).
const DIFFUSER_48K: [usize; 4] = [142, 107, 379, 277];
const DIFFUSER_TOTAL_48K: usize = 905;
const DIFFUSER_GAIN: f32 = 0.6;
/// Inline diffuser storage without `alloc`; covers the full length up to 96 kHz.
#[cfg(not(feature = "alloc"))]
const DIFFUSER_CAP: usize = 2_048;
/// Frames between updates of the slewed decay and routing coefficients.
const CONTROL_PERIOD: u32 = 16;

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
    /// Band absorption (`0..=1`). Only the ratios between bands matter; see
    /// [`crate::decay::decay_band_ratios`].
    pub abs_low: f32,
    pub abs_mid: f32,
    pub abs_high: f32,
    /// Energy exchange between coupled groups (`0..=1`).
    pub coupling: f32,
    /// Mid-band (1 kHz) decay time in seconds (`0.1..=10`).
    pub rt60_s: f32,
    /// Per-group mid-band decay times. When the two groups of a coupled pair
    /// differ by more than about 1.8x, input goes mainly to the shorter group
    /// and the tail decays with two slopes.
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
    /// Sine and cosine of the coupling angle.
    cross: f32,
    keep: f32,
    slap_boost: f32,
    input: [f32; MAX_GROUPS],
    output: [f32; MAX_GROUPS],
}

impl Default for ReverbGains {
    fn default() -> Self {
        let (cross, keep) = libm::sincosf(0.13);
        Self {
            wet: 0.25,
            cross,
            keep,
            slap_boost: 1.0,
            input: [0.0; MAX_GROUPS],
            output: [1.0; MAX_GROUPS],
        }
    }
}

/// Fixed, balanced sign patterns for line inputs and outputs.
const fn line_sign(pattern: u64, i: usize) -> f32 {
    if (pattern >> (i & 63)) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}
const INPUT_SIGNS: u64 = 0xC6A3_596A_5639_3C69;
const OUTPUT_SIGNS: u64 = 0x5365_93C3_3C9A_66AA;

#[inline]
fn slew_to(cur: &mut f32, target: f32, k: f32) -> bool {
    let d = target - *cur;
    let next = *cur + d * k;
    // Snap once close, or when f32 rounding would stall the approach.
    if d.abs() <= 2e-5 || next == *cur {
        *cur = target;
        false
    } else {
        *cur = next;
        true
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
    max_loop_gain: f64,
    design: ShelfDesign,
    shelf_target: [[f32; N]; 4],
    shelf: [[f32; N]; 4],
    /// Inputs of the last fit, so unchanged parameters skip the solve.
    fit_key: Option<([f32; 3], [f32; MAX_GROUPS])>,
    dc_alpha: f32,
    dc_state: f32,
    slew: f32,
    control_slew: f32,
    control_tick: u32,
    slewing: bool,
    lp_state: [f32; N],
    low_state: [f32; N],
    #[cfg(not(feature = "alloc"))]
    diff_mem: [f32; DIFFUSER_CAP],
    diff_base: [usize; 4],
    diff_len: [usize; 4],
    diff_cur: [usize; 4],
    routing: Option<GroupRouting>,
    /// Per-line signed input gain and output gain derived from `cur`.
    line_in: [f32; N],
    line_out: [f32; N],
    tail_width: f32,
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
    cur: ReverbGains,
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
            interp_mode: InterpMode::ThiranAllPass,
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
            max_loop_gain: MAX_LOOP_GAIN,
            design: ShelfDesign::new(REF_SAMPLE_RATE_HZ),
            shelf_target: [[1.0; N], [0.0; N], [0.5; N], [0.0; N]],
            shelf: [[1.0; N], [0.0; N], [0.5; N], [0.0; N]],
            fit_key: None,
            dc_alpha: 0.0045,
            dc_state: 0.0,
            slew: 0.000_25,
            control_slew: 0.004,
            control_tick: 0,
            slewing: false,
            lp_state: [0.0; N],
            low_state: [0.0; N],
            #[cfg(not(feature = "alloc"))]
            diff_mem: [0.0; DIFFUSER_CAP],
            diff_base: [0; 4],
            diff_len: [1; 4],
            diff_cur: [0; 4],
            routing: None,
            line_in: [0.0; N],
            line_out: [1.0; N],
            tail_width: DEFAULT_TAIL_WIDTH,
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
            cur: ReverbGains::default(),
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

    /// Set the lateral (Y) RMS of the diffuse tail relative to W (`0..=2`).
    /// About 0.58 matches a natural diffuse field; higher values decorrelate
    /// the left and right outputs of mid/side style decoders.
    pub fn set_tail_width(&mut self, width: f32) {
        self.tail_width = finite(width).clamp(0.0, 2.0);
        self.rebuild_line_hoa();
    }

    /// Override the automatic per-group routing, or pass `None` to restore it.
    /// Changes slew like other parameters and never allocate.
    pub fn set_group_routing(&mut self, routing: Option<GroupRouting>) {
        self.routing = routing.map(|r| GroupRouting {
            input: r.input.map(|v| finite(v).clamp(0.0, 4.0)),
            output: r.output.map(|v| finite(v).clamp(0.0, 4.0)),
            angle_rad: finite(r.angle_rad).clamp(0.0, core::f32::consts::FRAC_PI_4),
        });
        let params = self.target;
        self.update_gains(&params);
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
        // Keep the diffuser short compared with unusually short networks.
        let mean_delay = delays.iter().sum::<usize>() as f32 / N as f32;
        let diff_scale =
            (sample_rate_hz / REF_SAMPLE_RATE_HZ).min(0.6 * mean_delay / DIFFUSER_TOTAL_48K as f32);
        #[cfg(not(feature = "alloc"))]
        let diff_scale = diff_scale.min((DIFFUSER_CAP - 4) as f32 / DIFFUSER_TOTAL_48K as f32);
        let diff_len = DIFFUSER_48K.map(|d| ((d as f32 * diff_scale) as usize).max(1));
        #[cfg(feature = "alloc")]
        let diff_total: usize = diff_len.iter().sum();
        // Allocate the replacement buffer first. A failed reserve must leave
        // the previously configured engine able to process audio.
        #[cfg(feature = "alloc")]
        let next_mem = {
            let mut mem = Vec::new();
            mem.try_reserve_exact(needed + diff_total)
                .map_err(|_| RoomError::BufferTooSmall)?;
            mem.resize(needed + diff_total, 0.0);
            mem
        };
        #[cfg(feature = "alloc")]
        {
            self.delay_mem = next_mem;
        }
        // With `alloc` the diffuser shares the delay allocation.
        let mut base = if cfg!(feature = "alloc") { needed } else { 0 };
        for (slot, &len) in self.diff_base.iter_mut().zip(&diff_len) {
            *slot = base;
            base += len;
        }
        self.diff_len = diff_len;
        self.max_loop_gain = MAX_LOOP_GAIN;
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
        self.design = ShelfDesign::new(sample_rate_hz);
        self.fit_key = None;
        self.dc_alpha = rescale_alpha(0.0045, sample_rate_hz);
        self.slew = rescale_alpha(0.000_25, sample_rate_hz);
        self.control_slew =
            -libm::expm1(libm::log1p(-(self.slew as f64)) * CONTROL_PERIOD as f64) as f32;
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
        // The delay memory is empty, so start from the calibrated decay.
        let wet = self.cur.wet;
        let slap = self.cur.slap_boost;
        self.snap_gains();
        self.cur.wet = wet;
        self.cur.slap_boost = slap;
        self.slewing = true;
        Ok(())
    }

    /// Install a validated orthogonal feedback matrix (`||U^T U - I||_inf < 1e-4`).
    pub fn set_custom_matrix(&mut self, mat: &[[f32; N]; N]) -> Result<(), RoomError> {
        let mut residual = 0.0f32;
        for i in 0..N {
            let mut row_err = 0.0f32;
            for j in 0..N {
                if !mat[i][j].is_finite() {
                    return Err(RoomError::NonFiniteValue);
                }
                let mut dot = 0.0f32;
                for row in mat.iter().take(N) {
                    dot += row[i] * row[j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (dot - expected).abs();
                if err > 1e-4 {
                    return Err(RoomError::NonOrthogonalMatrix);
                }
                row_err += err;
            }
            residual = residual.max(row_err);
        }
        self.custom_full = *mat;
        self.custom_matrix_active = true;
        self.matrix_kind = MatrixKind::CustomOrtho;
        // Gershgorin bound on ||U||_2 keeps a slightly inexact matrix stable.
        self.max_loop_gain = MAX_LOOP_GAIN / libm::sqrt(1.0 + residual as f64);
        self.fit_key = None;
        let params = self.target;
        self.update_gains(&params);
        self.shelf = self.shelf_target;
        Ok(())
    }

    /// Reset all delay buffers and filter states to zero without allocating.
    pub fn reset_state(&mut self) {
        self.delay_mem.fill(0.0);
        self.cursors.fill(0);
        self.lp_state.fill(0.0);
        self.low_state.fill(0.0);
        self.dc_state = 0.0;
        self.diff_cur.fill(0);
        #[cfg(not(feature = "alloc"))]
        self.diff_mem.fill(0.0);
        self.control_tick = 0;
        self.thiran_state.fill(0.0);
        self.er_buf.fill(0.0);
        self.er_cursor = 0;
        self.er_lp.fill(0.0);
    }

    /// Spread each group's lines over the whole sphere on a Fibonacci spiral,
    /// then balance the first-order weights so the tail has no net direction.
    fn rebuild_line_hoa(&mut self) {
        let golden = core::f32::consts::PI * (3.0 - libm::sqrtf(5.0));
        let denom = ((N.max(2) - 1) as f32).max(1.0);
        let mut slot_of = [0usize; N];
        let mut next = 0usize;
        for k in 0..N {
            for g in 0..self.group_count {
                if k < self.group_counts[g] {
                    slot_of[self.group_members[g][k] as usize] = next;
                    next += 1;
                }
            }
        }
        // Compensate the extra side energy of a mid/side decode with side/mid = 0.5.
        let comp = libm::sqrtf(1.08 / (1.0 + 0.25 * self.tail_width * self.tail_width));
        for (i, slot) in self.line_hoa.iter_mut().enumerate() {
            let k = slot_of[i] as f32;
            let z = (1.0 - (k / denom) * 1.4).clamp(-0.6, 0.8);
            let r = libm::sqrtf((1.0 - z * z).max(0.0));
            let theta = golden * k;
            let dir = [libm::cosf(theta) * r, libm::sinf(theta) * r, z];
            let sign = line_sign(OUTPUT_SIGNS, i) * comp;
            *slot = hoa_weights::<16>(self.hoa_order, dir).map(|w| w * sign);
        }
        for g in 0..self.group_count {
            let members = &self.group_members[g][..self.group_counts[g]];
            let count = members.len() as f32;
            if members.len() < 3 {
                for &m in members {
                    self.line_hoa[m as usize][1] *= self.tail_width / 0.577;
                }
                continue;
            }
            for ch in 1..4 {
                // Remove the component aligned with W.
                let mut dot = 0.0f32;
                for &m in members {
                    let w = &self.line_hoa[m as usize];
                    dot += w[0] * w[ch];
                }
                let mut energy = 0.0f32;
                for &m in members {
                    let w = &mut self.line_hoa[m as usize];
                    w[ch] -= dot / (count * comp * comp) * w[0];
                    energy += w[ch] * w[ch];
                }
                let rms = libm::sqrtf(energy / count) / comp;
                let want = if ch == 1 {
                    self.tail_width
                } else {
                    rms.min(0.577)
                };
                if rms > 1e-3 {
                    for &m in members {
                        self.line_hoa[m as usize][ch] *= want / rms;
                    }
                }
            }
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
        self.cur = self.gains;
        self.shelf = self.shelf_target;
        self.slewing = false;
        self.spread_routing();
    }

    fn spread_routing(&mut self) {
        for i in 0..N {
            let g = self.group_ids[i] as usize;
            self.line_in[i] = self.cur.input[g] * line_sign(INPUT_SIGNS, i);
            self.line_out[i] = self.cur.output[g];
        }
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
        // Avoid visiting trailing silent taps on every frame.
        while p.er_count > 0 && p.er_taps[p.er_count - 1].gain <= 1e-5 {
            p.er_count -= 1;
        }
        self.target = p;

        self.update_gains(&p);
    }

    fn update_gains(&mut self, p: &ReverbSceneParams) {
        if !self.configured {
            return;
        }
        let enclosed = (1.0 - p.sky_openness).clamp(0.0, 1.0);
        let hall_factor = ((p.mfp_m - 5.0) / 14.0).clamp(0.0, 1.0)
            * ((0.35 - p.sky_openness) / 0.35).clamp(0.0, 1.0);
        let stone_bright = (1.0 - p.abs_high).clamp(0.0, 1.0);
        self.gains.slap_boost = 1.0 + hall_factor * (0.45 + 0.55 * stone_bright);
        self.gains.wet =
            ((0.06 + enclosed * 0.24 + hall_factor * 0.22) * p.intensity).clamp(0.0, 0.72);

        let rt60: [f32; MAX_GROUPS] = core::array::from_fn(|g| {
            if p.use_group_rt60 {
                finite(p.group_rt60_s[g]).clamp(0.10, 10.0)
            } else {
                p.rt60_s
            }
        });
        let ratios = decay_band_ratios(p.abs_low, p.abs_mid, p.abs_high);
        if self.fit_key != Some((ratios, rt60)) {
            self.fit_key = Some((ratios, rt60));
            for i in 0..N {
                let tau = self.delays[i] as f64 / self.sample_rate as f64;
                let target = rt60[self.group_ids[i] as usize] as f64;
                let c = self.design.fit(tau, target, ratios, self.max_loop_gain);
                for (row, v) in self.shelf_target.iter_mut().zip(c) {
                    row[i] = v;
                }
            }
        }

        let routing = self
            .routing
            .unwrap_or_else(|| self.auto_routing(&rt60, p.coupling));
        (self.gains.cross, self.gains.keep) = libm::sincosf(routing.angle_rad);
        let mut energy = 0.0f32;
        for g in 0..self.group_count {
            energy += self.group_counts[g] as f32 * routing.input[g] * routing.input[g];
        }
        let norm = if energy > 1e-12 {
            1.0 / libm::sqrtf(energy)
        } else {
            0.0
        };
        self.gains.input = routing.input.map(|v| v * norm);
        self.gains.output = routing.output;
        self.slewing = true;
    }

    /// Similar groups share the input equally. For strongly different groups
    /// the shorter one takes most of the input and the exchange is limited,
    /// which yields a fast early slope followed by a slow late slope.
    fn auto_routing(&self, rt60: &[f32; MAX_GROUPS], coupling: f32) -> GroupRouting {
        let mut input = [1.0f32; MAX_GROUPS];
        let mut blend = 0.0f32;
        if self.matrix_kind == MatrixKind::HouseholderCoupled {
            let mut a = 0;
            while a + 1 < self.group_count {
                let b = a + 1;
                if self.group_counts[a] > 0 && self.group_counts[b] > 0 {
                    let (short, long) = if rt60[a] <= rt60[b] { (a, b) } else { (b, a) };
                    let t = ((rt60[long] / rt60[short] - 1.8) / 0.8).clamp(0.0, 1.0);
                    let t = t * t * (3.0 - 2.0 * t);
                    // Interpolate geometrically so the share moves evenly in dB.
                    input[long] = libm::powf(0.15 + 0.15 * coupling, t);
                    blend = blend.max(t);
                }
                a += 2;
            }
        }
        let wide = coupling.min(0.65) * 0.65;
        let narrow = 0.1 * coupling;
        GroupRouting {
            input,
            output: [1.0; MAX_GROUPS],
            angle_rad: wide + (narrow - wide) * blend,
        }
    }

    fn control_step(&mut self) {
        let k = self.control_slew;
        let (c, t) = (&mut self.cur, &self.gains);
        let mut moving = slew_to(&mut c.slap_boost, t.slap_boost, k);
        moving |= slew_to(&mut c.cross, t.cross, k);
        moving |= slew_to(&mut c.keep, t.keep, k);
        for g in 0..self.group_count {
            moving |= slew_to(&mut c.input[g], t.input[g], k);
            moving |= slew_to(&mut c.output[g], t.output[g], k);
        }
        for (cur, target) in self
            .shelf
            .as_flattened_mut()
            .iter_mut()
            .zip(self.shelf_target.as_flattened())
        {
            moving |= slew_to(cur, *target, k);
        }
        self.slewing = moving;
        self.spread_routing();
    }

    /// DC-block and diffuse the mono send before it enters the delay lines.
    #[inline]
    fn excite(&mut self, send: f32) -> f32 {
        let x = send.clamp(-64.0, 64.0);
        self.dc_state += (x - self.dc_state) * self.dc_alpha;
        let mut y = x - self.dc_state;
        #[cfg(feature = "alloc")]
        let mem = &mut self.delay_mem[..];
        #[cfg(not(feature = "alloc"))]
        let mem = &mut self.diff_mem[..];
        for k in 0..4 {
            let slot = &mut mem[self.diff_base[k] + self.diff_cur[k]];
            let delayed = *slot;
            let v = y + DIFFUSER_GAIN * delayed;
            *slot = v;
            y = delayed - DIFFUSER_GAIN * v;
            self.diff_cur[k] += 1;
            if self.diff_cur[k] == self.diff_len[k] {
                self.diff_cur[k] = 0;
            }
        }
        y
    }

    #[inline]
    fn prepare_frame<const CH: usize>(&mut self, send: f32, hoa: &mut [f32; CH]) -> bool {
        self.cur.wet += (self.gains.wet - self.cur.wet) * self.slew;
        if self.slewing {
            if self.control_tick == 0 {
                self.control_step();
                self.control_tick = CONTROL_PERIOD;
            }
            self.control_tick -= 1;
        }

        let intensity = self.target.intensity;
        let muted = intensity <= 0.000_1 && self.cur.wet < 1e-4;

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
                let refl = self.er_lp[t] * tap.gain * self.cur.slap_boost * intensity.min(1.3);
                axpy_in_place_scalar(hoa, &tap.hoa_weights[..CH.min(16)], refl);
            }
        }

        muted
    }

    #[inline]
    fn next_delay(&mut self, i: usize) -> f32 {
        let slot = Self::lfo_slot(i);
        let phase = &mut self.lfo_phase[slot];
        *phase += self.lfo_inc[slot];
        if *phase >= core::f32::consts::TAU {
            *phase -= core::f32::consts::TAU;
        }
        self.delays[i] as f32 + self.modulation_samples * libm::sinf(*phase)
    }

    #[inline]
    fn modulated_tap(&mut self, i: usize, idx: usize, delay: f32) -> f32 {
        let slot = Self::lfo_slot(i);
        let len = self.lengths[i];
        // Configured delay >= ceil(depth) + 4 and length includes
        // ceil(depth) + 2 extra samples. Both neighbours fit in one wrap.
        // The all-pass keeps its fraction in 0.5..1.5, away from the pole at -1.
        let offset = match self.interp_mode {
            InterpMode::Linear => 0.0,
            InterpMode::ThiranAllPass => 0.5,
        };
        let integer = (delay - offset) as i32;
        let frac = delay - integer as f32;
        let d0 = integer as usize;
        let p0 = if idx < d0 { idx + len - d0 } else { idx - d0 };
        let p1 = if p0 == 0 { len - 1 } else { p0 - 1 };
        let base = self.offsets[i];
        let a = self.delay_mem[base + p0];
        let b = self.delay_mem[base + p1];
        match self.interp_mode {
            InterpMode::Linear => a + (b - a) * frac.min(0.999),
            InterpMode::ThiranAllPass => {
                let coeff = (1.0 - frac) / (1.0 + frac);
                let out = coeff * (a - self.thiran_state[slot]) + b;
                self.thiran_state[slot] = out;
                out
            }
        }
    }

    #[inline]
    fn shape(&mut self, taps: &[f32; N]) -> [f32; N] {
        let mut y = [0.0f32; N];
        shelf_lines(
            taps,
            &self.shelf,
            self.design.alpha,
            &mut self.low_state,
            &mut self.lp_state,
            &mut y,
        );
        y
    }

    /// Process one mono send sample, injecting directional early reflections and
    /// coupled GFDN tail directly into the shared `hoa` bus.
    #[inline]
    pub fn process_into_hoa<const CH: usize>(&mut self, send_mono: f32, hoa: &mut [f32; CH]) {
        if !self.configured {
            return;
        }
        let send = finite(send_mono);
        let muted = self.prepare_frame(send, hoa);
        let mut taps = [0.0; N];
        for (i, tap) in taps.iter_mut().enumerate() {
            let idx = self.cursors[i];
            *tap = if self.lfo_enabled && Self::is_modulated_line(i) {
                let delay = self.next_delay(i);
                self.modulated_tap(i, idx, delay)
            } else {
                let d = self.delays[i];
                let ridx = if idx >= d {
                    idx - d
                } else {
                    idx + self.lengths[i] - d
                };
                self.delay_mem[self.offsets[i] + ridx]
            };
        }
        let y = self.shape(&taps);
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
                for (sum, count) in g_sum
                    .iter_mut()
                    .zip(self.group_counts)
                    .take(self.group_count)
                {
                    *sum *= 2.0 / count.max(1) as f32;
                }
                for i in 0..N {
                    mixed[i] = y[i] - g_sum[self.group_ids[i] as usize];
                }
                let (c_cross, c_keep) = (self.cur.cross, self.cur.keep);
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
        let input = self.excite(send);
        let mut contaminated = false;
        for (i, &mi) in mixed.iter().enumerate() {
            let next = mi + input * self.line_in[i];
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

        // 5. Inject diffuse coupled tail into the shared HOA bus. Tapping before
        // the decay filter keeps the onset level independent of line length.
        if !muted {
            let out_scale = self.cur.wet * (0.24 / libm::sqrtf((N as f32) / 12.0));
            let ch_n = CH.min(16);
            for ((&val, &gain), weights) in taps.iter().zip(&self.line_out).zip(&self.line_hoa) {
                axpy_in_place_scalar(hoa, &weights[..ch_n], val * (out_scale * gain));
            }
        }
    }

    /// Process a block of mono send samples into planar/interleaved HOA frames with zero alloc.
    pub fn process_block<const CH: usize>(&mut self, send: &[f32], hoa_frames: &mut [[f32; CH]]) {
        let count = send.len().min(hoa_frames.len());
        if !self.configured {
            return;
        }
        // Never read ahead across a feedback dependency. Include the deepest
        // possible LFO excursion even if the current phase is near zero.
        let depth = libm::ceilf(self.modulation_samples) as usize;
        let independent = count >= TILE
            && self.delays.iter().enumerate().all(|(i, &d)| {
                d >= TILE
                    + if self.lfo_enabled && Self::is_modulated_line(i) {
                        depth + 1
                    } else {
                        0
                    }
            });
        let mut start = 0;
        if independent {
            while start + TILE <= count {
                self.process_tile(
                    &send[start..start + TILE],
                    &mut hoa_frames[start..start + TILE],
                );
                start += TILE;
            }
        }
        for i in start..count {
            self.process_into_hoa(send[i], &mut hoa_frames[i]);
        }
    }

    fn process_tile<const CH: usize>(&mut self, send: &[f32], hoa: &mut [[f32; CH]]) {
        let mut lines = [[0.0; TILE]; N];
        for (i, line) in lines.iter_mut().enumerate() {
            let len = self.lengths[i];
            let cur = self.cursors[i];
            if self.lfo_enabled && Self::is_modulated_line(i) {
                let delays: Row = core::array::from_fn(|_| self.next_delay(i));
                let linear = self.interp_mode == InterpMode::Linear;
                let offset = if linear { 0.0 } else { 0.5 };
                let d = (delays[0] - offset) as i32;
                let read = if cur >= d as usize {
                    cur - d as usize
                } else {
                    cur + len - d as usize
                };
                // Slow modulation usually leaves the integer tap fixed. In
                // that case both neighbours are contiguous SIMD loads.
                if read > 0
                    && read + TILE <= len
                    && delays
                        .iter()
                        .fold(true, |same, &v| same & ((v - offset) as i32 == d))
                {
                    let start = self.offsets[i] + read;
                    let samples = &self.delay_mem[start - 1..start + TILE];
                    if linear {
                        for j in 0..TILE {
                            let frac = (delays[j] - d as f32).min(0.999);
                            let a = samples[j + 1];
                            line[j] = a + (samples[j] - a) * frac;
                        }
                    } else {
                        let coeff: Row = core::array::from_fn(|j| {
                            let frac = delays[j] - d as f32;
                            (1.0 - frac) / (1.0 + frac)
                        });
                        let state = &mut self.thiran_state[Self::lfo_slot(i)];
                        let mut prev = *state;
                        for j in 0..TILE {
                            prev = coeff[j] * (samples[j + 1] - prev) + samples[j];
                            line[j] = prev;
                        }
                        *state = prev;
                    }
                } else {
                    for (j, tap) in line.iter_mut().enumerate() {
                        let idx = cur + j;
                        *tap = self.modulated_tap(
                            i,
                            if idx >= len { idx - len } else { idx },
                            delays[j],
                        );
                    }
                }
            } else {
                let base = self.offsets[i];
                let ring = &self.delay_mem[base..base + len];
                let d = self.delays[i];
                let read = if cur >= d { cur - d } else { cur + len - d };
                if read + TILE <= len {
                    line.copy_from_slice(&ring[read..read + TILE]);
                } else {
                    let first = len - read;
                    line[..first].copy_from_slice(&ring[read..]);
                    line[first..].copy_from_slice(&ring[..TILE - first]);
                }
            }
        }

        let mut cross = [0.0; TILE];
        let mut keep = [0.0; TILE];
        let mut input = [0.0; TILE];
        let mut line_in = [[0.0; TILE]; N];
        let slewing = self.slewing;
        let tail = 0.24 / libm::sqrtf(N as f32 / 12.0);
        for j in 0..TILE {
            let x = finite(send[j]);
            let muted = self.prepare_frame(x, &mut hoa[j]);
            let e = self.excite(x);
            input[j] = e;
            if slewing {
                for (row, &gain) in line_in.iter_mut().zip(&self.line_in) {
                    row[j] = e * gain;
                }
            }
            cross[j] = self.cur.cross;
            keep[j] = self.cur.keep;
            // The one-pole filters are recursive in time, independent across lines.
            let taps = core::array::from_fn(|i| lines[i][j]);
            let y = self.shape(&taps);
            for (line, value) in lines.iter_mut().zip(y) {
                line[j] = value;
            }
            if !muted {
                let scale = self.cur.wet * tail;
                for ((&value, &gain), weights) in
                    taps.iter().zip(&self.line_out).zip(&self.line_hoa)
                {
                    axpy_in_place_scalar(
                        &mut hoa[j],
                        &weights[..CH.min(16)],
                        value * (scale * gain),
                    );
                }
            }
        }

        let mut mixed = [[0.0; TILE]; N];
        Feedback {
            kind: self.matrix_kind,
            ids: &self.group_ids,
            counts: &self.group_counts[..self.group_count],
            members: self.group_members.as_flattened(),
            custom: self
                .custom_matrix_active
                .then_some(self.custom_full.as_flattened()),
            cross: &cross,
            keep: &keep,
        }
        .apply(&lines, &mut mixed);

        let mut contaminated = false;
        for (i, row) in mixed.iter_mut().enumerate() {
            let excitation: Row = if slewing {
                line_in[i]
            } else {
                core::array::from_fn(|j| input[j] * self.line_in[i])
            };
            for j in 0..TILE {
                let next = row[j] + excitation[j];
                contaminated |= !next.is_finite();
                row[j] = next.clamp(-8.0, 8.0);
            }
            let len = self.lengths[i];
            let cur = self.cursors[i];
            let base = self.offsets[i];
            let ring = &mut self.delay_mem[base..base + len];
            if cur + TILE < len {
                ring[cur..cur + TILE].copy_from_slice(row);
                self.cursors[i] = cur + TILE;
            } else {
                let first = len - cur;
                ring[cur..].copy_from_slice(&row[..first]);
                ring[..TILE - first].copy_from_slice(&row[first..]);
                self.cursors[i] = TILE - first;
            }
        }
        if contaminated {
            self.reset_state();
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
const TILE: usize = 16;
type Row = [f32; TILE];

// Each row covers consecutive frames of one line. The fixed-size inner
// loops vectorize across time without reassociating any channel reductions.
// Share one kernel across all runtime line counts.
struct Feedback<'a> {
    kind: MatrixKind,
    ids: &'a [u8],
    counts: &'a [usize],
    members: &'a [u8],
    custom: Option<&'a [f32]>,
    cross: &'a Row,
    keep: &'a Row,
}

impl Feedback<'_> {
    fn apply(&self, y: &[Row], mixed: &mut [Row]) {
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            #[target_feature(enable = "avx512f")]
            fn avx512(f: &Feedback<'_>, y: &[Row], mixed: &mut [Row]) {
                f.mix(y, mixed);
            }
            #[target_feature(enable = "avx2")]
            fn avx2(f: &Feedback<'_>, y: &[Row], mixed: &mut [Row]) {
                f.mix(y, mixed);
            }
            // SAFETY: cached runtime or compile-time ISA check for each call.
            match crate::simd::x86_isa_level() {
                4 => return unsafe { avx512(self, y, mixed) },
                3 => return unsafe { avx2(self, y, mixed) },
                _ => {}
            }
        }
        // Native 4-wide lanes on SSE2, NEON and wasm simd128.
        self.mix(y, mixed);
    }

    #[inline(always)]
    fn mix(&self, y: &[Row], mixed: &mut [Row]) {
        let n = y.len();
        match self.kind {
            MatrixKind::HouseholderCoupled => {
                let mut sums = [[0.0; TILE]; MAX_GROUPS];
                for (line, &id) in y.iter().zip(self.ids) {
                    let sum = &mut sums[id as usize];
                    for j in 0..TILE {
                        sum[j] += line[j];
                    }
                }
                for (sum, &count) in sums.iter_mut().zip(self.counts) {
                    let scale = 2.0 / count.max(1) as f32;
                    for x in sum {
                        *x *= scale;
                    }
                }
                for ((dst, line), &id) in mixed.iter_mut().zip(y).zip(self.ids) {
                    let sum = &sums[id as usize];
                    for j in 0..TILE {
                        dst[j] = line[j] - sum[j];
                    }
                }
                let (cross, keep) = (self.cross, self.keep);
                for (counts, members) in self
                    .counts
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(self.members.chunks_exact(2 * n))
                {
                    for k in 0..counts[0].min(counts[1]) {
                        let ia = members[k] as usize;
                        let ib = members[n + k] as usize;
                        let a = mixed[ia];
                        let b = mixed[ib];
                        for j in 0..TILE {
                            mixed[ia][j] = a[j] * keep[j] + b[j] * cross[j];
                            mixed[ib][j] = b[j] * keep[j] - a[j] * cross[j];
                        }
                    }
                }
            }
            MatrixKind::Hadamard => {
                mixed.copy_from_slice(y);
                let mut step = 1;
                while step < n {
                    for pair in mixed.chunks_exact_mut(2 * step) {
                        let (lo, hi) = pair.split_at_mut(step);
                        for (a, b) in lo.iter_mut().zip(hi) {
                            for j in 0..TILE {
                                (a[j], b[j]) = (a[j] + b[j], a[j] - b[j]);
                            }
                        }
                    }
                    step *= 2;
                }
                let norm = 1.0 / libm::sqrtf(n as f32);
                for x in mixed.as_flattened_mut() {
                    *x *= norm;
                }
            }
            MatrixKind::Sdn => {
                let mut sum = [0.0; TILE];
                for line in y {
                    for j in 0..TILE {
                        sum[j] += line[j];
                    }
                }
                let scale = 2.0 / n as f32;
                for (dst, line) in mixed.iter_mut().zip(y) {
                    for j in 0..TILE {
                        dst[j] = sum[j] * scale - line[j];
                    }
                }
            }
            MatrixKind::CustomOrtho => {
                if let Some(matrix) = self.custom {
                    for (dst, row) in mixed.iter_mut().zip(matrix.chunks_exact(n)) {
                        let mut sum = [0.0; TILE];
                        for (&weight, line) in row.iter().zip(y) {
                            for j in 0..TILE {
                                sum[j] += weight * line[j];
                            }
                        }
                        *dst = sum;
                    }
                } else {
                    mixed.copy_from_slice(y);
                }
            }
        }
    }
}
