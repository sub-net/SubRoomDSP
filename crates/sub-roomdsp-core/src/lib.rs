#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

pub mod analysis;
pub mod crc32c;
pub mod decay;
pub mod decoder;
pub mod gfdn;
pub mod hoa;
pub mod simd;

#[cfg(feature = "alloc")]
pub mod engine;
#[cfg(feature = "alloc")]
pub mod srd1;

pub use analysis::{
    bake_arir_sh, check_matrix_orthogonality, compute_rt60_edc, estimate_spectral_radius,
    ImageSourceTap,
};
pub use crc32c::crc32c;
pub use decoder::{HoaDecoder, HrtfMode};
pub use gfdn::{
    is_coprime_set, rescale_coprime_delays, CoupledGfdn, EarlyReflectionTap, MatrixKind,
    ReverbSceneParams, DEFAULT_DELAYS_12_48K, DEFAULT_ER_BUF_LEN, MAX_ER_TAPS,
};
pub use hoa::{
    build_vbap_matrix, dir_from_y_up, hoa_weights, hoa_weights_slice, in_phase_weight,
    max_re_weight, rotate_hoa_quat, rotate_hoa_z_y_z, HoaOrder, SpeakerLayout,
};

#[cfg(feature = "alloc")]
pub use engine::{apply_runtime_preset, preset_line_count, RuntimeGfdn};
#[cfg(feature = "alloc")]
pub use srd1::{
    apply_room_preset, decode_srd1, encode_srd1, parse_srd1_header, ErTapConfig, GfdnLineConfig,
    RoomPreset, SdnWallNode, Srd1Header,
};

#[cfg(feature = "alloc")]
pub mod magls;
#[cfg(feature = "alloc")]
pub use magls::bake_masked_magls_fir;

/// Reference sample rate in Hz used for default delay lengths and one-pole alphas.
pub const REF_SAMPLE_RATE_HZ: f32 = 48_000.0;
/// Default speed of sound in dry air at 20 °C (m/s).
pub const DEFAULT_SPEED_OF_SOUND_MPS: f32 = 343.0;
/// Default spherical head radius for Woodworth ITD modeling (m).
pub const DEFAULT_HEAD_RADIUS_M: f32 = 0.0875;

/// Wire format magic bytes for `SRD1`.
pub const SRD1_MAGIC: [u8; 4] = *b"SRD1";
/// Supported `SRD1` format version.
pub const SRD1_VERSION: u8 = 1;
/// Fixed header size of `SRD1` in bytes.
pub const SRD1_HEADER_LEN: usize = 64;

/// Allocation-bomb caps enforced on `SRD1` decoding and configuration.
pub const MAX_HOA_ORDER: u8 = 3;
pub const MAX_DELAY_LINES: usize = 64;
pub const MAX_GROUPS: usize = 4;
pub const MAX_DELAY_SAMPLES: usize = 65_536;
pub const MAX_ER_TAPS_CAP: usize = 32;
pub const MAX_SPEAKERS: usize = 32;
pub const MAX_HRTF_TAPS: usize = 1024;
pub const MAX_PAYLOAD_BYTES: usize = 16_777_216;
/// Maximum SDN wall nodes accepted in one `SRD1` payload.
pub const MAX_SDN_WALLS: usize = 256;
/// LFO chorus depth in seconds (`±0.29 ms`).
pub const LFO_MODULATION_S: f32 = 0.000_29;
/// Worst-case LFO pad at `768 kHz`: `ceil(0.00029 * 768000) + 2`.
pub const MAX_LFO_MOD_PAD_SAMPLES: usize = 225;
/// Legal GFDN delay storage for `MAX_DELAY_LINES` at `MAX_DELAY_SAMPLES`
/// plus LFO padding on the four modulated lines.
pub const MAX_ENGINE_DELAY_BUF: usize =
    MAX_DELAY_LINES * (MAX_DELAY_SAMPLES - 1) + 4 * MAX_LFO_MOD_PAD_SAMPLES;

/// Clamp a sample rate into the supported GFDN range.
#[inline]
fn clamped_gfdn_sample_rate(sample_rate_hz: f32) -> f32 {
    if sample_rate_hz.is_finite() {
        sample_rate_hz.clamp(MIN_SAMPLE_RATE_HZ, MAX_SAMPLE_RATE_HZ)
    } else {
        REF_SAMPLE_RATE_HZ
    }
}

/// Samples reserved for LFO chorus on each modulated delay line.
#[inline]
pub fn gfdn_mod_pad_samples(sample_rate_hz: f32) -> usize {
    let sr = clamped_gfdn_sample_rate(sample_rate_hz);
    (libm::ceilf(LFO_MODULATION_S * sr) as usize).saturating_add(2)
}

/// True when delay line `i` always reserves LFO headroom.
#[inline]
pub const fn gfdn_line_is_modulated(i: usize) -> bool {
    matches!(i, 1 | 4 | 7 | 10)
}

/// Checked aggregate delay storage for `delays` at `sample_rate_hz`.
///
/// Each line stores its delay. Modulated lines also store the LFO pad. The
/// result never exceeds [`MAX_ENGINE_DELAY_BUF`].
pub fn gfdn_delay_storage_samples(
    delays: &[usize],
    sample_rate_hz: f32,
) -> Result<usize, RoomError> {
    if delays.is_empty() || delays.len() > MAX_DELAY_LINES {
        return Err(RoomError::InvalidDelayConfig);
    }
    let mod_pad = gfdn_mod_pad_samples(sample_rate_hz);
    let mut total = 0usize;
    for (i, &d) in delays.iter().enumerate() {
        if d >= MAX_DELAY_SAMPLES {
            return Err(RoomError::InvalidDelayConfig);
        }
        let extra = if gfdn_line_is_modulated(i) {
            mod_pad
        } else {
            0
        };
        let line = d.checked_add(extra).ok_or(RoomError::BufferTooSmall)?;
        total = total.checked_add(line).ok_or(RoomError::BufferTooSmall)?;
    }
    if total > MAX_ENGINE_DELAY_BUF {
        return Err(RoomError::BufferTooSmall);
    }
    Ok(total)
}

/// Minimum delay-line length that keeps LFO taps strictly positive.
#[inline]
pub fn min_gfdn_delay_samples(sample_rate_hz: f32) -> usize {
    let mod_pad = gfdn_mod_pad_samples(sample_rate_hz);
    mod_pad.saturating_add(2).max(4)
}

/// Supported sample-rate bounds in Hz.
pub const MIN_SAMPLE_RATE_HZ: f32 = 8_000.0;
pub const MAX_SAMPLE_RATE_HZ: f32 = 768_000.0;

/// Header flag bits for `SRD1`.
pub const FLAG_HAS_GFDN: u8 = 1 << 0;
pub const FLAG_HAS_ER: u8 = 1 << 1;
pub const FLAG_HAS_HRTF_FIR: u8 = 1 << 2;
pub const FLAG_HAS_VBAP: u8 = 1 << 3;
pub const FLAG_HAS_SDN_GEOM: u8 = 1 << 4;

/// Errors returned by `sub-roomdsp-core`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomError {
    InvalidMagic,
    UnsupportedVersion,
    InvalidHeader,
    HeaderCrcMismatch,
    PayloadCrcMismatch,
    TruncatedInput,
    TrailingBytes,
    PayloadTooLarge,
    InvalidOrder,
    InvalidSampleRate,
    InvalidDelayConfig,
    InvalidMatrixKind,
    NonOrthogonalMatrix,
    UnstableFeedback,
    InvalidHrtfConfig,
    InvalidSpeakerCount,
    InvalidErTapCount,
    NonFiniteValue,
    InsufficientData,
    BufferTooSmall,
}

impl core::fmt::Display for RoomError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let msg = match self {
            Self::InvalidMagic => "invalid SRD1 magic bytes",
            Self::UnsupportedVersion => "unsupported SRD1 version",
            Self::InvalidHeader => "invalid SRD1 header field",
            Self::HeaderCrcMismatch => "SRD1 header CRC32C mismatch",
            Self::PayloadCrcMismatch => "SRD1 payload CRC32C mismatch",
            Self::TruncatedInput => "truncated SRD1 input",
            Self::TrailingBytes => "unexpected trailing bytes after SRD1 payload",
            Self::PayloadTooLarge => "SRD1 payload exceeds MAX_PAYLOAD_BYTES",
            Self::InvalidOrder => "invalid HOA order (expected 1..=3)",
            Self::InvalidSampleRate => "sample rate outside 8000..=768000 Hz",
            Self::InvalidDelayConfig => "invalid delay line configuration",
            Self::InvalidMatrixKind => "invalid feedback matrix kind",
            Self::NonOrthogonalMatrix => "custom feedback matrix is not orthogonal",
            Self::UnstableFeedback => "feedback gain or spectral radius >= 1.0",
            Self::InvalidHrtfConfig => "invalid HRTF filter configuration",
            Self::InvalidSpeakerCount => "invalid speaker count",
            Self::InvalidErTapCount => "invalid early reflection tap count",
            Self::NonFiniteValue => "non-finite floating-point value",
            Self::InsufficientData => "insufficient signal data for analysis",
            Self::BufferTooSmall => "caller buffer is too small",
        };
        f.write_str(msg)
    }
}

/// Replace non-finite values with `0.0` for real-time audio safety.
#[inline]
pub fn finite(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Speed of sound in dry air (m/s) at ambient temperature `temp_c` (°C).
#[inline]
pub fn speed_of_sound_mps(temp_c: f32) -> f32 {
    let t = finite(temp_c).clamp(-50.0, 60.0);
    331.3 + 0.606 * t
}

/// Preserve the time constant of a one-pole coefficient tuned at `48_000 Hz`.
#[inline]
pub fn rescale_alpha(alpha_ref: f32, sample_rate_hz: f32) -> f32 {
    let a = finite(alpha_ref).clamp(0.0, 0.999_999);
    let sr = finite(sample_rate_hz).clamp(MIN_SAMPLE_RATE_HZ, MAX_SAMPLE_RATE_HZ);
    let ratio = (REF_SAMPLE_RATE_HZ / sr) as f64;
    let res = -libm::expm1(libm::log1p(-(a as f64)) * ratio);
    (res as f32).clamp(0.0, 0.999_999)
}

/// Normalize a 3D vector, returning `fallback` when degenerate or non-finite.
#[inline]
pub(crate) fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return fallback;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq <= 1e-12 {
        return fallback;
    }
    let inv = 1.0 / libm::sqrtf(len_sq);
    [v[0] * inv, v[1] * inv, v[2] * inv]
}
