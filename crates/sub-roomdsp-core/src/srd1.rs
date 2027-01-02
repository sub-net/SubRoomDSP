//! Binary preset and filter-table wire format (`SRD1`) with CRC-32C validation
//! and strict allocation-bomb guards.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::analysis::{check_matrix_orthogonality, estimate_spectral_radius};
use crate::crc32c::crc32c;
use crate::decoder::HoaDecoder;
use crate::decoder::HrtfMode;
use crate::gfdn::MatrixKind;
use crate::gfdn::{rescale_coprime_delays, CoupledGfdn, EarlyReflectionTap, ReverbSceneParams};
use crate::hoa::HoaOrder;
use crate::{
    gfdn_delay_storage_samples, min_gfdn_delay_samples, RoomError, DEFAULT_HEAD_RADIUS_M,
    DEFAULT_SPEED_OF_SOUND_MPS, FLAG_HAS_ER, FLAG_HAS_GFDN, FLAG_HAS_HRTF_FIR, FLAG_HAS_SDN_GEOM,
    FLAG_HAS_VBAP, MAX_DELAY_LINES, MAX_DELAY_SAMPLES, MAX_ER_TAPS_CAP, MAX_GROUPS, MAX_HOA_ORDER,
    MAX_HRTF_TAPS, MAX_PAYLOAD_BYTES, MAX_SAMPLE_RATE_HZ, MAX_SDN_WALLS, MAX_SPEAKERS,
    MIN_SAMPLE_RATE_HZ, REF_SAMPLE_RATE_HZ, SRD1_HEADER_LEN, SRD1_MAGIC, SRD1_VERSION,
};

const TAG_GFDN_LINES: u16 = 1;
const TAG_GFDN_MATRIX: u16 = 2;
const TAG_ER_TAPS: u16 = 3;
const TAG_HRTF_SH_FIR: u16 = 4;
const TAG_VBAP_MATRIX: u16 = 5;
const TAG_SDN_WALLS: u16 = 6;
const TAG_META_UTF8: u16 = 7;

/// Parsed 64-byte `SRD1` file header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Srd1Header {
    pub version: u8,
    pub flags: u8,
    pub hoa_order: HoaOrder,
    pub matrix_kind: MatrixKind,
    pub ref_sample_rate: u32,
    pub delay_line_count: u16,
    pub group_count: u16,
    pub er_tap_count: u16,
    pub speaker_count: u16,
    pub hrtf_taps: u16,
    pub speed_of_sound_mps: f32,
    pub head_radius_m: f32,
    pub crossover_hz: f32,
    pub hrtf_mode: HrtfMode,
    pub payload_len: u64,
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
}

/// Serializable GFDN delay-line section (`TAG_GFDN_LINES`).
#[derive(Clone, Debug, PartialEq)]
pub struct GfdnLineConfig {
    pub delays_samples: Vec<u32>,
    pub group_ids: Vec<u8>,
    pub abs_bands: [f32; 3],
    pub group_rt60_s: Vec<f32>,
    pub coupling: f32,
}

/// Serializable early-reflection tap (`TAG_ER_TAPS`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErTapConfig {
    pub dist_m: f32,
    pub abs_mid: f32,
    pub abs_high: f32,
    pub dir_xyz: [f32; 3],
}

/// Serializable SDN wall node geometry and 3-band absorption (`TAG_SDN_WALLS`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdnWallNode {
    pub pos_xyz: [f32; 3],
    pub abs_bands: [f32; 3],
}

/// Complete serializable room-acoustics preset (`SRD1`).
#[derive(Clone, Debug, PartialEq)]
pub struct RoomPreset {
    pub hoa_order: HoaOrder,
    pub matrix_kind: MatrixKind,
    pub ref_sample_rate: u32,
    pub speed_of_sound_mps: f32,
    pub head_radius_m: f32,
    pub crossover_hz: f32,
    pub hrtf_mode: HrtfMode,
    pub gfdn: Option<GfdnLineConfig>,
    pub custom_matrix: Option<Vec<f32>>,
    pub er_taps: Vec<ErTapConfig>,
    pub hrtf_taps: usize,
    pub hrtf_sh_fir: Option<Vec<f32>>,
    pub speaker_count: usize,
    pub vbap_matrix: Option<Vec<f32>>,
    pub sdn_walls: Vec<SdnWallNode>,
    pub meta_utf8: Option<String>,
}

impl Default for RoomPreset {
    fn default() -> Self {
        Self {
            hoa_order: HoaOrder::Order2,
            matrix_kind: MatrixKind::HouseholderCoupled,
            ref_sample_rate: REF_SAMPLE_RATE_HZ as u32,
            speed_of_sound_mps: DEFAULT_SPEED_OF_SOUND_MPS,
            head_radius_m: DEFAULT_HEAD_RADIUS_M,
            crossover_hz: 1_500.0,
            hrtf_mode: HrtfMode::AnalyticalWoodworth,
            gfdn: None,
            custom_matrix: None,
            er_taps: Vec::new(),
            hrtf_taps: 0,
            hrtf_sh_fir: None,
            speaker_count: 0,
            vbap_matrix: None,
            sdn_walls: Vec::new(),
            meta_utf8: None,
        }
    }
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}
#[inline]
fn read_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn push_tlv(out: &mut Vec<u8>, tag: u16, body: &[u8]) {
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
}

/// Parse and validate the 64-byte `SRD1` header without allocating.
pub fn parse_srd1_header(bytes: &[u8]) -> Result<Srd1Header, RoomError> {
    if bytes.len() < SRD1_HEADER_LEN {
        return Err(RoomError::TruncatedInput);
    }
    if bytes[0..4] != SRD1_MAGIC {
        return Err(RoomError::InvalidMagic);
    }
    let stored_hcrc = read_u32(bytes, 60);
    if crc32c(&bytes[0..60]) != stored_hcrc {
        return Err(RoomError::HeaderCrcMismatch);
    }
    let version = bytes[4];
    if version != SRD1_VERSION {
        return Err(RoomError::UnsupportedVersion);
    }
    let flags = bytes[5];
    if bytes[6] > MAX_HOA_ORDER {
        return Err(RoomError::InvalidOrder);
    }
    let hoa_order = HoaOrder::from_u8(bytes[6])?;
    let matrix_kind = MatrixKind::from_u8(bytes[7])?;
    let ref_sample_rate = read_u32(bytes, 8);
    let sr_f = ref_sample_rate as f32;
    if !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sr_f) {
        return Err(RoomError::InvalidSampleRate);
    }
    let delay_line_count = read_u16(bytes, 12);
    if delay_line_count != 0 && !(4..=MAX_DELAY_LINES).contains(&(delay_line_count as usize)) {
        return Err(RoomError::InvalidDelayConfig);
    }
    let group_count = read_u16(bytes, 14);
    if group_count as usize > MAX_GROUPS || (delay_line_count != 0 && group_count == 0) {
        return Err(RoomError::InvalidDelayConfig);
    }
    let er_tap_count = read_u16(bytes, 16);
    if er_tap_count as usize > MAX_ER_TAPS_CAP {
        return Err(RoomError::InvalidErTapCount);
    }
    let speaker_count = read_u16(bytes, 18);
    if speaker_count as usize > MAX_SPEAKERS {
        return Err(RoomError::InvalidSpeakerCount);
    }
    let hrtf_taps = read_u16(bytes, 20);
    if hrtf_taps != 0 && !(16..=MAX_HRTF_TAPS).contains(&(hrtf_taps as usize)) {
        return Err(RoomError::InvalidHrtfConfig);
    }
    if read_u16(bytes, 22) != 0 || bytes[37..40] != [0; 3] || bytes[52..60] != [0; 8] {
        return Err(RoomError::InvalidHeader);
    }
    let speed_of_sound_mps = read_f32(bytes, 24);
    let head_radius_m = read_f32(bytes, 28);
    let crossover_hz = read_f32(bytes, 32);
    if !speed_of_sound_mps.is_finite()
        || !head_radius_m.is_finite()
        || !crossover_hz.is_finite()
        || !(200.0..=500.0).contains(&speed_of_sound_mps)
        || !(0.04..=0.20).contains(&head_radius_m)
        || !(200.0..=10_000.0).contains(&crossover_hz)
    {
        return Err(RoomError::InvalidHeader);
    }
    let hrtf_mode = HrtfMode::from_u8(bytes[36])?;
    let payload_len = read_u64(bytes, 40);
    if payload_len > MAX_PAYLOAD_BYTES as u64 {
        return Err(RoomError::PayloadTooLarge);
    }
    let payload_crc32c = read_u32(bytes, 48);

    Ok(Srd1Header {
        version,
        flags,
        hoa_order,
        matrix_kind,
        ref_sample_rate,
        delay_line_count,
        group_count,
        er_tap_count,
        speaker_count,
        hrtf_taps,
        speed_of_sound_mps,
        head_radius_m,
        crossover_hz,
        hrtf_mode,
        payload_len,
        payload_crc32c,
        header_crc32c: stored_hcrc,
    })
}

/// Effective GFDN line count: explicit delay lines, or the default 12-line set.
fn preset_line_count(preset: &RoomPreset) -> usize {
    preset
        .gfdn
        .as_ref()
        .map(|g| g.delays_samples.len())
        .unwrap_or(12)
}

/// Reject preset combinations that `apply_room_preset` cannot build.
fn validate_preset_apply_deps(preset: &RoomPreset) -> Result<(), RoomError> {
    let n = preset_line_count(preset);
    if !(4..=MAX_DELAY_LINES).contains(&n) {
        return Err(RoomError::InvalidDelayConfig);
    }
    if preset.matrix_kind == MatrixKind::Hadamard && !n.is_power_of_two() {
        return Err(RoomError::InvalidDelayConfig);
    }
    if preset.matrix_kind == MatrixKind::CustomOrtho {
        if preset.gfdn.is_none() {
            return Err(RoomError::InvalidDelayConfig);
        }
        let mat = preset
            .custom_matrix
            .as_ref()
            .ok_or(RoomError::NonOrthogonalMatrix)?;
        if mat.len() != n * n {
            return Err(RoomError::InvalidDelayConfig);
        }
        if check_matrix_orthogonality(n, mat)? > 1e-4 {
            return Err(RoomError::NonOrthogonalMatrix);
        }
    }
    if preset.hrtf_mode != HrtfMode::AnalyticalWoodworth {
        let fir = preset
            .hrtf_sh_fir
            .as_ref()
            .ok_or(RoomError::InvalidHrtfConfig)?;
        let taps = preset.hrtf_taps;
        let ch = preset.hoa_order.channels();
        if fir.is_empty()
            || !(16..=MAX_HRTF_TAPS).contains(&taps)
            || fir.len() != ch * 2 * taps
            || fir.iter().any(|v| !v.is_finite())
        {
            return Err(RoomError::InvalidHrtfConfig);
        }
    }
    Ok(())
}

/// Encode a `RoomPreset` into the little-endian `SRD1` wire format.
pub fn encode_srd1(preset: &RoomPreset) -> Result<Vec<u8>, RoomError> {
    let ch = preset.hoa_order.channels();
    let sr_f = preset.ref_sample_rate as f32;
    if !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sr_f) {
        return Err(RoomError::InvalidSampleRate);
    }
    validate_preset_apply_deps(preset)?;
    if !preset.speed_of_sound_mps.is_finite()
        || !preset.head_radius_m.is_finite()
        || !preset.crossover_hz.is_finite()
        || !(200.0..=500.0).contains(&preset.speed_of_sound_mps)
        || !(0.04..=0.20).contains(&preset.head_radius_m)
        || !(200.0..=10_000.0).contains(&preset.crossover_hz)
    {
        return Err(RoomError::InvalidHeader);
    }

    let mut flags = 0u8;
    let mut payload = Vec::new();
    let mut n_lines = 0u16;
    let mut n_groups = 0u16;

    if let Some(ref gfdn) = preset.gfdn {
        let n = gfdn.delays_samples.len();
        let g = gfdn.group_rt60_s.len();
        if !(4..=MAX_DELAY_LINES).contains(&n)
            || g == 0
            || g > MAX_GROUPS
            || gfdn.group_ids.len() != n
        {
            return Err(RoomError::InvalidDelayConfig);
        }
        if preset.matrix_kind == MatrixKind::Hadamard && !n.is_power_of_two() {
            return Err(RoomError::InvalidDelayConfig);
        }
        if !gfdn.coupling.is_finite() || !(0.0..=1.0).contains(&gfdn.coupling) {
            return Err(RoomError::NonFiniteValue);
        }
        for &a in &gfdn.abs_bands {
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(RoomError::NonFiniteValue);
            }
        }
        let mut gains = vec![0.0f32; n];
        for i in 0..n {
            let d = gfdn.delays_samples[i];
            let min_d = min_gfdn_delay_samples(sr_f) as u32;
            if d < min_d || d >= MAX_DELAY_SAMPLES as u32 {
                return Err(RoomError::InvalidDelayConfig);
            }
            let gid = gfdn.group_ids[i] as usize;
            if gid >= g {
                return Err(RoomError::InvalidDelayConfig);
            }
            let rt60 = gfdn.group_rt60_s[gid];
            let fb = libm::powf(10.0, -3.0 * ((d as f32) / sr_f) / rt60);
            if !fb.is_finite() || fb >= 1.0 {
                return Err(RoomError::UnstableFeedback);
            }
            gains[i] = fb;
        }
        check_gfdn_delay_storage(&gfdn.delays_samples, sr_f)?;
        for &rt60 in &gfdn.group_rt60_s {
            if !rt60.is_finite() || rt60 <= 0.05 {
                return Err(RoomError::UnstableFeedback);
            }
        }
        let mut body = Vec::with_capacity(n * 5 + 16 + g * 4);
        for &d in &gfdn.delays_samples {
            body.extend_from_slice(&d.to_le_bytes());
        }
        body.extend_from_slice(&gfdn.group_ids);
        for &a in &gfdn.abs_bands {
            body.extend_from_slice(&a.to_le_bytes());
        }
        for &rt in &gfdn.group_rt60_s {
            body.extend_from_slice(&rt.to_le_bytes());
        }
        body.extend_from_slice(&gfdn.coupling.to_le_bytes());
        push_tlv(&mut payload, TAG_GFDN_LINES, &body);
        flags |= FLAG_HAS_GFDN;
        n_lines = n as u16;
        n_groups = g as u16;

        if let Some(ref mat) = preset.custom_matrix {
            if mat.len() != n * n {
                return Err(RoomError::InvalidDelayConfig);
            }
            if check_matrix_orthogonality(n, mat)? > 1e-4 {
                return Err(RoomError::NonOrthogonalMatrix);
            }
            if estimate_spectral_radius(n, mat, &gains)? >= 1.0 {
                return Err(RoomError::UnstableFeedback);
            }
            let mut mb = Vec::with_capacity(n * n * 4);
            for &v in mat {
                mb.extend_from_slice(&v.to_le_bytes());
            }
            push_tlv(&mut payload, TAG_GFDN_MATRIX, &mb);
        }
    }

    if !preset.er_taps.is_empty() {
        if preset.er_taps.len() > MAX_ER_TAPS_CAP {
            return Err(RoomError::InvalidErTapCount);
        }
        let mut eb = Vec::with_capacity(preset.er_taps.len() * 24);
        for tap in &preset.er_taps {
            if !tap.dist_m.is_finite()
                || !tap.abs_mid.is_finite()
                || !tap.abs_high.is_finite()
                || tap.dir_xyz.iter().any(|v| !v.is_finite())
            {
                return Err(RoomError::NonFiniteValue);
            }
            eb.extend_from_slice(&tap.dist_m.to_le_bytes());
            eb.extend_from_slice(&tap.abs_mid.to_le_bytes());
            eb.extend_from_slice(&tap.abs_high.to_le_bytes());
            for &c in &tap.dir_xyz {
                eb.extend_from_slice(&c.to_le_bytes());
            }
        }
        push_tlv(&mut payload, TAG_ER_TAPS, &eb);
        flags |= FLAG_HAS_ER;
    }

    if let Some(ref fir) = preset.hrtf_sh_fir {
        let taps = preset.hrtf_taps;
        if !(16..=MAX_HRTF_TAPS).contains(&taps) || fir.len() != ch * 2 * taps {
            return Err(RoomError::InvalidHrtfConfig);
        }
        if fir.iter().any(|v| !v.is_finite()) {
            return Err(RoomError::NonFiniteValue);
        }
        let mut fb = Vec::with_capacity(fir.len() * 4);
        for &v in fir {
            fb.extend_from_slice(&v.to_le_bytes());
        }
        push_tlv(&mut payload, TAG_HRTF_SH_FIR, &fb);
        flags |= FLAG_HAS_HRTF_FIR;
    } else if preset.hrtf_taps != 0 {
        return Err(RoomError::InvalidHrtfConfig);
    }

    if let Some(ref vbap) = preset.vbap_matrix {
        let spk = preset.speaker_count;
        if spk == 0 || spk > MAX_SPEAKERS || vbap.len() != ch * spk {
            return Err(RoomError::InvalidSpeakerCount);
        }
        if vbap.iter().any(|v| !v.is_finite()) {
            return Err(RoomError::NonFiniteValue);
        }
        let mut vb = Vec::with_capacity(vbap.len() * 4);
        for &v in vbap {
            vb.extend_from_slice(&v.to_le_bytes());
        }
        push_tlv(&mut payload, TAG_VBAP_MATRIX, &vb);
        flags |= FLAG_HAS_VBAP;
    } else if preset.speaker_count != 0 {
        return Err(RoomError::InvalidSpeakerCount);
    }

    if !preset.sdn_walls.is_empty() {
        if preset.sdn_walls.len() > MAX_SDN_WALLS {
            return Err(RoomError::InvalidHeader);
        }
        let mut sb = Vec::with_capacity(preset.sdn_walls.len() * 24);
        for wall in &preset.sdn_walls {
            if wall.pos_xyz.iter().any(|v| !v.is_finite())
                || wall.abs_bands.iter().any(|v| !v.is_finite())
            {
                return Err(RoomError::NonFiniteValue);
            }
            for &v in &wall.pos_xyz {
                sb.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &wall.abs_bands {
                sb.extend_from_slice(&v.to_le_bytes());
            }
        }
        push_tlv(&mut payload, TAG_SDN_WALLS, &sb);
        flags |= FLAG_HAS_SDN_GEOM;
    }

    if let Some(ref meta) = preset.meta_utf8 {
        push_tlv(&mut payload, TAG_META_UTF8, meta.as_bytes());
    }

    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(RoomError::PayloadTooLarge);
    }

    let mut out = Vec::with_capacity(SRD1_HEADER_LEN + payload.len());
    out.resize(SRD1_HEADER_LEN, 0);
    out[0..4].copy_from_slice(&SRD1_MAGIC);
    out[4] = SRD1_VERSION;
    out[5] = flags;
    out[6] = preset.hoa_order.as_u8();
    out[7] = preset.matrix_kind as u8;
    out[8..12].copy_from_slice(&preset.ref_sample_rate.to_le_bytes());
    out[12..14].copy_from_slice(&n_lines.to_le_bytes());
    out[14..16].copy_from_slice(&n_groups.to_le_bytes());
    out[16..18].copy_from_slice(&(preset.er_taps.len() as u16).to_le_bytes());
    out[18..20].copy_from_slice(&(preset.speaker_count as u16).to_le_bytes());
    out[20..22].copy_from_slice(&(preset.hrtf_taps as u16).to_le_bytes());
    out[24..28].copy_from_slice(&preset.speed_of_sound_mps.to_le_bytes());
    out[28..32].copy_from_slice(&preset.head_radius_m.to_le_bytes());
    out[32..36].copy_from_slice(&preset.crossover_hz.to_le_bytes());
    out[36] = preset.hrtf_mode as u8;
    out[40..48].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    out[48..52].copy_from_slice(&crc32c(&payload).to_le_bytes());
    let hcrc = crc32c(&out[0..60]);
    out[60..64].copy_from_slice(&hcrc.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decode and validate a complete `SRD1` preset.
pub fn decode_srd1(bytes: &[u8]) -> Result<RoomPreset, RoomError> {
    let hdr = parse_srd1_header(bytes)?;
    let expected_total = SRD1_HEADER_LEN
        .checked_add(hdr.payload_len as usize)
        .ok_or(RoomError::PayloadTooLarge)?;
    if bytes.len() < expected_total {
        return Err(RoomError::TruncatedInput);
    }
    if bytes.len() > expected_total {
        return Err(RoomError::TrailingBytes);
    }
    let payload = &bytes[SRD1_HEADER_LEN..expected_total];
    if crc32c(payload) != hdr.payload_crc32c {
        return Err(RoomError::PayloadCrcMismatch);
    }

    let ch = hdr.hoa_order.channels();
    let sr_f = hdr.ref_sample_rate as f32;
    let mut preset = RoomPreset {
        hoa_order: hdr.hoa_order,
        matrix_kind: hdr.matrix_kind,
        ref_sample_rate: hdr.ref_sample_rate,
        speed_of_sound_mps: hdr.speed_of_sound_mps,
        head_radius_m: hdr.head_radius_m,
        crossover_hz: hdr.crossover_hz,
        hrtf_mode: hdr.hrtf_mode,
        hrtf_taps: hdr.hrtf_taps as usize,
        speaker_count: hdr.speaker_count as usize,
        ..RoomPreset::default()
    };

    let mut pos = 0usize;
    let mut gains: Option<Vec<f32>> = None;
    while pos < payload.len() {
        if payload.len() - pos < 6 {
            return Err(RoomError::TruncatedInput);
        }
        let tag = read_u16(payload, pos);
        let len = read_u32(payload, pos + 2) as usize;
        pos += 6;
        if payload.len() - pos < len {
            return Err(RoomError::TruncatedInput);
        }
        let body = &payload[pos..pos + len];
        pos += len;

        match tag {
            TAG_GFDN_LINES => {
                if (hdr.flags & FLAG_HAS_GFDN) == 0 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let n = hdr.delay_line_count as usize;
                let g = hdr.group_count as usize;
                let expected = n * 4 + n + 12 + g * 4 + 4;
                if n == 0 || g == 0 || len != expected {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut delays_samples = Vec::with_capacity(n);
                let mut off = 0usize;
                for _ in 0..n {
                    let d = read_u32(body, off);
                    let min_d = min_gfdn_delay_samples(sr_f) as u32;
                    if d < min_d || d >= MAX_DELAY_SAMPLES as u32 {
                        return Err(RoomError::InvalidDelayConfig);
                    }
                    delays_samples.push(d);
                    off += 4;
                }
                check_gfdn_delay_storage(&delays_samples, sr_f)?;
                let group_ids = body[off..off + n].to_vec();
                off += n;
                let abs_bands = [
                    read_f32(body, off),
                    read_f32(body, off + 4),
                    read_f32(body, off + 8),
                ];
                off += 12;
                if abs_bands
                    .iter()
                    .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                {
                    return Err(RoomError::NonFiniteValue);
                }
                let mut group_rt60_s = Vec::with_capacity(g);
                for _ in 0..g {
                    let rt = read_f32(body, off);
                    if !rt.is_finite() || rt <= 0.05 {
                        return Err(RoomError::UnstableFeedback);
                    }
                    group_rt60_s.push(rt);
                    off += 4;
                }
                let coupling = read_f32(body, off);
                if !coupling.is_finite() || !(0.0..=1.0).contains(&coupling) {
                    return Err(RoomError::NonFiniteValue);
                }
                let mut gvec = Vec::with_capacity(n);
                for i in 0..n {
                    let gid = group_ids[i] as usize;
                    if gid >= g {
                        return Err(RoomError::InvalidDelayConfig);
                    }
                    let fb = libm::powf(
                        10.0,
                        -3.0 * ((delays_samples[i] as f32) / sr_f) / group_rt60_s[gid],
                    );
                    if !fb.is_finite() || fb >= 1.0 {
                        return Err(RoomError::UnstableFeedback);
                    }
                    gvec.push(fb);
                }
                gains = Some(gvec);
                preset.gfdn = Some(GfdnLineConfig {
                    delays_samples,
                    group_ids,
                    abs_bands,
                    group_rt60_s,
                    coupling,
                });
            }
            TAG_GFDN_MATRIX => {
                let n = hdr.delay_line_count as usize;
                if n == 0 || len != n * n * 4 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut mat = Vec::with_capacity(n * n);
                for i in 0..n * n {
                    let v = read_f32(body, i * 4);
                    if !v.is_finite() {
                        return Err(RoomError::NonFiniteValue);
                    }
                    mat.push(v);
                }
                if check_matrix_orthogonality(n, &mat)? > 1e-4 {
                    return Err(RoomError::NonOrthogonalMatrix);
                }
                if let Some(ref gvec) = gains {
                    if estimate_spectral_radius(n, &mat, gvec)? >= 1.0 {
                        return Err(RoomError::UnstableFeedback);
                    }
                }
                preset.custom_matrix = Some(mat);
            }
            TAG_ER_TAPS => {
                let cnt = hdr.er_tap_count as usize;
                if len != cnt * 24 {
                    return Err(RoomError::InvalidErTapCount);
                }
                let mut taps = Vec::with_capacity(cnt);
                for i in 0..cnt {
                    let off = i * 24;
                    let t = ErTapConfig {
                        dist_m: read_f32(body, off),
                        abs_mid: read_f32(body, off + 4),
                        abs_high: read_f32(body, off + 8),
                        dir_xyz: [
                            read_f32(body, off + 12),
                            read_f32(body, off + 16),
                            read_f32(body, off + 20),
                        ],
                    };
                    if !t.dist_m.is_finite()
                        || !t.abs_mid.is_finite()
                        || !t.abs_high.is_finite()
                        || t.dir_xyz.iter().any(|v| !v.is_finite())
                    {
                        return Err(RoomError::NonFiniteValue);
                    }
                    taps.push(t);
                }
                preset.er_taps = taps;
            }
            TAG_HRTF_SH_FIR => {
                let taps = hdr.hrtf_taps as usize;
                let expected_vals = ch * 2 * taps;
                if taps == 0 || len != expected_vals * 4 {
                    return Err(RoomError::InvalidHrtfConfig);
                }
                let mut fir = Vec::with_capacity(expected_vals);
                for i in 0..expected_vals {
                    let v = read_f32(body, i * 4);
                    if !v.is_finite() {
                        return Err(RoomError::NonFiniteValue);
                    }
                    fir.push(v);
                }
                preset.hrtf_sh_fir = Some(fir);
            }
            TAG_VBAP_MATRIX => {
                let spk = hdr.speaker_count as usize;
                let expected_vals = ch * spk;
                if spk == 0 || len != expected_vals * 4 {
                    return Err(RoomError::InvalidSpeakerCount);
                }
                let mut vbap = Vec::with_capacity(expected_vals);
                for i in 0..expected_vals {
                    let v = read_f32(body, i * 4);
                    if !v.is_finite() {
                        return Err(RoomError::NonFiniteValue);
                    }
                    vbap.push(v);
                }
                preset.vbap_matrix = Some(vbap);
            }
            TAG_SDN_WALLS => {
                if !len.is_multiple_of(24) {
                    return Err(RoomError::InvalidHeader);
                }
                let cnt = len / 24;
                if cnt > MAX_SDN_WALLS {
                    return Err(RoomError::InvalidHeader);
                }
                let mut walls = Vec::with_capacity(cnt);
                for i in 0..cnt {
                    let off = i * 24;
                    let w = SdnWallNode {
                        pos_xyz: [
                            read_f32(body, off),
                            read_f32(body, off + 4),
                            read_f32(body, off + 8),
                        ],
                        abs_bands: [
                            read_f32(body, off + 12),
                            read_f32(body, off + 16),
                            read_f32(body, off + 20),
                        ],
                    };
                    if w.pos_xyz.iter().any(|v| !v.is_finite())
                        || w.abs_bands.iter().any(|v| !v.is_finite())
                    {
                        return Err(RoomError::NonFiniteValue);
                    }
                    walls.push(w);
                }
                preset.sdn_walls = walls;
            }
            TAG_META_UTF8 => {
                let s = core::str::from_utf8(body).map_err(|_| RoomError::InvalidHeader)?;
                preset.meta_utf8 = Some(String::from(s));
            }
            _ => {
                // Unknown TLV tags are skipped safely when length fits within payload_len.
            }
        }
    }

    if (hdr.flags & FLAG_HAS_GFDN) != 0 && preset.gfdn.is_none() {
        return Err(RoomError::InvalidDelayConfig);
    }
    if (hdr.flags & FLAG_HAS_GFDN) == 0 && preset.gfdn.is_some() {
        return Err(RoomError::InvalidDelayConfig);
    }
    if (hdr.flags & FLAG_HAS_ER) != 0 && preset.er_taps.len() != hdr.er_tap_count as usize {
        return Err(RoomError::InvalidErTapCount);
    }
    if (hdr.flags & FLAG_HAS_ER) == 0 && (hdr.er_tap_count > 0 || !preset.er_taps.is_empty()) {
        return Err(RoomError::InvalidErTapCount);
    }
    if (hdr.flags & FLAG_HAS_HRTF_FIR) != 0 && preset.hrtf_sh_fir.is_none() {
        return Err(RoomError::InvalidHrtfConfig);
    }
    if (hdr.flags & FLAG_HAS_VBAP) != 0 && preset.vbap_matrix.is_none() {
        return Err(RoomError::InvalidSpeakerCount);
    }
    if (hdr.flags & FLAG_HAS_SDN_GEOM) != 0 && preset.sdn_walls.is_empty() {
        return Err(RoomError::InvalidHeader);
    }
    if (hdr.flags & FLAG_HAS_SDN_GEOM) == 0 && !preset.sdn_walls.is_empty() {
        return Err(RoomError::InvalidHeader);
    }
    if let (Some(ref mat), Some(ref gvec)) = (&preset.custom_matrix, &gains) {
        let n = hdr.delay_line_count as usize;
        if estimate_spectral_radius(n, mat, gvec)? >= 1.0 {
            return Err(RoomError::UnstableFeedback);
        }
    }
    validate_preset_apply_deps(&preset)?;

    Ok(preset)
}

fn check_gfdn_delay_storage(delays_samples: &[u32], sample_rate_hz: f32) -> Result<(), RoomError> {
    let mut delays = [0usize; MAX_DELAY_LINES];
    if delays_samples.len() > MAX_DELAY_LINES {
        return Err(RoomError::InvalidDelayConfig);
    }
    for (dst, &d) in delays.iter_mut().zip(delays_samples) {
        *dst = d as usize;
    }
    gfdn_delay_storage_samples(&delays[..delays_samples.len()], sample_rate_hz)?;
    Ok(())
}

fn delays_for_engine<const N: usize>(
    preset: &RoomPreset,
    sample_rate_hz: f32,
) -> Result<[usize; N], RoomError> {
    let mut delays = [0usize; N];
    if let Some(ref g) = preset.gfdn {
        if g.delays_samples.len() != N {
            return Err(RoomError::InvalidDelayConfig);
        }
        let src_sr = preset.ref_sample_rate as f32;
        if (src_sr - sample_rate_hz).abs() < 0.5 {
            for (dst, &d) in delays.iter_mut().zip(&g.delays_samples) {
                *dst = d as usize;
            }
        } else {
            let mut as_48k = [0usize; N];
            let to_48k = REF_SAMPLE_RATE_HZ / src_sr;
            for (dst, &d) in as_48k.iter_mut().zip(&g.delays_samples) {
                *dst = (libm::roundf((d as f32) * to_48k) as usize).max(4);
            }
            rescale_coprime_delays(&as_48k, sample_rate_hz, &mut delays)?;
        }
        Ok(delays)
    } else if N == 12 {
        rescale_coprime_delays(
            &crate::gfdn::DEFAULT_DELAYS_12_48K,
            sample_rate_hz,
            &mut delays,
        )?;
        Ok(delays)
    } else {
        Err(RoomError::InvalidDelayConfig)
    }
}

/// Apply a decoded `SRD1` preset transactionally.
///
/// The function builds replacement GFDN and decoder state first. Live `gfdn` and
/// `decoder` stay unchanged when validation or configuration fails.
pub fn apply_room_preset<
    const N: usize,
    const MAX_BUF: usize,
    const CH: usize,
    const MAX_TAPS: usize,
>(
    gfdn: &mut Box<CoupledGfdn<N, MAX_BUF>>,
    decoder: &mut Box<HoaDecoder<CH, MAX_TAPS>>,
    preset: &RoomPreset,
    sample_rate_hz: f32,
) -> Result<(), RoomError> {
    if CH < preset.hoa_order.channels() {
        return Err(RoomError::InvalidOrder);
    }
    validate_preset_apply_deps(preset)?;
    if let Some(ref fir) = preset.hrtf_sh_fir {
        if preset.hrtf_taps > MAX_TAPS
            || fir.len() != preset.hoa_order.channels() * 2 * preset.hrtf_taps
        {
            return Err(RoomError::InvalidHrtfConfig);
        }
    }

    let delays = delays_for_engine::<N>(preset, sample_rate_hz)?;
    let mut next_gfdn = Box::new(CoupledGfdn::<N, MAX_BUF>::new());
    next_gfdn.set_hoa_order(preset.hoa_order);
    next_gfdn.set_speed_of_sound(preset.speed_of_sound_mps);

    if let Some(ref g) = preset.gfdn {
        let groups = g.group_rt60_s.len().clamp(1, MAX_GROUPS);
        let mut group_ids = [0u8; N];
        if g.group_ids.len() != N {
            return Err(RoomError::InvalidDelayConfig);
        }
        group_ids.copy_from_slice(&g.group_ids);
        next_gfdn.configure_grouped(
            sample_rate_hz,
            &delays,
            groups,
            &group_ids,
            preset.matrix_kind,
        )?;
        if preset.matrix_kind == MatrixKind::CustomOrtho {
            let mat_src = preset
                .custom_matrix
                .as_ref()
                .ok_or(RoomError::NonOrthogonalMatrix)?;
            if mat_src.len() != N * N {
                return Err(RoomError::InvalidDelayConfig);
            }
            let mut mat = [[0.0f32; N]; N];
            for i in 0..N {
                for j in 0..N {
                    mat[i][j] = mat_src[i * N + j];
                }
            }
            next_gfdn.set_custom_matrix(&mat)?;
        }
        let mut p = ReverbSceneParams {
            abs_low: g.abs_bands[0],
            abs_mid: g.abs_bands[1],
            abs_high: g.abs_bands[2],
            coupling: g.coupling,
            rt60_s: g.group_rt60_s.first().copied().unwrap_or(1.0),
            sky_openness: 0.1,
            mfp_m: 12.0,
            ..ReverbSceneParams::default()
        };
        for (i, &rt) in g.group_rt60_s.iter().take(MAX_GROUPS).enumerate() {
            p.group_rt60_s[i] = rt;
        }
        p.use_group_rt60 = g.group_rt60_s.len() > 1;
        p.er_count = preset.er_taps.len().min(32);
        for (i, tap) in preset.er_taps.iter().take(p.er_count).enumerate() {
            p.er_taps[i] = EarlyReflectionTap::from_wall(
                preset.hoa_order,
                tap.dir_xyz,
                tap.dist_m,
                tap.abs_mid,
                tap.abs_high,
                preset.speed_of_sound_mps,
            );
        }
        next_gfdn.set_params(&p);
    } else {
        next_gfdn.configure(sample_rate_hz, &delays, preset.matrix_kind)?;
        let mut p = ReverbSceneParams {
            er_count: preset.er_taps.len().min(32),
            ..ReverbSceneParams::default()
        };
        for (i, tap) in preset.er_taps.iter().take(p.er_count).enumerate() {
            p.er_taps[i] = EarlyReflectionTap::from_wall(
                preset.hoa_order,
                tap.dir_xyz,
                tap.dist_m,
                tap.abs_mid,
                tap.abs_high,
                preset.speed_of_sound_mps,
            );
        }
        next_gfdn.set_params(&p);
    }

    let mut next_dec = Box::new(HoaDecoder::<CH, MAX_TAPS>::new(
        preset.hoa_order,
        sample_rate_hz,
    )?);
    next_dec.set_acoustics(preset.speed_of_sound_mps, preset.head_radius_m);
    if let Some(ref fir) = preset.hrtf_sh_fir {
        next_dec.load_hrtf_fir(preset.hrtf_mode, preset.hrtf_taps, fir)?;
    } else {
        next_dec.clear_hrtf();
        if preset.hrtf_mode != crate::decoder::HrtfMode::AnalyticalWoodworth {
            return Err(RoomError::InvalidHrtfConfig);
        }
    }
    if let Some(ref vbap) = preset.vbap_matrix {
        next_dec.load_vbap_matrix(preset.speaker_count, vbap)?;
    }

    *gfdn = next_gfdn;
    *decoder = next_dec;
    Ok(())
}
