//! Panic-safe C99 FFI bindings for `SubRoomDSP`.

use std::ffi::{c_char, c_int, CStr};
use std::mem::MaybeUninit;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_roomdsp_core::{
    apply_runtime_preset, decode_srd1, rescale_coprime_delays, HoaDecoder, HoaOrder, MatrixKind,
    ReverbSceneParams, RoomError, RuntimeGfdn, DEFAULT_DELAYS_12_48K, MAX_HRTF_TAPS,
    MAX_SAMPLE_RATE_HZ, MAX_SPEAKERS, MIN_SAMPLE_RATE_HZ,
};

pub const SUB_ROOMDSP_OK: c_int = 0;
pub const SUB_ROOMDSP_ERR_NULL: c_int = 1;
pub const SUB_ROOMDSP_ERR_INVALID: c_int = 2;
pub const SUB_ROOMDSP_ERR_FORMAT: c_int = 3;
pub const SUB_ROOMDSP_ERR_PANIC: c_int = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubRoomDspParams {
    pub sky_openness: f32,
    pub mfp_m: f32,
    pub abs_low: f32,
    pub abs_mid: f32,
    pub abs_high: f32,
    pub coupling: f32,
    pub rt60_s: f32,
    pub intensity: f32,
}

pub struct SubRoomDspHandle {
    order: HoaOrder,
    sample_rate_hz: f32,
    gfdn: RuntimeGfdn,
    decoder: Box<HoaDecoder<16, MAX_HRTF_TAPS>>,
    last_code: c_int,
    last_error: &'static CStr,
}

impl SubRoomDspHandle {
    fn set_err(&mut self, code: c_int, msg: &'static CStr) -> c_int {
        self.last_code = code;
        self.last_error = msg;
        code
    }

    fn clear_err(&mut self) -> c_int {
        self.last_code = SUB_ROOMDSP_OK;
        self.last_error = c"";
        SUB_ROOMDSP_OK
    }
}

fn map_err(e: RoomError) -> c_int {
    match e {
        RoomError::InvalidMagic
        | RoomError::UnsupportedVersion
        | RoomError::InvalidHeader
        | RoomError::HeaderCrcMismatch
        | RoomError::PayloadCrcMismatch
        | RoomError::TruncatedInput
        | RoomError::TrailingBytes
        | RoomError::PayloadTooLarge => SUB_ROOMDSP_ERR_FORMAT,
        _ => SUB_ROOMDSP_ERR_INVALID,
    }
}

fn err_cstr(e: RoomError) -> &'static CStr {
    match e {
        RoomError::InvalidMagic => c"invalid SRD1 magic bytes",
        RoomError::UnsupportedVersion => c"unsupported SRD1 version",
        RoomError::InvalidHeader => c"invalid SRD1 header field",
        RoomError::HeaderCrcMismatch => c"SRD1 header CRC32C mismatch",
        RoomError::PayloadCrcMismatch => c"SRD1 payload CRC32C mismatch",
        RoomError::TruncatedInput => c"truncated SRD1 input",
        RoomError::TrailingBytes => c"unexpected trailing bytes after SRD1 payload",
        RoomError::PayloadTooLarge => c"SRD1 payload exceeds MAX_PAYLOAD_BYTES",
        RoomError::InvalidOrder => c"invalid HOA order (expected 1..=3)",
        RoomError::InvalidSampleRate => c"sample rate outside 8000..=768000 Hz",
        RoomError::InvalidDelayConfig => c"invalid delay line configuration",
        RoomError::InvalidMatrixKind => c"invalid feedback matrix kind",
        RoomError::NonOrthogonalMatrix => c"custom feedback matrix is not orthogonal",
        RoomError::UnstableFeedback => c"feedback gain or spectral radius >= 1.0",
        RoomError::InvalidHrtfConfig => c"invalid HRTF filter configuration",
        RoomError::InvalidSpeakerCount => c"invalid speaker count",
        RoomError::InvalidErTapCount => c"invalid early reflection tap count",
        RoomError::NonFiniteValue => c"non-finite floating-point value",
        RoomError::InsufficientData => c"insufficient signal data for analysis",
        RoomError::BufferTooSmall => c"caller buffer is too small",
    }
}

fn aligned_f32(ptr: *const f32) -> bool {
    (ptr as usize).is_multiple_of(core::mem::align_of::<f32>())
}

fn aligned_f32_mut(ptr: *mut f32) -> bool {
    (ptr as usize).is_multiple_of(core::mem::align_of::<f32>())
}

fn ranges_overlap(a: *const f32, b: *const f32, frames: usize) -> bool {
    if frames == 0 {
        return false;
    }
    let bytes = frames.saturating_mul(core::mem::size_of::<f32>());
    let a0 = a as usize;
    let b0 = b as usize;
    let a1 = a0.saturating_add(bytes);
    let b1 = b0.saturating_add(bytes);
    a0 < b1 && b0 < a1
}

fn f32_slice_len_ok(len: usize) -> bool {
    len <= (isize::MAX as usize) / core::mem::size_of::<f32>()
}

fn u8_slice_len_ok(len: usize) -> bool {
    len <= isize::MAX as usize
}

#[no_mangle]
pub extern "C" fn sub_roomdsp_create(sample_rate_hz: f32, hoa_order: u8) -> *mut SubRoomDspHandle {
    let res = catch_unwind(|| {
        if !sample_rate_hz.is_finite()
            || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
        {
            return None;
        }
        let order = HoaOrder::from_u8(hoa_order).ok()?;
        let mut delays = [0usize; 12];
        rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, sample_rate_hz, &mut delays).ok()?;
        let mut gfdn = RuntimeGfdn::new(12).ok()?;
        gfdn.set_hoa_order(order);
        gfdn.configure(sample_rate_hz, &delays, MatrixKind::HouseholderCoupled)
            .ok()?;
        let decoder = Box::new(HoaDecoder::<16, MAX_HRTF_TAPS>::new(order, sample_rate_hz).ok()?);
        Some(Box::into_raw(Box::new(SubRoomDspHandle {
            order,
            sample_rate_hz,
            gfdn,
            decoder,
            last_code: SUB_ROOMDSP_OK,
            last_error: c"",
        })))
    });
    res.ok().flatten().unwrap_or(ptr::null_mut())
}

/// Destroy a handle allocated by [`sub_roomdsp_create`].
///
/// # Safety
/// `handle` must be null or a unique live pointer returned by `sub_roomdsp_create`.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_destroy(handle: *mut SubRoomDspHandle) {
    if !handle.is_null() && handle.is_aligned() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

/// Load and validate an `SRD1` preset into `handle`.
///
/// # Safety
/// `handle` must be valid, and `data` must point to at least `len` readable bytes.
/// A failed load leaves the previous engine state unchanged.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_load_srd1(
    handle: *mut SubRoomDspHandle,
    data: *const u8,
    len: usize,
) -> c_int {
    if handle.is_null() || data.is_null() {
        return SUB_ROOMDSP_ERR_NULL;
    }
    if !handle.is_aligned() {
        return SUB_ROOMDSP_ERR_INVALID;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        if !u8_slice_len_ok(len) {
            return Err((SUB_ROOMDSP_ERR_INVALID, c"preset length exceeds isize::MAX"));
        }
        let bytes = slice::from_raw_parts(data, len);
        let preset = decode_srd1(bytes).map_err(|e| (map_err(e), err_cstr(e)))?;
        apply_runtime_preset(&mut h.gfdn, &mut h.decoder, &preset, h.sample_rate_hz)
            .map_err(|e| (map_err(e), err_cstr(e)))?;
        h.order = preset.hoa_order;
        Ok::<(), (c_int, &'static CStr)>(())
    }));
    match res {
        Ok(Ok(())) => catch_unwind(AssertUnwindSafe(|| (*handle).clear_err()))
            .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
        Ok(Err((code, msg))) => catch_unwind(AssertUnwindSafe(|| (*handle).set_err(code, msg)))
            .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
        Err(_) => catch_unwind(AssertUnwindSafe(|| {
            (*handle).set_err(SUB_ROOMDSP_ERR_PANIC, c"panic in sub_roomdsp_load_srd1")
        }))
        .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
    }
}

/// Update dynamic reverberation parameters with zero heap allocation.
///
/// # Safety
/// `handle` and `params` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_set_params(
    handle: *mut SubRoomDspHandle,
    params: *const SubRoomDspParams,
) -> c_int {
    if handle.is_null() || params.is_null() {
        return SUB_ROOMDSP_ERR_NULL;
    }
    if !handle.is_aligned() || !params.is_aligned() {
        return SUB_ROOMDSP_ERR_INVALID;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        let p = *params;
        let scene = ReverbSceneParams {
            sky_openness: p.sky_openness,
            mfp_m: p.mfp_m,
            abs_low: p.abs_low,
            abs_mid: p.abs_mid,
            abs_high: p.abs_high,
            coupling: p.coupling,
            rt60_s: p.rt60_s,
            intensity: p.intensity,
            ..ReverbSceneParams::default()
        };
        h.gfdn.set_params(&scene);
    })) {
        Ok(()) => catch_unwind(AssertUnwindSafe(|| (*handle).clear_err()))
            .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
        Err(_) => catch_unwind(AssertUnwindSafe(|| {
            (*handle).set_err(SUB_ROOMDSP_ERR_PANIC, c"panic in sub_roomdsp_set_params")
        }))
        .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
    }
}

/// Process `frames` mono send samples into stereo binaural output buffers.
///
/// # Safety
/// `handle` must be valid. `send_mono`, `out_left`, and `out_right` must be
/// 4-byte aligned, hold at least `frames` floats, and must not overlap.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_process_block(
    handle: *mut SubRoomDspHandle,
    send_mono: *const f32,
    out_left: *mut f32,
    out_right: *mut f32,
    frames: usize,
) -> c_int {
    if handle.is_null() || send_mono.is_null() || out_left.is_null() || out_right.is_null() {
        return SUB_ROOMDSP_ERR_NULL;
    }
    if !handle.is_aligned() {
        return SUB_ROOMDSP_ERR_INVALID;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        if !aligned_f32(send_mono) || !aligned_f32_mut(out_left) || !aligned_f32_mut(out_right) {
            return Err((SUB_ROOMDSP_ERR_INVALID, c"unaligned f32 buffer"));
        }
        if !f32_slice_len_ok(frames) {
            return Err((
                SUB_ROOMDSP_ERR_INVALID,
                c"audio buffer length exceeds isize::MAX",
            ));
        }
        if ranges_overlap(send_mono, out_left, frames)
            || ranges_overlap(send_mono, out_right, frames)
            || ranges_overlap(out_left, out_right, frames)
        {
            return Err((SUB_ROOMDSP_ERR_INVALID, c"overlapping audio buffers"));
        }
        let input = slice::from_raw_parts(send_mono, frames);
        let left = slice::from_raw_parts_mut(out_left.cast::<MaybeUninit<f32>>(), frames);
        let right = slice::from_raw_parts_mut(out_right.cast::<MaybeUninit<f32>>(), frames);
        h.gfdn
            .process_stereo_block(&mut h.decoder, input, |i, dl, dr| {
                left[i].write(dl);
                right[i].write(dr);
            });
        Ok::<(), (c_int, &'static CStr)>(())
    }));
    match res {
        Ok(Ok(())) => SUB_ROOMDSP_OK,
        Ok(Err((code, msg))) => catch_unwind(AssertUnwindSafe(|| (*handle).set_err(code, msg)))
            .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
        Err(_) => catch_unwind(AssertUnwindSafe(|| {
            (*handle).set_err(SUB_ROOMDSP_ERR_PANIC, c"panic in sub_roomdsp_process_block")
        }))
        .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
    }
}

/// Decode one HOA frame into stereo binaural output samples.
///
/// # Safety
/// `handle` must be valid, `hoa_frame` must hold `hoa_channels` aligned floats,
/// and `out_left`/`out_right` must be aligned writable floats that do not overlap.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_decode_hoa_binaural(
    handle: *mut SubRoomDspHandle,
    hoa_frame: *const f32,
    hoa_channels: usize,
    out_left: *mut f32,
    out_right: *mut f32,
) -> c_int {
    if handle.is_null() || hoa_frame.is_null() || out_left.is_null() || out_right.is_null() {
        return SUB_ROOMDSP_ERR_NULL;
    }
    if !handle.is_aligned() {
        return SUB_ROOMDSP_ERR_INVALID;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let h = &mut *handle;
        if hoa_channels < h.order.channels() || hoa_channels > 16 {
            return Err((SUB_ROOMDSP_ERR_INVALID, c"invalid hoa_channels"));
        }
        if !aligned_f32(hoa_frame) || !aligned_f32_mut(out_left) || !aligned_f32_mut(out_right) {
            return Err((SUB_ROOMDSP_ERR_INVALID, c"unaligned f32 buffer"));
        }
        if !f32_slice_len_ok(hoa_channels) {
            return Err((
                SUB_ROOMDSP_ERR_INVALID,
                c"audio buffer length exceeds isize::MAX",
            ));
        }
        if ranges_overlap(out_left, out_right, 1) {
            return Err((SUB_ROOMDSP_ERR_INVALID, c"overlapping audio buffers"));
        }
        let src = slice::from_raw_parts(hoa_frame, hoa_channels);
        let mut frame = [0.0f32; 16];
        frame[..hoa_channels].copy_from_slice(src);
        let (dl, dr) = h.decoder.decode_binaural(&frame);
        out_left.write(dl);
        out_right.write(dr);
        Ok::<(), (c_int, &'static CStr)>(())
    }));
    match res {
        Ok(Ok(())) => SUB_ROOMDSP_OK,
        Ok(Err((code, msg))) => catch_unwind(AssertUnwindSafe(|| (*handle).set_err(code, msg)))
            .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
        Err(_) => catch_unwind(AssertUnwindSafe(|| {
            (*handle).set_err(
                SUB_ROOMDSP_ERR_PANIC,
                c"panic in sub_roomdsp_decode_hoa_binaural",
            )
        }))
        .unwrap_or(SUB_ROOMDSP_ERR_PANIC),
    }
}

/// Decode one HOA frame into `speaker_count` VBAP speaker outputs.
///
/// # Safety
/// `handle`, `hoa_frame`, and `out_speakers` must be valid, aligned, and
/// `speaker_count` must be in `1..=32` and at least the loaded speaker count.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_decode_hoa_vbap(
    handle: *const SubRoomDspHandle,
    hoa_frame: *const f32,
    hoa_channels: usize,
    out_speakers: *mut f32,
    speaker_count: usize,
) -> c_int {
    if handle.is_null() || hoa_frame.is_null() || out_speakers.is_null() {
        return SUB_ROOMDSP_ERR_NULL;
    }
    if !handle.is_aligned() {
        return SUB_ROOMDSP_ERR_INVALID;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let h = &*handle;
        if hoa_channels < h.order.channels()
            || hoa_channels > 16
            || speaker_count == 0
            || speaker_count > MAX_SPEAKERS
            || speaker_count < h.decoder.speaker_count()
        {
            return SUB_ROOMDSP_ERR_INVALID;
        }
        if !aligned_f32(hoa_frame) || !aligned_f32_mut(out_speakers) {
            return SUB_ROOMDSP_ERR_INVALID;
        }
        if !f32_slice_len_ok(hoa_channels) || !f32_slice_len_ok(speaker_count) {
            return SUB_ROOMDSP_ERR_INVALID;
        }
        let src = slice::from_raw_parts(hoa_frame, hoa_channels);
        let mut frame = [0.0f32; 16];
        frame[..hoa_channels].copy_from_slice(src);
        let mut spk = [0.0f32; 32];
        h.decoder.decode_vbap(&frame, &mut spk);
        let n = h.decoder.speaker_count();
        let dst = slice::from_raw_parts_mut(out_speakers.cast::<MaybeUninit<f32>>(), speaker_count);
        for (i, slot) in dst.iter_mut().enumerate() {
            slot.write(if i < n { spk[i] } else { 0.0 });
        }
        SUB_ROOMDSP_OK
    })) {
        Ok(rc) => rc,
        Err(_) => SUB_ROOMDSP_ERR_PANIC,
    }
}

/// Return the last status code stored on `handle`.
///
/// # Safety
/// `handle` must be null or a valid live pointer from `sub_roomdsp_create`.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_error_code(handle: *const SubRoomDspHandle) -> c_int {
    if handle.is_null() {
        return SUB_ROOMDSP_ERR_NULL;
    }
    if !handle.is_aligned() {
        return SUB_ROOMDSP_ERR_INVALID;
    }
    catch_unwind(AssertUnwindSafe(|| (*handle).last_code)).unwrap_or(SUB_ROOMDSP_ERR_PANIC)
}

/// Return a NUL-terminated description of the last error on `handle`.
///
/// # Safety
/// `handle` must be null or a valid live pointer from `sub_roomdsp_create`.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_error(handle: *const SubRoomDspHandle) -> *const c_char {
    if handle.is_null() {
        return c"null handle".as_ptr();
    }
    if !handle.is_aligned() {
        return c"unaligned handle".as_ptr();
    }
    catch_unwind(AssertUnwindSafe(|| (*handle).last_error.as_ptr()))
        .unwrap_or_else(|_| c"panic in sub_roomdsp_error".as_ptr())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::MaybeUninit;
    use sub_roomdsp_core::{
        encode_srd1, GfdnLineConfig, HoaOrder, HrtfMode, MatrixKind, RoomPreset,
    };

    #[test]
    fn create_accepts_192k_and_rejects_overlap() {
        let h = sub_roomdsp_create(192_000.0, 2);
        assert!(!h.is_null());
        unsafe {
            let mut send = [0.0f32; 8];
            send[0] = 1.0;
            let mut out = [0.0f32; 8];
            let rc =
                sub_roomdsp_process_block(h, send.as_ptr(), out.as_mut_ptr(), out.as_mut_ptr(), 8);
            assert_eq!(rc, SUB_ROOMDSP_ERR_INVALID);
            sub_roomdsp_destroy(h);
        }
    }

    #[test]
    fn vbap_rejects_speaker_count_above_32() {
        let h = sub_roomdsp_create(48_000.0, 2);
        assert!(!h.is_null());
        unsafe {
            let hoa = [0.0f32; 9];
            let mut spk = [0.0f32; 64];
            let rc = sub_roomdsp_decode_hoa_vbap(h, hoa.as_ptr(), 9, spk.as_mut_ptr(), 33);
            assert_eq!(rc, SUB_ROOMDSP_ERR_INVALID);
            sub_roomdsp_destroy(h);
        }
    }

    #[test]
    fn load_srd1_is_transactional_and_accepts_512_taps() {
        let h = sub_roomdsp_create(48_000.0, 2);
        assert!(!h.is_null());
        let mut fir = vec![0.0f32; 9 * 2 * 512];
        fir[0] = 1.0;
        fir[512] = 1.0;
        let preset = RoomPreset {
            hoa_order: HoaOrder::Order2,
            matrix_kind: MatrixKind::HouseholderCoupled,
            ref_sample_rate: 48_000,
            hrtf_mode: HrtfMode::MaskedMagLs,
            hrtf_taps: 512,
            hrtf_sh_fir: Some(fir),
            speaker_count: 2,
            vbap_matrix: Some(vec![0.25; 9 * 2]),
            gfdn: Some(sub_roomdsp_core::GfdnLineConfig {
                delays_samples: DEFAULT_DELAYS_12_48K.iter().map(|&d| d as u32).collect(),
                group_ids: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                abs_bands: [0.2, 0.3, 0.4],
                group_rt60_s: vec![1.2, 2.0],
                coupling: 0.3,
            }),
            ..RoomPreset::default()
        };
        let bytes = encode_srd1(&preset).unwrap();
        unsafe {
            assert_eq!(
                sub_roomdsp_load_srd1(h, bytes.as_ptr(), bytes.len()),
                SUB_ROOMDSP_OK
            );
            let mut bad = bytes.clone();
            bad[0] = b'X';
            assert_eq!(
                sub_roomdsp_load_srd1(h, bad.as_ptr(), bad.len()),
                SUB_ROOMDSP_ERR_FORMAT
            );
            let mut hoa = [0.0f32; 9];
            hoa[0] = 1.0;
            let mut l = 0.0f32;
            let mut r = 0.0f32;
            assert_eq!(
                sub_roomdsp_decode_hoa_binaural(h, hoa.as_ptr(), 9, &mut l, &mut r),
                SUB_ROOMDSP_OK
            );
            sub_roomdsp_destroy(h);
        }
    }

    #[test]
    fn process_and_vbap_write_uninitialized_outputs() {
        let h = sub_roomdsp_create(48_000.0, 2);
        assert!(!h.is_null());
        unsafe {
            let mut send = [0.0f32; 16];
            send[0] = 1.0;
            let mut left = [MaybeUninit::<f32>::uninit(); 16];
            let mut right = [MaybeUninit::<f32>::uninit(); 16];
            assert_eq!(
                sub_roomdsp_process_block(
                    h,
                    send.as_ptr(),
                    left.as_mut_ptr().cast::<f32>(),
                    right.as_mut_ptr().cast::<f32>(),
                    16
                ),
                SUB_ROOMDSP_OK
            );
            for i in 0..16 {
                assert!(left[i].assume_init().is_finite());
                assert!(right[i].assume_init().is_finite());
            }
            let hoa = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.866];
            let mut spk = [MaybeUninit::<f32>::uninit(); 2];
            assert_eq!(
                sub_roomdsp_decode_hoa_vbap(h, hoa.as_ptr(), 9, spk.as_mut_ptr().cast::<f32>(), 2),
                SUB_ROOMDSP_OK
            );
            assert!(spk[0].assume_init().is_finite());
            assert!(spk[1].assume_init().is_finite());
            sub_roomdsp_destroy(h);
        }
    }

    fn hadamard_delays(n: usize) -> Vec<u32> {
        let base = [
            887u32, 941, 1009, 1069, 1129, 1193, 1259, 1327, 1399, 1471, 1543, 1613, 1693, 1777,
            1861, 1949,
        ];
        base[..n].to_vec()
    }

    fn load_ok(h: *mut SubRoomDspHandle, preset: &RoomPreset) {
        let bytes = encode_srd1(preset).unwrap();
        unsafe {
            assert_eq!(
                sub_roomdsp_load_srd1(h, bytes.as_ptr(), bytes.len()),
                SUB_ROOMDSP_OK,
                "load failed: {}",
                std::ffi::CStr::from_ptr(sub_roomdsp_error(h))
                    .to_str()
                    .unwrap_or("?")
            );
        }
    }

    #[test]
    fn load_srd1_accepts_hadamard_and_long_delays() {
        let h = sub_roomdsp_create(48_000.0, 2);
        assert!(!h.is_null());
        for n in [4usize, 8, 16] {
            let preset = RoomPreset {
                hoa_order: HoaOrder::Order2,
                matrix_kind: MatrixKind::Hadamard,
                gfdn: Some(GfdnLineConfig {
                    delays_samples: hadamard_delays(n),
                    group_ids: vec![0; n],
                    abs_bands: [0.2, 0.3, 0.4],
                    group_rt60_s: vec![1.2],
                    coupling: 0.3,
                }),
                ..RoomPreset::default()
            };
            load_ok(h, &preset);
        }
        let long = RoomPreset {
            hoa_order: HoaOrder::Order2,
            matrix_kind: MatrixKind::HouseholderCoupled,
            gfdn: Some(GfdnLineConfig {
                delays_samples: vec![48_000; 12],
                group_ids: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                abs_bands: [0.2, 0.3, 0.4],
                group_rt60_s: vec![1.2, 2.0],
                coupling: 0.3,
            }),
            ..RoomPreset::default()
        };
        load_ok(h, &long);
        unsafe {
            sub_roomdsp_destroy(h);
        }
    }

    fn long_delay_preset(
        lines: usize,
        delay: u32,
        sample_rate: u32,
        matrix: MatrixKind,
    ) -> RoomPreset {
        RoomPreset {
            hoa_order: HoaOrder::Order2,
            matrix_kind: matrix,
            ref_sample_rate: sample_rate,
            gfdn: Some(GfdnLineConfig {
                delays_samples: vec![delay; lines],
                group_ids: vec![0; lines],
                abs_bands: [0.2, 0.3, 0.4],
                group_rt60_s: vec![2.0],
                coupling: 0.3,
            }),
            ..RoomPreset::default()
        }
    }

    #[test]
    fn load_srd1_accepts_hadamard_16x50000_and_max_legal_delays() {
        use sub_roomdsp_core::{MAX_DELAY_LINES, MAX_DELAY_SAMPLES};
        let cases = [
            (
                48_000.0f32,
                long_delay_preset(16, 50_000, 48_000, MatrixKind::Hadamard),
            ),
            (
                768_000.0f32,
                long_delay_preset(
                    MAX_DELAY_LINES,
                    (MAX_DELAY_SAMPLES - 1) as u32,
                    768_000,
                    MatrixKind::Hadamard,
                ),
            ),
        ];
        for (sr, preset) in cases {
            let h = sub_roomdsp_create(sr, 2);
            assert!(!h.is_null());
            load_ok(h, &preset);
            unsafe {
                let send = [1.0f32, 0.0, 0.0, 0.0];
                let mut left = [0.0f32; 4];
                let mut right = [0.0f32; 4];
                assert_eq!(
                    sub_roomdsp_process_block(
                        h,
                        send.as_ptr(),
                        left.as_mut_ptr(),
                        right.as_mut_ptr(),
                        4
                    ),
                    SUB_ROOMDSP_OK
                );
                assert!(left.iter().all(|v| v.is_finite()));
                assert!(right.iter().all(|v| v.is_finite()));
                sub_roomdsp_destroy(h);
            }
        }
    }
}
