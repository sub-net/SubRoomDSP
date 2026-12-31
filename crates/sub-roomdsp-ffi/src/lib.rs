//! Panic-safe C99 FFI bindings for `SubRoomDSP`.

use std::ffi::{c_char, c_int, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_roomdsp_core::{
    decode_srd1, rescale_coprime_delays, CoupledGfdn, EarlyReflectionTap, HoaDecoder, HoaOrder,
    MatrixKind, ReverbSceneParams, RoomError, DEFAULT_DELAYS_12_48K,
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
    gfdn: Box<CoupledGfdn<12, 48_000>>,
    decoder: Box<HoaDecoder<16, 256>>,
    last_code: c_int,
    last_error: CString,
}

impl SubRoomDspHandle {
    fn set_err(&mut self, code: c_int, msg: &str) -> c_int {
        self.last_code = code;
        self.last_error = CString::new(msg).unwrap_or_else(|_| CString::new("error").unwrap());
        code
    }

    fn clear_err(&mut self) -> c_int {
        self.last_code = SUB_ROOMDSP_OK;
        self.last_error = CString::new("").unwrap();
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

#[no_mangle]
pub extern "C" fn sub_roomdsp_create(sample_rate_hz: f32, hoa_order: u8) -> *mut SubRoomDspHandle {
    let res = catch_unwind(|| {
        let order = HoaOrder::from_u8(hoa_order).ok()?;
        let mut delays = [0usize; 12];
        rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, sample_rate_hz, &mut delays).ok()?;
        let mut gfdn = Box::new(CoupledGfdn::<12, 48_000>::new());
        gfdn.set_hoa_order(order);
        gfdn.configure(sample_rate_hz, &delays, MatrixKind::HouseholderCoupled)
            .ok()?;
        let decoder = Box::new(HoaDecoder::<16, 256>::new(order, sample_rate_hz).ok()?);
        Some(Box::into_raw(Box::new(SubRoomDspHandle {
            order,
            sample_rate_hz,
            gfdn,
            decoder,
            last_code: SUB_ROOMDSP_OK,
            last_error: CString::new("").unwrap(),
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
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

/// Load and validate an `SRD1` preset into `handle`.
///
/// # Safety
/// `handle` must be valid, and `data` must point to at least `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn sub_roomdsp_load_srd1(
    handle: *mut SubRoomDspHandle,
    data: *const u8,
    len: usize,
) -> c_int {
    if handle.is_null() || data.is_null() {
        return SUB_ROOMDSP_ERR_NULL;
    }
    let h = &mut *handle;
    match catch_unwind(AssertUnwindSafe(|| {
        let bytes = slice::from_raw_parts(data, len);
        let preset = decode_srd1(bytes)?;
        h.order = preset.hoa_order;
        h.gfdn.set_hoa_order(preset.hoa_order);
        h.decoder
            .set_acoustics(preset.speed_of_sound_mps, preset.head_radius_m);
        h.decoder.set_sample_rate(h.sample_rate_hz)?;
        if let Some(ref g) = preset.gfdn {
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
            for (i, &rt) in g.group_rt60_s.iter().take(4).enumerate() {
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
            h.gfdn.set_params(&p);
        }
        if let Some(ref fir) = preset.hrtf_sh_fir {
            h.decoder
                .load_hrtf_fir(preset.hrtf_mode, preset.hrtf_taps, fir)?;
        }
        if let Some(ref vbap) = preset.vbap_matrix {
            h.decoder.load_vbap_matrix(preset.speaker_count, vbap)?;
        }
        Ok::<(), RoomError>(())
    })) {
        Ok(Ok(())) => h.clear_err(),
        Ok(Err(e)) => h.set_err(map_err(e), &e.to_string()),
        Err(_) => h.set_err(SUB_ROOMDSP_ERR_PANIC, "panic in sub_roomdsp_load_srd1"),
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
    let h = &mut *handle;
    match catch_unwind(AssertUnwindSafe(|| {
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
        Ok(()) => h.clear_err(),
        Err(_) => h.set_err(SUB_ROOMDSP_ERR_PANIC, "panic in sub_roomdsp_set_params"),
    }
}

/// Process `frames` mono send samples into stereo binaural output buffers.
///
/// # Safety
/// `handle` must be valid and input/output slices must hold at least `frames` floats.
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
    let h = &mut *handle;
    match catch_unwind(AssertUnwindSafe(|| {
        let input = slice::from_raw_parts(send_mono, frames);
        let left = slice::from_raw_parts_mut(out_left, frames);
        let right = slice::from_raw_parts_mut(out_right, frames);
        for i in 0..frames {
            let mut hoa = [0.0f32; 16];
            h.gfdn.process_into_hoa(input[i], &mut hoa);
            let (dl, dr) = h.decoder.decode_binaural(&hoa);
            left[i] = dl;
            right[i] = dr;
        }
    })) {
        Ok(()) => SUB_ROOMDSP_OK,
        Err(_) => h.set_err(SUB_ROOMDSP_ERR_PANIC, "panic in sub_roomdsp_process_block"),
    }
}

/// Decode one HOA frame into stereo binaural output samples.
///
/// # Safety
/// `handle` must be valid, `hoa_frame` must hold `hoa_channels` floats, and outputs must be writable.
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
    let h = &mut *handle;
    if hoa_channels < h.order.channels() || hoa_channels > 16 {
        return h.set_err(SUB_ROOMDSP_ERR_INVALID, "invalid hoa_channels");
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let src = slice::from_raw_parts(hoa_frame, hoa_channels);
        let mut frame = [0.0f32; 16];
        frame[..hoa_channels].copy_from_slice(src);
        let (dl, dr) = h.decoder.decode_binaural(&frame);
        *out_left = dl;
        *out_right = dr;
    })) {
        Ok(()) => SUB_ROOMDSP_OK,
        Err(_) => h.set_err(
            SUB_ROOMDSP_ERR_PANIC,
            "panic in sub_roomdsp_decode_hoa_binaural",
        ),
    }
}

/// Decode one HOA frame into `speaker_count` VBAP speaker outputs.
///
/// # Safety
/// `handle`, `hoa_frame`, and `out_speakers` must be valid for their given lengths.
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
    let h = &*handle;
    if hoa_channels < h.order.channels()
        || hoa_channels > 16
        || speaker_count < h.decoder.speaker_count()
    {
        return SUB_ROOMDSP_ERR_INVALID;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let src = slice::from_raw_parts(hoa_frame, hoa_channels);
        let mut frame = [0.0f32; 16];
        frame[..hoa_channels].copy_from_slice(src);
        let mut spk = [0.0f32; 32];
        h.decoder.decode_vbap(&frame, &mut spk);
        let dst = slice::from_raw_parts_mut(out_speakers, speaker_count);
        dst.copy_from_slice(&spk[..speaker_count]);
    })) {
        Ok(()) => SUB_ROOMDSP_OK,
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
    (*handle).last_code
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
    (*handle).last_error.as_ptr()
}
