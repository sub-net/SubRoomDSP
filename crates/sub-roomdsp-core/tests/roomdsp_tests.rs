//! Comprehensive unit, stability, allocation, rotation, HRTF, and adversarial tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use sub_roomdsp_core::gfdn::{InterpMode, DEFAULT_DELAYS_12_48K};
use sub_roomdsp_core::hoa::rotate_dir_z_y_z;
use sub_roomdsp_core::{
    bake_arir_sh, build_vbap_matrix, check_matrix_orthogonality, compute_rt60_edc, crc32c,
    dir_from_y_up, estimate_spectral_radius, hoa_weights, is_coprime_set, rescale_coprime_delays,
    rotate_hoa_quat, rotate_hoa_z_y_z, CoupledGfdn, EarlyReflectionTap, HoaDecoder, HoaOrder,
    HrtfMode, ImageSourceTap, MatrixKind, ReverbSceneParams, SpeakerLayout,
};

struct CountingAlloc;
thread_local! {
    static TRACK_THREAD: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_THREAD.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn crc32c_matches_castagnoli_vector() {
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
}

#[test]
fn default_delays_are_coprime_and_rescale_cleanly() {
    assert!(is_coprime_set(&DEFAULT_DELAYS_12_48K));
    let mut d44 = [0usize; 12];
    rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, 44_100.0, &mut d44).unwrap();
    assert!(is_coprime_set(&d44));
    let mut d96 = [0usize; 12];
    rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, 96_000.0, &mut d96).unwrap();
    assert!(is_coprime_set(&d96));
}

#[test]
fn zero_alloc_realtime_callback_proof() {
    let mut gfdn = Box::new(CoupledGfdn::<12, 24_000>::new());
    gfdn.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    let mut dec = Box::new(HoaDecoder::<9, 64>::new(HoaOrder::Order2, 48_000.0).unwrap());
    let mut params = ReverbSceneParams {
        sky_openness: 0.1,
        mfp_m: 12.0,
        rt60_s: 1.5,
        er_count: 1,
        ..ReverbSceneParams::default()
    };
    params.er_taps[0] =
        EarlyReflectionTap::from_wall(HoaOrder::Order2, [1.0, 0.0, 0.0], 5.0, 0.2, 0.3, 343.0);

    // Assert zero heap allocations on this thread across real-time calls.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK_THREAD.with(|c| c.set(true));
    gfdn.set_params(&params);
    let mut spk = [0.0f32; 2];
    for i in 0..256 {
        let mut hoa = [0.0f32; 9];
        let x = if i == 0 { 1.0 } else { 0.0 };
        gfdn.process_into_hoa(x, &mut hoa);
        rotate_hoa_z_y_z(HoaOrder::Order2, 0.3, 0.1, -0.2, &mut hoa);
        let _ = dec.decode_binaural(&hoa);
        dec.decode_vbap(&hoa, &mut spk);
    }
    TRACK_THREAD.with(|c| c.set(false));
    assert_eq!(ALLOC_COUNT.load(Ordering::SeqCst), 0);
}

#[test]
fn gfdn_rt60_accuracy_bounded_tail_and_zero_dc_drift() {
    // Verify Householder (12 lines), Hadamard (16 lines), and SDN (12 lines) across target RT60s.
    let sr = 48_000.0;
    let delays_16 = [
        887, 941, 1009, 1069, 1129, 1193, 1259, 1327, 1399, 1471, 1543, 1613, 1693, 1777, 1861,
        1949,
    ];
    assert!(is_coprime_set(&delays_16));

    for target_rt60 in [0.5f32, 1.5f32] {
        // Householder coupled
        let mut gfdn = Box::new(CoupledGfdn::<12, 24_000>::new());
        gfdn.configure(sr, &DEFAULT_DELAYS_12_48K, MatrixKind::HouseholderCoupled)
            .unwrap();
        gfdn.set_lfo_enabled(false);
        let params = ReverbSceneParams {
            sky_openness: 0.0,
            mfp_m: 14.0,
            abs_low: 0.0,
            abs_mid: 0.0,
            abs_high: 0.0,
            coupling: 0.25,
            rt60_s: target_rt60,
            intensity: 1.0,
            ..ReverbSceneParams::default()
        };
        gfdn.set_params(&params);
        gfdn.snap_gains();
        let n_samples = (sr * (target_rt60 * 1.4)) as usize;
        let mut ir = vec![0.0f32; n_samples];
        for (i, slot) in ir.iter_mut().enumerate() {
            let mut hoa = [0.0f32; 9];
            gfdn.process_into_hoa(if i == 0 { 1.0 } else { 0.0 }, &mut hoa);
            *slot = hoa[0];
        }
        let est = compute_rt60_edc(&ir, sr).unwrap();
        assert!(
            (est - target_rt60).abs() / target_rt60 <= 0.15,
            "Householder target={target_rt60} est={est}"
        );
        let mean = ir.iter().sum::<f32>() / (ir.len() as f32);
        assert!(mean.abs() < 1e-3, "DC drift {mean}");
        assert!(ir.iter().all(|v| v.is_finite() && v.abs() < 8.0));

        // Hadamard (16 lines)
        let mut had = Box::new(CoupledGfdn::<16, 30_000>::new());
        had.configure(sr, &delays_16, MatrixKind::Hadamard).unwrap();
        had.set_lfo_enabled(true);
        had.set_interp_mode(InterpMode::ThiranAllPass);
        had.set_params(&params);
        had.snap_gains();
        let mut ir_h = vec![0.0f32; n_samples];
        for (i, slot) in ir_h.iter_mut().enumerate() {
            let mut hoa = [0.0f32; 9];
            had.process_into_hoa(if i == 0 { 1.0 } else { 0.0 }, &mut hoa);
            *slot = hoa[0];
        }
        let est_h = compute_rt60_edc(&ir_h, sr).unwrap();
        assert!(
            (est_h - target_rt60).abs() / target_rt60 <= 0.15,
            "Hadamard target={target_rt60} est={est_h}"
        );

        // SDN (12 lines)
        let mut sdn = Box::new(CoupledGfdn::<12, 24_000>::new());
        sdn.configure(sr, &DEFAULT_DELAYS_12_48K, MatrixKind::Sdn)
            .unwrap();
        sdn.set_lfo_enabled(false);
        sdn.set_params(&params);
        sdn.snap_gains();
        let mut ir_s = vec![0.0f32; n_samples];
        for (i, slot) in ir_s.iter_mut().enumerate() {
            let mut hoa = [0.0f32; 9];
            sdn.process_into_hoa(if i == 0 { 1.0 } else { 0.0 }, &mut hoa);
            *slot = hoa[0];
        }
        let est_s = compute_rt60_edc(&ir_s, sr).unwrap();
        assert!(
            (est_s - target_rt60).abs() / target_rt60 <= 0.15,
            "SDN target={target_rt60} est={est_s}"
        );
    }
}

#[test]
fn hoa1_to_hoa3_basis_rotation_and_energy_conservation() {
    let front = hoa_weights::<16>(HoaOrder::Order3, [1.0, 0.0, 0.0]);
    let left = hoa_weights::<16>(HoaOrder::Order3, [0.0, 1.0, 0.0]);
    let up = hoa_weights::<16>(HoaOrder::Order3, [0.0, 0.0, 1.0]);
    assert!((front[0] - 1.0).abs() < 1e-6 && (front[3] - 1.0).abs() < 1e-6);
    assert!((left[1] - 1.0).abs() < 1e-6);
    assert!((up[2] - 1.0).abs() < 1e-6);
    let y_up_front = dir_from_y_up(0.0, 0.0, -1.0);
    assert!((y_up_front[0] - 1.0).abs() < 1e-6);

    // Verify exact real-SH rotation against rotated direction polynomials for orders 1..=3.
    let dirs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.577_350_26, -0.577_350_26, 0.577_350_26],
        [-0.3, 0.7, 0.648_074_1],
    ];
    let angles = [(0.4, 0.7, -0.5), (-1.2, 0.3, 0.9), (2.1, -0.8, 1.4)];
    for &(yaw, pitch, roll) in &angles {
        for &d in &dirs {
            let mut sh_rot = hoa_weights::<16>(HoaOrder::Order3, d);
            let e_before: f32 = sh_rot.iter().map(|v| v * v).sum();
            rotate_hoa_z_y_z(HoaOrder::Order3, yaw, pitch, roll, &mut sh_rot);
            let e_after: f32 = sh_rot.iter().map(|v| v * v).sum();
            assert!(
                (e_before - e_after).abs() < 1e-4,
                "energy drift {e_before} vs {e_after}"
            );

            let d_rot = rotate_dir_z_y_z(yaw, pitch, roll, d);
            let sh_expected = hoa_weights::<16>(HoaOrder::Order3, d_rot);
            for c in 0..16 {
                assert!(
                    (sh_rot[c] - sh_expected[c]).abs() < 1e-4,
                    "yaw={yaw} pitch={pitch} roll={roll} ch={c}: got={} exp={}",
                    sh_rot[c],
                    sh_expected[c]
                );
            }
        }
    }

    // Quaternion identity check (90 deg yaw about +Z).
    let s = core::f32::consts::FRAC_1_SQRT_2;
    let mut sh_q = hoa_weights::<16>(HoaOrder::Order3, [1.0, 0.0, 0.0]);
    rotate_hoa_quat(HoaOrder::Order3, [s, 0.0, 0.0, s], &mut sh_q);
    let sh_l = hoa_weights::<16>(HoaOrder::Order3, [0.0, 1.0, 0.0]);
    for c in 0..16 {
        assert!((sh_q[c] - sh_l[c]).abs() < 1e-4, "quat yaw ch={c}");
    }
}

#[test]
fn woodworth_itd_and_fir_decoder_and_nan_recovery() {
    let mut dec = Box::new(HoaDecoder::<9, 32>::new(HoaOrder::Order2, 48_000.0).unwrap());
    let itd_front = dec.woodworth_itd_s(0.0);
    let itd_right = dec.woodworth_itd_s(1.0);
    assert!(itd_front.abs() < 1e-7);
    assert!(
        (itd_right * 1e6 - 655.4).abs() < 15.0,
        "itd_right_us={}",
        itd_right * 1e6
    );

    // Confirm NaN input recovers cleanly.
    let mut bad = [0.0f32; 9];
    bad[0] = f32::NAN;
    let (l, r) = dec.decode_binaural(&bad);
    assert!(l.is_finite() && r.is_finite());

    // Confirm SH-domain FIR convolution executes exact impulse response across wraparound.
    let taps = 16usize;
    let ch = 9usize;
    let mut fir = vec![0.0f32; ch * 2 * taps];
    // Channel 0 left ear = impulse at lag 3, right ear = impulse at lag 7 (0.5 gain).
    fir[3] = 1.0;
    fir[taps + 7] = 0.5;
    dec.load_hrtf_fir(HrtfMode::MaskedMagLs, taps, &fir)
        .unwrap();
    let mut out_l = Vec::new();
    let mut out_r = Vec::new();
    for i in 0..40 {
        let mut h = [0.0f32; 9];
        if i == 0 {
            h[0] = 1.0;
        }
        let (dl, dr) = dec.decode_binaural(&h);
        out_l.push(dl);
        out_r.push(dr);
    }
    assert!((out_l[3] - 1.0).abs() < 1e-6);
    assert!((out_r[7] - 0.5).abs() < 1e-6);
    assert!(out_l
        .iter()
        .enumerate()
        .all(|(i, &v)| i == 3 || v.abs() < 1e-6));

    // Confirm GFDN recovers cleanly from NaN/Inf/huge spike.
    let mut gfdn = Box::new(CoupledGfdn::<12, 24_000>::new());
    gfdn.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    let mut hoa = [0.0f32; 9];
    gfdn.process_into_hoa(f32::NAN, &mut hoa);
    gfdn.process_into_hoa(f32::INFINITY, &mut hoa);
    gfdn.process_into_hoa(1e9, &mut hoa);
    for _ in 0..128 {
        hoa = [0.0; 9];
        gfdn.process_into_hoa(0.0, &mut hoa);
        assert!(hoa.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn arir_bake_and_vbap_and_orthogonality_checks() {
    let sources = [ImageSourceTap {
        dist_m: 3.43,
        amb_dir: [1.0, 0.0, 0.0],
        reflection_gain: 0.8,
    }];
    let mut arir = vec![0.0f32; 9 * 1024];
    bake_arir_sh(HoaOrder::Order2, 48_000.0, 343.0, &sources, 1024, &mut arir).unwrap();
    // 3.43 m / 343 m/s = 10 ms = 480 samples.
    assert!((arir[480] - 0.8).abs() < 1e-4);

    let mut vbap = [0.0f32; 9 * 4];
    build_vbap_matrix(
        HoaOrder::Order2,
        SpeakerLayout::Quad.directions(),
        true,
        &mut vbap,
    )
    .unwrap();
    assert!(vbap.iter().all(|v| v.is_finite()));

    let id4 = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    assert!(check_matrix_orthogonality(4, &id4).unwrap() < 1e-6);
    assert!(estimate_spectral_radius(4, &id4, &[0.9, 0.8, 0.7, 0.6]).unwrap() < 1.0);
}

#[cfg(feature = "alloc")]
#[test]
fn srd1_roundtrip_and_adversarial_rejections() {
    use sub_roomdsp_core::{
        decode_srd1, encode_srd1, ErTapConfig, GfdnLineConfig, RoomError, RoomPreset, SdnWallNode,
        SRD1_HEADER_LEN,
    };
    let mut preset = RoomPreset {
        hoa_order: HoaOrder::Order2,
        matrix_kind: MatrixKind::HouseholderCoupled,
        ref_sample_rate: 48_000,
        hrtf_mode: HrtfMode::IMagLs,
        hrtf_taps: 16,
        hrtf_sh_fir: Some(vec![0.1; 9 * 2 * 16]),
        speaker_count: 2,
        vbap_matrix: Some(vec![0.25; 9 * 2]),
        gfdn: Some(GfdnLineConfig {
            delays_samples: DEFAULT_DELAYS_12_48K.iter().map(|&d| d as u32).collect(),
            group_ids: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            abs_bands: [0.2, 0.3, 0.5],
            group_rt60_s: vec![1.2, 2.0],
            coupling: 0.3,
        }),
        er_taps: vec![ErTapConfig {
            dist_m: 4.0,
            abs_mid: 0.25,
            abs_high: 0.4,
            dir_xyz: [1.0, 0.0, 0.0],
        }],
        sdn_walls: vec![SdnWallNode {
            pos_xyz: [5.0, 0.0, 0.0],
            abs_bands: [0.1, 0.2, 0.3],
        }],
        meta_utf8: Some(String::from("synthetic-hall")),
        ..RoomPreset::default()
    };

    let bytes = encode_srd1(&preset).unwrap();
    let decoded = decode_srd1(&bytes).unwrap();
    assert_eq!(decoded, preset);

    // Bad magic
    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert_eq!(decode_srd1(&bad).unwrap_err(), RoomError::InvalidMagic);

    // Bad header CRC
    let mut bad = bytes.clone();
    bad[60] ^= 0xFF;
    assert_eq!(decode_srd1(&bad).unwrap_err(), RoomError::HeaderCrcMismatch);

    // Bad payload CRC
    let mut bad = bytes.clone();
    bad[SRD1_HEADER_LEN] ^= 0x01;
    assert_eq!(
        decode_srd1(&bad).unwrap_err(),
        RoomError::PayloadCrcMismatch
    );

    // Truncated input
    assert_eq!(
        decode_srd1(&bytes[..bytes.len() - 4]).unwrap_err(),
        RoomError::TruncatedInput
    );

    // Trailing bytes
    let mut trail = bytes.clone();
    trail.push(0);
    assert_eq!(decode_srd1(&trail).unwrap_err(), RoomError::TrailingBytes);

    // Invalid HOA order (> 3) with recomputed header CRC
    let mut bad = bytes.clone();
    bad[6] = 4;
    let hc = crc32c(&bad[0..60]);
    bad[60..64].copy_from_slice(&hc.to_le_bytes());
    assert_eq!(decode_srd1(&bad).unwrap_err(), RoomError::InvalidOrder);

    // Allocation bomb: payload_len > 16 MiB
    let mut bad = bytes.clone();
    bad[40..48].copy_from_slice(&(32_000_000u64).to_le_bytes());
    let hc = crc32c(&bad[0..60]);
    bad[60..64].copy_from_slice(&hc.to_le_bytes());
    assert_eq!(decode_srd1(&bad).unwrap_err(), RoomError::PayloadTooLarge);

    // Non-finite speed of sound
    let mut bad = bytes.clone();
    bad[24..28].copy_from_slice(&f32::NAN.to_le_bytes());
    let hc = crc32c(&bad[0..60]);
    bad[60..64].copy_from_slice(&hc.to_le_bytes());
    assert_eq!(decode_srd1(&bad).unwrap_err(), RoomError::InvalidHeader);

    // Non-orthogonal custom matrix rejected on encode
    preset.custom_matrix = Some(vec![2.0; 12 * 12]);
    assert_eq!(
        encode_srd1(&preset).unwrap_err(),
        RoomError::NonOrthogonalMatrix
    );
}

#[test]
fn simd_kernels_match_scalar_bit_exact() {
    use sub_roomdsp_core::simd::{axpy_in_place, dot_product};
    let a: Vec<f32> = (0..37).map(|i| ((i as f32) * 0.173).sin()).collect();
    let b: Vec<f32> = (0..37).map(|i| ((i as f32) * 0.291).cos()).collect();
    let mut scalar_dot = 0.0f32;
    for (&x, &y) in a.iter().zip(&b) {
        scalar_dot += x * y;
    }
    let got_dot = dot_product(&a, &b);
    assert_eq!(got_dot.to_bits(), scalar_dot.to_bits());

    let mut dst_ref: Vec<f32> = (0..37).map(|i| (i as f32) * -0.03).collect();
    let mut dst_got = dst_ref.clone();
    let scale = 0.417f32;
    for (d, &w) in dst_ref.iter_mut().zip(&b) {
        *d += w * scale;
    }
    axpy_in_place(&mut dst_got, &b, scale);
    for (i, (&r, &g)) in dst_ref.iter().zip(&dst_got).enumerate() {
        assert_eq!(g.to_bits(), r.to_bits(), "bit mismatch at {i}");
    }
}

#[test]
fn gfdn_rejects_short_delays_and_keeps_lfo_taps_positive() {
    use sub_roomdsp_core::{min_gfdn_delay_samples, RoomError};
    let mut gfdn = Box::new(CoupledGfdn::<12, 24_000>::new());
    let mut delays = DEFAULT_DELAYS_12_48K;
    delays[1] = 8;
    assert_eq!(
        gfdn.configure(48_000.0, &delays, MatrixKind::HouseholderCoupled)
            .unwrap_err(),
        RoomError::InvalidDelayConfig
    );
    assert!(min_gfdn_delay_samples(48_000.0) > 8);
    gfdn.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    gfdn.set_lfo_enabled(false);
    let mut hoa_off = [0.0f32; 9];
    gfdn.process_into_hoa(1.0, &mut hoa_off);
    gfdn.set_lfo_enabled(true);
    for _ in 0..64 {
        let mut hoa = [0.0f32; 9];
        gfdn.process_into_hoa(0.0, &mut hoa);
        assert!(hoa.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn gfdn_lfo_off_does_not_use_modulation_padding_as_delay() {
    let mut a = Box::new(CoupledGfdn::<12, 24_000>::new());
    let mut b = Box::new(CoupledGfdn::<12, 24_000>::new());
    a.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    b.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    a.set_lfo_enabled(false);
    b.set_lfo_enabled(false);
    let params = ReverbSceneParams {
        sky_openness: 0.0,
        intensity: 1.0,
        abs_low: 0.0,
        abs_mid: 0.0,
        abs_high: 0.0,
        ..ReverbSceneParams::default()
    };
    a.set_params(&params);
    b.set_params(&params);
    a.snap_gains();
    b.snap_gains();
    for i in 0..DEFAULT_DELAYS_12_48K[1] + 4 {
        let mut ha = [0.0f32; 9];
        let mut hb = [0.0f32; 9];
        let x = if i == 0 { 1.0 } else { 0.0 };
        a.process_into_hoa(x, &mut ha);
        b.process_into_hoa(x, &mut hb);
        assert_eq!(ha[0].to_bits(), hb[0].to_bits());
    }
    assert_eq!(a.line_length(1), DEFAULT_DELAYS_12_48K[1] + 16);
}

#[test]
fn muted_intensity_still_advances_delay_clocks() {
    let mut gfdn = Box::new(CoupledGfdn::<12, 24_000>::new());
    gfdn.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    let mut params = ReverbSceneParams {
        intensity: 0.0,
        sky_openness: 0.0,
        ..ReverbSceneParams::default()
    };
    gfdn.set_params(&params);
    gfdn.snap_gains();
    for i in 0..32 {
        let mut hoa = [0.0f32; 9];
        gfdn.process_into_hoa(if i == 0 { 1.0 } else { 0.0 }, &mut hoa);
        assert!(hoa.iter().all(|v| v.abs() < 1e-6));
    }
    params.intensity = 1.0;
    gfdn.set_params(&params);
    gfdn.snap_gains();
    let mut energy = 0.0f32;
    for _ in 0..4096 {
        let mut hoa = [0.0f32; 9];
        gfdn.process_into_hoa(0.0, &mut hoa);
        energy += hoa[0] * hoa[0];
    }
    assert!(energy > 0.0, "reverb tail must resume after mute");
}

#[test]
fn woodworth_itd_scales_at_96k_without_hard_clip() {
    let dec48 = Box::new(HoaDecoder::<9, 32>::new(HoaOrder::Order2, 48_000.0).unwrap());
    let mut dec96 = Box::new(HoaDecoder::<9, 32>::new(HoaOrder::Order2, 96_000.0).unwrap());
    let itd = dec48.woodworth_itd_s(1.0);
    assert!((itd - dec96.woodworth_itd_s(1.0)).abs() < 1e-9);
    let taps48 = itd * 48_000.0;
    let taps96 = itd * 96_000.0;
    assert!((taps96 / taps48 - 2.0).abs() < 1e-5);
    let mut hoa = [0.0f32; 9];
    hoa[0] = 1.0;
    hoa[1] = 1.0;
    for _ in 0..256 {
        let (l, r) = dec96.decode_binaural(&hoa);
        assert!(l.is_finite() && r.is_finite());
    }
}

#[cfg(feature = "alloc")]
#[test]
fn srd1_rejects_unused_group_rt60_and_honors_sdn_flag() {
    use sub_roomdsp_core::{
        decode_srd1, encode_srd1, GfdnLineConfig, RoomError, RoomPreset, SdnWallNode,
    };
    let mut preset = RoomPreset {
        gfdn: Some(GfdnLineConfig {
            delays_samples: DEFAULT_DELAYS_12_48K.iter().map(|&d| d as u32).collect(),
            group_ids: vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            abs_bands: [0.2, 0.3, 0.4],
            group_rt60_s: vec![1.2, 0.01],
            coupling: 0.2,
        }),
        ..RoomPreset::default()
    };
    assert_eq!(
        encode_srd1(&preset).unwrap_err(),
        RoomError::UnstableFeedback
    );
    preset.gfdn.as_mut().unwrap().group_rt60_s = vec![1.2, 2.0];
    preset.sdn_walls = vec![SdnWallNode {
        pos_xyz: [1.0, 0.0, 0.0],
        abs_bands: [0.1, 0.2, 0.3],
    }];
    let bytes = encode_srd1(&preset).unwrap();
    let decoded = decode_srd1(&bytes).unwrap();
    assert_eq!(decoded.sdn_walls.len(), 1);

    let mut too_short = preset.clone();
    too_short.gfdn.as_mut().unwrap().delays_samples[0] = 2;
    assert_eq!(
        encode_srd1(&too_short).unwrap_err(),
        RoomError::InvalidDelayConfig
    );
}

#[cfg(feature = "alloc")]
#[test]
fn apply_room_preset_is_transactional_and_loads_512_tap_fir() {
    use sub_roomdsp_core::{
        apply_room_preset, decode_srd1, encode_srd1, GfdnLineConfig, HoaOrder, HrtfMode,
        MatrixKind, RoomPreset, MAX_ENGINE_DELAY_BUF, MAX_HRTF_TAPS,
    };
    let mut gfdn = Box::new(CoupledGfdn::<12, MAX_ENGINE_DELAY_BUF>::new());
    gfdn.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    let mut dec =
        Box::new(HoaDecoder::<16, MAX_HRTF_TAPS>::new(HoaOrder::Order2, 48_000.0).unwrap());
    let mut fir = vec![0.0f32; 9 * 2 * 512];
    fir[3] = 1.0;
    fir[512 + 7] = 0.5;
    let preset = RoomPreset {
        hoa_order: HoaOrder::Order2,
        matrix_kind: MatrixKind::Sdn,
        hrtf_mode: HrtfMode::MaskedMagLs,
        hrtf_taps: 512,
        hrtf_sh_fir: Some(fir),
        speaker_count: 2,
        vbap_matrix: Some(vec![0.2; 18]),
        gfdn: Some(GfdnLineConfig {
            delays_samples: DEFAULT_DELAYS_12_48K.iter().map(|&d| d as u32).collect(),
            group_ids: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            abs_bands: [0.2, 0.3, 0.4],
            group_rt60_s: vec![1.1, 1.9],
            coupling: 0.25,
        }),
        ..RoomPreset::default()
    };
    let bytes = encode_srd1(&preset).unwrap();
    let decoded = decode_srd1(&bytes).unwrap();
    apply_room_preset(&mut gfdn, &mut dec, &decoded, 48_000.0).unwrap();
    assert_eq!(gfdn.matrix_kind(), MatrixKind::Sdn);
    assert!(dec.hrtf_loaded());
    let delays_before = *gfdn.delays();
    let mut bad = decoded.clone();
    bad.hrtf_taps = 2048;
    assert!(apply_room_preset(&mut gfdn, &mut dec, &bad, 48_000.0).is_err());
    assert_eq!(*gfdn.delays(), delays_before);
    assert!(dec.hrtf_loaded());
}

#[cfg(feature = "alloc")]
#[test]
fn runtime_preset_loads_hadamard_and_long_delays() {
    use sub_roomdsp_core::{
        apply_runtime_preset, decode_srd1, encode_srd1, GfdnLineConfig, HoaOrder, MatrixKind,
        RoomPreset, RuntimeGfdn, MAX_HRTF_TAPS,
    };
    let mut gfdn = RuntimeGfdn::new(12).unwrap();
    gfdn.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    let mut dec =
        Box::new(HoaDecoder::<16, MAX_HRTF_TAPS>::new(HoaOrder::Order2, 48_000.0).unwrap());
    let delays_16 = [
        887u32, 941, 1009, 1069, 1129, 1193, 1259, 1327, 1399, 1471, 1543, 1613, 1693, 1777, 1861,
        1949,
    ];
    for n in [4usize, 8, 16] {
        let preset = RoomPreset {
            hoa_order: HoaOrder::Order2,
            matrix_kind: MatrixKind::Hadamard,
            gfdn: Some(GfdnLineConfig {
                delays_samples: delays_16[..n].to_vec(),
                group_ids: vec![0; n],
                abs_bands: [0.2, 0.3, 0.4],
                group_rt60_s: vec![1.2],
                coupling: 0.3,
            }),
            ..RoomPreset::default()
        };
        let decoded = decode_srd1(&encode_srd1(&preset).unwrap()).unwrap();
        apply_runtime_preset(&mut gfdn, &mut dec, &decoded, 48_000.0).unwrap();
        assert_eq!(gfdn.line_count(), n);
        assert_eq!(gfdn.matrix_kind(), MatrixKind::Hadamard);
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
    let decoded = decode_srd1(&encode_srd1(&long).unwrap()).unwrap();
    apply_runtime_preset(&mut gfdn, &mut dec, &decoded, 48_000.0).unwrap();
    assert_eq!(gfdn.line_count(), 12);
}

#[cfg(feature = "alloc")]
#[test]
fn magls_baker_emits_finite_loadable_fir() {
    use sub_roomdsp_core::bake_masked_magls_fir;
    let fir = bake_masked_magls_fir(HoaOrder::Order2, 64, 48_000.0, 1_500.0).unwrap();
    assert_eq!(fir.len(), 9 * 2 * 64);
    assert!(fir.iter().all(|v| v.is_finite()));
    assert!(fir.iter().any(|v| v.abs() > 1e-6));
    let mut dec = Box::new(HoaDecoder::<9, 64>::new(HoaOrder::Order2, 48_000.0).unwrap());
    dec.load_hrtf_fir(HrtfMode::MaskedMagLs, 64, &fir).unwrap();
    let mut hoa = [0.0f32; 9];
    hoa[0] = 1.0;
    let (l, r) = dec.decode_binaural(&hoa);
    assert!(l.is_finite() && r.is_finite());
}

#[cfg(feature = "alloc")]
#[test]
fn srd1_nan_and_truncated_payloads_fail_closed() {
    use sub_roomdsp_core::{decode_srd1, encode_srd1, RoomError, RoomPreset};
    let preset = RoomPreset::default();
    let bytes = encode_srd1(&preset).unwrap();
    assert_eq!(
        decode_srd1(&bytes[..10]).unwrap_err(),
        RoomError::TruncatedInput
    );
    let mut nan = bytes.clone();
    nan[28..32].copy_from_slice(&f32::NAN.to_le_bytes());
    let hc = crc32c(&nan[0..60]);
    nan[60..64].copy_from_slice(&hc.to_le_bytes());
    assert_eq!(decode_srd1(&nan).unwrap_err(), RoomError::InvalidHeader);
}

#[cfg(feature = "alloc")]
fn long_delay_preset(
    lines: usize,
    delay: u32,
    sample_rate: u32,
    matrix: MatrixKind,
) -> sub_roomdsp_core::RoomPreset {
    use sub_roomdsp_core::{GfdnLineConfig, HoaOrder, RoomPreset};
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

#[cfg(feature = "alloc")]
#[test]
fn legal_long_delay_presets_decode_and_render() {
    use sub_roomdsp_core::{
        apply_runtime_preset, decode_srd1, encode_srd1, gfdn_delay_storage_samples, HoaDecoder,
        HoaOrder, MatrixKind, RuntimeGfdn, MAX_DELAY_LINES, MAX_DELAY_SAMPLES, MAX_HRTF_TAPS,
    };

    let cases = [
        long_delay_preset(16, 50_000, 48_000, MatrixKind::Hadamard),
        long_delay_preset(
            MAX_DELAY_LINES,
            (MAX_DELAY_SAMPLES - 1) as u32,
            768_000,
            MatrixKind::Hadamard,
        ),
    ];
    for preset in cases {
        let bytes = encode_srd1(&preset).unwrap();
        let decoded = decode_srd1(&bytes).unwrap();
        let delays: Vec<usize> = decoded
            .gfdn
            .as_ref()
            .unwrap()
            .delays_samples
            .iter()
            .map(|&d| d as usize)
            .collect();
        let sr = decoded.ref_sample_rate as f32;
        let needed = gfdn_delay_storage_samples(&delays, sr).unwrap();
        assert!(needed > 786_432);

        let mut gfdn = RuntimeGfdn::new(12).unwrap();
        gfdn.configure(
            48_000.0,
            &DEFAULT_DELAYS_12_48K,
            MatrixKind::HouseholderCoupled,
        )
        .unwrap();
        let mut dec =
            Box::new(HoaDecoder::<16, MAX_HRTF_TAPS>::new(HoaOrder::Order2, 48_000.0).unwrap());
        apply_runtime_preset(&mut gfdn, &mut dec, &decoded, sr).unwrap();
        assert_eq!(gfdn.line_count(), delays.len());
        let mut hoa = [0.0f32; 16];
        gfdn.process_into_hoa(1.0, &mut hoa);
        let (l, r) = dec.decode_binaural(&hoa);
        assert!(l.is_finite() && r.is_finite());
    }
}
