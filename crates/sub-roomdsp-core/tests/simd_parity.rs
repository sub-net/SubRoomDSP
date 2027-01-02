//! Scalar vs SIMD parity across sizes, unaligned tails, and CRC32C vectors.

use sub_roomdsp_core::crc32c;
use sub_roomdsp_core::simd::{
    axpy_in_place, axpy_in_place_scalar, crc32c_update_scalar, dot_product, dot_product_scalar,
    dot_product_stereo, dot_product_stereo_scalar, fwht_in_place, fwht_in_place_scalar, gemv,
    shape_delay_lines, shape_delay_lines_scalar, simd_backend_name,
};

fn make_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut crc = i as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
        }
        *slot = crc;
    }
    table
}

#[test]
fn simd_backend_name_is_nonempty() {
    assert!(!simd_backend_name().is_empty());
}

#[test]
fn dot_axpy_stereo_parity_across_tails() {
    for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 67] {
        let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.173).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.291).cos()).collect();
        let c: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.117).sin()).collect();
        assert_eq!(
            dot_product(&a, &b).to_bits(),
            dot_product_scalar(&a, &b).to_bits(),
            "dot n={n}"
        );
        let (gl, gr) = dot_product_stereo(&a, &b, &c);
        let (sl, sr) = dot_product_stereo_scalar(&a, &b, &c);
        assert_eq!(gl.to_bits(), sl.to_bits(), "stereo L n={n}");
        assert_eq!(gr.to_bits(), sr.to_bits(), "stereo R n={n}");

        let mut dst_s: Vec<f32> = (0..n).map(|i| (i as f32) * -0.03).collect();
        let mut dst_v = dst_s.clone();
        axpy_in_place_scalar(&mut dst_s, &b, 0.417);
        axpy_in_place(&mut dst_v, &b, 0.417);
        for i in 0..n {
            assert_eq!(dst_v[i].to_bits(), dst_s[i].to_bits(), "axpy n={n} i={i}");
        }
    }
}

#[test]
fn stereo_asymmetric_fir_lengths_match_scalar() {
    let hist: Vec<f32> = (0..30).map(|i| ((i as f32) * 0.173).sin()).collect();
    let fir_l: Vec<f32> = (0..30).map(|i| ((i as f32) * 0.291).cos()).collect();
    let fir_r = vec![0.417f32];
    let (gl, gr) = dot_product_stereo(&hist, &fir_l, &fir_r);
    let (sl, sr) = dot_product_stereo_scalar(&hist, &fir_l, &fir_r);
    assert_eq!(gl.to_bits(), sl.to_bits(), "asymmetric stereo L (30,1)");
    assert_eq!(gr.to_bits(), sr.to_bits(), "asymmetric stereo R (30,1)");
    assert_eq!(gl.to_bits(), dot_product_scalar(&hist, &fir_l).to_bits());
    assert_eq!(sr.to_bits(), (hist[0] * fir_r[0]).to_bits());

    let fir_r30: Vec<f32> = (0..30).map(|i| ((i as f32) * 0.117).sin()).collect();
    let fir_l1 = vec![-0.25f32];
    let (gl, gr) = dot_product_stereo(&hist, &fir_l1, &fir_r30);
    let (sl, sr) = dot_product_stereo_scalar(&hist, &fir_l1, &fir_r30);
    assert_eq!(gl.to_bits(), sl.to_bits(), "asymmetric stereo L (1,30)");
    assert_eq!(gr.to_bits(), sr.to_bits(), "asymmetric stereo R (1,30)");
}

#[test]
fn unaligned_tail_slices_match_scalar() {
    let mut raw_a = [0.0f32; 40];
    let mut raw_b = [0.0f32; 40];
    for i in 0..40 {
        raw_a[i] = (i as f32) * 0.01 - 0.2;
        raw_b[i] = 0.3 - (i as f32) * 0.007;
    }
    let a = &raw_a[1..38];
    let b = &raw_b[1..38];
    assert_eq!(
        dot_product(a, b).to_bits(),
        dot_product_scalar(a, b).to_bits()
    );
}

#[test]
fn fwht_and_gemv_and_shape_match_scalar() {
    let mut a = [0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
    let mut b = a;
    fwht_in_place(&mut a);
    fwht_in_place_scalar(&mut b);
    for i in 0..8 {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "fwht {i}");
    }

    let mat = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let x = [0.2, -0.3, 0.4];
    let mut out = [0.0f32; 3];
    gemv(3, &mat, &x, &mut out);
    assert!((out[0] - 0.2).abs() < 1e-6);
    assert!((out[1] + 0.3).abs() < 1e-6);
    assert!((out[2] - 0.4).abs() < 1e-6);

    let samples = [0.2f32, -0.1, 0.05, 0.3, -0.4, 0.15, 0.0, 0.22, -0.07];
    let mut low_s = [0.0f32; 9];
    let mut lp_s = [0.0f32; 9];
    let mut hp_s = [0.0f32; 9];
    let mut out_s = [0.0f32; 9];
    let mut low_v = low_s;
    let mut lp_v = lp_s;
    let mut hp_v = hp_s;
    let mut out_v = out_s;
    shape_delay_lines_scalar(
        &samples, &mut low_s, &mut lp_s, &mut hp_s, 0.04, 0.3, 0.004, 0.8, 0.85, 0.7, &mut out_s,
    );
    shape_delay_lines(
        &samples, &mut low_v, &mut lp_v, &mut hp_v, 0.04, 0.3, 0.004, 0.8, 0.85, 0.7, &mut out_v,
    );
    for i in 0..9 {
        assert!((out_v[i] - out_s[i]).abs() < 1e-6, "shape {i}");
    }
}

#[test]
fn crc32c_matches_scalar_and_castagnoli() {
    let table = make_table();
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    for n in [0usize, 1, 7, 8, 9, 15, 16, 31, 64, 100] {
        let data: Vec<u8> = (0..n).map(|i| (i * 17 + 3) as u8).collect();
        let scalar = crc32c_update_scalar(0, &data, &table);
        assert_eq!(crc32c(&data), scalar, "crc n={n}");
    }
}

#[test]
fn feedback_tiles_preserve_streaming_state_through_wraps_and_tails() {
    use sub_roomdsp_core::{
        gfdn::InterpMode, CoupledGfdn, EarlyReflectionTap, MatrixKind, ReverbSceneParams,
    };
    for kind in [
        MatrixKind::HouseholderCoupled,
        MatrixKind::Hadamard,
        MatrixKind::CustomOrtho,
        MatrixKind::Sdn,
    ] {
        let mut sample = CoupledGfdn::<8, 512>::new();
        let mut block = CoupledGfdn::<8, 512>::new();
        let mut params = ReverbSceneParams {
            coupling: 0.6,
            er_count: 1,
            ..Default::default()
        };
        params.er_taps[0] = EarlyReflectionTap {
            delay_samples_48k: 5,
            gain: 0.4,
            hf_damp: 0.2,
            hoa_weights: [0.35; 16],
        };
        for g in [&mut sample, &mut block] {
            g.configure_grouped(
                48_000.0,
                &[31, 30, 35, 37, 41, 43, 47, 53],
                4,
                &[3, 1, 2, 0, 2, 1, 1, 3],
                kind,
            )
            .unwrap();
            g.set_params(&params);
            if kind == MatrixKind::CustomOrtho {
                let matrix = core::array::from_fn(|i| {
                    core::array::from_fn(|j| if i == j { 0.75 } else { -0.25 })
                });
                g.set_custom_matrix(&matrix).unwrap();
            }
        }
        for pass in 0..4 {
            for g in [&mut sample, &mut block] {
                g.set_lfo_enabled(pass != 1);
                if pass >= 2 {
                    g.set_interp_mode(InterpMode::ThiranAllPass);
                }
                if pass == 3 {
                    params.intensity = 0.0;
                    g.set_params(&params);
                    g.snap_gains();
                }
            }
            let mut input: [f32; 197] = core::array::from_fn(|i| (i as f32 * 0.23).sin());
            input[36] = f32::NAN;
            input[60] = f32::MAX;
            let mut actual = [[0.013; 9]; 198];
            block.process_block(&input, &mut actual);
            for (i, &x) in input.iter().enumerate() {
                let mut expected = [0.013; 9];
                sample.process_into_hoa(x, &mut expected);
                assert_eq!(
                    actual[i].map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "{kind:?} pass {pass} frame {i}"
                );
            }
            assert_eq!(actual[197], [0.013; 9]);
        }
    }
}

#[test]
fn dense_stereo_fir_matches_channel_major_split_reduction() {
    use sub_roomdsp_core::{HoaDecoder, HoaOrder, HrtfMode};
    let mut dec = HoaDecoder::<9, 67>::new(HoaOrder::Order2, 48_000.0).unwrap();
    for taps in [67, 1, 16] {
        let fir: Vec<_> = (0..18 * taps).map(|k| (k as f32 * 0.17).cos()).collect();
        dec.load_hrtf_fir(HrtfMode::MaskedMagLs, taps, &fir)
            .unwrap();
        let mut history = vec![vec![0.0; taps]; 9];
        for i in 0..3 * taps {
            let frame = core::array::from_fn(|c| ((i * 9 + c) as f32 * 0.21).sin());
            let mut expected = [0.0; 2];
            let cur = i % taps;
            for (c, row) in history.iter_mut().enumerate() {
                row[cur] = frame[c];
                for (ear, sum) in expected.iter_mut().enumerate() {
                    let start = (c * 2 + ear) * taps;
                    let rev: Vec<_> = fir[start..start + taps].iter().rev().copied().collect();
                    *sum += dot_product_scalar(&row[cur + 1..], &rev[..taps - cur - 1])
                        + dot_product_scalar(&row[..=cur], &rev[taps - cur - 1..]);
                }
            }
            let (l, r) = dec.decode_binaural(&frame);
            assert_eq!([l, r].map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

#[test]
fn slewing_decay_and_routing_keep_block_parity() {
    use sub_roomdsp_core::{CoupledGfdn, MatrixKind, ReverbSceneParams};
    let delays = [101, 103, 107, 109, 113, 127, 131, 137];
    let mut sample = CoupledGfdn::<8, 2_048>::new();
    let mut block = CoupledGfdn::<8, 2_048>::new();
    let mut params = ReverbSceneParams {
        use_group_rt60: true,
        group_rt60_s: [0.4, 1.6, 1.0, 1.0],
        ..Default::default()
    };
    for g in [&mut sample, &mut block] {
        g.configure(48_000.0, &delays, MatrixKind::HouseholderCoupled)
            .unwrap();
        g.set_params(&params);
    }
    let input: Vec<f32> = (0..1_003).map(|i| (i as f32 * 0.37).sin()).collect();
    for pass in 0..3 {
        params.group_rt60_s[1] = [1.6, 0.5, 2.0][pass];
        params.abs_high = 0.3 * pass as f32;
        sample.set_params(&params);
        block.set_params(&params);
        let mut actual = vec![[0.0; 4]; input.len()];
        block.process_block(&input, &mut actual);
        for (i, &x) in input.iter().enumerate() {
            let mut expected = [0.0; 4];
            sample.process_into_hoa(x, &mut expected);
            assert_eq!(actual[i].map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}
