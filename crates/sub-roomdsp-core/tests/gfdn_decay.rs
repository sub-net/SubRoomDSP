//! Measured decay, coupling, density and width of the GFDN tail.

use sub_roomdsp_core::decay::{decay_anchors_hz, decay_band_ratios};
use sub_roomdsp_core::gfdn::GroupRouting;
use sub_roomdsp_core::{
    compute_rt60_edc, min_gfdn_delay_samples, rescale_coprime_delays, CoupledGfdn, MatrixKind,
    ReverbSceneParams, DEFAULT_DELAYS_12_48K,
};

type Gfdn = CoupledGfdn<12, 50_000>;

fn gfdn(sr: f32, params: &ReverbSceneParams) -> Box<Gfdn> {
    let mut delays = [0usize; 12];
    rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, sr, &mut delays).unwrap();
    let mut g = Box::new(Gfdn::new());
    g.configure(sr, &delays, MatrixKind::HouseholderCoupled)
        .unwrap();
    g.set_params(params);
    g.snap_gains();
    g
}

fn scene(rt60_s: f32, abs: [f32; 3]) -> ReverbSceneParams {
    ReverbSceneParams {
        sky_openness: 0.0,
        mfp_m: 10.0,
        abs_low: abs[0],
        abs_mid: abs[1],
        abs_high: abs[2],
        coupling: 0.3,
        rt60_s,
        ..ReverbSceneParams::default()
    }
}

fn render(g: &mut Gfdn, frames: usize) -> Vec<[f32; 4]> {
    let mut send = vec![0.0f32; frames];
    send[0] = 1.0;
    let mut out = vec![[0.0f32; 4]; frames];
    for (s, o) in send.chunks(256).zip(out.chunks_mut(256)) {
        g.process_block(s, o);
    }
    out
}

fn impulse(g: &mut Gfdn, sr: f32, seconds: f32) -> Vec<f32> {
    render(g, (sr * seconds) as usize)
        .iter()
        .map(|f| f[0])
        .collect()
}

/// Octave band-pass made of three cascaded RBJ biquads.
fn band(ir: &[f32], sr: f32, f: f32) -> Vec<f32> {
    let w = std::f64::consts::TAU * f as f64 / sr as f64;
    let alpha = w.sin() / (2.0 * std::f64::consts::SQRT_2);
    let a0 = 1.0 + alpha;
    let (b0, a1, a2) = (alpha / a0, -2.0 * w.cos() / a0, (1.0 - alpha) / a0);
    let mut x: Vec<f64> = ir.iter().map(|&v| v as f64).collect();
    for _ in 0..3 {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for v in &mut x {
            let y = b0 * (*v - x2) - a1 * y1 - a2 * y2;
            (x2, x1, y2, y1) = (x1, *v, y1, y);
            *v = y;
        }
    }
    x.iter().map(|&v| v as f32).collect()
}

/// Decay time extrapolated from the EDC slope between two levels in dB.
fn slope(ir: &[f32], sr: f32, from_db: f64, to_db: f64) -> f64 {
    let mut edc = vec![0.0f64; ir.len()];
    let mut acc = 0.0;
    for i in (0..ir.len()).rev() {
        acc += (ir[i] as f64).powi(2);
        edc[i] = acc;
    }
    let (mut n, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (i, e) in edc.iter().enumerate() {
        let db = 10.0 * (e / edc[0]).log10();
        if db <= from_db && db >= to_db {
            let t = i as f64 / sr as f64;
            n += 1.0;
            sx += t;
            sy += db;
            sxx += t * t;
            sxy += t * db;
        }
    }
    -60.0 / ((n * sxy - sx * sy) / (n * sxx - sx * sx))
}

fn assert_near(got: f32, want: f32, tol: f32, what: &str) {
    assert!(
        (got / want - 1.0).abs() <= tol,
        "{what}: measured {got:.3} s, target {want:.3} s"
    );
}

#[test]
fn band_rt60_matches_target_with_absorption_and_lfo() {
    let sr = 48_000.0;
    let anchors = decay_anchors_hz(sr);
    for (rt, abs) in [
        (0.4f32, [0.25, 0.35, 0.5]),
        (1.2, [0.25, 0.35, 0.5]),
        (2.5, [0.02, 0.03, 0.05]),
        (1.2, [0.1, 0.2, 0.3]),
        (1.6, [0.12, 0.06, 0.04]),
    ] {
        let ratios = decay_band_ratios(abs[0], abs[1], abs[2]);
        let mut g = gfdn(sr, &scene(rt, abs));
        let ir = impulse(&mut g, sr, rt * 2.2);
        // The 200 Hz octave holds few modes, so its estimate is noisier.
        for (k, tol) in [0.15, 0.06, 0.08].into_iter().enumerate() {
            let got = compute_rt60_edc(&band(&ir, sr, anchors[k]), sr).unwrap();
            assert_near(got, rt * ratios[k], tol, &format!("{rt} {abs:?} band {k}"));
        }
    }
}

#[test]
fn rt60_holds_across_sample_rates() {
    for sr in [8_000.0f32, 96_000.0] {
        let abs = [0.2, 0.3, 0.45];
        let ratios = decay_band_ratios(abs[0], abs[1], abs[2]);
        let anchors = decay_anchors_hz(sr);
        let mut g = gfdn(sr, &scene(0.6, abs));
        let ir = impulse(&mut g, sr, 1.3);
        for k in 1..3 {
            let got = compute_rt60_edc(&band(&ir, sr, anchors[k]), sr).unwrap();
            assert_near(got, 0.6 * ratios[k], 0.08, &format!("{sr} Hz band {k}"));
        }
    }
}

#[test]
fn slewed_parameters_reach_the_new_target() {
    let sr = 24_000.0;
    let mut g = gfdn(sr, &scene(0.3, [0.0; 3]));
    g.set_params(&scene(1.0, [0.0; 3]));
    let silence = vec![0.0f32; 48_000];
    let mut scratch = vec![[0.0f32; 4]; 48_000];
    g.process_block(&silence, &mut scratch);
    let ir = impulse(&mut g, sr, 1.6);
    assert_near(compute_rt60_edc(&ir, sr).unwrap(), 1.0, 0.05, "slewed");
}

#[test]
fn contrasting_groups_decay_with_two_slopes() {
    let sr = 24_000.0;
    let mut p = scene(1.0, [0.0; 3]);
    p.use_group_rt60 = true;
    p.group_rt60_s = [0.5, 1.5, 1.0, 1.0];
    let mut g = gfdn(sr, &p);
    let ir = impulse(&mut g, sr, 3.0);
    let (early, late) = (slope(&ir, sr, -1.0, -10.0), slope(&ir, sr, -30.0, -50.0));
    assert_near(early as f32, 0.5, 0.3, "early slope");
    assert_near(late as f32, 1.5, 0.1, "late slope");

    // Explicit routing can isolate the long group.
    g.reset_state();
    g.set_group_routing(Some(GroupRouting {
        input: [0.0, 1.0, 0.0, 0.0],
        output: [0.0, 1.0, 0.0, 0.0],
        angle_rad: 0.0,
    }));
    g.snap_gains();
    let ir = impulse(&mut g, sr, 2.4);
    assert_near(compute_rt60_edc(&ir, sr).unwrap(), 1.5, 0.06, "isolated");
}

#[test]
fn tail_is_dense_early_and_decorrelated() {
    let sr = 48_000.0;
    let mut g = gfdn(sr, &scene(1.5, [0.0; 3]));
    let out = render(&mut g, 24_000);

    // Normalized echo density of the differenced response around 80 ms.
    let w: Vec<f32> = (3_360..4_320).map(|i| out[i][0] - out[i - 1][0]).collect();
    let sd = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
    let density = w.iter().filter(|v| v.abs() > sd).count() as f32 / w.len() as f32 / 0.3173;
    assert!(density > 0.6, "echo density {density}");

    let corr = |out: &[[f32; 4]]| {
        let (mut ll, mut rr, mut lr) = (0.0f64, 0.0f64, 0.0f64);
        for f in &out[2_400..] {
            let m = (0.68 * f[0] + 0.13 * f[3]) as f64;
            let s = (0.34 * f[1]) as f64;
            let (l, r) = (m + s, m - s);
            ll += l * l;
            rr += r * r;
            lr += l * r;
        }
        let balance_db = 10.0 * (ll / rr).log10();
        assert!(balance_db.abs() < 1.5, "balance {balance_db} dB");
        lr / (ll * rr).sqrt()
    };
    let wide = corr(&out);
    assert!((0.1..0.5).contains(&wide), "correlation {wide}");

    g.reset_state();
    g.set_tail_width(0.58);
    let narrow = corr(&render(&mut g, 24_000));
    assert!(narrow > wide + 0.3, "correlation {narrow}");
}

#[test]
fn extreme_settings_stay_bounded_and_decay() {
    for sr in [8_000.0f32, 48_000.0, 768_000.0] {
        let d = min_gfdn_delay_samples(sr);
        let delays = [d, d + 1, d + 2, d + 3, d + 5, d + 7, d + 11, d + 13];
        for (rt, abs) in [
            (10.0, [0.0, 1.0, 0.0]),
            (10.0, [1.0, 0.0, 1.0]),
            (0.1, [0.0, 0.5, 1.0]),
        ] {
            let mut g = Box::new(CoupledGfdn::<8, 8_192>::new());
            g.configure(sr, &delays, MatrixKind::HouseholderCoupled)
                .unwrap();
            let mut p = scene(rt, abs);
            p.coupling = 1.0;
            g.set_params(&p);
            g.snap_gains();
            let mut send: Vec<f32> = (0..4_096)
                .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
                .collect();
            send[10] = f32::MAX;
            send[2_048..].fill(0.0);
            let mut out = vec![[0.0f32; 4]; 4_096];
            g.process_block(&send, &mut out);
            let energy = |o: &[[f32; 4]]| o.iter().map(|f| f[0] * f[0]).sum::<f32>();
            assert!(out.iter().flatten().all(|v| v.is_finite()));
            send.fill(0.0);
            let mut tail = |g: &mut CoupledGfdn<8, 8_192>| {
                out.fill([0.0; 4]);
                g.process_block(&send, &mut out);
                energy(&out)
            };
            let first = tail(&mut g);
            for _ in 0..8 {
                tail(&mut g);
            }
            let last = tail(&mut g);
            // A 10 s tail barely moves in a few milliseconds at 768 kHz.
            let slack = if rt > 1.0 { 1.5 } else { 0.01 };
            assert!(
                last <= first * slack,
                "{sr} {rt} {abs:?}: {first} -> {last}"
            );
        }
    }
}
