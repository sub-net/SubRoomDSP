//! Command-line tool for `SubRoomDSP` (`info`, `verify`, `render-ir`, `analyze`, `bake-magls`, `bench`).

use std::env;
use std::fs;
use std::time::Instant;

use sub_roomdsp_core::{
    apply_runtime_preset, bake_masked_magls_fir, compute_rt60_edc, decode_srd1, encode_srd1,
    parse_srd1_header, CoupledGfdn, EarlyReflectionTap, ErTapConfig, GfdnLineConfig, HoaDecoder,
    HoaOrder, HrtfMode, MatrixKind, ReverbSceneParams, RoomPreset, RuntimeGfdn,
    DEFAULT_DELAYS_12_48K, MAX_HRTF_TAPS,
};

fn usage() -> ! {
    eprintln!(
        "Usage:\n  \
         sub-roomdsp info <preset.srd1>\n  \
         sub-roomdsp verify <preset.srd1>\n  \
         sub-roomdsp render-ir [--synthetic | --preset <file>] --seconds <s> --output <out.wav>\n  \
         sub-roomdsp analyze <input.wav>\n  \
         sub-roomdsp bake-magls --order <1|2|3> --taps <16..1024> --output <out.srd1>\n  \
         sub-roomdsp bake-arir --order <1|2|3> --frames <N> [--gpu] --output <out.f32>\n  \
         sub-roomdsp bench [--json]"
    );
    std::process::exit(2);
}

fn fail(err: impl core::fmt::Display) -> ! {
    eprintln!("error: {err}");
    std::process::exit(1);
}

fn magls_preset(order: HoaOrder, taps: usize, mode: HrtfMode) -> RoomPreset {
    let ch = order.channels();
    let fir = bake_masked_magls_fir(order, taps, 48_000.0, 1_500.0).expect("bake MagLS FIR");
    RoomPreset {
        hoa_order: order,
        matrix_kind: MatrixKind::HouseholderCoupled,
        ref_sample_rate: 48_000,
        hrtf_mode: mode,
        hrtf_taps: taps,
        hrtf_sh_fir: Some(fir),
        speaker_count: 2,
        vbap_matrix: Some(vec![0.25; ch * 2]),
        gfdn: Some(GfdnLineConfig {
            delays_samples: DEFAULT_DELAYS_12_48K.iter().map(|&d| d as u32).collect(),
            group_ids: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            abs_bands: [0.18, 0.28, 0.42],
            group_rt60_s: vec![1.2, 2.2],
            coupling: 0.35,
        }),
        er_taps: vec![
            ErTapConfig {
                dist_m: 4.5,
                abs_mid: 0.2,
                abs_high: 0.35,
                dir_xyz: [1.0, 0.0, 0.0],
            },
            ErTapConfig {
                dist_m: 6.2,
                abs_mid: 0.25,
                abs_high: 0.40,
                dir_xyz: [0.0, 1.0, 0.0],
            },
        ],
        meta_utf8: Some(String::from("synthetic-coupled-hall")),
        ..RoomPreset::default()
    }
}

fn write_stereo_wav_f32(path: &str, sr: u32, left: &[f32], right: &[f32]) -> std::io::Result<()> {
    let frames = left.len().min(right.len());
    let data_bytes = (frames * 2 * 4) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 8).to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes());
    buf.extend_from_slice(&32u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        buf.extend_from_slice(&left[i].to_le_bytes());
        buf.extend_from_slice(&right[i].to_le_bytes());
    }
    fs::write(path, buf)
}

fn read_wav_mono_f32(path: &str) -> Result<(u32, Vec<f32>), String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid WAV header".into());
    }
    let fmt = u16::from_le_bytes([bytes[20], bytes[21]]);
    let ch = u16::from_le_bytes([bytes[22], bytes[23]]) as usize;
    let sr = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
    let mut off = 12usize;
    let mut data = &[][..];
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        off += 8;
        if off + sz > bytes.len() {
            return Err("truncated WAV chunk".into());
        }
        if id == b"data" {
            data = &bytes[off..off + sz];
            break;
        }
        off += sz + (sz & 1);
    }
    if ch == 0 || data.is_empty() {
        return Err("empty WAV data chunk".into());
    }
    let mut mono = Vec::new();
    if fmt == 3 && bits == 32 {
        let step = ch * 4;
        for frame in data.chunks_exact(step) {
            let mut s = 0.0f32;
            for c in 0..ch {
                s += f32::from_le_bytes([
                    frame[c * 4],
                    frame[c * 4 + 1],
                    frame[c * 4 + 2],
                    frame[c * 4 + 3],
                ]);
            }
            mono.push(s / (ch as f32));
        }
    } else if fmt == 1 && bits == 16 {
        let step = ch * 2;
        for frame in data.chunks_exact(step) {
            let mut s = 0.0f32;
            for c in 0..ch {
                let v = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                s += (v as f32) / 32_768.0;
            }
            mono.push(s / (ch as f32));
        }
    } else {
        return Err("unsupported WAV format (expected 32-bit float or 16-bit PCM)".into());
    }
    Ok((sr, mono))
}

fn print_bench(json: bool, metric: &str, ms_per_block: f64, rt_x: f64, sink: f32) {
    if json {
        println!(
            "{{\"metric\":\"{metric}\",\"ms_per_block\":{ms_per_block:.6},\"realtime_x\":{rt_x:.3},\"sink\":{sink:.4}}}"
        );
    } else {
        println!(
            "{metric}: {ms_per_block:.4} ms/256-sample block ({rt_x:.1}x real-time, sink={sink:.4})"
        );
    }
}

fn bench_gfdn_decode<const N: usize, const BUF: usize, const CH: usize, const TAPS: usize>(
    sr: f32,
    delays: &[usize; N],
    matrix: MatrixKind,
    order: HoaOrder,
    fir_taps: Option<usize>,
    custom: bool,
) -> (f64, f32) {
    let blocks = 200usize;
    let mut gfdn = Box::new(CoupledGfdn::<N, BUF>::new());
    gfdn.configure(sr, delays, matrix).unwrap();
    if custom {
        let mut mat = [[0.0f32; N]; N];
        for (i, row) in mat.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        gfdn.set_custom_matrix(&mat).unwrap();
    }
    gfdn.set_hoa_order(order);
    let params = ReverbSceneParams {
        sky_openness: 0.1,
        mfp_m: 12.0,
        rt60_s: 1.5,
        er_count: 6,
        ..ReverbSceneParams::default()
    };
    gfdn.set_params(&params);
    let mut dec = Box::new(HoaDecoder::<CH, TAPS>::new(order, sr).unwrap());
    if let Some(taps) = fir_taps {
        let ch = order.channels();
        let mut fir = vec![0.0f32; ch * 2 * taps];
        fir[0] = 0.7;
        fir[taps] = 0.7;
        dec.load_hrtf_fir(sub_roomdsp_core::HrtfMode::MaskedMagLs, taps, &fir)
            .unwrap();
    }
    let mut sink = 0.0f32;
    let t0 = Instant::now();
    let mut send = [0.001; 256];
    send[0] = 1.0;
    for _ in 0..blocks {
        let mut hoa = [[0.0; CH]; 256];
        gfdn.process_block(&send, &mut hoa);
        for frame in &hoa {
            let (l, r) = dec.decode_binaural(frame);
            sink += l + r;
        }
        send[0] = 0.001;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (blocks as f64);
    (ms, sink)
}

fn run_extra_benches(json: bool) {
    let delays_16 = [
        887, 941, 1009, 1069, 1129, 1193, 1259, 1327, 1399, 1471, 1543, 1613, 1693, 1777, 1861,
        1949,
    ];
    let cases: [(&str, f64, f32, f32); 7] = [
        {
            let (ms, sink) = bench_gfdn_decode::<12, 24_000, 9, 64>(
                48_000.0,
                &DEFAULT_DELAYS_12_48K,
                MatrixKind::HouseholderCoupled,
                HoaOrder::Order2,
                Some(64),
                false,
            );
            ("gfdn12+hoa2_fir64", ms, sink, 48_000.0)
        },
        {
            let (ms, sink) = bench_gfdn_decode::<12, 24_000, 9, 256>(
                48_000.0,
                &DEFAULT_DELAYS_12_48K,
                MatrixKind::HouseholderCoupled,
                HoaOrder::Order2,
                Some(256),
                false,
            );
            ("gfdn12+hoa2_fir256", ms, sink, 48_000.0)
        },
        {
            let (ms, sink) = bench_gfdn_decode::<12, 24_000, 16, 64>(
                48_000.0,
                &DEFAULT_DELAYS_12_48K,
                MatrixKind::HouseholderCoupled,
                HoaOrder::Order3,
                None,
                false,
            );
            ("gfdn12+hoa3_analytical", ms, sink, 48_000.0)
        },
        {
            let (ms, sink) = bench_gfdn_decode::<16, 30_000, 9, 64>(
                48_000.0,
                &delays_16,
                MatrixKind::Hadamard,
                HoaOrder::Order2,
                None,
                false,
            );
            ("hadamard16+hoa2_analytical", ms, sink, 48_000.0)
        },
        {
            let (ms, sink) = bench_gfdn_decode::<12, 24_000, 9, 64>(
                48_000.0,
                &DEFAULT_DELAYS_12_48K,
                MatrixKind::CustomOrtho,
                HoaOrder::Order2,
                None,
                true,
            );
            ("customortho12+hoa2_analytical", ms, sink, 48_000.0)
        },
        {
            let (ms, sink) = bench_gfdn_decode::<12, 24_000, 9, 64>(
                48_000.0,
                &DEFAULT_DELAYS_12_48K,
                MatrixKind::HouseholderCoupled,
                HoaOrder::Order2,
                None,
                false,
            );
            ("gfdn12+hoa2_analytical_48k", ms, sink, 48_000.0)
        },
        {
            let mut d96 = [0usize; 12];
            sub_roomdsp_core::rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, 96_000.0, &mut d96)
                .unwrap();
            let (ms, sink) = bench_gfdn_decode::<12, 48_000, 9, 64>(
                96_000.0,
                &d96,
                MatrixKind::HouseholderCoupled,
                HoaOrder::Order2,
                None,
                false,
            );
            ("gfdn12+hoa2_analytical_96k", ms, sink, 96_000.0)
        },
    ];
    for (name, ms, sink, sr) in cases {
        let block_ms_audio = 256.0 / (sr as f64) * 1000.0;
        let rt = block_ms_audio / ms.max(1e-6);
        print_bench(json, name, ms, rt, sink);
    }
}

fn render_ir(args: &[String]) -> Result<(), String> {
    let mut seconds = 1.5f32;
    let mut out = String::new();
    let mut preset_path: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--synthetic" => i += 1,
            "--preset" => {
                let path = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("missing --preset path"))?;
                preset_path = Some(path.clone());
                i += 2;
            }
            "--seconds" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("missing --seconds value"))?;
                seconds = raw
                    .parse()
                    .map_err(|_| String::from("invalid --seconds value"))?;
                i += 2;
            }
            "--output" => {
                let path = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("missing --output path"))?;
                out = path.clone();
                i += 2;
            }
            _ => usage(),
        }
    }
    if out.is_empty() {
        usage();
    }
    let mut sr = 48_000.0f32;
    let mut gfdn = RuntimeGfdn::new(12).map_err(|e| e.to_string())?;
    gfdn.configure(sr, &DEFAULT_DELAYS_12_48K, MatrixKind::HouseholderCoupled)
        .map_err(|e| e.to_string())?;
    let mut dec = Box::new(
        HoaDecoder::<16, MAX_HRTF_TAPS>::new(HoaOrder::Order2, sr).map_err(|e| e.to_string())?,
    );
    let scene = ReverbSceneParams {
        sky_openness: 0.1,
        mfp_m: 12.0,
        rt60_s: 1.5,
        abs_low: 0.1,
        abs_mid: 0.2,
        abs_high: 0.3,
        coupling: 0.3,
        ..ReverbSceneParams::default()
    };
    if let Some(pp) = preset_path {
        let bytes = fs::read(pp).map_err(|e| e.to_string())?;
        let preset = decode_srd1(&bytes).map_err(|e| e.to_string())?;
        sr = preset.ref_sample_rate as f32;
        apply_runtime_preset(&mut gfdn, &mut dec, &preset, sr).map_err(|e| e.to_string())?;
    } else {
        gfdn.set_params(&scene);
    }
    gfdn.snap_gains();
    let frames = (sr * seconds.clamp(0.1, 10.0)) as usize;
    let mut left = vec![0.0f32; frames];
    let mut right = vec![0.0f32; frames];
    let mut impulse = [0.0; 256];
    impulse[0] = 1.0;
    for start in (0..frames).step_by(impulse.len()) {
        let n = impulse.len().min(frames - start);
        gfdn.process_stereo_block(&mut dec, &impulse[..n], |i, l, r| {
            left[start + i] = l;
            right[start + i] = r;
        });
        impulse[0] = 0.0;
    }
    write_stereo_wav_f32(&out, sr as u32, &left, &right).map_err(|e| e.to_string())?;
    println!("rendered {frames} frames to {out}");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    match args[1].as_str() {
        "info" => {
            if args.len() != 3 {
                usage();
            }
            let bytes = fs::read(&args[2]).expect("read preset");
            let hdr = parse_srd1_header(&bytes).expect("parse header");
            println!(
                "{{\"version\":{},\"order\":{},\"sample_rate\":{},\"lines\":{},\"groups\":{},\"er_taps\":{},\"speakers\":{},\"hrtf_taps\":{},\"payload_bytes\":{}}}",
                hdr.version,
                hdr.hoa_order.as_u8(),
                hdr.ref_sample_rate,
                hdr.delay_line_count,
                hdr.group_count,
                hdr.er_tap_count,
                hdr.speaker_count,
                hdr.hrtf_taps,
                hdr.payload_len
            );
        }
        "verify" => {
            if args.len() != 3 {
                usage();
            }
            let bytes = fs::read(&args[2]).unwrap_or_else(|e| fail(e));
            let preset = decode_srd1(&bytes).unwrap_or_else(|e| fail(e));
            println!(
                "ok: SRD1 order={} sr={} lines={} er_taps={} hrtf_taps={}",
                preset.hoa_order.as_u8(),
                preset.ref_sample_rate,
                preset.gfdn.as_ref().map_or(0, |g| g.delays_samples.len()),
                preset.er_taps.len(),
                preset.hrtf_taps
            );
        }
        "bake-magls" => {
            let mut order = 2u8;
            let mut taps = 128usize;
            let mut out = String::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--order" => {
                        order = args[i + 1].parse().expect("order");
                        i += 2;
                    }
                    "--taps" => {
                        taps = args[i + 1].parse().expect("taps");
                        i += 2;
                    }
                    "--output" => {
                        out = args[i + 1].clone();
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            if out.is_empty() {
                usage();
            }
            if !(16..=MAX_HRTF_TAPS).contains(&taps) || !taps.is_power_of_two() {
                eprintln!("error: --taps must be a power of two in 16..={MAX_HRTF_TAPS}");
                std::process::exit(2);
            }
            let ord = HoaOrder::from_u8(order).expect("valid order");
            let preset = magls_preset(ord, taps, HrtfMode::MaskedMagLs);
            let encoded = encode_srd1(&preset).expect("encode SRD1");
            fs::write(&out, encoded).expect("write SRD1");
            println!("wrote {out}");
        }
        "bake-arir" => {
            let mut order = 2u8;
            let mut frames = 1024usize;
            let mut use_gpu = false;
            let mut out = String::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--order" => {
                        order = args[i + 1].parse().expect("order");
                        i += 2;
                    }
                    "--frames" => {
                        frames = args[i + 1].parse().expect("frames");
                        i += 2;
                    }
                    "--gpu" => {
                        use_gpu = true;
                        i += 1;
                    }
                    "--output" => {
                        out = args[i + 1].clone();
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            if out.is_empty() {
                usage();
            }
            let ord = HoaOrder::from_u8(order).expect("valid order");
            let sources = [
                sub_roomdsp_core::ImageSourceTap {
                    dist_m: 3.43,
                    amb_dir: [1.0, 0.0, 0.0],
                    reflection_gain: 0.7,
                },
                sub_roomdsp_core::ImageSourceTap {
                    dist_m: 5.15,
                    amb_dir: [-0.6, 0.8, 0.0],
                    reflection_gain: 0.4,
                },
            ];
            let data: Vec<f32> = if use_gpu {
                #[cfg(feature = "gpu")]
                {
                    let ctx = sub_roomdsp_wgpu::GpuContext::new_blocking().expect("init wgpu");
                    let mut ws = sub_roomdsp_wgpu::GpuWorkspace::new();
                    sub_roomdsp_wgpu::bake_arir_gpu(
                        &ctx, &mut ws, ord, 48_000.0, 343.0, &sources, frames,
                    )
                    .expect("bake ARIR on GPU")
                }
                #[cfg(not(feature = "gpu"))]
                {
                    eprintln!("error: rebuild sub-roomdsp-cli with --features gpu for --gpu");
                    std::process::exit(2);
                }
            } else {
                let mut buf = vec![0.0f32; ord.channels() * frames];
                sub_roomdsp_core::bake_arir_sh(ord, 48_000.0, 343.0, &sources, frames, &mut buf)
                    .expect("bake ARIR on CPU");
                buf
            };
            let mut raw = Vec::with_capacity(data.len() * 4);
            for v in data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(&out, raw).expect("write ARIR");
            println!("wrote {out}");
        }
        "render-ir" => {
            if let Err(err) = render_ir(&args) {
                fail(err);
            }
        }
        "analyze" => {
            if args.len() != 3 {
                usage();
            }
            let (sr, mono) = read_wav_mono_f32(&args[2]).expect("read wav");
            let rt60 = compute_rt60_edc(&mono, sr as f32).expect("compute rt60");
            println!(
                "{{\"sample_rate\":{sr},\"samples\":{},\"rt60_s\":{rt60:.4}}}",
                mono.len()
            );
        }
        "bench" => {
            let json = args.iter().any(|a| a == "--json");
            let sr = 48_000.0f32;
            let blocks = 400usize;

            let mut gfdn12 = Box::new(CoupledGfdn::<12, 24_000>::new());
            gfdn12
                .configure(sr, &DEFAULT_DELAYS_12_48K, MatrixKind::HouseholderCoupled)
                .unwrap();
            let mut params = ReverbSceneParams {
                sky_openness: 0.1,
                mfp_m: 12.0,
                rt60_s: 1.5,
                er_count: 6,
                ..ReverbSceneParams::default()
            };
            for (t, slot) in params.er_taps.iter_mut().enumerate().take(6) {
                *slot = EarlyReflectionTap::from_wall(
                    HoaOrder::Order2,
                    [1.0, (t as f32) * 0.1, 0.2],
                    3.0 + t as f32,
                    0.2,
                    0.3,
                    343.0,
                );
            }
            gfdn12.set_params(&params);
            let mut dec9 = Box::new(HoaDecoder::<9, 64>::new(HoaOrder::Order2, sr).unwrap());
            let mut sink = 0.0f32;
            let t0 = Instant::now();
            let mut send = [0.001; 256];
            send[0] = 1.0;
            for _ in 0..blocks {
                let mut hoa = [[0.0; 9]; 256];
                gfdn12.process_block(&send, &mut hoa);
                for frame in &hoa {
                    let (l, r) = dec9.decode_binaural(frame);
                    sink += l + r;
                }
                send[0] = 0.001;
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ms_per_block = elapsed_ms / (blocks as f64);
            let rt_x = 5.3333 / ms_per_block.max(1e-6);
            print_bench(json, "gfdn12+6er+hoa2_analytical", ms_per_block, rt_x, sink);
            run_extra_benches(json);
        }
        _ => usage(),
    }
}
