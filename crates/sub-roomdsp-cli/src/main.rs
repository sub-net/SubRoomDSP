//! Command-line tool for `SubRoomDSP` (`info`, `verify`, `render-ir`, `analyze`, `bake-magls`, `bench`).

use std::env;
use std::fs;
use std::time::Instant;

use sub_roomdsp_core::{
    compute_rt60_edc, decode_srd1, encode_srd1, parse_srd1_header, CoupledGfdn, EarlyReflectionTap,
    ErTapConfig, GfdnLineConfig, HoaDecoder, HoaOrder, HrtfMode, MatrixKind, ReverbSceneParams,
    RoomPreset, DEFAULT_DELAYS_12_48K,
};

fn usage() -> ! {
    eprintln!(
        "Usage:\n  \
         sub-roomdsp info <preset.srd1>\n  \
         sub-roomdsp verify <preset.srd1>\n  \
         sub-roomdsp render-ir [--synthetic | --preset <file>] --seconds <s> --output <out.wav>\n  \
         sub-roomdsp analyze <input.wav>\n  \
         sub-roomdsp bake-magls --order <1|2|3> --taps <16..256> --output <out.srd1>\n  \
         sub-roomdsp bake-arir --order <1|2|3> --frames <N> [--gpu] --output <out.f32>\n  \
         sub-roomdsp bench"
    );
    std::process::exit(2);
}

fn synthetic_preset(order: HoaOrder, taps: usize, mode: HrtfMode) -> RoomPreset {
    let ch = order.channels();
    let mut fir = vec![0.0f32; ch * 2 * taps];
    for c in 0..ch {
        let g = 1.0 / (ch as f32).sqrt();
        fir[c * 2 * taps] = g;
        fir[(c * 2 + 1) * taps + (c % taps)] = g * 0.9;
    }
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
            let bytes = fs::read(&args[2]).expect("read preset");
            let preset = decode_srd1(&bytes).expect("verify SRD1");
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
            let ord = HoaOrder::from_u8(order).expect("valid order");
            let preset = synthetic_preset(ord, taps, HrtfMode::MaskedMagLs);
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
            let mut seconds = 1.5f32;
            let mut out = String::new();
            let mut preset_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--synthetic" => i += 1,
                    "--preset" => {
                        preset_path = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--seconds" => {
                        seconds = args[i + 1].parse().expect("seconds");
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
            let sr = 48_000.0f32;
            let mut gfdn = Box::new(CoupledGfdn::<12, 48_000>::new());
            gfdn.configure(sr, &DEFAULT_DELAYS_12_48K, MatrixKind::HouseholderCoupled)
                .unwrap();
            let mut dec = Box::new(HoaDecoder::<9, 256>::new(HoaOrder::Order2, sr).unwrap());
            let mut scene = ReverbSceneParams {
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
                let bytes = fs::read(pp).expect("read preset");
                let preset = decode_srd1(&bytes).expect("decode preset");
                scene.er_count = preset.er_taps.len().min(32);
                for (k, t) in preset.er_taps.iter().take(scene.er_count).enumerate() {
                    scene.er_taps[k] = EarlyReflectionTap::from_wall(
                        HoaOrder::Order2,
                        t.dir_xyz,
                        t.dist_m,
                        t.abs_mid,
                        t.abs_high,
                        preset.speed_of_sound_mps,
                    );
                }
                if let Some(ref g) = preset.gfdn {
                    scene.abs_low = g.abs_bands[0];
                    scene.abs_mid = g.abs_bands[1];
                    scene.abs_high = g.abs_bands[2];
                    scene.coupling = g.coupling;
                    scene.rt60_s = g.group_rt60_s[0];
                }
                dec.set_acoustics(preset.speed_of_sound_mps, preset.head_radius_m);
            }
            gfdn.set_params(&scene);
            gfdn.snap_gains();
            let frames = (sr * seconds.clamp(0.1, 10.0)) as usize;
            let mut left = vec![0.0f32; frames];
            let mut right = vec![0.0f32; frames];
            for idx in 0..frames {
                let mut hoa = [0.0f32; 9];
                gfdn.process_into_hoa(if idx == 0 { 1.0 } else { 0.0 }, &mut hoa);
                let (l, r) = dec.decode_binaural(&hoa);
                left[idx] = l;
                right[idx] = r;
            }
            write_stereo_wav_f32(&out, 48_000, &left, &right).expect("write wav");
            println!("rendered {frames} frames to {out}");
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
            let sr = 48_000.0f32;
            let blocks = 400usize;
            let block_len = 256usize;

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
            for b in 0..blocks {
                for i in 0..block_len {
                    let mut hoa = [0.0f32; 9];
                    let x = if b == 0 && i == 0 { 1.0 } else { 0.001 };
                    gfdn12.process_into_hoa(x, &mut hoa);
                    let (l, r) = dec9.decode_binaural(&hoa);
                    sink += l + r;
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ms_per_block = elapsed_ms / (blocks as f64);
            let rt_x = 5.3333 / ms_per_block.max(1e-6);
            println!(
                "gfdn12+6er+hoa2_analytical: {ms_per_block:.4} ms/256-sample block ({rt_x:.1}x real-time, sink={sink:.4})"
            );
        }
        _ => usage(),
    }
}
