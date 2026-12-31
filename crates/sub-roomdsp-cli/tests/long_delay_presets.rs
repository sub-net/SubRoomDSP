//! CLI `verify` and `render-ir` must accept every legal long-delay SRD1 preset.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use sub_roomdsp_core::{
    encode_srd1, GfdnLineConfig, HoaOrder, MatrixKind, RoomPreset, MAX_DELAY_LINES,
    MAX_DELAY_SAMPLES,
};

fn long_delay_preset(lines: usize, delay: u32, sample_rate: u32, matrix: MatrixKind) -> RoomPreset {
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

fn work_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("subroomdsp-long-delay-{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn cli_bin() -> PathBuf {
    if let Ok(path) = env::var("CARGO_BIN_EXE_sub-roomdsp") {
        return PathBuf::from(path);
    }
    let mut path = env::current_exe().expect("current exe");
    path.pop();
    if path.ends_with("deps") {
        path.pop();
    }
    path.push("sub-roomdsp");
    path
}

fn run_cli(args: &[&str]) {
    let bin = cli_bin();
    let out = Command::new(&bin).args(args).output().unwrap_or_else(|e| {
        panic!("run cli {}: {e}", bin.display());
    });
    assert!(
        out.status.success(),
        "cli {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn verify_and_render_ir_accept_legal_long_delay_presets() {
    let dir = work_dir();
    let cases = [
        (
            "hadamard16x50000",
            long_delay_preset(16, 50_000, 48_000, MatrixKind::Hadamard),
        ),
        (
            "max64x65535",
            long_delay_preset(
                MAX_DELAY_LINES,
                (MAX_DELAY_SAMPLES - 1) as u32,
                768_000,
                MatrixKind::Hadamard,
            ),
        ),
    ];
    for (name, preset) in cases {
        let preset_path = dir.join(format!("{name}.srd1"));
        let wav_path = dir.join(format!("{name}.wav"));
        fs::write(&preset_path, encode_srd1(&preset).unwrap()).unwrap();
        run_cli(&["verify", preset_path.to_str().unwrap()]);
        run_cli(&[
            "render-ir",
            "--preset",
            preset_path.to_str().unwrap(),
            "--seconds",
            "0.1",
            "--output",
            wav_path.to_str().unwrap(),
        ]);
        assert!(wav_path.is_file());
    }
    let _ = fs::remove_dir_all(&dir);
}
