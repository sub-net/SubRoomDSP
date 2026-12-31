//! CLI `verify` and `render-ir` must reject incomplete presets without panicking.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use sub_roomdsp_core::{
    crc32c, encode_srd1, GfdnLineConfig, HrtfMode, MatrixKind, RoomPreset, DEFAULT_DELAYS_12_48K,
};

fn twelve_line_gfdn() -> GfdnLineConfig {
    GfdnLineConfig {
        delays_samples: DEFAULT_DELAYS_12_48K.iter().map(|&d| d as u32).collect(),
        group_ids: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        abs_bands: [0.2, 0.3, 0.4],
        group_rt60_s: vec![1.2, 2.0],
        coupling: 0.3,
    }
}

fn patch_header_byte(bytes: &mut [u8], offset: usize, value: u8) {
    bytes[offset] = value;
    let hc = crc32c(&bytes[0..60]);
    bytes[60..64].copy_from_slice(&hc.to_le_bytes());
}

fn work_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("subroomdsp-cross-fields-{nanos}"));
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

fn run_cli(args: &[&str]) -> std::process::Output {
    let bin = cli_bin();
    Command::new(&bin).args(args).output().unwrap_or_else(|e| {
        panic!("run cli {}: {e}", bin.display());
    })
}

fn assert_cli_rejects(preset_path: &str, wav_path: &str) {
    let verify = run_cli(&["verify", preset_path]);
    assert!(
        !verify.status.success(),
        "verify accepted invalid preset: {}",
        String::from_utf8_lossy(&verify.stdout)
    );
    assert!(
        verify.status.code() != Some(101),
        "verify panicked: {}",
        String::from_utf8_lossy(&verify.stderr)
    );

    let render = run_cli(&[
        "render-ir",
        "--preset",
        preset_path,
        "--seconds",
        "0.1",
        "--output",
        wav_path,
    ]);
    assert!(
        !render.status.success(),
        "render-ir accepted invalid preset: {}",
        String::from_utf8_lossy(&render.stdout)
    );
    assert!(
        render.status.code() != Some(101),
        "render-ir panicked: {}",
        String::from_utf8_lossy(&render.stderr)
    );
}

#[test]
fn verify_and_render_ir_reject_incomplete_presets_without_panic() {
    let dir = work_dir();

    let custom = RoomPreset {
        matrix_kind: MatrixKind::HouseholderCoupled,
        gfdn: Some(twelve_line_gfdn()),
        ..RoomPreset::default()
    };
    let mut custom_bytes = encode_srd1(&custom).unwrap();
    patch_header_byte(&mut custom_bytes, 7, MatrixKind::CustomOrtho as u8);
    let custom_path = dir.join("custom_ortho_no_matrix.srd1");
    fs::write(&custom_path, custom_bytes).unwrap();

    let magls = RoomPreset {
        gfdn: Some(twelve_line_gfdn()),
        ..RoomPreset::default()
    };
    let mut magls_bytes = encode_srd1(&magls).unwrap();
    patch_header_byte(&mut magls_bytes, 36, HrtfMode::MagLs as u8);
    let magls_path = dir.join("magls_no_fir.srd1");
    fs::write(&magls_path, magls_bytes).unwrap();

    let mut hadamard_bytes = encode_srd1(&RoomPreset::default()).unwrap();
    patch_header_byte(&mut hadamard_bytes, 7, MatrixKind::Hadamard as u8);
    let hadamard_path = dir.join("hadamard_no_delays.srd1");
    fs::write(&hadamard_path, hadamard_bytes).unwrap();

    for (name, path) in [
        ("custom", custom_path),
        ("magls", magls_path),
        ("hadamard", hadamard_path),
    ] {
        let wav = dir.join(format!("{name}.wav"));
        assert_cli_rejects(path.to_str().unwrap(), wav.to_str().unwrap());
    }
    let _ = fs::remove_dir_all(&dir);
}
