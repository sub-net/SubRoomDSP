//! Encode, decode, and apply must reject the same incomplete preset combinations.

#![cfg(feature = "alloc")]

use sub_roomdsp_core::{
    apply_runtime_preset, crc32c, decode_srd1, encode_srd1, GfdnLineConfig, HoaDecoder, HoaOrder,
    HrtfMode, MatrixKind, RoomError, RoomPreset, RuntimeGfdn, DEFAULT_DELAYS_12_48K, MAX_HRTF_TAPS,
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

fn apply_decoded(preset: &RoomPreset) -> Result<(), RoomError> {
    let mut gfdn = RuntimeGfdn::new(12).unwrap();
    gfdn.configure(
        48_000.0,
        &DEFAULT_DELAYS_12_48K,
        MatrixKind::HouseholderCoupled,
    )
    .unwrap();
    let mut dec =
        Box::new(HoaDecoder::<16, MAX_HRTF_TAPS>::new(HoaOrder::Order2, 48_000.0).unwrap());
    apply_runtime_preset(&mut gfdn, &mut dec, preset, 48_000.0)
}

#[test]
fn custom_ortho_without_matrix_is_rejected() {
    let preset = RoomPreset {
        matrix_kind: MatrixKind::CustomOrtho,
        gfdn: Some(twelve_line_gfdn()),
        custom_matrix: None,
        ..RoomPreset::default()
    };
    assert_eq!(
        encode_srd1(&preset).unwrap_err(),
        RoomError::NonOrthogonalMatrix
    );

    let mut legal = preset.clone();
    legal.matrix_kind = MatrixKind::HouseholderCoupled;
    let mut bytes = encode_srd1(&legal).unwrap();
    patch_header_byte(&mut bytes, 7, MatrixKind::CustomOrtho as u8);
    assert_eq!(
        decode_srd1(&bytes).unwrap_err(),
        RoomError::NonOrthogonalMatrix
    );
    assert_eq!(
        apply_decoded(&preset).unwrap_err(),
        RoomError::NonOrthogonalMatrix
    );
}

#[test]
fn magls_without_fir_is_rejected() {
    let preset = RoomPreset {
        hrtf_mode: HrtfMode::MagLs,
        hrtf_taps: 0,
        hrtf_sh_fir: None,
        gfdn: Some(twelve_line_gfdn()),
        ..RoomPreset::default()
    };
    assert_eq!(
        encode_srd1(&preset).unwrap_err(),
        RoomError::InvalidHrtfConfig
    );

    let mut legal = preset.clone();
    legal.hrtf_mode = HrtfMode::AnalyticalWoodworth;
    let mut bytes = encode_srd1(&legal).unwrap();
    patch_header_byte(&mut bytes, 36, HrtfMode::MagLs as u8);
    assert_eq!(
        decode_srd1(&bytes).unwrap_err(),
        RoomError::InvalidHrtfConfig
    );
    assert_eq!(
        apply_decoded(&preset).unwrap_err(),
        RoomError::InvalidHrtfConfig
    );
}

#[test]
fn hadamard_without_explicit_delay_lines_is_rejected() {
    let preset = RoomPreset {
        matrix_kind: MatrixKind::Hadamard,
        gfdn: None,
        ..RoomPreset::default()
    };
    assert_eq!(
        encode_srd1(&preset).unwrap_err(),
        RoomError::InvalidDelayConfig
    );

    let mut bytes = encode_srd1(&RoomPreset::default()).unwrap();
    patch_header_byte(&mut bytes, 7, MatrixKind::Hadamard as u8);
    assert_eq!(
        decode_srd1(&bytes).unwrap_err(),
        RoomError::InvalidDelayConfig
    );
    assert_eq!(
        apply_decoded(&preset).unwrap_err(),
        RoomError::InvalidDelayConfig
    );
}
