//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for `SubRoomDSP`.

extern crate alloc;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use sub_roomdsp_core::{
    apply_runtime_preset, compute_rt60_edc, decode_srd1, hoa_weights_slice, rescale_coprime_delays,
    HoaDecoder, HoaOrder, MatrixKind, RuntimeGfdn, DEFAULT_DELAYS_12_48K, MAX_HRTF_TAPS,
};
use wasm_bindgen::prelude::*;

/// Stateful room acoustics processor suitable for browser previews and AudioWorklets.
#[wasm_bindgen]
pub struct RoomEngine {
    order: HoaOrder,
    sample_rate_hz: f32,
    gfdn: RuntimeGfdn,
    decoder: Box<HoaDecoder<16, MAX_HRTF_TAPS>>,
}

#[wasm_bindgen]
impl RoomEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(sample_rate_hz: f32, hoa_order: u8) -> Result<RoomEngine, JsValue> {
        let order = HoaOrder::from_u8(hoa_order).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut delays = [0usize; 12];
        rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, sample_rate_hz, &mut delays)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut gfdn = RuntimeGfdn::new(12).map_err(|e| JsValue::from_str(&e.to_string()))?;
        gfdn.set_hoa_order(order);
        gfdn.configure(sample_rate_hz, &delays, MatrixKind::HouseholderCoupled)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let decoder = Box::new(
            HoaDecoder::<16, MAX_HRTF_TAPS>::new(order, sample_rate_hz)
                .map_err(|e| JsValue::from_str(&e.to_string()))?,
        );
        Ok(Self {
            order,
            sample_rate_hz,
            gfdn,
            decoder,
        })
    }

    pub fn load_srd1(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        let preset = decode_srd1(bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
        apply_runtime_preset(
            &mut self.gfdn,
            &mut self.decoder,
            &preset,
            self.sample_rate_hz,
        )
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.order = preset.hoa_order;
        Ok(())
    }

    pub fn process_stereo_block(
        &mut self,
        send_mono: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) {
        let n = send_mono.len().min(out_left.len()).min(out_right.len());
        for i in 0..n {
            let mut hoa = [0.0f32; 16];
            self.gfdn.process_into_hoa(send_mono[i], &mut hoa);
            let (dl, dr) = self.decoder.decode_binaural(&hoa);
            out_left[i] = dl;
            out_right[i] = dr;
        }
    }
}

#[wasm_bindgen]
pub fn hoa_weights_json(order: u8, x: f32, y: f32, z: f32) -> Result<String, JsValue> {
    let ord = HoaOrder::from_u8(order).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut w = [0.0f32; 16];
    hoa_weights_slice(ord, [x, y, z], &mut w).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let ch = ord.channels();
    let mut s = String::from("[");
    for (i, val) in w[..ch].iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{val:.6}"));
    }
    s.push(']');
    Ok(s)
}

#[wasm_bindgen]
pub fn analyze_rt60_json(ir: &[f32], sample_rate_hz: f32) -> Result<String, JsValue> {
    let rt60 =
        compute_rt60_edc(ir, sample_rate_hz).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(format!("{{\"rt60_s\":{rt60:.6},\"samples\":{}}}", ir.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_roomdsp_core::{
        encode_srd1, GfdnLineConfig, HoaOrder, MatrixKind, RoomPreset, MAX_DELAY_LINES,
        MAX_DELAY_SAMPLES,
    };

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
            let bytes = encode_srd1(&preset).unwrap();
            let mut engine = RoomEngine::new(sr, 2).expect("create wasm engine");
            engine.load_srd1(&bytes).expect("wasm preset load");
            let send = [1.0f32, 0.0, 0.0, 0.0];
            let mut left = [0.0f32; 4];
            let mut right = [0.0f32; 4];
            engine.process_stereo_block(&send, &mut left, &mut right);
            assert!(left.iter().all(|v| v.is_finite()));
            assert!(right.iter().all(|v| v.is_finite()));
        }
    }
}
