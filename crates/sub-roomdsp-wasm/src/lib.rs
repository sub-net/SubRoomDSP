//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for `SubRoomDSP`.

extern crate alloc;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use sub_roomdsp_core::{
    compute_rt60_edc, decode_srd1, hoa_weights_slice, rescale_coprime_delays, CoupledGfdn,
    EarlyReflectionTap, HoaDecoder, HoaOrder, MatrixKind, ReverbSceneParams, DEFAULT_DELAYS_12_48K,
};
use wasm_bindgen::prelude::*;

/// Stateful room acoustics processor suitable for browser previews and AudioWorklets.
#[wasm_bindgen]
pub struct RoomEngine {
    order: HoaOrder,
    sample_rate_hz: f32,
    gfdn: Box<CoupledGfdn<12, 48_000>>,
    decoder: Box<HoaDecoder<16, 256>>,
}

#[wasm_bindgen]
impl RoomEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(sample_rate_hz: f32, hoa_order: u8) -> Result<RoomEngine, JsValue> {
        let order = HoaOrder::from_u8(hoa_order).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut delays = [0usize; 12];
        rescale_coprime_delays(&DEFAULT_DELAYS_12_48K, sample_rate_hz, &mut delays)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut gfdn = Box::new(CoupledGfdn::<12, 48_000>::new());
        gfdn.set_hoa_order(order);
        gfdn.configure(sample_rate_hz, &delays, MatrixKind::HouseholderCoupled)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let decoder = Box::new(
            HoaDecoder::<16, 256>::new(order, sample_rate_hz)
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
        self.order = preset.hoa_order;
        self.gfdn.set_hoa_order(preset.hoa_order);
        self.decoder
            .set_acoustics(preset.speed_of_sound_mps, preset.head_radius_m);
        self.decoder
            .set_sample_rate(self.sample_rate_hz)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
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
            self.gfdn.set_params(&p);
        }
        if let Some(ref fir) = preset.hrtf_sh_fir {
            self.decoder
                .load_hrtf_fir(preset.hrtf_mode, preset.hrtf_taps, fir)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
        }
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
