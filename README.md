# SubRoomDSP

Pure-Rust `#![no_std]` zero-allocation spatial room acoustics and Ambisonics DSP library.

The workspace minimum supported Rust version (MSRV) is `1.89`.

## Crates

| Crate | Purpose |
| --- | --- |
| `sub-roomdsp-core` | `#![no_std]` zero-allocation coupled N-group GFDN, SDN, directional early reflections, HOA1-HOA3 ACN/SN3D bus and rotation, Woodworth/Masked-MagLS/iMagLS/VBAP decoders, and optional `SRD1` preset codec (`alloc`). |
| `sub-roomdsp-wgpu` | Portable offline `wgpu` WGSL compute crate validated under `naga::valid::Capabilities::empty()` for image-source ARIR baking, Masked-MagLS/iMagLS projection, and batch FDN envelopes. |
| `sub-roomdsp-cli` | `sub-roomdsp` CLI (`info`, `verify`, `render-ir`, `analyze`, `bake-magls`, `bench`, `bench --json`). |
| `sub-roomdsp-ffi` | Panic-safe C99 FFI (`libsub_roomdsp.so.0`, `sub_roomdsp.h`, `sub-roomdsp.pc`). Sample rates `8000..=768000` Hz, HOA1-HOA3, HRTF FIR up to 1024 taps, VBAP up to 32 speakers. |
| `sub-roomdsp-wasm` | `wasm-bindgen` bindings for `wasm32-unknown-unknown`. Same sample-rate and HRTF caps as the core crate. |

## Reverb Decay and Diffusion

- `rt60_s` and `group_rt60_s` set the mid-band (1 kHz) decay time. Every delay line gets its own two-shelf absorption filter fitted to its length.
- `abs_low`, `abs_mid` and `abs_high` only shape the decay. `decay::decay_band_ratios` maps them to low (200 Hz, 0.7-1.4x) and high (6 kHz, 0.5-1.0x) ratios. Zero absorption in all bands gives a flat decay. Put the overall absorption into `rt60_s`.
- When the two groups of a coupled pair differ by more than 1.8x, input goes mainly to the shorter group and the tail decays with two slopes. The effect is complete at 2.6x. `CoupledGfdn::set_group_routing` overrides the per-group input, output and coupling angle.
- LFO modulation uses lossless all-pass interpolation by default. `InterpMode::Linear` remains available and shortens the high-frequency tail.
- A four-stage all-pass diffuser (about 19 ms) feeds the delay lines. Early reflections are not diffused.
- `CoupledGfdn::set_tail_width` sets the lateral (Y) level of the tail relative to W. The default of 1.6 decorrelates mid/side style decoders; 0.58 matches a natural diffuse field.

## License

Source-available under `MITNC-1.1` (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`, not OSI open source). See [LICENSE](LICENSE).

## Quick Verification

```bash
cargo check --locked --no-default-features -p sub-roomdsp-core
cargo test --locked --workspace
```
