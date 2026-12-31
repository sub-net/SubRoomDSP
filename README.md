# SubRoomDSP

Pure-Rust `#![no_std]` zero-allocation spatial room acoustics and Ambisonics DSP library.

## Crates

| Crate | Purpose |
| --- | --- |
| `sub-roomdsp-core` | `#![no_std]` zero-allocation coupled N-group GFDN, SDN, directional early reflections, HOA1-HOA3 ACN/SN3D bus and rotation, Woodworth/Masked-MagLS/iMagLS/VBAP decoders, and optional `SRD1` preset codec (`alloc`). |
| `sub-roomdsp-wgpu` | Portable offline `wgpu` WGSL compute crate validated under `naga::valid::Capabilities::empty()` for image-source ARIR baking, Masked-MagLS/iMagLS projection, and batch FDN envelopes. |
| `sub-roomdsp-cli` | `sub-roomdsp` CLI (`info`, `verify`, `render-ir`, `analyze`, `bake-magls`, `bench`). |
| `sub-roomdsp-ffi` | Panic-safe C99 FFI (`libsub_roomdsp.so.0`, `sub_roomdsp.h`, `sub-roomdsp.pc`). |
| `sub-roomdsp-wasm` | `wasm-bindgen` bindings for `wasm32-unknown-unknown`. |

## License

Source-available under `MITNC-1.1` (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`, not OSI open source). See [LICENSE](LICENSE).

## Quick Verification

```bash
cargo check --locked --no-default-features -p sub-roomdsp-core
cargo test --locked --workspace
```
