use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_roomdsp_core::{bake_arir_sh, HoaOrder, ImageSourceTap};
use sub_roomdsp_wgpu::{
    ARIR_IMAGE_SOURCE_WGSL, BATCH_FDN_RENDER_WGSL, MAGLS_OPTIMIZE_WGSL, SHADER_MODULES,
};

#[test]
fn all_wgsl_modules_validate_with_empty_capabilities() {
    assert_eq!(SHADER_MODULES.len(), 3);
    for &(name, src) in &[
        ("arir_image_source.wgsl", ARIR_IMAGE_SOURCE_WGSL),
        ("magls_optimize.wgsl", MAGLS_OPTIMIZE_WGSL),
        ("batch_fdn_render.wgsl", BATCH_FDN_RENDER_WGSL),
    ] {
        assert!(SHADER_MODULES.iter().any(|&(n, s)| n == name && s == src));
    }

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
        validator.validate(&module).unwrap_or_else(|e| {
            panic!(
                "WGSL validation failed for {name}:\n{}",
                e.emit_to_string(src)
            )
        });
        assert!(!module.entry_points.is_empty());
        let storage_bindings = module
            .global_variables
            .iter()
            .filter(|(_, gv)| matches!(gv.space, naga::AddressSpace::Storage { .. }))
            .count();
        assert!(
            storage_bindings <= 6,
            "{name}: {storage_bindings} storage buffers"
        );
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let wg_bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, gv)| matches!(gv.space, naga::AddressSpace::WorkGroup))
            .map(|(_, gv)| layouter[gv.ty].size)
            .sum();
        assert!(wg_bytes <= 4096, "{name}: {wg_bytes} B workgroup memory");
        for ep in &module.entry_points {
            assert_eq!(ep.stage, naga::ShaderStage::Compute);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_arir_matches_cpu_when_adapter_present() {
    let ctx = match sub_roomdsp_wgpu::GpuContext::new_blocking() {
        Ok(c) => c,
        Err(sub_roomdsp_wgpu::WgpuError::NoAdapter) => return,
        Err(e) => panic!("unexpected wgpu error: {e}"),
    };
    let sources = [
        ImageSourceTap {
            dist_m: 3.43,
            amb_dir: [1.0, 0.0, 0.0],
            reflection_gain: 0.7,
        },
        ImageSourceTap {
            dist_m: 5.15,
            amb_dir: [-0.6, 0.8, 0.0],
            reflection_gain: 0.4,
        },
    ];
    let frames = 1024;
    let mut cpu = vec![0.0f32; HoaOrder::Order3.channels() * frames];
    bake_arir_sh(
        HoaOrder::Order3,
        48_000.0,
        343.0,
        &sources,
        frames,
        &mut cpu,
    )
    .unwrap();
    let mut ws = sub_roomdsp_wgpu::GpuWorkspace::new();
    let gpu = sub_roomdsp_wgpu::bake_arir_gpu(
        &ctx,
        &mut ws,
        HoaOrder::Order3,
        48_000.0,
        343.0,
        &sources,
        frames,
    )
    .unwrap();
    assert_eq!(cpu.len(), gpu.len());
    for (i, (&c, &g)) in cpu.iter().zip(&gpu).enumerate() {
        assert!((c - g).abs() < 1e-4, "mismatch at {i}: cpu={c} gpu={g}");
    }

    let frac_sources = [
        ImageSourceTap {
            dist_m: 3.50,
            amb_dir: [0.0, 0.0, 0.0],
            reflection_gain: 0.6,
        },
        ImageSourceTap {
            dist_m: 1.11,
            amb_dir: [0.2, -0.4, 0.8],
            reflection_gain: 0.3,
        },
    ];
    let mut cpu_f = vec![0.0f32; HoaOrder::Order2.channels() * frames];
    bake_arir_sh(
        HoaOrder::Order2,
        48_000.0,
        343.0,
        &frac_sources,
        frames,
        &mut cpu_f,
    )
    .unwrap();
    let gpu_f = sub_roomdsp_wgpu::bake_arir_gpu(
        &ctx,
        &mut ws,
        HoaOrder::Order2,
        48_000.0,
        343.0,
        &frac_sources,
        frames,
    )
    .unwrap();
    for (i, (&c, &g)) in cpu_f.iter().zip(&gpu_f).enumerate() {
        assert!(
            (c - g).abs() < 1e-4,
            "frac/zero-dir mismatch at {i}: cpu={c} gpu={g}"
        );
    }

    assert_eq!(
        sub_roomdsp_wgpu::bake_arir_gpu(
            &ctx,
            &mut ws,
            HoaOrder::Order2,
            f32::NAN,
            343.0,
            &frac_sources,
            frames,
        )
        .unwrap_err(),
        sub_roomdsp_wgpu::WgpuError::InvalidInput
    );

    let extreme = [ImageSourceTap {
        dist_m: f32::MAX,
        amb_dir: [1.0, 0.0, 0.0],
        reflection_gain: 0.5,
    }];
    let baked = sub_roomdsp_wgpu::bake_arir_gpu(
        &ctx,
        &mut ws,
        HoaOrder::Order1,
        48_000.0,
        343.0,
        &extreme,
        64,
    )
    .expect("extreme finite distance must not overflow");
    assert_eq!(baked.len(), HoaOrder::Order1.channels() * 64);
    assert!(baked.iter().all(|v| v.is_finite()));

    let limits = ctx.device.limits();
    let max_src = (u64::from(limits.max_storage_buffer_binding_size) / 32).saturating_add(1);
    if max_src > 0 && max_src < 8_000_000 {
        let huge = vec![
            ImageSourceTap {
                dist_m: 1.0,
                amb_dir: [1.0, 0.0, 0.0],
                reflection_gain: 0.1,
            };
            max_src as usize
        ];
        assert_eq!(
            sub_roomdsp_wgpu::bake_arir_gpu(
                &ctx,
                &mut ws,
                HoaOrder::Order1,
                48_000.0,
                343.0,
                &huge,
                16,
            )
            .unwrap_err(),
            sub_roomdsp_wgpu::WgpuError::InvalidInput
        );
    }
}
