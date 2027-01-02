#![forbid(unsafe_code)]
//! Portable offline `wgpu` WGSL compute backend for `SubRoomDSP`.
//!
//! All shaders validate under `naga::valid::Capabilities::empty()` (no subgroups,
//! no 64-bit integer shader ops) so they run cleanly on Vulkan, Metal, DX12, and WebGPU.
//! Never invoke GPU dispatch from a real-time audio callback thread.

#[cfg(not(target_arch = "wasm32"))]
use bytemuck::{Pod, Zeroable};
#[cfg(not(target_arch = "wasm32"))]
use sub_roomdsp_core::{
    HoaOrder, ImageSourceTap, DEFAULT_SPEED_OF_SOUND_MPS, MAX_SAMPLE_RATE_HZ, MIN_SAMPLE_RATE_HZ,
};
#[cfg(not(target_arch = "wasm32"))]
use wgpu::util::DeviceExt;

pub const ARIR_IMAGE_SOURCE_WGSL: &str = include_str!("shaders/arir_image_source.wgsl");
pub const MAGLS_OPTIMIZE_WGSL: &str = include_str!("shaders/magls_optimize.wgsl");
pub const BATCH_FDN_RENDER_WGSL: &str = include_str!("shaders/batch_fdn_render.wgsl");

/// All WGSL shaders bundled with `sub-roomdsp-wgpu`.
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("arir_image_source.wgsl", ARIR_IMAGE_SOURCE_WGSL),
    ("magls_optimize.wgsl", MAGLS_OPTIMIZE_WGSL),
    ("batch_fdn_render.wgsl", BATCH_FDN_RENDER_WGSL),
];

/// Errors returned by offline GPU compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WgpuError {
    NoAdapter,
    DeviceRequestFailed,
    MapFailed,
    InvalidInput,
}

impl core::fmt::Display for WgpuError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoAdapter => f.write_str("no compatible wgpu adapter available"),
            Self::DeviceRequestFailed => f.write_str("wgpu device request failed"),
            Self::MapFailed => f.write_str("wgpu staging buffer map failed"),
            Self::InvalidInput => f.write_str("invalid GPU dispatch parameters"),
        }
    }
}

impl std::error::Error for WgpuError {}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArirParams {
    order: u32,
    channels: u32,
    frame_count: u32,
    source_count: u32,
    sample_rate_hz: f32,
    speed_of_sound_mps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageSourceGpu {
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    dist_m: f32,
    gain: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

/// Shared `wgpu` device, queue, and compiled offline pipelines.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    #[cfg(not(target_arch = "wasm32"))]
    arir_pipeline: wgpu::ComputePipeline,
}

impl GpuContext {
    /// Initialize a baseline `wgpu` context asynchronously.
    pub async fn new_async() -> Result<Self, WgpuError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(WgpuError::NoAdapter)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|_| WgpuError::DeviceRequestFailed)?;
        #[cfg(not(target_arch = "wasm32"))]
        let arir_pipeline = {
            let arir_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sub_roomdsp_arir"),
                source: wgpu::ShaderSource::Wgsl(ARIR_IMAGE_SOURCE_WGSL.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sub_roomdsp_arir_pipeline"),
                layout: None,
                module: &arir_mod,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Ok(Self {
            device,
            queue,
            #[cfg(not(target_arch = "wasm32"))]
            arir_pipeline,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Self, WgpuError> {
        pollster::block_on(Self::new_async())
    }
}

/// Reusable staging buffers for repeated offline GPU jobs.
#[derive(Default)]
pub struct GpuWorkspace {
    pub out_cap_bytes: u64,
    #[cfg(not(target_arch = "wasm32"))]
    out_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    read_buf: Option<wgpu::Buffer>,
}

impl GpuWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_output(&mut self, device: &wgpu::Device, size_bytes: u64) {
        if self.out_cap_bytes >= size_bytes && self.out_buf.is_some() && self.read_buf.is_some() {
            return;
        }
        let alloc = size_bytes.max(256);
        self.out_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sub_roomdsp_out"),
            size: alloc,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        self.read_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sub_roomdsp_read"),
            size: alloc,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.out_cap_bytes = alloc;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn buffer_fits(limits: &wgpu::Limits, bytes: u64) -> bool {
    bytes <= u64::from(limits.max_storage_buffer_binding_size) && bytes <= limits.max_buffer_size
}

/// Sample index of an image-source delay, or `None` when the tap falls outside the IR.
#[cfg(not(target_arch = "wasm32"))]
fn arir_delay_index(
    dist_m: f32,
    speed_of_sound_mps: f32,
    sample_rate_hz: f32,
    frame_count: usize,
) -> Option<usize> {
    let delay_f = (dist_m / speed_of_sound_mps) * sample_rate_hz;
    if !delay_f.is_finite() || delay_f < 0.0 {
        return None;
    }
    if delay_f >= frame_count as f32 {
        return None;
    }
    Some(delay_f.floor() as usize)
}

/// Bake a planar `[ch * frame_count + t]` ARIR on the GPU using `arir_image_source.wgsl`.
#[cfg(not(target_arch = "wasm32"))]
pub fn bake_arir_gpu(
    ctx: &GpuContext,
    ws: &mut GpuWorkspace,
    order: HoaOrder,
    sample_rate_hz: f32,
    speed_of_sound_mps: f32,
    sources: &[ImageSourceTap],
    frame_count: usize,
) -> Result<Vec<f32>, WgpuError> {
    if frame_count == 0 || sources.is_empty() {
        return Err(WgpuError::InvalidInput);
    }
    if !sample_rate_hz.is_finite()
        || !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz)
    {
        return Err(WgpuError::InvalidInput);
    }
    let c_mps = if speed_of_sound_mps.is_finite() && speed_of_sound_mps > 100.0 {
        speed_of_sound_mps
    } else {
        DEFAULT_SPEED_OF_SOUND_MPS
    };
    for tap in sources {
        if !tap.dist_m.is_finite()
            || tap.dist_m < 0.0
            || !tap.reflection_gain.is_finite()
            || tap.amb_dir.iter().any(|v| !v.is_finite())
        {
            return Err(WgpuError::InvalidInput);
        }
    }
    let ch = order.channels();
    let out_elems = ch.checked_mul(frame_count).ok_or(WgpuError::InvalidInput)?;
    let out_elems_u32 = u32::try_from(out_elems).map_err(|_| WgpuError::InvalidInput)?;
    if frame_count > u32::MAX as usize || sources.len() > u32::MAX as usize {
        return Err(WgpuError::InvalidInput);
    }
    let out_bytes = u64::from(out_elems_u32)
        .checked_mul(core::mem::size_of::<f32>() as u64)
        .ok_or(WgpuError::InvalidInput)?;
    let workgroups = out_elems_u32.div_ceil(64);
    let src_bytes = (sources.len() as u64)
        .checked_mul(core::mem::size_of::<ImageSourceGpu>() as u64)
        .ok_or(WgpuError::InvalidInput)?;
    let off_bytes_est = (frame_count as u64)
        .checked_add(1)
        .and_then(|n| n.checked_mul(core::mem::size_of::<u32>() as u64))
        .ok_or(WgpuError::InvalidInput)?;
    let limits = ctx.device.limits();
    if !buffer_fits(&limits, out_bytes)
        || !buffer_fits(&limits, src_bytes)
        || !buffer_fits(&limits, off_bytes_est)
        || workgroups > limits.max_compute_workgroups_per_dimension
    {
        return Err(WgpuError::InvalidInput);
    }
    ws.ensure_output(&ctx.device, out_bytes);

    let params = ArirParams {
        order: order.as_u8() as u32,
        channels: ch as u32,
        frame_count: frame_count as u32,
        source_count: sources.len() as u32,
        sample_rate_hz,
        speed_of_sound_mps: c_mps,
        _pad0: 0,
        _pad1: 0,
    };
    let gpu_sources: Vec<ImageSourceGpu> = sources
        .iter()
        .map(|s| ImageSourceGpu {
            dir_x: s.amb_dir[0],
            dir_y: s.amb_dir[1],
            dir_z: s.amb_dir[2],
            dist_m: s.dist_m,
            gain: s.reflection_gain,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        })
        .collect();

    let params_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arir_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let src_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arir_sources"),
            contents: bytemuck::cast_slice(&gpu_sources),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); frame_count];
    for (si, tap) in sources.iter().enumerate() {
        if let Some(idx) = arir_delay_index(tap.dist_m, c_mps, sample_rate_hz, frame_count) {
            buckets[idx].push(si as u32);
            if let Some(next) = idx.checked_add(1) {
                if next < frame_count {
                    buckets[next].push(si as u32);
                }
            }
        }
    }
    let mut bucket_off = Vec::with_capacity(frame_count + 1);
    let mut bucket_src = Vec::new();
    bucket_off.push(0u32);
    for bucket in &buckets {
        bucket_src.extend_from_slice(bucket);
        bucket_off.push(bucket_src.len() as u32);
    }
    if bucket_src.is_empty() {
        bucket_src.push(0);
    }
    let off_bytes = (bucket_off.len() * core::mem::size_of::<u32>()) as u64;
    let buck_bytes = (bucket_src.len() * core::mem::size_of::<u32>()) as u64;
    if !buffer_fits(&limits, off_bytes) || !buffer_fits(&limits, buck_bytes) {
        return Err(WgpuError::InvalidInput);
    }
    let off_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arir_bucket_off"),
            contents: bytemuck::cast_slice(&bucket_off),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let buck_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("arir_bucket_src"),
            contents: bytemuck::cast_slice(&bucket_src),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let out_buf = ws.out_buf.as_ref().ok_or(WgpuError::InvalidInput)?;
    let read_buf = ws.read_buf.as_ref().ok_or(WgpuError::InvalidInput)?;

    let bgl = ctx.arir_pipeline.get_bind_group_layout(0);
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("arir_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: src_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: off_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: buck_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arir_enc"),
        });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("arir_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.arir_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    enc.copy_buffer_to_buffer(out_buf, 0, read_buf, 0, out_bytes);
    ctx.queue.submit(Some(enc.finish()));

    let slice = read_buf.slice(..out_bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| WgpuError::MapFailed)?
        .map_err(|_| WgpuError::MapFailed)?;
    let data = slice.get_mapped_range();
    let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    read_buf.unmap();
    Ok(result)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::arir_delay_index;

    #[test]
    fn extreme_finite_distance_does_not_overflow_index() {
        assert_eq!(arir_delay_index(f32::MAX, 343.0, 48_000.0, 1024), None);
        assert_eq!(arir_delay_index(3.43, 343.0, 48_000.0, 1024), Some(480));
        assert_eq!(arir_delay_index(0.0, 343.0, 48_000.0, 1024), Some(0));
    }
}
