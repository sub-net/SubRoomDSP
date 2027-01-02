// Portable baseline WGSL shader: parallel image-source ARIR accumulation (HOA1-HOA3).
// Validates under `naga::valid::Capabilities::empty()` + `ValidationFlags::all()`.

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

@group(0) @binding(0) var<uniform> params: ArirParams;
@group(0) @binding(1) var<storage, read> sources: array<ImageSourceGpu>;
@group(0) @binding(2) var<storage, read_write> out_arir: array<f32>;
@group(0) @binding(3) var<storage, read> bucket_off: array<u32>;
@group(0) @binding(4) var<storage, read> bucket_src: array<u32>;

fn eval_sn3d(dx: f32, dy: f32, dz: f32, ch: u32) -> f32 {
    let x2 = dx * dx;
    let y2 = dy * dy;
    let z2 = dz * dz;
    switch ch {
        case 0u: { return 1.0; }
        case 1u: { return dy; }
        case 2u: { return dz; }
        case 3u: { return dx; }
        case 4u: { return 1.7320508 * dx * dy; }
        case 5u: { return 1.7320508 * dy * dz; }
        case 6u: { return 0.5 * (3.0 * z2 - 1.0); }
        case 7u: { return 1.7320508 * dx * dz; }
        case 8u: { return 0.8660254 * (x2 - y2); }
        case 9u: { return 0.7905694 * dy * (3.0 * x2 - y2); }
        case 10u: { return 3.8729833 * dx * dy * dz; }
        case 11u: { return 0.6123724 * dy * (5.0 * z2 - 1.0); }
        case 12u: { return 0.5 * dz * (5.0 * z2 - 3.0); }
        case 13u: { return 0.6123724 * dx * (5.0 * z2 - 1.0); }
        case 14u: { return 1.9364917 * dz * (x2 - y2); }
        case 15u: { return 0.7905694 * dx * (x2 - 3.0 * y2); }
        default: { return 0.0; }
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.channels * params.frame_count;
    let flat = gid.x;
    if (flat >= total) {
        return;
    }
    let ch = flat / params.frame_count;
    let frame = flat - ch * params.frame_count;
    var acc: f32 = 0.0;
    let bucket_start = bucket_off[frame];
    let bucket_end = bucket_off[frame + 1u];
    for (var k: u32 = bucket_start; k < bucket_end; k = k + 1u) {
        let src = sources[bucket_src[k]];
        let delay_f = (src.dist_m / params.speed_of_sound_mps) * params.sample_rate_hz;
        let max_delay = min(f32(params.frame_count), 4294967040.0);
        if (!(delay_f >= 0.0) || !(delay_f < max_delay)) {
            continue;
        }
        let idx = u32(floor(delay_f));
        let frac = delay_f - f32(idx);
        var w: f32 = 0.0;
        if (idx == frame) {
            w = src.gain * (1.0 - frac);
        } else if (idx + 1u == frame) {
            w = src.gain * frac;
        }
        if (w != 0.0) {
            let len_sq = src.dir_x * src.dir_x + src.dir_y * src.dir_y + src.dir_z * src.dir_z;
            var nx = 1.0;
            var ny = 0.0;
            var nz = 0.0;
            if (len_sq > 1e-12) {
                let inv = inverseSqrt(len_sq);
                nx = src.dir_x * inv;
                ny = src.dir_y * inv;
                nz = src.dir_z * inv;
            }
            acc = acc + w * eval_sn3d(nx, ny, nz, ch);
        }
    }
    out_arir[flat] = acc;
}
