// Portable baseline WGSL shader: batched Masked-MagLS / iMagLS frequency-bin projection.
// Validates under `naga::valid::Capabilities::empty()` + `ValidationFlags::all()`.

struct MagLsParams {
    channels: u32,
    dir_count: u32,
    bin_count: u32,
    crossover_bin: u32,
    ild_weight: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: MagLsParams;
// SH basis matrix [dir * channels + ch]
@group(0) @binding(1) var<storage, read> sh_basis: array<f32>;
// Target HRTF magnitudes [dir * bin_count + bin] (left packed then right via offset)
@group(0) @binding(2) var<storage, read> target_mag: array<f32>;
// Spatio-spectral weighting mask [dir * bin_count + bin]
@group(0) @binding(3) var<storage, read> mask: array<f32>;
// Projected SH coefficients [ch * bin_count + bin] (left then right)
@group(0) @binding(4) var<storage, read_write> out_sh_coeff: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.channels * params.bin_count;
    let flat = gid.x;
    if (flat >= total) {
        return;
    }
    let ch = flat / params.bin_count;
    let bin = flat - ch * params.bin_count;
    let half_stride = params.dir_count * params.bin_count;

    var num_l: f32 = 0.0;
    var num_r: f32 = 0.0;
    var den: f32 = 1e-6;
    let use_mask = select(0.0, 1.0, bin >= params.crossover_bin);

    for (var d: u32 = 0u; d < params.dir_count; d = d + 1u) {
        let y = sh_basis[d * params.channels + ch];
        let idx = d * params.bin_count + bin;
        let w = mix(1.0, max(mask[idx], 0.05), use_mask);
        let ml = target_mag[idx];
        let mr = target_mag[half_stride + idx];
        let ild_adj = (ml - mr) * params.ild_weight * use_mask;
        num_l = num_l + w * y * (ml + 0.5 * ild_adj);
        num_r = num_r + w * y * (mr - 0.5 * ild_adj);
        den = den + w * y * y;
    }
    out_sh_coeff[flat] = num_l / den;
    out_sh_coeff[total + flat] = num_r / den;
}
