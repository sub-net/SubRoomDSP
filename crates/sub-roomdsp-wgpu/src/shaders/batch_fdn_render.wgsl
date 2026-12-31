// Portable baseline WGSL shader: batch offline FDN decay envelope synthesis.
// Validates under `naga::valid::Capabilities::empty()` + `ValidationFlags::all()`.

struct BatchFdnParams {
    room_count: u32,
    frame_count: u32,
    line_count: u32,
    sample_rate_hz: f32,
}

struct RoomSpecGpu {
    rt60_low_s: f32,
    rt60_mid_s: f32,
    rt60_high_s: f32,
    coupling: f32,
}

@group(0) @binding(0) var<uniform> params: BatchFdnParams;
@group(0) @binding(1) var<storage, read> rooms: array<RoomSpecGpu>;
@group(0) @binding(2) var<storage, read> line_delays_s: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_energy: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.room_count * params.frame_count;
    let flat = gid.x;
    if (flat >= total) {
        return;
    }
    let room_idx = flat / params.frame_count;
    let frame = flat - room_idx * params.frame_count;
    let room = rooms[room_idx];
    let t = f32(frame) / max(params.sample_rate_hz, 1.0);

    var acc: f32 = 0.0;
    let ln10_3 = 6.9077554;
    for (var l: u32 = 0u; l < params.line_count; l = l + 1u) {
        let tau = max(line_delays_s[l], 0.001);
        let rt_a = max(room.rt60_low_s, 0.1);
        let rt_b = max(room.rt60_mid_s, 0.1);
        let rt_c = max(room.rt60_high_s, 0.1);
        let ea = exp(-ln10_3 * t / rt_a);
        let eb = exp(-ln10_3 * t / rt_b);
        let ec = exp(-ln10_3 * t / rt_c);
        let mix_e = (1.0 - room.coupling) * (0.4 * ea + 0.4 * eb + 0.2 * ec)
            + room.coupling * (0.25 * ea + 0.5 * eb + 0.25 * ec);
        let ripple = 0.5 + 0.5 * cos(6.2831853 * t / tau);
        acc = acc + mix_e * (0.7 + 0.3 * ripple);
    }
    out_energy[flat] = acc / f32(max(params.line_count, 1u));
}
