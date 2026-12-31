//! Higher-Order Ambisonics (HOA1–HOA3) ACN/SN3D basis, rotation, and VBAP helpers.
//!
//! Ambisonic right-handed frame:
//! - `+X` = forward
//! - `+Y` = left
//! - `+Z` = up

use crate::{normalize_or, RoomError, MAX_SPEAKERS};

/// Supported spherical-harmonic Ambisonics order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HoaOrder {
    Order1 = 1,
    Order2 = 2,
    Order3 = 3,
}

impl HoaOrder {
    /// Parse an integer order `1..=3`.
    pub const fn from_u8(v: u8) -> Result<Self, RoomError> {
        match v {
            1 => Ok(Self::Order1),
            2 => Ok(Self::Order2),
            3 => Ok(Self::Order3),
            _ => Err(RoomError::InvalidOrder),
        }
    }

    /// Order integer (`1`, `2`, or `3`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Channel count `(L + 1)^2` (`4`, `9`, or `16`).
    pub const fn channels(self) -> usize {
        let n = (self as usize) + 1;
        n * n
    }
}

/// Map a graphics right-handed Y-up direction (`+X` right, `+Y` up, `-Z` forward)
/// into the Ambisonic frame (`+X` forward, `+Y` left, `+Z` up).
#[inline]
pub fn dir_from_y_up(right: f32, up: f32, neg_forward: f32) -> [f32; 3] {
    normalize_or([-neg_forward, -right, up], [1.0, 0.0, 0.0])
}

/// Evaluate real ACN/SN3D spherical harmonics up to order `3` into a 16-slot array.
#[inline]
fn eval_sn3d_16(dir: [f32; 3]) -> [f32; 16] {
    let d = normalize_or(dir, [1.0, 0.0, 0.0]);
    let x = d[0];
    let y = d[1];
    let z = d[2];
    let x2 = x * x;
    let y2 = y * y;
    let z2 = z * z;

    const SQRT3: f32 = 1.732_050_8;
    const HALF_SQRT3: f32 = 0.866_025_4;
    const SQRT_5_8: f32 = 0.790_569_4;
    const SQRT_15: f32 = 3.872_983_3;
    const SQRT_3_8: f32 = 0.612_372_4;
    const SQRT_15_4: f32 = 1.936_491_7;

    [
        // Order 0 (ACN 0)
        1.0,
        // Order 1 (ACN 1..=3: Y, Z, X)
        y,
        z,
        x,
        // Order 2 (ACN 4..=8)
        SQRT3 * x * y,
        SQRT3 * y * z,
        0.5 * (3.0 * z2 - 1.0),
        SQRT3 * x * z,
        HALF_SQRT3 * (x2 - y2),
        // Order 3 (ACN 9..=15)
        SQRT_5_8 * y * (3.0 * x2 - y2),
        SQRT_15 * x * y * z,
        SQRT_3_8 * y * (5.0 * z2 - 1.0),
        0.5 * z * (5.0 * z2 - 3.0),
        SQRT_3_8 * x * (5.0 * z2 - 1.0),
        SQRT_15_4 * z * (x2 - y2),
        SQRT_5_8 * x * (x2 - 3.0 * y2),
    ]
}

/// Compute real ACN/SN3D spherical-harmonic weights for an Ambisonic unit direction.
/// Channels beyond `order.channels()` are zero-filled if `CH` is larger.
#[inline]
pub fn hoa_weights<const CH: usize>(order: HoaOrder, amb_dir: [f32; 3]) -> [f32; CH] {
    let full = eval_sn3d_16(amb_dir);
    let n = order.channels().min(CH);
    let mut out = [0.0f32; CH];
    out[..n].copy_from_slice(&full[..n]);
    out
}

/// Write real ACN/SN3D spherical-harmonic weights into `out`.
pub fn hoa_weights_slice(
    order: HoaOrder,
    amb_dir: [f32; 3],
    out: &mut [f32],
) -> Result<(), RoomError> {
    let n = order.channels();
    if out.len() < n {
        return Err(RoomError::BufferTooSmall);
    }
    let full = eval_sn3d_16(amb_dir);
    out[..n].copy_from_slice(&full[..n]);
    Ok(())
}

/// Max-rE weighting factor for degree `l` at Ambisonics order `order`.
#[inline]
pub fn max_re_weight(order: HoaOrder, l: u8) -> f32 {
    if l > order.as_u8() {
        return 0.0;
    }
    let angle = 137.9_f32.to_radians() / (order.as_u8() as f32 + 1.51);
    let c = libm::cosf(angle);
    legendre_p(l, c)
}

/// In-phase weighting factor for degree `l` at Ambisonics order `order`.
#[inline]
pub fn in_phase_weight(order: HoaOrder, l: u8) -> f32 {
    let n = order.as_u8() as usize;
    let d = l as usize;
    if d > n {
        return 0.0;
    }
    let num = fact(n) * fact(n + 1);
    let den = fact(n + d + 1) * fact(n - d);
    (num as f32) / (den as f32)
}

const fn fact(n: usize) -> u64 {
    let mut r = 1u64;
    let mut i = 2usize;
    while i <= n {
        r *= i as u64;
        i += 1;
    }
    r
}

#[inline]
fn legendre_p(l: u8, x: f32) -> f32 {
    match l {
        0 => 1.0,
        1 => x,
        2 => 0.5 * (3.0 * x * x - 1.0),
        3 => 0.5 * x * (5.0 * x * x - 3.0),
        _ => 0.0,
    }
}

/// Build a 3x3 proper rotation matrix from Z-Y-Z Euler angles (radians).
fn rot_matrix_z_y_z(yaw: f32, pitch: f32, roll: f32) -> [[f32; 3]; 3] {
    let (s1, c1) = (libm::sinf(yaw), libm::cosf(yaw));
    let (s2, c2) = (libm::sinf(pitch), libm::cosf(pitch));
    let (s3, c3) = (libm::sinf(roll), libm::cosf(roll));
    [
        [c1 * c2 * c3 - s1 * s3, -c3 * s1 - c1 * c2 * s3, c1 * s2],
        [c1 * s3 + c2 * c3 * s1, c1 * c3 - c2 * s1 * s3, s1 * s2],
        [-c3 * s2, s2 * s3, c2],
    ]
}

/// Build a 3x3 rotation matrix from a unit quaternion `[w, x, y, z]`.
fn rot_matrix_quat(q: [f32; 4]) -> [[f32; 3]; 3] {
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / libm::sqrtf(norm_sq);
    let w = q[0] * inv;
    let x = q[1] * inv;
    let y = q[2] * inv;
    let z = q[3] * inv;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Multiply 3x3 matrix `r` by column vector `v`.
#[inline]
fn mul_mat3_vec(r: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

/// Build the degree-1 SH matrix indexed by `(m + 1)` where order is `(Y=-1, Z=0, X=+1)`.
#[inline]
fn sh_m1(r: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    // Basis order for (m = -1, 0, 1) corresponds to Cartesian (y=1, z=2, x=0).
    let idx = [1usize, 2, 0];
    let mut m1 = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m1[i][j] = r[idx[i]][idx[j]];
        }
    }
    m1
}

/// Build exact real-SH rotation block for degree `l in {1, 2, 3}` using
/// Ivanic-Ruedenberg recurrence on the `(y, z, x)` order-1 block.
fn ir_block_p(i: i32, l: i32, a: i32, b: i32, m1: &[[f32; 3]; 3], prev: &[[f32; 7]; 7]) -> f32 {
    let lm1 = l - 1;
    let r_i = |k: i32| m1[(i + 1) as usize][(k + 1) as usize];
    let p_prev = |aa: i32, bb: i32| prev[(aa + lm1) as usize][(bb + lm1) as usize];
    if b == lm1 + 1 {
        r_i(1) * p_prev(a, lm1) - r_i(-1) * p_prev(a, -lm1)
    } else if b == -(lm1 + 1) {
        r_i(1) * p_prev(a, -lm1) + r_i(-1) * p_prev(a, lm1)
    } else {
        r_i(0) * p_prev(a, b)
    }
}

fn ir_eval_entry(l: i32, m: i32, n: i32, m1: &[[f32; 3]; 3], prev: &[[f32; 7]; 7]) -> f32 {
    let dm0 = if m == 0 { 1.0f32 } else { 0.0f32 };
    let lf = l as f32;
    let denom = if n.abs() == l {
        2.0 * lf * (2.0 * lf - 1.0)
    } else {
        (l * l - n * n) as f32
    };
    let u = libm::sqrtf(((l * l - m * m) as f32) / denom);
    let am = m.abs() as f32;
    let v =
        0.5 * libm::sqrtf(((1.0 + dm0) * (lf + am - 1.0) * (lf + am)) / denom) * (1.0 - 2.0 * dm0);
    let w = -0.5 * libm::sqrtf(((lf - am - 1.0) * (lf - am)) / denom) * (1.0 - dm0);

    let mut sum = 0.0f32;
    if u != 0.0 {
        sum += u * ir_block_p(0, l, m, n, m1, prev);
    }
    if v != 0.0 {
        let term = if m == 0 {
            ir_block_p(1, l, 1, n, m1, prev) + ir_block_p(-1, l, -1, n, m1, prev)
        } else if m > 0 {
            let d1 = if m == 1 { 1.0f32 } else { 0.0f32 };
            ir_block_p(1, l, m - 1, n, m1, prev) * libm::sqrtf(1.0 + d1)
                - ir_block_p(-1, l, -(m - 1), n, m1, prev) * (1.0 - d1)
        } else {
            let d1 = if m == -1 { 1.0f32 } else { 0.0f32 };
            ir_block_p(1, l, m + 1, n, m1, prev) * (1.0 - d1)
                + ir_block_p(-1, l, -(m + 1), n, m1, prev) * libm::sqrtf(1.0 + d1)
        };
        sum += v * term;
    }
    if w != 0.0 {
        let term = if m > 0 {
            ir_block_p(1, l, m + 1, n, m1, prev) + ir_block_p(-1, l, -(m + 1), n, m1, prev)
        } else {
            ir_block_p(1, l, m - 1, n, m1, prev) - ir_block_p(-1, l, -(m - 1), n, m1, prev)
        };
        sum += w * term;
    }
    sum
}

/// Apply real-SH rotation matrix `r` to an ACN/SN3D vector in place.
/// Exact for orders 1, 2, and 3 (`84` MACs total for order 3).
fn rotate_hoa_mat<const CH: usize>(order: HoaOrder, r: &[[f32; 3]; 3], hoa: &mut [f32; CH]) {
    let m1 = sh_m1(r);
    let mut prev = [[0.0f32; 7]; 7];
    if CH >= 4 {
        let src = [hoa[1], hoa[2], hoa[3]];
        for i in 0..3 {
            hoa[1 + i] = m1[i][0] * src[0] + m1[i][1] * src[1] + m1[i][2] * src[2];
            for j in 0..3 {
                prev[i][j] = m1[i][j];
            }
        }
    }
    if order.as_u8() < 2 || CH < 9 {
        return;
    }
    let mut m2 = [[0.0f32; 7]; 7];
    for (mi, row) in m2.iter_mut().enumerate().take(5) {
        let m = (mi as i32) - 2;
        for (ni, slot) in row.iter_mut().enumerate().take(5) {
            let n = (ni as i32) - 2;
            *slot = ir_eval_entry(2, m, n, &m1, &prev);
        }
    }
    let src2 = [hoa[4], hoa[5], hoa[6], hoa[7], hoa[8]];
    for (mi, dst) in hoa[4..9].iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (ni, &sv) in src2.iter().enumerate() {
            acc += m2[mi][ni] * sv;
        }
        *dst = acc;
    }
    if order.as_u8() < 3 || CH < 16 {
        return;
    }
    let mut m3 = [[0.0f32; 7]; 7];
    for (mi, row) in m3.iter_mut().enumerate() {
        let m = (mi as i32) - 3;
        for (ni, slot) in row.iter_mut().enumerate() {
            let n = (ni as i32) - 3;
            *slot = ir_eval_entry(3, m, n, &m1, &m2);
        }
    }
    let src3 = [hoa[9], hoa[10], hoa[11], hoa[12], hoa[13], hoa[14], hoa[15]];
    for (mi, dst) in hoa[9..16].iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (ni, &sv) in src3.iter().enumerate() {
            acc += m3[mi][ni] * sv;
        }
        *dst = acc;
    }
}

/// Rotate an ACN/SN3D sound field by Z-Y-Z Euler angles (radians) in place.
/// Satisfies `hoa_weights(order, R * dir) == rotate_hoa_z_y_z(order, ..., hoa_weights(order, dir))`.
pub fn rotate_hoa_z_y_z<const CH: usize>(
    order: HoaOrder,
    yaw: f32,
    pitch: f32,
    roll: f32,
    hoa: &mut [f32; CH],
) {
    let r = rot_matrix_z_y_z(yaw, pitch, roll);
    rotate_hoa_mat(order, &r, hoa);
}

/// Rotate an ACN/SN3D sound field by a unit quaternion `[w, x, y, z]` in place.
pub fn rotate_hoa_quat<const CH: usize>(order: HoaOrder, quat_wxyz: [f32; 4], hoa: &mut [f32; CH]) {
    let r = rot_matrix_quat(quat_wxyz);
    rotate_hoa_mat(order, &r, hoa);
}

/// Rotate a direction vector by Z-Y-Z Euler angles (used for tests and image-source helpers).
pub fn rotate_dir_z_y_z(yaw: f32, pitch: f32, roll: f32, dir: [f32; 3]) -> [f32; 3] {
    let r = rot_matrix_z_y_z(yaw, pitch, roll);
    mul_mat3_vec(&r, dir)
}

/// Standard speaker layouts for VBAP matrix generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeakerLayout {
    Stereo30,
    Quad,
    Surround51,
    Surround71,
    Cube8,
}

impl SpeakerLayout {
    /// Return unit speaker directions in the Ambisonic frame (`+X` forward, `+Y` left, `+Z` up).
    pub fn directions(self) -> &'static [[f32; 3]] {
        const S30: &[[f32; 3]] = &[[0.866_025_4, 0.5, 0.0], [0.866_025_4, -0.5, 0.0]];
        const QUAD: &[[f32; 3]] = &[
            [0.707_106_77, 0.707_106_77, 0.0],
            [0.707_106_77, -0.707_106_77, 0.0],
            [-0.707_106_77, 0.707_106_77, 0.0],
            [-0.707_106_77, -0.707_106_77, 0.0],
        ];
        const S51: &[[f32; 3]] = &[
            [0.866_025_4, 0.5, 0.0],
            [0.866_025_4, -0.5, 0.0],
            [1.0, 0.0, 0.0],
            [-0.342_020_15, 0.939_692_6, 0.0],
            [-0.342_020_15, -0.939_692_6, 0.0],
        ];
        const S71: &[[f32; 3]] = &[
            [0.866_025_4, 0.5, 0.0],
            [0.866_025_4, -0.5, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [-0.866_025_4, 0.5, 0.0],
            [-0.866_025_4, -0.5, 0.0],
        ];
        const C: f32 = 0.577_350_26;
        const CUBE: &[[f32; 3]] = &[
            [C, C, C],
            [C, -C, C],
            [-C, C, C],
            [-C, -C, C],
            [C, C, -C],
            [C, -C, -C],
            [-C, C, -C],
            [-C, -C, -C],
        ];
        match self {
            Self::Stereo30 => S30,
            Self::Quad => QUAD,
            Self::Surround51 => S51,
            Self::Surround71 => S71,
            Self::Cube8 => CUBE,
        }
    }
}

/// Build a row-major `ch × speaker_count` energy-normalized VBAP decoding matrix
/// using optional max-rE weighting.
pub fn build_vbap_matrix(
    order: HoaOrder,
    speaker_dirs: &[[f32; 3]],
    use_max_re: bool,
    out: &mut [f32],
) -> Result<(), RoomError> {
    let ch = order.channels();
    let spk = speaker_dirs.len();
    if spk == 0 || spk > MAX_SPEAKERS {
        return Err(RoomError::InvalidSpeakerCount);
    }
    if out.len() < ch * spk {
        return Err(RoomError::BufferTooSmall);
    }
    let scale = 1.0 / (spk as f32);
    for (s_idx, &dir) in speaker_dirs.iter().enumerate() {
        let sh = eval_sn3d_16(dir);
        for (c, &sh_val) in sh.iter().take(ch).enumerate() {
            let l = degree_for_acn(c);
            let w = if use_max_re {
                max_re_weight(order, l)
            } else {
                1.0
            };
            let order_norm = (2 * (l as usize) + 1) as f32;
            out[c * spk + s_idx] = sh_val * w * order_norm * scale;
        }
    }
    Ok(())
}

/// Return spherical-harmonic degree `l` for ACN channel index `acn`.
#[inline]
pub const fn degree_for_acn(acn: usize) -> u8 {
    match acn {
        0 => 0,
        1..=3 => 1,
        4..=8 => 2,
        9..=15 => 3,
        _ => 4,
    }
}
