// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.31.2, packages/dev/core/src/Maths/math.vector.ts
// (Quaternion.FromRotationMatrixToRef, Quaternion.toEulerAnglesToRef,
// Matrix.FromQuaternionToRef, Matrix.RotationYawPitchRollToRef,
// Matrix.OrthoOffCenterLHToRef), Copyright Babylon.js contributors,
// licensed under the Apache License 2.0 (see ../LICENSE).
//
// Changes: free functions over the `Vector3`, `Quaternion` and `Matrix`
// of `math_vector`; a matrix is its sixteen f32 values, read back as f64
// as Babylon reads its `Float32Array`. The arithmetic and its order are
// Babylon's, with V8's `Math` functions, so results match bit for bit.

//! The rotation and projection helpers SHAG's `ModelSprite` capture camera
//! runs through: a quaternion from a rotation matrix and back, Euler angles
//! from a quaternion, and the left-handed orthographic projection.

use shagger_shared::fdlibm_asin::js_asin;
use shagger_shared::js::js_atan2;

use super::math_vector::{Matrix, Quaternion, Vector3, from_values, multiply};

/// `Quaternion.FromRotationMatrixToRef`: the rotation in a matrix's upper
/// 3×3.
#[must_use]
pub fn quaternion_from_rotation_matrix(matrix: &Matrix) -> Quaternion {
    let data = matrix.map(f64::from);
    let (m11, m12, m13) = (data[0], data[4], data[8]);
    let (m21, m22, m23) = (data[1], data[5], data[9]);
    let (m31, m32, m33) = (data[2], data[6], data[10]);
    let trace = m11 + m22 + m33;
    if trace > 0.0 {
        let s = 0.5 / (trace + 1.0).sqrt();
        Quaternion {
            w: 0.25 / s,
            x: (m32 - m23) * s,
            y: (m13 - m31) * s,
            z: (m21 - m12) * s,
        }
    } else if m11 > m22 && m11 > m33 {
        let s = 2.0 * (1.0 + m11 - m22 - m33).sqrt();
        Quaternion {
            w: (m32 - m23) / s,
            x: 0.25 * s,
            y: (m12 + m21) / s,
            z: (m13 + m31) / s,
        }
    } else if m22 > m33 {
        let s = 2.0 * (1.0 + m22 - m11 - m33).sqrt();
        Quaternion {
            w: (m13 - m31) / s,
            x: (m12 + m21) / s,
            y: 0.25 * s,
            z: (m23 + m32) / s,
        }
    } else {
        let s = 2.0 * (1.0 + m33 - m11 - m22).sqrt();
        Quaternion {
            w: (m21 - m12) / s,
            x: (m13 + m31) / s,
            y: (m23 + m32) / s,
            z: 0.25 * s,
        }
    }
}

/// `Quaternion.toEulerAngles` (`toEulerAnglesToRef`): the yaw, pitch and
/// roll as a vector (`y`, `x`, `z`).
#[must_use]
pub fn to_euler_angles(q: Quaternion) -> Vector3 {
    let (qz, qx, qy, qw) = (q.z, q.x, q.y, q.w);
    let z_axis_y = qy * qz - qx * qw;
    let limit = 0.499_999_9;
    if z_axis_y < -limit {
        Vector3::new(std::f64::consts::PI / 2.0, 2.0 * js_atan2(qy, qw), 0.0)
    } else if z_axis_y > limit {
        Vector3::new(-std::f64::consts::PI / 2.0, 2.0 * js_atan2(qy, qw), 0.0)
    } else {
        let sqw = qw * qw;
        let sqz = qz * qz;
        let sqx = qx * qx;
        let sqy = qy * qy;
        Vector3::new(
            js_asin(-2.0 * z_axis_y),
            js_atan2(2.0 * (qz * qx + qy * qw), sqz - sqx - sqy + sqw),
            js_atan2(2.0 * (qx * qy + qz * qw), -sqz - sqx + sqy + sqw),
        )
    }
}

/// `Matrix.FromQuaternionToRef`: the rotation matrix of a quaternion.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn rotation_matrix_from_quaternion(q: Quaternion) -> Matrix {
    let xx = q.x * q.x;
    let yy = q.y * q.y;
    let zz = q.z * q.z;
    let xy = q.x * q.y;
    let zw = q.z * q.w;
    let zx = q.z * q.x;
    let yw = q.y * q.w;
    let yz = q.y * q.z;
    let xw = q.x * q.w;
    [
        (1.0 - 2.0 * (yy + zz)) as f32,
        (2.0 * (xy + zw)) as f32,
        (2.0 * (zx - yw)) as f32,
        0.0,
        (2.0 * (xy - zw)) as f32,
        (1.0 - 2.0 * (zz + xx)) as f32,
        (2.0 * (yz + xw)) as f32,
        0.0,
        (2.0 * (zx + yw)) as f32,
        (2.0 * (yz - xw)) as f32,
        (1.0 - 2.0 * (yy + xx)) as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

/// `Matrix.RotationYawPitchRollToRef`: through the quaternion, as Babylon
/// builds it.
#[must_use]
pub fn rotation_yaw_pitch_roll_matrix(yaw: f64, pitch: f64, roll: f64) -> Matrix {
    rotation_matrix_from_quaternion(Quaternion::rotation_yaw_pitch_roll(yaw, pitch, roll))
}

/// `Matrix.OrthoOffCenterLHToRef`: the left-handed orthographic
/// projection, depth -1..1, or 0..1 with `half_z_range` (the engine's
/// `isNDCHalfZRange`, true for WebGPU and SHAGGER).
#[must_use]
pub fn ortho_off_center_lh(
    left: f64,
    right: f64,
    bottom: f64,
    top: f64,
    znear: f64,
    zfar: f64,
    half_z_range: bool,
) -> Matrix {
    let n = znear;
    let f = zfar;
    let a = 2.0 / (right - left);
    let b = 2.0 / (top - bottom);
    let c = 2.0 / (f - n);
    let d = -(f + n) / (f - n);
    let i0 = (left + right) / (left - right);
    let i1 = (top + bottom) / (bottom - top);
    let result = from_values([a, 0.0, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, 0.0, c, 0.0, i0, i1, d, 1.0]);
    if half_z_range {
        // mtxConvertNDCToHalfZRange
        let convert = from_values([
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0,
        ]);
        multiply(&result, &convert)
    } else {
        result
    }
}
