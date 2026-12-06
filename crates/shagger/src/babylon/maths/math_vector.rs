// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.31.2, packages/dev/core/src/Maths/math.vector.ts
// (class Vector3), Copyright Babylon.js contributors, licensed under the
// Apache License 2.0 (see ../LICENSE).
//
// Changes: only the methods SHAG's collision code and sprites call, as
// plain value methods on Copy types; a `Matrix` is its sixteen f32 values.
// The arithmetic and its order are Babylon's (Quaternion,
// Matrix.ComposeToRef, FromValuesToRef, TransformCoordinates,
// MultiplyMatricesToArray, Vector3.ProjectToRef, InvertMatrixToArray,
// Matrix.TransposeToRef and Vector3.TransformNormalFromFloatsToRef from
// Babylon.js 9.38.1),
// so results match bit for bit.

//! `Vector3`, as SHAG's physics uses it, and the `Quaternion` and `Matrix`
//! helpers its sprites use.

// Babylon's method names (`add`, `subtract`, ...), kept so ports read alike.
#![allow(clippy::should_implement_trait)]

/// Babylon's `Vector3`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vector3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vector3 {
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// `Vector3.Zero()`.
    #[must_use]
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    /// `add`.
    #[must_use]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    /// `addInPlace`.
    pub fn add_in_place(&mut self, o: Self) {
        *self = self.add(o);
    }

    /// `subtract`.
    #[must_use]
    pub fn subtract(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    /// `scale`.
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    /// `lengthSquared`.
    #[must_use]
    pub fn length_squared(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// `length`.
    #[must_use]
    pub fn length(self) -> f64 {
        self.length_squared().sqrt()
    }

    /// `normalize`: scales by the reciprocal of the length, and leaves a zero
    /// or unit-length vector untouched.
    #[must_use]
    pub fn normalize(self) -> Self {
        let len = self.length();
        #[allow(clippy::float_cmp)]
        if len == 0.0 || len == 1.0 {
            return self;
        }
        self.scale(1.0 / len)
    }

    /// `Vector3.Dot`.
    #[must_use]
    pub fn dot(a: Self, b: Self) -> f64 {
        a.x * b.x + a.y * b.y + a.z * b.z
    }

    /// `Vector3.Cross`.
    #[must_use]
    pub fn cross(l: Self, r: Self) -> Self {
        Self::new(l.y * r.z - l.z * r.y, l.z * r.x - l.x * r.z, l.x * r.y - l.y * r.x)
    }

    /// `Vector3.DistanceSquared`.
    #[must_use]
    pub fn distance_squared(a: Self, b: Self) -> f64 {
        let (x, y, z) = (a.x - b.x, a.y - b.y, a.z - b.z);
        x * x + y * y + z * z
    }

    /// `Vector3.Distance`.
    #[must_use]
    pub fn distance(a: Self, b: Self) -> f64 {
        Self::distance_squared(a, b).sqrt()
    }
}

/// Babylon's `Quaternion`, as `Quaternion.RotationYawPitchRollToRef` builds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quaternion {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Quaternion {
    /// `Quaternion.RotationYawPitchRollToRef`: the y-x-z orientation.
    #[must_use]
    pub fn rotation_yaw_pitch_roll(yaw: f64, pitch: f64, roll: f64) -> Self {
        use shagger_shared::js::{js_cos, js_sin};
        let half_roll = roll * 0.5;
        let half_pitch = pitch * 0.5;
        let half_yaw = yaw * 0.5;
        let sin_roll = js_sin(half_roll);
        let cos_roll = js_cos(half_roll);
        let sin_pitch = js_sin(half_pitch);
        let cos_pitch = js_cos(half_pitch);
        let sin_yaw = js_sin(half_yaw);
        let cos_yaw = js_cos(half_yaw);
        Self {
            x: cos_yaw * sin_pitch * cos_roll + sin_yaw * cos_pitch * sin_roll,
            y: sin_yaw * cos_pitch * cos_roll - cos_yaw * sin_pitch * sin_roll,
            z: cos_yaw * cos_pitch * sin_roll - sin_yaw * sin_pitch * cos_roll,
            w: cos_yaw * cos_pitch * cos_roll + sin_yaw * sin_pitch * sin_roll,
        }
    }
}

/// Babylon's `Matrix`: sixteen values in a `Float32Array`, row-major as
/// Babylon names them (`m[12..15]` the translation).
pub type Matrix = [f32; 16];

/// `Matrix.ComposeToRef`: scale, then rotate, then translate; each value
/// rounded to f32 as the store into `_m` rounds it.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn compose(scale: Vector3, rotation: Quaternion, translation: Vector3) -> Matrix {
    let Quaternion { x, y, z, w } = rotation;
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    let (sx, sy, sz) = (scale.x, scale.y, scale.z);
    [
        ((1.0 - (yy + zz)) * sx) as f32,
        ((xy + wz) * sx) as f32,
        ((xz - wy) * sx) as f32,
        0.0,
        ((xy - wz) * sy) as f32,
        ((1.0 - (xx + zz)) * sy) as f32,
        ((yz + wx) * sy) as f32,
        0.0,
        ((xz + wy) * sz) as f32,
        ((yz - wx) * sz) as f32,
        ((1.0 - (xx + yy)) * sz) as f32,
        0.0,
        translation.x as f32,
        translation.y as f32,
        translation.z as f32,
        1.0,
    ]
}

/// `Matrix.FromValuesToRef`: sixteen values, each rounded to f32.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn from_values(values: [f64; 16]) -> Matrix {
    values.map(|v| v as f32)
}

/// `Vector3.TransformCoordinates` with the matrix's f32 values widened, as
/// Babylon reads `_m`: the point times the matrix, divided by w.
#[must_use]
pub fn transform_coordinates(v: Vector3, m: &Matrix) -> Vector3 {
    let m = m.map(f64::from);
    let rx = v.x * m[0] + v.y * m[4] + v.z * m[8] + m[12];
    let ry = v.x * m[1] + v.y * m[5] + v.z * m[9] + m[13];
    let rz = v.x * m[2] + v.y * m[6] + v.z * m[10] + m[14];
    let rw = 1.0 / (v.x * m[3] + v.y * m[7] + v.z * m[11] + m[15]);
    Vector3::new(rx * rw, ry * rw, rz * rw)
}

/// `MultiplyMatricesToArray(a, b)`: `a` times `b` in Babylon's row-vector
/// order, each sum of four f64 products rounded to f32 as the store rounds it.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    let m = a.map(f64::from);
    let o = b.map(f64::from);
    let mut out = [0.0f32; 16];
    for row in 0..4 {
        for col in 0..4 {
            let r = row * 4;
            out[r + col] =
                (m[r] * o[col] + m[r + 1] * o[4 + col] + m[r + 2] * o[8 + col] + m[r + 3] * o[12 + col]) as f32;
        }
    }
    out
}

/// `Vector3.ProjectToRef(vector, Matrix.Identity, transform, viewport)`:
/// the point on screen, in pixels from the viewport's top left (`x`, `y`)
/// and depth (`z`). `half_z` is the engine's `isNDCHalfZRange` (true for
/// SHAGGER's 0..1 depth).
#[must_use]
pub fn project(v: Vector3, transform: &Matrix, viewport: [f64; 4], half_z: bool) -> Vector3 {
    let [cx, cy, cw, ch] = viewport;
    let (z_scale, z_offset) = if half_z { (1.0, 0.0) } else { (0.5, 0.5) };
    let viewport_matrix = from_values([
        cw / 2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -ch / 2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        z_scale,
        0.0,
        cx + cw / 2.0,
        ch / 2.0 + cy,
        z_offset,
        1.0,
    ]);
    // The identity world times `transform` is `transform`, value for value.
    transform_coordinates(v, &multiply(transform, &viewport_matrix))
}

/// `Matrix.invertToRef` (`InvertMatrixToArray`): the cofactors over the
/// determinant, in f64 from the f32 values, each entry rounded to f32. A
/// matrix that cannot be inverted (determinant 0) comes back as it is.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
pub fn invert(source: &Matrix) -> Matrix {
    let m = source.map(f64::from);
    let (m00, m01, m02, m03) = (m[0], m[1], m[2], m[3]);
    let (m10, m11, m12, m13) = (m[4], m[5], m[6], m[7]);
    let (m20, m21, m22, m23) = (m[8], m[9], m[10], m[11]);
    let (m30, m31, m32, m33) = (m[12], m[13], m[14], m[15]);
    let det_22_33 = m22 * m33 - m32 * m23;
    let det_21_33 = m21 * m33 - m31 * m23;
    let det_21_32 = m21 * m32 - m31 * m22;
    let det_20_33 = m20 * m33 - m30 * m23;
    let det_20_32 = m20 * m32 - m22 * m30;
    let det_20_31 = m20 * m31 - m30 * m21;
    let cofact_00 = m11 * det_22_33 - m12 * det_21_33 + m13 * det_21_32;
    let cofact_01 = -(m10 * det_22_33 - m12 * det_20_33 + m13 * det_20_32);
    let cofact_02 = m10 * det_21_33 - m11 * det_20_33 + m13 * det_20_31;
    let cofact_03 = -(m10 * det_21_32 - m11 * det_20_32 + m12 * det_20_31);
    let det = m00 * cofact_00 + m01 * cofact_01 + m02 * cofact_02 + m03 * cofact_03;
    if det == 0.0 {
        return *source;
    }
    let det_inv = 1.0 / det;
    let det_12_33 = m12 * m33 - m32 * m13;
    let det_11_33 = m11 * m33 - m31 * m13;
    let det_11_32 = m11 * m32 - m31 * m12;
    let det_10_33 = m10 * m33 - m30 * m13;
    let det_10_32 = m10 * m32 - m30 * m12;
    let det_10_31 = m10 * m31 - m30 * m11;
    let det_12_23 = m12 * m23 - m22 * m13;
    let det_11_23 = m11 * m23 - m21 * m13;
    let det_11_22 = m11 * m22 - m21 * m12;
    let det_10_23 = m10 * m23 - m20 * m13;
    let det_10_22 = m10 * m22 - m20 * m12;
    let det_10_21 = m10 * m21 - m20 * m11;
    let cofact_10 = -(m01 * det_22_33 - m02 * det_21_33 + m03 * det_21_32);
    let cofact_11 = m00 * det_22_33 - m02 * det_20_33 + m03 * det_20_32;
    let cofact_12 = -(m00 * det_21_33 - m01 * det_20_33 + m03 * det_20_31);
    let cofact_13 = m00 * det_21_32 - m01 * det_20_32 + m02 * det_20_31;
    let cofact_20 = m01 * det_12_33 - m02 * det_11_33 + m03 * det_11_32;
    let cofact_21 = -(m00 * det_12_33 - m02 * det_10_33 + m03 * det_10_32);
    let cofact_22 = m00 * det_11_33 - m01 * det_10_33 + m03 * det_10_31;
    let cofact_23 = -(m00 * det_11_32 - m01 * det_10_32 + m02 * det_10_31);
    let cofact_30 = -(m01 * det_12_23 - m02 * det_11_23 + m03 * det_11_22);
    let cofact_31 = m00 * det_12_23 - m02 * det_10_23 + m03 * det_10_22;
    let cofact_32 = -(m00 * det_11_23 - m01 * det_10_23 + m03 * det_10_21);
    let cofact_33 = m00 * det_11_22 - m01 * det_10_22 + m02 * det_10_21;
    [
        cofact_00, cofact_10, cofact_20, cofact_30, cofact_01, cofact_11, cofact_21, cofact_31, cofact_02, cofact_12,
        cofact_22, cofact_32, cofact_03, cofact_13, cofact_23, cofact_33,
    ]
    .map(|c| (c * det_inv) as f32)
}

/// `Matrix.TransposeToRef`.
#[must_use]
pub fn transpose(m: &Matrix) -> Matrix {
    std::array::from_fn(|i| m[(i % 4) * 4 + i / 4])
}

/// `Vector3.TransformNormalFromFloatsToRef`: the direction times the matrix,
/// without the translation.
#[must_use]
pub fn transform_normal(v: Vector3, m: &Matrix) -> Vector3 {
    let m = m.map(f64::from);
    Vector3::new(
        v.x * m[0] + v.y * m[4] + v.z * m[8],
        v.x * m[1] + v.y * m[5] + v.z * m[9],
        v.x * m[2] + v.y * m[6] + v.z * m[10],
    )
}
