// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.31.2, Copyright Babylon.js contributors, licensed
// under the Apache License 2.0 (see ../LICENSE):
// packages/dev/core/src/Cameras/targetCamera.ts (setTarget, _getViewMatrix,
// _updateCameraRotationMatrix, _computeViewMatrix, the reference point and
// up vector) and camera.ts (minZ, maxZ, the orthographic branch of
// getProjectionMatrix).
//
// Changes: a left-handed `FreeCamera` in orthographic mode with no scene,
// parent, inputs, locked target, rotation quaternion or rig; the up vector
// is never turned by the rotation (`rotation.z` stays 0, as `setTarget`
// leaves it). The matrices are Babylon's `Float32Array`s (`Matrix`), and
// the arithmetic and its order are Babylon's, so they match bit for bit.

//! Babylon's `TargetCamera` (a `FreeCamera`) as SHAG's `ModelSprite` drives
//! its capture camera: placed, pointed at a target with `set_target`, and
//! seen through an orthographic box.

use crate::babylon::cameras::arc_rotate_camera::look_at_lh;
use crate::babylon::maths::math_rotation::{
    ortho_off_center_lh, quaternion_from_rotation_matrix, rotation_yaw_pitch_roll_matrix, to_euler_angles,
};
use crate::babylon::maths::math_vector::{Matrix, Vector3, invert, transform_coordinates};

/// Babylon's default `Epsilon`.
const EPSILON: f64 = 0.001;

/// `Vector3.UpReadOnly`.
const UP: Vector3 = Vector3::new(0.0, 1.0, 0.0);

/// A `FreeCamera` (`TargetCamera`), left-handed, in `ORTHOGRAPHIC_CAMERA`
/// mode.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetCamera {
    pub position: Vector3,
    pub up_vector: Vector3,
    /// `rotation`: pitch (`x`), yaw (`y`) and roll (`z`).
    pub rotation: Vector3,
    pub min_z: f64,
    pub max_z: f64,
    pub ortho_left: f64,
    pub ortho_right: f64,
    pub ortho_top: f64,
    pub ortho_bottom: f64,
    /// `_referencePoint`: forward, scaled to the last focal distance.
    reference_point: Vector3,
}

/// `Matrix.LookAtLHToRef` into a `Float32Array`.
#[allow(clippy::cast_possible_truncation)]
fn look_at(eye: Vector3, target: Vector3, up: Vector3) -> Matrix {
    look_at_lh(eye, target, up).to_cols_array().map(|v| v as f32)
}

impl TargetCamera {
    /// `new FreeCamera(name, position, scene)`: looking along +Z, `minZ` 1
    /// and `maxZ` 10000.
    #[must_use]
    pub fn new(position: Vector3) -> Self {
        Self {
            position,
            up_vector: UP,
            rotation: Vector3::zero(),
            min_z: 1.0,
            max_z: 10000.0,
            ortho_left: 0.0,
            ortho_right: 0.0,
            ortho_top: 0.0,
            ortho_bottom: 0.0,
            reference_point: Vector3::new(0.0, 0.0, 1.0),
        }
    }

    /// `setTarget`: turns the camera to look at `target` (the rotation, from
    /// a look-at with the world's up), and keeps the distance as the
    /// reference point's length.
    pub fn set_target(&mut self, target: Vector3) {
        self.up_vector = self.up_vector.normalize();
        let focal_distance = target.subtract(self.position).length();
        if focal_distance == 0.0 {
            // Scaling the reference point to zero would prevent later targets from restoring the view direction.
            return;
        }
        #[allow(clippy::float_cmp)]
        if self.position.z == target.z {
            self.position.z += EPSILON;
        }
        self.reference_point = self.reference_point.normalize().scale(focal_distance);
        let look = invert(&look_at(self.position, target, UP));
        let mut rotation = to_euler_angles(quaternion_from_rotation_matrix(&look));
        // Explicitly set z to 0 to match previous behavior.
        rotation.z = 0.0;
        self.rotation = rotation;
    }

    /// `getViewMatrix` (`_getViewMatrix`): the look-at from the position to
    /// the turned reference point, with the camera's up vector.
    #[must_use]
    pub fn view_matrix(&self) -> Matrix {
        let rotation = rotation_yaw_pitch_roll_matrix(self.rotation.y, self.rotation.x, self.rotation.z);
        let transformed = transform_coordinates(self.reference_point, &rotation);
        let current_target = self.position.add(transformed);
        look_at(self.position, current_target, self.up_vector)
    }

    /// `getProjectionMatrix` in orthographic mode, with every ortho bound
    /// set; `half_z_range` is the engine's `isNDCHalfZRange` (true for
    /// SHAGGER's 0..1 depth, false for WebGL).
    #[must_use]
    pub fn projection_matrix(&self, half_z_range: bool) -> Matrix {
        ortho_off_center_lh(
            self.ortho_left,
            self.ortho_right,
            self.ortho_bottom,
            self.ortho_top,
            self.min_z,
            self.max_z,
            half_z_range,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babylon::maths::math_vector::multiply;

    #[test]
    fn a_target_camera_sees_its_target_in_the_middle() {
        let mut camera = TargetCamera::new(Vector3::new(3.0, 4.0, -12.0));
        camera.ortho_left = -2.0;
        camera.ortho_right = 2.0;
        camera.ortho_top = 2.0;
        camera.ortho_bottom = -2.0;
        let target = Vector3::new(1.0, 1.0, 1.0);
        camera.set_target(target);
        let transform = multiply(&camera.view_matrix(), &camera.projection_matrix(true));
        let p = transform_coordinates(target, &transform);
        assert!(p.x.abs() < 1e-5 && p.y.abs() < 1e-5, "{p:?}");
        assert!(p.z > 0.0 && p.z < 1.0);
    }
}
