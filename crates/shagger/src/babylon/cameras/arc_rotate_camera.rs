// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.38.1, Copyright Babylon.js contributors, licensed
// under the Apache License 2.0 (see ../LICENSE):
// packages/dev/core/src/Cameras/arcRotateCamera.ts (alpha, beta, radius,
// target, the limits, _checkLimits, rebuildAnglesAndRadius, setTarget,
// _getViewMatrix, ComputeAlpha, ComputeBeta), camera.ts (fov, minZ, maxZ)
// and Maths/math.vector.ts (Matrix.LookAtLHToRef), and
// Culling/ray.core.ts (Ray.intersectsPlane).
//
// Changes: no scene, inputs, inertia, interpolation, collisions, custom up
// vector, mesh targets or target screen offset; the inertial offsets are
// kept as fields so a rig can zero them as SHAG's do. The view is
// left-handed (Babylon's default), and `to_camera` hands it to SHAGGER's
// renderer camera.

//! Babylon's `ArcRotateCamera`: a camera orbiting a target, set by two
//! angles and a distance, as SHAG's camera rigs drive it.

use glam::{DMat4, DVec4, Vec3};
use std::f64::consts::PI;

use crate::babylon::maths::math_vector::Vector3;
use crate::rendering::camera::Camera;

/// `ComputeAlpha`: the longitudinal angle of an offset from the target.
#[must_use]
pub fn compute_alpha(offset: Vector3) -> f64 {
    // Default alpha to π/2 to handle the edge case where x and z are both zero (when looking along up axis)
    let mut alpha = PI / 2.0;
    if !(offset.x == 0.0 && offset.z == 0.0) {
        alpha = (offset.x / (offset.x.powi(2) + offset.z.powi(2)).sqrt()).acos();
    }
    if offset.z < 0.0 {
        alpha = 2.0 * PI - alpha;
    }
    alpha
}

/// `ComputeBeta`.
#[must_use]
pub fn compute_beta(vertical_offset: f64, radius: f64) -> f64 {
    (vertical_offset / radius).acos()
}

/// `ArcRotateCamera`.
#[derive(Debug, Clone, PartialEq)]
pub struct ArcRotateCamera {
    /// Longitudinal angle, radians.
    pub alpha: f64,
    /// Latitudinal angle, radians (0 looks straight down).
    pub beta: f64,
    /// Distance from the target.
    pub radius: f64,
    pub target: Vector3,
    /// Where the camera stands; follows the angles when the view is taken
    /// ([`ArcRotateCamera::view_matrix`]).
    pub position: Vector3,
    pub lower_alpha_limit: Option<f64>,
    pub upper_alpha_limit: Option<f64>,
    /// Babylon's default is 0.01.
    pub lower_beta_limit: Option<f64>,
    /// Babylon's default is π - 0.01.
    pub upper_beta_limit: Option<f64>,
    pub lower_radius_limit: Option<f64>,
    pub upper_radius_limit: Option<f64>,
    pub lower_target_y_limit: f64,
    pub allow_upside_down: bool,
    pub inertial_alpha_offset: f64,
    pub inertial_beta_offset: f64,
    pub inertial_radius_offset: f64,
    pub inertial_panning_x: f64,
    pub inertial_panning_y: f64,
    /// Vertical field of view, radians.
    pub fov: f64,
    pub min_z: f64,
    pub max_z: f64,
}

impl ArcRotateCamera {
    /// `new ArcRotateCamera(name, alpha, beta, radius, target, scene)`.
    #[must_use]
    pub fn new(alpha: f64, beta: f64, radius: f64, target: Vector3) -> Self {
        let mut camera = Self {
            alpha: 0.0,
            beta: 0.0,
            radius: 0.0,
            target: Vector3::zero(),
            position: Vector3::zero(),
            lower_alpha_limit: None,
            upper_alpha_limit: None,
            lower_beta_limit: Some(0.01),
            upper_beta_limit: Some(PI - 0.01),
            lower_radius_limit: None,
            upper_radius_limit: None,
            lower_target_y_limit: f64::NEG_INFINITY,
            allow_upside_down: true,
            inertial_alpha_offset: 0.0,
            inertial_beta_offset: 0.0,
            inertial_radius_offset: 0.0,
            inertial_panning_x: 0.0,
            inertial_panning_y: 0.0,
            fov: 0.8,
            min_z: 1.0,
            max_z: 10000.0,
        };
        camera.set_target(target);
        camera.alpha = alpha;
        camera.beta = beta;
        camera.radius = radius;
        camera.view_matrix();
        camera
    }

    /// `_checkLimits`, which Babylon runs each frame before the view.
    pub fn check_limits(&mut self) {
        match self.lower_beta_limit {
            None => {
                if self.allow_upside_down && self.beta > PI {
                    self.beta -= 2.0 * PI;
                }
            }
            Some(lower) => {
                if self.beta < lower {
                    self.beta = lower;
                }
            }
        }
        match self.upper_beta_limit {
            None => {
                if self.allow_upside_down && self.beta < -PI {
                    self.beta += 2.0 * PI;
                }
            }
            Some(upper) => {
                if self.beta > upper {
                    self.beta = upper;
                }
            }
        }
        if let Some(lower) = self.lower_alpha_limit
            && self.alpha < lower
        {
            self.alpha = lower;
        }
        if let Some(upper) = self.upper_alpha_limit
            && self.alpha > upper
        {
            self.alpha = upper;
        }
        if let Some(lower) = self.lower_radius_limit
            && self.radius < lower
        {
            self.radius = lower;
            self.inertial_radius_offset = 0.0;
        }
        if let Some(upper) = self.upper_radius_limit
            && self.radius > upper
        {
            self.radius = upper;
            self.inertial_radius_offset = 0.0;
        }
        self.target.y = self.target.y.max(self.lower_target_y_limit);
    }

    /// `rebuildAnglesAndRadius`: alpha, beta and radius from the position and target.
    pub fn rebuild_angles_and_radius(&mut self) {
        let offset = self.position.subtract(self.target);
        self.radius = offset.length();
        if self.radius == 0.0 {
            self.radius = 0.0001; // Just to avoid division by zero
        }
        let previous_alpha = self.alpha;
        self.alpha = compute_alpha(offset);
        self.beta = compute_beta(offset.y, self.radius);
        // Adjust alpha so that its numerical representation is the closest one to the old value.
        let turns = shagger_shared::js::js_round((previous_alpha - self.alpha) / (2.0 * PI));
        self.alpha += turns * 2.0 * PI;
        self.check_limits();
    }

    /// `setPosition`.
    pub fn set_position(&mut self, position: Vector3) {
        if self.position == position {
            return;
        }
        self.position = position;
        self.rebuild_angles_and_radius();
    }

    /// `setTarget(target)`: look at a point, keeping the camera where it
    /// stands (the angles and radius are rebuilt from its position).
    pub fn set_target(&mut self, target: Vector3) {
        if self.target == target {
            return;
        }
        self.target = target;
        self.rebuild_angles_and_radius();
    }

    /// Where the angles and radius put the camera (`_getViewMatrix`'s
    /// first half), and whether it is upside down.
    fn compute_position(&mut self) -> bool {
        let cosa = self.alpha.cos();
        let sina = self.alpha.sin();
        let cosb = self.beta.cos();
        let mut sinb = self.beta.sin();
        if sinb == 0.0 {
            sinb = 0.0001;
        }
        if self.radius == 0.0 {
            self.radius = 0.0001; // Just to avoid division by zero
        }
        let offset = Vector3::new(self.radius * cosa * sinb, self.radius * cosb, self.radius * sina * sinb);
        self.position = self.target.add(offset);
        self.allow_upside_down && sinb < 0.0
    }

    /// `getViewMatrix`: positions the camera and returns its left-handed
    /// view (`Matrix.LookAtLH`, row vectors as Babylon stores them; glam
    /// reads the same array as column vectors).
    pub fn view_matrix(&mut self) -> DMat4 {
        let upside_down = self.compute_position();
        let up = if upside_down {
            Vector3::new(0.0, -1.0, 0.0)
        } else {
            Vector3::new(0.0, 1.0, 0.0)
        };
        look_at_lh(self.position, self.target, up)
    }

    /// The renderer's camera for this view: Babylon checks the limits and
    /// takes the view each frame, and so does this.
    pub fn to_camera(&mut self) -> Camera {
        self.check_limits();
        self.view_matrix();
        let d = self.target.subtract(self.position).normalize();
        Camera {
            position: Vec3::new(self.position.x as f32, self.position.y as f32, self.position.z as f32),
            yaw: d.x.atan2(d.z) as f32,
            pitch: (-d.y).asin() as f32,
            roll: 0.0,
            fov_y: self.fov as f32,
            near: self.min_z as f32,
            far: self.max_z as f32,
        }
    }

    /// `scene.createPickingRay(x, y, Matrix.Identity(), camera)` for a view
    /// `width` by `height` render pixels: the ray's origin on the near plane
    /// and its unit direction.
    #[must_use]
    pub fn picking_ray(&self, x: f64, y: f64, width: f64, height: f64) -> (Vector3, Vector3) {
        let mut camera = self.clone();
        let view = camera.view_matrix();
        let aspect = width / height.max(1.0);
        let f = 1.0 / (self.fov * 0.5).tan();
        // Babylon's PerspectiveFovLH, depth 0..1.
        let projection = DMat4::from_cols(
            DVec4::new(f / aspect, 0.0, 0.0, 0.0),
            DVec4::new(0.0, f, 0.0, 0.0),
            DVec4::new(0.0, 0.0, self.max_z / (self.max_z - self.min_z), 1.0),
            DVec4::new(0.0, 0.0, -self.min_z * self.max_z / (self.max_z - self.min_z), 0.0),
        );
        let inverse = (projection * view).inverse();
        let ndc_x = 2.0 * x / width - 1.0;
        let ndc_y = -(2.0 * y / height - 1.0);
        let unproject = |z: f64| {
            let p = inverse * DVec4::new(ndc_x, ndc_y, z, 1.0);
            Vector3::new(p.x / p.w, p.y / p.w, p.z / p.w)
        };
        let near = unproject(0.0);
        let far = unproject(1.0);
        (near, far.subtract(near).normalize())
    }
}

/// `Ray.intersectsPlane` for the plane `normal · p + d = 0`: the distance
/// along the ray, or `None` when it runs parallel or the plane is behind.
#[must_use]
pub fn ray_intersects_plane(origin: Vector3, direction: Vector3, normal: Vector3, d: f64) -> Option<f64> {
    let result1 = Vector3::dot(normal, direction);
    if result1.abs() < 9.999_999_974_752_43e-7 {
        return None;
    }
    let result2 = Vector3::dot(normal, origin);
    let distance = (-d - result2) / result1;
    if distance < 0.0 {
        if distance < -9.999_999_974_752_43e-7 {
            return None;
        }
        return Some(0.0);
    }
    Some(distance)
}

/// `Matrix.LookAtLHToRef`.
#[must_use]
pub fn look_at_lh(eye: Vector3, target: Vector3, up: Vector3) -> DMat4 {
    let z_axis = target.subtract(eye).normalize();
    let mut x_axis = Vector3::cross(up, z_axis);
    let x_square_length = x_axis.length_squared();
    if x_square_length == 0.0 {
        x_axis.x = 1.0;
    } else {
        x_axis = x_axis.scale(1.0 / x_square_length.sqrt());
    }
    let y_axis = Vector3::cross(z_axis, x_axis).normalize();
    let ex = -Vector3::dot(x_axis, eye);
    let ey = -Vector3::dot(y_axis, eye);
    let ez = -Vector3::dot(z_axis, eye);
    DMat4::from_cols_array(&[
        x_axis.x, y_axis.x, z_axis.x, 0.0, x_axis.y, y_axis.y, z_axis.y, 0.0, x_axis.z, y_axis.z, z_axis.z, 0.0, ex,
        ey, ez, 1.0,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_put_the_camera_round_the_target() {
        // alpha -π/2 puts the camera on -Z looking +Z; beta π/2 is level.
        let mut c = ArcRotateCamera::new(-PI / 2.0, PI / 2.0, 100.0, Vector3::new(1.0, 2.0, 3.0));
        c.view_matrix();
        assert!((c.position.x - 1.0).abs() < 1e-9);
        assert!((c.position.y - 2.0).abs() < 1e-9);
        assert!((c.position.z - -97.0).abs() < 1e-9);
        let camera = c.to_camera();
        assert!(camera.yaw.abs() < 1e-6 && camera.pitch.abs() < 1e-6);
    }

    #[test]
    fn rebuild_reads_back_the_angles() {
        let mut c = ArcRotateCamera::new(0.7, 1.1, 250.0, Vector3::zero());
        c.view_matrix();
        let (alpha, beta, radius) = (c.alpha, c.beta, c.radius);
        c.rebuild_angles_and_radius();
        assert!((c.alpha - alpha).abs() < 1e-9);
        assert!((c.beta - beta).abs() < 1e-9);
        assert!((c.radius - radius).abs() < 1e-9);
    }

    #[test]
    fn picking_ray_through_the_middle_looks_at_the_target() {
        let mut c = ArcRotateCamera::new(-PI / 2.0, PI / 2.0, 100.0, Vector3::zero());
        c.view_matrix();
        let (origin, direction) = c.picking_ray(400.0, 300.0, 800.0, 600.0);
        assert!((direction.z - 1.0).abs() < 1e-9, "{direction:?}");
        let d = ray_intersects_plane(origin, direction, Vector3::new(0.0, 0.0, -1.0), 0.0).unwrap();
        let hit = origin.add(direction.scale(d));
        assert!(hit.x.abs() < 1e-6 && hit.y.abs() < 1e-6 && hit.z.abs() < 1e-6);
    }
}
