//! SHAG `src/engine/camera/SideViewCamera.ts`.
//!
//! A side-view camera for cutaway interiors and side-scrolling arenas: it
//! drives an [`ArcRotateCamera`] to look straight along the depth axis
//! (Babylon +Z, Quake +Y), tilted down a little so floors show, and follows a
//! point (the player) smoothly. The view is kept inside the arena's bounds
//! where it can be, and the wheel zooms between two distances. A "peek"
//! eases the camera back while it is held (off unless `peek_scale` is above
//! 1).
//!
//! It takes the camera over without replacing it, so passes bound to that
//! camera keep working. Nothing happens until `update` is called each frame;
//! `release` hands the camera back as it was.
//!
//! What changed: the rig does not keep the camera; each call that moves it
//! takes it. `update` takes the view's aspect and `pick` the view's size in
//! render pixels, which SHAG reads from the engine.

use std::f64::consts::PI;

use super::isometric_camera::ease_in_out;
use crate::babylon::cameras::arc_rotate_camera::{ArcRotateCamera, ray_intersects_plane};
use crate::babylon::maths::math_vector::Vector3;

/// `SideViewOptions`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SideViewOptions {
    /// Downward tilt, radians (0 is level).
    pub pitch: f64,
    /// Nearest distance from the followed point.
    pub near: f64,
    /// Farthest distance from the followed point.
    pub far: f64,
    /// How quickly the view catches up with the point, per second.
    pub follow: f64,
    /// Distances are measured with this vertical field of view (radians):
    /// with another lens the camera moves so the framing stays the same.
    /// `None` takes distances as they are.
    pub lens: Option<f64>,
    /// Distance multiplier while peeking (1.25 = a quarter farther; 1 = no peek).
    pub peek_scale: f64,
    /// Seconds to ease into or out of a peek.
    pub peek_seconds: f64,
}

impl Default for SideViewOptions {
    fn default() -> Self {
        Self {
            pitch: 0.12,
            near: 260.0,
            far: 1200.0,
            follow: 5.0,
            lens: None,
            peek_scale: 1.0,
            peek_seconds: 0.25,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Saved {
    alpha: f64,
    beta: f64,
    radius: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    near: Option<f64>,
    far: Option<f64>,
}

/// `SideViewCamera`.
#[derive(Debug, Clone, PartialEq)]
pub struct SideViewCamera {
    pub options: SideViewOptions,
    /// Distance from the followed point.
    pub distance: f64,
    /// Whether the peek is held.
    pub peeking: bool,
    /// 0 not peeking .. 1 fully out.
    peek_amount: f64,
    /// The camera's distance without the peek, easing towards `distance`.
    base: f64,
    goal: Vector3,
    min: Vector3,
    max: Vector3,
    saved: Option<Saved>,
}

impl SideViewCamera {
    #[must_use]
    pub fn new(options: SideViewOptions) -> Self {
        Self {
            options,
            distance: (options.near + options.far) / 2.0,
            peeking: false,
            peek_amount: 0.0,
            base: 0.0,
            goal: Vector3::zero(),
            min: Vector3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0),
            max: Vector3::new(f64::INFINITY, f64::INFINITY, 0.0),
            saved: None,
        }
    }

    /// `start`: take the camera over, looking along the depth axis at `point`, at once.
    pub fn start(&mut self, c: &mut ArcRotateCamera, point: Vector3) {
        self.saved = Some(Saved {
            alpha: c.alpha,
            beta: c.beta,
            radius: c.radius,
            lower: c.lower_beta_limit,
            upper: c.upper_beta_limit,
            near: c.lower_radius_limit,
            far: c.upper_radius_limit,
        });
        c.lower_beta_limit = None;
        c.upper_beta_limit = None;
        c.lower_radius_limit = None;
        c.upper_radius_limit = None;
        self.peek_amount = if self.peeking { 1.0 } else { 0.0 };
        self.base = self.radius(c);
        c.radius = self.base * self.peek_factor();
        self.goal = point;
        c.set_target(point);
        self.apply(c);
    }

    /// `release`: give the camera back as it was before `start`.
    pub fn release(&mut self, c: &mut ArcRotateCamera) {
        let Some(saved) = self.saved.take() else { return };
        c.lower_beta_limit = saved.lower;
        c.upper_beta_limit = saved.upper;
        c.lower_radius_limit = saved.near;
        c.upper_radius_limit = saved.far;
        c.alpha = saved.alpha;
        c.beta = saved.beta;
        c.radius = saved.radius;
    }

    /// `setBounds`: the area the view should stay over (Babylon x and y; z is ignored).
    pub fn set_bounds(&mut self, min: Vector3, max: Vector3) {
        self.min = Vector3::new(min.x.min(max.x), min.y.min(max.y), 0.0);
        self.max = Vector3::new(min.x.max(max.x), min.y.max(max.y), 0.0);
    }

    /// `follow`.
    pub fn follow(&mut self, point: Vector3) {
        self.goal = point;
    }

    /// `zoom`: by wheel steps (positive is out).
    pub fn zoom(&mut self, steps: f64) {
        let SideViewOptions { near, far, .. } = self.options;
        self.distance = (self.distance * 1.1_f64.powf(steps)).clamp(near, far);
    }

    /// `update`, for a view `aspect` wide (render width over height).
    pub fn update(&mut self, c: &mut ArcRotateCamera, dt: f64, aspect: f64) {
        let k = 1.0 - (-self.options.follow * dt.min(0.1)).exp();
        let goal = if self.peeking { 1.0 } else { 0.0 };
        let rate = dt.min(0.1) / self.options.peek_seconds.max(0.01);
        self.peek_amount = if goal > self.peek_amount {
            (self.peek_amount + rate).min(1.0)
        } else {
            (self.peek_amount - rate).max(0.0)
        };
        self.base += (self.radius(c) - self.base) * k;
        let radius = self.base * self.peek_factor();
        let mut target = c.target;
        target.x += (self.goal.x - target.x) * k;
        target.y += (self.goal.y - target.y) * k;
        target.z = self.goal.z;
        // Keep the view inside the bounds where it is wide enough to
        let half_h = radius * (c.fov / 2.0).tan();
        let half_w = half_h * aspect;
        let clamp = |v: f64, lo: f64, hi: f64, half: f64| {
            if hi - lo <= half * 2.0 {
                (lo + hi) / 2.0
            } else {
                (lo + half).max((hi - half).min(v))
            }
        };
        if self.min.x.is_finite() {
            target.x = clamp(target.x, self.min.x, self.max.x, half_w);
        }
        if self.min.y.is_finite() {
            target.y = clamp(target.y, self.min.y, self.max.y, half_h);
        }
        c.target = target;
        c.radius = radius;
        self.apply(c);
    }

    fn peek_factor(&self) -> f64 {
        1.0 + (self.options.peek_scale.max(1.0) - 1.0) * ease_in_out(self.peek_amount)
    }

    /// The camera's distance for `distance` with the lens it has now.
    fn radius(&self, c: &ArcRotateCamera) -> f64 {
        match self.options.lens {
            Some(lens) if lens != 0.0 => (self.distance * (lens / 2.0).tan()) / (c.fov / 2.0).tan().max(1e-3),
            _ => self.distance,
        }
    }

    /// `pick`: where a screen point (render pixels in a view `width` by
    /// `height`) meets the plane at Babylon depth `z`, or `None`.
    #[must_use]
    pub fn pick(c: &ArcRotateCamera, x: f64, y: f64, width: f64, height: f64, z: f64) -> Option<Vector3> {
        let (origin, direction) = c.picking_ray(x, y, width, height);
        // `Plane.FromPositionAndNormal((0, 0, z), (0, 0, -1))`: d = -(normal · point) = z.
        let distance = ray_intersects_plane(origin, direction, Vector3::new(0.0, 0.0, -1.0), z)?;
        Some(origin.add(direction.scale(distance)))
    }

    fn apply(&self, c: &mut ArcRotateCamera) {
        // Babylon's ArcRotate: alpha -PI/2 puts the camera on -Z looking +Z
        c.alpha = -PI / 2.0;
        c.beta = PI / 2.0 - self.options.pitch;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_point_inside_the_bounds() {
        let mut c = ArcRotateCamera::new(0.3, 0.8, 500.0, Vector3::zero());
        let mut side = SideViewCamera::new(SideViewOptions::default());
        side.set_bounds(Vector3::new(-1000.0, 0.0, 0.0), Vector3::new(1000.0, 600.0, 0.0));
        side.start(&mut c, Vector3::new(0.0, 100.0, 64.0));
        assert_eq!(c.alpha, -PI / 2.0);
        side.follow(Vector3::new(5000.0, 100.0, 64.0));
        for _ in 0..600 {
            side.update(&mut c, 1.0 / 60.0, 16.0 / 9.0);
        }
        // Held off the right edge by half the view's width.
        let half_w = c.radius * (c.fov / 2.0).tan() * 16.0 / 9.0;
        assert!((c.target.x - (1000.0 - half_w)).abs() < 1e-6, "{}", c.target.x);
        assert_eq!(c.target.z, 64.0);
        side.release(&mut c);
        assert_eq!(c.lower_beta_limit, Some(0.01));
    }

    #[test]
    fn pick_meets_the_depth_plane() {
        let mut c = ArcRotateCamera::new(-PI / 2.0, PI / 2.0, 400.0, Vector3::new(0.0, 0.0, 0.0));
        c.view_matrix();
        let hit = SideViewCamera::pick(&c, 640.0, 360.0, 1280.0, 720.0, 0.0).unwrap();
        assert!(hit.x.abs() < 1e-6 && hit.y.abs() < 1e-6 && hit.z.abs() < 1e-6);
    }
}
