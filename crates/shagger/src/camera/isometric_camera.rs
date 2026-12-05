//! SHAG `src/engine/camera/IsometricCamera.ts`.
//!
//! A locked isometric camera rig over an [`ArcRotateCamera`]: a fixed pitch
//! and distance, the yaw at one of four corners (45 degrees off the map's
//! axes, the classic isometric view), turned a quarter at a time with a
//! short eased spin or swung by hand and let go to settle on a corner, a
//! "peek" that eases the camera back and up while it is held, and a soft
//! follow of a target point (the player's feet).
//!
//! The rig takes the camera over while it is active (`take`) and gives it
//! back as it found it (`release`), so a free orbit camera can share it.
//! Off by default: nothing happens until `take`.
//!
//! What changed: the rig does not keep the camera; each call that moves it
//! takes it, so the game owns one camera that several rigs can drive.

use std::f64::consts::PI;

use crate::babylon::cameras::arc_rotate_camera::ArcRotateCamera;
use crate::babylon::maths::math_vector::Vector3;
use shagger_shared::js::{js_round, js_sign};

/// `IsometricCameraSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsometricCameraSettings {
    /// Distance from the target (world units).
    pub distance: f64,
    /// Angle down from straight overhead, radians (ArcRotateCamera beta).
    /// 0.955 is true isometric (35.3 degrees above the ground).
    pub pitch: f64,
    /// Yaw of corner 0 (ArcRotateCamera alpha), radians. Each corner is a quarter turn on.
    pub yaw: f64,
    /// Seconds a quarter turn takes.
    pub turn_seconds: f64,
    /// Distance multiplier while peeking (1.25 = a quarter farther).
    pub peek_scale: f64,
    /// Seconds to ease into or out of a peek.
    pub peek_seconds: f64,
    /// How fast the view catches up with the target (1/s; higher is tighter).
    pub follow_rate: f64,
    /// Height above the target's feet the camera looks at (world units).
    pub look_height: f64,
    /// How fast the view's height catches up with the target's (1/s), so a
    /// walk up a slope or a terrace lifts the camera smoothly and a kerb does
    /// not jolt it. `None` follows height at `follow_rate`, like the ground.
    pub height_rate: Option<f64>,
}

impl Default for IsometricCameraSettings {
    fn default() -> Self {
        Self {
            distance: 1100.0,
            pitch: 0.955,
            yaw: (-3.0 * PI) / 4.0,
            turn_seconds: 0.32,
            peek_scale: 1.25,
            peek_seconds: 0.25,
            follow_rate: 10.0,
            look_height: 24.0,
            height_rate: None,
        }
    }
}

/// The rigs' ease, in and out.
pub(crate) fn ease_in_out(t: f64) -> f64 {
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Saved {
    alpha: f64,
    beta: f64,
    radius: f64,
    target: Vector3,
    limits: [Option<f64>; 4],
}

/// `IsometricCamera`.
#[derive(Debug, Clone, PartialEq)]
pub struct IsometricCamera {
    pub settings: IsometricCameraSettings,
    /// Whether the peek is held.
    pub peeking: bool,
    /// Which corner the view is at (0..3); fractional while turning.
    corner: f64,
    turn_from: f64,
    turn_to: f64,
    turn_time: f64,
    /// A hand swing under way (a drag), in corners off the corner the view is at.
    swing_offset: f64,
    swinging_now: bool,
    /// 0 not peeking .. 1 fully out.
    peek_amount: f64,
    saved: Option<Saved>,
    focus: Vector3,
    has_focus: bool,
}

impl IsometricCamera {
    #[must_use]
    pub fn new(settings: IsometricCameraSettings) -> Self {
        Self {
            settings,
            peeking: false,
            corner: 0.0,
            turn_from: 0.0,
            turn_to: 0.0,
            turn_time: 1.0,
            swing_offset: 0.0,
            swinging_now: false,
            peek_amount: 0.0,
            saved: None,
            focus: Vector3::zero(),
            has_focus: false,
        }
    }

    /// `active`.
    #[must_use]
    pub fn active(&self) -> bool {
        self.saved.is_some()
    }

    /// `facing`: the corner the view is at or turning to (0..3).
    #[must_use]
    pub fn facing(&self) -> i32 {
        (js_round(self.turn_to) as i32).rem_euclid(4)
    }

    /// `turning`: whether a turn is under way.
    #[must_use]
    pub fn turning(&self) -> bool {
        self.turn_time < 1.0
    }

    /// `take`: take the camera over, looking at `target` (feet).
    pub fn take(&mut self, c: &mut ArcRotateCamera, target: Vector3) {
        if self.saved.is_none() {
            self.saved = Some(Saved {
                alpha: c.alpha,
                beta: c.beta,
                radius: c.radius,
                target: c.target,
                limits: [
                    c.lower_beta_limit,
                    c.upper_beta_limit,
                    c.lower_radius_limit,
                    c.upper_radius_limit,
                ],
            });
        }
        // The rig sets the angles itself; the camera's own limits would clamp them
        c.lower_beta_limit = None;
        c.upper_beta_limit = None;
        c.lower_radius_limit = None;
        c.upper_radius_limit = None;
        c.inertial_alpha_offset = 0.0;
        c.inertial_beta_offset = 0.0;
        c.inertial_radius_offset = 0.0;
        c.inertial_panning_x = 0.0;
        c.inertial_panning_y = 0.0;
        self.focus = target;
        self.has_focus = true;
        self.turn_time = 1.0;
        self.peek_amount = if self.peeking { 1.0 } else { 0.0 };
        self.apply(c);
    }

    /// `release`: give the camera back as it was before `take`.
    pub fn release(&mut self, c: &mut ArcRotateCamera) {
        let Some(s) = self.saved.take() else { return };
        [
            c.lower_beta_limit,
            c.upper_beta_limit,
            c.lower_radius_limit,
            c.upper_radius_limit,
        ] = s.limits;
        c.alpha = s.alpha;
        c.beta = s.beta;
        c.radius = s.radius;
        c.target = s.target;
        self.has_focus = false;
    }

    /// `turn`: a quarter, +1 one way, -1 the other. Turns queue up while one is under way.
    pub fn turn(&mut self, direction: i32) {
        if self.swinging_now {
            return;
        }
        self.turn_from = self.corner;
        self.turn_to += f64::from(direction);
        self.turn_time = 0.0;
    }

    /// `swing`: swing the view by hand (a drag): `corners` more of a quarter
    /// turn (1 = a whole quarter). The view follows at once; `end_swing`
    /// settles it.
    pub fn swing(&mut self, corners: f64) {
        if !self.swinging_now {
            // A drag takes over from a turn under way, from where it has got to
            self.swing_offset = self.corner - self.turn_to;
            self.turn_from = self.turn_to;
            self.turn_time = 1.0;
            self.swinging_now = true;
        }
        self.swing_offset = (self.swing_offset + corners).clamp(-1.6, 1.6);
        self.corner = self.turn_to + self.swing_offset;
    }

    /// `endSwing`: let go of a swing: past `threshold` of a quarter it spins
    /// on to the next corner that way (or the nearest one, swung farther),
    /// else back. SHAG's default `threshold` is 0.12.
    pub fn end_swing(&mut self, threshold: f64) {
        if !self.swinging_now {
            return;
        }
        let offset = self.swing_offset;
        self.swinging_now = false;
        self.swing_offset = 0.0;
        let steps = if offset.abs() < threshold {
            0.0
        } else {
            js_sign(offset) * js_round(offset.abs()).max(1.0)
        };
        self.turn_from = self.turn_to + offset;
        self.turn_to += steps;
        self.turn_time = 0.0;
    }

    /// `swinging`: whether a hand swing is under way.
    #[must_use]
    pub fn swinging(&self) -> bool {
        self.swinging_now
    }

    /// `update`: each frame, ease the turn and the peek and follow `target` (feet).
    pub fn update(&mut self, c: &mut ArcRotateCamera, dt: f64, target: Option<Vector3>) {
        if self.saved.is_none() {
            return;
        }
        let s = self.settings;
        if self.swinging_now {
            self.corner = self.turn_to + self.swing_offset;
        } else if self.turn_time < 1.0 {
            self.turn_time = (self.turn_time + dt / s.turn_seconds.max(0.01)).min(1.0);
            self.corner = self.turn_from + (self.turn_to - self.turn_from) * ease_in_out(self.turn_time);
        } else {
            // Keep the numbers small after many turns
            let wrap = (self.turn_to / 4.0).floor() * 4.0;
            self.turn_to -= wrap;
            self.turn_from = self.turn_to;
            self.corner = self.turn_to;
        }
        let goal = if self.peeking { 1.0 } else { 0.0 };
        let rate = dt / s.peek_seconds.max(0.01);
        self.peek_amount = if goal > self.peek_amount {
            (self.peek_amount + rate).min(1.0)
        } else {
            (self.peek_amount - rate).max(0.0)
        };
        if let Some(target) = target {
            if !self.has_focus {
                self.focus = target;
            }
            let k = 1.0 - (-s.follow_rate * dt).exp();
            self.focus.x += (target.x - self.focus.x) * k;
            let ky = s.height_rate.map_or(k, |rate| 1.0 - (-rate * dt).exp());
            self.focus.y += (target.y - self.focus.y) * ky;
            self.focus.z += (target.z - self.focus.z) * k;
            self.has_focus = true;
        }
        self.apply(c);
    }

    /// `snap`: snap the view onto `target` at once (a teleport, a map start).
    pub fn snap(&mut self, c: &mut ArcRotateCamera, target: Vector3) {
        self.focus = target;
        self.has_focus = true;
        self.apply(c);
    }

    /// `distance`: the distance now, with the peek eased in.
    #[must_use]
    pub fn distance(&self) -> f64 {
        let s = self.settings;
        s.distance * (1.0 + (s.peek_scale - 1.0) * ease_in_out(self.peek_amount))
    }

    fn apply(&self, c: &mut ArcRotateCamera) {
        let s = self.settings;
        c.alpha = s.yaw + (self.corner * PI) / 2.0;
        c.beta = s.pitch;
        c.radius = self.distance();
        c.target = Vector3::new(self.focus.x, self.focus.y + s.look_height, self.focus.z);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> (IsometricCamera, ArcRotateCamera) {
        let camera = ArcRotateCamera::new(1.0, 1.0, 300.0, Vector3::zero());
        (IsometricCamera::new(IsometricCameraSettings::default()), camera)
    }

    #[test]
    fn quarter_turn_eases_onto_the_next_corner() {
        let (mut iso, mut c) = rig();
        iso.take(&mut c, Vector3::new(10.0, 0.0, 20.0));
        let start = c.alpha;
        iso.turn(1);
        assert!(iso.turning());
        for _ in 0..40 {
            iso.update(&mut c, 1.0 / 60.0, None);
        }
        assert!(!iso.turning());
        assert!((c.alpha - (start + PI / 2.0)).abs() < 1e-9);
        assert_eq!(iso.facing(), 1);
        assert_eq!(c.target, Vector3::new(10.0, 24.0, 20.0));
    }

    #[test]
    fn swing_past_the_threshold_settles_a_corner_on() {
        let (mut iso, mut c) = rig();
        iso.take(&mut c, Vector3::zero());
        iso.swing(-0.3);
        iso.end_swing(0.12);
        for _ in 0..40 {
            iso.update(&mut c, 1.0 / 60.0, None);
        }
        assert_eq!(iso.facing(), 3);
    }

    #[test]
    fn release_gives_the_camera_back() {
        let (mut iso, mut c) = rig();
        let before = c.clone();
        iso.take(&mut c, Vector3::new(5.0, 5.0, 5.0));
        iso.peeking = true;
        iso.update(&mut c, 0.5, Some(Vector3::new(50.0, 0.0, 0.0)));
        iso.release(&mut c);
        assert_eq!(c.alpha, before.alpha);
        assert_eq!(c.radius, before.radius);
        assert_eq!(c.target, before.target);
        assert_eq!(c.lower_beta_limit, before.lower_beta_limit);
        assert!(!iso.active());
    }
}
