//! SHAG `src/engine/movement/ArcadeCar.ts`.
//!
//! An arcade car on the ground plane: throttle, brake and steering in, a
//! speed and a heading out. Pure numbers (Babylon axes, heading in radians
//! clockwise from +z, so forward is (sin h, cos h)); the game moves the body
//! by the returned move through its own collision and calls `hit` when it
//! ran into something. Turning needs speed, reverse steers the other way,
//! and the handbrake swings the tail round.
//!
//! Off until a game makes one.

use crate::js::{js_cos, js_max, js_min, js_sign, js_sin};

/// `ArcadeCarSpec`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcadeCarSpec {
    /// Top speed forward (units a second).
    pub max_speed: f64,
    /// Top speed backward (units a second).
    pub max_reverse: f64,
    /// Speeding up on the throttle (units a second squared).
    pub accel: f64,
    /// Braking on the brake (units a second squared).
    pub brake: f64,
    /// Rolling to a stop with no pedal (units a second squared).
    pub roll: f64,
    /// Most heading change a second at a good speed (radians).
    pub turn: f64,
    /// Speed at which steering is at half its strength (units a second).
    pub turn_half: f64,
}

/// `DEFAULT_CAR`.
pub const DEFAULT_CAR: ArcadeCarSpec = ArcadeCarSpec {
    max_speed: 420.0,
    max_reverse: 140.0,
    accel: 240.0,
    brake: 700.0,
    roll: 120.0,
    turn: 2.1,
    turn_half: 70.0,
};

impl Default for ArcadeCarSpec {
    fn default() -> Self {
        DEFAULT_CAR
    }
}

/// `CarInput`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CarInput {
    /// -1 (back, or brake while going forward) to 1 (forward).
    pub throttle: f64,
    /// -1 (left) to 1 (right).
    pub steer: f64,
    pub handbrake: bool,
}

/// `ArcadeCar`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ArcadeCar {
    pub spec: ArcadeCarSpec,
    pub heading: f64,
    pub speed: f64,
    /// No power: the throttle does nothing (out of fuel).
    pub dead: bool,
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    js_max(lo, js_min(hi, v))
}

impl ArcadeCar {
    #[must_use]
    pub fn new(spec: ArcadeCarSpec) -> Self {
        Self {
            spec,
            heading: 0.0,
            speed: 0.0,
            dead: false,
        }
    }

    /// `forward`: forward unit vector on the ground (x, z).
    #[must_use]
    pub fn forward(&self) -> [f64; 2] {
        [js_sin(self.heading), js_cos(self.heading)]
    }

    /// `step`: one step; returns the move (x, z) the body should make this step.
    pub fn step(&mut self, dt: f64, input: CarInput) -> [f64; 2] {
        let s = self.spec;
        let v = self.speed;
        // Out of fuel it only rolls and brakes
        let wanted = clamp(input.throttle, -1.0, 1.0);
        let throttle = if self.dead {
            if js_sign(wanted) == -js_sign(v) { wanted } else { 0.0 }
        } else {
            wanted
        };
        if throttle > 0.0 {
            if v < 0.0 {
                self.speed = js_min(0.0, v + s.brake * dt * throttle);
            } else {
                self.speed = js_min(
                    s.max_speed,
                    v + s.accel * throttle * dt * (1.0 - (0.5 * v) / s.max_speed),
                );
            }
        } else if throttle < 0.0 {
            if v > 0.0 {
                self.speed = js_max(0.0, v + s.brake * dt * throttle);
            } else {
                self.speed = js_max(-s.max_reverse, v + s.accel * 0.6 * throttle * dt);
            }
        } else {
            let r = s.roll * dt;
            self.speed = if v.abs() <= r { 0.0 } else { v - js_sign(v) * r };
        }
        if input.handbrake {
            let r = s.brake * 0.6 * dt;
            self.speed = if self.speed.abs() <= r {
                0.0
            } else {
                self.speed - js_sign(self.speed) * r
            };
        }
        let a = self.speed.abs();
        let grip = a / (a + s.turn_half);
        let swing = if input.handbrake { 1.6 } else { 1.0 };
        // `Math.sign(this.speed || 1)`: 0 and NaN steer as forward.
        let direction = if self.speed == 0.0 || self.speed.is_nan() {
            1.0
        } else {
            js_sign(self.speed)
        };
        self.heading += clamp(input.steer, -1.0, 1.0) * s.turn * grip * swing * direction * dt;
        let [fx, fz] = self.forward();
        [fx * self.speed * dt, fz * self.speed * dt]
    }

    /// `hit`: ran into something: bounce back a little and lose most of the
    /// speed. Returns the speed it hit at. SHAG's default `bounce` is 0.25.
    pub fn hit(&mut self, bounce: f64) -> f64 {
        let was = self.speed;
        self.speed = -was * bounce;
        was.abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_speeds_up_and_rolls_to_a_stop() {
        let mut car = ArcadeCar::new(DEFAULT_CAR);
        for _ in 0..60 {
            car.step(
                1.0 / 60.0,
                CarInput {
                    throttle: 1.0,
                    ..CarInput::default()
                },
            );
        }
        assert!(car.speed > 100.0);
        for _ in 0..600 {
            car.step(1.0 / 60.0, CarInput::default());
        }
        assert_eq!(car.speed, 0.0);
    }

    #[test]
    fn out_of_fuel_only_brakes() {
        let mut car = ArcadeCar::new(DEFAULT_CAR);
        car.dead = true;
        car.step(
            0.1,
            CarInput {
                throttle: 1.0,
                ..CarInput::default()
            },
        );
        assert_eq!(car.speed, 0.0);
    }
}
