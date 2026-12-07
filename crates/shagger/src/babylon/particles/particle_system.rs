// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.31.2, Copyright Babylon.js contributors, licensed
// under the Apache License 2.0 (see ../LICENSE):
// packages/dev/core/src/Particles/thinParticleSystem.ts (animate, _update,
// updateFunction, _createNewOnes, recycleParticle, start, stop),
// thinParticleSystem.function.ts (_CreateLifetimeData, _CreatePositionData,
// _CreateDirectionData, _CreateEmitPowerData, _CreateSizeData,
// _CreateAngleData, _CreateColorData, _CreateColorDeadData, _ProcessColor,
// _ProcessAngularSpeed, _ProcessDirection, _ProcessPosition,
// _ProcessGravity), EmitterTypes/boxParticleEmitter.ts and
// Maths/math.scalar.functions.ts (RandomRange).
//
// Changes: the CPU particle system with a box emitter and none of the
// optional parts (no gradients, noise, drag, limits, sub-emitters, local
// space, animation sheet, flow map or attractors), the emitter given as a
// world matrix, start without delay or pre-warm. `Math.random` is the
// caller's. The particles are kept in a Vec with Babylon's swap-with-last
// recycling, so their order is Babylon's. Drawing is the caller's.

//! Babylon's `ParticleSystem` on the CPU: emission, the particles' motion,
//! colour and turn.

use shagger_shared::js::to_int32;

use crate::babylon::maths::math_vector::{Matrix, Vector3, transform_coordinates, transform_normal};

/// `Color4`.
pub type Color4 = [f64; 4];

/// `RandomRange(min, max)` with the caller's `Math.random`.
pub fn random_range(random: &mut dyn FnMut() -> f64, min: f64, max: f64) -> f64 {
    #[allow(clippy::float_cmp)]
    if min == max {
        return min;
    }
    random() * (max - min) + min
}

/// `Particle`, the fields this system uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle {
    pub position: Vector3,
    pub direction: Vector3,
    pub color: Color4,
    pub color_step: Color4,
    pub life_time: f64,
    pub age: f64,
    pub size: f64,
    pub scale: [f64; 2],
    pub angle: f64,
    pub angular_speed: f64,
}

impl Default for Particle {
    fn default() -> Self {
        Self {
            position: Vector3::zero(),
            direction: Vector3::zero(),
            color: [0.0; 4],
            color_step: [0.0; 4],
            life_time: 1.0,
            age: 0.0,
            size: 0.0,
            scale: [1.0, 1.0],
            angle: 0.0,
            angular_speed: 0.0,
        }
    }
}

/// `ParticleSystem`'s settings (Babylon's defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticleSettings {
    pub emit_rate: f64,
    pub min_life_time: f64,
    pub max_life_time: f64,
    pub min_size: f64,
    pub max_size: f64,
    pub min_scale_x: f64,
    pub max_scale_x: f64,
    pub min_scale_y: f64,
    pub max_scale_y: f64,
    pub min_angular_speed: f64,
    pub max_angular_speed: f64,
    pub min_initial_rotation: f64,
    pub max_initial_rotation: f64,
    pub min_emit_power: f64,
    pub max_emit_power: f64,
    pub update_speed: f64,
    pub gravity: Vector3,
    /// The box emitter's directions and box.
    pub direction1: Vector3,
    pub direction2: Vector3,
    pub min_emit_box: Vector3,
    pub max_emit_box: Vector3,
    pub color1: Color4,
    pub color2: Color4,
    pub color_dead: Color4,
}

impl Default for ParticleSettings {
    fn default() -> Self {
        Self {
            emit_rate: 10.0,
            min_life_time: 1.0,
            max_life_time: 1.0,
            min_size: 1.0,
            max_size: 1.0,
            min_scale_x: 1.0,
            max_scale_x: 1.0,
            min_scale_y: 1.0,
            max_scale_y: 1.0,
            min_angular_speed: 0.0,
            max_angular_speed: 0.0,
            min_initial_rotation: 0.0,
            max_initial_rotation: 0.0,
            min_emit_power: 1.0,
            max_emit_power: 1.0,
            update_speed: 0.01,
            gravity: Vector3::zero(),
            direction1: Vector3::new(0.0, 1.0, 0.0),
            direction2: Vector3::new(0.0, 1.0, 0.0),
            min_emit_box: Vector3::new(-0.5, -0.5, -0.5),
            max_emit_box: Vector3::new(0.5, 0.5, 0.5),
            color1: [1.0, 1.0, 1.0, 1.0],
            color2: [1.0, 1.0, 1.0, 1.0],
            color_dead: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// `ParticleSystem`.
#[derive(Debug, Clone)]
pub struct ParticleSystem {
    pub name: String,
    pub settings: ParticleSettings,
    /// `capacity` (a number, as in JavaScript: NaN never fills).
    capacity: f64,
    particles: Vec<Particle>,
    started: bool,
    stopped: bool,
    actual_frame: f64,
    new_parts_excess: f64,
    alive: bool,
}

impl ParticleSystem {
    /// `new ParticleSystem(name, capacity, scene)`.
    #[must_use]
    pub fn new(name: &str, capacity: f64) -> Self {
        Self {
            name: name.to_owned(),
            settings: ParticleSettings::default(),
            capacity,
            particles: Vec::new(),
            started: false,
            stopped: false,
            actual_frame: 0.0,
            new_parts_excess: 0.0,
            alive: false,
        }
    }

    /// The live particles, in Babylon's order.
    #[must_use]
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// `isStarted()`.
    #[must_use]
    pub fn is_started(&self) -> bool {
        self.started
    }

    /// `isStopped()`... Babylon's `_stopped`.
    #[must_use]
    pub fn is_stopping(&self) -> bool {
        self.stopped
    }

    /// `start()`, without delay or pre-warm.
    pub fn start(&mut self) {
        self.started = true;
        self.stopped = false;
        self.actual_frame = 0.0;
    }

    /// `stop()`: no new particles; the live ones run out.
    pub fn stop(&mut self) {
        self.stopped = true;
    }

    /// `animate()`, once a frame: `animation_ratio` is the scene's
    /// (`getAnimationRatio()`, 1 at 60 frames a second), `emitter` the
    /// emitter's world matrix, `random` `Math.random`.
    #[allow(clippy::cast_precision_loss)]
    pub fn animate(&mut self, animation_ratio: f64, emitter: &Matrix, random: &mut dyn FnMut() -> f64) {
        if !self.started {
            return;
        }
        let ratio = if animation_ratio == 0.0 || animation_ratio.is_nan() {
            1.0
        } else {
            animation_ratio
        };
        let scaled = self.settings.update_speed * ratio;
        let rate = self.settings.emit_rate;
        let mut new_particles = f64::from(to_int32(rate * scaled));
        self.new_parts_excess += rate * scaled - new_particles;
        if self.new_parts_excess > 1.0 {
            let whole = f64::from(to_int32(self.new_parts_excess));
            new_particles += whole;
            self.new_parts_excess -= whole;
        }
        self.alive = false;
        if self.stopped {
            new_particles = 0.0;
        } else {
            self.actual_frame += scaled;
        }
        self.update(new_particles, scaled, emitter, random);
        if self.stopped && !self.alive {
            self.started = false;
        }
    }

    fn update(&mut self, new_particles: f64, scaled: f64, emitter: &Matrix, random: &mut dyn FnMut() -> f64) {
        self.alive = !self.particles.is_empty();
        let gravity = self.settings.gravity;
        let mut index = 0;
        while index < self.particles.len() {
            let p = &mut self.particles[index];
            let mut temp = scaled;
            let previous = p.age;
            p.age += temp;
            if p.age > p.life_time {
                let diff = p.age - previous;
                let old_diff = p.life_time - previous;
                temp = (old_diff * temp) / diff;
                p.age = p.life_time;
            }
            // Colour
            for i in 0..4 {
                p.color[i] += p.color_step[i] * scaled;
            }
            if p.color[3] < 0.0 {
                p.color[3] = 0.0;
            }
            // Angular speed
            p.angle += p.angular_speed * scaled;
            // Direction and position
            p.position = p.position.add(p.direction.scale(temp));
            // Gravity
            p.direction = p.direction.add(gravity.scale(temp));
            if p.age >= p.life_time {
                self.particles.swap_remove(index);
                continue;
            }
            index += 1;
        }
        let mut made = 0.0;
        while made < new_particles {
            if self.particles.len() as f64 == self.capacity {
                break;
            }
            let p = self.create(emitter, random);
            self.particles.push(p);
            made += 1.0;
        }
    }

    fn create(&self, emitter: &Matrix, random: &mut dyn FnMut() -> f64) -> Particle {
        let s = &self.settings;
        let mut p = Particle {
            life_time: random_range(random, s.min_life_time, s.max_life_time),
            ..Particle::default()
        };
        let emit_power = random_range(random, s.min_emit_power, s.max_emit_power);
        let x = random_range(random, s.min_emit_box.x, s.max_emit_box.x);
        let y = random_range(random, s.min_emit_box.y, s.max_emit_box.y);
        let z = random_range(random, s.min_emit_box.z, s.max_emit_box.z);
        p.position = transform_coordinates(Vector3::new(x, y, z), emitter);
        let x = random_range(random, s.direction1.x, s.direction2.x);
        let y = random_range(random, s.direction1.y, s.direction2.y);
        let z = random_range(random, s.direction1.z, s.direction2.z);
        p.direction = transform_normal(Vector3::new(x, y, z), emitter);
        #[allow(clippy::float_cmp)]
        if emit_power == 0.0 {
            p.direction = Vector3::zero();
        } else {
            p.direction = p.direction.scale(emit_power);
        }
        // The inherited velocity offset (zero)
        p.direction = p.direction.add(Vector3::zero());
        p.size = random_range(random, s.min_size, s.max_size);
        p.scale = [
            random_range(random, s.min_scale_x, s.max_scale_x),
            random_range(random, s.min_scale_y, s.max_scale_y),
        ];
        p.angular_speed = random_range(random, s.min_angular_speed, s.max_angular_speed);
        p.angle = random_range(random, s.min_initial_rotation, s.max_initial_rotation);
        let step = random_range(random, 0.0, 1.0);
        p.color = std::array::from_fn(|i| s.color1[i] + (s.color2[i] - s.color1[i]) * step);
        let inverse = 1.0 / p.life_time;
        p.color_step = std::array::from_fn(|i| (s.color_dead[i] - p.color[i]) * inverse);
        p
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.particles.clear();
        self.started = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babylon::maths::math_vector::from_values;

    #[test]
    fn particles_are_born_move_and_die() {
        let mut system = ParticleSystem::new("test", 5.0);
        system.settings.emit_rate = 1000.0;
        system.settings.gravity = Vector3::new(0.0, -1.0, 0.0);
        system.start();
        let identity = from_values([
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let mut random = || 0.5;
        system.animate(1.0, &identity, &mut random);
        assert_eq!(system.particles().len(), 5);
        system.animate(1.0, &identity, &mut random);
        let p = system.particles()[0];
        assert_eq!(p.age, 0.01);
        assert_eq!(p.position.y, 0.01);
        assert_eq!(p.direction.y, 0.99);
        system.stop();
        for _ in 0..200 {
            system.animate(1.0, &identity, &mut random);
        }
        assert!(system.particles().is_empty());
        assert!(!system.is_started());
    }
}
