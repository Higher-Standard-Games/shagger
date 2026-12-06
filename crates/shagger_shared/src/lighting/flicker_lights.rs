//! Port of SHAG `src/engine/lighting/FlickerLights.ts`: flickering lamps on
//! top of baked light.
//!
//! A map's lamps are baked into its lightmaps, which cannot change. Each
//! flicker light is a live point light at a lamp, whose strength swings round
//! zero: positive brightens the lamp's pool of light, negative dims it, so the
//! baked light seems to waver. Dips are kept shallow: subtracting more light
//! than the lamp baked into a surface shifts its hue. The swing is a little
//! smooth noise (two incommensurate sines and a hashed step every 80 ms),
//! different per lamp; `amount` per lamp sets how hard it gutters.
//!
//! What changed: SHAG makes Babylon point lights in its dynamic light
//! cluster and steps them from a scene observer. Here the lamps are data:
//! call [`FlickerLights::update`] once a frame with the frame time, and hand
//! [`FlickerLights::lights`] to the renderer (the engine's
//! `lighting::flicker_lights` makes them dynamic lights). Nothing happens
//! until `build`.

use crate::core::random::hash01;
use crate::js::{js_max, js_min, js_sin};

/// `FlickerLightSpec`. `origin` is in Babylon axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlickerLightSpec {
    pub origin: [f64; 3],
    pub color: [f64; 3],
    pub radius: f64,
    /// 0 = steady, 1 = guttering.
    pub amount: f64,
}

/// A lamp as it stands this frame: its point light's `intensity` (which can
/// be negative) over the spec's colour and range, specular black.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlickerLight {
    pub spec: FlickerLightSpec,
    pub intensity: f64,
    amount: f64,
    seed: f64,
}

/// `FlickerLights`.
#[derive(Debug, Clone, PartialEq)]
pub struct FlickerLights {
    /// Overall strength of the flicker (0 = off).
    pub strength: f64,
    /// Swings a second.
    pub speed: f64,
    lights: Vec<FlickerLight>,
    time: f64,
}

impl Default for FlickerLights {
    fn default() -> Self {
        Self::new()
    }
}

impl FlickerLights {
    #[must_use]
    pub fn new() -> Self {
        Self {
            strength: 1.0,
            speed: 1.0,
            lights: Vec::new(),
            time: 0.0,
        }
    }

    /// `build`: one lamp per spec, dark until the first update. Returns how many.
    pub fn build(&mut self, specs: &[FlickerLightSpec]) -> usize {
        self.dispose();
        for (i, spec) in specs.iter().enumerate() {
            self.lights.push(FlickerLight {
                spec: *spec,
                intensity: 0.0,
                amount: js_max(0.0, js_min(1.0, spec.amount)),
                seed: hash01(i as f64 * 7.31 + 0.5) * 100.0,
            });
        }
        self.lights.len()
    }

    /// The observer SHAG runs before each frame: `delta_ms` is the engine's
    /// `getDeltaTime()` (milliseconds).
    pub fn update(&mut self, delta_ms: f64) {
        if self.lights.is_empty() {
            return;
        }
        self.time += (delta_ms / 1000.0) * self.speed;
        for live in &mut self.lights {
            live.intensity = self.strength * live.amount * flicker(self.time, live.seed);
        }
    }

    /// The lamps as they stand.
    #[must_use]
    pub fn lights(&self) -> &[FlickerLight] {
        &self.lights
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.lights.len()
    }

    /// `dispose`: no lamps. The clock keeps running, as SHAG's does.
    pub fn dispose(&mut self) {
        self.lights.clear();
    }
}

/// `flicker`: smooth noise in about -1..1.
#[must_use]
pub fn flicker(t: f64, seed: f64) -> f64 {
    let slow = js_sin(t * 2.3 + seed) * 0.45 + js_sin(t * 5.7 + seed * 1.7) * 0.3;
    // A hashed step every 80 ms, blended, for the sudden dips of a flame
    let step = t / 0.08 + seed;
    let i = step.floor();
    let f = step - i;
    let jitter = hash01(i) + (hash01(i + 1.0) - hash01(i)) * f * f * (3.0 - 2.0 * f);
    slow + (jitter - 0.5) * 0.7
}
