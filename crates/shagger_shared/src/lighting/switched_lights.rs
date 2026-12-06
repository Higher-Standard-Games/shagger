//! Port of SHAG `src/engine/lighting/SwitchedLights.ts`: lamps that come on
//! during play, over a map's baked light.
//!
//! A map's lamps are baked into its lightmaps, so a room lit later (a
//! generator started, a fuse thrown) cannot show it in the bake. Each
//! switched light is a live point light, dark until its key turns on; then it
//! warms up over `warm` seconds with a few stutters, like a filament catching
//! on a generator still finding its speed, and stays on. A key turning off
//! puts it out at once.
//!
//! What changed: the lamps are data, as in `flicker_lights`; hand
//! [`SwitchedLights::lights`] (the ones `enabled`) to the renderer. Nothing
//! happens until `build`, and a map with no switched lights costs nothing.

use crate::core::random::hash01;
use crate::js::{js_max, js_min};

/// `SwitchedLightSpec`. `origin` is in Babylon axes.
#[derive(Debug, Clone, PartialEq)]
pub struct SwitchedLightSpec {
    pub origin: [f64; 3],
    pub color: [f64; 3],
    pub radius: f64,
    /// Strength when fully on.
    pub intensity: f64,
    /// The key that turns it on (a story flag, a switch's name).
    pub key: String,
}

/// A lamp as it stands: its point light's `intensity` and whether it is
/// `enabled` (Babylon's `setEnabled`; a disabled light gives no light).
#[derive(Debug, Clone, PartialEq)]
pub struct SwitchedLight {
    pub spec: SwitchedLightSpec,
    pub intensity: f64,
    pub enabled: bool,
    /// 0 dark .. 1 fully warmed.
    level: f64,
    on: bool,
    seed: f64,
}

/// `SwitchedLights`.
#[derive(Debug, Clone, PartialEq)]
pub struct SwitchedLights {
    /// Seconds a lamp takes to come up.
    pub warm: f64,
    lights: Vec<SwitchedLight>,
    time: f64,
}

impl Default for SwitchedLights {
    fn default() -> Self {
        Self::new()
    }
}

impl SwitchedLights {
    #[must_use]
    pub fn new() -> Self {
        Self {
            warm: 1.6,
            lights: Vec::new(),
            time: 0.0,
        }
    }

    /// `build`: make the lights; `is_on` says which keys are on already (those
    /// start fully lit). Returns how many.
    pub fn build(&mut self, specs: &[SwitchedLightSpec], mut is_on: impl FnMut(&str) -> bool) -> usize {
        self.dispose();
        for (i, spec) in specs.iter().enumerate() {
            let on = is_on(&spec.key);
            self.lights.push(SwitchedLight {
                spec: spec.clone(),
                intensity: if on { spec.intensity } else { 0.0 },
                enabled: on,
                level: if on { 1.0 } else { 0.0 },
                on,
                seed: hash01(i as f64 * 3.17 + 0.25) * 50.0,
            });
        }
        self.lights.len()
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.lights.len()
    }

    /// The lamps as they stand.
    #[must_use]
    pub fn lights(&self) -> &[SwitchedLight] {
        &self.lights
    }

    /// `update`, each frame: `is_on` per key; lamps newly on start warming,
    /// lamps off go dark.
    pub fn update(&mut self, dt: f64, mut is_on: impl FnMut(&str) -> bool) {
        if self.lights.is_empty() {
            return;
        }
        self.time += dt;
        for live in &mut self.lights {
            let on = is_on(&live.spec.key);
            if on != live.on {
                live.on = on;
                if !on {
                    live.level = 0.0;
                }
                live.enabled = on;
            }
            if !on {
                continue;
            }
            if live.level < 1.0 {
                live.level = js_min(1.0, live.level + dt / js_max(0.01, self.warm));
            }
            live.intensity = live.spec.intensity * warm_curve(live.level, self.time, live.seed);
        }
    }

    /// `dispose`. The clock keeps running, as SHAG's does.
    pub fn dispose(&mut self) {
        self.lights.clear();
    }
}

/// `warmCurve`: brightness while warming, a slow rise with a few dips (the
/// load catching), then steady.
#[must_use]
pub fn warm_curve(level: f64, time: f64, seed: f64) -> f64 {
    if level >= 1.0 {
        return 1.0;
    }
    let rise = level * level * (3.0 - 2.0 * level);
    let step = (time / 0.07 + seed).floor();
    let dip = if hash01(step) < 0.35 * (1.0 - level) { 0.35 } else { 1.0 };
    rise * dip
}
