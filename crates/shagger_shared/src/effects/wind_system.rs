//! SHAG `src/engine/effects/WindSystem.ts`: the wind, a state other effects
//! read (rain and snow drift, debris, sway): a base strength with gusts that
//! ramp up quickly and die away slowly, and a direction that wanders a
//! little round its angle.
//!
//! What changed:
//! - No singleton: a game owns its `WindSystem` (`getInstance`,
//!   `hasInstance` and the scene go).
//! - No scene observer: the game calls [`WindSystem::before_render`] once a
//!   frame with the frame's milliseconds (`engine.getDeltaTime()`); it runs
//!   `update` while the wind is started.
//! - `Math.random` is the random source given to [`WindSystem::new`].
//! - Listeners are boxed closures; `add_listener` returns the id
//!   `remove_listener` takes. `devLog` lines are left out.
//! - A partial settings object is a [`WindSettingsPatch`].

use crate::js::{js_cos, js_max, js_min, js_sin};
use crate::server::simulation::types::Vec3;

/// `WindState`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindState {
    /// Normalized wind direction (XZ plane).
    pub direction: Vec3,
    /// Current wind strength (0-1).
    pub strength: f64,
    /// Base strength before gusts.
    pub base_strength: f64,
    /// Additional gust strength (0-1).
    pub gust_strength: f64,
    /// Wind angle in radians (0 = +Z, PI/2 = +X).
    pub angle: f64,
}

/// `WindSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindSettings {
    /// Base wind strength (0-1).
    pub base_strength: f64,
    /// How often gusts occur (0-1, higher = more frequent).
    pub gust_frequency: f64,
    /// How strong gusts are (0-1).
    pub gust_intensity: f64,
    /// How much direction varies (0-1).
    pub variability: f64,
    /// Base wind angle in radians.
    pub angle: f64,
}

/// `DEFAULT_WIND_SETTINGS`.
pub const DEFAULT_WIND_SETTINGS: WindSettings = WindSettings {
    base_strength: 0.3,
    gust_frequency: 0.3,
    gust_intensity: 0.5,
    variability: 0.1,
    angle: std::f64::consts::PI * 0.25,
};

impl Default for WindSettings {
    fn default() -> Self {
        DEFAULT_WIND_SETTINGS
    }
}

/// `Partial<WindSettings>`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WindSettingsPatch {
    pub base_strength: Option<f64>,
    pub gust_frequency: Option<f64>,
    pub gust_intensity: Option<f64>,
    pub variability: Option<f64>,
    pub angle: Option<f64>,
}

impl WindSettings {
    /// `{ ...this, ...patch }`.
    #[must_use]
    pub fn merged(self, patch: &WindSettingsPatch) -> Self {
        Self {
            base_strength: patch.base_strength.unwrap_or(self.base_strength),
            gust_frequency: patch.gust_frequency.unwrap_or(self.gust_frequency),
            gust_intensity: patch.gust_intensity.unwrap_or(self.gust_intensity),
            variability: patch.variability.unwrap_or(self.variability),
            angle: patch.angle.unwrap_or(self.angle),
        }
    }
}

/// `WindListener`.
pub type WindListener = Box<dyn FnMut(&WindState)>;

/// `WindSystem`.
pub struct WindSystem {
    settings: WindSettings,
    state: WindState,
    is_active: bool,
    listeners: Vec<(u64, WindListener)>,
    next_listener: u64,
    current_gust: f64,
    target_gust: f64,
    gust_lerp_speed: f64,
    angle_offset: f64,
    target_angle_offset: f64,
    random: Box<dyn FnMut() -> f64>,
}

impl std::fmt::Debug for WindSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindSystem")
            .field("settings", &self.settings)
            .field("state", &self.state)
            .field("is_active", &self.is_active)
            .finish_non_exhaustive()
    }
}

impl WindSystem {
    /// A still wind (`new WindSystem(scene)`); `random` is `Math.random`.
    #[must_use]
    pub fn new(random: impl FnMut() -> f64 + 'static) -> Self {
        let settings = DEFAULT_WIND_SETTINGS;
        let mut wind = Self {
            settings,
            state: WindState {
                direction: Vec3::zero(),
                strength: 0.0,
                base_strength: 0.0,
                gust_strength: 0.0,
                angle: 0.0,
            },
            is_active: false,
            listeners: Vec::new(),
            next_listener: 0,
            current_gust: 0.0,
            target_gust: 0.0,
            gust_lerp_speed: 2.0,
            angle_offset: 0.0,
            target_angle_offset: 0.0,
            random: Box::new(random),
        };
        wind.state = wind.create_initial_state();
        wind
    }

    fn create_initial_state(&self) -> WindState {
        let angle = self.settings.angle;
        WindState {
            direction: Vec3::new(js_sin(angle), 0.0, js_cos(angle)),
            strength: 0.0,
            base_strength: self.settings.base_strength,
            gust_strength: 0.0,
            angle,
        }
    }

    /// Start the wind system.
    pub fn start(&mut self, settings: Option<&WindSettingsPatch>) {
        if let Some(patch) = settings {
            self.settings = self.settings.merged(patch);
        }
        if self.is_active {
            self.update_settings(&settings.copied().unwrap_or_default());
            return;
        }
        self.state = self.create_initial_state();
        self.state.base_strength = self.settings.base_strength;
        self.state.strength = self.settings.base_strength;
        self.is_active = true;
    }

    /// Stop the wind system.
    pub fn stop(&mut self) {
        if !self.is_active {
            return;
        }
        // Notify listeners of zero wind
        self.state.strength = 0.0;
        self.state.gust_strength = 0.0;
        self.notify_listeners();
        self.is_active = false;
    }

    /// Update wind settings.
    pub fn update_settings(&mut self, settings: &WindSettingsPatch) {
        self.settings = self.settings.merged(settings);
        if let Some(base) = settings.base_strength {
            self.state.base_strength = base;
        }
        if let Some(angle) = settings.angle {
            self.state.angle = angle;
            self.update_direction();
        }
    }

    /// Subscribe to wind state changes; returns the id to unsubscribe with.
    pub fn add_listener(&mut self, mut listener: WindListener) -> u64 {
        // Immediately notify with current state
        if self.is_active {
            listener(&self.state);
        }
        let id = self.next_listener;
        self.next_listener += 1;
        self.listeners.push((id, listener));
        id
    }

    /// Unsubscribe from wind state changes.
    pub fn remove_listener(&mut self, id: u64) {
        self.listeners.retain(|(i, _)| *i != id);
    }

    /// Get current wind state.
    #[must_use]
    pub fn get_state(&self) -> &WindState {
        &self.state
    }

    /// Get current settings.
    #[must_use]
    pub fn get_settings(&self) -> &WindSettings {
        &self.settings
    }

    /// Whether the wind is started.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.is_active
    }

    /// Check if wind is active.
    #[must_use]
    pub fn is_windy(&self) -> bool {
        self.is_active && self.state.strength > 0.05
    }

    /// Set wind strength directly (0-1).
    pub fn set_strength(&mut self, strength: f64) {
        self.update_settings(&WindSettingsPatch {
            base_strength: Some(js_max(0.0, js_min(1.0, strength))),
            ..WindSettingsPatch::default()
        });
    }

    /// Set wind angle in radians.
    pub fn set_angle(&mut self, angle: f64) {
        self.update_settings(&WindSettingsPatch {
            angle: Some(angle),
            ..WindSettingsPatch::default()
        });
    }

    /// Trigger a manual gust.
    pub fn trigger_gust(&mut self, intensity: f64) {
        self.target_gust = js_min(1.0, self.settings.gust_intensity * intensity);
    }

    /// The before-render observer: runs `update` while the wind is started.
    pub fn before_render(&mut self, delta_ms: f64) {
        if self.is_active {
            self.update(delta_ms);
        }
    }

    /// Main update loop - called each frame.
    fn update(&mut self, delta_ms: f64) {
        let delta_time = delta_ms / 1000.0;
        self.update_gusts(delta_time);
        self.update_direction_variation(delta_time);
        self.state.gust_strength = self.current_gust;
        self.state.strength = js_min(1.0, self.state.base_strength + self.current_gust);
        self.update_direction();
        self.notify_listeners();
    }

    /// Simulate wind gusts.
    fn update_gusts(&mut self, delta_time: f64) {
        // Random gust triggering based on frequency
        let gust_chance = self.settings.gust_frequency * delta_time * 0.5;
        if (self.random)() < gust_chance && self.target_gust < 0.1 {
            // Start a new gust
            self.target_gust = self.settings.gust_intensity * (0.5 + (self.random)() * 0.5);
        }
        if self.current_gust < self.target_gust {
            // Gusts ramp up quickly
            self.current_gust += delta_time * self.gust_lerp_speed * 2.0;
            if self.current_gust >= self.target_gust {
                self.current_gust = self.target_gust;
                // Start decay
                self.target_gust = 0.0;
            }
        } else {
            // Gusts decay slowly
            self.current_gust -= delta_time * self.gust_lerp_speed * 0.5;
            if self.current_gust < 0.0 {
                self.current_gust = 0.0;
            }
        }
    }

    /// Add subtle direction variation.
    fn update_direction_variation(&mut self, delta_time: f64) {
        // Occasionally change target angle offset
        if (self.random)() < delta_time * 0.2 {
            let max_offset = self.settings.variability * std::f64::consts::PI * 0.25;
            self.target_angle_offset = ((self.random)() - 0.5) * 2.0 * max_offset;
        }
        self.angle_offset += (self.target_angle_offset - self.angle_offset) * delta_time * 0.5;
    }

    /// Update direction vector from angle.
    fn update_direction(&mut self) {
        let final_angle = self.state.angle + self.angle_offset;
        self.state.direction.x = js_sin(final_angle);
        self.state.direction.z = js_cos(final_angle);
    }

    fn notify_listeners(&mut self) {
        let state = self.state;
        for (_, listener) in &mut self.listeners {
            listener(&state);
        }
    }

    /// Preset: Calm breeze.
    pub fn calm_breeze(&mut self) {
        self.start(Some(&WindSettingsPatch {
            base_strength: Some(0.15),
            gust_frequency: Some(0.1),
            gust_intensity: Some(0.2),
            variability: Some(0.05),
            angle: None,
        }));
    }

    /// Preset: Moderate wind.
    pub fn moderate_wind(&mut self) {
        self.start(Some(&WindSettingsPatch {
            base_strength: Some(0.4),
            gust_frequency: Some(0.3),
            gust_intensity: Some(0.4),
            variability: Some(0.15),
            angle: None,
        }));
    }

    /// Preset: Strong wind / storm.
    pub fn storm_wind(&mut self) {
        self.start(Some(&WindSettingsPatch {
            base_strength: Some(0.7),
            gust_frequency: Some(0.5),
            gust_intensity: Some(0.8),
            variability: Some(0.25),
            angle: None,
        }));
    }

    /// Dispose resources.
    pub fn dispose(&mut self) {
        self.stop();
        self.listeners.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn a_gust_ramps_up_then_dies_away() {
        let mut wind = WindSystem::new(|| 0.99);
        let seen = Rc::new(RefCell::new(Vec::new()));
        let log = seen.clone();
        wind.add_listener(Box::new(move |s: &WindState| log.borrow_mut().push(s.strength)));
        wind.before_render(16.0);
        assert!(seen.borrow().is_empty());
        wind.start(None);
        wind.trigger_gust(1.0);
        wind.before_render(100.0);
        assert_eq!(wind.get_state().gust_strength, 0.4);
        wind.before_render(100.0);
        assert_eq!(wind.get_state().gust_strength, 0.5);
        wind.before_render(100.0);
        assert!((wind.get_state().gust_strength - 0.4).abs() < 1e-12);
        assert_eq!(seen.borrow().len(), 3);
        wind.stop();
        assert_eq!(*seen.borrow().last().unwrap(), 0.0);
    }
}
