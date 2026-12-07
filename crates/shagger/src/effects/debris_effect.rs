//! SHAG `src/engine/effects/DebrisEffect.ts`: wind-driven debris. Flying
//! particles that respond to the wind: leaves (autumn colours, tumbling),
//! trash and paper (white and grey, fluttering), dust (small, swirling), or
//! a mix. The emitter follows the camera's focus, offset upwind.
//!
//! What changed:
//! - The particle system is `babylon::particles::particle_system`, a port
//!   of Babylon's CPU `ParticleSystem` for the parts SHAG uses. Babylon
//!   animates it while rendering; here the game calls
//!   [`DebrisEffect::animate`] once a frame after
//!   [`DebrisEffect::before_render`] (the scene observer). Drawing the
//!   particles is the game's: [`DebrisEffect::particles`] are billboards
//!   of `size`, turned by `angle`, coloured `color`, blended normally.
//! - The texture is not drawn. SHAG paints a 32x32 canvas (a leaf ellipse
//!   with a radial gradient, a jittered paper quad with a linear gradient,
//!   or a soft dust dot, all white for the particle colour to tint);
//!   SHAGGER has no Canvas 2D. [`DebrisEffect::texture`] says which shape
//!   was picked and the paper's jitter, drawing the same `Math.random`
//!   numbers as SHAG so what follows stays in step; a game paints the
//!   sprite itself.
//! - No `WindSystem` singleton: [`DebrisEffect::wind_system`] says whether
//!   one exists (SHAG's `WindSystem.hasInstance()`), and the game forwards
//!   the wind's states to [`DebrisEffect::wind_listener`], SHAG's listener,
//!   which acts while subscribed.
//! - `Math.random` is the effect's own (given to `new`), shared with its
//!   particle system. Making the emitter box draws [`GEOMETRY_ID_DRAWS`]
//!   numbers, as Babylon's geometry id does, so the colours and particles
//!   that follow match SHAG's. The scene's ambient colour is [`DebrisEffect::ambient`].
//! - A gentle `stop` leaves the particles to run out; SHAG disposes of them
//!   after 3 seconds ([`FADE_OUT_MS`]), here when the game calls
//!   [`DebrisEffect::dispose_faded`].

use shagger_shared::effects::wind_system::WindState;
use shagger_shared::js::{js_max, js_min};

use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose};
use crate::babylon::particles::particle_system::{Color4, Particle, ParticleSystem};
use crate::core::color::Rgb;

/// How long a gentle `stop` lets the particles fade before SHAG disposes
/// of them, milliseconds.
pub const FADE_OUT_MS: f64 = 3000.0;

/// The `Math.random` numbers Babylon draws when it makes a mesh's
/// geometry (`Geometry.RandomId`, a GUID with 31 random hex digits): the
/// emitter box takes them before anything else the effect draws.
pub const GEOMETRY_ID_DRAWS: usize = 31;

/// `DebrisType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebrisType {
    Leaves,
    Trash,
    Dust,
    Mixed,
}

/// `DebrisSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebrisSettings {
    pub kind: DebrisType,
    /// Particle count multiplier (0-1).
    pub density: f64,
    /// Base particle size.
    pub size: f64,
    /// Height range for debris.
    pub height: f64,
    /// Horizontal spread area.
    pub spread: f64,
    /// How much wind affects particles (0-1).
    pub wind_influence: f64,
    /// Random motion amount (0-1).
    pub turbulence: f64,
    /// Particle opacity (0-1).
    pub opacity: f64,
    pub emit_power_min: f64,
    pub emit_power_max: f64,
    /// Downward gravity force.
    pub gravity: f64,
    /// Angular rotation speed.
    pub spin_speed: f64,
    /// How long particles live (seconds).
    pub lifetime: f64,
    /// Wind force multiplier.
    pub wind_force: f64,
}

/// `DEFAULT_DEBRIS_SETTINGS`.
pub const DEFAULT_DEBRIS_SETTINGS: DebrisSettings = DebrisSettings {
    kind: DebrisType::Leaves,
    density: 0.15,
    size: 8.0,
    height: 80.0,
    spread: 512.0,
    wind_influence: 0.8,
    turbulence: 0.7,
    opacity: 0.9,
    emit_power_min: 2.0,
    emit_power_max: 5.0,
    gravity: 3.0,
    spin_speed: 2.0,
    lifetime: 10.0,
    wind_force: 20.0,
};

/// `Partial<DebrisSettings>`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DebrisSettingsPatch {
    pub kind: Option<DebrisType>,
    pub density: Option<f64>,
    pub size: Option<f64>,
    pub height: Option<f64>,
    pub spread: Option<f64>,
    pub wind_influence: Option<f64>,
    pub turbulence: Option<f64>,
    pub opacity: Option<f64>,
    pub emit_power_min: Option<f64>,
    pub emit_power_max: Option<f64>,
    pub gravity: Option<f64>,
    pub spin_speed: Option<f64>,
    pub lifetime: Option<f64>,
    pub wind_force: Option<f64>,
}

impl DebrisSettings {
    /// `{ ...self, ...patch }`.
    #[must_use]
    pub fn merged(&self, p: &DebrisSettingsPatch) -> Self {
        Self {
            kind: p.kind.unwrap_or(self.kind),
            density: p.density.unwrap_or(self.density),
            size: p.size.unwrap_or(self.size),
            height: p.height.unwrap_or(self.height),
            spread: p.spread.unwrap_or(self.spread),
            wind_influence: p.wind_influence.unwrap_or(self.wind_influence),
            turbulence: p.turbulence.unwrap_or(self.turbulence),
            opacity: p.opacity.unwrap_or(self.opacity),
            emit_power_min: p.emit_power_min.unwrap_or(self.emit_power_min),
            emit_power_max: p.emit_power_max.unwrap_or(self.emit_power_max),
            gravity: p.gravity.unwrap_or(self.gravity),
            spin_speed: p.spin_speed.unwrap_or(self.spin_speed),
            lifetime: p.lifetime.unwrap_or(self.lifetime),
            wind_force: p.wind_force.unwrap_or(self.wind_force),
        }
    }
}

const LEAVES_COLORS: [Color4; 5] = [
    [0.8, 0.5, 0.2, 1.0],
    [0.7, 0.3, 0.1, 1.0],
    [0.9, 0.7, 0.2, 1.0],
    [0.6, 0.2, 0.1, 1.0],
    [0.4, 0.5, 0.2, 1.0],
];

const TRASH_COLORS: [Color4; 3] = [[0.9, 0.9, 0.9, 1.0], [0.7, 0.7, 0.7, 1.0], [0.8, 0.75, 0.7, 1.0]];

const DUST_COLORS: [Color4; 2] = [[0.7, 0.65, 0.55, 1.0], [0.6, 0.55, 0.5, 1.0]];

/// The shape SHAG paints on the particles' canvas (white, the particle
/// colour tints it). Not drawn here: see the module notes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DebrisShape {
    /// An ellipse (0.4 and 0.25 of the size, turned 0.1 pi) with a radial
    /// gradient from opaque to 0.3.
    Leaf,
    /// A quad inset 0.15 of the size, its corners jittered by these
    /// pixels (first corner down, third corner left, fourth corner up),
    /// with a linear gradient from opaque to 0.7.
    Trash { jitter: [f64; 3] },
    /// A radial gradient from opaque through 0.6 (at 0.4) to clear.
    Dust,
}

/// The emitter, the particle system and the observer's counter, while
/// made.
#[derive(Debug, Clone)]
struct Running {
    emitter: Vector3,
    system: ParticleSystem,
    texture: DebrisShape,
    observing: bool,
    lighting_counter: u32,
}

/// `DebrisEffect`.
pub struct DebrisEffect {
    settings: DebrisSettings,
    active: bool,
    subscribed: bool,
    current_wind: Option<WindState>,
    running: Option<Running>,
    /// `emitWidth`.
    emit_width: f64,
    /// Whether a `WindSystem` exists (`WindSystem.hasInstance()`).
    pub wind_system: bool,
    /// The scene's ambient colour (`scene.ambientColor`).
    pub ambient: Rgb,
    random: Box<dyn FnMut() -> f64>,
}

impl std::fmt::Debug for DebrisEffect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DebrisEffect")
            .field("settings", &self.settings)
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

impl DebrisEffect {
    /// `new DebrisEffect(scene)`; `random` is `Math.random`.
    #[must_use]
    pub fn new(random: Box<dyn FnMut() -> f64>) -> Self {
        Self {
            settings: DEFAULT_DEBRIS_SETTINGS,
            active: false,
            subscribed: false,
            current_wind: None,
            running: None,
            emit_width: 150.0,
            wind_system: false,
            ambient: [0.0; 3],
            random,
        }
    }

    /// `startLeaves`.
    pub fn start_leaves(&mut self, settings: Option<&DebrisSettingsPatch>) {
        self.start(Some(&DebrisSettingsPatch {
            kind: Some(DebrisType::Leaves),
            ..settings.copied().unwrap_or_default()
        }));
    }

    /// `startTrash`.
    pub fn start_trash(&mut self, settings: Option<&DebrisSettingsPatch>) {
        self.start(Some(&DebrisSettingsPatch {
            kind: Some(DebrisType::Trash),
            ..settings.copied().unwrap_or_default()
        }));
    }

    /// `startDust`: small, fainter particles.
    pub fn start_dust(&mut self, settings: Option<&DebrisSettingsPatch>) {
        self.start(Some(&DebrisSettingsPatch {
            kind: Some(DebrisType::Dust),
            size: Some(0.5),
            opacity: Some(0.6),
            ..settings.copied().unwrap_or_default()
        }));
    }

    /// `startMixed`.
    pub fn start_mixed(&mut self, settings: Option<&DebrisSettingsPatch>) {
        self.start(Some(&DebrisSettingsPatch {
            kind: Some(DebrisType::Mixed),
            ..settings.copied().unwrap_or_default()
        }));
    }

    /// `start`.
    pub fn start(&mut self, settings: Option<&DebrisSettingsPatch>) {
        if self.active {
            self.update_settings(&settings.copied().unwrap_or_default());
            return;
        }
        if let Some(patch) = settings {
            self.settings = self.settings.merged(patch);
        }
        self.subscribed = self.wind_system;
        self.create_particle_system();
        self.active = true;
    }

    /// `isActive_()`, `isDebrisActive()`.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// `stop(immediate)`.
    pub fn stop(&mut self, immediate: bool) {
        if !self.active {
            return;
        }
        self.subscribed = false;
        if let Some(running) = &mut self.running {
            running.observing = false;
            running.system.stop();
            if immediate {
                self.running = None;
            }
        }
        self.active = false;
    }

    /// The disposal SHAG runs [`FADE_OUT_MS`] after a gentle `stop`.
    pub fn dispose_faded(&mut self) {
        self.running = None;
    }

    /// The wind's listener (registered while started with a wind system).
    pub fn wind_listener(&mut self, state: &WindState) {
        if !self.subscribed {
            return;
        }
        self.current_wind = Some(*state);
        self.apply_wind_to_particles();
    }

    /// `updateSettings`.
    pub fn update_settings(&mut self, settings: &DebrisSettingsPatch) {
        self.settings = self.settings.merged(settings);
        if self.running.is_some() {
            self.apply_settings();
        }
    }

    fn create_particle_system(&mut self) {
        // The emitter box: Babylon names its geometry with a random GUID
        for _ in 0..GEOMETRY_ID_DRAWS {
            (self.random)();
        }
        let mut running = Running {
            emitter: Vector3::zero(),
            system: ParticleSystem::new("debris", (300.0 * self.settings.density).floor()),
            texture: DebrisShape::Dust,
            observing: true,
            lighting_counter: 0,
        };
        running.texture = self.create_debris_texture();
        self.running = Some(running);
        self.update_emit_box();
        self.apply_settings();
        if let Some(running) = &mut self.running {
            running.system.start();
        }
    }

    /// The scene observer, before each frame: `camera_focus` is the active
    /// camera's target (its position if it has none; `None`: no camera).
    pub fn before_render(&mut self, camera_focus: Option<Vector3>) {
        let Some(running) = &mut self.running else {
            return;
        };
        if !running.observing {
            return;
        }
        self.update_emitter_position(camera_focus);
        let Some(running) = &mut self.running else {
            return;
        };
        running.lighting_counter += 1;
        if running.lighting_counter >= 60 {
            running.lighting_counter = 0;
            self.apply_colors();
        }
    }

    /// Moves the emitter to the camera's focus (`updateEmitterPosition`),
    /// as `createParticleSystem` does before the first frame.
    pub fn update_emitter_position(&mut self, camera_focus: Option<Vector3>) {
        let Some(running) = &mut self.running else {
            return;
        };
        let Some(target) = camera_focus else {
            return;
        };
        let offset = self.current_wind.map_or(Vector3::zero(), |w| {
            let d = w.direction;
            Vector3::new(d.x, d.y, d.z).scale(-self.emit_width * 0.3)
        });
        running.emitter = Vector3::new(
            target.x + offset.x,
            target.y + self.settings.height * 0.5,
            target.z + offset.z,
        );
    }

    /// Steps the particles once a frame (Babylon's `animate`, while
    /// rendering): `animation_ratio` is the scene's (1 at 60 frames a
    /// second).
    pub fn animate(&mut self, animation_ratio: f64) {
        let Some(running) = &mut self.running else {
            return;
        };
        let world = self::emitter_world(running.emitter);
        running.system.animate(animation_ratio, &world, &mut *self.random);
    }

    fn update_emit_box(&mut self) {
        let Some(running) = &mut self.running else {
            return;
        };
        let (spread, height) = (self.settings.spread, self.settings.height);
        let s = &mut running.system.settings;
        s.min_emit_box = Vector3::new(-spread / 2.0, -height / 2.0, -spread / 2.0);
        s.max_emit_box = Vector3::new(spread / 2.0, height / 2.0, spread / 2.0);
    }

    fn apply_settings(&mut self) {
        let st = self.settings;
        let Some(running) = &mut self.running else {
            return;
        };
        let s = &mut running.system.settings;
        s.emit_rate = (100.0 * st.density).floor();
        s.min_life_time = st.lifetime * 0.7;
        s.max_life_time = st.lifetime * 1.3;
        if st.kind == DebrisType::Dust {
            s.min_size = st.size * 0.3;
            s.max_size = st.size * 0.6;
        } else {
            s.min_size = st.size * 0.6;
            s.max_size = st.size * 1.4;
        }
        s.min_angular_speed = -st.spin_speed;
        s.max_angular_speed = st.spin_speed;
        s.direction1 = Vector3::new(-5.0, -2.0, -5.0);
        s.direction2 = Vector3::new(5.0, 2.0, 5.0);
        s.gravity = Vector3::new(0.0, -st.gravity, 0.0);
        s.min_emit_power = st.emit_power_min;
        s.max_emit_power = st.emit_power_max;
        s.update_speed = 0.01;
        self.apply_colors();
        self.apply_wind_to_particles();
    }

    fn apply_colors(&mut self) {
        let Some(running) = &mut self.running else {
            return;
        };
        let alpha = self.settings.opacity;
        let mixed: Vec<Color4> = LEAVES_COLORS.iter().chain(TRASH_COLORS.iter()).copied().collect();
        let colors: &[Color4] = match self.settings.kind {
            DebrisType::Leaves => &LEAVES_COLORS,
            DebrisType::Trash => &TRASH_COLORS,
            DebrisType::Dust => &DUST_COLORS,
            DebrisType::Mixed => &mixed,
        };
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let mut pick = || colors[((self.random)() * colors.len() as f64).floor() as usize];
        let c1 = pick();
        let c2 = pick();
        let a = self.ambient;
        let light = (a[0] + a[1] + a[2]) / 3.0 + 0.3;
        let s = &mut running.system.settings;
        s.color1 = [c1[0] * light, c1[1] * light, c1[2] * light, alpha];
        s.color2 = [c2[0] * light, c2[1] * light, c2[2] * light, alpha];
        s.color_dead = [c1[0] * light, c1[1] * light, c1[2] * light, 0.0];
    }

    /// `updateLighting`: the colours again for the scene's light.
    pub fn update_lighting(&mut self) {
        if self.active && self.running.is_some() {
            self.apply_colors();
        }
    }

    fn apply_wind_to_particles(&mut self) {
        let st = self.settings;
        let Some(running) = &mut self.running else {
            return;
        };
        let s = &mut running.system.settings;
        let Some(wind) = self.current_wind else {
            s.direction1 = Vector3::new(-st.turbulence * 10.0, -2.0, -st.turbulence * 10.0);
            s.direction2 = Vector3::new(st.turbulence * 10.0, 2.0, st.turbulence * 10.0);
            s.gravity = Vector3::new(0.0, -st.gravity, 0.0);
            s.min_emit_power = st.emit_power_min;
            s.max_emit_power = st.emit_power_max;
            s.emit_rate = (100.0 * st.density).floor();
            return;
        };
        let force = wind.strength * st.wind_influence * st.wind_force;
        let wind_x = wind.direction.x * force;
        let wind_z = wind.direction.z * force;
        let turb_x = st.turbulence * 10.0;
        let turb_z = st.turbulence * 10.0;
        let turb_y = st.turbulence * 5.0;
        s.direction1 = Vector3::new(wind_x - turb_x, -turb_y - 1.0, wind_z - turb_z);
        s.direction2 = Vector3::new(wind_x + turb_x, turb_y + 1.0, wind_z + turb_z);
        s.gravity = Vector3::new(
            wind_x * 0.3,
            -st.gravity + wind.gust_strength * (st.gravity * 0.5),
            wind_z * 0.3,
        );
        s.min_emit_power = st.emit_power_min + wind.strength * st.emit_power_min;
        s.max_emit_power = st.emit_power_max + wind.strength * st.emit_power_max;
        let base = 100.0 * st.density;
        s.emit_rate = (base * (0.7 + wind.strength * 0.5)).floor();
    }

    /// `createDebrisTexture`, without the canvas: picks the shape (and the
    /// paper's jitter) with the same random numbers SHAG draws.
    fn create_debris_texture(&mut self) -> DebrisShape {
        let trash = |random: &mut dyn FnMut() -> f64| {
            let a = random() * 3.0;
            let b = random() * 3.0;
            let c = random() * 2.0;
            DebrisShape::Trash { jitter: [a, b, c] }
        };
        match self.settings.kind {
            DebrisType::Leaves => DebrisShape::Leaf,
            DebrisType::Trash => trash(&mut *self.random),
            DebrisType::Dust => DebrisShape::Dust,
            DebrisType::Mixed =>
            {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                match ((self.random)() * 3.0).floor() as usize {
                    0 => DebrisShape::Leaf,
                    1 => trash(&mut *self.random),
                    _ => DebrisShape::Dust,
                }
            }
        }
    }

    /// The shape painted on the particles, while the system is made.
    #[must_use]
    pub fn texture(&self) -> Option<DebrisShape> {
        self.running.as_ref().map(|r| r.texture)
    }

    /// The particle system, while made.
    #[must_use]
    pub fn particle_system(&self) -> Option<&ParticleSystem> {
        self.running.as_ref().map(|r| &r.system)
    }

    /// The live particles (none while not made).
    #[must_use]
    pub fn particles(&self) -> &[Particle] {
        self.running.as_ref().map_or(&[], |r| r.system.particles())
    }

    /// The emitter's position, while made.
    #[must_use]
    pub fn emitter(&self) -> Option<Vector3> {
        self.running.as_ref().map(|r| r.emitter)
    }

    /// `getType()`.
    #[must_use]
    pub fn get_type(&self) -> Option<DebrisType> {
        self.active.then_some(self.settings.kind)
    }

    /// `getSettings()`.
    #[must_use]
    pub fn get_settings(&self) -> &DebrisSettings {
        &self.settings
    }

    /// `setDensity` (0-1).
    pub fn set_density(&mut self, density: f64) {
        self.update_settings(&DebrisSettingsPatch {
            density: Some(js_max(0.0, js_min(1.0, density))),
            ..DebrisSettingsPatch::default()
        });
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.stop(true);
    }
}

/// The emitter box's world matrix at `position` (no turn, unit scale).
#[must_use]
pub fn emitter_world(position: Vector3) -> Matrix {
    compose(
        Vector3::new(1.0, 1.0, 1.0),
        Quaternion::rotation_yaw_pitch_roll(0.0, 0.0, 0.0),
        position,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use shagger_shared::server::simulation::types::Vec3;

    #[test]
    fn leaves_blow_downwind() {
        let mut seed = 0x1234_5678u32;
        let random = Box::new(move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            f64::from(seed) / 4_294_967_296.0
        });
        let mut debris = DebrisEffect::new(random);
        debris.wind_system = true;
        debris.start_leaves(Some(&DebrisSettingsPatch {
            density: Some(0.5),
            ..DebrisSettingsPatch::default()
        }));
        assert_eq!(debris.get_type(), Some(DebrisType::Leaves));
        assert_eq!(debris.texture(), Some(DebrisShape::Leaf));
        debris.wind_listener(&WindState {
            direction: Vec3::new(1.0, 0.0, 0.0),
            strength: 1.0,
            base_strength: 1.0,
            gust_strength: 0.0,
            angle: std::f64::consts::FRAC_PI_2,
        });
        debris.before_render(Some(Vector3::new(0.0, 0.0, 0.0)));
        assert_eq!(debris.emitter(), Some(Vector3::new(-45.0, 40.0, 0.0)));
        for _ in 0..600 {
            debris.before_render(Some(Vector3::zero()));
            debris.animate(1.0);
        }
        let particles = debris.particles();
        assert!(!particles.is_empty());
        let mean: f64 = particles.iter().map(|p| p.direction.x).sum::<f64>() / particles.len() as f64;
        assert!(mean > 5.0, "mean x speed {mean}");
        debris.stop(false);
        assert!(!debris.is_active());
        assert!(!debris.particles().is_empty());
        debris.dispose_faded();
        assert!(debris.particles().is_empty());
    }
}
