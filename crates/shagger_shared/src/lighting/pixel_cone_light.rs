//! Port of SHAG `src/engine/lighting/PixelConeLight.ts`, the parts that need
//! no GPU: [`ConeLightSettings`], [`DEFAULT_CONE_LIGHT`] and the uniform
//! values `applyConeLight` sets ([`cone_light_uniforms`]). The shader chunk
//! is the engine's `lighting::pixel_cone_light`.
//!
//! A hand-held cone light (a flashlight, a lantern's beam) drawn as pixel art
//! in a full-screen pass, so it lights everything that writes depth the same
//! way: map brushes, sprites, sprite stacks and models. Generic (no game
//! names); off unless a game sets `strength` > 0.

use crate::js::{js_cos, js_max, js_min, js_round};

/// `[r, g, b]`, linear (can exceed 1).
pub type Rgb = [f64; 3];

/// `ConeLightSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConeLightSettings {
    /// 0 off .. 1 full (a dying battery can flicker it).
    pub strength: f64,
    /// The lamp's head (Babylon world axes).
    pub position: [f64; 3],
    /// Where it points (need not be normalised).
    pub direction: [f64; 3],
    /// How far the light reaches, world units.
    pub range: f64,
    /// Half angles of the bright middle and the outer edge, radians.
    pub inner: f64,
    pub outer: f64,
    /// Light levels the beam steps through (0 = smooth).
    pub bands: f64,
    /// World units per light texel (0 = screen pixels).
    pub pixel: f64,
    /// Colour of the hot middle and of the dim edge rings.
    pub core_color: Rgb,
    pub edge_color: Rgb,
    /// How much the picture's own colour is multiplied up where fully lit.
    pub gain: f64,
    /// Band colour added where fully lit, so black surfaces still show the beam.
    pub lift: f64,
    /// Brightness (scene luma) above which a pixel takes only a little of the light.
    pub bright: f64,
    /// How much of the light shadows take away (0 = no shadows).
    pub shadow: f64,
    /// How thick a blocker in the depth map is taken to be, world units.
    pub thickness: f64,
    /// Radius and strength of the round spill near the lamp (the holder's surroundings).
    pub spill: f64,
    pub spill_strength: f64,
    /// Size of the glow at the lamp's head, in screen pixels at 720 lines (0 = none).
    pub flare: f64,
    /// Shadows ignore blockers this close to the lamp (the holder's own figure), world units.
    pub clearance: f64,
    /// Debug view instead of the picture: 1 light level, 2 surface facing, 3 shadow (0 = off).
    pub debug: f64,
}

/// `DEFAULT_CONE_LIGHT`.
pub const DEFAULT_CONE_LIGHT: ConeLightSettings = ConeLightSettings {
    strength: 0.0,
    position: [0.0; 3],
    direction: [0.0, -0.3, 1.0],
    range: 420.0,
    inner: 0.2,
    outer: 0.42,
    bands: 4.0,
    pixel: 3.0,
    core_color: [1.0, 0.84, 0.56],
    edge_color: [1.0, 0.52, 0.2],
    gain: 20.0,
    lift: 0.1,
    bright: 0.45,
    shadow: 0.9,
    thickness: 64.0,
    spill: 70.0,
    spill_strength: 0.22,
    flare: 5.0,
    clearance: 40.0,
    debug: 0.0,
};

impl Default for ConeLightSettings {
    fn default() -> Self {
        DEFAULT_CONE_LIGHT
    }
}

/// The uniforms `applyConeLight` sets, but `coneView` (the camera's view
/// matrix, which the engine passes as it is).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConeLightUniforms {
    /// xyz head (world), w strength (0 = off).
    pub lamp: [f64; 4],
    /// xyz direction, w cos(outer).
    pub dir: [f64; 4],
    /// x range, y cos(inner), z bands, w texel (world units).
    pub shape: [f64; 4],
    pub core: Rgb,
    pub edge: Rgb,
    /// x gain, y lift, z bright, w shadow.
    pub look: [f64; 4],
    /// x radius, y strength, z thickness, w flare (px).
    pub spill: [f64; 4],
    /// x debug view, y clearance round the lamp (world units).
    pub extra: [f64; 4],
}

/// Babylon's `Vector3.normalizeToNew`.
#[must_use]
pub fn normalize_to_new(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len == 0.0 || len == 1.0 {
        return v;
    }
    let s = 1.0 / len;
    v.map(|c| c * s)
}

/// `applyConeLight`'s numbers; `height` is the pass's height in pixels (for
/// the flare's size).
#[must_use]
pub fn cone_light_uniforms(s: &ConeLightSettings, height: f64) -> ConeLightUniforms {
    let [x, y, z] = s.direction;
    let d = if x * x + y * y + z * z > 0.0 {
        normalize_to_new(s.direction)
    } else {
        [0.0, 0.0, 1.0]
    };
    let outer = js_max(0.01, s.outer);
    let inner = js_min(js_max(0.0, s.inner), outer - 0.005);
    ConeLightUniforms {
        lamp: [s.position[0], s.position[1], s.position[2], js_max(0.0, s.strength)],
        dir: [d[0], d[1], d[2], js_cos(outer)],
        shape: [
            js_max(1.0, s.range),
            js_cos(inner),
            js_max(0.0, js_round(s.bands)),
            js_max(0.0, s.pixel),
        ],
        core: s.core_color,
        edge: s.edge_color,
        look: [
            js_max(0.0, s.gain),
            js_max(0.0, s.lift),
            js_max(0.01, s.bright),
            js_max(0.0, s.shadow),
        ],
        spill: [
            js_max(0.0, s.spill),
            js_max(0.0, s.spill_strength),
            js_max(4.0, s.thickness),
            js_max(0.0, s.flare) * (height / 720.0),
        ],
        extra: [s.debug, js_max(0.0, s.clearance), 0.0, 0.0],
    }
}
