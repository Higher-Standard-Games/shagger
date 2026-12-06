//! Port of SHAG `src/engine/loader/bsp/BspCasterShadowPlugin.ts`, the part
//! that needs no GPU: [`CasterShadowSettings`] and the numbers the receiver
//! binds each draw ([`caster_shadow_uniforms`], SHAG's `hardBindForSubMesh`).
//! The shading is in the engine's `world.wgsl`; the map is the engine's
//! `lighting::caster_shadow_map`.

use crate::js::{js_max, js_min};

/// `CasterShadowSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasterShadowSettings {
    /// 0 = invisible, 1 = black.
    pub strength: f64,
    /// Depth bias in world units along the sun.
    pub bias: f64,
    /// Filter radius in shadow texels (0 = hard edges).
    pub softness: f64,
    /// Drifting cloud shadows: darkness 0..1 (0 = off).
    pub clouds: Option<f64>,
    /// Cloud size, world units per noise cell.
    pub cloud_scale: Option<f64>,
    /// Cloud drift, in noise cells (advance it over time).
    pub cloud_offset: Option<[f64; 2]>,
    /// How much of the sky is cloud, 0..1 (default 0.5).
    pub cloud_cover: Option<f64>,
    /// Width of a cloud shadow's edge in noise units, 0.01..1 (default 0.26; small = hard).
    pub cloud_softness: Option<f64>,
    /// Normal-map relief strength (0 = off): shades the final colour by how
    /// much the bumped normal faces the sun and sky compared with the
    /// surface's own normal.
    pub relief: Option<f64>,
    /// Pixel shadows: the shadow is looked up once per world cell of this
    /// size (world units; 0 = smooth), so its edge steps in the art's pixels.
    pub pixel: Option<f64>,
}

impl Default for CasterShadowSettings {
    /// SHAGGER only (SHAG has no defaults): half-strength shadows, a little
    /// bias, a soft edge; no clouds, relief or pixels.
    fn default() -> Self {
        Self {
            strength: 0.5,
            bias: 2.0,
            softness: 1.0,
            clouds: None,
            cloud_scale: None,
            cloud_offset: None,
            cloud_cover: None,
            cloud_softness: None,
            relief: None,
            pixel: None,
        }
    }
}

/// What the receiver binds each draw (besides the map's matrix and texture).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasterShadowUniforms {
    /// x strength, y bias in depth units, z one texel, w softness in texels.
    pub params: [f64; 4],
    /// x cloud darkness, y one over the cloud size, zw the cloud drift.
    pub cloud: [f64; 4],
    /// xyz the sun's direction (normalised), w relief.
    pub sun: [f64; 4],
    /// x pixel size, y and z the cloud edge band, w 0.
    pub pixel: [f64; 4],
}

/// `hardBindForSubMesh`'s numbers: `depth_per_unit` and `size` are the
/// map's, `sun` its sun direction.
#[must_use]
pub fn caster_shadow_uniforms(
    s: &CasterShadowSettings,
    depth_per_unit: f64,
    size: f64,
    sun: [f64; 3],
) -> CasterShadowUniforms {
    let offset = s.cloud_offset.unwrap_or([0.0, 0.0]);
    // Cloud edge band: cover 0.5 and softness 0.26 give the original 0.42..0.68
    let centre = 0.8 - 0.5 * js_max(0.0, js_min(1.0, s.cloud_cover.unwrap_or(0.5)));
    let half = 0.5 * js_max(0.01, js_min(1.0, s.cloud_softness.unwrap_or(0.26)));
    CasterShadowUniforms {
        params: [
            js_max(0.0, js_min(1.0, s.strength)),
            s.bias * depth_per_unit,
            1.0 / size,
            js_max(0.0, s.softness),
        ],
        cloud: [
            js_max(0.0, js_min(1.0, s.clouds.unwrap_or(0.0))),
            1.0 / js_max(1.0, s.cloud_scale.unwrap_or(600.0)),
            offset[0],
            offset[1],
        ],
        sun: [sun[0], sun[1], sun[2], js_max(0.0, s.relief.unwrap_or(0.0))],
        pixel: [js_max(0.0, s.pixel.unwrap_or(0.0)), centre - half, centre + half, 0.0],
    }
}
