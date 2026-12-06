//! Port of SHAG `src/engine/loader/bsp/BspReflectionPlugin.ts`, the part
//! that needs no GPU: [`ReflectionVolume`], [`ReflectionGlobals`] and the
//! numbers the world binds each draw ([`reflection_uniforms`], SHAG's
//! `hardBindForSubMesh`). The shading is in the engine's `world.wgsl`; the
//! cubemaps are the engine's `lighting::reflection_volumes`.

use crate::js::{js_max, js_min};

/// `MAX_REFLECTION_VOLUMES`: up to four volumes per map.
pub const MAX_REFLECTION_VOLUMES: usize = 4;

/// `ReflectionFaces`: which faces of the surfaces inside a volume reflect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReflectionFaces {
    All,
    /// Faces whose normal points up (the default).
    #[default]
    Floors,
    Walls,
}

impl ReflectionFaces {
    /// `FACES`: the number the shader takes.
    #[must_use]
    pub fn number(self) -> f64 {
        match self {
            Self::All => 0.0,
            Self::Floors => 1.0,
            Self::Walls => 2.0,
        }
    }
}

/// `ReflectionVolume` (without its cube, which the engine keeps).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReflectionVolume {
    /// Box corners, Babylon space.
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Where the cubemap was captured from, Babylon space.
    pub probe: [f64; 3],
    /// Reflection strength (0 = none); scaled by the global strength.
    pub strength: f64,
    /// Multiplies the reflection.
    pub tint: [f64; 3],
    pub faces: ReflectionFaces,
    /// 0 = an even sheen, 1 = patchy puddles.
    pub puddles: f64,
    /// How far the projection box reaches past the volume, world units.
    pub reach: f64,
}

/// `ReflectionGlobals` (the placeholder cube is the engine's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReflectionGlobals {
    /// Multiplies every volume's strength (0 = off).
    pub strength: f64,
    /// Cubemap mip level to sample: 0 = mirror sharp, higher = blurrier.
    pub blur: f64,
    /// How much a reflecting surface darkens first (wet look), 0..1.
    pub darken: f64,
    pub eye: [f64; 3],
    /// True while a volume's cubemap is being captured: the surfaces then
    /// reflect nothing.
    pub capturing: bool,
}

impl Default for ReflectionGlobals {
    fn default() -> Self {
        Self {
            strength: 1.0,
            blur: 1.5,
            darken: 0.4,
            eye: [0.0; 3],
            capturing: false,
        }
    }
}

/// One volume's four rows: min with the strength, max with the puddles,
/// tint with the faces, probe with the reach.
pub type ReflectionVolumeRows = [[f64; 4]; 4];

/// What the world binds each draw.
#[derive(Debug, Clone, PartialEq)]
pub struct ReflectionUniforms {
    /// `reflectEye`: the eye and w the blur.
    pub eye: [f64; 4],
    /// `reflectWet`: x darken, y 1 or -1 to flip the cube's y.
    pub wet: [f64; 4],
    /// Up to [`MAX_REFLECTION_VOLUMES`] volumes.
    pub volumes: Vec<ReflectionVolumeRows>,
}

/// `hardBindForSubMesh`'s numbers. `inverted_cube` is true when the cubes
/// are stored upside down (Babylon's probes, `INVCUBIC`); SHAGGER's are not.
#[must_use]
pub fn reflection_uniforms(
    volumes: &[ReflectionVolume],
    globals: &ReflectionGlobals,
    inverted_cube: bool,
) -> ReflectionUniforms {
    let g = globals;
    let flip = if inverted_cube && !volumes.is_empty() {
        -1.0
    } else {
        1.0
    };
    ReflectionUniforms {
        eye: [g.eye[0], g.eye[1], g.eye[2], js_max(0.0, g.blur)],
        wet: [js_max(0.0, js_min(1.0, g.darken)), flip, 0.0, 0.0],
        volumes: volumes
            .iter()
            .take(MAX_REFLECTION_VOLUMES)
            .map(|v| {
                let strength = if g.capturing {
                    0.0
                } else {
                    js_max(0.0, v.strength * g.strength)
                };
                [
                    [v.min[0], v.min[1], v.min[2], strength],
                    [v.max[0], v.max[1], v.max[2], js_max(0.0, js_min(1.0, v.puddles))],
                    [v.tint[0], v.tint[1], v.tint[2], v.faces.number()],
                    [v.probe[0], v.probe[1], v.probe[2], js_max(0.0, v.reach)],
                ]
            })
            .collect(),
    }
}
