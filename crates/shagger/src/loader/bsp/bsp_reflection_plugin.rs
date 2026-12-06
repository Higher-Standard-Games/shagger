//! Port of SHAG `src/engine/loader/bsp/BspReflectionPlugin.ts`: cubemap
//! reflections on the lightmapped BSP surfaces inside reflection volumes.
//! Every surface inside a volume (whatever its texture) reads the volume's
//! cubemap, box-projected round the volume so a lamp's reflection stays put
//! as the camera moves, tinted, and added over a surface darkened a little
//! first so it reads as wet. The bumped normal bends the reflection; with
//! `puddles` above 0, flat mirror pools stand where world noise says so.
//! Edges fade over up to 16 units.
//!
//! What changed: SHAG adds a material plugin to the materials
//! `ReflectionVolumes::build` is given. Here the shading is part of
//! `world.wgsl` (`rf_volume`), for the lightmapped surfaces, and
//! `WorldRenderer::set_reflections` turns it on with a
//! [`ReflectionReceiver`] made each frame
//! (`ReflectionVolumes::receiver`); the cubes are bound by
//! `WorldRenderer::set_reflection_cubes`. The volumes, globals and numbers
//! are `shagger_shared::lighting::bsp_reflection_plugin`, re-exported here.
//! SHAG blends the reflection into the colour Babylon's shader holds before
//! fog; SHAGGER's world shades in linear light and captures linear cubes,
//! so the surfaces whose colour Babylon keeps in display space blend in
//! display space and go back to linear.

pub use shagger_shared::lighting::bsp_reflection_plugin::*;

/// Rows of [`ReflectionReceiver`] in the world's globals.
pub const REFLECTION_ROWS: usize = 2 + 4 * MAX_REFLECTION_VOLUMES;

/// What the world's shader takes: the volumes' and globals' numbers.
#[derive(Debug, Clone, PartialEq)]
pub struct ReflectionReceiver {
    pub uniforms: ReflectionUniforms,
}

impl ReflectionReceiver {
    /// `reflectEye`, `reflectWet` with z the volume count (SHAGGER: 0 is
    /// off), then each volume's min, max, tint and probe rows.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn rows(&self) -> [[f32; 4]; REFLECTION_ROWS] {
        let f = |v: [f64; 4]| v.map(|x| x as f32);
        let u = &self.uniforms;
        let mut rows = [[0.0; 4]; REFLECTION_ROWS];
        rows[0] = f(u.eye);
        rows[1] = f(u.wet);
        rows[1][2] = u.volumes.len().min(MAX_REFLECTION_VOLUMES) as f32;
        for (i, volume) in u.volumes.iter().take(MAX_REFLECTION_VOLUMES).enumerate() {
            for (j, row) in volume.iter().enumerate() {
                rows[2 + i * 4 + j] = f(*row);
            }
        }
        rows
    }
}
