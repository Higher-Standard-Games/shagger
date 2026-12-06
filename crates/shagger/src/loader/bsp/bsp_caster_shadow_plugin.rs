//! Port of SHAG `src/engine/loader/bsp/BspCasterShadowPlugin.ts`: the
//! receiver of a `CasterShadowMap` on the lightmapped BSP world. Each
//! surface projects its world position into the map, compares depths over
//! four taps (a soft edge `softness` texels wide) and darkens by `strength`;
//! optional drifting cloud shadows, normal-map relief towards the sun and
//! pixel shadows (looked up once per world cell) come with it.
//!
//! What changed: SHAG adds a material plugin to every lightmapped world
//! material (`attachCasterShadows`). Here the shading is part of
//! `world.wgsl` (`caster_shadow`), for the lightmapped surfaces, and
//! `WorldRenderer::set_caster_shadow` turns it on with a
//! [`CasterShadowReceiver`] made each frame by [`caster_shadow_receiver`]
//! (`WorldRenderer::set_caster_shadow_map` binds the map once). The settings
//! and the numbers are `shagger_shared::lighting::bsp_caster_shadow_plugin`,
//! re-exported here. SHAG's shading darkens the colour Babylon's shader
//! holds before fog; SHAGGER's world shades in linear light, so the factor
//! is raised to 2.2 for the surfaces whose colour Babylon keeps in display
//! space.

use crate::lighting::caster_shadow_map::CasterShadowMap;
pub use shagger_shared::lighting::bsp_caster_shadow_plugin::*;

/// Rows of [`CasterShadowReceiver`] in the world's globals.
pub const CASTER_SHADOW_ROWS: usize = 8;

/// What the world's shader takes: the map's matrix and the settings' numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasterShadowReceiver {
    pub matrix: glam::Mat4,
    pub uniforms: CasterShadowUniforms,
}

impl CasterShadowReceiver {
    /// The matrix by columns, then params, cloud, sun, and pixel with w 1 (on).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn rows(&self) -> [[f32; 4]; CASTER_SHADOW_ROWS] {
        let f = |v: [f64; 4]| v.map(|x| x as f32);
        let m = self.matrix.to_cols_array_2d();
        let u = &self.uniforms;
        let mut pixel = f(u.pixel);
        pixel[3] = 1.0;
        [m[0], m[1], m[2], m[3], f(u.params), f(u.cloud), f(u.sun), pixel]
    }
}

/// `hardBindForSubMesh`: the receiver for `map` with `settings` this frame.
#[must_use]
pub fn caster_shadow_receiver(map: &CasterShadowMap, settings: &CasterShadowSettings) -> CasterShadowReceiver {
    let sun = map.sun_direction();
    CasterShadowReceiver {
        matrix: map.matrix(),
        uniforms: caster_shadow_uniforms(
            settings,
            map.depth_per_unit(),
            f64::from(map.size),
            [f64::from(sun.x), f64::from(sun.y), f64::from(sun.z)],
        ),
    }
}
