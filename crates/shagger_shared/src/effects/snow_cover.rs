//! SHAG `src/engine/effects/SnowCover.ts`, the numbers: snow that has
//! settled, a material plugin that whitens every surface facing the sky, so
//! roofs, ledges, cornices, fences, statues, crates and kerbs all carry snow
//! without the map having to model it.
//!
//! After the baked light, the caster shadows and the day/night mix, the
//! plugin works out how much light reached the surface (its lit colour
//! over its own texture colour) and mixes in the snow's colour lit by the
//! same light, where the surface's geometric normal points up. World noise
//! thins the cover into patches as the amount drops, and it is quantised to
//! `texel` world units so its edges stay pixel-sharp like the textures.
//!
//! What changed: there are no material plugins. [`SnowCover::attach`] keeps
//! which materials took it (by the caller's id), and [`snow_uniforms`] is
//! the plugin's `snowParams` and `snowTint`, which the engine's fragment
//! shader reads (`effects::snow_cover::SNOW_COVER_WGSL`).

use std::collections::HashSet;

use super::flutter::{MaterialClass, PluginTarget};
use crate::js::{js_max, js_min};

/// `SnowSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowSettings {
    /// How much of the up-facing ground and tops is snow: 0 none, 1 all.
    pub amount: f64,
    /// The snow's colour before light.
    pub tint: [f64; 3],
    /// Size of a snow pixel, world units (the textures' texel).
    pub texel: f64,
    /// How much the texture underneath shows through the snow, 0..1.
    pub detail: f64,
    /// How flat a surface must be to hold snow: the normal's up component
    /// where the cover starts.
    pub flat: f64,
}

impl Default for SnowSettings {
    fn default() -> Self {
        Self {
            amount: 0.0,
            tint: [0.8, 0.83, 0.88],
            texel: 3.0,
            flat: 0.6,
            detail: 0.35,
        }
    }
}

/// `SnowCoverPlugin.hardBindForSubMesh`: `snowParams` (amount, texel, flat,
/// 0) and `snowTint` (tint, detail).
#[must_use]
pub fn snow_uniforms(s: &SnowSettings) -> ([f64; 4], [f64; 4]) {
    let a = js_max(0.0, js_min(1.0, s.amount));
    (
        [a, js_max(1.0, s.texel), js_max(0.0, js_min(0.95, s.flat)), 0.0],
        [s.tint[0], s.tint[1], s.tint[2], js_max(0.0, js_min(1.0, s.detail))],
    )
}

/// `SnowCover`.
#[derive(Debug, Clone, Default)]
pub struct SnowCover {
    pub settings: SnowSettings,
    plugins: Vec<u64>,
    attached: HashSet<u64>,
}

impl SnowCover {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Give the materials snow (Standard materials only; `skip` leaves some
    /// out, such as water and glass). Returns how many took it.
    pub fn attach(&mut self, materials: &[PluginTarget], mut skip: impl FnMut(u64) -> bool) -> usize {
        let mut count = 0;
        for target in materials {
            let Some((id, class)) = target.material else {
                continue;
            };
            if class != MaterialClass::Standard || skip(id) {
                continue;
            }
            if !self.attached.insert(id) {
                continue;
            }
            self.plugins.push(id);
            count += 1;
        }
        count
    }

    /// The materials that took it, in order.
    #[must_use]
    pub fn materials(&self) -> &[u64] {
        &self.plugins
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.plugins.len()
    }

    /// The uniforms every attached material binds.
    #[must_use]
    pub fn uniforms(&self) -> ([f64; 4], [f64; 4]) {
        snow_uniforms(&self.settings)
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.plugins.clear();
        self.attached.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_clamped_into_the_uniforms() {
        let mut snow = SnowCover::new();
        snow.settings.amount = 2.0;
        snow.settings.texel = 0.2;
        snow.settings.flat = 1.0;
        snow.settings.detail = -1.0;
        let (params, tint) = snow.uniforms();
        assert_eq!(params, [1.0, 1.0, 0.95, 0.0]);
        assert_eq!(tint[3], 0.0);
        let t = |id, class| PluginTarget {
            material: Some((id, class)),
        };
        assert_eq!(
            snow.attach(
                &[
                    t(1, MaterialClass::Standard),
                    t(2, MaterialClass::Pbr),
                    t(3, MaterialClass::Standard)
                ],
                |id| id == 3
            ),
            1
        );
    }
}
