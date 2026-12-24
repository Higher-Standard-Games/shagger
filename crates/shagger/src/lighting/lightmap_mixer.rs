//! Port of SHAG `src/engine/lighting/LightmapMixer.ts`: mixed lightmaps. A
//! map's light baked once per light source (sky, lamps, the sun at several
//! hours, the moon) and mixed live on the GPU, so the baked light can follow
//! a clock (`lighting::day_cycle` gives the mix for an hour).
//!
//! The sets come from a sidecar written next to the BSP by the block map
//! compiler (`parse_lightmap_sets`). They share the BSP's lightmap pages, so
//! set `s` of page `p` lines up with the page a surface already samples. A
//! lightmapped surface's light becomes `Σ tint_i * set_i` over up to four
//! sets; with deluxe sets each lights by N·L with its own direction.
//!
//! What changed:
//! - SHAG puts a material plugin on each lightmapped world material
//!   (`LightmapMixPlugin` for IBSP pages, `LayeredLightmapMixPlugin` for
//!   FBSP ones) and splits big maps into runs of pages that fit 256 array
//!   layers. SHAGGER's world draws every page from one array, so the mix
//!   is part of `world.wgsl` for every lightmapped surface (glow surfaces
//!   included) and reads one array of every set of every page:
//!   [`LightmapMixer::attach`] uploads it when it fits the device's
//!   `max_texture_array_layers`, and keeps the single bake otherwise, as
//!   SHAG does for FBSP surfaces. Each frame the game hands the world
//!   [`LightmapMixer::receiver`] (`WorldRenderer::set_lightmap_mix`).
//! - SHAG turns glow overlay surfaces into standard materials so the mix
//!   reaches them (`convertGlowOverlays`), and `GlowSurfaceArrays` merges
//!   those back into few draws. SHAGGER's glow surfaces read the mix in the
//!   world's shader as they are, so neither is needed.
//! - No `attach(only)`: a mixer goes on one `WorldRenderer` (a neighbour
//!   tile has its own).
//! - [`LightmapMixer::sample_grid`] skips a slot whose set is past the
//!   sets, where SHAG reads `undefined` and throws.

use std::f64::consts::PI;

use crate::loader::bsp::bsp_loader::{BspFile, BspLightVol, LightGrid};
use crate::loader::bsp::light_grid_sampling::{LightSample, sample_light_vols};
use crate::loader::bsp::mesh::lightmaps::bsp_lightmap_array_rgba;
use crate::rendering::gpu::Gpu;
use crate::rendering::world_renderer::{LightmapMixLayers, WorldRenderer};
use shagger_shared::js::{js_acos, js_atan2, js_cos, js_hypot, js_max, js_min, js_round, js_sin};
pub use shagger_shared::lighting::lightmap_mixer::*;

/// Rows of [`LightmapMixReceiver`] in the world's globals.
pub const LIGHTMAP_MIX_ROWS: usize = 2 + MIX_SLOTS;

/// `LIGHTMAP_LEVEL_IBSP`: SHAG's lightmap level for IBSP pages, the sets'
/// encoding.
const LIGHTMAP_LEVEL_IBSP: f64 = 3.0;

/// What the world's shader takes each frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightmapMixReceiver {
    /// `lightmapMixLayers`: each slot's first layer (its set times the pages).
    pub layers: [f32; MIX_SLOTS],
    /// `lightmapMixTint0..3`: each slot's tint, scaled to the map's level.
    pub tints: [[f32; 3]; MIX_SLOTS],
    /// The sets carry direction pages (deluxe).
    pub deluxe: bool,
    pub enabled: bool,
}

impl LightmapMixReceiver {
    /// The layers, the four tints, then x 1 when on, y 1 when deluxe.
    #[must_use]
    pub fn rows(&self) -> [[f32; 4]; LIGHTMAP_MIX_ROWS] {
        let mut rows = [[0.0; 4]; LIGHTMAP_MIX_ROWS];
        rows[0] = self.layers;
        for (i, t) in self.tints.iter().enumerate() {
            rows[1 + i] = [t[0], t[1], t[2], 0.0];
        }
        rows[1 + MIX_SLOTS] = [
            if self.enabled { 1.0 } else { 0.0 },
            if self.deluxe { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ];
        rows
    }
}

/// `LightmapMixer`: the live mix for one map's world.
pub struct LightmapMixer {
    pub sets: LightmapSets,
    /// The mix (SHAG's `state`, `slots` and `revision`).
    pub mix: LightmapMix,
    /// Per set, its light grid as the BSP's sites (`useGrids`).
    grids: Vec<Vec<BspLightVol>>,
    grid: Option<LightGrid>,
    /// Pages of the world it is on, and whether those are raw (FBSP).
    attached: Option<(u32, bool, f64)>,
    deluxe: bool,
    enabled: bool,
}

impl LightmapMixer {
    #[must_use]
    pub fn new(sets: LightmapSets) -> Self {
        let mix = LightmapMix::new(sets.sets.len());
        Self {
            sets,
            mix,
            grids: Vec::new(),
            grid: None,
            attached: None,
            deluxe: false,
            enabled: true,
        }
    }

    /// Puts the mix on `world`'s lightmapped surfaces: uploads every set of
    /// every page as one array. Returns false, keeping the single bake, when
    /// the sets' pages are not the world's or the array would pass the
    /// device's layer limit.
    #[allow(clippy::cast_possible_truncation)]
    pub fn attach(&mut self, gpu: &Gpu, world: &mut WorldRenderer) -> bool {
        let pages = world.lightmap_pages();
        let sets = &self.sets;
        let layers = sets.pages.len() * sets.page_count;
        if sets.pages.is_empty()
            || sets.page_size != pages.size as usize
            || sets.page_count != pages.count as usize
            || layers > gpu.device.limits().max_texture_array_layers as usize
        {
            return false;
        }
        // The sets keep the IBSP encoding whatever the map's, or hold its range in even steps
        let flat: Vec<&[u8]> = sets.pages.iter().flatten().map(Vec::as_slice).collect();
        let rgba = bsp_lightmap_array_rgba(&flat, sets.page_size, sets.even, false);
        // As SHAG builds its own direction pages: raw bytes, turned to Babylon axes
        self.deluxe = pages.raw && sets.directions.is_some();
        let directions = sets.directions.as_ref().filter(|_| self.deluxe).map(|d| {
            let flat: Vec<&[u8]> = d.iter().flatten().map(Vec::as_slice).collect();
            bsp_lightmap_array_rgba(&flat, sets.page_size, true, true)
        });
        world.set_lightmap_mix_layers(
            gpu,
            Some(LightmapMixLayers {
                size: pages.size,
                layers: &rgba,
                directions: directions.as_deref(),
            }),
        );
        self.attached = Some((pages.count, pages.raw, pages.gain));
        world.set_lightmap_mix(Some(&self.receiver()));
        true
    }

    /// Whether the mix is on a world.
    #[must_use]
    pub fn is_attached(&self) -> bool {
        self.attached.is_some()
    }

    /// `setEnabled`: switch the mix in or out (the world keeps its arrays).
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// `setMix`: up to [`MIX_SLOTS`] sets with their tints.
    pub fn set_mix(&mut self, slots: &[LightmapMixSlot]) {
        self.mix.set_mix(slots);
    }

    /// `revision`: counts the mixes that differed from the one before.
    #[must_use]
    pub fn revision(&self) -> u32 {
        self.mix.revision
    }

    /// What the world takes this frame (`WorldRenderer::set_lightmap_mix`):
    /// `hardBindForSubMesh`. Off until [`attach`](Self::attach)ed.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn receiver(&self) -> LightmapMixReceiver {
        let Some((pages, raw, gain)) = self.attached else {
            return LightmapMixReceiver {
                layers: [0.0; MIX_SLOTS],
                tints: [[0.0; 3]; MIX_SLOTS],
                deluxe: false,
                enabled: false,
            };
        };
        // IBSP pages: the mix replaces the page before the world scales it by
        // the map's level. FBSP pages: 3 (the sets' IBSP level) over the gain
        // the world scales by
        let level = if raw { (LIGHTMAP_LEVEL_IBSP / gain) as f32 } else { 1.0 };
        let n = pages as f32;
        LightmapMixReceiver {
            layers: self.mix.sets.map(|s| s * n),
            tints: std::array::from_fn(|i| std::array::from_fn(|c| self.mix.tints[i * 3 + c] * level)),
            deluxe: self.deluxe,
            enabled: self.enabled,
        }
    }

    /// Takes the mix off `world`, back to the single bake.
    pub fn dispose(&mut self, gpu: &Gpu, world: &mut WorldRenderer) {
        if self.attached.take().is_some() {
            world.set_lightmap_mix(None);
            world.set_lightmap_mix_layers(gpu, None);
        }
        self.grids.clear();
        self.grid = None;
    }

    /// `useGrids`: use the sets' light grids too, on the loaded BSP's grid
    /// layout (the sidecar's grids match it point for point). Then
    /// [`sample_grid`](Self::sample_grid) gives the mixed light at a point.
    pub fn use_grids(&mut self, bsp: &BspFile) -> bool {
        self.use_grid_layout(bsp.light_grid, bsp.light_vols.len())
    }

    /// [`use_grids`](Self::use_grids) from a grid layout and its site count.
    pub fn use_grid_layout(&mut self, grid: Option<LightGrid>, count: usize) -> bool {
        if count == 0 || self.sets.grids.iter().any(|g| g.len() != count * 8) {
            return false;
        }
        self.grids = self
            .sets
            .grids
            .iter()
            .map(|bytes| {
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|o| BspLightVol {
                        valid: true,
                        ambient: [o[0].into(), o[1].into(), o[2].into()],
                        directional: [o[3].into(), o[4].into(), o[5].into()],
                        direction: [o[6], o[7]],
                    })
                    .collect()
            })
            .collect();
        self.grid = grid;
        true
    }

    /// `sampleGrid`: the mixed light grid at a point (Babylon axes), each
    /// slot's set sampled and scaled by its tint, the direction weighted by
    /// each set's directional light. Writes `out` and returns true; false
    /// (with `out` half written, as SHAG leaves it) off the grid or before
    /// `use_grids`. The direction is left as it was when no set has
    /// directional light.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn sample_grid(&self, position: [f64; 3], out: &mut LightSample) -> bool {
        if self.grids.is_empty() {
            return false;
        }
        let mut any = false;
        let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
        out.ambient = [0.0; 3];
        out.directional = [0.0; 3];
        for slot in &self.mix.slots {
            let [r, g, b] = slot.tint;
            if r + g + b <= 1e-4 {
                continue;
            }
            let (Some(grid), Some(vols)) = (self.grid.as_ref(), self.grids.get(slot.set)) else {
                continue;
            };
            // SHAG's sampler takes Q3 axes: x, then Babylon z, then height
            let Some(sample) = sample_light_vols(grid, vols, position[0], position[2], position[1]) else {
                continue;
            };
            any = true;
            out.ambient[0] += sample.ambient[0] * r;
            out.ambient[1] += sample.ambient[1] * g;
            out.ambient[2] += sample.ambient[2] * b;
            let d = [
                sample.directional[0] * r,
                sample.directional[1] * g,
                sample.directional[2] * b,
            ];
            out.directional[0] += d[0];
            out.directional[1] += d[1];
            out.directional[2] += d[2];
            // Q3 direction bytes (longitude from +Z, latitude round Z) to a Babylon vector
            let longitude = (f64::from(sample.direction[0]) / 256.0) * PI * 2.0;
            let latitude = (f64::from(sample.direction[1]) / 256.0) * PI * 2.0;
            let weight = d[0] + d[1] + d[2];
            dx += js_cos(latitude) * js_sin(longitude) * weight;
            dy += js_cos(longitude) * weight;
            dz += js_sin(latitude) * js_sin(longitude) * weight;
        }
        if !any {
            return false;
        }
        let length = js_hypot(&[dx, dy, dz]);
        if length > 1e-6 {
            let longitude = js_acos(js_max(-1.0, js_min(1.0, dy / length)));
            let latitude = js_atan2(dz, dx);
            let to_byte = |angle: f64| (js_round((angle / (PI * 2.0)) * 256.0) + 256.0) % 256.0;
            out.direction = [to_byte(longitude) as u8, to_byte(latitude) as u8];
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_receiver_is_off_until_attached() {
        let mixer = LightmapMixer::new(LightmapSets {
            page_size: 2,
            page_count: 1,
            moon: 1.0,
            grid: LightmapSetsGrid::default(),
            sets: Vec::new(),
            pages: Vec::new(),
            even: false,
            directions: None,
            grids: Vec::new(),
        });
        assert_eq!(mixer.receiver().rows()[1 + MIX_SLOTS][0], 0.0);
        assert!(!mixer.is_attached());
    }
}
