//! SHAG `src/engine/sprites/StackBatch.ts`: many still sprite stacks of one
//! model in one draw, the [`StackedSprite`](super::stacked_sprite) look for
//! objects that stay put, such as tents, lamps and parked trucks, placed by
//! the hundred on a map.
//!
//! The slices are built once and every copy is an instance with its own
//! matrix (position, heading, an optional uniform scale and upright
//! stretch) and its light as the instance colour, which multiplies the
//! slices' vertex colour (the darkening towards the bottom).
//!
//! The light grid is sampled for a share of the copies each frame
//! (`relight_every`), since still objects only change light with the clock.
//!
//! Glow: an optional second sheet in the same layout holds only the pixels
//! that give light (a lamp's head, a lit window, a fire), clear elsewhere.
//! It is drawn as its own instanced layer, unlit and additive, its strength
//! per copy (`set_glow`) times `glow_level`. More glow layers
//! (`glow_layers`) each have their own strength per copy (a traffic light's
//! red, amber and green).
//!
//! What changed:
//! - The batch keeps the buffers Babylon's thin instances hold (`matrices`,
//!   `colors`, the glow colours); [`StackBatch::instances`] and
//!   [`StackBatch::glow_instances`] hand them to
//!   [`StackPipelines`](super::stacked_sprite::StackPipelines). The glow
//!   sheets are the game's; `glow` and `glow_layers` say how many there are.
//! - `performance.now()` for the bob is the `time` given to `build` and
//!   `update`: seconds since the batch was made. The light grid comes in a
//!   [`SpriteLightContext`].

use std::f64::consts::PI;

use shagger_shared::js::{js_max, js_sin};

use super::lit_sprite::{SpriteLightContext, grid_light_direction};
use super::stacked_sprite::{StackGeometry, StackInstance, StackSheet, stack_geometry, stack_instance};
use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose};

/// `StackBatchOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StackBatchOptions {
    /// World units per art pixel across a slice.
    pub units_per_pixel: f64,
    /// World units between two slices; `units_per_pixel` when left out.
    pub layer_height: Option<f64>,
    /// Copies of each slice through its layer (`fill_for`); 3 when left out.
    pub fill: Option<f64>,
    /// Brightness of the bottom layer against the top one; 0.8 when left
    /// out.
    pub base_shade: Option<f64>,
    /// Linear light per light grid byte step (1/255 for q3map2 grids).
    pub grid_scale: Option<f64>,
    pub exposure: Option<f64>,
    /// Share of the directional light that reaches surfaces facing away
    /// from it.
    pub wrap: Option<f64>,
    /// Light without a grid.
    pub fallback: Option<[f64; 3]>,
    /// Height above a copy's root where the grid is sampled; half the
    /// stack's height when left out.
    pub light_height: Option<f64>,
    /// Frames over which every copy re-samples the light grid once (8 when
    /// left out).
    pub relight_every: Option<f64>,
    /// Whether there is a glow sheet (`glow`).
    pub glow: bool,
    /// How many more glow sheets (`glowLayers`), each its own additive
    /// layer with its own strength per copy.
    pub glow_layers: usize,
    /// Ride the water: every copy bobs this many world units and rocks a
    /// little, each on its own phase. Off when left out.
    pub bob: Option<f64>,
}

/// One copy.
#[derive(Debug, Clone, PartialEq)]
struct Instance {
    position: Vector3,
    heading: f64,
    scale: f64,
    /// Stretch upright on top of `scale`.
    stretch: f64,
    glow: f64,
    /// Strength of each extra glow layer, 0 when unset.
    layers: Vec<f64>,
}

/// `StackBatch`.
#[derive(Debug, Clone)]
pub struct StackBatch {
    pub sheet: StackSheet,
    /// The slices every copy draws (see `StackMesh::new`); the glow layers
    /// draw the same quads.
    pub geometry: StackGeometry,
    /// Length (local X), width (local Z) and height of the model at scale
    /// 1, world units.
    pub length: f64,
    pub width: f64,
    pub height: f64,
    pub exposure: f64,
    pub wrap: f64,
    /// Scales every copy's glow (0 = all dark), e.g. by the time of day.
    pub glow_level: f64,
    /// The mesh's `isEnabled()`.
    enabled: bool,
    /// The glow meshes' `isEnabled()` (they switch together).
    glow_enabled: bool,
    has_glow: bool,
    layer_count: usize,
    instances: Vec<Instance>,
    matrices: Vec<f32>,
    colors: Vec<f32>,
    glow_colors: Vec<f32>,
    layer_colors: Vec<Vec<f32>>,
    built: bool,
    dirty_glow: bool,
    last_glow_level: f64,
    cursor: usize,
    relight_every: f64,
    bob: f64,
    grid_scale: f64,
    light_height: f64,
    fallback: [f64; 3],
}

impl StackBatch {
    /// `new StackBatch(name, sheet, scene, options)`.
    #[must_use]
    pub fn new(sheet: StackSheet, options: &StackBatchOptions) -> Self {
        let upp = options.units_per_pixel;
        let layer = options.layer_height.unwrap_or(upp);
        let fill = js_max(1.0, shagger_shared::js::js_round(options.fill.unwrap_or(3.0)));
        let height = sheet.count * layer;
        let geometry = stack_geometry(&sheet, upp, layer, fill, options.base_shade.unwrap_or(0.8));
        Self {
            length: sheet.slice_width * upp,
            width: sheet.slice_height * upp,
            height,
            exposure: options.exposure.unwrap_or(1.0),
            wrap: options.wrap.unwrap_or(0.5),
            glow_level: 1.0,
            enabled: true,
            glow_enabled: true,
            has_glow: options.glow,
            layer_count: options.glow_layers,
            instances: Vec::new(),
            matrices: Vec::new(),
            colors: Vec::new(),
            glow_colors: Vec::new(),
            layer_colors: Vec::new(),
            built: false,
            dirty_glow: true,
            last_glow_level: -1.0,
            cursor: 0,
            relight_every: js_max(1.0, options.relight_every.unwrap_or(8.0).floor()),
            bob: options.bob.unwrap_or(0.0),
            grid_scale: options.grid_scale.unwrap_or(1.0 / 255.0),
            light_height: options.light_height.unwrap_or(height * 0.5),
            fallback: options.fallback.unwrap_or([1.0; 3]),
            sheet,
            geometry,
        }
    }

    /// `count`: the copies added.
    #[must_use]
    pub fn count(&self) -> usize {
        self.instances.len()
    }

    /// Whether the bob is on (`this.bob` is truthy).
    fn bobs(&self) -> bool {
        self.bob != 0.0 && !self.bob.is_nan()
    }

    /// `add`: a copy. `position` is the middle of its footprint on the
    /// ground (Babylon axes), `heading` radians about the vertical (0 = the
    /// model's front along +X), `scale` uniform, `glow` its glow strength,
    /// `stretch` an extra upright scale (1 = none). Returns its index. Call
    /// `build` after the last one.
    pub fn add(&mut self, position: Vector3, heading: f64, scale: f64, glow: f64, stretch: f64) -> usize {
        self.instances.push(Instance {
            position,
            heading,
            scale,
            stretch,
            glow,
            layers: Vec::new(),
        });
        self.built = false;
        self.instances.len() - 1
    }

    /// `setGlow`: this copy's glow strength (0 = dark).
    pub fn set_glow(&mut self, index: usize, glow: f64) {
        let Some(instance) = self.instances.get_mut(index) else {
            return;
        };
        if instance.glow == glow {
            return;
        }
        instance.glow = glow;
        self.dirty_glow = true;
    }

    /// `setGlowLayer`: this copy's strength on extra glow layer `layer`
    /// (0 = dark).
    pub fn set_glow_layer(&mut self, index: usize, layer: usize, glow: f64) {
        let Some(instance) = self.instances.get_mut(index) else {
            return;
        };
        if layer >= self.layer_count || instance.layers.get(layer).copied().unwrap_or(0.0) == glow {
            return;
        }
        if instance.layers.len() <= layer {
            instance.layers.resize(layer + 1, 0.0);
        }
        instance.layers[layer] = glow;
        self.dirty_glow = true;
    }

    /// `build`: write the instance buffers (after adding) and light every
    /// copy once. `time` is seconds since the batch was made.
    pub fn build(&mut self, time: f64, ctx: &SpriteLightContext<'_>) {
        let n = self.instances.len();
        self.matrices = vec![0.0; n * 16];
        self.colors = vec![0.0; n * 4];
        self.write_matrices(0.0);
        for i in 0..n {
            self.colors[i * 4 + 3] = 1.0;
        }
        for i in 0..n {
            self.relight(i, ctx);
        }
        if self.has_glow {
            self.glow_colors = vec![0.0; n * 4];
            self.dirty_glow = true;
        }
        self.layer_colors = (0..self.layer_count).map(|_| vec![0.0; n * 4]).collect();
        if self.layer_count > 0 {
            self.dirty_glow = true;
        }
        self.built = true;
        self.update(time, ctx);
    }

    /// `update`: re-light a share of the copies and refresh the glow. Call
    /// once a frame; `time` is seconds since the batch was made.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn update(&mut self, time: f64, ctx: &SpriteLightContext<'_>) {
        if !self.built {
            return;
        }
        let n = self.instances.len();
        if self.bobs() && n > 0 {
            self.write_matrices(time);
        }
        if n > 0 {
            let share = (n as f64 / self.relight_every).ceil() as usize;
            for _ in 0..share {
                self.relight(self.cursor, ctx);
                self.cursor = (self.cursor + 1) % n;
            }
        }
        let glow_meshes = usize::from(self.has_glow) + self.layer_count;
        // `!==`: NaN always differs.
        #[allow(clippy::float_cmp)]
        let changed = self.last_glow_level != self.glow_level;
        if glow_meshes > 0 && (self.dirty_glow || changed) {
            let level = js_max(0.0, self.glow_level);
            let write = |colors: &mut [f32], i: usize, g: f64| {
                let g32 = g as f32;
                colors[i * 4] = g32;
                colors[i * 4 + 1] = g32;
                colors[i * 4 + 2] = g32;
                colors[i * 4 + 3] = if g > 0.0 { 1.0 } else { 0.0 };
            };
            for (i, it) in self.instances.iter().enumerate() {
                if self.has_glow {
                    write(&mut self.glow_colors, i, it.glow * level);
                }
                for (k, colors) in self.layer_colors.iter_mut().enumerate() {
                    write(colors, i, it.layers.get(k).copied().unwrap_or(0.0) * level);
                }
            }
            self.glow_enabled = level > 0.0 && self.enabled;
            self.dirty_glow = false;
            self.last_glow_level = self.glow_level;
        }
    }

    /// `writeMatrices`: every copy's matrix at time `t` seconds (the bob's
    /// swell; still copies ignore it).
    fn write_matrices(&mut self, t: f64) {
        let bobs = self.bobs();
        for (i, it) in self.instances.iter().enumerate() {
            let mut p = it.position;
            let mut pitch = 0.0;
            let mut roll = 0.0;
            if bobs {
                let phase = (it.position.x * 0.013 + it.position.z * 0.021) % (PI * 2.0);
                p.y += js_sin(t * 0.9 + phase) * self.bob;
                // Small rocking about the length and the beam, slower than
                // the bob.
                pitch = js_sin(t * 0.63 + phase * 1.7) * 0.012;
                roll = js_sin(t * 0.41 + phase * 0.6) * 0.005;
            }
            let q = Quaternion::rotation_yaw_pitch_roll(it.heading, pitch, roll);
            let s = Vector3::new(it.scale, it.scale * it.stretch, it.scale);
            let m = compose(s, q, p);
            self.matrices[i * 16..i * 16 + 16].copy_from_slice(&m);
        }
    }

    /// `setEnabled`.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        self.glow_enabled = on && self.glow_level > 0.0;
    }

    /// The mesh's `isEnabled()`.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// The glow meshes' `isEnabled()`.
    #[must_use]
    pub const fn glow_enabled(&self) -> bool {
        self.glow_enabled
    }

    /// `relight`.
    #[allow(clippy::cast_possible_truncation)]
    fn relight(&mut self, i: usize, ctx: &SpriteLightContext<'_>) {
        let it = &self.instances[i];
        let mut probe = it.position;
        probe.y += self.light_height * it.scale * it.stretch;
        let (r, g, b) = if let Some(grid) = (ctx.grid)(probe) {
            let to_light = grid_light_direction(grid.direction);
            let up = js_max(0.0, Vector3::dot(to_light, Vector3::new(0.0, 1.0, 0.0)));
            let direct = self.wrap + (1.0 - self.wrap) * up;
            let s = self.grid_scale;
            (
                grid.ambient[0] * s + grid.directional[0] * s * direct,
                grid.ambient[1] * s + grid.directional[1] * s * direct,
                grid.ambient[2] * s + grid.directional[2] * s * direct,
            )
        } else {
            (self.fallback[0], self.fallback[1], self.fallback[2])
        };
        let e = self.exposure;
        self.colors[i * 4] = (r * e) as f32;
        self.colors[i * 4 + 1] = (g * e) as f32;
        self.colors[i * 4 + 2] = (b * e) as f32;
    }

    /// The thin instances' `matrix` buffer, 16 values per copy.
    #[must_use]
    pub fn matrices(&self) -> &[f32] {
        &self.matrices
    }

    /// The thin instances' `color` buffer (each copy's light), 4 values per
    /// copy.
    #[must_use]
    pub fn colors(&self) -> &[f32] {
        &self.colors
    }

    /// The glow mesh's `color` buffer, when there is a glow sheet.
    #[must_use]
    pub fn glow_colors(&self) -> &[f32] {
        &self.glow_colors
    }

    /// Extra glow layer `layer`'s `color` buffer.
    #[must_use]
    pub fn layer_colors(&self, layer: usize) -> &[f32] {
        self.layer_colors.get(layer).map_or(&[], Vec::as_slice)
    }

    fn matrix(&self, i: usize) -> Matrix {
        let mut m = [0.0f32; 16];
        m.copy_from_slice(&self.matrices[i * 16..i * 16 + 16]);
        m
    }

    /// Every copy's slices for `StackPipelines::draw_slices`; none while
    /// disabled or before `build`.
    #[must_use]
    pub fn instances(&self) -> Vec<StackInstance> {
        if !self.enabled || !self.built {
            return Vec::new();
        }
        (0..self.instances.len())
            .map(|i| {
                let c = &self.colors[i * 4..i * 4 + 4];
                let color = [c[0], c[1], c[2], c[3]].map(f64::from);
                stack_instance(&self.matrix(i), [1.0; 3], true, color)
            })
            .collect()
    }

    /// Glow mesh `index`'s copies for `StackPipelines::draw_glow`: 0 is the
    /// `glow` sheet when there is one, then the `glow_layers`, as
    /// `glowMeshes` orders them. Copies without glow (instance alpha 0, which
    /// adds nothing) are left out.
    #[must_use]
    pub fn glow_instances(&self, index: usize) -> Vec<StackInstance> {
        if !self.glow_enabled || !self.enabled || !self.built {
            return Vec::new();
        }
        let colors = if self.has_glow {
            if index == 0 {
                &self.glow_colors
            } else {
                match self.layer_colors.get(index - 1) {
                    Some(c) => c,
                    None => return Vec::new(),
                }
            }
        } else {
            match self.layer_colors.get(index) {
                Some(c) => c,
                None => return Vec::new(),
            }
        };
        (0..self.instances.len())
            .filter(|&i| colors[i * 4 + 3] > 0.0)
            .map(|i| {
                let c = &colors[i * 4..i * 4 + 4];
                stack_instance(
                    &self.matrix(i),
                    [1.0; 3],
                    false,
                    [c[0], c[1], c[2], c[3]].map(f64::from),
                )
            })
            .collect()
    }
}
