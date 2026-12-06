//! SHAG `src/engine/sprites/LitSpriteBatch.ts`: many still lit sprites in a
//! few draws, the `LitSprite` look (an upright alpha-tested quad turned to
//! the camera, lit from the light grid, with outline, rim light and
//! pixel-art anti-aliasing) for sprites that stay put, such as trees and
//! bushes.
//!
//! Every frame of the sheet in use is one quad drawn once per sprite
//! showing it. Each instance carries its own matrix (turned to the camera,
//! leaning, mirrored), its light (instance colour) and its rim.
//!
//! The light grid is sampled for a share of the sprites each frame
//! (`relight_every`), since still sprites only change light with the clock;
//! the facing term follows the camera every frame.
//!
//! Planar shadows (when no shadow map takes the sprites) are a second quad
//! per frame kind, each instance laid on the ground along the sun with its
//! own opacity.
//!
//! What changed:
//! - The TypeScript fills Babylon thin-instance buffers per frame kind; the
//!   same buffers are kept here ([`Kind`]) and
//!   [`LitSpriteBatch::instances_into`] hands them to the sprite pipelines,
//!   every kind in one draw. Its `InstanceAlphaPlugin` (the shadow's
//!   opacity from the instance colour) is the shadow pipeline's own.
//! - What it reads from Babylon each frame comes in a
//!   [`SpriteLightContext`], as for [`LitSprite`](super::lit_sprite::LitSprite).

use std::collections::HashMap;

use shagger_shared::js::{js_atan2, js_cos, js_hypot, js_max, js_min, js_sin};

use super::lit_sprite::{LitSpriteSheet, SpriteLightContext, fit_sprite_light, grid_light_direction};
use super::sprite_edge_plugin::SpriteEdgeState;
use super::sprite_materials::{SpriteInstance, SpriteShadowInstance};
use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose, from_values, transform_coordinates};

/// `LitSpriteBatchOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LitSpriteBatchOptions {
    /// World units per art pixel at scale 1.
    pub units_per_pixel: f64,
    /// Linear light per light grid byte step (see
    /// `LitSpriteOptions::grid_scale`).
    pub grid_scale: Option<f64>,
    /// Light when the map has no light grid.
    pub fallback: Option<[f64; 3]>,
    /// Planar shadows; off when left out.
    pub shadow: Option<super::lit_sprite::LitSpriteShadow>,
    /// Frames over which every sprite re-samples the light grid once (1 =
    /// every frame).
    pub relight_every: Option<f64>,
}

/// `LitSpriteBatchEntry`: one sprite, where it stands and which frame it
/// shows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitSpriteBatchEntry {
    /// Feet position, Babylon axes.
    pub position: Vector3,
    pub column: i64,
    pub row: i64,
    /// Mirrored horizontally.
    pub flipped: bool,
    /// Size against `units_per_pixel`.
    pub scale: Option<f64>,
}

/// A sprite's state between frames.
#[derive(Debug, Clone)]
struct Sprite {
    position: Vector3,
    flipped: bool,
    scale: f64,
    /// Lean about the feet, radians (wind).
    lean: f64,
    /// Which frame quad draws it, and its instance there.
    kind: usize,
    instance: usize,
    /// Cached grid sample: ambient and directional light (after
    /// grid_scale), towards the light.
    ambient: [f64; 3],
    directional: [f64; 3],
    to_light: Vector3,
    lit: bool,
    sampled: bool,
    /// `light_revision` when it was last sampled.
    revision: Option<u64>,
    /// Occlusion towards the light, 1 = open, eased to its last answer.
    shade: f64,
    shade_target: f64,
    /// Seconds since occlusion was last asked; negative = never.
    shade_age: f64,
}

/// One frame of the sheet as an instanced quad, with its planar shadow
/// quad: the thin-instance buffers.
#[derive(Debug, Clone)]
pub struct Kind {
    pub column: i64,
    pub row: i64,
    pub count: usize,
    pub matrices: Vec<f32>,
    pub colors: Vec<f32>,
    pub rims: Vec<f32>,
    pub rim_dirs: Vec<f32>,
    pub shadow_matrices: Option<Vec<f32>>,
    pub shadow_colors: Option<Vec<f32>>,
    /// The frame's UVs (bottom left, bottom right, top right, top left).
    pub uvs: [f32; 8],
}

const UP: Vector3 = Vector3::new(0.0, 1.0, 0.0);

/// `LitSpriteBatch`.
#[derive(Debug, Clone)]
pub struct LitSpriteBatch {
    /// Overall brightness, to match the sprites to the baked world.
    pub exposure: f64,
    /// How much directional light reaches the back of a quad (0 = Lambert,
    /// 1 = flat).
    pub wrap: f64,
    /// Dark outline (0 = off, 1 = black), rim light (0 = off) and its share
    /// with the light in front.
    pub outline: f64,
    pub rim: f64,
    pub rim_front: f64,
    /// Pixel-art anti-aliasing (samples the sheet bilinear).
    pub pixel_aa: bool,
    /// Planar shadow opacity in full sun; 0 hides them.
    pub shadow_opacity: f64,
    /// Directional light (summed RGB / 3) that counts as full sun for the
    /// shadows.
    pub sun_level: f64,
    /// The direction sunlight travels (Babylon axes, pointing down), for
    /// planar shadows.
    pub shadow_direction: Option<Vector3>,
    /// `None`: the light grid is sampled all the time (a share of the
    /// sprites each frame). A number: a revision of the light (the game
    /// changes it when the light changes); each sprite is sampled once
    /// after each change, then no more.
    pub light_revision: Option<u64>,
    /// The quads' `isVisible && isEnabled()`.
    pub visible: bool,
    pub sheet: LitSpriteSheet,

    sprites: Vec<Sprite>,
    kinds: Vec<Kind>,
    /// The material's edge plugin.
    edges: SpriteEdgeState,
    has_shadow: bool,
    /// Whether the shadow quads draw this frame.
    shadows_visible: bool,
    grid_scale: f64,
    fallback: [f64; 3],
    relight_every: usize,
    width: f64,
    height: f64,
    frame: usize,
    built: bool,
}

impl LitSpriteBatch {
    /// `new LitSpriteBatch(name, sheet, scene, options)`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn new(sheet: LitSpriteSheet, options: &LitSpriteBatchOptions) -> Self {
        Self {
            exposure: 1.0,
            wrap: 0.5,
            outline: 0.0,
            rim: 0.0,
            rim_front: 0.35,
            pixel_aa: false,
            shadow_opacity: options.shadow.map_or(0.0, |s| s.opacity),
            sun_level: options.shadow.and_then(|s| s.sun_level).unwrap_or(0.6),
            shadow_direction: None,
            light_revision: None,
            visible: true,
            sheet,
            sprites: Vec::new(),
            kinds: Vec::new(),
            edges: SpriteEdgeState::default(),
            has_shadow: options.shadow.is_some(),
            shadows_visible: false,
            grid_scale: options.grid_scale.unwrap_or(1.0 / 255.0),
            fallback: options.fallback.unwrap_or([1.0; 3]),
            relight_every: js_max(1.0, options.relight_every.unwrap_or(4.0).floor()) as usize,
            width: sheet.frame_width * options.units_per_pixel,
            height: sheet.frame_height * options.units_per_pixel,
            frame: 0,
            built: false,
        }
    }

    /// `add`: a sprite; call `build` once all are added. Returns its index.
    ///
    /// # Panics
    /// After `build`, as the TypeScript throws.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn add(&mut self, entry: &LitSpriteBatchEntry) -> usize {
        assert!(!self.built, "LitSpriteBatch: add before build");
        let columns = self.sheet.columns as i64;
        self.sprites.push(Sprite {
            position: entry.position,
            flipped: entry.flipped,
            scale: entry.scale.unwrap_or(1.0),
            lean: 0.0,
            kind: (entry.row * columns + entry.column) as usize,
            instance: 0,
            ambient: [0.0; 3],
            directional: [0.0; 3],
            to_light: Vector3::new(0.0, 1.0, 0.0),
            lit: false,
            sampled: false,
            revision: None,
            shade: 1.0,
            shade_target: 1.0,
            shade_age: -1.0,
        });
        self.sprites.len() - 1
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.sprites.len()
    }

    /// `positionOf`: feet position of sprite `index` (Babylon axes).
    #[must_use]
    pub fn position_of(&self, index: usize) -> Vector3 {
        self.sprites[index].position
    }

    /// `setLean`: lean sprite `index` about its feet (radians, in its own
    /// plane).
    pub fn set_lean(&mut self, index: usize, lean: f64) {
        self.sprites[index].lean = lean;
    }

    /// The frame kinds, with their instance buffers.
    #[must_use]
    pub fn kinds(&self) -> &[Kind] {
        &self.kinds
    }

    /// Whether the shadow quads draw this frame.
    #[must_use]
    pub fn shadows_visible(&self) -> bool {
        self.shadows_visible
    }

    /// The material's edge plugin state.
    #[must_use]
    pub fn edges(&self) -> &SpriteEdgeState {
        &self.edges
    }

    /// `build`: make the quads, one kind per frame in use, in the order the
    /// frames first appear.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub fn build(&mut self) {
        if self.built {
            return;
        }
        self.built = true;
        let mut cells: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut by_cell: HashMap<usize, usize> = HashMap::new();
        for (index, sprite) in self.sprites.iter().enumerate() {
            let slot = *by_cell.entry(sprite.kind).or_insert_with(|| {
                cells.push((sprite.kind, Vec::new()));
                cells.len() - 1
            });
            cells[slot].1.push(index);
        }
        let columns = self.sheet.columns as usize;
        for (cell, members) in cells {
            let n = members.len();
            for (i, &index) in members.iter().enumerate() {
                self.sprites[index].instance = i;
                self.sprites[index].kind = self.kinds.len();
            }
            let column = (cell % columns) as i64;
            let row = (cell / columns) as i64;
            let u0 = column as f64 / self.sheet.columns;
            let u1 = (column + 1) as f64 / self.sheet.columns;
            // Textures load with invertY, so v runs from the sheet's bottom
            // row up.
            let v0 = 1.0 - (row + 1) as f64 / self.sheet.rows;
            let v1 = 1.0 - row as f64 / self.sheet.rows;
            self.kinds.push(Kind {
                column,
                row,
                count: n,
                matrices: vec![0.0; 16 * n],
                colors: vec![0.0; 4 * n],
                rims: vec![0.0; 4 * n],
                rim_dirs: vec![0.0; 4 * n],
                shadow_matrices: self.has_shadow.then(|| vec![0.0; 16 * n]),
                shadow_colors: self.has_shadow.then(|| vec![0.0; 4 * n]),
                uvs: [u0, v0, u1, v0, u1, v1, u0, v1].map(|v| v as f32),
            });
        }
    }

    /// `update`: re-light, turn and lean every sprite. Call once a frame;
    /// `eye` is the camera's global position.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn update(&mut self, eye: Vector3, ctx: &mut SpriteLightContext<'_>) {
        if !self.built {
            self.build();
        }
        let frame = self.frame;
        self.frame += 1;
        let every = self.relight_every;
        let sheet = self.sheet;
        let e = &mut self.edges;
        e.texel_u = 1.0 / (sheet.frame_width * sheet.columns);
        e.texel_v = 1.0 / (sheet.frame_height * sheet.rows);
        e.outline = self.outline;
        e.pixel_aa = self.pixel_aa;
        e.rim_r = 0.0;
        e.rim_g = 0.0;
        e.rim_b = 0.0;
        let (texel_u, texel_v) = (e.texel_u, e.texel_v);
        let sun = self.shadow_direction;
        let shadows = sun.is_some_and(|s| s.y < -0.05) && self.shadow_opacity > 0.0 && self.has_shadow;
        let dt = js_min(0.1, ctx.dt);

        for index in 0..self.sprites.len() {
            let p = self.sprites[index].position;
            let yaw = js_atan2(-(eye.x - p.x), -(eye.z - p.z));
            let due = {
                let sprite = &self.sprites[index];
                !sprite.sampled
                    || (index % every == frame % every
                        && (self.light_revision.is_none() || sprite.revision != self.light_revision))
            };
            if due {
                self.resample(index, dt * every as f64, ctx);
                self.sprites[index].revision = self.light_revision;
            }
            let sprite = &self.sprites[index];
            let kind = &mut self.kinds[sprite.kind];
            let i = sprite.instance;
            // The quad faces the camera about the vertical axis.
            let mut facing = Vector3::new(eye.x - p.x, 0.0, eye.z - p.z);
            let length = facing.length();
            if length > 1e-4 {
                facing = facing.scale(1.0 / length);
            }
            let [mut r, mut g, mut b] = self.fallback;
            let (mut rim_r, mut rim_g, mut rim_b) = (0.0, 0.0, 0.0);
            let (mut dir_u, mut dir_v) = (0.0, 1.0);
            if sprite.lit {
                let to_light = sprite.to_light;
                let cos = Vector3::dot(to_light, facing);
                let lambert = js_max(0.0, cos * (1.0 - self.wrap) + self.wrap);
                // Light from above still lights an upright figure a little.
                let top = js_max(0.0, Vector3::dot(to_light, UP)) * 0.35;
                let direct = js_min(1.0, lambert + top) * sprite.shade;
                r = sprite.ambient[0] + sprite.directional[0] * direct;
                g = sprite.ambient[1] + sprite.directional[1] * direct;
                b = sprite.ambient[2] + sprite.directional[2] * direct;
                if self.rim > 0.0 {
                    // The quad's +x in the world (art u runs along it);
                    // mirrored with the sprite.
                    let sign = if sprite.flipped { -1.0 } else { 1.0 };
                    let right = Vector3::new(js_cos(yaw) * sign, 0.0, -js_sin(yaw) * sign);
                    let u = Vector3::dot(to_light, right);
                    let v = to_light.y;
                    let len = js_hypot(&[u, v]);
                    if len >= 1e-3 {
                        dir_u = u / len;
                        dir_v = v / len;
                        // Strongest with the light behind the sprite, as
                        // seen from the camera.
                        let behind = js_max(0.0, -Vector3::dot(to_light, facing));
                        let k = self.rim * (self.rim_front + (1.0 - self.rim_front) * behind) * self.exposure;
                        rim_r = sprite.directional[0] * k;
                        rim_g = sprite.directional[1] * k;
                        rim_b = sprite.directional[2] * k;
                    }
                }
            }
            // The material clamps a LitSprite's emissive light to 1 before
            // the texture.
            let fitted = fit_sprite_light(ctx.keep_hue, r * self.exposure, g * self.exposure, b * self.exposure);
            kind.colors[i * 4..i * 4 + 4].copy_from_slice(&[fitted[0] as f32, fitted[1] as f32, fitted[2] as f32, 1.0]);
            kind.rims[i * 4] = rim_r as f32;
            kind.rims[i * 4 + 1] = rim_g as f32;
            kind.rims[i * 4 + 2] = rim_b as f32;
            kind.rim_dirs[i * 4] = (dir_u * texel_u) as f32;
            kind.rim_dirs[i * 4 + 1] = (dir_v * texel_v) as f32;

            let s = sprite.scale;
            let scaling = Vector3::new(if sprite.flipped { -s } else { s }, s, s);
            let rotation = Quaternion::rotation_yaw_pitch_roll(yaw, 0.0, sprite.lean);
            kind.matrices[i * 16..i * 16 + 16].copy_from_slice(&compose(scaling, rotation, p));

            if let (Some(shadow_matrices), Some(shadow_colors)) = (&mut kind.shadow_matrices, &mut kind.shadow_colors) {
                let light = if sprite.lit {
                    (sprite.directional[0] + sprite.directional[1] + sprite.directional[2]) / 3.0
                } else {
                    1.0
                };
                let opacity = if shadows {
                    self.shadow_opacity * js_min(1.0, (light * sprite.shade) / self.sun_level)
                } else {
                    0.0
                };
                match sun.filter(|_| opacity > 0.01) {
                    Some(sun) => {
                        shadow_matrices[i * 16..i * 16 + 16].copy_from_slice(&shadow_matrix(sprite, sun));
                    }
                    None => shadow_matrices[i * 16..i * 16 + 16].fill(0.0),
                }
                shadow_colors[i * 4 + 3] = opacity as f32;
            }
        }
        self.shadows_visible = shadows && self.visible;
    }

    /// `resample`: the light grid (and occlusion) at the sprite's middle.
    fn resample(&mut self, index: usize, dt: f64, ctx: &mut SpriteLightContext<'_>) {
        let height = self.height;
        let s = self.grid_scale;
        let sprite = &mut self.sprites[index];
        let mut probe = sprite.position;
        probe.y += height * sprite.scale * 0.5;
        let grid = (ctx.grid)(probe);
        sprite.sampled = true;
        sprite.lit = grid.is_some();
        let Some(grid) = grid else {
            return;
        };
        sprite.ambient = [grid.ambient[0] * s, grid.ambient[1] * s, grid.ambient[2] * s];
        sprite.directional = [
            grid.directional[0] * s,
            grid.directional[1] * s,
            grid.directional[2] * s,
        ];
        sprite.to_light = grid_light_direction(grid.direction);
        // Occlusion asked every half second, as LitSprite asks it for a
        // sprite standing still.
        let Some(occlusion) = ctx.occlusion else {
            sprite.shade = 1.0;
            sprite.shade_target = 1.0;
            return;
        };
        if sprite.shade_age < 0.0 || sprite.shade_age > 0.5 {
            sprite.shade_target = js_max(0.0, js_min(1.0, occlusion(probe)));
            if sprite.shade_age < 0.0 {
                sprite.shade = sprite.shade_target;
            }
            sprite.shade_age = (ctx.random)() * 0.1;
        } else {
            sprite.shade_age += dt;
        }
        // Eased as LitSprite eases it, over the frames since the last
        // sample.
        sprite.shade += (sprite.shade_target - sprite.shade) * js_min(1.0, dt * 12.0);
    }

    /// The sprites and their shadows for the sprite pipelines: every kind's
    /// instances, nothing while hidden.
    pub fn instances_into(&self, sprites: &mut Vec<SpriteInstance>, shadows: &mut Vec<SpriteShadowInstance>) {
        if !self.visible || !self.built {
            return;
        }
        let half = self.width / 2.0;
        let rect = [-half, 0.0, half, self.height];
        let [params, _, _] = self.edges.uniforms();
        let smooth = if self.pixel_aa { 1.0 } else { 0.0 };
        for kind in &self.kinds {
            let uv = &kind.uvs;
            for i in 0..kind.count {
                let mut world: Matrix = [0.0; 16];
                world.copy_from_slice(&kind.matrices[i * 16..i * 16 + 16]);
                let c = &kind.colors[i * 4..i * 4 + 4];
                let rim = &kind.rims[i * 4..i * 4 + 4];
                let rim_dir = &kind.rim_dirs[i * 4..i * 4 + 4];
                let instance = super::sprite_materials::sprite_instance(
                    &world,
                    [f64::from(c[0]), f64::from(c[1]), f64::from(c[2]), f64::from(c[3])],
                    Some([
                        params,
                        [rim[0], rim[1], rim[2], 0.0],
                        [rim_dir[0], rim_dir[1], 0.0, 0.0],
                    ]),
                    uv,
                    rect,
                );
                sprites.push(instance);
            }
            let (Some(matrices), Some(colors)) = (&kind.shadow_matrices, &kind.shadow_colors) else {
                continue;
            };
            if !self.shadows_visible {
                continue;
            }
            for i in 0..kind.count {
                let opacity = colors[i * 4 + 3];
                if opacity.is_nan() || opacity <= 0.01 {
                    continue;
                }
                let mut m: Matrix = [0.0; 16];
                m.copy_from_slice(&matrices[i * 16..i * 16 + 16]);
                #[allow(clippy::cast_possible_truncation)]
                let corner = |x: f64, y: f64| {
                    let p = transform_coordinates(Vector3::new(x, y, 0.0), &m);
                    [p.x as f32, p.y as f32, p.z as f32]
                };
                let [a, b, c, d] = [
                    corner(-half, 0.0),
                    corner(half, 0.0),
                    corner(half, self.height),
                    corner(-half, self.height),
                ];
                shadows.push([
                    [a[0], a[1], a[2], opacity],
                    [b[0], b[1], b[2], smooth],
                    [c[0], c[1], c[2], 0.0],
                    [d[0], d[1], d[2], 0.0],
                    [uv[0], uv[1], uv[4], uv[5]],
                ]);
            }
        }
    }
}

/// `shadowMatrix`: the planar shadow, the frame quad laid on the ground
/// along the sun, as `LitSprite` lays it.
fn shadow_matrix(sprite: &Sprite, sun: Vector3) -> Matrix {
    let s = sprite.scale;
    // Ground offset of the top per unit of local height, along the sun's
    // horizontal travel.
    let along = js_min(4.0, 1.0 / -sun.y);
    let horizontal = js_hypot(&[sun.x, sun.z]);
    let horizontal = if horizontal == 0.0 || horizontal.is_nan() {
        1.0
    } else {
        horizontal
    };
    // Across the sun per unit of local width; mirrored with the sprite.
    let mut cx = -sun.z / horizontal;
    let mut cz = sun.x / horizontal;
    if sprite.flipped {
        cx = -cx;
        cz = -cz;
    }
    let Vector3 { x, y, z } = sprite.position;
    // Local x runs across, local y (height) along the sun, local z lifts off
    // the ground.
    from_values([
        cx * s,
        0.0,
        cz * s,
        0.0,
        sun.x * along * s,
        0.0,
        sun.z * along * s,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        x,
        y + 0.5,
        z,
        1.0,
    ])
}
