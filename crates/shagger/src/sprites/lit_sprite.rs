//! SHAG `src/engine/sprites/LitSprite.ts`: a lit pixel-art sprite for BSP
//! maps, an upright, alpha-tested quad that turns about its vertical axis to
//! face the camera (the HD-2D "paper figure"), sampled nearest, and lit from
//! the map's light grid.
//!
//! Lighting: every frame the sprite samples the BSP light grid at its middle
//! (trilinear over the grid) and shades itself with the grid's ambient plus
//! its directional light, half-Lambert against the quad's facing, so a sprite
//! walking past a lamp warms up and one in a house's shadow darkens. The
//! colour is the sprite's own (the material's emissive term with scene
//! lighting off in the TypeScript), so the sprite looks the same whatever
//! lights the scene has.
//!
//! Alpha test rather than blend: the quad writes depth and sorts correctly
//! with the world.
//!
//! Shadow: the sprite lays its own silhouette on the ground along the sun (a
//! planar projected shadow), faded out where the light grid says the sun does
//! not reach. It is exact on flat ground and only approximate on steps and
//! walls.
//!
//! What changed:
//! - The TypeScript's statics (`LitSprite.keepHue`, `gridSource`,
//!   `occlusion`) and what it reads from Babylon each frame (the engine's
//!   delta time, `Math.random`, `BspManager`'s light grid) come in a
//!   [`SpriteLightContext`] instead.
//! - The sprite keeps its state; [`LitSprite::instance`],
//!   [`LitSprite::shadow_instance`] and [`LitSprite::glow_instance`] hand it
//!   to the sprite pipelines ([`super::sprite_materials`]) in place of the
//!   Babylon meshes and materials. The edge plugin is always in the shader;
//!   off (`edges` unset) its state is zero, which shades nothing.

use std::f64::consts::PI;

use shagger_shared::js::{js_atan2, js_cos, js_hypot, js_max, js_min, js_sin};

use super::sprite_edge_plugin::SpriteEdgeState;
use super::sprite_glow::{DEFAULT_SPRITE_GLOW, SpriteGlow, SpriteGlowHost, SpriteGlowInstance, SpriteGlowSettings};
use super::sprite_materials::{FrameSheet, SpriteInstance, SpriteShadowInstance, sprite_instance};
use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose};
use crate::loader::bsp::light_grid_sampling::LightSample;

/// `LitSpriteSheet`: a sprite sheet, a grid of equal frames in one texture.
pub type LitSpriteSheet = FrameSheet;

/// `LitSpriteOptions.shadow`: a projected sun shadow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitSpriteShadow {
    /// Opacity of a shadow in full sun.
    pub opacity: f64,
    /// Directional light (after `grid_scale`, summed over RGB / 3) that
    /// counts as full sun: the shadow fades out where the grid's directional
    /// light is weaker, in the shade of a house, so shadows do not stack.
    pub sun_level: Option<f64>,
}

/// `LitSpriteOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LitSpriteOptions {
    /// World units per art pixel.
    pub units_per_pixel: f64,
    /// Linear light per light grid byte step: q3map2 grids store light at
    /// 0..255 for 0..1, so 1/255 there; a grid written at half range (0..255
    /// for 0..2) uses 2/255.
    pub grid_scale: Option<f64>,
    /// Overall brightness, to match the sprite to the baked world.
    pub exposure: Option<f64>,
    /// How much of the directional light reaches the back of the quad (0 =
    /// Lambert, 1 = flat).
    pub wrap: Option<f64>,
    /// Light when the map has no light grid.
    pub fallback: Option<[f64; 3]>,
    /// A projected sun shadow (see `shadow_direction`); off when left out.
    pub shadow: Option<LitSpriteShadow>,
}

/// What a sprite reads besides itself when it re-lights: the TypeScript's
/// statics and globals.
pub struct SpriteLightContext<'a> {
    /// `LitSprite.keepHue`: keep the light's colour when it is brighter than
    /// the sprite shows (see [`fit_sprite_light`]).
    pub keep_hue: bool,
    /// The light grid at a point (Babylon axes): `LitSprite.gridSource`, or
    /// else `BspManager.getLightingInto`, the loaded map's grid
    /// ([`bsp_light_grid`]). `None` where there is none.
    pub grid: &'a dyn Fn(Vector3) -> Option<LightSample>,
    /// `LitSprite.occlusion`: crisp shade for sprites. Given a point in the
    /// middle of the figure, how much of the grid's directional light
    /// reaches it (1 = all). Asked again when the figure moves a few units
    /// or every half second; `None` = off.
    pub occlusion: Option<&'a dyn Fn(Vector3) -> f64>,
    /// The frame's time in seconds (the engine's `getDeltaTime() / 1000`).
    pub dt: f64,
    /// `Math.random`: spreads the occlusion queries over frames.
    pub random: &'a mut dyn FnMut() -> f64,
}

/// `BspManager.getLightingInto`: the map's light grid at a point in Babylon
/// axes (x, y up, z), sampled in Q3 axes.
pub fn bsp_light_grid(bsp: &shagger_shared::bsp::bsp_loader::BspFile) -> impl Fn(Vector3) -> Option<LightSample> + '_ {
    move |p| crate::loader::bsp::light_grid_sampling::sample_light_grid(bsp, p.x, p.z, p.y)
}

const UP: Vector3 = Vector3::new(0.0, 1.0, 0.0);

/// `fitSpriteLight`: bring a sprite's light into the 0..1 its material can
/// show. With `keep_hue` a light brighter than 1 is scaled down as a whole,
/// so warm sunlight stays warm; otherwise each channel is cut at 1, which
/// turns strong coloured light white and shows the art unlit.
#[must_use]
pub fn fit_sprite_light(keep_hue: bool, r: f64, g: f64, b: f64) -> [f64; 3] {
    let top = if keep_hue { js_max(js_max(r, g), b) } else { 0.0 };
    if top > 1.0 {
        [r / top, g / top, b / top]
    } else {
        [js_min(1.0, r), js_min(1.0, g), js_min(1.0, b)]
    }
}

/// The direction towards the grid's directional light, Babylon axes, from
/// its Q3 direction bytes (longitude from +Z, then latitude around Z).
#[must_use]
pub fn grid_light_direction(direction: [u8; 2]) -> Vector3 {
    let longitude = (f64::from(direction[0]) / 256.0) * PI * 2.0;
    let latitude = (f64::from(direction[1]) / 256.0) * PI * 2.0;
    let sin_longitude = js_sin(longitude);
    // Q3 (x, y, z) to Babylon (x, z, y).
    Vector3::new(
        js_cos(latitude) * sin_longitude,
        js_cos(longitude),
        js_sin(latitude) * sin_longitude,
    )
}

/// `LitSprite`.
#[derive(Debug, Clone)]
pub struct LitSprite {
    pub sheet: LitSpriteSheet,
    pub width: f64,
    pub height: f64,
    /// The sampled light, before exposure; for probes and debugging.
    pub light: [f64; 3],
    /// Feet position in Babylon space (`mesh.position`).
    pub position: Vector3,
    /// `mesh.isVisible && mesh.isEnabled()`.
    pub visible: bool,
    /// Shadow opacity in full sun; 0 hides it.
    pub shadow_opacity: f64,
    /// Directional light (summed RGB / 3) that counts as full sun for the
    /// shadow.
    pub sun_level: f64,
    /// The direction sunlight travels (Babylon axes, pointing down). With a
    /// shadow option set, the sprite lays its silhouette on the ground along
    /// it.
    pub shadow_direction: Option<Vector3>,
    /// How much directional light reaches the back of the quad (0 = Lambert,
    /// 1 = flat).
    pub wrap: f64,
    pub exposure: f64,
    /// Dark outline on the art's edge (0 = off, 1 = black) and rim light
    /// from the light grid's directional light (0 = off).
    pub outline: f64,
    pub rim: f64,
    /// Rim light when the light is in front of the figure, as a share of its
    /// strength from behind.
    pub rim_front: f64,
    /// Pixel-art anti-aliasing: art pixels stay square and hard at any
    /// screen size without crawling (see `sprite_edge_plugin`). Samples the
    /// sheet bilinear.
    pub pixel_aa: bool,
    /// A soft shadow or glow behind the sprite; `None` until `set_glow`.
    pub glow: Option<SpriteGlow>,

    /// `mesh.rotation.y`.
    rotation_y: f64,
    /// `mesh.scaling.x` is -1.
    flipped: bool,
    /// The material's emissive colour: the light the art is shown in.
    emissive: [f64; 3],
    /// Whether the last `update_lighting` found the grid.
    lit: bool,
    shade: f64,
    shade_target: f64,
    shade_at: Vector3,
    shade_age: f64,
    to_light: Vector3,
    facing: Vector3,
    uvs: [f32; 8],
    shadow_positions: [f32; 12],
    has_shadow: bool,
    shadow_visible: bool,
    /// The shadow material's `alpha`.
    shadow_alpha: f64,
    column: i64,
    row: i64,
    grid_scale: f64,
    fallback: [f64; 3],
    edges: Option<SpriteEdgeState>,
}

impl LitSprite {
    /// `new LitSprite(name, sheet, scene, options)`.
    #[must_use]
    pub fn new(sheet: LitSpriteSheet, options: &LitSpriteOptions) -> Self {
        let mut sprite = Self {
            sheet,
            width: sheet.frame_width * options.units_per_pixel,
            height: sheet.frame_height * options.units_per_pixel,
            light: [1.0; 3],
            position: Vector3::zero(),
            visible: true,
            shadow_opacity: options.shadow.map_or(0.0, |s| s.opacity),
            sun_level: options.shadow.and_then(|s| s.sun_level).unwrap_or(0.6),
            shadow_direction: None,
            wrap: options.wrap.unwrap_or(0.5),
            exposure: options.exposure.unwrap_or(1.0),
            outline: 0.0,
            rim: 0.0,
            rim_front: 0.35,
            pixel_aa: false,
            glow: None,
            rotation_y: 0.0,
            flipped: false,
            emissive: [1.0; 3],
            lit: false,
            shade: 1.0,
            shade_target: 1.0,
            shade_at: Vector3::new(f64::NAN, 0.0, 0.0),
            shade_age: 0.0,
            to_light: Vector3::zero(),
            facing: Vector3::zero(),
            uvs: [0.0; 8],
            shadow_positions: [0.0; 12],
            has_shadow: options.shadow.is_some(),
            shadow_visible: true,
            shadow_alpha: 1.0,
            column: -1,
            row: -1,
            grid_scale: options.grid_scale.unwrap_or(1.0 / 255.0),
            fallback: options.fallback.unwrap_or([1.0; 3]),
            edges: None,
        };
        sprite.set_frame(0, 0);
        sprite
    }

    #[must_use]
    pub fn frame_column(&self) -> i64 {
        self.column
    }

    #[must_use]
    pub fn frame_row(&self) -> i64 {
        self.row
    }

    /// `setFrame`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn set_frame(&mut self, column: i64, row: i64) {
        if column == self.column && row == self.row {
            return;
        }
        self.column = column;
        self.row = row;
        let (columns, rows) = (self.sheet.columns, self.sheet.rows);
        let u0 = column as f64 / columns;
        let u1 = (column + 1) as f64 / columns;
        // Textures load with invertY, so v runs from the sheet's bottom row
        // up.
        let v0 = 1.0 - (row + 1) as f64 / rows;
        let v1 = 1.0 - row as f64 / rows;
        self.uvs = [u0, v0, u1, v0, u1, v1, u0, v1].map(|v| v as f32);
        if let Some(glow) = &mut self.glow {
            glow.set_frame(u0, v0, u1, v1);
        }
    }

    /// The quad's UVs, two per corner (bottom left, bottom right, top
    /// right, top left), as its f32 buffer holds them.
    #[must_use]
    pub fn uvs(&self) -> &[f32; 8] {
        &self.uvs
    }

    /// `setGlow(settings)`: a soft shadow or glow behind the sprite, made
    /// with the default settings and then changed by `settings`; it follows
    /// the frame and breathes with `update_lighting`.
    pub fn set_glow(&mut self, settings: impl FnOnce(&mut SpriteGlowSettings)) -> &mut SpriteGlow {
        let sheet = self.sheet;
        let (width, height) = (self.width, self.height);
        let uvs = self.uvs;
        let glow = self.glow.get_or_insert_with(|| {
            let mut glow = SpriteGlow::new(
                SpriteGlowHost {
                    width,
                    height,
                    frame_width: sheet.frame_width,
                    frame_height: sheet.frame_height,
                    texture_width: sheet.frame_width * sheet.columns,
                    texture_height: sheet.frame_height * sheet.rows,
                },
                DEFAULT_SPRITE_GLOW,
            );
            glow.set_frame(
                f64::from(uvs[0]),
                f64::from(uvs[1]),
                f64::from(uvs[4]),
                f64::from(uvs[5]),
            );
            glow
        });
        settings(&mut glow.settings);
        glow
    }

    /// `setGlow(null)`: takes the glow away.
    pub fn clear_glow(&mut self) {
        self.glow = None;
    }

    /// `setFlipped`: mirror the sprite horizontally (a figure walking the
    /// other way).
    pub fn set_flipped(&mut self, flipped: bool) {
        self.flipped = flipped;
    }

    #[must_use]
    pub fn flipped(&self) -> bool {
        self.flipped
    }

    /// `mesh.rotation.y`: the turn towards the camera.
    #[must_use]
    pub fn rotation_y(&self) -> f64 {
        self.rotation_y
    }

    /// The light the art is shown in (the material's `emissiveColor`).
    #[must_use]
    pub fn emissive(&self) -> [f64; 3] {
        self.emissive
    }

    /// The edge plugin's state, once outline, rim or anti-aliasing has been
    /// on.
    #[must_use]
    pub fn edges(&self) -> Option<&SpriteEdgeState> {
        self.edges.as_ref()
    }

    /// The shadow quad's corners (x, y, z each), as its f32 buffer holds
    /// them.
    #[must_use]
    pub fn shadow_positions(&self) -> &[f32; 12] {
        &self.shadow_positions
    }

    /// Whether the shadow draws (`isVisible`), and its opacity.
    #[must_use]
    pub fn shadow_state(&self) -> (bool, f64) {
        (self.has_shadow && self.shadow_visible, self.shadow_alpha)
    }

    /// `updateShade`: the occlusion at `probe`, asked again when due, eased
    /// over a few frames.
    fn update_shade(&mut self, probe: Vector3, ctx: &mut SpriteLightContext<'_>) -> f64 {
        let Some(occlusion) = ctx.occlusion else {
            self.shade = 1.0;
            self.shade_target = 1.0;
            return 1.0;
        };
        let dt = js_min(0.1, ctx.dt);
        self.shade_age += dt;
        // Not within 3 units (NaN at first counts as far).
        let moved = Vector3::distance_squared(probe, self.shade_at);
        if moved.is_nan() || moved >= 9.0 || self.shade_age > 0.5 {
            self.shade_at = probe;
            self.shade_age = (ctx.random)() * 0.1;
            self.shade_target = js_max(0.0, js_min(1.0, occlusion(probe)));
        }
        self.shade += (self.shade_target - self.shade) * js_min(1.0, dt * 12.0);
        self.shade
    }

    /// `lightDirection`: towards the grid's directional light at the sprite
    /// (world space), or `None` without a grid.
    #[must_use]
    pub fn light_direction(&self) -> Option<Vector3> {
        self.lit.then_some(self.to_light)
    }

    /// `updateLighting`: re-light from the light grid. Call once a frame,
    /// after moving. `eye` is the camera's global position.
    pub fn update_lighting(&mut self, eye: Vector3, ctx: &mut SpriteLightContext<'_>) {
        // Face the camera about the vertical axis (the quad's front is -Z).
        let dx = eye.x - self.position.x;
        let dz = eye.z - self.position.z;
        self.rotation_y = js_atan2(-dx, -dz);
        let visible = self.visible;
        if let Some(glow) = &mut self.glow {
            glow.update(js_min(0.1, ctx.dt), visible);
        }
        let mut probe = self.position;
        probe.y += self.height * 0.5;
        let grid = (ctx.grid)(probe);
        self.lit = grid.is_some();
        if let Some(grid) = &grid {
            self.to_light = grid_light_direction(grid.direction);
            // The quad faces the camera about the vertical axis.
            self.facing = eye.subtract(self.position);
            self.facing.y = 0.0;
            let length = self.facing.length();
            if length > 1e-4 {
                self.facing = self.facing.scale(1.0 / length);
            }
            let cos = Vector3::dot(self.to_light, self.facing);
            let lambert = js_max(0.0, cos * (1.0 - self.wrap) + self.wrap);
            // Light from above still lights an upright figure a little.
            let top = js_max(0.0, Vector3::dot(self.to_light, UP)) * 0.35;
            let direct = js_min(1.0, lambert + top) * self.update_shade(probe, ctx);
            let s = self.grid_scale;
            self.light = [
                grid.ambient[0] * s + grid.directional[0] * s * direct,
                grid.ambient[1] * s + grid.directional[1] * s * direct,
                grid.ambient[2] * s + grid.directional[2] * s * direct,
            ];
        } else {
            self.light = self.fallback;
        }
        let e = self.exposure;
        self.emissive = fit_sprite_light(ctx.keep_hue, self.light[0] * e, self.light[1] * e, self.light[2] * e);
        if self.outline > 0.0 || self.rim > 0.0 || self.pixel_aa || self.edges.is_some() {
            self.update_edges(grid.as_ref());
        }
        if self.has_shadow {
            let sun = grid.as_ref().map_or(1.0, |g| {
                (g.directional[0] + g.directional[1] + g.directional[2]) * (self.grid_scale / 3.0)
            });
            self.update_shadow(js_min(1.0, (sun * self.shade) / self.sun_level));
        }
    }

    /// `updateEdges`: outline and rim light, the grid's light projected onto
    /// the sprite's plane.
    fn update_edges(&mut self, grid: Option<&LightSample>) {
        let sheet = self.sheet;
        let e = self.edges.get_or_insert_with(SpriteEdgeState::default);
        e.texel_u = 1.0 / (sheet.frame_width * sheet.columns);
        e.texel_v = 1.0 / (sheet.frame_height * sheet.rows);
        e.outline = self.outline;
        e.pixel_aa = self.pixel_aa;
        let Some(grid) = grid.filter(|_| self.rim > 0.0) else {
            e.rim_r = 0.0;
            e.rim_g = 0.0;
            e.rim_b = 0.0;
            return;
        };
        // The quad's +x in the world (art u runs along it); mirrored with the
        // sprite.
        let angle = self.rotation_y;
        let sign = if self.flipped { -1.0 } else { 1.0 };
        let right = Vector3::new(js_cos(angle) * sign, 0.0, -js_sin(angle) * sign);
        let u = Vector3::dot(self.to_light, right);
        let v = Vector3::dot(self.to_light, UP);
        let length = js_hypot(&[u, v]);
        if length < 1e-3 {
            e.rim_r = 0.0;
            e.rim_g = 0.0;
            e.rim_b = 0.0;
            return;
        }
        e.dir_u = u / length;
        e.dir_v = v / length;
        // Strongest with the light behind the figure, as seen from the
        // camera.
        let behind = js_max(0.0, -Vector3::dot(self.to_light, self.facing));
        let k = self.rim * (self.rim_front + (1.0 - self.rim_front) * behind) * self.grid_scale * self.exposure;
        e.rim_r = grid.directional[0] * k;
        e.rim_g = grid.directional[1] * k;
        e.rim_b = grid.directional[2] * k;
    }

    /// `updateShadow`: lay the silhouette on the ground, a card across the
    /// sun, flattened along it.
    #[allow(clippy::cast_possible_truncation)]
    fn update_shadow(&mut self, sun: f64) {
        let Some(direction) = self.shadow_direction.filter(|d| {
            // The TypeScript's early return, negated (NaN passes it).
            let low = |v: f64, limit: f64| v.is_nan() || v > limit;
            (d.y.is_nan() || d.y <= -0.05) && low(sun, 0.01) && low(self.shadow_opacity, 0.0)
        }) else {
            self.shadow_visible = false;
            return;
        };
        self.shadow_visible = self.visible;
        self.shadow_alpha = self.shadow_opacity * sun;
        // Ground offset of the sprite's top, along the sun's horizontal
        // travel.
        let along = js_min(4.0, 1.0 / -direction.y) * self.height;
        let horizontal = js_hypot(&[direction.x, direction.z]);
        let horizontal = if horizontal == 0.0 || horizontal.is_nan() {
            1.0
        } else {
            horizontal
        };
        let ax = direction.x * along;
        let az = direction.z * along;
        // Across the sun, half the sprite wide; mirrored with the sprite.
        let mut cx = -direction.z / horizontal;
        let mut cz = direction.x / horizontal;
        if self.flipped {
            cx = -cx;
            cz = -cz;
        }
        cx *= self.width / 2.0;
        cz *= self.width / 2.0;
        let Vector3 { x, y, z } = self.position;
        let lift = y + 0.5;
        self.shadow_positions = [
            x - cx,
            lift,
            z - cz,
            x + cx,
            lift,
            z + cz,
            x + cx + ax,
            lift,
            z + cz + az,
            x - cx + ax,
            lift,
            z - cz + az,
        ]
        .map(|v| v as f32);
    }

    /// The quad's world matrix, as Babylon composes it from the mesh's
    /// scaling (x mirrored when flipped), rotation and position.
    #[must_use]
    pub fn world_matrix(&self) -> Matrix {
        let scaling = Vector3::new(if self.flipped { -1.0 } else { 1.0 }, 1.0, 1.0);
        compose(
            scaling,
            Quaternion::rotation_yaw_pitch_roll(self.rotation_y, 0.0, 0.0),
            self.position,
        )
    }

    /// The sprite for the sprite pipeline; `None` when hidden.
    #[must_use]
    pub fn instance(&self) -> Option<SpriteInstance> {
        if !self.visible {
            return None;
        }
        let half = self.width / 2.0;
        let edges = self.edges.map(|e| e.uniforms());
        Some(sprite_instance(
            &self.world_matrix(),
            [self.emissive[0], self.emissive[1], self.emissive[2], 1.0],
            edges,
            &self.uvs,
            [-half, 0.0, half, self.height],
        ))
    }

    /// The planar shadow for the shadow pipeline; `None` when it does not
    /// draw.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn shadow_instance(&self) -> Option<SpriteShadowInstance> {
        let (visible, alpha) = self.shadow_state();
        if !visible {
            return None;
        }
        let p = &self.shadow_positions;
        let uv = &self.uvs;
        Some([
            [p[0], p[1], p[2], alpha as f32],
            [p[3], p[4], p[5], 0.0],
            [p[6], p[7], p[8], 0.0],
            [p[9], p[10], p[11], 0.0],
            [uv[0], uv[1], uv[4], uv[5]],
        ])
    }

    /// The glow for the glow pipeline; `None` without one or while it is
    /// hidden.
    #[must_use]
    pub fn glow_instance(&self) -> Option<SpriteGlowInstance> {
        let glow = self.glow.as_ref().filter(|g| g.visible())?;
        Some(glow.instance(&self.world_matrix(), self.pixel_aa))
    }
}
