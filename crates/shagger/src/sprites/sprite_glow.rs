//! SHAG `src/engine/sprites/SpriteGlow.ts`: a soft drop shadow or glow
//! behind a pixel-art sprite: the sprite's own silhouette, grown by `size`
//! art pixels, softened by `blur` and filled with one colour.
//!
//! It is a second quad on the sprite's (so it turns, flips and stretches
//! with it), a little larger and set a hair behind it. Its shader reads the
//! sprite's frame from the same texture and, for each pixel, finds how far
//! the nearest opaque art pixel is (rings of taps out to size + blur); the
//! glow fades from full at `size - blur/2` to nothing at `size + blur/2`.
//! The sprite writes depth, so it hides the glow where it covers it, and the
//! world hides both. `offset_x`/`offset_y` move it (a drop shadow), `pulse`
//! makes it breathe (highlights, pickups).
//!
//! Off unless a game makes one: `LitSprite::set_glow` is the usual way in.
//! Black by default, to set a figure off from the world; any colour works
//! for highlights.
//!
//! What changed: the TypeScript is a Babylon mesh parented to the sprite's,
//! with a `ShaderMaterial`. Here [`SpriteGlow`] keeps the quad and the
//! uniforms, and [`SpriteGlow::instance`] hands them, with the sprite's
//! world matrix, to the glow pipeline (`sprite_glow.wgsl`).

use std::f64::consts::PI;

use shagger_shared::js::{js_cos, js_max, js_min};

use crate::babylon::maths::math_vector::Matrix;

/// `SpriteGlowSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteGlowSettings {
    /// Fill colour (black for a shadow).
    pub color: [f64; 3],
    /// Opacity at the silhouette, 0..1.
    pub opacity: f64,
    /// How far the glow reaches past the silhouette at full strength, art
    /// pixels.
    pub size: f64,
    /// Width of the soft edge, art pixels (0 = hard).
    pub blur: f64,
    /// Shift on the sprite's plane, art pixels (right, up): a drop shadow.
    pub offset_x: f64,
    pub offset_y: f64,
    /// How much the opacity breathes, 0 = steady, 1 = fades fully out and
    /// back.
    pub pulse: f64,
    /// Breaths a second.
    pub pulse_rate: f64,
}

/// `DEFAULT_SPRITE_GLOW`.
pub const DEFAULT_SPRITE_GLOW: SpriteGlowSettings = SpriteGlowSettings {
    color: [0.0, 0.0, 0.0],
    opacity: 0.5,
    size: 1.0,
    blur: 3.0,
    offset_x: 0.0,
    offset_y: 0.0,
    pulse: 0.0,
    pulse_rate: 1.0,
};

impl Default for SpriteGlowSettings {
    fn default() -> Self {
        DEFAULT_SPRITE_GLOW
    }
}

/// `SPRITE_GLOW_MAX_REACH`: the farthest a glow reaches past the
/// silhouette, art pixels (size + blur/2).
pub const SPRITE_GLOW_MAX_REACH: f64 = 12.0;

/// `SpriteGlowHost`: what the glow follows, the sprite's quad and frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteGlowHost {
    /// Quad size in local units.
    pub width: f64,
    pub height: f64,
    /// One frame's size in art pixels.
    pub frame_width: f64,
    pub frame_height: f64,
    /// The whole texture's size in art pixels.
    pub texture_width: f64,
    pub texture_height: f64,
}

/// One glow as the glow pipeline draws it (`sprite_glow.wgsl`): ten vec4s.
pub type SpriteGlowInstance = [[f32; 4]; 10];

/// `SpriteGlow`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpriteGlow {
    pub settings: SpriteGlowSettings,
    host: SpriteGlowHost,
    /// `frame`: u0, v0, u1, v1.
    frame: [f64; 4],
    /// `glow`: opacity now, size, blur, reach.
    glow: [f64; 4],
    shape_key: Option<[f64; 7]>,
    time: f64,
    /// The quad's corners (x, y, z) and UVs, as the mesh's f32 buffers hold
    /// them.
    positions: [f32; 12],
    uvs: [f32; 8],
    /// `texel`: one texel in UV.
    texel: [f64; 2],
    /// `mesh.isVisible`.
    visible: bool,
}

impl SpriteGlow {
    /// `new SpriteGlow(name, scene, host, settings)`: the settings over the
    /// defaults, updated once.
    #[must_use]
    pub fn new(host: SpriteGlowHost, settings: SpriteGlowSettings) -> Self {
        let mut glow = Self {
            settings,
            host,
            frame: [0.0, 0.0, 1.0, 1.0],
            glow: [0.0; 4],
            shape_key: None,
            time: 0.0,
            positions: [0.0; 12],
            uvs: [0.0; 8],
            texel: [0.0; 2],
            visible: true,
        };
        glow.update(0.0, true);
        glow
    }

    /// `setFrame`: the sprite's frame in UV (as its quad's corners: u0, v0
    /// bottom left; u1, v1 top right).
    pub fn set_frame(&mut self, u0: f64, v0: f64, u1: f64, v1: f64) {
        self.frame = [js_min(u0, u1), js_min(v0, v1), js_max(u0, u1), js_max(v0, v1)];
        self.shape_key = None;
    }

    /// `update`: follow the settings; call once a frame. `host_visible` is
    /// the sprite quad's `isVisible`.
    pub fn update(&mut self, dt: f64, host_visible: bool) {
        let s = self.settings;
        let reach = js_min(
            SPRITE_GLOW_MAX_REACH,
            js_max(0.0, s.size) + js_max(0.0, s.blur) / 2.0 + 0.5,
        );
        let key = [
            reach,
            s.offset_x,
            s.offset_y,
            self.frame[0],
            self.frame[1],
            self.frame[2],
            self.frame[3],
        ];
        // The TypeScript compares the key as a string of the numbers.
        if self
            .shape_key
            .is_none_or(|old| old.map(f64::to_bits) != key.map(f64::to_bits))
        {
            self.shape_key = Some(key);
            self.build(reach);
        }
        self.time += dt;
        let breath = if s.pulse > 0.0 {
            s.pulse * 0.5 * (1.0 - js_cos(self.time * s.pulse_rate * PI * 2.0))
        } else {
            0.0
        };
        self.glow = [
            js_max(0.0, js_min(1.0, s.opacity)) * (1.0 - breath),
            js_max(0.0, s.size),
            js_max(0.0, s.blur),
            reach,
        ];
        self.visible = host_visible && self.glow[0] > 0.003;
    }

    /// `build`: the quad, the sprite's grown by the reach, moved by the
    /// offset, set a hair behind.
    #[allow(clippy::cast_possible_truncation)]
    fn build(&mut self, reach: f64) {
        let host = self.host;
        let unit_x = host.width / host.frame_width;
        let unit_y = host.height / host.frame_height;
        let pad_x = reach * unit_x;
        let pad_y = reach * unit_y;
        let ox = self.settings.offset_x * unit_x;
        let oy = self.settings.offset_y * unit_y;
        let half = host.width / 2.0;
        let x0 = -half - pad_x + ox;
        let x1 = half + pad_x + ox;
        let y0 = -pad_y + oy;
        let y1 = host.height + pad_y + oy;
        // Behind the sprite (it faces -Z), by a little of its width.
        let back = js_max(0.5, host.width * 0.03);
        let [u0, v0, u1, v1] = self.frame;
        // UVs of the grown quad: the sprite's frame where the sprite is, the
        // offset undone.
        let du = (u1 - u0) / host.width;
        let dv = (v1 - v0) / host.height;
        let u_at = |x: f64| u0 + (x - ox + half) * du;
        let v_at = |y: f64| v0 + (y - oy) * dv;
        self.positions = [x0, y0, back, x1, y0, back, x1, y1, back, x0, y1, back].map(|v| v as f32);
        self.uvs = [
            u_at(x0),
            v_at(y0),
            u_at(x1),
            v_at(y0),
            u_at(x1),
            v_at(y1),
            u_at(x0),
            v_at(y1),
        ]
        .map(|v| v as f32);
        self.texel = [1.0 / host.texture_width, 1.0 / host.texture_height];
    }

    /// The quad's corners: x, y, z for each of the four (bottom left,
    /// bottom right, top right, top left), in the sprite's local space.
    #[must_use]
    pub fn positions(&self) -> &[f32; 12] {
        &self.positions
    }

    /// The quad's UVs, two per corner.
    #[must_use]
    pub fn uvs(&self) -> &[f32; 8] {
        &self.uvs
    }

    /// The `frame` uniform.
    #[must_use]
    pub fn frame(&self) -> [f64; 4] {
        self.frame
    }

    /// The `glow` uniform: opacity now, size, blur, reach.
    #[must_use]
    pub fn glow(&self) -> [f64; 4] {
        self.glow
    }

    /// The `texel` uniform.
    #[must_use]
    pub fn texel(&self) -> [f64; 2] {
        self.texel
    }

    /// `mesh.isVisible`.
    #[must_use]
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// The glow pipeline's instance: the sprite's world matrix, the quad's
    /// rectangle and UVs, depth behind the sprite and texel size, the frame,
    /// colour and glow. `pixel_aa` samples the sheet bilinear, as the sprite
    /// does with anti-aliasing on.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn instance(&self, world: &Matrix, pixel_aa: bool) -> SpriteGlowInstance {
        let p = &self.positions;
        let uv = &self.uvs;
        let f = self.frame.map(|v| v as f32);
        let g = self.glow.map(|v| v as f32);
        let c = self.settings.color.map(|v| v as f32);
        [
            [world[0], world[1], world[2], world[3]],
            [world[4], world[5], world[6], world[7]],
            [world[8], world[9], world[10], world[11]],
            [world[12], world[13], world[14], world[15]],
            // Local rectangle: x0, y0, x1, y1.
            [p[0], p[1], p[6], p[7]],
            // UVs at those corners.
            [uv[0], uv[1], uv[4], uv[5]],
            [
                p[2],
                self.texel[0] as f32,
                self.texel[1] as f32,
                if pixel_aa { 1.0 } else { 0.0 },
            ],
            f,
            [c[0], c[1], c[2], 0.0],
            g,
        ]
    }
}
