//! SHAG `src/engine/sprites/SpriteEdgePlugin.ts`: edge shading for
//! pixel-art sprites, a dark outline and a rim light.
//!
//! Outline: an opaque art pixel next to a see-through one (in the four
//! neighbouring texels) is darkened, so every sprite gets the dark one-pixel
//! edge that hand-drawn sprites have, whatever the art.
//!
//! Rim light: the light's direction is projected onto the sprite's own plane
//! (art-texel space: right and up), and an opaque pixel whose neighbour one or
//! two texels towards the light is see-through is lit by the rim colour, mixed
//! from its own colour and white. With the light behind the figure, its hair
//! and shoulders glow along the top and the lit side, the back-lit look of
//! HD-2D scenes. Where the rim lights an edge, the outline gives way.
//!
//! Pixel-art anti-aliasing ("sharp bilinear"): with the sheet sampled
//! bilinear, the texture coordinate is pushed to the middle of its texel
//! except within one screen pixel of a texel's border, where it blends. Art
//! pixels then stay square and hard at any screen size, but no art pixel
//! comes out a screen pixel wider than its neighbour, so edges do not crawl
//! as a sprite moves.
//!
//! What changed: the TypeScript is a Babylon material plugin that adds this
//! to a `StandardMaterial`'s shader, with uniforms for a lone sprite and
//! instance attributes for a batch. Here the shading is part of the sprite
//! shader (`sprite.wgsl`, `fs_sprite`), and every sprite, lone or batched,
//! carries its state per instance ([`SpriteEdgeState::instance_values`]).

use shagger_shared::js::{js_max, js_min};

/// `SpriteEdgeState`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteEdgeState {
    /// Outline darkness, 0 = off, 1 = black.
    pub outline: f64,
    /// One texel of the sheet, in UV units.
    pub texel_u: f64,
    pub texel_v: f64,
    /// Rim colour times strength (0 = off), already scaled by the light.
    pub rim_r: f64,
    pub rim_g: f64,
    pub rim_b: f64,
    /// Light direction on the sprite's plane, in texels (right, up);
    /// normalised.
    pub dir_u: f64,
    pub dir_v: f64,
    /// Pixel-art anti-aliasing on (samples the sheet bilinear).
    pub pixel_aa: bool,
}

impl Default for SpriteEdgeState {
    /// The plugin's starting `state`.
    fn default() -> Self {
        Self {
            outline: 0.0,
            texel_u: 1.0 / 256.0,
            texel_v: 1.0 / 256.0,
            rim_r: 0.0,
            rim_g: 0.0,
            rim_b: 0.0,
            dir_u: 0.0,
            dir_v: 1.0,
            pixel_aa: false,
        }
    }
}

impl SpriteEdgeState {
    /// `hardBindForSubMesh`: `spriteEdgeParams` (outline, texel u, texel v,
    /// anti-aliasing), `spriteRim` and `spriteRimDir`, as the uniform
    /// buffer's f32 stores keep them.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn uniforms(&self) -> [[f32; 4]; 3] {
        [
            [
                js_max(0.0, js_min(1.0, self.outline)) as f32,
                self.texel_u as f32,
                self.texel_v as f32,
                if self.pixel_aa { 1.0 } else { 0.0 },
            ],
            [
                js_max(0.0, self.rim_r) as f32,
                js_max(0.0, self.rim_g) as f32,
                js_max(0.0, self.rim_b) as f32,
                0.0,
            ],
            [
                (self.dir_u * self.texel_u) as f32,
                (self.dir_v * self.texel_v) as f32,
                0.0,
                0.0,
            ],
        ]
    }
}
