//! SHAG `src/engine/rendering/TextureSampling.ts`: switch the image
//! textures of the world's surfaces to nearest-neighbour sampling and back.
//! With `r_picmip` this gives the "picmipped" pixel look: the texture loads
//! smaller and each texel is drawn as a hard square instead of a blurred
//! one. Lightmaps keep their filtering, so light stays smooth across the
//! blocky texels.
//!
//! What changed: the TypeScript changes the sampling mode of any materials'
//! textures, remembering each one's mode for `restore`. Here the world
//! renderer keeps every surface's bind group twice, with its usual sampler
//! and with a nearest one, and [`TextureSampling`] picks which draws
//! ([`WorldRenderer::set_image_sampling`]). Sprite sheets choose their own
//! sampling (`sprites::sprite_materials`).

use super::world_renderer::WorldRenderer;

/// How the world's images sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageSampling {
    /// As loaded: trilinear, with `r_anisotropy`.
    #[default]
    Default,
    /// `NEAREST_TEXELS`: mag, min and mip all nearest, hard texels near and
    /// far.
    NearestTexels,
}

/// `TextureSampling`: remembers the mode it found, for `restore`.
#[derive(Debug, Default)]
pub struct TextureSampling {
    original: Option<ImageSampling>,
}

impl TextureSampling {
    /// `apply`: set `mode` on the world's images, remembering the mode they
    /// had first. Returns whether anything changed.
    pub fn apply(&mut self, world: &mut WorldRenderer, mode: ImageSampling) -> bool {
        let current = world.image_sampling();
        self.original.get_or_insert(current);
        world.set_image_sampling(mode);
        current != mode
    }

    /// `restore`: put the images back to the mode `apply` first found.
    pub fn restore(&mut self, world: &mut WorldRenderer) {
        if let Some(mode) = self.original.take() {
            world.set_image_sampling(mode);
        }
    }

    /// `forget`: drop the remembered mode without touching anything (after
    /// a map unload).
    pub fn forget(&mut self) {
        self.original = None;
    }
}
