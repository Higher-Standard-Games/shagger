//! Port of SHAG `src/engine/lighting/PixelConeLight.ts`: a hand-held cone
//! light (a flashlight, a lantern's beam) drawn as pixel art in a
//! full-screen pass, so it lights everything that writes depth the same
//! way: map brushes, sprites, sprite stacks and models.
//!
//! The pass rebuilds each pixel's world position from camera-space depth and:
//!
//!  1. Snaps it to a world grid `pixel` units wide (the art's texels), so the
//!     light lands in whole texels and its edge steps instead of sliding.
//!  2. Takes the surface's facing from the depth of the pixels round it.
//!  3. Lights it by the cone (soft inner and outer angle), the distance
//!     (falls to nothing at `range`) and its facing to the lamp, plus a small
//!     round spill near the lamp, so the holder's feet are never black.
//!  4. Shadows it by marching from the texel to the lamp through the depth
//!     map: anything drawn in front of that line within `thickness` blocks
//!     the light (walls, crates, people), so a beam stops at a wall.
//!  5. Steps the light into `bands` levels with an ordered 4x4 dither laid on
//!     the surface's own texel grid (anchored to the world, so it does not
//!     swim as the camera follows), and colours each band from `edge_color`
//!     (the dim outer rings) to `core_color` (the hot middle).
//!  6. Adds it to the picture as reflected light: the pixel's own colour
//!     times `gain`, plus `lift` of the band colour so black stays visible.
//!     Pixels already bright (daylight, a lit lamp) take less of it.
//!
//! A small glow at the lamp's head marks where the light comes from.
//!
//! What changed: `CONE_LIGHT_GLSL` is [`CONE_LIGHT_WGSL`], appended to the
//! diorama pass's shader; the settings and `applyConeLight`'s numbers are
//! `shagger_shared::lighting::pixel_cone_light`, re-exported here, and the
//! diorama pass hands the camera's view matrix as `coneView` itself.

pub use shagger_shared::lighting::pixel_cone_light::*;

/// `CONE_LIGHT_GLSL`: `cone_lit(color, z, uv, frag)`, the colour with the
/// lamp's light added. See the file for what the including pass provides.
pub const CONE_LIGHT_WGSL: &str = include_str!("pixel_cone_light.wgsl");
