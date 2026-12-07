//! SHAG `src/engine/sprites`: pixel-art sprites for HD-2D scenes on BSP
//! maps.
//!
//! - [`lit_sprite`]: one upright paper figure lit from the light grid, with
//!   its planar shadow, outline, rim light and glow.
//! - [`lit_sprite_batch`]: many still lit sprites (trees, bushes) in one
//!   draw.
//! - [`scatter_sprites`]: thousands of small ground items (grass, litter).
//! - [`sprite_edge_plugin`], [`sprite_glow`]: the outline, rim light,
//!   pixel-art anti-aliasing and soft glow.
//! - [`sprite_materials`]: the sheets, and the GPU pipelines all of them
//!   draw with ([`sprite_materials::SpritePipelines`]).
//! - [`stacked_sprite`], [`stack_batch`], [`voxel_grid`]: sprite stacks,
//!   solid-looking objects drawn as piles of pixel slices (cars, trams,
//!   aircraft, lamps), one at a time or many still ones in one draw, and
//!   the voxel models baked into their sheets.
//! - [`rig`], [`rig_sprite`]: pixel people drawn on the CPU from a
//!   skeleton clip and shown on a lit sprite.
//! - [`walk_mask`]: where small walkers (critters) may go.
//! - [`critter_sprites`]: birds, strays, rats and paper that live in a map
//!   and react to the player, in one mesh and one draw.
//! - [`model_sprite`]: a 3D model captured small each frame through its own
//!   orthographic camera and shown as a pixel-art lit sprite.
//!
//! Nothing here runs or draws unless a game makes it, so a game without
//! sprites renders as before.

pub mod critter_sprites;
pub mod lit_sprite;
pub mod lit_sprite_batch;
pub mod model_sprite;
pub mod rig;
pub mod rig_sprite;
pub mod scatter_sprites;
pub mod sprite_edge_plugin;
pub mod sprite_glow;
pub mod sprite_materials;
pub mod stack_batch;
pub mod stacked_sprite;
pub mod voxel_grid;
pub mod walk_mask;
