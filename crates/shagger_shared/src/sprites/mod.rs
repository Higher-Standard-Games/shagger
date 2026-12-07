//! The headless part of SHAG `src/engine/sprites`: what builds and draws
//! sprite pictures on the CPU, shared by the engine and offline tools.
//! `shagger::sprites` re-exports each at its engine path.

pub mod rig;
pub mod voxel_grid;
pub mod walk_mask;
