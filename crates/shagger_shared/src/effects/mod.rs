//! SHAG `src/engine/effects`: the headless parts of the effects, the ones
//! that need no GPU (settings, the watercolour paper and the texture-space
//! painter). The engine's `effects` module re-exports them and adds the
//! passes.

pub mod wash_tones_plugin;
pub mod watercolor_paper;
pub mod watercolor_post_process;
pub mod watercolor_texture_painter;
