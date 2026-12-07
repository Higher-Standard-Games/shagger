//! SHAG `src/engine/effects`: the headless parts of the effects, the ones
//! that need no GPU (settings, the uniform numbers, grade profiles, the
//! watercolour paper and the texture-space painter). The engine's `effects` module re-exports them and adds the
//! passes.

pub mod diorama_post_process;
pub mod flutter;
pub mod grade_profiles;
pub mod ink_post_process;
pub mod kuwahara_post_process;
pub mod snow_cover;
pub mod wash_tones_plugin;
pub mod watercolor_paper;
pub mod watercolor_post_process;
pub mod watercolor_texture_painter;
pub mod wind_system;
