//! SHAG `src/engine/effects`: screen effects, and the mesh effects of HD-2D
//! scenes (mist, smoke, light shafts, searchlights, glow markers, pixel
//! particles, stylised water) drawn with `rendering::effect_mesh`, with the
//! wind, cloth flutter and settled snow. The headless parts are
//! `shagger_shared::effects`, re-exported here at their engine paths.

pub mod color_correction_post_process;
pub mod debris_effect;
pub mod diorama_post_process;
pub mod flutter;
pub mod glow_marker;
pub mod grade_profiles;
pub mod ink_post_process;
pub mod kuwahara_post_process;
pub mod light_shafts;
pub mod low_mist;
pub mod painted_lightmaps;
pub mod pixel_beams;
pub mod pixel_particles;
pub mod pixel_snow;
pub mod post_pass;
pub mod post_processing_manager;
pub mod scene_finish;
pub mod searchlight;
pub mod smoke_plumes;
pub mod snow_cover;
pub mod stylized_water;
pub mod view_depth;
pub mod wash_tones_plugin;
pub mod watercolor_cvars;
pub mod watercolor_paper;
pub mod watercolor_post_process;
pub mod watercolor_texture_painter;
pub mod wind_system;
