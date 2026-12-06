//! SHAG `src/engine/lighting`: the headless parts (settings and the numbers
//! a light hands its shader). The engine's `lighting` module adds the GPU
//! side.

pub mod bsp_caster_shadow_plugin;
pub mod bsp_reflection_plugin;
pub mod day_cycle;
pub mod flicker_lights;
pub mod lightmap_mixer;
pub mod pixel_cone_light;
pub mod reflection_volumes;
pub mod switched_lights;
