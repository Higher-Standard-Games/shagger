//! Port of SHAG `src/engine/lighting/DayCycle.ts`: the hour's mix for
//! [`LightmapMixer`](super::lightmap_mixer::LightmapMixer) and the sun's
//! direction. It needs no GPU, so it lives in
//! `shagger_shared::lighting::day_cycle`, re-exported here.

pub use shagger_shared::lighting::day_cycle::*;
