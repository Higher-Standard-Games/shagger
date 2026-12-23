//! Audio (SHAG `src/engine/AudioManager.ts` and `src/engine/audio`, RUST.md
//! 9 and 22): decoding, the spatial model, the mixer and its buses, the
//! sound card, and `AudioV2Sfx` in front of them; and the sounds SHAG
//! makes in code (`RetroSfx`, `RetroAmbience`) on `synth`, a Web Audio
//! stand-in.

pub mod audio_cvars;
pub mod audio_v2_sfx;
pub mod decode;
pub mod device;
pub mod loop_overlap;
pub mod mixer;
#[cfg(not(target_arch = "wasm32"))]
pub mod music;
pub mod retro_ambience;
pub mod retro_sfx;
pub mod reverb;
pub mod spatial;
pub mod synth;
