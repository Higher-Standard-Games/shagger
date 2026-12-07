//! A Web Audio stand-in for SHAG's generated sounds (`RetroSfx.ts`,
//! `RetroAmbience.ts`): the nodes they make, written from the W3C Web
//! Audio API specification, rendered offline in 128-frame quanta.
//!
//! - [`audio_context`], the node graph and its nodes;
//! - [`audio_param`], automation;
//! - [`periodic_wave`], the oscillators' band-limited tables;
//! - [`synth_stream`], rendering a context ahead into a ring buffer that a
//!   mixer plays, on a sound card of its own or the shared one.
//!
//! Nothing here touches a device: the same render runs in tests, against
//! `OfflineAudioContext` references from Chromium
//! (`tools/golden/web_audio.mjs`).

pub mod audio_context;
pub mod audio_param;
pub mod periodic_wave;
pub mod synth_stream;
