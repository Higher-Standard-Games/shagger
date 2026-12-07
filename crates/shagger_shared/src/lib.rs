//! SHAGGER shared code, the Rust counterpart of SHAG's `src/shared`.
//!
//! Nothing here touches the GPU, a window or an async runtime, so the
//! simulation, the protocol codec and their parity tests build anywhere.
//! See `docs/research/RUST.md` in wash-fps-rust, section 14.

pub mod animation;
pub mod bsp;
pub mod collision;
pub mod core;
pub mod demo;
pub mod effects;
pub mod entities;
pub mod fdlibm;
pub mod fdlibm_asin;
pub mod js;
pub mod js_to_fixed;
pub mod json;
pub mod lighting;
pub mod math_random;
pub mod movement;
pub mod net;
pub mod network;
pub mod physics;
pub mod rendering;
pub mod server;
pub mod settings;
pub mod spread_utils;
pub mod sprites;
