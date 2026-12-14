//! SHAGGER's 2D core, split out of `shagger` so a program that only draws
//! 2D builds without the game: the wgpu device ([`rendering::gpu`]),
//! offscreen frames ([`rendering::offscreen`]), the 2D batch
//! ([`ui::hud_2d`]) and its renderer ([`rendering::hud_2d_renderer`]),
//! fonts ([`ui::font`]) and the glyph atlas ([`ui::glyph_atlas`]).
//!
//! `shagger` re-exports each module at the same path (`shagger::rendering::gpu`,
//! `shagger::ui::hud_2d`, ...), so code written against `shagger` is
//! unchanged. Module folders follow `shagger`'s, which follow SHAG's.

pub mod rendering;
pub mod ui;
