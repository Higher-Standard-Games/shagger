//! The 2D layer drawn over the 3D view (RUST.md 11): text in the game's
//! fonts, filled rectangles and outlines, in pixels from the top left as
//! CSS lays out. The browser HUD is HTML; each Washoi widget draws here
//! with the same sizes, colours and fonts. `rendering::hud_2d_renderer`
//! puts a frame's batch on screen.

// The 2D batch, fonts and the glyph atlas are `shagger_2d`'s, at their old
// paths.
pub use shagger_2d::ui::{font, glyph_atlas, hud_2d};

pub mod canvas2d;
pub mod components;
pub mod cursor_set;
pub mod cursor_theme;
pub mod cutscene;
pub mod egui_layer;
pub mod fog_of_war;
pub mod guide_card;
pub mod hud;
pub mod map_overlay;
pub mod minimap;
pub mod parallax_backdrop;
pub mod pixel_font;
pub mod pixel_switch;
pub mod speech_bubbles;
pub mod transfer_loading_view;
