//! SHAG `src/engine/ui/components`: the menus' building blocks, drawn with
//! egui (`ui::egui_layer`) where the browser builds HTML.

pub mod connecting_overlay;
pub mod lobby_twin;
#[cfg(all(feature = "network", not(target_arch = "wasm32")))]
pub mod match_lobby_view;
pub mod outline_text;
pub mod raised_key;
pub mod text_field;
