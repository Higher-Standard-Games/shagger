//! SHAG `src/lobby`: the client's side of the lobby (RUST.md 4.10, 18.4).
//! The lobby server stays in TypeScript.

#[cfg(all(feature = "network", not(target_arch = "wasm32")))]
pub mod lobby_client;
pub mod player_identity;
pub mod settings_sync;
pub mod types;
