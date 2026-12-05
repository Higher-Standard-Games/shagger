//! SHAG `src/engine/movement`. Walking, side views and cars live in
//! `shagger_shared::movement`, so a headless game simulation can use them;
//! each is re-exported here at its engine path.

pub mod arcade_car;
pub mod ground_path;
pub mod ground_walker;
pub mod movement_vars;
pub mod side_walk;
