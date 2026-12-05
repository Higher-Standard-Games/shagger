//! The headless part of SHAG `src/engine/movement`: characters walking the
//! ground, side views and cars, all plain numbers over collision, so a
//! game's simulation can move them without the engine. `shagger::movement`
//! re-exports each at its engine path.

// Comparisons are the TypeScript's own: `!(a < b)` and `a < lo || a > hi`
// treat NaN differently from `>=` and `contains`.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::manual_range_contains)]

pub mod arcade_car;
pub mod ground_path;
pub mod ground_walker;
pub mod side_walk;
