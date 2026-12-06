//! Port of SHAG `src/engine/effects/KuwaharaPostProcess.ts`, the parts that
//! need no GPU: when the pass is on and its `params` uniform. The pass is
//! the engine's `effects::kuwahara_post_process`.

use crate::js::{js_max, js_min, js_round};

/// `update`'s test: on while the radius is 1 or more, the levels 2 or more
/// or the cell 2 or more.
#[must_use]
pub fn kuwahara_on(radius: f64, levels: f64, cell: f64) -> bool {
    js_round(radius) >= 1.0 || js_round(levels) >= 2.0 || js_round(cell) >= 2.0
}

/// `params`: x radius (0 = no filter, 1..3), y colour levels (0 = off), z
/// cell size (pixels, 1 = none).
#[must_use]
pub fn kuwahara_params(radius: f64, levels: f64, cell: f64) -> [f64; 3] {
    [
        js_max(0.0, js_min(3.0, js_round(radius))),
        js_max(0.0, js_round(levels)),
        js_max(1.0, js_round(cell)),
    ]
}
