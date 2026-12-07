//! Port of SHAG `src/engine/sprites/WalkMask.ts`: where small walkers
//! (critters) may go, on one level: a grid of square cells, each walkable
//! or not at a given floor height, worked out on first use and kept. A cell
//! is blocked when something solid stands in it above `step` over the floor
//! (a wall, a fence, a box higher than a step), when there is no floor
//! under it (a drop, a hole), or when a blocker (a tree trunk, a pole, a
//! model the solid test cannot see) stands within its radius. Walkers stay
//! on their own floor height: no stairs, no climbing.
//!
//! The solid test is given (for example the map's collision point
//! contents, in Babylon axes), so this knows nothing of any map format.
//!
//! What changed: points are [`Vec3`]s; the options are whole (use
//! `WalkMaskOptions { cell: 8.0, ..Default::default() }` for SHAG's partial
//! options).

use std::collections::HashMap;

use crate::js::{js_hypot, js_round};
use crate::server::simulation::types::Vec3;

/// `WalkMaskOptions`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkMaskOptions {
    /// Cell side, world units.
    pub cell: f64,
    /// Highest thing a walker steps onto or over, world units.
    pub step: f64,
    /// How high above the floor a walker needs room, world units.
    pub clearance: f64,
}

impl Default for WalkMaskOptions {
    /// `DEFAULTS`.
    fn default() -> Self {
        Self {
            cell: 16.0,
            step: 16.0,
            clearance: 32.0,
        }
    }
}

/// A number as a cell key part: equal when the TypeScript's string key
/// parts are (`-0` prints as `0`, every NaN as `NaN`).
fn key_part(x: f64) -> u64 {
    if x == 0.0 {
        0
    } else if x.is_nan() {
        f64::NAN.to_bits()
    } else {
        x.to_bits()
    }
}

/// `WalkMask`.
pub struct WalkMask {
    pub options: WalkMaskOptions,
    is_solid: Box<dyn Fn(Vec3) -> bool>,
    cells: HashMap<(u64, u64, u64), bool>,
    blockers: Vec<(f64, f64, f64)>,
}

impl std::fmt::Debug for WalkMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WalkMask")
            .field("options", &self.options)
            .field("cells", &self.cells.len())
            .field("blockers", &self.blockers)
            .finish_non_exhaustive()
    }
}

impl WalkMask {
    #[must_use]
    pub fn new(is_solid: impl Fn(Vec3) -> bool + 'static, options: WalkMaskOptions) -> Self {
        Self {
            options,
            is_solid: Box::new(is_solid),
            cells: HashMap::new(),
            blockers: Vec::new(),
        }
    }

    /// `block`: something the solid test misses (a sprite tree's trunk, a
    /// pole): nothing walks within `radius`.
    pub fn block(&mut self, x: f64, z: f64, radius: f64) {
        self.blockers.push((x, z, radius));
        self.cells.clear();
    }

    /// `walkable`: whether a walker on the floor at height `y` may stand at
    /// `x`, `z`.
    pub fn walkable(&mut self, x: f64, y: f64, z: f64) -> bool {
        let cell = self.options.cell;
        let cx = (x / cell).floor();
        let cz = (z / cell).floor();
        let level = js_round(y / 4.0);
        let key = (key_part(cx), key_part(cz), key_part(level));
        if let Some(&open) = self.cells.get(&key) {
            return open;
        }
        let open = self.test((cx + 0.5) * cell, level * 4.0, (cz + 0.5) * cell);
        self.cells.insert(key, open);
        open
    }

    /// `lineWalkable`: whether the straight walk from `from` to `to` stays
    /// on walkable cells (at `from`'s height).
    pub fn line_walkable(&mut self, from: Vec3, to: Vec3) -> bool {
        let dx = to.x - from.x;
        let dz = to.z - from.z;
        let steps = crate::js::js_max(1.0, (js_hypot(&[dx, dz]) / (self.options.cell * 0.5)).ceil());
        let mut i = 1.0;
        while i <= steps {
            let t = i / steps;
            if !self.walkable(from.x + dx * t, from.y, from.z + dz * t) {
                return false;
            }
            i += 1.0;
        }
        true
    }

    fn test(&self, x: f64, y: f64, z: f64) -> bool {
        let WalkMaskOptions { cell, step, clearance } = self.options;
        for &(bx, bz, r) in &self.blockers {
            if js_hypot(&[bx - x, bz - z]) < r + cell * 0.5 {
                return false;
            }
        }
        let solid = |x: f64, y: f64, z: f64| (self.is_solid)(Vec3 { x, y, z });
        // A floor under it (the walker's height may sit a little above its
        // floor).
        if ![2.0, 8.0, 20.0].iter().any(|down| solid(x, y - down, z)) {
            return false;
        }
        // Room above the step height, at the middle and the corners of the
        // cell.
        let h = cell * 0.4;
        for (ox, oz) in [(0.0, 0.0), (-h, -h), (h, -h), (-h, h), (h, h)] {
            let mut up = step + 2.0;
            while up <= clearance {
                if solid(x + ox, y + up, z + oz) {
                    return false;
                }
                up += 12.0;
            }
        }
        true
    }

    /// `clear`.
    pub fn clear(&mut self) {
        self.cells.clear();
        self.blockers.clear();
    }
}
