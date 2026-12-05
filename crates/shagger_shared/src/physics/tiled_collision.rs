//! SHAG `src/engine/physics/TiledCollision.ts`.
//!
//! Collision over several maps laid side by side (district tiles): SHAG
//! collides with one map, the loaded one, so a character walking onto a
//! neighbour tile drawn round it would find nothing to stand on. Each tile
//! here has its own [`SweepCollisionBackend`], built from its BSP and moved
//! by its offset; a trace or move is asked of the tile its start point
//! stands in, in that tile's own coordinates.
//!
//! A move that crosses a seam is made in the tile it starts in, where the
//! other side is open ground; whoever moves checks the ground at the end
//! (`GroundWalker` does), which is then asked of the tile it ended in. A wall
//! just over the seam is met by that check (the end stands inside it).
//!
//! Babylon axes. Traces take `&mut self`, as the sweep backend's do (it
//! counts and caches as it traces).

use super::collision_backend::{TraceOptions, TraceResult};
use super::sweep_collision_backend::SweepCollisionBackend;
use crate::bsp::bsp_loader::BspCollisionData;
use crate::js::js_max;
use crate::server::simulation::types::Vec3;

/// `GroundCollision`: what a ground walker asks of collision, the sweep
/// backend's trace and step-slide move.
pub trait GroundCollision {
    fn trace(&mut self, start: Vec3, end: Vec3, options: TraceOptions) -> TraceResult;
    /// The step-slide move's end position (the hull origin).
    fn step_slide_move(&mut self, start: Vec3, velocity: Vec3, options: TraceOptions) -> Vec3;
}

impl GroundCollision for SweepCollisionBackend {
    fn trace(&mut self, start: Vec3, end: Vec3, options: TraceOptions) -> TraceResult {
        SweepCollisionBackend::trace(self, start, end, options)
    }

    fn step_slide_move(&mut self, start: Vec3, velocity: Vec3, options: TraceOptions) -> Vec3 {
        SweepCollisionBackend::step_slide_move(self, start, velocity, options).end_pos
    }
}

impl<T: GroundCollision + ?Sized> GroundCollision for &mut T {
    fn trace(&mut self, start: Vec3, end: Vec3, options: TraceOptions) -> TraceResult {
        (**self).trace(start, end, options)
    }

    fn step_slide_move(&mut self, start: Vec3, velocity: Vec3, options: TraceOptions) -> Vec3 {
        (**self).step_slide_move(start, velocity, options)
    }
}

impl<T: GroundCollision + ?Sized> GroundCollision for Box<T> {
    fn trace(&mut self, start: Vec3, end: Vec3, options: TraceOptions) -> TraceResult {
        (**self).trace(start, end, options)
    }

    fn step_slide_move(&mut self, start: Vec3, velocity: Vec3, options: TraceOptions) -> Vec3 {
        (**self).step_slide_move(start, velocity, options)
    }
}

impl<T: GroundCollision + ?Sized> GroundCollision for std::rc::Rc<std::cell::RefCell<T>> {
    fn trace(&mut self, start: Vec3, end: Vec3, options: TraceOptions) -> TraceResult {
        self.borrow_mut().trace(start, end, options)
    }

    fn step_slide_move(&mut self, start: Vec3, velocity: Vec3, options: TraceOptions) -> Vec3 {
        self.borrow_mut().step_slide_move(start, velocity, options)
    }
}

struct Tile {
    name: String,
    collision: Box<dyn GroundCollision>,
    /// Babylon offset of the tile's own origin.
    offset: Vec3,
    /// The ground it owns (Babylon XZ).
    min_x: f64,
    max_x: f64,
    min_z: f64,
    max_z: f64,
}

/// `TiledCollision`.
#[derive(Default)]
pub struct TiledCollision {
    tiles: Vec<Tile>,
}

impl TiledCollision {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `add`: a tile, its collision, its Babylon offset, and the square of
    /// ground it owns (centre at the offset, `half` each way; infinity for a
    /// map that is not a tile). A name already added is left alone.
    pub fn add(&mut self, name: &str, collision: Box<dyn GroundCollision>, offset: Vec3, half: f64) {
        if self.tiles.iter().any(|t| t.name == name) {
            return;
        }
        self.tiles.push(Tile {
            name: name.to_owned(),
            collision,
            offset,
            min_x: offset.x - half,
            max_x: offset.x + half,
            min_z: offset.z - half,
            max_z: offset.z + half,
        });
    }

    /// `addBsp`: a tile from its BSP (a new collision backend of its own).
    pub fn add_bsp(&mut self, name: &str, bsp: BspCollisionData, offset: Vec3, half: f64) {
        if self.tiles.iter().any(|t| t.name == name) {
            return;
        }
        self.add(name, Box::new(SweepCollisionBackend::new(bsp)), offset, half);
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.tiles.len()
    }

    /// The tile a point stands in: the one owning it, or the nearest.
    fn at(&mut self, p: Vec3) -> Option<&mut Tile> {
        let mut best = None;
        let mut best_d = f64::INFINITY;
        for (i, t) in self.tiles.iter().enumerate() {
            let dx = js_max(js_max(t.min_x - p.x, 0.0), p.x - t.max_x);
            let dz = js_max(js_max(t.min_z - p.z, 0.0), p.z - t.max_z);
            let d = dx * dx + dz * dz;
            if d == 0.0 {
                best = Some(i);
                break;
            }
            if d < best_d {
                best_d = d;
                best = Some(i);
            }
        }
        best.map(|i| &mut self.tiles[i])
    }
}

impl GroundCollision for TiledCollision {
    fn trace(&mut self, start: Vec3, end: Vec3, options: TraceOptions) -> TraceResult {
        let Some(tile) = self.at(start) else {
            return TraceResult {
                fraction: 1.0,
                end_pos: end,
                normal: None,
                start_solid: false,
                all_solid: false,
                contents: 0,
                hit_brush_index: -1,
                hit_texture_name: String::new(),
                hit_surface_flags: 0,
            };
        };
        let a = start.subtract(tile.offset);
        let b = end.subtract(tile.offset);
        let mut result = tile.collision.trace(a, b, options);
        result.end_pos = result.end_pos.add(tile.offset);
        result
    }

    fn step_slide_move(&mut self, start: Vec3, velocity: Vec3, options: TraceOptions) -> Vec3 {
        let Some(tile) = self.at(start) else {
            return start.add(velocity);
        };
        let a = start.subtract(tile.offset);
        tile.collision.step_slide_move(a, velocity, options).add(tile.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat floor at y = 0 everywhere, recording where it was asked.
    struct Floor {
        asked: std::rc::Rc<std::cell::RefCell<Vec<Vec3>>>,
    }

    impl GroundCollision for Floor {
        fn trace(&mut self, start: Vec3, end: Vec3, _options: TraceOptions) -> TraceResult {
            self.asked.borrow_mut().push(start);
            TraceResult {
                fraction: 0.5,
                end_pos: Vec3::new(end.x, 0.0, end.z),
                normal: Some(Vec3::new(0.0, 1.0, 0.0)),
                start_solid: false,
                all_solid: false,
                contents: 1,
                hit_brush_index: 0,
                hit_texture_name: String::new(),
                hit_surface_flags: 0,
            }
        }

        fn step_slide_move(&mut self, start: Vec3, velocity: Vec3, _options: TraceOptions) -> Vec3 {
            start.add(velocity)
        }
    }

    #[test]
    fn asks_the_tile_a_point_stands_in_in_its_own_axes() {
        let asked = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut tiles = TiledCollision::new();
        tiles.add(
            "a",
            Box::new(Floor { asked: asked.clone() }),
            Vec3::new(0.0, 0.0, 0.0),
            512.0,
        );
        tiles.add(
            "b",
            Box::new(Floor { asked: asked.clone() }),
            Vec3::new(1024.0, 0.0, 0.0),
            512.0,
        );
        tiles.add(
            "b",
            Box::new(Floor { asked: asked.clone() }),
            Vec3::new(9999.0, 0.0, 0.0),
            512.0,
        );
        assert_eq!(tiles.count(), 2);
        let hit = tiles.trace(
            Vec3::new(1100.0, 50.0, 3.0),
            Vec3::new(1100.0, -50.0, 3.0),
            TraceOptions::default(),
        );
        assert_eq!(asked.borrow()[0], Vec3::new(76.0, 50.0, 3.0));
        assert_eq!(hit.end_pos, Vec3::new(1100.0, 0.0, 3.0));
        // Off every tile: the nearest one answers.
        tiles.trace(
            Vec3::new(-900.0, 0.0, 0.0),
            Vec3::new(-900.0, -1.0, 0.0),
            TraceOptions::default(),
        );
        assert_eq!(asked.borrow()[1], Vec3::new(-900.0, 0.0, 0.0));
    }
}
