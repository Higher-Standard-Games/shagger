//! Port of SHAG `src/engine/loader/bsp/TileNeighbours.ts`: neighbour tiles.
//! A world cut into maps on a grid, each named `<stem>_<row>_<col>`, drawn
//! side by side. The loaded map is the game's (with collision, entities and
//! the rest); its neighbours are drawn round it for the eye only: geometry,
//! textures and lightmaps, each moved by its offset on the grid. No
//! collision, entities, PVS or sky come with them.
//!
//! What changed:
//! - SHAG fetches each tile's package and builds Babylon meshes itself,
//!   asynchronously, ring by ring. Here the game reads a tile's BSP (`read`)
//!   and builds what draws it (`build`, usually a `WorldGeometry` moved with
//!   [`offset_world_geometry`] and its `WorldRenderer`) from closures, in
//!   the same order: nearest ring first, row by row. A tile is whatever the
//!   game builds (`T`), from what it reads (`B`, usually a `BspFile`).
//! - SHAG's `atlasLightmaps`, `mergeSurfaces`, `mergeAlphaTested` and
//!   `freezeMaterials` options are Babylon draw-call savings: SHAGGER's
//!   world draws every page from one array already. `prefetch` and the load
//!   timings are not needed with synchronous reads.
//! - The names, the grid and the offsets are
//!   `shagger_shared::bsp::tile_neighbours`, re-exported here.

use glam::Vec3;

use super::bsp_loader::BspFile;
use super::mesh::coordinates::q3_to_babylon;
use crate::rendering::world_geometry::WorldGeometry;
pub use shagger_shared::bsp::tile_neighbours::*;

/// The Quake-axes offset of a tile `rows` and `cols` away, given the tile size.
pub type OffsetOf = Box<dyn Fn(i32, i32, f64) -> [f64; 3]>;
/// The map name of the tile `rows` and `cols` away from `here`, or `None`.
pub type Resolve = Box<dyn FnMut(&TileName, i32, i32) -> Option<String>>;

/// `TileNeighbourOptions` (the parts SHAGGER needs).
pub struct TileNeighbourOptions {
    /// Distance between tile centres, Quake units.
    pub tile_size: f64,
    /// How many rings of tiles round the loaded one (1 = the eight round it).
    pub rings: Option<f64>,
    /// Left out, [`default_offset`].
    pub offset_of: Option<OffsetOf>,
    /// Left out, the same stem with the row and column moved.
    pub resolve: Option<Resolve>,
}

/// `NeighbourTile`.
pub struct NeighbourTile<T, B = BspFile> {
    pub name: String,
    pub rows: i32,
    pub cols: i32,
    /// The tile's BSP and its Quake-axes offset (for collision, buildings).
    pub bsp: B,
    pub offset: [f64; 3],
    /// What the game built to draw it.
    pub tile: T,
}

/// `TileNeighbours`.
pub struct TileNeighbours<T, B = BspFile> {
    options: TileNeighbourOptions,
    tiles: Vec<NeighbourTile<T, B>>,
}

impl<T, B> TileNeighbours<T, B> {
    #[must_use]
    pub fn new(options: TileNeighbourOptions) -> Self {
        Self {
            options,
            tiles: Vec::new(),
        }
    }

    #[must_use]
    pub fn loaded(&self) -> &[NeighbourTile<T, B>] {
        &self.tiles
    }

    pub fn loaded_mut(&mut self) -> &mut [NeighbourTile<T, B>] {
        &mut self.tiles
    }

    /// The tiles round `map_name` within the rings, by name and grid step.
    pub fn wanted(&mut self, map_name: &str) -> Vec<WantedTile> {
        let rings = ring_count(self.options.rings);
        match self.options.resolve.as_mut() {
            Some(resolve) => wanted_tiles(map_name, rings, Some(&mut **resolve)),
            None => wanted_tiles(map_name, rings, None),
        }
    }

    /// `load`: the tiles round `map_name` (none if the name is not on a
    /// grid), nearest ring first. `read` gives a tile's BSP (`None`: skipped,
    /// as SHAG skips a tile no package holds), `build` what draws it at its
    /// offset (Babylon axes, for [`offset_world_geometry`]), and `on_tile`
    /// runs as each is ready. Returns how many were loaded.
    pub fn load(
        &mut self,
        map_name: &str,
        mut read: impl FnMut(&str) -> Option<B>,
        mut build: impl FnMut(&str, &B, Vec3) -> Option<T>,
        mut on_tile: impl FnMut(&NeighbourTile<T, B>),
    ) -> usize {
        self.dispose();
        let wanted = self.wanted(map_name);
        let rings = ring_count(self.options.rings);
        for ring in 1..=rings {
            for tile in wanted.iter().filter(|t| ring_of(t) == ring) {
                let offset = self.offset_of(tile.rows, tile.cols);
                if let Some(loaded) = Self::load_one(&tile.name, tile.rows, tile.cols, offset, &mut read, &mut build) {
                    self.tiles.push(loaded);
                    on_tile(self.tiles.last().expect("pushed"));
                }
            }
        }
        self.tiles.len()
    }

    /// `loadPlaced`: named maps at given offsets (Quake axes) instead of a
    /// grid round the loaded map. Adds to what is loaded; returns how many
    /// were.
    pub fn load_placed(
        &mut self,
        maps: &[(String, [f64; 3])],
        mut read: impl FnMut(&str) -> Option<B>,
        mut build: impl FnMut(&str, &B, Vec3) -> Option<T>,
        mut on_tile: impl FnMut(&NeighbourTile<T, B>),
    ) -> usize {
        let mut count = 0;
        for (name, offset) in maps {
            if let Some(loaded) = Self::load_one(name, 0, 0, *offset, &mut read, &mut build) {
                self.tiles.push(loaded);
                count += 1;
                on_tile(self.tiles.last().expect("pushed"));
            }
        }
        count
    }

    fn offset_of(&self, rows: i32, cols: i32) -> [f64; 3] {
        match &self.options.offset_of {
            Some(offset_of) => offset_of(rows, cols, self.options.tile_size),
            None => default_offset(f64::from(rows), f64::from(cols), self.options.tile_size),
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn load_one(
        name: &str,
        rows: i32,
        cols: i32,
        offset: [f64; 3],
        read: &mut impl FnMut(&str) -> Option<B>,
        build: &mut impl FnMut(&str, &B, Vec3) -> Option<T>,
    ) -> Option<NeighbourTile<T, B>> {
        let bsp = read(name)?;
        let [x, y, z] = q3_to_babylon(offset[0], offset[1], offset[2]);
        let tile = build(name, &bsp, Vec3::new(x as f32, y as f32, z as f32))?;
        Some(NeighbourTile {
            name: name.to_owned(),
            rows,
            cols,
            bsp,
            offset,
            tile,
        })
    }

    /// Drops every tile.
    pub fn dispose(&mut self) {
        self.tiles.clear();
    }
}

/// Moves a tile's world geometry by `offset` (Babylon axes), as SHAG moves
/// the tile's world mesh: positions and autosprite centres.
pub fn offset_world_geometry(geometry: &mut WorldGeometry, offset: Vec3) {
    for v in &mut geometry.vertices {
        v.position = (Vec3::from(v.position) + offset).into();
        if v.sprite_center != [0.0; 4] {
            v.sprite_center[0] += offset.x;
            v.sprite_center[1] += offset.y;
            v.sprite_center[2] += offset.z;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_load_nearest_ring_first_and_skip_missing_ones() {
        let mut tiles = TileNeighbours::<String, ()>::new(TileNeighbourOptions {
            tile_size: 1000.0,
            rings: Some(2.0),
            offset_of: None,
            resolve: None,
        });
        let mut order = Vec::new();
        let count = tiles.load(
            "city_2_2",
            |name| (name != "city_1_1").then_some(()),
            |name, _, offset| Some(format!("{name} {offset}")),
            |tile| order.push(tile.name.clone()),
        );
        assert_eq!(count, 23);
        assert_eq!(order.len(), 23);
        assert!(order[..7].iter().all(|n| {
            [
                "city_1_2", "city_1_3", "city_2_1", "city_2_3", "city_3_1", "city_3_2", "city_3_3",
            ]
            .contains(&n.as_str())
        }));
        let east = tiles.loaded().iter().find(|t| t.name == "city_2_3").expect("east");
        assert_eq!(east.offset, [1000.0, -0.0, 0.0]);
        assert_eq!(east.tile, "city_2_3 [1000, 0, -0]");
        tiles.dispose();
        assert!(tiles.loaded().is_empty());
    }
}
