//! Port of SHAG `src/engine/loader/bsp/TileNeighbours.ts`, the part that
//! needs no GPU: tile names and the grid round a loaded tile. Loading and
//! drawing the neighbours is the engine's `loader::bsp::tile_neighbours`.
//!
//! A world cut into maps on a grid, each named `<stem>_<row>_<col>`. Rows
//! run down the grid (south, -Y in Quake axes) and columns across it (east,
//! +X), each `tile_size` Quake units apart, unless an offset function says
//! otherwise.

use crate::js::{js_max, js_number_to_string, js_string_to_number};

/// `TileName`.
#[derive(Debug, Clone, PartialEq)]
pub struct TileName {
    pub stem: String,
    pub row: f64,
    pub col: f64,
}

/// `parseTileName`: `<stem>_<row>_<col>` (rows and columns ASCII digits), or `None`.
#[must_use]
pub fn parse_tile_name(name: &str) -> Option<TileName> {
    // /^(.+)_(\d+)_(\d+)$/: the stem takes as much as it can
    let (rest, col) = name.rsplit_once('_')?;
    let (stem, row) = rest.rsplit_once('_')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    // `.` matches no line terminator
    let line_break = |c: char| matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}');
    if stem.is_empty() || stem.contains(line_break) || !digits(row) || !digits(col) {
        return None;
    }
    Some(TileName {
        stem: stem.to_owned(),
        row: js_string_to_number(row),
        col: js_string_to_number(col),
    })
}

/// `tileName`.
#[must_use]
pub fn tile_name(tile: &TileName) -> String {
    format!(
        "{}_{}_{}",
        tile.stem,
        js_number_to_string(tile.row),
        js_number_to_string(tile.col)
    )
}

/// `DEFAULT_OFFSET`: the Quake-axes offset of a tile `rows` and `cols` away.
#[must_use]
pub fn default_offset(rows: f64, cols: f64, size: f64) -> [f64; 3] {
    [cols * size, -rows * size, 0.0]
}

/// SHAG's `resolve` option: the map name of the tile `rows` and `cols` away
/// from `here`, or `None`.
pub type ResolveTile<'a> = &'a mut dyn FnMut(&TileName, i32, i32) -> Option<String>;

/// One tile round the loaded one: its map name and grid step.
#[derive(Debug, Clone, PartialEq)]
pub struct WantedTile {
    pub name: String,
    pub rows: i32,
    pub cols: i32,
}

/// `Math.max(0, Math.floor(rings ?? 1))`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn ring_count(rings: Option<f64>) -> i32 {
    js_max(0.0, rings.unwrap_or(1.0).floor()) as i32
}

/// `wanted`: the tiles round `map_name` within `rings`, by name and grid
/// step, row by row. `resolve` names the tile `rows` and `cols` away from
/// `here` (SHAG's `resolve` option); without it, the same stem with the row
/// and column moved, rows and columns from 0 up.
#[must_use]
pub fn wanted_tiles(map_name: &str, rings: i32, mut resolve: Option<ResolveTile<'_>>) -> Vec<WantedTile> {
    let Some(here) = parse_tile_name(map_name) else {
        return Vec::new();
    };
    let mut wanted = Vec::new();
    for rows in -rings..=rings {
        for cols in -rings..=rings {
            if rows == 0 && cols == 0 {
                continue;
            }
            let name = if let Some(resolve) = resolve.as_deref_mut() {
                resolve(&here, rows, cols)
            } else {
                let row = here.row + f64::from(rows);
                let col = here.col + f64::from(cols);
                if row < 0.0 || col < 0.0 {
                    None
                } else {
                    Some(tile_name(&TileName {
                        stem: here.stem.clone(),
                        row,
                        col,
                    }))
                }
            };
            if let Some(name) = name {
                wanted.push(WantedTile { name, rows, cols });
            }
        }
    }
    wanted
}

/// The ring a tile is in: `max(|rows|, |cols|)`. Tiles load nearest ring first.
#[must_use]
pub fn ring_of(tile: &WantedTile) -> i32 {
    tile.rows.abs().max(tile.cols.abs())
}
