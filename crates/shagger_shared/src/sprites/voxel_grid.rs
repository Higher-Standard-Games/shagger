//! Port of SHAG `src/engine/sprites/VoxelGrid.ts`: voxel models for sprite
//! stacks (`shagger::sprites::stacked_sprite`), built and baked off line: a
//! dense grid of palette colours sculpted from solids, then cut into
//! horizontal slices, shaded, trimmed and packed onto one atlas.
//!
//! Big objects (an airliner is hundreds of voxels long and across) cannot
//! use the plain slice grid that cars use: every slice would be as big as
//! the wingspan, and most of it empty. [`bake_stack`] therefore cuts each
//! slice into parts, one per band of rows that holds voxels (a wing slice
//! gives the left wing, the fuselage and the right wing), trims each part to
//! its voxels and packs the parts tightly. A stacked sprite draws a sheet
//! with `parts` quad by quad, so empty space costs neither texture nor fill.
//!
//! Shading is baked from the grid's own shape and is view independent (the
//! stack turns to any heading): a voxel's colour is darkened by how far its
//! surface faces down, estimated from the occupancy round it, so round
//! bodies read round (a bright crown, darker flanks and belly).
//!
//! Axes as the cars': x along the object (front at `length` - 1), y across
//! (0 = its left side, the slice's top row), z up (slice index).
//!
//! What changed: the TypeScript's throws are [`VoxelGridError`]s; a paint is
//! a [`Paint`]; colours are numbers as in JavaScript (`f64`), stored into
//! the byte arrays as a `Uint8Array` stores them.

use std::collections::{BTreeSet, HashMap};

use crate::js::{js_max, js_min, js_round, to_int32, to_uint8};

/// `Rgb`: a colour's red, green and blue, 0..255.
pub type Rgb = [f64; 3];

/// `Paint`: one palette colour for a whole solid, or one chosen per voxel
/// (0 leaves it empty).
pub enum Paint<'a> {
    Index(f64),
    Each(&'a dyn Fn(f64, f64, f64) -> f64),
}

impl Paint<'_> {
    fn at(&self, x: f64, y: f64, z: f64) -> f64 {
        match self {
            Self::Index(c) => *c,
            Self::Each(f) => f(x, y, z),
        }
    }
}

/// What `VoxelGrid` and `bakeStack` throw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxelGridError(pub String);

impl std::fmt::Display for VoxelGridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VoxelGridError {}

/// JavaScript truth for a number: not 0, -0 or NaN.
fn truthy(c: f64) -> bool {
    c != 0.0 && !c.is_nan()
}

/// `(c[0] << 16) | (c[1] << 8) | c[2]`.
fn color_key(c: Rgb) -> i32 {
    (to_int32(c[0]) << 16) | (to_int32(c[1]) << 8) | to_int32(c[2])
}

/// `VoxelGrid`.
#[derive(Debug, Clone)]
pub struct VoxelGrid {
    pub length: usize,
    pub width: usize,
    pub height: usize,
    /// Palette indices, x fastest, then y, then z; 0 is empty.
    pub data: Vec<u8>,
    /// Index 0 is the empty voxel.
    pub palette: Vec<Rgb>,
    /// Palette indices that give light (a lamp's head, a lit window): baked
    /// onto the glow sheet too.
    pub glowing: BTreeSet<u8>,
    lookup: HashMap<i64, u8>,
}

impl VoxelGrid {
    #[must_use]
    pub fn new(length: usize, width: usize, height: usize) -> Self {
        Self {
            length,
            width,
            height,
            data: vec![0; length * width * height],
            palette: vec![[0.0; 3]],
            glowing: BTreeSet::new(),
            lookup: HashMap::new(),
        }
    }

    fn add_color(&mut self, key: i64, c: Rgb) -> Result<u8, VoxelGridError> {
        if let Some(&found) = self.lookup.get(&key) {
            return Ok(found);
        }
        if self.palette.len() >= 256 {
            return Err(VoxelGridError("VoxelGrid: more than 255 colours".into()));
        }
        self.palette.push(c);
        let index = (self.palette.len() - 1) as u8;
        self.lookup.insert(key, index);
        Ok(index)
    }

    /// `color`: the palette index of a colour, added on first use (at most
    /// 255 colours).
    ///
    /// # Errors
    /// More than 255 colours.
    pub fn color(&mut self, c: Rgb) -> Result<u8, VoxelGridError> {
        self.add_color(i64::from(color_key(c)), c)
    }

    /// `glow`: the palette index of a colour that glows (see `glowing`);
    /// kept apart from the same colour unlit.
    ///
    /// # Errors
    /// More than 255 colours.
    pub fn glow(&mut self, c: Rgb) -> Result<u8, VoxelGridError> {
        // A colour one step off its unlit twin, so the two never share an index.
        let key = i64::from(color_key(c)) + 0x100_0000;
        let known = self.lookup.contains_key(&key);
        let index = self.add_color(key, c)?;
        if !known {
            self.glowing.insert(index);
        }
        Ok(index)
    }

    #[must_use]
    pub fn inside(&self, x: f64, y: f64, z: f64) -> bool {
        x >= 0.0 && y >= 0.0 && z >= 0.0 && x < self.length as f64 && y < self.width as f64 && z < self.height as f64
    }

    /// The index of a voxel known to be inside.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn at(&self, x: f64, y: f64, z: f64) -> usize {
        (z as usize * self.width + y as usize) * self.length + x as usize
    }

    /// `get`: 0 outside the grid. A fractional coordinate reads as a typed
    /// array does (no element: `undefined`, here 0).
    #[must_use]
    pub fn get(&self, x: f64, y: f64, z: f64) -> u8 {
        if !self.inside(x, y, z) || x.fract() != 0.0 || y.fract() != 0.0 || z.fract() != 0.0 {
            return 0;
        }
        self.data[self.at(x, y, z)]
    }

    /// `set`: the coordinates rounded.
    pub fn set(&mut self, x: f64, y: f64, z: f64, index: f64) {
        let (x, y, z) = (js_round(x), js_round(y), js_round(z));
        if !self.inside(x, y, z) {
            return;
        }
        let at = self.at(x, y, z);
        self.data[at] = to_uint8(index);
    }

    fn fill(&mut self, bounds: [f64; 6], test: &dyn Fn(f64, f64, f64) -> bool, paint: &Paint<'_>, filled: bool) {
        let x0 = js_max(0.0, bounds[0].floor());
        let y0 = js_max(0.0, bounds[1].floor());
        let z0 = js_max(0.0, bounds[2].floor());
        let x1 = js_min(self.length as f64 - 1.0, bounds[3].ceil());
        let y1 = js_min(self.width as f64 - 1.0, bounds[4].ceil());
        let z1 = js_min(self.height as f64 - 1.0, bounds[5].ceil());
        let mut z = z0;
        while z <= z1 {
            let mut y = y0;
            while y <= y1 {
                let mut x = x0;
                while x <= x1 {
                    if (!filled || self.get(x, y, z) != 0) && test(x, y, z) {
                        let c = paint.at(x, y, z);
                        if truthy(c) {
                            let at = self.at(x, y, z);
                            self.data[at] = to_uint8(c);
                        }
                    }
                    x += 1.0;
                }
                y += 1.0;
            }
            z += 1.0;
        }
    }

    /// `solid`: fill the voxels inside `[x0, x1] x [y0, y1] x [z0, z1]`
    /// (inclusive, clipped to the grid) for which `test` holds, with
    /// `paint`. The bounds only limit the search: keep them tight, the test
    /// gives the shape.
    pub fn solid(&mut self, bounds: [f64; 6], test: &dyn Fn(f64, f64, f64) -> bool, paint: &Paint<'_>) {
        self.fill(bounds, test, paint, false);
    }

    /// `box`: a box, inclusive corners.
    #[allow(clippy::too_many_arguments)]
    pub fn box_(&mut self, x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64, paint: &Paint<'_>) {
        self.solid([x0, y0, z0, x1, y1, z1], &|_, _, _| true, paint);
    }

    /// `repaint`: repaint voxels already filled, inside the bounds, where
    /// `test` holds (a livery over a body).
    pub fn repaint(&mut self, bounds: [f64; 6], test: &dyn Fn(f64, f64, f64) -> bool, paint: &Paint<'_>) {
        self.fill(bounds, test, paint, true);
    }

    /// `mirrorY`: mirror the left half (y below the middle) onto the right,
    /// for symmetric bodies.
    pub fn mirror_y(&mut self) {
        let (l, w) = (self.length, self.width);
        for z in 0..self.height {
            for y in 0..w / 2 {
                for x in 0..l {
                    let v = self.data[(z * w + y) * l + x];
                    if v != 0 {
                        self.data[(z * w + (w - 1 - y)) * l + x] = v;
                    }
                }
            }
        }
    }
}

/// `StackPart`: one trimmed piece of a slice on the atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackPart {
    /// Slice index (0 = bottom).
    pub slice: i64,
    /// Its top-left corner and size inside the slice, in art pixels.
    pub sx: i64,
    pub sy: i64,
    pub w: i64,
    pub h: i64,
    /// Its top-left corner on the atlas.
    pub ax: i64,
    pub ay: i64,
}

/// `BakedStack`.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedStack {
    /// The atlas, RGBA, row 0 at the top.
    pub rgba: Vec<u8>,
    pub width: usize,
    pub height: usize,
    /// The full slice size (the model's length and width) and the slice
    /// count.
    pub slice_width: usize,
    pub slice_height: usize,
    pub count: usize,
    pub parts: Vec<StackPart>,
    /// The glow sheet in the same layout: the glowing voxels at full colour,
    /// clear elsewhere; when any glow.
    pub glow: Option<Vec<u8>>,
}

/// `BakeOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BakeOptions {
    /// Rows of empty space that split a slice into two parts (6 when left
    /// out).
    pub gap: Option<i64>,
    /// Atlas width to pack into, pixels (2048 when left out).
    pub atlas_width: Option<i64>,
    /// Brightness of a surface facing straight down against one facing up
    /// (0.55 when left out).
    pub underside: Option<f64>,
    /// Brightness of a voxel side seen under the slice above, against a top
    /// (0.84 when left out).
    pub side: Option<f64>,
}

/// `bakeStack`: shade, cut, trim and pack a grid's slices. A voxel shows its
/// top when the voxel above is empty, else only its side: sides are darker
/// (`side`), and every surface is darkened towards `underside` as its normal
/// turns down.
///
/// # Errors
/// A part wider than the atlas.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn bake_stack(grid: &VoxelGrid, options: &BakeOptions) -> Result<BakedStack, VoxelGridError> {
    let gap = options.gap.unwrap_or(6);
    let atlas_width = options.atlas_width.unwrap_or(2048);
    let under = options.underside.unwrap_or(0.55);
    let side_shade = options.side.unwrap_or(0.84);
    let (l, w, h) = (grid.length as i64, grid.width as i64, grid.height as i64);

    // Parts: per slice, bands of occupied rows split by `gap` empty rows,
    // each trimmed in x.
    let mut parts: Vec<StackPart> = Vec::new();
    for z in 0..h {
        let mut start = -1;
        let mut last = -1;
        let mut min_x = l;
        let mut max_x = -1;
        let mut flush = |start: &mut i64, min_x: &mut i64, max_x: &mut i64, last: i64| {
            if *start >= 0 {
                parts.push(StackPart {
                    slice: z,
                    sx: *min_x,
                    sy: *start,
                    w: *max_x - *min_x + 1,
                    h: last - *start + 1,
                    ax: 0,
                    ay: 0,
                });
            }
            *start = -1;
            *min_x = l;
            *max_x = -1;
        };
        for y in 0..w {
            let mut row_min = -1;
            let mut row_max = -1;
            let base = ((z * w + y) * l) as usize;
            for x in 0..l {
                if grid.data[base + x as usize] != 0 {
                    if row_min < 0 {
                        row_min = x;
                    }
                    row_max = x;
                }
            }
            if row_min < 0 {
                continue;
            }
            if start >= 0 && y - last > gap {
                flush(&mut start, &mut min_x, &mut max_x, last);
            }
            if start < 0 {
                start = y;
            }
            last = y;
            min_x = min_x.min(row_min);
            max_x = max_x.max(row_max);
        }
        flush(&mut start, &mut min_x, &mut max_x, last);
    }

    // Shelf packing, tallest first, with a pixel of clear space round each
    // part (a stable sort, as V8's).
    let mut order: Vec<usize> = (0..parts.len()).collect();
    order.sort_by(|&a, &b| parts[b].h.cmp(&parts[a].h).then(parts[b].w.cmp(&parts[a].w)));
    let mut cx = 0;
    let mut cy = 0;
    let mut shelf = 0;
    let mut used_width = 0;
    for i in order {
        let p = &mut parts[i];
        if p.w + 2 > atlas_width {
            return Err(VoxelGridError(format!(
                "bakeStack: a part {} wide does not fit a {atlas_width} atlas",
                p.w
            )));
        }
        if cx + p.w + 2 > atlas_width {
            cx = 0;
            cy += shelf;
            shelf = 0;
        }
        p.ax = cx + 1;
        p.ay = cy + 1;
        cx += p.w + 2;
        shelf = shelf.max(p.h + 2);
        used_width = used_width.max(cx);
    }
    let width = used_width as usize;
    let height = (cy + shelf) as usize;
    let mut rgba = vec![0u8; width * height * 4];
    let mut glow = (!grid.glowing.is_empty()).then(|| vec![0u8; width * height * 4]);

    let occupied = |x: i64, y: i64, z: i64| i64::from(grid.get(x as f64, y as f64, z as f64) != 0);
    for p in &parts {
        let z = p.slice;
        for y in p.sy..p.sy + p.h {
            for x in p.sx..p.sx + p.w {
                let c = grid.get(x as f64, y as f64, z as f64);
                if c == 0 {
                    continue;
                }
                let covered = occupied(x, y, z + 1) == 1;
                let exposed_side = occupied(x - 1, y, z) == 0
                    || occupied(x + 1, y, z) == 0
                    || occupied(x, y - 1, z) == 0
                    || occupied(x, y + 1, z) == 0;
                // Hidden inside the body: never seen, keep it plain.
                let mut k = 1.0;
                if covered || exposed_side {
                    // The surface's up component, from the occupancy
                    // gradient over a 5-voxel cube.
                    let mut gz: i64 = 0;
                    let mut gh: i64 = 0;
                    for dz in -2..=2 {
                        for dy in -2i64..=2 {
                            for dx in -2i64..=2 {
                                if occupied(x + dx, y + dy, z + dz) == 0 {
                                    continue;
                                }
                                gz += dz;
                                gh += dx.abs() + dy.abs();
                            }
                        }
                    }
                    // Occupied voxels above mean the surface faces down.
                    let up = -(gz as f64) / js_max(1.0, (gz as f64).abs() + gh as f64 * 0.25);
                    let facing = 0.5 + 0.5 * js_max(-1.0, js_min(1.0, up));
                    k = under + (1.0 - under) * facing;
                    if covered {
                        k *= side_shade;
                    } else {
                        k = js_max(k, 0.92);
                    }
                }
                let rgb = grid.palette[usize::from(c)];
                let i = (((p.ay + y - p.sy) * width as i64 + p.ax + x - p.sx) * 4) as usize;
                rgba[i] = to_uint8(js_min(255.0, js_round(rgb[0] * k)));
                rgba[i + 1] = to_uint8(js_min(255.0, js_round(rgb[1] * k)));
                rgba[i + 2] = to_uint8(js_min(255.0, js_round(rgb[2] * k)));
                rgba[i + 3] = 255;
                if let Some(glow) = glow.as_mut().filter(|_| grid.glowing.contains(&c)) {
                    glow[i] = to_uint8(rgb[0]);
                    glow[i + 1] = to_uint8(rgb[1]);
                    glow[i + 2] = to_uint8(rgb[2]);
                    glow[i + 3] = 255;
                }
            }
        }
    }
    Ok(BakedStack {
        rgba,
        width,
        height,
        slice_width: grid.length,
        slice_height: grid.width,
        count: grid.height,
        parts,
        glow,
    })
}

/// `partsTable`: the parts as a compact table, `[slice, sx, sy, w, h, ax,
/// ay]` per part.
#[must_use]
pub fn parts_table(parts: &[StackPart]) -> Vec<[i64; 7]> {
    parts
        .iter()
        .map(|p| [p.slice, p.sx, p.sy, p.w, p.h, p.ax, p.ay])
        .collect()
}

/// `partsFromTable`: read a table written by [`parts_table`].
#[must_use]
pub fn parts_from_table(table: &[[i64; 7]]) -> Vec<StackPart> {
    table
        .iter()
        .map(|&[slice, sx, sy, w, h, ax, ay]| StackPart {
            slice,
            sx,
            sy,
            w,
            h,
            ax,
            ay,
        })
        .collect()
}
