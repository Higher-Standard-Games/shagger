//! Port of SHAG `src/engine/rendering/SeeThroughBlockers.ts`: what blocks the
//! view of a target, for the see-through's `blockers`: the buildings a line
//! of sight from the camera to the target passes through. Only those are
//! made see-through, so a pole, a fence or a building behind the target
//! stays as it is.
//!
//! Buildings come from a BSP's brushes ([`SeeThroughBlockers::from_bsp`]):
//! solid boxes at least `min_width` across both ways and `min_height` tall,
//! standing on the street (the brush top that covers the most ground) and
//! rising well above it, or wide boxes up in the air (a bridge deck, an
//! elevated track), with the piers that touch them.
//! On a map with terrain (any brush cut by a sloped plane), the ground is
//! the brushes standing on the map's floor, never a building, and "the
//! street" is the ground under each box, so a house on a hill counts.
//! Boxes that touch are one building (a terrace is one), and small boxes that
//! sit on top of one (parapets, chimneys, roof rooms) join it; a fence or a
//! pole beside a building at street level stays out.
//! Each frame, rays from the camera to a few points on the target (feet to
//! head, and to either side) find the buildings they pass through; those
//! fade in and the rest fade out. Each blocking building hands the shaders
//! one box: its members that overlap, in plan, the boxes the lines met,
//! grown in plan by `reach` (off by default) for what hangs off the facade.
//!
//! Babylon axes. What changed: the BSP comes as a [`BrushSource`] (the
//! lumps it reads), and boxes are `[f64; 3]` pairs.

use std::collections::HashMap;

use super::see_through::{BLOCKER_SLOTS, SeeThroughBlocker};
use crate::bsp::bsp_loader::{BspBrush, BspBrushSide, BspCommon, BspModel, BspPlane, BspTexture};
use crate::js::{js_max, js_min};

/// The lumps the finder reads.
#[derive(Clone, Copy)]
pub struct BrushSource<'a> {
    pub textures: &'a [BspTexture],
    pub planes: &'a [BspPlane],
    pub models: &'a [BspModel],
    pub brushes: &'a [BspBrush],
    pub brush_sides: &'a [BspBrushSide],
}

impl<'a> From<&'a BspCommon> for BrushSource<'a> {
    fn from(c: &'a BspCommon) -> Self {
        Self {
            textures: &c.textures,
            planes: &c.planes,
            models: &c.models,
            brushes: &c.brushes,
            brush_sides: &c.brush_sides,
        }
    }
}

/// `BuildingFilter`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildingFilter {
    /// Narrowest a building box may be, both ways (world units).
    pub min_width: f64,
    /// Shortest a building box may be.
    pub min_height: f64,
    /// Its top must be this far above the lowest brush top (the street).
    pub min_top: f64,
    /// Grown by this much each way, to take in the facade's detail off the brush.
    pub pad: f64,
}

/// `DEFAULT_FILTER`.
pub const DEFAULT_FILTER: BuildingFilter = BuildingFilter {
    min_width: 28.0,
    min_height: 64.0,
    min_top: 48.0,
    pad: 6.0,
};

impl Default for BuildingFilter {
    fn default() -> Self {
        DEFAULT_FILTER
    }
}

type V3 = [f64; 3];

fn minimize(a: &mut V3, b: V3) {
    for i in 0..3 {
        a[i] = js_min(a[i], b[i]);
    }
}

fn maximize(a: &mut V3, b: V3) {
    for i in 0..3 {
        a[i] = js_max(a[i], b[i]);
    }
}

#[derive(Debug, Clone)]
struct Box3 {
    min: V3,
    max: V3,
    building: isize,
    /// Terrain: a ground brush (standing on the map's floor).
    ground: bool,
}

#[derive(Debug, Clone)]
struct Building {
    min: V3,
    max: V3,
    boxes: Vec<Box3>,
    fade: f64,
    blocking: bool,
    /// Boxes the sight lines passed through this frame (indices into `boxes`).
    hit: Vec<usize>,
    /// The part made see-through (kept while it fades out).
    region: (V3, V3),
    has_region: bool,
}

/// `brushBounds`: axis-aligned bounds of a BSP brush (Quake axes), or
/// `None` for a brush that is not a closed box.
fn brush_bounds(bsp: &BrushSource<'_>, index: usize) -> Option<(V3, V3)> {
    let brush = &bsp.brushes[index];
    let mut min = [f64::NEG_INFINITY; 3];
    let mut max = [f64::INFINITY; 3];
    for s in 0..brush.num_sides {
        let side = &bsp.brush_sides[(brush.first_side + s) as usize];
        let plane = &bsp.planes[side.plane_index as usize];
        for a in 0..3 {
            if plane.normal[a] == 1.0 {
                max[a] = js_min(max[a], f64::from(plane.dist));
            } else if plane.normal[a] == -1.0 {
                min[a] = js_max(min[a], -f64::from(plane.dist));
            }
        }
    }
    (min.iter().all(|v| v.is_finite()) && max.iter().all(|v| v.is_finite())).then_some((min, max))
}

fn touch(a: (&V3, &V3), b: (&V3, &V3), gap: f64) -> bool {
    a.0[0] <= b.1[0] + gap
        && b.0[0] <= a.1[0] + gap
        && a.0[1] <= b.1[1] + gap
        && b.0[1] <= a.1[1] + gap
        && a.0[2] <= b.1[2] + gap
        && b.0[2] <= a.1[2] + gap
}

/// `SeeThroughBlockers`.
#[derive(Debug, Clone)]
pub struct SeeThroughBlockers {
    buildings: Vec<Building>,
    /// Seconds to fade a building in or out.
    pub fade_seconds: f64,
    /// How far (world units, in plan) the see-through part reaches past the
    /// building's brushes, for what hangs off its facade without a brush
    /// (balconies, awnings, fire escapes). 0 = the brushes only.
    pub reach: f64,
}

impl SeeThroughBlockers {
    fn empty() -> Self {
        Self {
            buildings: Vec::new(),
            fade_seconds: 0.25,
            reach: 0.0,
        }
    }

    /// `fromBsp`: buildings from the world model's solid brushes.
    #[must_use]
    pub fn from_bsp(bsp: BrushSource<'_>, filter: BuildingFilter) -> Self {
        let mut blockers = Self::empty();
        blockers.add_bsp(bsp, [0.0; 3], filter);
        blockers
    }

    /// `addBsp`: add a map's buildings, the map moved by `offset` (Quake
    /// axes; a neighbour tile).
    #[allow(clippy::too_many_lines)]
    pub fn add_bsp(&mut self, bsp: BrushSource<'_>, offset: [f64; 3], filter: BuildingFilter) -> &mut Self {
        let f = filter;
        let [ox, oy, oz] = offset;
        let Some(world) = bsp.models.first() else {
            return self;
        };
        let mut all: Vec<Box3> = Vec::new();
        // A Map: insertion order, keys compared as numbers
        let mut tops: Vec<(f64, f64)> = Vec::new();
        let mut terrain = false;
        let mut floor = f64::INFINITY;
        for i in world.first_brush..world.first_brush + world.num_brushes {
            let i = i as usize;
            let Some(texture) = bsp.textures.get(bsp.brushes[i].shader_index as usize) else {
                continue;
            };
            // Solid, and not the sky box round the map (SURF_SKY)
            if (texture.content_flags & 1) == 0 || (texture.surface_flags & 4) != 0 {
                continue;
            }
            let Some((bmin, bmax)) = brush_bounds(&bsp, i) else {
                continue;
            };
            if bsp.brushes[i].num_sides > 6 {
                terrain = true;
            }
            floor = js_min(floor, bmin[2] + oz);
            // Quake (x, y, z) to Babylon (x, z, y)
            all.push(Box3 {
                min: [bmin[0] + ox - f.pad, bmin[2] + oz, bmin[1] + oy - f.pad],
                max: [bmax[0] + ox + f.pad, bmax[2] + oz + f.pad, bmax[1] + oy + f.pad],
                building: -1,
                ground: false,
            });
            // The street: the top that covers the most ground
            let area = (bmax[0] - bmin[0]) * (bmax[1] - bmin[1]);
            let key = bmax[2] + oz;
            match tops.iter_mut().find(|(k, _)| *k == key) {
                Some((_, a)) => *a += area,
                None => tops.push((key, area)),
            }
        }
        let mut street = 0.0;
        let mut most = -1.0;
        for &(top, area) in &tops {
            if area > most {
                most = area;
                street = top;
            }
        }
        // Terrain: the ground brushes, and the ground's height under a point (else the street)
        const G: f64 = 96.0;
        let mut ground_cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        if terrain {
            for (index, b) in all.iter_mut().enumerate() {
                if b.min[1] > floor + 1.0 {
                    continue;
                }
                b.ground = true;
                let (x0, x1) = ((b.min[0] / G).floor() as i64, (b.max[0] / G).floor() as i64);
                let (z0, z1) = ((b.min[2] / G).floor() as i64, (b.max[2] / G).floor() as i64);
                for gx in x0..=x1 {
                    for gz in z0..=z1 {
                        ground_cells.entry((gx, gz)).or_default().push(index);
                    }
                }
            }
        }
        let ground_under = |all: &[Box3], b: &Box3| -> f64 {
            if !terrain {
                return street;
            }
            let x = (b.min[0] + b.max[0]) / 2.0;
            let z = (b.min[2] + b.max[2]) / 2.0;
            let mut top = f64::NEG_INFINITY;
            if let Some(list) = ground_cells.get(&((x / G).floor() as i64, (z / G).floor() as i64)) {
                for &gi in list {
                    let g = &all[gi];
                    if x >= g.min[0] + f.pad && x <= g.max[0] - f.pad && z >= g.min[2] + f.pad && z <= g.max[2] - f.pad
                    {
                        top = js_max(top, g.max[1] - f.pad);
                    }
                }
            }
            if top.is_finite() { top } else { street }
        };
        let wide = |b: &Box3| {
            b.max[0] - b.min[0] - 2.0 * f.pad >= f.min_width && b.max[2] - b.min[2] - 2.0 * f.pad >= f.min_width
        };
        let is_core = |all: &[Box3], b: &Box3| {
            if b.ground || !wide(b) {
                return false;
            }
            let level = ground_under(all, b);
            // A building: tall, standing on the street (not a slab under it), rising well above it
            (b.max[1] - f.pad - b.min[1] >= f.min_height
                && b.max[1] - f.pad >= level + f.min_top
                && b.min[1] >= level - f.min_top)
                // Or overhead: a bridge deck, an elevated track, a walkway, whatever its thickness
                || b.min[1] >= level + f.min_top
        };
        let core: Vec<usize> = (0..all.len()).filter(|&i| is_core(&all, &all[i])).collect();
        // Touching cores are one building (union-find)
        let mut parent: Vec<usize> = (0..core.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            let mut r = i;
            while parent[r] != r {
                r = parent[r];
            }
            while parent[i] != r {
                let next = parent[i];
                parent[i] = r;
                i = next;
            }
            r
        }
        let mut order: Vec<usize> = (0..core.len()).collect();
        // A stable sort by min x, as Array.prototype.sort with (a, b) => a - b
        order.sort_by(|&a, &b| {
            all[core[a]].min[0]
                .partial_cmp(&all[core[b]].min[0])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for oi in 0..order.len() {
            let a = &all[core[order[oi]]];
            for &ob in &order[oi + 1..] {
                let b = &all[core[ob]];
                if b.min[0] > a.max[0] + 1.0 {
                    break;
                }
                if touch((&a.min, &a.max), (&b.min, &b.max), 1.0) {
                    let ra = find(&mut parent, order[oi]);
                    let rb = find(&mut parent, ob);
                    parent[ra] = rb;
                }
            }
        }
        let mut by_root: Vec<(usize, usize)> = Vec::new();
        for i in 0..core.len() {
            let root = find(&mut parent, i);
            let b = all[core[i]].clone();
            let index = match by_root.iter().find(|(r, _)| *r == root) {
                Some(&(_, index)) => index,
                None => {
                    self.buildings.push(Building {
                        min: b.min,
                        max: b.max,
                        boxes: Vec::new(),
                        fade: 0.0,
                        blocking: false,
                        hit: Vec::new(),
                        region: ([0.0; 3], [0.0; 3]),
                        has_region: false,
                    });
                    by_root.push((root, self.buildings.len() - 1));
                    self.buildings.len() - 1
                }
            };
            all[core[i]].building = index as isize;
            let building = &mut self.buildings[index];
            let mut member = b;
            member.building = index as isize;
            minimize(&mut building.min, member.min);
            maximize(&mut building.max, member.max);
            building.boxes.push(member);
        }
        // Small boxes on or against a building, above the street, are part of it
        for bi in 0..all.len() {
            let b = all[bi].clone();
            if b.building >= 0 || b.ground || b.max[1] - f.pad < ground_under(&all, &b) + 8.0 {
                continue;
            }
            for index in 0..self.buildings.len() {
                let building = &self.buildings[index];
                if !touch((&b.min, &b.max), (&building.min, &building.max), 0.0) {
                    continue;
                }
                // On top of a member (parapet, chimney, roof room), not beside it at street level (a fence)
                let on_top = |m: &Box3| {
                    touch((&b.min, &b.max), (&m.min, &m.max), 1.0)
                        && b.min[1] >= m.max[1] - f.pad - 8.0
                        && b.min[0] >= m.min[0] - 1.0
                        && b.max[0] <= m.max[0] + 1.0
                        && b.min[2] >= m.min[2] - 1.0
                        && b.max[2] <= m.max[2] + 1.0
                };
                if !building.boxes.iter().any(on_top) {
                    continue;
                }
                all[bi].building = index as isize;
                let building = &mut self.buildings[index];
                let mut member = b.clone();
                member.building = index as isize;
                minimize(&mut building.min, member.min);
                maximize(&mut building.max, member.max);
                building.boxes.push(member);
                break;
            }
        }
        self
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.buildings.len()
    }

    /// `onBuilding`: true when a point is on or in a building above its foot
    /// (a roof, an upper floor's ledge): within one of its boxes in plan, and
    /// more than `foot` above that box's bottom. Ground, on a hill too, is
    /// not. `reach` grows the boxes in plan. SHAG's defaults: 16 and 0.
    #[must_use]
    pub fn on_building(&self, point: [f64; 3], foot: f64, reach: f64) -> bool {
        for b in &self.buildings {
            if point[0] < b.min[0] - reach
                || point[0] > b.max[0] + reach
                || point[2] < b.min[2] - reach
                || point[2] > b.max[2] + reach
                || point[1] < b.min[1] + foot
                || point[1] > b.max[1] + 1.0
            {
                continue;
            }
            for m in &b.boxes {
                if point[0] >= m.min[0] - reach
                    && point[0] <= m.max[0] + reach
                    && point[2] >= m.min[2] - reach
                    && point[2] <= m.max[2] + reach
                    && point[1] >= m.min[1] + foot
                    && point[1] <= m.max[1] + 1.0
                {
                    return true;
                }
            }
        }
        false
    }

    /// `enter`: where a segment from `from` along `d` enters a box (0..1), or `None`.
    fn enter(from: V3, d: V3, min: V3, max: V3) -> Option<f64> {
        let mut t0 = 0.0;
        let mut t1 = 1.0;
        for axis in 0..3 {
            let o = from[axis];
            let v = d[axis];
            if v.abs() < 1e-9 {
                if o < min[axis] || o > max[axis] {
                    return None;
                }
                continue;
            }
            let mut a = (min[axis] - o) / v;
            let mut b = (max[axis] - o) / v;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = js_max(t0, a);
            t1 = js_min(t1, b);
            if t0 > t1 {
                return None;
            }
        }
        Some(t0)
    }

    /// `update`: which buildings the sight lines from `eye` to `points` pass
    /// through, eased by `dt`; the boxes for the see-through's `blockers`.
    /// `points[0]` is the target.
    pub fn update(&mut self, eye: V3, points: &[V3], dt: f64) -> Vec<SeeThroughBlocker> {
        for b in &mut self.buildings {
            b.blocking = false;
            b.hit.clear();
        }
        for point in points {
            let dir = [point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]];
            for b in &mut self.buildings {
                if Self::enter(eye, dir, b.min, b.max).is_none() {
                    continue;
                }
                for (bi, m) in b.boxes.iter().enumerate() {
                    let t = Self::enter(eye, dir, m.min, m.max);
                    // Short of the point: a box the point is inside (its own floor) does not block it
                    let Some(t) = t else { continue };
                    if t >= 0.98 {
                        continue;
                    }
                    b.blocking = true;
                    if !b.hit.contains(&bi) {
                        b.hit.push(bi);
                    }
                }
            }
        }
        let step = dt / js_max(0.01, self.fade_seconds);
        let reach = self.reach;
        for b in &mut self.buildings {
            b.fade = if b.blocking {
                js_min(1.0, b.fade + step)
            } else {
                js_max(0.0, b.fade - step)
            };
            if b.blocking {
                Self::region(b, reach);
            }
        }
        // One box per building: the part of it round the sight lines, nearest the target first
        let Some(target) = points.first() else {
            return Vec::new();
        };
        let d2 = |b: &Building| {
            let cx = (b.region.0[0] + b.region.1[0]) / 2.0 - target[0];
            let cz = (b.region.0[2] + b.region.1[2]) / 2.0 - target[2];
            cx * cx + cz * cz
        };
        let mut shown: Vec<&Building> = self.buildings.iter().filter(|b| b.fade > 0.0 && b.has_region).collect();
        shown.sort_by(|a, b| d2(a).partial_cmp(&d2(b)).unwrap_or(std::cmp::Ordering::Equal));
        shown
            .iter()
            .take(BLOCKER_SLOTS)
            .map(|b| SeeThroughBlocker {
                min: b.region.0,
                max: b.region.1,
                fade: b.fade,
            })
            .collect()
    }

    /// `region`: the part of a building to make see-through: every box of it
    /// whose footprint overlaps a box a sight line passed through, top to
    /// bottom (a tower's floors and the balconies the line met are one
    /// block; the far wing of an L is left out).
    fn region(b: &mut Building, reach: f64) {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for m in &b.boxes {
            let over = b.hit.iter().any(|&h| {
                let hit = &b.boxes[h];
                m.min[0] <= hit.max[0] && hit.min[0] <= m.max[0] && m.min[2] <= hit.max[2] && hit.min[2] <= m.max[2]
            });
            if !over {
                continue;
            }
            minimize(&mut min, m.min);
            maximize(&mut max, m.max);
        }
        b.has_region = min[0].is_finite();
        if b.has_region && reach > 0.0 {
            min[0] -= reach;
            min[2] -= reach;
            max[0] += reach;
            max[2] += reach;
        }
        b.region = (min, max);
    }
}
