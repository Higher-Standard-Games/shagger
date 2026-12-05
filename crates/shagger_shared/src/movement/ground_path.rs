//! SHAG `src/engine/movement/GroundPath.ts`.
//!
//! Paths over the ground for a top-down or isometric view: A* over a grid of
//! cells that is probed as the search reaches it, so nothing is baked and a
//! map needs no navigation mesh. Each cell is a spot of standing ground (its
//! feet height found by the probe), and two neighbouring cells are joined
//! when the probe says a body can walk from one to the other: collision, not
//! the drawn world, decides where a character can go.
//!
//! Stacked ground (a bridge over a street) is two cells at one grid spot:
//! cells are keyed by their grid spot and a height band.
//!
//! When the goal cannot be reached within the search budget, the path goes to
//! the explored cell nearest the goal, so a character goes as far as it can.
//!
//! Plain numbers, Y up (Babylon axes), no scene: the probe is where the
//! collision world comes in (`CollisionGroundProbe` uses SHAG's).
//!
//! What changed: the search owns its probe (`probe`), where the TypeScript
//! shares one object between the walker and the search.

use std::collections::HashMap;

use crate::js::{js_hypot, js_round};

/// `GroundPoint`: a feet point.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GroundPoint {
    pub x: f64,
    /// Feet height.
    pub y: f64,
    pub z: f64,
}

impl GroundPoint {
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
}

/// `GroundProbe`: what the search asks of the world.
pub trait GroundProbe {
    /// The feet height of standing ground at `x`, `z` reachable from feet
    /// height `near_y`, or `None` (a wall, a drop).
    fn ground(&mut self, x: f64, z: f64, near_y: f64) -> Option<f64>;
    /// Whether a body standing at `from` can walk straight to `to` (feet points).
    fn passable(&mut self, from: GroundPoint, to: GroundPoint) -> bool;
}

/// `GroundPathOptions`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundPathOptions {
    /// Grid spacing in world units.
    pub cell: f64,
    /// Most cells the search may expand before it gives up and goes for the nearest one.
    pub max_nodes: usize,
    /// Height band that tells stacked cells apart (world units).
    pub band: f64,
    /// Most cells a straightened path may skip in one stretch (each skip costs a probe).
    pub max_skip: usize,
}

impl Default for GroundPathOptions {
    fn default() -> Self {
        Self {
            cell: 24.0,
            max_nodes: 3000,
            band: 40.0,
            max_skip: 12,
        }
    }
}

/// Neighbour steps: four straight, then four diagonal.
const STEPS: [(i64, i64, f64); 8] = [
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, std::f64::consts::SQRT_2),
    (1, -1, std::f64::consts::SQRT_2),
    (-1, 1, std::f64::consts::SQRT_2),
    (-1, -1, std::f64::consts::SQRT_2),
];

/// A cell's key: grid spot and height band. JavaScript writes them into a
/// string, where `-0` reads as `0`; the `+ 0.0` does the same here.
type Key = (u64, u64, u64);

fn key_of(i: f64, k: f64, band: f64) -> Key {
    ((i + 0.0).to_bits(), (k + 0.0).to_bits(), (band + 0.0).to_bits())
}

#[derive(Debug, Clone)]
struct Node {
    key: Key,
    i: f64,
    k: f64,
    point: GroundPoint,
    g: f64,
    f: f64,
    parent: Option<usize>,
    closed: bool,
    /// Index in the open heap, -1 when not in it.
    heap: isize,
}

/// A binary min-heap on `f`, of indices into the node list.
#[derive(Default)]
struct OpenHeap {
    items: Vec<usize>,
}

impl OpenHeap {
    fn size(&self) -> usize {
        self.items.len()
    }

    fn push(&mut self, nodes: &mut [Node], node: usize) {
        nodes[node].heap = self.items.len() as isize;
        self.items.push(node);
        self.up(nodes, self.items.len() - 1);
    }

    fn pop(&mut self, nodes: &mut [Node]) -> Option<usize> {
        let top = self.items.first().copied();
        let last = self.items.pop();
        if let Some(top) = top {
            nodes[top].heap = -1;
        }
        if let (Some(last), Some(top)) = (last, top)
            && last != top
        {
            self.items[0] = last;
            nodes[last].heap = 0;
            self.down(nodes, 0);
        }
        top
    }

    fn update(&mut self, nodes: &mut [Node], node: usize) {
        self.up(nodes, nodes[node].heap as usize);
    }

    fn up(&mut self, nodes: &mut [Node], index: usize) {
        let mut i = index;
        while i > 0 {
            let parent = (i - 1) >> 1;
            if nodes[self.items[parent]].f <= nodes[self.items[i]].f {
                break;
            }
            self.swap(nodes, i, parent);
            i = parent;
        }
    }

    fn down(&mut self, nodes: &mut [Node], index: usize) {
        let mut i = index;
        loop {
            let l = i * 2 + 1;
            let r = l + 1;
            let mut m = i;
            if l < self.items.len() && nodes[self.items[l]].f < nodes[self.items[m]].f {
                m = l;
            }
            if r < self.items.len() && nodes[self.items[r]].f < nodes[self.items[m]].f {
                m = r;
            }
            if m == i {
                break;
            }
            self.swap(nodes, i, m);
            i = m;
        }
    }

    fn swap(&mut self, nodes: &mut [Node], a: usize, b: usize) {
        self.items.swap(a, b);
        nodes[self.items[a]].heap = a as isize;
        nodes[self.items[b]].heap = b as isize;
    }
}

/// `GroundPathResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundPathResult {
    /// Feet points from just after the start to the end, straightened.
    pub points: Vec<GroundPoint>,
    /// Whether the path ends at the goal (false: at the reachable cell nearest it).
    pub reached: bool,
    /// Cells expanded, for tuning the budget.
    pub expanded: usize,
}

/// `GroundPath`.
pub struct GroundPath<P> {
    pub options: GroundPathOptions,
    pub probe: P,
    /// Ground heights already probed, by grid spot and height band, for one search.
    grounds: HashMap<Key, Option<f64>>,
    links: HashMap<(Key, Key), bool>,
}

impl<P: GroundProbe> GroundPath<P> {
    #[must_use]
    pub fn new(probe: P, options: GroundPathOptions) -> Self {
        Self {
            options,
            probe,
            grounds: HashMap::new(),
            links: HashMap::new(),
        }
    }

    /// `clear`: forget probed ground (the world changed: a door opened, a wall fell).
    pub fn clear(&mut self) {
        self.grounds.clear();
        self.links.clear();
    }

    fn ground_at(&mut self, i: f64, k: f64, near_y: f64) -> Option<f64> {
        let GroundPathOptions { cell, band, .. } = self.options;
        let key = key_of(i, k, js_round(near_y / band));
        if let Some(y) = self.grounds.get(&key) {
            return *y;
        }
        let y = self.probe.ground(i * cell, k * cell, near_y);
        self.grounds.insert(key, y);
        y
    }

    fn linked(&mut self, a: (Key, GroundPoint), b: (Key, GroundPoint)) -> bool {
        // Either order names the same link.
        let key = if a.0 < b.0 { (a.0, b.0) } else { (b.0, a.0) };
        if let Some(known) = self.links.get(&key) {
            return *known;
        }
        let ok = self.probe.passable(a.1, b.1);
        self.links.insert(key, ok);
        ok
    }

    /// `find`: a path from feet point `from` to `to`. `None` when the start
    /// has no ground (never, as written: the start cell stands where the
    /// body stands).
    pub fn find(&mut self, from: GroundPoint, to: GroundPoint) -> Option<GroundPathResult> {
        // Probes are cached for one search: the world may change between searches
        self.clear();
        let GroundPathOptions {
            cell, band, max_nodes, ..
        } = self.options;
        let si = js_round(from.x / cell);
        let sk = js_round(from.z / cell);
        let gi = js_round(to.x / cell);
        let gk = js_round(to.z / cell);
        let mut index: HashMap<Key, usize> = HashMap::new();
        let mut nodes: Vec<Node> = Vec::new();
        let key = |i: f64, k: f64, y: f64| key_of(i, k, js_round(y / band));
        let h = |p: GroundPoint| js_hypot(&[to.x - p.x, to.z - p.z, (to.y - p.y) * 0.5]);
        // The start cell stands where the body stands, whether or not its grid spot has ground
        let start_point = from;
        nodes.push(Node {
            key: key(si, sk, from.y),
            i: si,
            k: sk,
            point: start_point,
            g: 0.0,
            f: h(start_point),
            parent: None,
            closed: false,
            heap: -1,
        });
        index.insert(nodes[0].key, 0);
        let mut open = OpenHeap::default();
        open.push(&mut nodes, 0);
        let mut best = 0;
        let mut best_h = h(start_point);
        let mut expanded = 0;
        let mut goal = None;
        while open.size() > 0 && expanded < max_nodes {
            let Some(node) = open.pop(&mut nodes) else { break };
            nodes[node].closed = true;
            expanded += 1;
            if nodes[node].i == gi && nodes[node].k == gk && (nodes[node].point.y - to.y).abs() < band {
                goal = Some(node);
                break;
            }
            for (di, dk, cost) in STEPS {
                let (ni, nk, npoint, ng) = {
                    let n = &nodes[node];
                    (n.i, n.k, n.point, n.g)
                };
                let i = ni + di as f64;
                let k = nk + dk as f64;
                let Some(y) = self.ground_at(i, k, npoint.y) else {
                    continue;
                };
                let next_key = key(i, k, y);
                let next = index.get(&next_key).copied();
                if next.is_some_and(|n| nodes[n].closed) {
                    continue;
                }
                let point = next.map_or(GroundPoint::new(i * cell, y, k * cell), |n| nodes[n].point);
                let g = ng + cost * cell + (y - npoint.y).abs() * 0.5;
                if next.is_some_and(|n| g >= nodes[n].g) {
                    continue;
                }
                let next = match next {
                    None => {
                        // Only a new link is probed; a cheaper way into a known cell was already
                        if !self.linked((nodes[node].key, npoint), (next_key, point)) {
                            continue;
                        }
                        nodes.push(Node {
                            key: next_key,
                            i,
                            k,
                            point,
                            g,
                            f: g + h(point),
                            parent: Some(node),
                            closed: false,
                            heap: -1,
                        });
                        let n = nodes.len() - 1;
                        index.insert(next_key, n);
                        open.push(&mut nodes, n);
                        n
                    }
                    Some(n) => {
                        if !self.linked((nodes[node].key, npoint), (next_key, point)) {
                            continue;
                        }
                        nodes[n].g = g;
                        nodes[n].f = g + h(point);
                        nodes[n].parent = Some(node);
                        if nodes[n].heap >= 0 {
                            open.update(&mut nodes, n);
                        } else {
                            open.push(&mut nodes, n);
                        }
                        n
                    }
                };
                let d = h(point);
                if d < best_h {
                    best_h = d;
                    best = next;
                }
            }
        }
        let end = goal.unwrap_or(best);
        let mut cells = Vec::new();
        let mut n = Some(end);
        while let Some(i) = n {
            if i == 0 {
                break;
            }
            cells.push(nodes[i].point);
            n = nodes[i].parent;
        }
        cells.reverse();
        // At the goal, stand on the point asked for rather than the cell's middle, when it can be reached
        if goal.is_some() && !cells.is_empty() {
            let last = cells[cells.len() - 1];
            if self.probe.passable(last, to) {
                cells.push(to);
            }
        } else if goal.is_some() && cells.is_empty() && self.probe.passable(from, to) {
            cells.push(to);
        }
        Some(GroundPathResult {
            points: self.straighten(from, &cells),
            reached: goal.is_some(),
            expanded,
        })
    }

    /// Drop the corners a body can walk past in a straight line.
    fn straighten(&mut self, from: GroundPoint, cells: &[GroundPoint]) -> Vec<GroundPoint> {
        if cells.len() < 2 {
            return cells.to_vec();
        }
        let mut out = Vec::new();
        let mut at = from;
        let mut index = 0;
        while index < cells.len() {
            let mut far = index;
            let limit = (cells.len() - 1).min(index + self.options.max_skip);
            let mut j = limit;
            while j > index {
                if self.probe.passable(at, cells[j]) {
                    far = j;
                    break;
                }
                j -= 1;
            }
            out.push(cells[far]);
            at = cells[far];
            index = far + 1;
        }
        out
    }
}
