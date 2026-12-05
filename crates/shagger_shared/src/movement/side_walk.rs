//! SHAG `src/engine/movement/SideWalk.ts`.
//!
//! Walking in a side view (a cutaway building, a side-scrolling arena):
//! characters walk along floors, lanes that run along x at a fixed depth, and
//! change floors only by stairs and lifts. Stairs are paths that are walked
//! for the character, step by step, so they can run back into the depth of
//! the scene and out again (nothing to steer, no collision); a lift is a car
//! that runs between stops, carrying whoever stands in it.
//!
//! Plain numbers in the map's own axes (x along, y depth, z up), no scene:
//! the game turns positions into whatever it draws. [`SideWalkMap`] holds
//! the layout and plans routes; [`SideWalker`] follows them; [`SideLift`] is
//! a car.
//!
//! What changed: a walker does not keep the map and the lifts; the calls
//! that read them take them (`go_to`, `steer`, `nearby_link`, `update`), so
//! the game can step the lifts between walker updates. Floor indices that
//! the TypeScript writes as -1 for "none" are `None`.

use std::collections::HashMap;

use crate::js::{js_hypot, js_max, js_min, js_round, js_sign};

/// `Vec3`: x along, y depth, z up.
pub type Vec3 = [f64; 3];

/// `WalkFloor`: a walkable floor, x from `x0` to `x1` at height `z`, walked at depth `y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkFloor {
    pub x0: f64,
    pub x1: f64,
    pub z: f64,
    pub y: f64,
}

/// `WalkStairs`: a path from a point on one floor to a point on another, walked as it is.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkStairs {
    pub path: Vec<Vec3>,
}

/// `WalkLift`: a car at `x` (its middle), stopping at heights `stops`, `speed` units a second.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkLift {
    pub x: f64,
    /// Depth the car's riders stand at.
    pub y: f64,
    pub stops: Vec<f64>,
    pub speed: f64,
    /// Half the car's width: riders stand inside it, and a floor must reach it.
    pub half: f64,
}

/// `RouteLeg`: one leg of a route.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RouteLeg {
    Walk { floor: usize, x: f64 },
    Stairs { stairs: usize, reverse: bool },
    Lift { lift: usize, from: f64, to: f64 },
}

/// How far above a floor a point may be and still count as on it.
const FLOOR_REACH: f64 = 48.0;

fn length(a: Vec3, b: Vec3) -> f64 {
    js_hypot(&[b[0] - a[0], b[1] - a[1], b[2] - a[2]])
}

/// Where a link touches a floor, for route planning.
struct Door {
    floor: usize,
    x: f64,
    leg: RouteLeg,
    /// The floor and x the leg comes out at.
    to_floor: usize,
    to_x: f64,
    cost: f64,
}

/// `SideWalkMap`.
#[derive(Debug, Clone, PartialEq)]
pub struct SideWalkMap {
    pub floors: Vec<WalkFloor>,
    pub stairs: Vec<WalkStairs>,
    pub lifts: Vec<WalkLift>,
    /// How much slower than walking a lift ride counts, so short trips take the stairs.
    pub lift_cost: f64,
}

impl Default for SideWalkMap {
    fn default() -> Self {
        Self {
            floors: Vec::new(),
            stairs: Vec::new(),
            lifts: Vec::new(),
            lift_cost: 1.5,
        }
    }
}

impl SideWalkMap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `addFloor`.
    pub fn add_floor(&mut self, floor: WalkFloor) -> usize {
        self.floors.push(WalkFloor {
            x0: js_min(floor.x0, floor.x1),
            x1: js_max(floor.x0, floor.x1),
            ..floor
        });
        self.floors.len() - 1
    }

    /// `addStairs`. An error, as the TypeScript throws, for fewer than two points.
    pub fn add_stairs(&mut self, path: &[Vec3]) -> Result<usize, &'static str> {
        if path.len() < 2 {
            return Err("A stair needs at least two points");
        }
        self.stairs.push(WalkStairs { path: path.to_vec() });
        Ok(self.stairs.len() - 1)
    }

    /// `addLift`: its stops sorted, lowest first.
    pub fn add_lift(&mut self, lift: WalkLift) -> usize {
        let mut stops = lift.stops.clone();
        // `(a, b) => a - b`: NaN compares as equal, as V8's sort treats a NaN result.
        stops.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        self.lifts.push(WalkLift { stops, ..lift });
        self.lifts.len() - 1
    }

    /// `floorAt`: the floor a point stands on (the nearest one at or below
    /// it, reaching its x). SHAG's default `slack` is 0.
    #[must_use]
    pub fn floor_at(&self, x: f64, z: f64, slack: f64) -> Option<usize> {
        let mut best = None;
        let mut gap = f64::INFINITY;
        for (index, floor) in self.floors.iter().enumerate() {
            if x < floor.x0 - slack || x > floor.x1 + slack {
                continue;
            }
            let above = z - floor.z;
            if above < -8.0 || above > FLOOR_REACH {
                continue;
            }
            if above.abs() < gap {
                gap = above.abs();
                best = Some(index);
            }
        }
        best
    }

    /// `nearestFloor`: the floor nearest a point anywhere in the view (for a
    /// click), and the x on it.
    #[must_use]
    pub fn nearest_floor(&self, x: f64, z: f64) -> Option<(usize, f64)> {
        let mut best = None;
        let mut cost = f64::INFINITY;
        for (index, floor) in self.floors.iter().enumerate() {
            let cx = js_max(floor.x0, js_min(floor.x1, x));
            // A click belongs to the storey it is in: above the floor counts less than below it
            let dz = if z >= floor.z {
                (z - floor.z) * 0.5
            } else {
                (floor.z - z) * 2.0
            };
            let d = (cx - x).abs() + dz;
            if d < cost {
                cost = d;
                best = Some((index, cx));
            }
        }
        best
    }

    /// `stairsLength`: total length of a stair's path.
    #[must_use]
    pub fn stairs_length(&self, index: usize) -> f64 {
        let path = &self.stairs[index].path;
        let mut total = 0.0;
        for i in 1..path.len() {
            total += length(path[i - 1], path[i]);
        }
        total
    }

    fn doors(&self) -> Vec<Door> {
        let mut doors = Vec::new();
        for (index, stair) in self.stairs.iter().enumerate() {
            let a = stair.path[0];
            let b = stair.path[stair.path.len() - 1];
            let (Some(fa), Some(fb)) = (self.floor_at(a[0], a[2], 1.0), self.floor_at(b[0], b[2], 1.0)) else {
                continue;
            };
            let cost = self.stairs_length(index);
            doors.push(Door {
                floor: fa,
                x: a[0],
                to_floor: fb,
                to_x: b[0],
                cost,
                leg: RouteLeg::Stairs {
                    stairs: index,
                    reverse: false,
                },
            });
            doors.push(Door {
                floor: fb,
                x: b[0],
                to_floor: fa,
                to_x: a[0],
                cost,
                leg: RouteLeg::Stairs {
                    stairs: index,
                    reverse: true,
                },
            });
        }
        for (index, lift) in self.lifts.iter().enumerate() {
            for &from in &lift.stops {
                let Some(fa) = self.floor_at(lift.x, from, lift.half) else {
                    continue;
                };
                for &to in &lift.stops {
                    if to == from {
                        continue;
                    }
                    let Some(fb) = self.floor_at(lift.x, to, lift.half) else {
                        continue;
                    };
                    doors.push(Door {
                        floor: fa,
                        x: lift.x,
                        to_floor: fb,
                        to_x: lift.x,
                        cost: (to - from).abs() * self.lift_cost + 40.0,
                        leg: RouteLeg::Lift { lift: index, from, to },
                    });
                }
            }
        }
        doors
    }

    /// `route`: the route from (`floor`, `x`) to (`to_floor`, `to_x`): walks
    /// along floors and the stairs and lift rides between them, shortest
    /// first. `None` when there is no way.
    #[must_use]
    pub fn route(&self, floor: usize, x: f64, to_floor: usize, to_x: f64) -> Option<Vec<RouteLeg>> {
        if floor >= self.floors.len() || to_floor >= self.floors.len() {
            return None;
        }
        let clamp_x = |f: usize, v: f64| js_max(self.floors[f].x0, js_min(self.floors[f].x1, v));
        let to_x = clamp_x(to_floor, to_x);
        if floor == to_floor {
            return Some(vec![RouteLeg::Walk { floor, x: to_x }]);
        }
        // Dijkstra over states (floor, x), entered by doors
        struct State {
            floor: usize,
            x: f64,
            cost: f64,
            legs: Vec<RouteLeg>,
        }
        let doors = self.doors();
        let mut open = vec![State {
            floor,
            x,
            cost: 0.0,
            legs: Vec::new(),
        }];
        // Keyed as the TypeScript's `${floor}:${Math.round(x)}`, where -0 reads as 0.
        let mut settled: HashMap<(usize, u64), f64> = HashMap::new();
        let mut best: Option<State> = None;
        while !open.is_empty() {
            // A stable sort, as V8's; `a.cost - b.cost` with NaN compares as equal.
            open.sort_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap_or(std::cmp::Ordering::Equal));
            let here = open.remove(0);
            if best.as_ref().is_some_and(|b| here.cost >= b.cost) {
                break;
            }
            let key = (here.floor, (js_round(here.x) + 0.0).to_bits());
            if settled.get(&key).copied().unwrap_or(f64::INFINITY) <= here.cost {
                continue;
            }
            settled.insert(key, here.cost);
            if here.floor == to_floor {
                let cost = here.cost + (to_x - here.x).abs();
                if best.as_ref().is_none_or(|b| cost < b.cost) {
                    let mut legs = here.legs.clone();
                    legs.push(RouteLeg::Walk {
                        floor: to_floor,
                        x: to_x,
                    });
                    best = Some(State {
                        floor: here.floor,
                        x: here.x,
                        cost,
                        legs,
                    });
                }
            }
            for door in &doors {
                if door.floor != here.floor {
                    continue;
                }
                let walk = (door.x - here.x).abs();
                let mut legs = here.legs.clone();
                if walk > 0.5 {
                    legs.push(RouteLeg::Walk {
                        floor: here.floor,
                        x: door.x,
                    });
                }
                legs.push(door.leg);
                open.push(State {
                    floor: door.to_floor,
                    x: door.to_x,
                    cost: here.cost + walk + door.cost,
                    legs,
                });
            }
        }
        best.map(|b| b.legs)
    }
}

/// `SideLift`: a lift car, where it is and where it is going.
#[derive(Debug, Clone, PartialEq)]
pub struct SideLift {
    pub spec: WalkLift,
    pub z: f64,
    target: f64,
}

impl SideLift {
    #[must_use]
    pub fn new(spec: WalkLift) -> Self {
        let z = spec.stops.first().copied().unwrap_or(0.0);
        Self { spec, z, target: z }
    }

    /// `call`.
    pub fn call(&mut self, z: f64) {
        self.target = z;
    }

    /// `moving`.
    #[must_use]
    pub fn moving(&self) -> bool {
        (self.target - self.z).abs() > 0.01
    }

    /// `update`: returns how far the car moved this step.
    pub fn update(&mut self, dt: f64) -> f64 {
        let delta = self.target - self.z;
        let step = js_sign(delta) * js_min(delta.abs(), self.spec.speed * dt);
        self.z += step;
        step
    }

    /// `at`.
    #[must_use]
    pub fn at(&self, z: f64) -> bool {
        (self.z - z).abs() < 0.01
    }
}

/// `WalkerState`: what a walker is doing, for drawing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkerState {
    Idle,
    Walk,
    Stairs,
    Wait,
    Ride,
}

/// `SideWalker`: a character in the side view, following routes.
#[derive(Debug, Clone, PartialEq)]
pub struct SideWalker {
    pub position: Vec3,
    pub floor: usize,
    pub state: WalkerState,
    /// Walking speed, units a second.
    pub speed: f64,
    /// Stairs are taken at this speed.
    pub stair_speed: f64,
    /// +1 facing +x, -1 facing -x.
    pub facing: f64,
    /// Distance walked, for the walk cycle.
    pub stride: f64,
    legs: Vec<RouteLeg>,
    along: f64,
    steered: bool,
}

impl SideWalker {
    #[must_use]
    pub fn new(map: &SideWalkMap, floor: usize, x: f64) -> Self {
        let f = map.floors[floor];
        Self {
            position: [x, f.y, f.z],
            floor,
            state: WalkerState::Idle,
            speed: 70.0,
            stair_speed: 46.0,
            facing: 1.0,
            stride: 0.0,
            legs: Vec::new(),
            along: 0.0,
            steered: false,
        }
    }

    /// `busy`.
    #[must_use]
    pub fn busy(&self) -> bool {
        !self.legs.is_empty()
    }

    /// `committed`: taking stairs or riding; direct steering waits until it is done.
    #[must_use]
    pub fn committed(&self) -> bool {
        self.legs
            .first()
            .is_some_and(|leg| !matches!(leg, RouteLeg::Walk { .. }))
    }

    /// `goTo`: go to x on a floor, by whatever stairs and lifts it takes.
    /// Returns false when there is no way.
    pub fn go_to(&mut self, map: &SideWalkMap, floor: usize, x: f64) -> bool {
        if self.committed() {
            return false;
        }
        let Some(legs) = map.route(self.floor, self.position[0], floor, x) else {
            return false;
        };
        self.legs = legs;
        self.along = 0.0;
        true
    }

    /// `take`: take a given stair or lift ride now (the player pressed up or down next to it).
    pub fn take(&mut self, leg: RouteLeg) {
        if self.committed() {
            return;
        }
        self.legs = vec![leg];
        self.along = 0.0;
    }

    /// `steer`: step along the current floor by input, -1..1 (cancels a
    /// walk in progress, not a climb).
    pub fn steer(&mut self, map: &SideWalkMap, direction: f64, dt: f64) {
        if self.committed() || direction == 0.0 {
            return;
        }
        self.legs.clear();
        let f = map.floors[self.floor];
        let x = js_max(f.x0, js_min(f.x1, self.position[0] + direction * self.speed * dt));
        self.stride += (x - self.position[0]).abs();
        if (x - self.position[0]).abs() > 1e-3 {
            self.steered = true;
        }
        self.facing = if direction > 0.0 { 1.0 } else { -1.0 };
        self.position[0] = x;
    }

    /// `nearbyLink`: the stair or lift ride that starts within `reach` of the
    /// walker going up (`dir` 1) or down (-1), if any. SHAG's default
    /// `reach` is 40.
    #[must_use]
    pub fn nearby_link(&self, map: &SideWalkMap, dir: i32, reach: f64) -> Option<RouteLeg> {
        let [x, _, z] = self.position;
        let dir_f = f64::from(dir);
        let mut best = None;
        let mut gap = reach;
        for (index, stair) in map.stairs.iter().enumerate() {
            let a = stair.path[0];
            let b = stair.path[stair.path.len() - 1];
            for (start, end, reverse) in [(a, b, false), (b, a, true)] {
                if (start[2] - z).abs() > 8.0 || js_sign(end[2] - start[2]) != dir_f {
                    continue;
                }
                let d = (start[0] - x).abs();
                if d < gap {
                    gap = d;
                    best = Some(RouteLeg::Stairs { stairs: index, reverse });
                }
            }
        }
        for (index, lift) in map.lifts.iter().enumerate() {
            let Some(here) = lift.stops.iter().position(|s| (s - z).abs() < 8.0) else {
                continue;
            };
            let Some(&next) = here.checked_add_signed(dir as isize).and_then(|i| lift.stops.get(i)) else {
                continue;
            };
            // The car is wide: measure to its nearer edge (less a step), not its middle
            let d = js_max(0.0, (lift.x - x).abs() - js_max(0.0, lift.half - 20.0));
            if d < gap {
                gap = d;
                best = Some(RouteLeg::Lift {
                    lift: index,
                    from: lift.stops[here],
                    to: next,
                });
            }
        }
        best
    }

    /// `update`.
    pub fn update(&mut self, map: &SideWalkMap, lifts: &mut [SideLift], dt: f64) {
        let Some(&leg) = self.legs.first() else {
            self.state = if self.steered {
                WalkerState::Walk
            } else {
                WalkerState::Idle
            };
            self.steered = false;
            return;
        };
        match leg {
            RouteLeg::Walk { floor, x } => self.walk(map, floor, x, dt),
            RouteLeg::Stairs { stairs, reverse } => self.climb(map, stairs, reverse, dt),
            RouteLeg::Lift { lift, from, to } => self.ride(map, &mut lifts[lift], from, to, dt),
        }
    }

    fn next(&mut self) {
        self.legs.remove(0);
        self.along = 0.0;
        if self.legs.is_empty() {
            self.state = WalkerState::Idle;
        }
    }

    fn walk(&mut self, map: &SideWalkMap, floor: usize, to_x: f64, dt: f64) {
        let f = map.floors[floor];
        self.floor = floor;
        let delta = to_x - self.position[0];
        let step = js_min(delta.abs(), self.speed * dt);
        if delta.abs() > 1e-3 {
            self.facing = if delta > 0.0 { 1.0 } else { -1.0 };
        }
        self.position[0] += js_sign(delta) * step;
        self.position[1] = f.y;
        self.position[2] = f.z;
        self.stride += step;
        self.state = WalkerState::Walk;
        if (to_x - self.position[0]).abs() < 0.5 {
            self.position[0] = to_x;
            self.next();
        }
    }

    fn climb(&mut self, map: &SideWalkMap, stairs: usize, reverse: bool, dt: f64) {
        let mut path = map.stairs[stairs].path.clone();
        if reverse {
            path.reverse();
        }
        let total = map.stairs_length(stairs);
        self.along = js_min(total, self.along + self.stair_speed * dt);
        self.stride += self.stair_speed * dt;
        self.state = WalkerState::Stairs;
        let mut left = self.along;
        for i in 1..path.len() {
            let a = path[i - 1];
            let b = path[i];
            let l = length(a, b);
            if left <= l || i == path.len() - 1 {
                let t = if l > 0.0 { js_min(1.0, left / l) } else { 1.0 };
                for k in 0..3 {
                    self.position[k] = a[k] + (b[k] - a[k]) * t;
                }
                if (b[0] - a[0]).abs() > 1.0 {
                    self.facing = if b[0] > a[0] { 1.0 } else { -1.0 };
                }
                break;
            }
            left -= l;
        }
        if self.along >= total {
            let end = path[path.len() - 1];
            self.floor = map.floor_at(end[0], end[2], 1.0).unwrap_or(0);
            self.next();
        }
    }

    fn ride(&mut self, map: &SideWalkMap, car: &mut SideLift, from: f64, to: f64, dt: f64) {
        let (spec_x, spec_y, spec_half) = (car.spec.x, car.spec.y, car.spec.half);
        // Phase by `along`: 0 call the car, 1 step in, 2 ride, 3 step out
        if self.along == 0.0 {
            car.call(from);
            self.state = WalkerState::Wait;
            if car.at(from) {
                self.along = 1.0;
            }
            return;
        }
        if self.along == 1.0 {
            let delta = spec_x - self.position[0];
            let step = js_min(delta.abs(), self.speed * dt);
            if delta.abs() > 1e-3 {
                self.facing = if delta > 0.0 { 1.0 } else { -1.0 };
            }
            self.position[0] += js_sign(delta) * step;
            self.position[1] += (spec_y - self.position[1]) * js_min(1.0, dt * 6.0);
            self.stride += step;
            self.state = WalkerState::Walk;
            if delta.abs() < 0.5 {
                self.along = 2.0;
                car.call(to);
            }
            return;
        }
        if self.along == 2.0 {
            car.call(to);
            self.state = WalkerState::Ride;
            self.position[2] = car.z;
            if car.at(to) {
                self.along = 3.0;
                self.floor = map.floor_at(spec_x, to, spec_half).unwrap_or(0);
            }
            return;
        }
        let f = map.floors[self.floor];
        self.position[2] = f.z;
        self.position[1] += (f.y - self.position[1]) * js_min(1.0, dt * 6.0);
        if (self.position[1] - f.y).abs() < 0.5 {
            self.position[1] = f.y;
            self.next();
        }
    }
}
