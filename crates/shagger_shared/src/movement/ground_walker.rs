//! SHAG `src/engine/movement/GroundWalker.ts`.
//!
//! A character walking the ground of a BSP map with SHAG's collision: goes to
//! a clicked point by a [`GroundPath`] (A* over cells probed against the
//! collision world), or is steered straight at a point that moves (a held
//! mouse button), sliding along walls and stepping up stairs with the
//! engine's Q3 step-slide move. Gravity pulls it down off ledges.
//!
//! [`CollisionGroundProbe`] is the path search's view of the same collision,
//! with the same box, so the path only goes where the walk can.
//!
//! Babylon axes (Y up), feet positions. Off until the game makes one.
//!
//! What changed: the walker owns its collision through the probe, which the
//! path search owns (`paths.probe.backend`); pass `&mut backend`, a
//! [`TiledCollision`](crate::physics::tiled_collision::TiledCollision) or an
//! `Rc<RefCell<_>>` to share one. `GroundWalker.onLoadedMap` has no
//! counterpart: SHAGGER keeps no global collision manager, so the game
//! passes the loaded map's backend to [`GroundWalker::new`].

use super::ground_path::{GroundPath, GroundPathOptions, GroundPoint, GroundProbe};
use crate::js::{js_hypot, js_max, js_min, js_sin};
use crate::physics::collision_backend::TraceOptions;
use crate::physics::player_physics_constants::{PLAYER_MINS_Z, STEPSIZE};
use crate::physics::tiled_collision::GroundCollision;
use crate::server::simulation::types::Vec3;

/// `GroundBody`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundBody {
    /// Box half width (world units).
    pub radius: f64,
    /// Box height.
    pub height: f64,
    /// Most a walk may drop in one cell and still count as walking (world units).
    pub drop: f64,
}

impl Default for GroundBody {
    fn default() -> Self {
        Self {
            radius: 14.0,
            height: 56.0,
            drop: 40.0,
        }
    }
}

/// The trace box's origin sits this share of the height above the feet, as SHAG's player box does.
const ORIGIN_SHARE: f64 = -PLAYER_MINS_Z / 64.0;

fn feet(p: Vec3) -> GroundPoint {
    GroundPoint::new(p.x, p.y, p.z)
}

fn box_options(radius: f64, height: f64) -> TraceOptions {
    TraceOptions {
        radius: Some(radius),
        height: Some(height),
        content_mask: None,
    }
}

/// `CollisionGroundProbe`: the path search's probe over SHAG's sweep collision.
pub struct CollisionGroundProbe<C> {
    pub backend: C,
    pub body: GroundBody,
}

impl<C: GroundCollision> CollisionGroundProbe<C> {
    #[must_use]
    pub fn new(backend: C, body: GroundBody) -> Self {
        Self { backend, body }
    }

    /// `originHeight`.
    #[must_use]
    pub fn origin_height(&self) -> f64 {
        self.body.height * ORIGIN_SHARE
    }

    fn trace_options(&self) -> TraceOptions {
        box_options(self.body.radius, self.body.height)
    }

    /// `obstacleTop`: how tall the obstacle at `x`, `z` stands over a floor
    /// at `floor_y`: a thin trace down from `reach` above the floor, so a
    /// drum reads about 32 and a wall `reach` or more (the top of whatever it
    /// hits first, or `reach` when it starts inside something). 0 where
    /// nothing stands. SHAG's default `reach` is 160.
    pub fn obstacle_top(&mut self, x: f64, z: f64, floor_y: f64, reach: f64) -> f64 {
        let from = Vec3::new(x, floor_y + reach, z);
        let to = Vec3::new(x, floor_y + 2.0, z);
        let down = self.backend.trace(from, to, box_options(2.0, 2.0));
        if down.start_solid || down.all_solid {
            return reach;
        }
        if down.fraction >= 1.0 {
            return 0.0;
        }
        js_max(0.0, down.end_pos.y - floor_y)
    }
}

impl<C: GroundCollision> GroundProbe for CollisionGroundProbe<C> {
    fn ground(&mut self, x: f64, z: f64, near_y: f64) -> Option<f64> {
        let lift = self.origin_height();
        // From a step above, down past a short drop
        let from = Vec3::new(x, near_y + lift + STEPSIZE + 2.0, z);
        let to = Vec3::new(x, near_y + lift - self.body.drop, z);
        let down = self.backend.trace(from, to, self.trace_options());
        if down.start_solid || down.all_solid || down.fraction >= 1.0 {
            return None;
        }
        // Floors only, not a steep slope or the top of a wall
        match down.normal {
            Some(n) if !(n.y < 0.7) => Some(down.end_pos.y - lift),
            _ => None,
        }
    }

    fn passable(&mut self, a: GroundPoint, b: GroundPoint) -> bool {
        let lift = self.origin_height();
        let dx = b.x - a.x;
        let dz = b.z - a.z;
        let length = js_hypot(&[dx, dz]);
        if length < 1e-3 {
            return true;
        }
        // Straight across, a step up, so a stair or kerb is not a wall
        let y = js_max(a.y, b.y) + lift + STEPSIZE;
        let across = self
            .backend
            .trace(Vec3::new(a.x, y, a.z), Vec3::new(b.x, y, b.z), self.trace_options());
        if across.start_solid || across.fraction < 1.0 {
            return false;
        }
        // And ground all the way: no hole or drop on the way (sampled every 16 units)
        let samples = (length / 16.0).floor() as u64;
        let mut at = a.y;
        for s in 1..=samples {
            let t = s as f64 / (samples + 1) as f64;
            let Some(ground) = self.ground(a.x + dx * t, a.z + dz * t, at) else {
                return false;
            };
            at = ground;
        }
        (at - b.y).abs() <= STEPSIZE + self.body.drop
    }
}

/// `WalkMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkMode {
    Idle,
    Path,
    Steer,
}

/// `GroundWalkerOptions`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundWalkerOptions {
    /// Walking speed, units a second.
    pub speed: f64,
    /// Close enough to a waypoint (units).
    pub reach: f64,
    pub body: GroundBody,
    pub path: GroundPathOptions,
}

impl Default for GroundWalkerOptions {
    fn default() -> Self {
        Self {
            speed: 120.0,
            reach: 6.0,
            body: GroundBody::default(),
            path: GroundPathOptions::default(),
        }
    }
}

const GRAVITY: f64 = 800.0;
/// Deepest fall before the walker is put back on the last ground it stood on.
const FALL_LIMIT: f64 = 96.0;

/// `HopOptions`: how high a hop climbs onto (units over the feet), how far
/// it reaches, and how long it lasts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HopOptions {
    pub up: f64,
    pub reach: f64,
    pub seconds: f64,
}

impl Default for HopOptions {
    fn default() -> Self {
        Self {
            up: 48.0,
            reach: 56.0,
            seconds: 0.42,
        }
    }
}

/// A hop under way: from and to (feet), its top over the higher end, and the time.
#[derive(Debug, Clone, Copy)]
struct Hop {
    from: Vec3,
    to: Vec3,
    arc: f64,
    seconds: f64,
    time: f64,
}

/// Called when a fall is caught: where it had fallen to, and the ground it goes back to.
pub type FallHandler = Box<dyn FnMut(Vec3, Vec3)>;

/// `GroundWalker`.
pub struct GroundWalker<C> {
    /// Feet position (Babylon).
    pub position: Vec3,
    /// Ground heading of the last move (unit, XZ).
    pub heading: Vec3,
    pub options: GroundWalkerOptions,
    /// The path search, which owns the probe (`paths.probe`) and through it the collision.
    pub paths: GroundPath<CollisionGroundProbe<C>>,
    pub mode: WalkMode,
    /// Distance walked, for the walk cycle.
    pub stride: f64,
    /// Whether it moved in the last update.
    pub moving: bool,
    /// The path being walked (feet points), for debugging and drawing.
    pub path: Vec<GroundPoint>,
    pub on_fall: Option<FallHandler>,
    steer_at: Option<Vec3>,
    fall: f64,
    stuck: f64,
    origin: Vec3,
    /// The last feet point that stood on ground.
    safe: Option<Vec3>,
    hop: Option<Hop>,
}

impl<C: GroundCollision> GroundWalker<C> {
    /// A walker with its feet at `feet`, settled onto the ground below.
    pub fn new(backend: C, feet: Vec3, options: GroundWalkerOptions) -> Self {
        let probe = CollisionGroundProbe::new(backend, options.body);
        let mut walker = Self {
            position: feet,
            heading: Vec3::new(0.0, 0.0, 1.0),
            options,
            paths: GroundPath::new(probe, options.path),
            mode: WalkMode::Idle,
            stride: 0.0,
            moving: false,
            path: Vec::new(),
            on_fall: None,
            steer_at: None,
            fall: 0.0,
            stuck: 0.0,
            origin: Vec3::zero(),
            safe: None,
            hop: None,
        };
        walker.settle(64.0, 0.0);
        walker
    }

    /// `probe`.
    pub fn probe(&mut self) -> &mut CollisionGroundProbe<C> {
        &mut self.paths.probe
    }

    fn origin_height(&self) -> f64 {
        self.paths.probe.origin_height()
    }

    fn trace_options(&self) -> TraceOptions {
        box_options(self.options.body.radius, self.options.body.height)
    }

    /// `goTo`: walk to a point by a path. Returns whether there is anywhere to go.
    pub fn go_to(&mut self, point: Vec3) -> bool {
        self.steer_at = None;
        let result = self.paths.find(feet(self.position), feet(point));
        self.path = result.map(|r| r.points).unwrap_or_default();
        self.mode = if self.path.is_empty() {
            WalkMode::Idle
        } else {
            WalkMode::Path
        };
        self.stuck = 0.0;
        !self.path.is_empty()
    }

    /// `steer`: walk straight at `point` until `stop` (call each frame with where the cursor is).
    pub fn steer(&mut self, point: Vec3) {
        self.path.clear();
        self.mode = WalkMode::Steer;
        self.steer_at = Some(point);
    }

    /// `stop`.
    pub fn stop(&mut self) {
        self.mode = WalkMode::Idle;
        self.path.clear();
        self.steer_at = None;
    }

    /// `shove`: move the feet by `motion` (along the ground) as a push from
    /// outside, a shove or a knock: the same step and slide against walls as
    /// walking, so nothing pushes the walker into a building or off the
    /// ground. Leaves the walk's goal as it was.
    pub fn shove(&mut self, motion: Vec3) {
        if motion.x * motion.x + motion.z * motion.z < 1e-6 {
            return;
        }
        let lift = self.origin_height();
        self.origin = Vec3::new(self.position.x, self.position.y + lift, self.position.z);
        let end = self.walk(Vec3::new(motion.x, 0.0, motion.z));
        self.position = Vec3::new(end.x, end.y - lift, end.z);
    }

    /// `hopping`: whether a hop is under way.
    #[must_use]
    pub fn hopping(&self) -> bool {
        self.hop.is_some()
    }

    /// `hopShare`: how far through the hop, 0..1 (0 when not hopping).
    #[must_use]
    pub fn hop_share(&self) -> f64 {
        self.hop.map_or(0.0, |h| js_min(1.0, h.time / h.seconds))
    }

    /// `jump`: hop along `direction` (XZ): onto the nearest ground ahead
    /// that is up to `up` higher than the feet (a ledge, a kerb too tall to
    /// step) or no deeper than the walker's drop, with room for the body over
    /// the way; where there is none, straight up and down on the spot.
    /// Returns whether it hopped (not while falling or already hopping).
    pub fn jump(&mut self, direction: Vec3, o: HopOptions) -> bool {
        if self.hop.is_some() || self.fall > 0.0 {
            return false;
        }
        let length = js_hypot(&[direction.x, direction.z]);
        let feet_y = self.position.y;
        let mut to: Option<Vec3> = None;
        if length > 1e-4 {
            let dx = direction.x / length;
            let dz = direction.z / length;
            let options = self.trace_options();
            // The highest a body may rise to: what is overhead caps it
            let lift = self.origin_height();
            let origin = Vec3::new(self.position.x, feet_y + lift, self.position.z);
            let up = Vec3::new(self.position.x, feet_y + lift + o.up + 8.0, self.position.z);
            let rise = self.paths.probe.backend.trace(origin, up, options);
            let top = if rise.start_solid {
                0.0
            } else {
                rise.end_pos.y - origin.y
            };
            let mut d = 16.0;
            while d <= o.reach && top > STEPSIZE {
                let x = self.position.x + dx * d;
                let z = self.position.z + dz * d;
                // Ground below the highest the hop reaches, then room across at that height
                let reach_y = feet_y + js_min(o.up, top - 8.0) - STEPSIZE - 2.0;
                let ground = self.paths.probe.ground(x, z, reach_y);
                let Some(ground) = ground.filter(|g| !(*g > feet_y + o.up || *g < feet_y - self.options.body.drop))
                else {
                    d += 8.0;
                    continue;
                };
                let over = js_max(ground, feet_y) + lift + js_min(8.0, top - (ground - feet_y));
                let across = self.paths.probe.backend.trace(
                    Vec3::new(self.position.x, over, self.position.z),
                    Vec3::new(x, over, z),
                    options,
                );
                if across.start_solid || across.fraction < 1.0 {
                    break;
                }
                // A hop is for getting up or over: plain ground within a step ahead is a walk, keep looking past it
                if (ground - feet_y).abs() <= STEPSIZE && d < o.reach {
                    to.get_or_insert(Vec3::new(x, ground, z));
                    d += 8.0;
                    continue;
                }
                to = Some(Vec3::new(x, ground, z));
                break;
            }
            if to.is_some() {
                self.heading = Vec3::new(dx, 0.0, dz);
            }
        }
        let to = to.unwrap_or(self.position);
        self.stop();
        self.hop = Some(Hop {
            from: self.position,
            to,
            arc: 18.0,
            seconds: o.seconds,
            time: 0.0,
        });
        true
    }

    fn update_hop(&mut self, dt: f64) {
        let Some(hop) = self.hop.as_mut() else { return };
        hop.time += dt;
        let hop = *hop;
        let t = js_min(1.0, hop.time / hop.seconds);
        // Up onto a ledge: at its height by mid-air; down: along the way. A small arc over both
        let rise = if hop.to.y > hop.from.y { js_min(1.0, t * 2.0) } else { t };
        let y = hop.from.y + (hop.to.y - hop.from.y) * rise + hop.arc * js_sin(t * std::f64::consts::PI);
        self.position = Vec3::new(
            hop.from.x + (hop.to.x - hop.from.x) * t,
            y,
            hop.from.z + (hop.to.z - hop.from.z) * t,
        );
        self.moving = false;
        if t >= 1.0 {
            self.position = hop.to;
            self.hop = None;
            self.fall = 0.0;
            self.settle(STEPSIZE, 0.0);
        }
    }

    /// `place`: put the walker at a feet point at once.
    pub fn place(&mut self, at: Vec3) {
        self.hop = None;
        self.position = at;
        self.stop();
        self.settle(64.0, 0.0);
    }

    /// `update`.
    pub fn update(&mut self, dt: f64) {
        let step = js_min(0.1, dt);
        if self.hop.is_some() {
            self.update_hop(step);
            return;
        }
        let goal = self.next_goal();
        self.moving = false;
        if let Some(goal) = goal {
            let dx = goal.x - self.position.x;
            let dz = goal.z - self.position.z;
            let distance = js_hypot(&[dx, dz]);
            let travel = js_min(distance, self.options.speed * step);
            if travel > 0.01 {
                let motion = Vec3::new((dx / distance) * travel, 0.0, (dz / distance) * travel);
                let lift = self.origin_height();
                self.origin = Vec3::new(self.position.x, self.position.y + lift, self.position.z);
                let end = self.walk(motion);
                let moved = js_hypot(&[end.x - self.origin.x, end.z - self.origin.z]);
                self.position = Vec3::new(end.x, end.y - lift, end.z);
                self.heading = Vec3::new(dx / distance, 0.0, dz / distance);
                if moved > 0.05 {
                    self.moving = true;
                    self.stride += moved;
                }
                // Blocked for a while (pushed against a wall the path did not know): give up
                if moved < travel * 0.2 {
                    self.stuck += step;
                } else {
                    self.stuck = 0.0;
                }
                if self.stuck > 0.6 && self.mode == WalkMode::Path {
                    self.stop();
                }
            }
        }
        self.settle(STEPSIZE, step);
    }

    /// The step-slide move from `self.origin`, kept on the ground: a move
    /// that would leave standing ground (the edge of the map, a drop deeper
    /// than `body.drop`) is tried along each axis alone, so the body slides
    /// along the edge, and otherwise not made.
    fn walk(&mut self, motion: Vec3) -> Vec3 {
        let feet_y = self.position.y;
        let lift = self.origin_height();
        let options = self.trace_options();
        let tries = [motion, Vec3::new(motion.x, 0.0, 0.0), Vec3::new(0.0, 0.0, motion.z)];
        for attempt in tries {
            if attempt.length_squared() < 1e-6 {
                continue;
            }
            let end = self.paths.probe.backend.step_slide_move(self.origin, attempt, options);
            if self
                .paths
                .probe
                .ground(end.x, end.z, js_max(feet_y, end.y - lift))
                .is_some()
            {
                return end;
            }
        }
        self.origin
    }

    /// Where to head now, advancing along the path; `None` when there is nowhere to go.
    fn next_goal(&mut self) -> Option<GroundPoint> {
        if self.mode == WalkMode::Steer
            && let Some(at) = self.steer_at
        {
            let d = js_hypot(&[at.x - self.position.x, at.z - self.position.z]);
            return (d > self.options.reach).then(|| feet(at));
        }
        if self.mode != WalkMode::Path {
            return None;
        }
        while let Some(&next) = self.path.first() {
            let d = js_hypot(&[next.x - self.position.x, next.z - self.position.z]);
            if d > self.options.reach {
                return Some(next);
            }
            self.path.remove(0);
        }
        self.mode = WalkMode::Idle;
        None
    }

    /// Stand on the ground below, within `reach`; otherwise fall.
    fn settle(&mut self, reach: f64, dt: f64) {
        let lift = self.origin_height();
        let origin = Vec3::new(self.position.x, self.position.y + lift + 1.0, self.position.z);
        self.origin = origin;
        let drop = js_max(reach, self.fall * dt) + 1.0;
        let down = Vec3::new(origin.x, origin.y - drop, origin.z);
        let options = self.trace_options();
        let hit = self.paths.probe.backend.trace(origin, down, options);
        if hit.start_solid {
            return;
        }
        if hit.fraction < 1.0 {
            self.position.y = hit.end_pos.y - lift;
            self.fall = 0.0;
            self.safe = Some(self.position);
        } else if dt > 0.0 {
            self.fall = js_min(2000.0, self.fall + GRAVITY * dt);
            self.position.y -= self.fall * dt;
            // Never through the world: a fall deeper than a storey goes back to the last ground stood on
            if let Some(safe) = self.safe
                && self.position.y < safe.y - FALL_LIMIT
            {
                if let Some(on_fall) = self.on_fall.as_mut() {
                    on_fall(self.position, safe);
                }
                self.position = safe;
                self.fall = 0.0;
                self.stop();
            }
        }
    }
}
