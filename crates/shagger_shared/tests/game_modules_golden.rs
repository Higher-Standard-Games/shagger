//! The game modules from SHAG's research game against SHAG's own TypeScript
//! (`tools/golden/game_modules.mjs`): `Random`, `Color`, `ArcadeCar`,
//! `SideWalk`, `GroundPath` over a synthetic probe, and `GroundWalker` with
//! `TiledCollision` over synthetic maps. Every number must agree bit for bit.

// The probe's comparisons are the generator's own, NaN included.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod common;

use common::{bytes, f, int, num, s};
use shagger_shared::bsp::bsp_loader::load_collision;
use shagger_shared::core::color::{clamp_byte, hex_rgb, mix_rgb, shade_rgb};
use shagger_shared::core::random::{hash01, place_hash01, seeded_random};
use shagger_shared::js::js_hypot;
use shagger_shared::js::js_round;
use shagger_shared::json::{self, Value};
use shagger_shared::movement::arcade_car::{ArcadeCar, ArcadeCarSpec, CarInput};
use shagger_shared::movement::ground_path::{GroundPath, GroundPathOptions, GroundPoint, GroundProbe};
use shagger_shared::movement::ground_walker::{GroundBody, GroundWalker, GroundWalkerOptions, HopOptions, WalkMode};
use shagger_shared::movement::side_walk::{
    RouteLeg, SideLift, SideWalkMap, SideWalker, WalkFloor, WalkLift, WalkerState,
};
use shagger_shared::physics::sweep_collision_backend::SweepCollisionBackend;
use shagger_shared::physics::tiled_collision::{GroundCollision, TiledCollision};
use shagger_shared::server::simulation::types::Vec3;
use std::cell::RefCell;
use std::rc::Rc;

fn doc() -> Value {
    json::parse(include_str!("golden/game_modules.json")).expect("golden json")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn fs(v: &Value) -> Vec<f64> {
    arr(v).iter().map(f).collect()
}

fn n(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn b(v: &Value) -> bool {
    v.as_bool().expect("bool")
}

fn nums(list: &[f64]) -> Value {
    Value::Array(list.iter().map(|&x| num(x)).collect())
}

fn v3(v: Vec3) -> Value {
    nums(&[v.x, v.y, v.z])
}

fn gp(p: GroundPoint) -> Value {
    nums(&[p.x, p.y, p.z])
}

fn read_v3(v: &Value) -> Vec3 {
    let a = fs(v);
    Vec3::new(a[0], a[1], a[2])
}

fn read_gp(v: &Value) -> GroundPoint {
    let a = fs(v);
    GroundPoint::new(a[0], a[1], a[2])
}

fn opt<T>(v: Option<T>, f: impl FnOnce(T) -> Value) -> Value {
    v.map_or(Value::Null, f)
}

fn idx(i: usize) -> Value {
    int(i as f64)
}

#[test]
fn random_matches_typescript() {
    let d = doc();
    let r = d.get("random").unwrap();
    for case in arr(r.get("seeds").unwrap()) {
        let c = arr(case);
        let mut next = seeded_random(f(&c[0]));
        let got: Vec<f64> = (0..16).map(|_| next.next()).collect();
        assert_eq!(nums(&got), c[1], "seed {}", f(&c[0]));
    }
    for case in arr(r.get("hash").unwrap()) {
        let c = arr(case);
        assert_eq!(num(hash01(f(&c[0]))), c[1], "hash01({})", f(&c[0]));
    }
    for case in arr(r.get("place").unwrap()) {
        let c = arr(case);
        assert_eq!(
            num(place_hash01(f(&c[0]), f(&c[1]))),
            c[2],
            "placeHash01({}, {})",
            f(&c[0]),
            f(&c[1])
        );
    }
}

#[test]
fn color_matches_typescript() {
    let d = doc();
    let c = d.get("color").unwrap();
    for case in arr(c.get("hex").unwrap()) {
        let x = arr(case);
        let got = hex_rgb(s(&x[0]));
        assert_eq!(
            Value::Array(got.iter().map(|&v| int(v)).collect()),
            x[1],
            "hexRgb({:?})",
            s(&x[0])
        );
    }
    for case in arr(c.get("clamp").unwrap()) {
        let x = arr(case);
        assert_eq!(num(clamp_byte(f(&x[0]))), x[1]);
    }
    for case in arr(c.get("shade").unwrap()) {
        let x = arr(case);
        let col = fs(&x[0]);
        assert_eq!(nums(&shade_rgb([col[0], col[1], col[2]], f(&x[1]))), x[2]);
    }
    for case in arr(c.get("mix").unwrap()) {
        let x = arr(case);
        let (a, bb) = (fs(&x[0]), fs(&x[1]));
        assert_eq!(
            nums(&mix_rgb([a[0], a[1], a[2]], [bb[0], bb[1], bb[2]], f(&x[2]))),
            x[3]
        );
    }
}

#[test]
fn arcade_car_matches_typescript() {
    let d = doc();
    for (ci, car) in arr(d.get("cars").unwrap()).iter().enumerate() {
        let spec = fs(car.get("spec").unwrap());
        let mut c = ArcadeCar::new(ArcadeCarSpec {
            max_speed: spec[0],
            max_reverse: spec[1],
            accel: spec[2],
            brake: spec[3],
            roll: spec[4],
            turn: spec[5],
            turn_half: spec[6],
        });
        for (si, step) in arr(car.get("steps").unwrap()).iter().enumerate() {
            c.dead = b(step.get("dead").unwrap());
            if let Some(hit) = step.get("hit") {
                let h = arr(hit);
                assert_eq!(num(c.hit(f(&h[0]))), h[1], "car {ci} step {si} hit");
            }
            let input = CarInput {
                throttle: f(step.get("throttle").unwrap()),
                steer: f(step.get("steer").unwrap()),
                handbrake: b(step.get("handbrake").unwrap()),
            };
            let motion = c.step(f(step.get("dt").unwrap()), input);
            assert_eq!(nums(&motion), *step.get("move").unwrap(), "car {ci} step {si} move");
            assert_eq!(
                num(c.heading),
                *step.get("heading").unwrap(),
                "car {ci} step {si} heading"
            );
            assert_eq!(num(c.speed), *step.get("speed").unwrap(), "car {ci} step {si} speed");
        }
    }
}

fn leg(l: &RouteLeg) -> Value {
    match *l {
        RouteLeg::Walk { floor, x } => Value::Array(vec![Value::String("walk".into()), idx(floor), num(x)]),
        RouteLeg::Stairs { stairs, reverse } => {
            Value::Array(vec![Value::String("stairs".into()), idx(stairs), Value::Bool(reverse)])
        }
        RouteLeg::Lift { lift, from, to } => {
            Value::Array(vec![Value::String("lift".into()), idx(lift), num(from), num(to)])
        }
    }
}

fn floor_index(v: Option<usize>) -> Value {
    int(v.map_or(-1.0, |i| i as f64))
}

fn state_name(s: WalkerState) -> &'static str {
    match s {
        WalkerState::Idle => "idle",
        WalkerState::Walk => "walk",
        WalkerState::Stairs => "stairs",
        WalkerState::Wait => "wait",
        WalkerState::Ride => "ride",
    }
}

#[test]
fn side_walk_matches_typescript() {
    let d = doc();
    for (mi, m) in arr(d.get("sideMaps").unwrap()).iter().enumerate() {
        let mut map = SideWalkMap::new();
        map.lift_cost = f(m.get("liftCost").unwrap());
        for fl in arr(m.get("floors").unwrap()) {
            let v = fs(fl);
            map.add_floor(WalkFloor {
                x0: v[0],
                x1: v[1],
                z: v[2],
                y: v[3],
            });
        }
        for st in arr(m.get("stairs").unwrap()) {
            let path: Vec<[f64; 3]> = arr(st)
                .iter()
                .map(|p| {
                    let v = fs(p);
                    [v[0], v[1], v[2]]
                })
                .collect();
            map.add_stairs(&path).unwrap();
        }
        for l in arr(m.get("lifts").unwrap()) {
            let v = arr(l);
            map.add_lift(WalkLift {
                x: f(&v[0]),
                y: f(&v[1]),
                stops: fs(&v[2]),
                speed: f(&v[3]),
                half: f(&v[4]),
            });
        }
        for (qi, q) in arr(m.get("queries").unwrap()).iter().enumerate() {
            let q = arr(q);
            let (x, z, slack) = (f(&q[0]), f(&q[1]), f(&q[2]));
            assert_eq!(
                floor_index(map.floor_at(x, z, slack)),
                q[3],
                "map {mi} query {qi} floorAt"
            );
            let near = map
                .nearest_floor(x, z)
                .map_or(Value::Null, |(fl, nx)| Value::Array(vec![idx(fl), num(nx)]));
            assert_eq!(near, q[4], "map {mi} query {qi} nearestFloor");
            let route = map.route(n(&q[5]) as usize, x, n(&q[6]) as usize, f(&q[7]));
            let route = opt(route, |legs| Value::Array(legs.iter().map(leg).collect()));
            assert_eq!(route, q[8], "map {mi} query {qi} route");
        }
        let w = m.get("walker").unwrap();
        let mut lifts: Vec<SideLift> = map.lifts.iter().cloned().map(SideLift::new).collect();
        let mut walker = SideWalker::new(&map, n(w.get("floor").unwrap()) as usize, f(w.get("x").unwrap()));
        walker.speed = f(w.get("speed").unwrap());
        walker.stair_speed = f(w.get("stairSpeed").unwrap());
        for (si, op) in arr(w.get("ops").unwrap()).iter().enumerate() {
            if let Some(g) = op.get("goTo") {
                let g = arr(g);
                let ok = walker.go_to(&map, n(&g[0]) as usize, f(&g[1]));
                assert_eq!(Value::Bool(ok), g[2], "map {mi} op {si} goTo");
            }
            if let Some(st) = op.get("steer") {
                let st = arr(st);
                walker.steer(&map, f(&st[0]), f(&st[1]));
            }
            if let Some(l) = op.get("link") {
                let l = arr(l);
                let found = walker.nearby_link(&map, n(&l[0]) as i32, f(&l[1]));
                assert_eq!(opt(found.as_ref(), leg), l[2], "map {mi} op {si} nearbyLink");
                // The generator took a found link by its own random draw, recorded as `taken`.
                if let Some(found) = found
                    && took_link(op)
                {
                    walker.take(found);
                }
            }
            let dt = f(op.get("dt").unwrap());
            for lift in &mut lifts {
                lift.update(dt);
            }
            walker.update(&map, &mut lifts, dt);
            let out = Value::Array(vec![
                nums(&walker.position),
                idx(walker.floor),
                Value::String(state_name(walker.state).into()),
                int(walker.facing),
                num(walker.stride),
                Value::Bool(walker.busy()),
                Value::Bool(walker.committed()),
                Value::Array(
                    lifts
                        .iter()
                        .map(|l| Value::Array(vec![num(l.z), Value::Bool(l.moving())]))
                        .collect(),
                ),
            ]);
            assert_eq!(out, *op.get("out").unwrap(), "map {mi} op {si}");
        }
    }
}

/// Whether the generator took the link it found (recorded as `taken`).
fn took_link(op: &Value) -> bool {
    op.get("taken").and_then(Value::as_bool).unwrap_or(false)
}

/// `game_modules.mjs`'s `gridProbe`.
struct GridProbe {
    heights: Vec<f64>,
    blocked: Vec<bool>,
}

impl GridProbe {
    fn at(&self, x: f64, z: f64) -> Option<f64> {
        let i = js_round(x / 16.0) + 20.0;
        let k = js_round(z / 16.0) + 20.0;
        if i < 0.0 || k < 0.0 || i > 40.0 || k > 40.0 {
            return None;
        }
        let at = (i * 41.0 + k) as usize;
        (!self.blocked[at]).then_some(self.heights[at])
    }
}

impl GroundProbe for GridProbe {
    fn ground(&mut self, x: f64, z: f64, near_y: f64) -> Option<f64> {
        self.at(x, z).filter(|h| !((h - near_y).abs() > 30.0))
    }

    fn passable(&mut self, a: GroundPoint, b: GroundPoint) -> bool {
        let d = js_hypot(&[b.x - a.x, b.z - a.z]);
        let steps = (d / 8.0).ceil() as u64;
        let Some(mut last) = self.at(a.x, a.z) else {
            return false;
        };
        for s in 1..=steps {
            let t = s as f64 / steps as f64;
            match self.at(a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t) {
                Some(h) if !((h - last).abs() > 20.0) => last = h,
                _ => return false,
            }
        }
        true
    }
}

#[test]
fn ground_path_matches_typescript() {
    let d = doc();
    for (gi, g) in arr(d.get("paths").unwrap()).iter().enumerate() {
        let probe = GridProbe {
            heights: fs(g.get("heights").unwrap()),
            blocked: arr(g.get("blocked").unwrap()).iter().map(|v| n(v) != 0.0).collect(),
        };
        let o = arr(g.get("options").unwrap());
        let options = GroundPathOptions {
            cell: f(&o[0]),
            max_nodes: n(&o[1]) as usize,
            band: f(&o[2]),
            max_skip: n(&o[3]) as usize,
        };
        let mut search = GroundPath::new(probe, options);
        for (qi, q) in arr(g.get("finds").unwrap()).iter().enumerate() {
            let q = arr(q);
            let result = search.find(read_gp(&q[0]), read_gp(&q[1]));
            let got = opt(result, |r| {
                Value::Array(vec![
                    Value::Array(r.points.iter().map(|&p| gp(p)).collect()),
                    Value::Bool(r.reached),
                    idx(r.expanded),
                ])
            });
            assert_eq!(got, q[2], "grid {gi} find {qi}");
        }
    }
}

fn mode_name(m: WalkMode) -> &'static str {
    match m {
        WalkMode::Idle => "idle",
        WalkMode::Path => "path",
        WalkMode::Steer => "steer",
    }
}

#[test]
fn ground_walker_matches_typescript() {
    let d = doc();
    for (wi, w) in arr(d.get("walkers").unwrap()).iter().enumerate() {
        let tiled = b(w.get("tiled").unwrap());
        let backend: Box<dyn GroundCollision> = if tiled {
            let mut tiles = TiledCollision::new();
            for m in arr(w.get("maps").unwrap()) {
                let bsp = load_collision(&bytes(m.get("bytes").unwrap())).expect("map");
                tiles.add_bsp(
                    s(m.get("name").unwrap()),
                    bsp,
                    read_v3(m.get("offset").unwrap()),
                    f(m.get("half").unwrap()),
                );
            }
            Box::new(tiles)
        } else {
            let m = &arr(w.get("maps").unwrap())[0];
            let bsp = load_collision(&bytes(m.get("bytes").unwrap())).expect("map");
            Box::new(SweepCollisionBackend::new(bsp))
        };
        let o = arr(w.get("options").unwrap());
        let body = fs(&o[2]);
        let path = arr(&o[3]);
        let options = GroundWalkerOptions {
            speed: f(&o[0]),
            reach: f(&o[1]),
            body: GroundBody {
                radius: body[0],
                height: body[1],
                drop: body[2],
            },
            path: GroundPathOptions {
                cell: f(&path[0]),
                max_nodes: n(&path[1]) as usize,
                band: f(&path[2]),
                max_skip: n(&path[3]) as usize,
            },
        };
        let mut walker = GroundWalker::new(backend, read_v3(w.get("start").unwrap()), options);
        let falls: Rc<RefCell<Vec<Value>>> = Rc::default();
        let sink = falls.clone();
        walker.on_fall = Some(Box::new(move |at, back| {
            sink.borrow_mut().push(Value::Array(vec![v3(at), v3(back)]))
        }));
        for (si, op) in arr(w.get("ops").unwrap()).iter().enumerate() {
            let at = format!("walker {wi} op {si}");
            if let Some(g) = op.get("goTo") {
                let g = arr(g);
                let ok = walker.go_to(read_v3(&g[0]));
                assert_eq!(Value::Bool(ok), g[1], "{at} goTo");
                assert_eq!(
                    Value::Array(walker.path.iter().map(|&p| gp(p)).collect()),
                    g[2],
                    "{at} goTo path"
                );
            }
            if let Some(p) = op.get("steer") {
                walker.steer(read_v3(p));
            }
            if op.get("stop").is_some() {
                walker.stop();
            }
            if let Some(m) = op.get("shove") {
                walker.shove(read_v3(m));
            }
            if let Some(j) = op.get("jump") {
                let j = arr(j);
                let h = fs(&j[1]);
                let hop = HopOptions {
                    up: h[0],
                    reach: h[1],
                    seconds: h[2],
                };
                assert_eq!(Value::Bool(walker.jump(read_v3(&j[0]), hop)), j[2], "{at} jump");
            }
            if let Some(p) = op.get("place") {
                walker.place(read_v3(p));
            }
            if let Some(q) = op.get("obstacle") {
                let q = arr(q);
                let top = walker.probe().obstacle_top(f(&q[0]), f(&q[1]), f(&q[2]), f(&q[3]));
                assert_eq!(num(top), q[4], "{at} obstacleTop");
            }
            if let Some(q) = op.get("probe") {
                let q = arr(q);
                let g = walker.probe().ground(f(&q[0]), f(&q[1]), f(&q[2]));
                assert_eq!(opt(g, num), q[3], "{at} ground");
                let ok = walker.probe().passable(read_gp(&q[4]), read_gp(&q[5]));
                assert_eq!(Value::Bool(ok), q[6], "{at} passable");
            }
            walker.update(f(op.get("dt").unwrap()));
            let out = Value::Array(vec![
                v3(walker.position),
                v3(walker.heading),
                Value::String(mode_name(walker.mode).into()),
                num(walker.stride),
                Value::Bool(walker.moving),
                Value::Bool(walker.hopping()),
                num(walker.hop_share()),
                idx(walker.path.len()),
                Value::Array(falls.borrow_mut().drain(..).collect()),
            ]);
            assert_eq!(out, *op.get("out").unwrap(), "{at}");
        }
    }
}
