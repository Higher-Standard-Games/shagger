//! SHAG's critters against golden vectors from the TypeScript
//! (`tools/golden/critter_sprites.mjs`): `CritterSprites` built and stepped
//! frame by frame with scripted clocks, cameras, threats, wind, walk masks
//! and light, every state, flip, timer and vertex bit for bit.

use std::cell::RefCell;
use std::rc::Rc;

use glam::Mat4;
use shagger::babylon::maths::math_vector::Vector3;
use shagger::sprites::critter_sprites::{Critter, CritterBehaviour, CritterKind, CritterSprites, CritterState};
use shagger::sprites::sprite_materials::FrameSheet;
use shagger::sprites::walk_mask::{WalkMask, WalkMaskOptions};
use shagger_shared::json::{self, Value};
use shagger_shared::server::simulation::types::Vec3;

fn doc() -> Value {
    json::parse(include_str!("golden/critter_sprites.json")).expect("golden json")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn g<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

fn n(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn is_null(v: &Value) -> bool {
    matches!(v, Value::Null)
}

/// A hex f64 bit pattern.
fn f(v: &Value) -> f64 {
    let text = s(v);
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn fs<const N: usize>(v: &Value) -> [f64; N] {
    let a = arr(v);
    assert_eq!(a.len(), N);
    std::array::from_fn(|i| f(&a[i]))
}

fn bytes(v: &Value) -> Vec<u8> {
    let text = s(v);
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
        .collect()
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The script's xorshift32.
fn xorshift(start: u32) -> impl FnMut() -> f64 {
    let mut seed = start;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed) / 4_294_967_296.0
    }
}

fn kind(v: &Value) -> CritterKind {
    let frames = |key: &str| arr(g(v, key)).iter().map(n).collect::<Vec<f64>>();
    CritterKind {
        behaviour: match s(g(v, "behaviour")) {
            "perch" => CritterBehaviour::Perch,
            "wander" => CritterBehaviour::Wander,
            "drift" => CritterBehaviour::Drift,
            other => panic!("behaviour {other}"),
        },
        rest: frames("rest"),
        moving: frames("move"),
        fps: f(g(v, "fps")),
        units_per_pixel: f(g(v, "unitsPerPixel")),
        speed: f(g(v, "speed")),
        shy: f(g(v, "shy")),
        range: f(g(v, "range")),
    }
}

fn walk_mask(v: &Value) -> WalkMask {
    let boxes: Vec<[f64; 6]> = arr(g(v, "boxes")).iter().map(fs).collect();
    let step = f(g(v, "step"));
    let [hx, hz, hs] = fs(g(v, "hole"));
    let solid = move |p: Vec3| {
        let in_hole = p.x > hx && p.x < hx + hs && p.z > hz && p.z < hz + hs;
        let floor = if p.x > 0.0 { step } else { 0.0 };
        if !in_hole && p.y <= floor {
            return true;
        }
        boxes
            .iter()
            .any(|b| p.x >= b[0] && p.y >= b[1] && p.z >= b[2] && p.x <= b[3] && p.y <= b[4] && p.z <= b[5])
    };
    let cell = g(v, "cell");
    let options = WalkMaskOptions {
        cell: if is_null(cell) {
            WalkMaskOptions::default().cell
        } else {
            f(cell)
        },
        ..WalkMaskOptions::default()
    };
    WalkMask::new(solid, options)
}

fn state_letter(state: CritterState) -> char {
    match state {
        CritterState::Rest => 'r',
        CritterState::Move => 'm',
        CritterState::Flee => 'f',
        CritterState::Away => 'a',
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn critters_match_shag() {
    let doc = doc();
    let mut frames = 0;
    let mut checked = 0;
    let mut states = [0usize; 4];
    for (c, case) in arr(g(&doc, "cases")).iter().enumerate() {
        let sheet = arr(g(case, "sheet"));
        let sheet = FrameSheet {
            frame_width: n(&sheet[0]),
            frame_height: n(&sheet[1]),
            columns: n(&sheet[2]),
            rows: n(&sheet[3]),
        };
        let kinds: Vec<CritterKind> = arr(g(case, "kinds")).iter().map(kind).collect();
        let mut sprites = CritterSprites::new(sheet, xorshift(n(g(case, "seed")) as u32));
        if !is_null(g(case, "walkMask")) {
            sprites.walk_mask = Some(walk_mask(g(case, "walkMask")));
        }
        sprites.relight_per_frame = n(g(case, "relightPerFrame")) as usize;
        let lit = matches!(g(case, "lit"), Value::Bool(true));
        let mut light_random = xorshift(n(g(case, "lightSeed")) as u32);
        let probes = Rc::new(RefCell::new(Vec::<Vector3>::new()));
        let log = probes.clone();
        let mut light = move |p: Vector3| {
            log.borrow_mut().push(p);
            let ok = light_random() < 0.85;
            let answer = [light_random() * 1.5, light_random() * 1.5, light_random() * 1.5];
            ok.then_some(answer)
        };
        for (k, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("case {c} op {k}");
            let now = f(g(op, "ms")) / 1000.0;
            probes.borrow_mut().clear();
            let light_at: Option<&mut dyn FnMut(Vector3) -> Option<[f64; 3]>> =
                if lit { Some(&mut light) } else { None };
            if s(g(op, "op")) == "build" {
                let critters: Vec<Critter> = arr(g(op, "critters"))
                    .iter()
                    .map(|x| {
                        let [x0, y0, z0] = fs(g(x, "home"));
                        Critter {
                            kind: kinds[n(g(x, "kind")) as usize].clone(),
                            home: Vector3::new(x0, y0, z0),
                        }
                    })
                    .collect();
                sprites.build(&critters, now, light_at);
                let expected: Vec<[f64; 3]> = arr(g(op, "light")).iter().map(fs).collect();
                let got: Vec<[f64; 3]> = probes.borrow().iter().map(|p| [p.x, p.y, p.z]).collect();
                assert_eq!(got.len(), expected.len(), "{what}: light calls");
                for (a, b) in got.iter().zip(&expected) {
                    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "{what}: probe");
                }
            } else {
                let camera = g(op, "camera");
                let view = (!is_null(camera)).then(|| {
                    let [m0, m8] = fs(camera);
                    let mut m = [0.0f32; 16];
                    m[0] = m0 as f32;
                    m[8] = m8 as f32;
                    Mat4::from_cols_array(&m)
                });
                let threat = g(op, "threat");
                sprites.threat = (!is_null(threat)).then(|| {
                    let [x, y, z] = fs(threat);
                    Vector3::new(x, y, z)
                });
                sprites.wind = f(g(op, "wind"));
                sprites.before_render(now, view, light_at);
                assert_eq!(probes.borrow().len() as f64, n(g(op, "light")), "{what}: light calls");
                frames += 1;
            }
            let live: String = sprites
                .live()
                .iter()
                .flat_map(|l| [state_letter(l.state), if l.flip { '1' } else { '0' }])
                .collect();
            assert_eq!(live, s(g(op, "live")), "{what}: states and flips");
            for l in sprites.live() {
                states[match l.state {
                    CritterState::Rest => 0,
                    CritterState::Move => 1,
                    CritterState::Flee => 2,
                    CritterState::Away => 3,
                }] += 1;
            }
            if let Some(timers) = op.get("timers") {
                let expected: Vec<u64> = arr(timers).iter().map(|t| f(t).to_bits()).collect();
                let got: Vec<u64> = sprites.live().iter().map(|l| l.timer.to_bits()).collect();
                assert_eq!(got, expected, "{what}: timers");
                let b = sprites.buffers();
                assert_eq!(f32_bytes(b.positions), bytes(g(op, "positions")), "{what}: positions");
                assert_eq!(f32_bytes(b.uvs), bytes(g(op, "uvs")), "{what}: uvs");
                assert_eq!(f32_bytes(b.corners), bytes(g(op, "corners")), "{what}: corners");
                assert_eq!(f32_bytes(b.lights), bytes(g(op, "lights")), "{what}: lights");
                checked += 1;
            }
        }
    }
    assert!(frames > 5000, "{frames} frames");
    assert!(checked > 400, "{checked} buffer checks");
    assert!(states.iter().all(|&k| k > 100), "every state seen: {states:?}");
}
