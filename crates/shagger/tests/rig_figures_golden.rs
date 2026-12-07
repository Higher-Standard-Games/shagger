//! SHAG's rig-driven pixel people against golden vectors from the
//! TypeScript (`tools/golden/rig_figures.mjs`): `RigClip` over synthetic
//! GLB clips, the pose tools, `RigFigure`'s rasteriser and colouring,
//! `WalkMask` over a synthetic world and `RigSprite.place`, bit for bit.

use std::cell::Cell;
use std::rc::Rc;

use shagger::animation::rig_clip::{RigAnimation, RigClip, RigPose, multiply, rotate};
use shagger::animation::rig_pose_tools::{RelaxOptions, SeatOptions, bend_joint, relax_upper_body, seat_pose};
use shagger::babylon::maths::math_vector::Vector3;
use shagger::sprites::lit_sprite::{LitSpriteOptions, SpriteLightContext};
use shagger::sprites::rig::rig_figure::{
    Mark, Paint, Part, PartShape, Ramp, RasterOptions, RigBuffer, RigFigure, RigView, colorize_figure, rasterize_figure,
};
use shagger::sprites::rig_sprite::RigSprite;
use shagger::sprites::walk_mask::{WalkMask, WalkMaskOptions};
use shagger_shared::json::{self, Value};
use shagger_shared::server::simulation::types::Vec3;

fn doc() -> Value {
    json::parse(include_str!("golden/rig_figures.json")).expect("golden json")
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

fn boolean(v: &Value) -> bool {
    matches!(v, Value::Bool(true))
}

/// A hex f64 bit pattern.
fn f(v: &Value) -> f64 {
    let text = s(v);
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn opt(v: &Value) -> Option<f64> {
    if is_null(v) { None } else { Some(f(v)) }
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

fn f32s(v: &Value) -> Vec<f32> {
    bytes(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn pose(v: &Value) -> RigPose {
    let a = arr(v);
    RigPose {
        positions: f32s(&a[0]),
        rotations: f32s(&a[1]),
    }
}

fn assert_pose(got: &RigPose, want: &Value, what: &str) {
    let want = pose(want);
    assert_eq!(bits(&got.positions), bits(&want.positions), "{what}: positions");
    assert_eq!(bits(&got.rotations), bits(&want.rotations), "{what}: rotations");
}

fn animation(v: &Value) -> RigAnimation<'_> {
    match v {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Value::Number(i) => RigAnimation::Index(*i as usize),
        Value::String(name) => RigAnimation::Name(name),
        other => panic!("animation {other:?}"),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn ints(v: &Value) -> Vec<i64> {
    arr(v).iter().map(|x| n(x) as i64).collect()
}

/// The first animation of each clip, as the pose tools and figures use them.
fn clips(doc: &Value) -> Vec<RigClip> {
    arr(g(doc, "clips"))
        .iter()
        .map(|c| RigClip::new(&bytes(g(c, "glb")), RigAnimation::Index(0)).expect("clip"))
        .collect()
}

#[test]
#[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
fn rig_clips_match_shag() {
    let doc = doc();
    let mut samples = 0;
    for (c, entry) in arr(g(&doc, "clips")).iter().enumerate() {
        let glb = bytes(g(entry, "glb"));
        let names: Vec<&str> = arr(g(entry, "animationNames")).iter().map(s).collect();
        assert_eq!(RigClip::animation_names(&glb).expect("names"), names);
        for a in arr(g(entry, "animations")) {
            let which = animation(g(a, "animation"));
            let clip = RigClip::new(&glb, which);
            if let Some(error) = a.get("error") {
                assert_eq!(clip.expect_err("an error").0, s(error), "clip {c}");
                continue;
            }
            let mut clip = clip.expect("clip");
            let what = format!("clip {c} {which:?}");
            let want_names: Vec<&str> = arr(g(a, "names")).iter().map(s).collect();
            assert_eq!(clip.names, want_names);
            assert_eq!(
                clip.duration.to_bits(),
                f(g(a, "duration")).to_bits(),
                "{what}: duration"
            );
            assert_eq!(clip.joint_count() as f64, n(g(a, "jointCount")));
            let lookups = [
                "Hips",
                "mixamorig:Hips",
                "Spine",
                "extra:Spine",
                "HeadTop_End",
                "node27",
                "Nope",
                "LeftHand",
                "Armature",
            ]
            .map(|name| clip.joint(name));
            assert_eq!(lookups.to_vec(), ints(g(a, "lookups")), "{what}: lookups");
            let parents: Vec<i64> = std::iter::once(-1)
                .chain(0..clip.joint_count() as i64)
                .map(|i| clip.parent(i))
                .collect();
            assert_eq!(parents, ints(g(a, "parents")), "{what}: parents");
            let roots = [-1, 0, clip.joint("Spine"), clip.joint("LeftArm"), clip.joint("Hips")];
            for (root, want) in roots.into_iter().zip(arr(g(a, "subtrees"))) {
                let got: Vec<i64> = clip.subtree(root).into_iter().map(|i| i as i64).collect();
                assert_eq!(got, ints(want), "{what}: subtree {root}");
            }
            let mut rest = clip.create_pose();
            clip.rest(&mut rest);
            assert_pose(&rest, g(a, "rest"), &format!("{what}: rest"));
            for (k, sample) in arr(g(a, "samples")).iter().enumerate() {
                clip.in_place = boolean(g(sample, "inPlace"));
                let mut out = clip.create_pose();
                clip.sample(f(g(sample, "time")), &mut out);
                assert_pose(&out, g(sample, "pose"), &format!("{what}: sample {k}"));
                samples += 1;
            }
        }
    }
    assert!(samples > 150);
    for e in arr(g(&doc, "clipErrors")) {
        let error = RigClip::new(&bytes(g(e, "glb")), RigAnimation::Index(0)).expect_err("an error");
        assert_eq!(error.0, s(g(e, "error")));
    }
    for q in arr(g(&doc, "quaternions")) {
        let q = arr(q);
        let a: [f64; 4] = fs(&q[0]);
        let b: [f64; 4] = fs(&q[1]);
        let v: [f64; 3] = fs(&q[2]);
        let r: [f64; 3] = fs(&q[3]);
        let m: [f64; 4] = fs(&q[4]);
        assert_eq!(rotate(&a, &v).map(f64::to_bits), r.map(f64::to_bits));
        assert_eq!(multiply(&a, &b).map(f64::to_bits), m.map(f64::to_bits));
    }
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn pose_tools_match_shag() {
    let doc = doc();
    let clips = clips(&doc);
    let mut cases = 0;
    for (k, case) in arr(g(&doc, "poseTools")).iter().enumerate() {
        let clip = &clips[n(g(case, "clip")) as usize];
        let mut p = clip.create_pose();
        clip.sample(f(g(case, "time")), &mut p);
        for op in arr(g(case, "ops")) {
            let op = arr(op);
            match s(&op[0]) {
                "relax" => relax_upper_body(
                    clip,
                    &mut p,
                    &RelaxOptions {
                        swing: opt(&op[1]),
                        elbow: opt(&op[2]),
                        spread: opt(&op[3]),
                        straighten: opt(&op[4]),
                    },
                ),
                "bend" => bend_joint(clip, &mut p, n(&op[1]) as i64, fs(&op[2]), f(&op[3])),
                "seat" => seat_pose(
                    clip,
                    &mut p,
                    &SeatOptions {
                        lean: opt(&op[1]),
                        forearms: opt(&op[2]),
                        spread: opt(&op[3]),
                    },
                ),
                other => panic!("op {other}"),
            }
        }
        assert_pose(&p, g(case, "pose"), &format!("pose tools {k}"));
        cases += 1;
    }
    assert!(cases > 70);
}

#[allow(clippy::cast_possible_truncation)]
fn paint(v: &Value) -> Option<Paint> {
    if is_null(v) {
        return None;
    }
    let a = arr(v);
    let p: Vec<f64> = a[1..].iter().map(f).collect();
    Some(match s(&a[0]) {
        "band" => Box::new(move |_, v| (v > p[0] && v < p[1]).then_some(p[2] as i32)),
        "hole" => Box::new(move |u: f64, v| (u.abs() < p[0] && v < p[1]).then_some(-1)),
        "cap" => Box::new(move |_, v| (v < p[0]).then_some(-1)),
        "side" => Box::new(move |u, _| (u > p[0]).then_some(p[2] as i32)),
        other => panic!("paint {other}"),
    })
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn figure(v: &Value) -> RigFigure {
    let joint = |x: &Value| n(x) as usize;
    let parts = arr(g(v, "parts"))
        .iter()
        .map(|p| {
            let p = arr(p);
            if s(&p[0]) == "tube" {
                Part {
                    slot: n(&p[4]) as i32,
                    frame: joint(&p[3]),
                    paint: paint(&p[12]),
                    bias: opt(&p[10]),
                    flat: boolean(&p[11]),
                    shape: PartShape::Tube {
                        a: joint(&p[1]),
                        b: joint(&p[2]),
                        radius: arr(&p[5]).iter().map(fs).collect(),
                        squash: opt(&p[6]),
                        extend_a: opt(&p[7]),
                        extend_b: opt(&p[8]),
                        offset: (!is_null(&p[9])).then(|| fs(&p[9])),
                    },
                }
            } else {
                Part {
                    slot: n(&p[3]) as i32,
                    frame: joint(&p[2]),
                    paint: paint(&p[8]),
                    bias: opt(&p[6]),
                    flat: boolean(&p[7]),
                    shape: PartShape::Ball {
                        joint: joint(&p[1]),
                        offset: fs(&p[4]),
                        radii: fs(&p[5]),
                    },
                }
            }
        })
        .collect();
    let marks = arr(g(v, "marks"))
        .iter()
        .map(|m| {
            let m = arr(m);
            Mark {
                joint: joint(&m[0]),
                frame: joint(&m[1]),
                offset: fs(&m[2]),
                facing: fs(&m[3]),
                slot: n(&m[4]) as i32,
                shade: (!is_null(&m[5])).then(|| n(&m[5]) as u8),
            }
        })
        .collect();
    RigFigure {
        parts,
        marks,
        pixels_per_unit: f(g(v, "pixelsPerUnit")),
    }
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rig_figures_match_shag() {
    let doc = doc();
    let mut images = 0;
    for (c, case) in arr(g(&doc, "figures")).iter().enumerate() {
        let figure = figure(g(case, "figure"));
        for (k, image) in arr(g(case, "images")).iter().enumerate() {
            let what = format!("figure {c} image {k}");
            let size = arr(g(image, "size"));
            let mut buffer = RigBuffer::new(n(&size[0]) as usize, n(&size[1]) as usize);
            let [yaw, pitch] = fs(g(image, "view"));
            let o = arr(g(image, "options"));
            let options = RasterOptions {
                foot_margin: (!is_null(&o[0])).then(|| n(&o[0])),
                outline: (!is_null(&o[1])).then(|| boolean(&o[1])),
                inner_lines: opt(&o[2]),
                light: (!is_null(&o[3])).then(|| fs(&o[3])),
            };
            rasterize_figure(
                &figure,
                &pose(g(image, "pose")),
                RigView { yaw, pitch },
                &mut buffer,
                &options,
            );
            assert_eq!(bits(&buffer.depth), bits(&f32s(g(image, "depth"))), "{what}: depth");
            assert_eq!(buffer.part, bytes(g(image, "part")), "{what}: part");
            assert_eq!(buffer.index, bytes(g(image, "index")), "{what}: index");
            let palette: Vec<Option<Ramp>> = arr(g(image, "palette"))
                .iter()
                .map(|r| (!is_null(r)).then(|| arr(r).iter().map(fs).collect()))
                .collect();
            assert_eq!(
                colorize_figure(&buffer, &palette),
                bytes(g(image, "rgba")),
                "{what}: rgba"
            );
            images += 1;
        }
    }
    assert!(images > 60);
}

#[test]
fn walk_masks_match_shag() {
    let doc = doc();
    let mut queries = 0;
    for (m, case) in arr(g(&doc, "walkMasks")).iter().enumerate() {
        let w = g(case, "world");
        let boxes: Vec<[f64; 6]> = arr(g(w, "boxes")).iter().map(fs).collect();
        let step = f(g(w, "step"));
        let [hx, hz, hs] = fs(g(w, "hole"));
        let calls = Rc::new(Cell::new(0.0));
        let counter = calls.clone();
        let solid = move |p: Vec3| {
            counter.set(counter.get() + 1.0);
            let in_hole = p.x > hx && p.x < hx + hs && p.z > hz && p.z < hz + hs;
            let floor = if p.x > 0.0 { step } else { 0.0 };
            if !in_hole && p.y <= floor {
                return true;
            }
            boxes
                .iter()
                .any(|b| p.x >= b[0] && p.y >= b[1] && p.z >= b[2] && p.x <= b[3] && p.y <= b[4] && p.z <= b[5])
        };
        let o = arr(g(case, "options"));
        let defaults = WalkMaskOptions::default();
        let options = WalkMaskOptions {
            cell: opt(&o[0]).unwrap_or(defaults.cell),
            step: opt(&o[1]).unwrap_or(defaults.step),
            clearance: opt(&o[2]).unwrap_or(defaults.clearance),
        };
        let mut mask = WalkMask::new(solid, options);
        let v = |x: &Value| {
            let [x, y, z] = fs(x);
            Vec3 { x, y, z }
        };
        for (k, op) in arr(g(case, "ops")).iter().enumerate() {
            let op = arr(op);
            let what = format!("mask {m} op {k}");
            match s(&op[0]) {
                "walkable" => {
                    let [x, y, z] = fs(&op[1]);
                    assert_eq!(mask.walkable(x, y, z), boolean(&op[2]), "{what}");
                    queries += 1;
                }
                "line" => {
                    assert_eq!(mask.line_walkable(v(&op[1]), v(&op[2])), boolean(&op[3]), "{what}");
                    queries += 1;
                }
                "block" => {
                    let [x, z, r] = fs(&op[1]);
                    mask.block(x, z, r);
                }
                "clear" => mask.clear(),
                other => panic!("op {other}"),
            }
            assert_eq!(calls.get(), n(op.last().expect("count")), "{what}: solid tests");
        }
    }
    assert!(queries > 1000);
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rig_sprites_match_shag() {
    let doc = doc();
    for (c, case) in arr(g(&doc, "rigSprites")).iter().enumerate() {
        let size = arr(g(case, "size"));
        let foot = g(case, "footMargin");
        let mut sprite = RigSprite::new(
            n(&size[0]) as u32,
            n(&size[1]) as u32,
            (!is_null(foot)).then(|| n(foot)),
            &LitSpriteOptions {
                units_per_pixel: f(g(case, "upp")),
                ..LitSpriteOptions::default()
            },
        );
        for (k, step) in arr(g(case, "steps")).iter().enumerate() {
            let what = format!("rig sprite {c} step {k}");
            sprite.lift = f(g(step, "lift"));
            let [x, y, z] = fs(g(step, "feet"));
            sprite.place(Vector3::new(x, y, z), f(g(step, "pitch")));
            sprite.sprite.set_flipped(boolean(g(step, "flipped")));
            let [ex, ey, ez] = fs(g(step, "eye"));
            let grid = |_| None;
            let mut random = || 0.5;
            let mut ctx = SpriteLightContext {
                keep_hue: false,
                grid: &grid,
                occlusion: None,
                dt: 0.016,
                random: &mut random,
            };
            sprite.sprite.update_lighting(Vector3::new(ex, ey, ez), &mut ctx);
            let p = sprite.sprite.position;
            let want: [f64; 3] = fs(g(step, "position"));
            assert_eq!(
                [p.x, p.y, p.z].map(f64::to_bits),
                want.map(f64::to_bits),
                "{what}: position"
            );
            assert_eq!(
                sprite.scale_y.to_bits(),
                f(g(step, "scaleY")).to_bits(),
                "{what}: scale"
            );
            assert_eq!(
                bits(&sprite.world_matrix()),
                bits(&f32s(g(step, "world"))),
                "{what}: world"
            );
        }
    }
}
