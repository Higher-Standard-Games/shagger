//! SHAG's light and air effects against golden vectors from the TypeScript
//! (`tools/golden/light_effects.mjs`): `LowMist`, `SmokePlumes`,
//! `LightShafts`, `Searchlights` and `GlowMarker` stepped frame by frame
//! with scripted clocks, frame times, cameras and settings, and the
//! `CreateGround` and `CreateCylinder` vertex data under them, every
//! uniform, vertex and matrix bit for bit.

use glam::Mat4;
use shagger::babylon::maths::math_vector::Vector3;
use shagger::babylon::meshes::cylinder_builder::{CylinderCap, create_cylinder};
use shagger::babylon::meshes::ground_builder::create_ground;
use shagger::babylon::meshes::vertex_data::VertexData;
use shagger::effects::glow_marker::{GlowMarker, GlowMarkerOptions};
use shagger::effects::light_shafts::{LightShaft, LightShafts};
use shagger::effects::low_mist::LowMist;
use shagger::effects::searchlight::{SearchlightLamp, Searchlights};
use shagger::effects::smoke_plumes::{SmokePlumeSettings, SmokePlumes};
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/light_effects.json")).expect("golden json")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn g<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn b(v: &Value) -> bool {
    v.as_bool().expect("bool")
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

fn opt<const N: usize>(v: &Value) -> Option<[f64; N]> {
    (!is_null(v)).then(|| fs(v))
}

fn vec3(v: &Value) -> Vector3 {
    let [x, y, z] = fs(v);
    Vector3::new(x, y, z)
}

fn opt_vec3(v: &Value) -> Option<Vector3> {
    (!is_null(v)).then(|| vec3(v))
}

fn opt_f(v: &Value) -> Option<f64> {
    (!is_null(v)).then(|| f(v))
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
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn indices(v: &Value) -> Vec<u32> {
    arr(v).iter().map(|x| x.as_f64().expect("index") as u32).collect()
}

fn bits3(v: Option<Vector3>) -> Option<[u64; 3]> {
    v.map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()])
}

fn bits<const N: usize>(v: Option<[f64; N]>) -> Option<[u64; N]> {
    v.map(|v| v.map(f64::to_bits))
}

fn bits1(v: Option<f64>) -> Option<u64> {
    v.map(f64::to_bits)
}

fn check_vertex_data(got: &VertexData, want: &Value, what: &str) {
    assert_eq!(
        f32_bytes(&got.positions),
        bytes(g(want, "positions")),
        "{what}: positions"
    );
    if !is_null(g(want, "normals")) {
        assert_eq!(f32_bytes(&got.normals), bytes(g(want, "normals")), "{what}: normals");
    }
    if !is_null(g(want, "uvs")) {
        assert_eq!(f32_bytes(&got.uvs), bytes(g(want, "uvs")), "{what}: uvs");
    }
    assert_eq!(got.indices, indices(g(want, "indices")), "{what}: indices");
}

#[test]
fn builders_match_babylon() {
    let doc = doc();
    for (i, c) in arr(g(&doc, "grounds")).iter().enumerate() {
        let sub = |k| g(c, k).as_f64().expect("subdivisions") as u32;
        let got = create_ground(
            f(g(c, "width")),
            f(g(c, "height")),
            sub("subdivisionsX"),
            sub("subdivisionsY"),
        );
        check_vertex_data(&got, g(c, "data"), &format!("ground {i}"));
    }
    for (i, c) in arr(g(&doc, "cylinders")).iter().enumerate() {
        let cap = match g(c, "cap").as_f64().expect("cap") as u32 {
            0 => CylinderCap::None,
            1 => CylinderCap::Start,
            2 => CylinderCap::End,
            _ => CylinderCap::All,
        };
        let got = create_cylinder(
            f(g(c, "height")),
            f(g(c, "diameterTop")),
            f(g(c, "diameterBottom")),
            g(c, "tessellation").as_f64().expect("tessellation") as u32,
            cap,
        );
        check_vertex_data(&got, g(c, "data"), &format!("cylinder {i}"));
    }
}

#[test]
fn low_mist_matches_shag() {
    let doc = doc();
    let mut frames = 0;
    for (c, case) in arr(g(&doc, "lowMist")).iter().enumerate() {
        let mut mist = LowMist::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("mist {c} op {o}");
            if s(g(op, "op")) == "add" {
                mist.add(vec3(g(op, "min")), vec3(g(op, "max")));
                continue;
            }
            mist.amount = f(g(op, "amount"));
            mist.color = fs(g(op, "color"));
            mist.pixel = f(g(op, "pixel"));
            mist.before_render(f(g(op, "ms")) / 1000.0);
            let layers = arr(g(op, "layers"));
            assert_eq!(mist.layers().len(), layers.len(), "{what}: layers");
            for (l, (got, want)) in mist.layers().iter().zip(layers).enumerate() {
                let what = format!("{what} layer {l}");
                assert_eq!(
                    bits3(Some(got.position)),
                    bits3(Some(vec3(g(want, "position")))),
                    "{what}: position"
                );
                assert_eq!(got.seed.to_bits(), f(g(want, "seed")).to_bits(), "{what}: seed");
                assert_eq!(got.enabled, b(g(want, "enabled")), "{what}: enabled");
                assert_eq!(
                    bits(mist.mist_color(l)),
                    bits(opt::<3>(g(want, "mistColor"))),
                    "{what}: colour"
                );
                assert_eq!(bits(got.mist), bits(opt::<4>(g(want, "mist"))), "{what}: mist");
            }
            frames += 1;
        }
        let grounds = arr(g(case, "grounds"));
        for (l, (got, want)) in mist.layers().iter().zip(grounds).enumerate() {
            check_vertex_data(&got.ground, want, &format!("mist {c} ground {l}"));
        }
    }
    assert!(frames > 200, "{frames} frames");
}

fn view_of(v: &Value) -> Option<Mat4> {
    (!is_null(v)).then(|| {
        let m = f32s(v);
        Mat4::from_cols_array(&m.try_into().expect("16 values"))
    })
}

#[test]
#[allow(clippy::too_many_lines)]
fn smoke_matches_shag() {
    let doc = doc();
    let mut frames = 0;
    for (c, case) in arr(g(&doc, "smoke")).iter().enumerate() {
        let st = g(case, "settings");
        let mut smoke = SmokePlumes::new(SmokePlumeSettings {
            rise: f(g(st, "rise")),
            start_size: f(g(st, "startSize")),
            end_size: f(g(st, "endSize")),
            life: f(g(st, "life")),
            puffs: f(g(st, "puffs")),
        });
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("smoke {c} op {o}");
            match s(g(op, "op")) {
                "add" => {
                    let origins: Vec<Vector3> = arr(g(op, "origins")).iter().map(vec3).collect();
                    smoke.add(&origins);
                    match smoke.mesh() {
                        None => assert!(is_null(g(op, "positions")), "{what}: no mesh"),
                        Some(mesh) => {
                            assert_eq!(
                                f32_bytes(&mesh.positions),
                                bytes(g(op, "positions")),
                                "{what}: positions"
                            );
                            assert_eq!(f32_bytes(&mesh.uvs), bytes(g(op, "uvs")), "{what}: uvs");
                            assert_eq!(f32_bytes(&mesh.puffs), bytes(g(op, "puffs")), "{what}: puffs");
                            assert_eq!(mesh.indices, indices(g(op, "indices")), "{what}: indices");
                        }
                    }
                }
                "sun" => smoke.set_sun(vec3(g(op, "direction"))),
                _ => {
                    smoke.opacity = f(g(op, "opacity"));
                    smoke.pixel_size = f(g(op, "pixelSize"));
                    smoke.alpha_levels = f(g(op, "alphaLevels"));
                    smoke.wind = vec3(g(op, "wind"));
                    smoke.before_render(f(g(op, "deltaMs")), view_of(g(op, "camera")));
                    let visible = g(op, "visible");
                    if !is_null(visible) {
                        assert_eq!(smoke.visible(), b(visible), "{what}: visible");
                    }
                    assert_eq!(smoke.time().to_bits(), f(g(op, "time")).to_bits(), "{what}: time");
                    let u = smoke.uniforms();
                    assert_eq!(
                        bits3(u.camera_right),
                        bits3(opt_vec3(g(op, "cameraRight"))),
                        "{what}: right"
                    );
                    assert_eq!(bits3(u.camera_up), bits3(opt_vec3(g(op, "cameraUp"))), "{what}: up");
                    assert_eq!(
                        bits(u.sun_on_screen),
                        bits(opt::<2>(g(op, "sunOnScreen"))),
                        "{what}: sun"
                    );
                    assert_eq!(bits3(u.wind), bits3(opt_vec3(g(op, "windUniform"))), "{what}: wind");
                    assert_eq!(bits(u.plume), bits(opt::<4>(g(op, "plume"))), "{what}: plume");
                    assert_eq!(
                        bits1(u.time),
                        bits1(opt_f(g(op, "timeUniform"))),
                        "{what}: time uniform"
                    );
                    assert_eq!(bits(u.color), bits(opt::<3>(g(op, "color"))), "{what}: colour");
                    assert_eq!(bits(u.lit_color), bits(opt::<3>(g(op, "litColor"))), "{what}: lit");
                    assert_eq!(
                        bits1(u.opacity),
                        bits1(opt_f(g(op, "opacityUniform"))),
                        "{what}: opacity"
                    );
                    assert_eq!(bits(u.pixel), bits(opt::<2>(g(op, "pixel"))), "{what}: pixel");
                    frames += 1;
                }
            }
        }
    }
    assert!(frames > 300, "{frames} frames");
}

#[test]
fn light_shafts_match_shag() {
    let doc = doc();
    let mut frames = 0;
    for (c, case) in arr(g(&doc, "shafts")).iter().enumerate() {
        let mut shafts = LightShafts::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("shafts {c} op {o}");
            match s(g(op, "op")) {
                "add" => {
                    let list: Vec<LightShaft> = arr(g(op, "shafts"))
                        .iter()
                        .map(|x| LightShaft {
                            base: vec3(g(x, "base")),
                            width: f(g(x, "width")),
                            length: f(g(x, "length")),
                        })
                        .collect();
                    shafts.add(&list);
                    match shafts.mesh() {
                        None => assert!(is_null(g(op, "positions")), "{what}: no mesh"),
                        Some(mesh) => {
                            assert_eq!(
                                f32_bytes(&mesh.positions),
                                bytes(g(op, "positions")),
                                "{what}: positions"
                            );
                            assert_eq!(f32_bytes(&mesh.uvs), bytes(g(op, "uvs")), "{what}: uvs");
                            assert_eq!(f32_bytes(&mesh.shafts), bytes(g(op, "shaft")), "{what}: shafts");
                            assert_eq!(mesh.indices, indices(g(op, "indices")), "{what}: indices");
                        }
                    }
                }
                "sun" => shafts.set_sun(vec3(g(op, "direction"))),
                _ => {
                    shafts.intensity = f(g(op, "intensity"));
                    shafts.before_render(f(g(op, "deltaMs")), opt_vec3(g(op, "eye")));
                    let visible = g(op, "visible");
                    if !is_null(visible) {
                        assert_eq!(shafts.visible(), b(visible), "{what}: visible");
                    }
                    assert_eq!(shafts.time().to_bits(), f(g(op, "time")).to_bits(), "{what}: time");
                    let u = shafts.uniforms();
                    assert_eq!(bits3(u.eye), bits3(opt_vec3(g(op, "eyeUniform"))), "{what}: eye");
                    assert_eq!(bits3(u.to_sun), bits3(opt_vec3(g(op, "toSun"))), "{what}: to sun");
                    assert_eq!(bits(u.color), bits(opt::<3>(g(op, "color"))), "{what}: colour");
                    assert_eq!(
                        bits1(u.intensity),
                        bits1(opt_f(g(op, "intensityUniform"))),
                        "{what}: intensity"
                    );
                    assert_eq!(
                        bits1(u.time),
                        bits1(opt_f(g(op, "timeUniform"))),
                        "{what}: time uniform"
                    );
                    frames += 1;
                }
            }
        }
    }
    assert!(frames > 200, "{frames} frames");
}

#[test]
fn searchlights_match_shag() {
    let doc = doc();
    let mut beams_checked = 0;
    for (c, case) in arr(g(&doc, "searchlights")).iter().enumerate() {
        let mut lights = Searchlights::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("searchlights {c} op {o}");
            if s(g(op, "op")) == "add" {
                let l = g(op, "lamp");
                lights.add(SearchlightLamp {
                    position: vec3(g(l, "position")),
                    heading: f(g(l, "heading")),
                    sweep: f(g(l, "sweep")),
                    period: f(g(l, "period")),
                    tilt: f(g(l, "tilt")),
                    length: f(g(l, "length")),
                    width: f(g(l, "width")),
                });
                let beam = lights.beams().last().expect("beam");
                check_vertex_data(&beam.cone, g(op, "cone"), &format!("{what}: cone"));
                continue;
            }
            lights.intensity = f(g(op, "intensity"));
            lights.color = fs(g(op, "color"));
            lights.before_render(f(g(op, "ms")) / 1000.0, opt_vec3(g(op, "eye")));
            for (i, (got, want)) in lights.beams().iter().zip(arr(g(op, "beams"))).enumerate() {
                let what = format!("{what} beam {i}");
                assert_eq!(
                    bits3(Some(got.rotation)),
                    bits3(Some(vec3(g(want, "rotation")))),
                    "{what}: rotation"
                );
                assert_eq!(got.enabled, b(g(want, "enabled")), "{what}: enabled");
                assert_eq!(f32_bytes(&got.world_matrix()), bytes(g(want, "world")), "{what}: world");
                beams_checked += 1;
            }
            let u = lights.uniforms();
            assert_eq!(bits3(u.eye), bits3(opt_vec3(g(op, "eyeUniform"))), "{what}: eye");
            assert_eq!(bits(u.beam_color), bits(opt::<3>(g(op, "beamColor"))), "{what}: colour");
            assert_eq!(
                bits1(u.intensity),
                bits1(opt_f(g(op, "intensityUniform"))),
                "{what}: intensity"
            );
        }
    }
    assert!(beams_checked > 300, "{beams_checked} beams");
}

#[test]
fn glow_markers_match_shag() {
    let doc = doc();
    let mut updates = 0;
    for (c, case) in arr(g(&doc, "glowMarkers")).iter().enumerate() {
        let o = g(case, "options");
        let options = GlowMarkerOptions {
            radius: opt_f(g(o, "radius")),
            height: opt_f(g(o, "height")),
            color: opt::<3>(g(o, "color")),
            pixel: opt_f(g(o, "pixel")),
            dashed: g(o, "dashed").as_bool(),
        };
        let start = f(g(case, "random"));
        let mut marker = GlowMarker::new(&format!("marker{c}"), options, || start);
        check_vertex_data(marker.ring(), g(case, "ring"), &format!("marker {c}: ring"));
        match (marker.column(), g(case, "column")) {
            (None, want) => assert!(is_null(want), "marker {c}: column"),
            (Some(got), want) => check_vertex_data(got, want, &format!("marker {c}: column")),
        }
        for (i, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("marker {c} op {i}");
            match s(g(op, "op")) {
                "position" => {
                    let p = vec3(g(op, "at"));
                    marker.set_position(p.x, p.y, p.z);
                }
                "enabled" => marker.set_enabled(b(g(op, "on"))),
                _ => {
                    marker.intensity = f(g(op, "intensity"));
                    marker.dashed = b(g(op, "dashed"));
                    marker.color = fs(g(op, "color"));
                    marker.update(f(g(op, "dt")));
                    assert_eq!(marker.enabled(), b(g(op, "enabled")), "{what}: enabled");
                    assert_eq!(marker.time().to_bits(), f(g(op, "time")).to_bits(), "{what}: time");
                    let u = marker.uniforms();
                    assert_eq!(
                        bits(u.ring_params),
                        bits(opt::<4>(g(op, "ringParams"))),
                        "{what}: ring params"
                    );
                    assert_eq!(
                        bits(u.ring_tint),
                        bits(opt::<4>(g(op, "ringTint"))),
                        "{what}: ring tint"
                    );
                    assert_eq!(
                        bits(u.column_params),
                        bits(opt::<4>(g(op, "columnParams"))),
                        "{what}: column params"
                    );
                    assert_eq!(
                        bits(u.column_tint),
                        bits(opt::<4>(g(op, "columnTint"))),
                        "{what}: column tint"
                    );
                    assert_eq!(
                        f32_bytes(&marker.ring_world()),
                        bytes(g(op, "ringWorld")),
                        "{what}: ring world"
                    );
                    if !is_null(g(op, "columnWorld")) {
                        assert_eq!(
                            f32_bytes(&marker.column_world()),
                            bytes(g(op, "columnWorld")),
                            "{what}: column world"
                        );
                    }
                    updates += 1;
                }
            }
        }
    }
    assert!(updates > 300, "{updates} updates");
}
