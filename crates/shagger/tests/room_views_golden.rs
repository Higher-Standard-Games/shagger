//! SHAG's rendering pieces round rooms and views against golden vectors
//! from the TypeScript (`tools/golden/room_views.mjs`): Babylon's
//! `CreateSphereVertexData` (front and back side), `GroundLight`,
//! `SkyBackdrop`, `InteriorRooms` and `WindowViews`, bit for bit.

use std::collections::BTreeMap;

use shagger::babylon::maths::math_vector::Vector3;
use shagger::babylon::meshes::sphere_builder::{create_sphere, create_sphere_back_side};
use shagger::effects::flutter::{MaterialClass, PluginTarget};
use shagger::rendering::ground_light::{GroundColumn, GroundLight, GroundLightBoard, GroundLightCell};
use shagger::rendering::interior_rooms::{InteriorRooms, RoomLook};
use shagger::rendering::sky_backdrop::{SkyBackdrop, SkyLayer};
use shagger::rendering::window_views::{ViewPlacement, ViewSky, ViewSurface, WindowViews};
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/room_views.json")).expect("golden json")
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

fn n(v: &Value) -> f64 {
    v.as_f64().expect("number")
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

fn vec3(v: &Value) -> Vector3 {
    let [x, y, z] = fs(v);
    Vector3::new(x, y, z)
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

fn indices(v: &Value) -> Vec<u32> {
    arr(v).iter().map(|x| n(x) as u32).collect()
}

fn hex(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    format!("{:016x}", x.to_bits())
}

/// A golden list of hex numbers (or null) as strings.
fn hexes(v: &Value) -> Option<Vec<String>> {
    (!is_null(v)).then(|| arr(v).iter().map(|x| s(x).to_owned()).collect())
}

fn ours<const N: usize>(v: Option<[f64; N]>) -> Option<Vec<String>> {
    v.map(|v| v.iter().map(|x| hex(*x)).collect())
}

fn ours3(v: Option<Vector3>) -> Option<Vec<String>> {
    ours(v.map(|v| [v.x, v.y, v.z]))
}

fn class(kind: &str) -> Option<MaterialClass> {
    match kind {
        "standard" => Some(MaterialClass::Standard),
        "pbr" => Some(MaterialClass::Pbr),
        "other" => Some(MaterialClass::Other),
        _ => None,
    }
}

fn targets(kinds: &[Value], meshes: &Value) -> Vec<PluginTarget> {
    arr(meshes)
        .iter()
        .map(|m| {
            let id = n(m) as u64;
            PluginTarget {
                material: class(s(&kinds[id as usize])).map(|c| (id, c)),
            }
        })
        .collect()
}

#[test]
fn spheres_match_babylon() {
    let doc = doc();
    for (c, case) in arr(g(&doc, "spheres")).iter().enumerate() {
        let (diameter, segments) = (f(g(case, "diameter")), n(g(case, "segments")) as u32);
        let vd = if b(g(case, "back")) {
            create_sphere_back_side(diameter, segments)
        } else {
            create_sphere(diameter, segments)
        };
        assert_eq!(
            f32_bytes(&vd.positions),
            bytes(g(case, "positions")),
            "sphere {c}: positions"
        );
        assert_eq!(f32_bytes(&vd.normals), bytes(g(case, "normals")), "sphere {c}: normals");
        assert_eq!(f32_bytes(&vd.uvs), bytes(g(case, "uvs")), "sphere {c}: uvs");
        assert_eq!(vd.indices, indices(g(case, "indices")), "sphere {c}: indices");
    }
}

#[test]
fn ground_light_matches_shag() {
    let doc = doc();
    for (c, case) in arr(g(&doc, "groundLight")).iter().enumerate() {
        let cells = arr(g(case, "cells"))
            .iter()
            .map(|x| {
                let [x, y, z] = fs(x);
                GroundLightCell { x, y, z }
            })
            .collect();
        let board = GroundLightBoard {
            cells,
            cols: n(g(case, "cols")) as u32,
            rows: n(g(case, "rows")) as u32,
            size: f(g(case, "size")),
            origin_x: f(g(case, "originX")),
            origin_z: f(g(case, "originZ")),
        };
        let mut light = GroundLight::new("g", board);
        assert_eq!(
            f32_bytes(light.board_positions()),
            bytes(g(case, "positions")),
            "board {c}"
        );
        assert_eq!(light.board_indices(), indices(g(case, "indices")), "board {c}");
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("ground light {c} op {o}");
            match s(g(op, "op")) {
                "cell" => {
                    let [open, area, danger, path] = fs(g(op, "values"));
                    light.set_cell(n(g(op, "index")) as i64, open, area, danger, path);
                }
                "ring" => {
                    let slot = n(g(op, "slot"));
                    let at = g(op, "at");
                    let at = (!is_null(at)).then(|| fs::<3>(at));
                    if slot >= 0.0 {
                        light.set_ring(
                            slot as usize,
                            at,
                            f(g(op, "radius")),
                            fs(g(op, "color")),
                            n(g(op, "style")),
                        );
                    }
                }
                "columns" => {
                    light.column_height = f(g(op, "height"));
                    let list: Vec<GroundColumn> = arr(g(op, "list"))
                        .iter()
                        .map(|x| {
                            let [x, y, z, r, g, b] = fs(x);
                            GroundColumn { x, y, z, r, g, b }
                        })
                        .collect();
                    light.set_columns(&list);
                }
                "update" => {
                    light.pixel = f(g(op, "pixel"));
                    light.opacity = f(g(op, "opacity"));
                    light.update(f(g(op, "dt")));
                }
                other => panic!("{what}: op {other}"),
            }
            assert_eq!(light.field(), bytes(g(op, "field")), "{what}: field");
            assert_eq!(f64::from(light.field_uploads()), n(g(op, "uploads")), "{what}: uploads");
            let u = light.uniforms();
            assert_eq!(ours(u.params), hexes(g(op, "params")), "{what}: params");
            assert_eq!(
                ours(u.column_params),
                hexes(g(op, "columnParams")),
                "{what}: column params"
            );
            let (rings, colors) = light.rings();
            let set = u.params.is_some();
            for i in 0..4 {
                let ring = set.then_some(rings[i]);
                let color = set.then_some(colors[i]);
                assert_eq!(ours(ring), hexes(&arr(g(op, "rings"))[i]), "{what}: ring {i}");
                assert_eq!(
                    ours(color),
                    hexes(&arr(g(op, "ringColors"))[i]),
                    "{what}: ring colour {i}"
                );
            }
            assert_eq!(light.mesh_enabled(), b(g(op, "meshEnabled")), "{what}: mesh enabled");
            assert_eq!(
                light.columns_enabled(),
                b(g(op, "columnsEnabled")),
                "{what}: columns enabled"
            );
            if let Some(positions) = op.get("columnPositions") {
                let mesh = light.columns().expect("columns");
                assert_eq!(f32_bytes(&mesh.positions), bytes(positions), "{what}: column positions");
                assert_eq!(f32_bytes(&mesh.uvs), bytes(g(op, "columnUvs")), "{what}: column uvs");
                assert_eq!(
                    f32_bytes(&mesh.colors),
                    bytes(g(op, "columnColors")),
                    "{what}: column colours"
                );
                assert_eq!(mesh.indices, indices(g(op, "columnIndices")), "{what}: column indices");
            }
        }
    }
}

#[test]
fn sky_backdrop_matches_shag() {
    let doc = doc();
    for (c, case) in arr(g(&doc, "sky")).iter().enumerate() {
        let mut sky = SkyBackdrop::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("sky {c} op {o}");
            match s(g(op, "op")) {
                "enable" => sky.set_enabled(b(g(op, "on")), f(g(op, "maxZ"))),
                "layers" => {
                    sky.layers = arr(g(op, "layers"))
                        .iter()
                        .map(|l| {
                            let [radius, height, base, repeat, haze] = fs(g(l, "values"));
                            let lift = g(l, "lift");
                            SkyLayer {
                                texture: n(g(l, "texture")) as u64,
                                radius,
                                height,
                                base,
                                repeat,
                                haze,
                                lift: (!is_null(lift)).then(|| f(lift)),
                            }
                        })
                        .collect();
                }
                "levels" => {
                    sky.light = f(g(op, "light"));
                    sky.glow = f(g(op, "glow"));
                    let slope = g(op, "footSlope");
                    sky.foot_slope = (!is_null(slope)).then(|| f(slope));
                }
                "centre" => sky.centre = vec3(g(op, "centre")),
                "frame" => {
                    let colors = g(op, "colors");
                    if !is_null(colors) {
                        let c = arr(colors);
                        sky.colors.zenith = fs(&c[0]);
                        sky.colors.horizon = fs(&c[1]);
                        sky.colors.ground = fs(&c[2]);
                        sky.colors.glow = fs(&c[3]);
                    }
                    sky.before_render(vec3(g(op, "eye")));
                }
                other => panic!("{what}: op {other}"),
            }
            assert_eq!(sky.enabled(), b(g(op, "enabled")), "{what}: enabled");
            let radius = g(op, "radius");
            assert_eq!(
                sky.dome().map(|d| hex(d.0)),
                (!is_null(radius)).then(|| s(radius).to_owned()),
                "{what}: radius"
            );
            let dome = g(op, "dome");
            if !is_null(dome) {
                let (_, vd) = sky.dome().expect("dome");
                assert_eq!(f32_bytes(&vd.positions), bytes(dome), "{what}: dome");
            }
            let want = g(op, "uniforms");
            let Some(u) = sky.uniforms() else {
                assert!(is_null(want), "{what}: uniforms");
                continue;
            };
            assert!(!is_null(want), "{what}: uniforms");
            assert_eq!(ours3(u.eye), hexes(g(want, "eye")), "{what}: eye");
            assert_eq!(ours3(u.centre), hexes(g(want, "centre")), "{what}: centre");
            assert_eq!(ours(u.zenith), hexes(g(want, "zenith")), "{what}: zenith");
            assert_eq!(ours(u.horizon), hexes(g(want, "horizon")), "{what}: horizon");
            assert_eq!(ours(u.ground), hexes(g(want, "ground")), "{what}: ground");
            assert_eq!(ours(u.glow_color), hexes(g(want, "glowColor")), "{what}: glow");
            assert_eq!(ours(u.levels), hexes(g(want, "levels")), "{what}: levels");
            for i in 0..3 {
                assert_eq!(
                    ours(u.layers[i]),
                    hexes(&arr(g(want, "layers"))[i]),
                    "{what}: layer {i}"
                );
                let t = &arr(g(want, "textures"))[i];
                assert_eq!(u.textures[i], (!is_null(t)).then(|| n(t) as u64), "{what}: texture {i}");
            }
            assert_eq!(ours(u.hazes), hexes(g(want, "hazes")), "{what}: hazes");
            assert_eq!(ours(u.foot), hexes(g(want, "foot")), "{what}: foot");
            assert_eq!(ours(u.lifts), hexes(g(want, "lifts")), "{what}: lifts");
        }
    }
}

#[test]
fn interior_rooms_match_shag() {
    let doc = doc();
    for (c, case) in arr(g(&doc, "rooms")).iter().enumerate() {
        let kinds = arr(g(case, "kinds"));
        let mut rooms = InteriorRooms::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("rooms {c} op {o}");
            let meshes = targets(kinds, g(op, "meshes"));
            let states: Vec<Option<String>> = arr(g(op, "states"))
                .iter()
                .map(|x| (!is_null(x)).then(|| s(x).to_owned()))
                .collect();
            let looks = g(op, "looks");
            let looks: Option<BTreeMap<String, RoomLook>> = match looks {
                Value::Object(entries) => Some(
                    entries
                        .iter()
                        .map(|(k, l)| {
                            (
                                k.clone(),
                                RoomLook {
                                    emit: fs(g(l, "emit")),
                                    daylight: f(g(l, "daylight")),
                                    glass: f(g(l, "glass")),
                                },
                            )
                        })
                        .collect(),
                ),
                _ => None,
            };
            let took = rooms.attach(&meshes, |i| states[i].clone(), looks.as_ref());
            assert_eq!(took as f64, n(g(op, "took")), "{what}: took");
            assert_eq!(rooms.count() as f64, n(g(op, "count")), "{what}: count");
        }
        for (k, frame) in arr(g(case, "uniforms")).iter().enumerate() {
            let what = format!("rooms {c} uniforms {k}");
            let [depth, glow, count, hour, on0, on1, off0, off1] = fs(g(frame, "shared"));
            let sh = &mut rooms.shared;
            sh.depth = depth;
            sh.glow = glow;
            sh.rooms = count;
            sh.hour = hour;
            sh.on = [on0, on1];
            sh.off = [off0, off1];
            let plugins = arr(g(frame, "plugins"));
            assert_eq!(rooms.plugins().len(), plugins.len(), "{what}: plugins");
            for (p, want) in rooms.plugins().iter().zip(plugins) {
                assert_eq!(p.0 as f64, n(g(want, "material")), "{what}: material");
                let u = rooms.uniforms(p.0).expect("plugin");
                assert_eq!(
                    ours(Some(u.room_params)),
                    hexes(g(want, "roomParams")),
                    "{what}: params"
                );
                assert_eq!(ours(Some(u.room_emit)), hexes(g(want, "roomEmit")), "{what}: emit");
                assert_eq!(ours(Some(u.room_clock)), hexes(g(want, "roomClock")), "{what}: clock");
                assert_eq!(hex(u.room_hours), s(g(want, "roomHours")), "{what}: hours");
            }
        }
    }
}

fn view_sky(v: &Value) -> ViewSky {
    let c = arr(v);
    ViewSky {
        zenith: fs(&c[0]),
        horizon: fs(&c[1]),
        ground: fs(&c[2]),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn window_views_match_shag() {
    let doc = doc();
    for (c, case) in arr(g(&doc, "views")).iter().enumerate() {
        let kinds = arr(g(case, "kinds"));
        let mut views = WindowViews::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("views {c} op {o}");
            match s(g(op, "op")) {
                "source" => {
                    let ids: Vec<u64> = (0..n(g(op, "count")) as u64).collect();
                    views.set_source(
                        &ids,
                        vec3(g(op, "from")),
                        ViewPlacement {
                            centre: vec3(g(op, "centre")),
                            min: vec3(g(op, "min")),
                            max: vec3(g(op, "max")),
                        },
                        &view_sky(g(op, "sky")),
                    );
                }
                "sky" => views.set_sky(&view_sky(g(op, "sky"))),
                "attach" => {
                    let meshes = targets(kinds, g(op, "meshes"));
                    let surfaces: Vec<Option<ViewSurface>> = arr(g(op, "surfaces"))
                        .iter()
                        .map(|x| match x {
                            Value::Null => None,
                            x => Some(match s(x) {
                                "window" => ViewSurface::Window,
                                _ => ViewSurface::Backdrop,
                            }),
                        })
                        .collect();
                    let took = views.attach(&meshes, |i| surfaces[i]);
                    assert_eq!(took as f64, n(g(op, "took")), "{what}: took");
                }
                "recapture" => views.recapture(),
                "settings" => {
                    let [pixel, strength, r, gg, bb, amount, glass] = fs(g(op, "values"));
                    let st = &mut views.settings;
                    st.pixel = pixel;
                    st.strength = strength;
                    st.haze = [r, gg, bb];
                    st.haze_amount = amount;
                    st.glass = glass;
                }
                "eye" => views.update(vec3(g(op, "eye"))),
                "frame" => {
                    let answer = b(g(op, "answer"));
                    let mut asked = false;
                    views.before_render(|| {
                        asked = true;
                        answer
                    });
                    assert_eq!(asked, b(g(op, "asked")), "{what}: asked");
                }
                other => panic!("{what}: op {other}"),
            }
            let p = views.placement();
            let placement = arr(g(op, "placement"));
            assert_eq!(ours3(Some(p.centre)), hexes(&placement[0]), "{what}: centre");
            assert_eq!(ours3(Some(p.min)), hexes(&placement[1]), "{what}: min");
            assert_eq!(ours3(Some(p.max)), hexes(&placement[2]), "{what}: max");
            assert_eq!(views.captured(), b(g(op, "captured")), "{what}: captured");
            assert_eq!(views.pending(), b(g(op, "pending")), "{what}: pending");
            let colors = g(op, "skyColors");
            if !is_null(colors) {
                let sky = views.sky().expect("sky");
                let every7: Vec<f32> = sky.colors.chunks(4).step_by(7).flatten().copied().collect();
                assert_eq!(f32_bytes(&every7), bytes(colors), "{what}: sky colours");
            }
            let plugins = arr(g(op, "plugins"));
            assert_eq!(views.plugins().len(), plugins.len(), "{what}: plugins");
            for (pl, want) in views.plugins().iter().zip(plugins) {
                assert_eq!(pl.0 as f64, n(g(want, "material")), "{what}: material");
                let surface = match pl.1 {
                    ViewSurface::Window => "window",
                    ViewSurface::Backdrop => "backdrop",
                };
                assert_eq!(surface, s(g(want, "surface")), "{what}: surface");
                let u = views.uniforms(pl.0).expect("plugin");
                assert_eq!(
                    ours(Some(u.view_centre)),
                    hexes(g(want, "viewCentre")),
                    "{what}: centre"
                );
                assert_eq!(ours(Some(u.view_min)), hexes(g(want, "viewMin")), "{what}: min");
                assert_eq!(ours(Some(u.view_max)), hexes(g(want, "viewMax")), "{what}: max");
                assert_eq!(ours(Some(u.view_eye)), hexes(g(want, "viewEye")), "{what}: eye");
                assert_eq!(ours(Some(u.view_haze)), hexes(g(want, "viewHaze")), "{what}: haze");
            }
        }
    }
}
