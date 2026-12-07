//! SHAG's `DebrisEffect` and the Babylon `ParticleSystem` under it against
//! golden vectors from the TypeScript (`tools/golden/debris_effect.mjs`):
//! settings, wind, colours, the emitter, the texture's random picks, and
//! every particle's motion, colour and turn, bit for bit.

use shagger::babylon::maths::math_vector::Vector3;
use shagger::effects::debris_effect::{DebrisEffect, DebrisSettingsPatch, DebrisShape, DebrisType};
use shagger_shared::effects::wind_system::WindState;
use shagger_shared::json::{self, Value};
use shagger_shared::server::simulation::types::Vec3;

fn doc() -> Value {
    json::parse(include_str!("golden/debris_effect.json")).expect("golden json")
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

fn f(v: &Value) -> f64 {
    let text = s(v);
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn vec3(v: &Value) -> Vector3 {
    let a = arr(v);
    Vector3::new(f(&a[0]), f(&a[1]), f(&a[2]))
}

fn hex(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    format!("{:016x}", x.to_bits())
}

fn hexes(v: &Value) -> Vec<String> {
    arr(v).iter().map(|x| s(x).to_owned()).collect()
}

fn ours(xs: &[f64]) -> Vec<String> {
    xs.iter().map(|x| hex(*x)).collect()
}

fn v(v: Vector3) -> Vec<String> {
    ours(&[v.x, v.y, v.z])
}

fn xorshift(start: u32) -> impl FnMut() -> f64 {
    let mut seed = start;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed) / 4_294_967_296.0
    }
}

fn kind(name: &str) -> DebrisType {
    match name {
        "leaves" => DebrisType::Leaves,
        "trash" => DebrisType::Trash,
        "dust" => DebrisType::Dust,
        _ => DebrisType::Mixed,
    }
}

fn kind_name(k: DebrisType) -> &'static str {
    match k {
        DebrisType::Leaves => "leaves",
        DebrisType::Trash => "trash",
        DebrisType::Dust => "dust",
        DebrisType::Mixed => "mixed",
    }
}

fn patch(p: &Value) -> Option<DebrisSettingsPatch> {
    if is_null(p) {
        return None;
    }
    let k = |key: &str| p.get(key).map(f);
    Some(DebrisSettingsPatch {
        kind: p.get("type").map(|t| kind(s(t))),
        density: k("density"),
        size: k("size"),
        height: k("height"),
        spread: k("spread"),
        wind_influence: k("windInfluence"),
        turbulence: k("turbulence"),
        opacity: k("opacity"),
        emit_power_min: k("emitPowerMin"),
        emit_power_max: k("emitPowerMax"),
        gravity: k("gravity"),
        spin_speed: k("spinSpeed"),
        lifetime: k("lifetime"),
        wind_force: k("windForce"),
    })
}

#[test]
#[allow(clippy::too_many_lines)]
fn debris_matches_shag() {
    let doc = doc();
    let mut particles_seen = 0;
    for (c, case) in arr(g(&doc, "cases")).iter().enumerate() {
        let mut debris = DebrisEffect::new(Box::new(xorshift(n(g(case, "seed")) as u32)));
        debris.wind_system = b(g(case, "wind"));
        let mut focus: Option<Vector3> = None;
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("debris {c} op {o}");
            match s(g(op, "op")) {
                "start" => {
                    let p = patch(g(op, "patch"));
                    let was_active = debris.is_active();
                    match s(g(op, "how")) {
                        "start" => debris.start(p.as_ref()),
                        "leaves" => debris.start_leaves(p.as_ref()),
                        "trash" => debris.start_trash(p.as_ref()),
                        "dust" => debris.start_dust(p.as_ref()),
                        _ => debris.start_mixed(p.as_ref()),
                    }
                    if !was_active {
                        debris.update_emitter_position(focus);
                    }
                }
                "settings" => debris.update_settings(&patch(g(op, "patch")).expect("patch")),
                "density" => debris.set_density(f(g(op, "value"))),
                "wind" => {
                    let d = vec3(g(op, "direction"));
                    debris.wind_listener(&WindState {
                        direction: Vec3::new(d.x, d.y, d.z),
                        strength: f(g(op, "strength")),
                        base_strength: f(g(op, "baseStrength")),
                        gust_strength: f(g(op, "gustStrength")),
                        angle: f(g(op, "angle")),
                    });
                }
                "camera" => {
                    focus = (s(g(op, "kind")) != "none").then(|| vec3(g(op, "at")));
                }
                "ambient" => {
                    let a = vec3(g(op, "ambient"));
                    debris.ambient = [a.x, a.y, a.z];
                    debris.update_lighting();
                }
                "stop" => debris.stop(b(g(op, "immediate"))),
                "fade" => {
                    if n(g(op, "pending")) > 0.0 {
                        debris.dispose_faded();
                    }
                }
                "frame" => {
                    let ratio = f(g(op, "ratio"));
                    for _ in 0..n(g(op, "frames")) as u32 {
                        debris.before_render(focus);
                        debris.animate(ratio);
                    }
                }
                other => panic!("{what}: op {other}"),
            }
            assert_eq!(debris.is_active(), b(g(op, "active")), "{what}: active");
            let want_type = g(op, "type");
            assert_eq!(
                debris.get_type().map(kind_name),
                (!is_null(want_type)).then(|| s(want_type)),
                "{what}: type"
            );
            let st = debris.get_settings();
            let want = g(op, "settings");
            assert_eq!(kind_name(st.kind), s(g(want, "type")), "{what}: settings type");
            let values = [
                ("density", st.density),
                ("size", st.size),
                ("height", st.height),
                ("spread", st.spread),
                ("windInfluence", st.wind_influence),
                ("turbulence", st.turbulence),
                ("opacity", st.opacity),
                ("emitPowerMin", st.emit_power_min),
                ("emitPowerMax", st.emit_power_max),
                ("gravity", st.gravity),
                ("spinSpeed", st.spin_speed),
                ("lifetime", st.lifetime),
                ("windForce", st.wind_force),
            ];
            for (key, value) in values {
                assert_eq!(hex(value), s(g(want, key)), "{what}: {key}");
            }
            let shape = g(op, "shape");
            if !is_null(shape) {
                let size = 32.0;
                let margin = size * 0.15;
                match (s(g(shape, "kind")), debris.texture()) {
                    ("leaf", Some(DebrisShape::Leaf)) | ("dust", Some(DebrisShape::Dust)) => {}
                    ("trash", Some(DebrisShape::Trash { jitter })) => {
                        let points = [
                            margin,
                            margin + jitter[0],
                            size - margin,
                            margin,
                            size - margin - jitter[1],
                            size - margin,
                            margin,
                            size - margin - jitter[2],
                        ];
                        assert_eq!(ours(&points), hexes(g(shape, "points")), "{what}: trash shape");
                    }
                    (k, ours) => panic!("{what}: shape {k} against {ours:?}"),
                }
            }
            let emitter = g(op, "emitter");
            assert_eq!(
                debris.emitter().map(v),
                (!is_null(emitter)).then(|| hexes(emitter)),
                "{what}: emitter"
            );
            let want = g(op, "system");
            let Some(system) = debris.particle_system() else {
                assert!(is_null(want), "{what}: system");
                continue;
            };
            assert!(!is_null(want), "{what}: system");
            let p = &system.settings;
            assert_eq!(hex(p.emit_rate), s(g(want, "emitRate")), "{what}: emit rate");
            assert_eq!(
                ours(&[p.min_life_time, p.max_life_time]),
                hexes(g(want, "life")),
                "{what}: life"
            );
            assert_eq!(
                ours(&[p.min_size, p.max_size]),
                hexes(g(want, "sizes")),
                "{what}: sizes"
            );
            assert_eq!(
                ours(&[p.min_angular_speed, p.max_angular_speed]),
                hexes(g(want, "angular")),
                "{what}: angular"
            );
            assert_eq!(v(p.direction1), hexes(g(want, "direction1")), "{what}: direction1");
            assert_eq!(v(p.direction2), hexes(g(want, "direction2")), "{what}: direction2");
            assert_eq!(v(p.gravity), hexes(g(want, "gravity")), "{what}: gravity");
            assert_eq!(
                ours(&[p.min_emit_power, p.max_emit_power]),
                hexes(g(want, "power")),
                "{what}: power"
            );
            assert_eq!(ours(&p.color1), hexes(g(want, "color1")), "{what}: color1");
            assert_eq!(ours(&p.color2), hexes(g(want, "color2")), "{what}: color2");
            assert_eq!(ours(&p.color_dead), hexes(g(want, "colorDead")), "{what}: colorDead");
            assert_eq!(v(p.min_emit_box), hexes(g(want, "minEmitBox")), "{what}: min box");
            assert_eq!(v(p.max_emit_box), hexes(g(want, "maxEmitBox")), "{what}: max box");
            assert_eq!(hex(p.update_speed), s(g(want, "updateSpeed")), "{what}: update speed");
            assert_eq!(system.is_started(), b(g(want, "started")), "{what}: started");
            let particles = g(want, "particles");
            if is_null(particles) {
                continue;
            }
            let particles = arr(particles);
            assert_eq!(system.particles().len(), particles.len(), "{what}: particle count");
            for (i, (ours_p, want_p)) in system.particles().iter().zip(particles).enumerate() {
                let mut values = vec![
                    ours_p.position.x,
                    ours_p.position.y,
                    ours_p.position.z,
                    ours_p.direction.x,
                    ours_p.direction.y,
                    ours_p.direction.z,
                ];
                values.extend_from_slice(&ours_p.color);
                values.extend_from_slice(&ours_p.color_step);
                values.extend_from_slice(&[
                    ours_p.age,
                    ours_p.life_time,
                    ours_p.size,
                    ours_p.angle,
                    ours_p.angular_speed,
                ]);
                assert_eq!(ours(&values), hexes(want_p), "{what}: particle {i}");
                particles_seen += 1;
            }
        }
    }
    assert!(particles_seen > 500, "{particles_seen} particles checked");
}
