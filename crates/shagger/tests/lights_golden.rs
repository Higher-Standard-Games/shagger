//! SHAG's lights over baked light against golden vectors from the
//! TypeScript (`tools/golden/lights.mjs`, run on a Babylon NullEngine):
//! FlickerLights, SwitchedLights and `warmCurve` frame by frame,
//! GridLitMeshes over a light grid both sides compute, and the numbers
//! BspCasterShadowPlugin binds, and the reflection volumes
//! `ReflectionVolumes.build` makes with the numbers BspReflectionPlugin
//! binds, bit for bit.

use shagger::babylon::maths::math_vector::Vector3;
use shagger::lighting::flicker_lights::{FlickerLightSpec, FlickerLights};
use shagger::lighting::grid_lit_meshes::GridLitMeshes;
use shagger::lighting::reflection_volumes::{ReflectionVolumeSpec, volume_from_spec};
use shagger::lighting::switched_lights::{SwitchedLightSpec, SwitchedLights, warm_curve};
use shagger::loader::bsp::bsp_caster_shadow_plugin::{CasterShadowSettings, caster_shadow_uniforms};
use shagger::loader::bsp::bsp_reflection_plugin::{ReflectionFaces, ReflectionGlobals, reflection_uniforms};
use shagger::loader::bsp::light_grid_sampling::LightSample;
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/lights.json")).expect("golden json")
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

fn bits<const N: usize>(values: [f64; N]) -> [u64; N] {
    values.map(f64::to_bits)
}

/// Little-endian f32 data in hex.
fn f32s(v: &Value) -> Vec<f32> {
    let text = s(v);
    (0..text.len())
        .step_by(8)
        .map(|i| {
            let b: [u8; 4] =
                std::array::from_fn(|j| u8::from_str_radix(&text[i + j * 2..i + j * 2 + 2], 16).expect("hex"));
            f32::from_le_bytes(b)
        })
        .collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    arr(v).iter().map(f).collect()
}

#[test]
fn warm_curve_matches() {
    let doc = doc();
    for (i, w) in arr(g(&doc, "warm")).iter().enumerate() {
        let [level, time, seed, out] = fs::<4>(w);
        assert_eq!(warm_curve(level, time, seed).to_bits(), out.to_bits(), "warm {i}");
    }
}

#[test]
fn flicker_lights_swing_as_shag_does() {
    let doc = doc();
    for (run, case) in arr(g(&doc, "flicker")).iter().enumerate() {
        let specs: Vec<FlickerLightSpec> = arr(g(case, "specs"))
            .iter()
            .map(|sp| FlickerLightSpec {
                origin: fs(g(sp, "origin")),
                color: fs(g(sp, "color")),
                radius: f(g(sp, "radius")),
                amount: f(g(sp, "amount")),
            })
            .collect();
        let mut lights = FlickerLights::new();
        assert_eq!(lights.build(&specs), n(g(case, "count")) as usize);
        for (i, frame) in arr(g(case, "frames")).iter().enumerate() {
            lights.strength = f(g(frame, "strength"));
            lights.speed = f(g(frame, "speed"));
            lights.update(f(g(frame, "delta")));
            let want: Vec<u64> = arr(g(frame, "intensity")).iter().map(|v| f(v).to_bits()).collect();
            let got: Vec<u64> = lights.lights().iter().map(|l| l.intensity.to_bits()).collect();
            assert_eq!(got, want, "run {run} frame {i}");
        }
    }
}

#[test]
fn switched_lights_warm_up_as_shag_does() {
    let doc = doc();
    for (run, case) in arr(g(&doc, "switched")).iter().enumerate() {
        let specs: Vec<SwitchedLightSpec> = arr(g(case, "specs"))
            .iter()
            .map(|sp| SwitchedLightSpec {
                origin: fs(g(sp, "origin")),
                color: fs(g(sp, "color")),
                radius: f(g(sp, "radius")),
                intensity: f(g(sp, "intensity")),
                key: s(g(sp, "key")).to_owned(),
            })
            .collect();
        let keys = |v: &Value| arr(v).iter().map(|k| s(k).to_owned()).collect::<Vec<_>>();
        let mut lights = SwitchedLights::new();
        lights.warm = f(g(case, "warm"));
        let initial = keys(g(case, "initial"));
        assert_eq!(
            lights.build(&specs, |k| initial.iter().any(|x| x == k)),
            n(g(case, "count")) as usize
        );
        for (i, frame) in arr(g(case, "frames")).iter().enumerate() {
            let on = keys(g(frame, "on"));
            lights.update(f(g(frame, "dt")), |k| on.iter().any(|x| x == k));
            let want: Vec<u64> = arr(g(frame, "intensity")).iter().map(|v| f(v).to_bits()).collect();
            let got: Vec<u64> = lights.lights().iter().map(|l| l.intensity.to_bits()).collect();
            assert_eq!(got, want, "run {run} frame {i} intensity");
            let want: Vec<bool> = arr(g(frame, "enabled"))
                .iter()
                .map(|v| v.as_bool().expect("bool"))
                .collect();
            let got: Vec<bool> = lights.lights().iter().map(|l| l.enabled).collect();
            assert_eq!(got, want, "run {run} frame {i} enabled");
        }
    }
}

/// The scripted light grid (the same formula as the golden script's).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn grid(p: Vector3) -> Option<LightSample> {
    if p.x > 300.0 && p.z > 300.0 {
        return None;
    }
    let a = (p.x * 0.37 + p.y * 0.11 + p.z * 0.23).abs();
    let m = |x: f64| x.floor() % 256.0;
    Some(LightSample {
        ambient: [m(a), m(a * 1.7), m(a * 0.3)],
        directional: [m(a * 2.3), m(a * 0.9), m(a * 1.1)],
        direction: [m(p.x.abs()) as u8, m(p.z.abs()) as u8],
    })
}

#[test]
fn grid_lit_meshes_light_as_shag_does() {
    let doc = doc();
    for (run, case) in arr(g(&doc, "gridLit")).iter().enumerate() {
        let mut lit = GridLitMeshes::new();
        let mut ids = Vec::new();
        for m in arr(g(case, "meshes")) {
            let world: [f32; 16] = f32s(g(m, "world")).try_into().expect("16");
            ids.push(
                lit.add(&f64s(g(m, "positions")), &f64s(g(m, "normals")), &world)
                    .expect("mesh"),
            );
        }
        for (&id, m) in ids.iter().zip(arr(g(case, "meshes"))) {
            let (positions, normals) = lit.world_vertices(id);
            for (what, got, want) in [
                ("position", positions, f32s(g(m, "worldPositions"))),
                ("normal", normals, f32s(g(m, "worldNormals"))),
            ] {
                for (j, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "run {run} world {what} {j}: {a} {b}");
                }
            }
        }
        lit.fallback = fs(g(case, "fallback"));
        for (i, step) in arr(g(case, "steps")).iter().enumerate() {
            lit.exposure = f(g(step, "exposure"));
            lit.wrap = f(g(step, "wrap"));
            let mut sampler = grid;
            let sampler: Option<&mut dyn FnMut(Vector3) -> Option<LightSample>> =
                g(step, "sampler").as_bool().expect("bool").then_some(&mut sampler);
            let relit = lit.update(f(g(step, "dt")), sampler);
            // New colours mean a relight (a relight can give the same colours)
            if g(step, "changed").as_bool().expect("bool") {
                assert!(relit, "run {run} step {i} relit");
            }
            for (&id, want) in ids.iter().zip(arr(g(step, "colors"))) {
                let want = f32s(want);
                let got = lit.colors(id);
                assert_eq!(got.len(), want.len());
                for (j, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "run {run} step {i} colour {j}: {a} {b}");
                }
            }
        }
    }
}

#[test]
fn caster_shadow_numbers_match() {
    let doc = doc();
    for (i, case) in arr(g(&doc, "caster")).iter().enumerate() {
        let v = g(case, "settings");
        let opt = |key: &str| v.get(key).map(f);
        let settings = CasterShadowSettings {
            strength: f(g(v, "strength")),
            bias: f(g(v, "bias")),
            softness: f(g(v, "softness")),
            clouds: opt("clouds"),
            cloud_scale: opt("cloudScale"),
            cloud_offset: v.get("cloudOffset").map(fs),
            cloud_cover: opt("cloudCover"),
            cloud_softness: opt("cloudSoftness"),
            relief: opt("relief"),
            pixel: opt("pixel"),
        };
        let u = caster_shadow_uniforms(
            &settings,
            f(g(case, "depthPerUnit")),
            n(g(case, "size")),
            fs(g(case, "sun")),
        );
        let out = g(case, "out");
        assert_eq!(
            bits(u.params),
            bits(fs(g(out, "casterShadowParams"))),
            "case {i} params"
        );
        assert_eq!(bits(u.cloud), bits(fs(g(out, "casterCloudParams"))), "case {i} cloud");
        assert_eq!(bits(u.sun), bits(fs(g(out, "casterSunDirection"))), "case {i} sun");
        assert_eq!(bits(u.pixel), bits(fs(g(out, "casterShadowPixel"))), "case {i} pixel");
    }
}

fn faces(name: &str) -> ReflectionFaces {
    match name {
        "all" => ReflectionFaces::All,
        "floors" => ReflectionFaces::Floors,
        "walls" => ReflectionFaces::Walls,
        other => panic!("faces {other}"),
    }
}

#[test]
fn reflection_volumes_match() {
    let doc = doc();
    let mut seen = 0;
    for (i, case) in arr(g(&doc, "reflection")).iter().enumerate() {
        let specs: Vec<ReflectionVolumeSpec> = arr(g(case, "specs"))
            .iter()
            .map(|v| ReflectionVolumeSpec {
                min: fs(g(v, "min")),
                max: fs(g(v, "max")),
                probe: v.get("probe").map(fs),
                probe_height: v.get("probeHeight").map(f),
                strength: v.get("strength").map(f),
                tint: v.get("tint").map(fs),
                faces: v.get("faces").map(|x| faces(s(x))),
                puddles: v.get("puddles").map(f),
                reach: v.get("reach").map(f),
            })
            .collect();
        // build: at most four volumes
        let volumes: Vec<_> = specs.iter().take(4).map(volume_from_spec).collect();
        let expected = arr(g(case, "volumes"));
        assert_eq!(volumes.len(), expected.len(), "case {i} count");
        assert_eq!(volumes.len(), n(g(case, "count")) as usize, "case {i} count");
        for (j, (v, e)) in volumes.iter().zip(expected).enumerate() {
            assert_eq!(bits(v.min), bits(fs(g(e, "min"))), "case {i} volume {j} min");
            assert_eq!(bits(v.max), bits(fs(g(e, "max"))), "case {i} volume {j} max");
            assert_eq!(bits(v.probe), bits(fs(g(e, "probe"))), "case {i} volume {j} probe");
            assert_eq!(
                v.strength.to_bits(),
                f(g(e, "strength")).to_bits(),
                "case {i} volume {j}"
            );
            assert_eq!(bits(v.tint), bits(fs(g(e, "tint"))), "case {i} volume {j} tint");
            assert_eq!(v.faces, faces(s(g(e, "faces"))), "case {i} volume {j} faces");
            assert_eq!(v.puddles.to_bits(), f(g(e, "puddles")).to_bits(), "case {i} volume {j}");
            assert_eq!(v.reach.to_bits(), f(g(e, "reach")).to_bits(), "case {i} volume {j}");
        }
        let gl = g(case, "globals");
        let globals = ReflectionGlobals {
            strength: f(g(gl, "strength")),
            blur: f(g(gl, "blur")),
            darken: f(g(gl, "darken")),
            eye: fs(g(gl, "eye")),
            capturing: g(gl, "capturing").as_bool().expect("bool"),
        };
        let out = g(case, "out");
        if volumes.is_empty() {
            // SHAG attaches no plugin without volumes: nothing is bound
            assert!(out.get("reflectEye").is_none(), "case {i}");
            continue;
        }
        let inverted = g(case, "inverted").as_bool().expect("bool");
        let u = reflection_uniforms(&volumes, &globals, inverted);
        assert_eq!(bits(u.eye), bits(fs(g(out, "reflectEye"))), "case {i} eye");
        assert_eq!(bits(u.wet), bits(fs(g(out, "reflectWet"))), "case {i} wet");
        for (j, rows) in u.volumes.iter().enumerate() {
            for (row, part) in rows.iter().zip(["Min", "Max", "Tint", "Probe"]) {
                assert_eq!(
                    bits(*row),
                    bits(fs(g(out, &format!("reflect{part}{j}")))),
                    "case {i} volume {j} {part}"
                );
            }
        }
        seen += 1;
    }
    assert!(seen > 100);
}
