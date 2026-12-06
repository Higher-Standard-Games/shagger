//! The HD-2D full-screen passes' headless parts against SHAG's own
//! TypeScript (`tools/golden/diorama.mjs`): `Math.tan`, the grade mixer,
//! `blend` and `lutStrip`, and the uniforms the diorama (with its cone
//! light), Kuwahara and ink passes set. Every number must agree to the bit.

mod common;

use common::{bytes, f};
use shagger_shared::effects::diorama_post_process::{DEFAULT_PASS_SETTINGS, DioramaFrame, diorama_uniforms};
use shagger_shared::effects::grade_profiles::{
    GradeLut, GradeMixer, GradeProfile, GradeState, GradeZone, blend, built_in_grades, lut_strip,
};
use shagger_shared::effects::ink_post_process::{
    DEFAULT_INK, InkMaskFrame, InkSettings, ink_line_uniforms, ink_mask_uniforms,
};
use shagger_shared::effects::kuwahara_post_process::{kuwahara_on, kuwahara_params};
use shagger_shared::js::js_tan;
use shagger_shared::json::{self, Value};
use shagger_shared::lighting::pixel_cone_light::ConeLightSettings;

fn doc() -> Value {
    json::parse(include_str!("golden/diorama.json")).expect("golden json")
}

fn g<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("{key}"))
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn opt<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|x| !matches!(x, Value::Null))
}

fn fs(v: &Value) -> Vec<f64> {
    arr(v).iter().map(f).collect()
}

fn f3(v: &Value) -> [f64; 3] {
    let a = fs(v);
    [a[0], a[1], a[2]]
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn check(what: &str, got: &[f64], want: &Value) {
    let want = fs(want);
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(&want) {
        assert!(same(*g, *w), "{what}: {got:?} != {want:?}");
    }
}

fn profile(v: &Value) -> GradeProfile {
    GradeProfile {
        matrix: opt(v, "matrix").map(|m| fs(m).try_into().expect("9")),
        lift: opt(v, "lift").map(f3),
        gamma: opt(v, "gamma").map(f3),
        gain: opt(v, "gain").map(f3),
        tint: opt(v, "tint").map(f3),
        saturation: opt(v, "saturation").map(f),
        contrast: opt(v, "contrast").map(f),
        exposure: opt(v, "exposure").map(f),
        vignette: opt(v, "vignette").map(f),
        vignette_color: opt(v, "vignetteColor").map(f3),
        lut: opt(v, "lut").map(|l| s(l).to_owned()),
        lut_amount: opt(v, "lutAmount").map(f),
    }
}

fn state(v: &Value) -> GradeState {
    GradeState {
        matrix: fs(g(v, "matrix")).try_into().expect("9"),
        lift: f3(g(v, "lift")),
        gamma: f3(g(v, "gamma")),
        gain: f3(g(v, "gain")),
        tint: f3(g(v, "tint")),
        saturation: f(g(v, "saturation")),
        contrast: f(g(v, "contrast")),
        exposure: f(g(v, "exposure")),
        vignette: f(g(v, "vignette")),
        vignette_color: f3(g(v, "vignetteColor")),
        luts: arr(g(v, "luts"))
            .iter()
            .map(|l| GradeLut {
                lut: s(g(l, "lut")).to_owned(),
                amount: f(g(l, "amount")),
            })
            .collect(),
    }
}

fn check_state(what: &str, got: &GradeState, want: &Value) {
    let want = state(want);
    let flat = |g: &GradeState| {
        let mut v = g.matrix.to_vec();
        for c in [g.lift, g.gamma, g.gain, g.tint, g.vignette_color] {
            v.extend(c);
        }
        v.extend([g.saturation, g.contrast, g.exposure, g.vignette]);
        v.extend(g.luts.iter().map(|l| l.amount));
        v
    };
    let (a, b) = (flat(got), flat(&want));
    assert!(
        a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| same(*x, *y)),
        "{what}: {got:?} != {want:?}"
    );
    let names = |g: &GradeState| g.luts.iter().map(|l| l.lut.clone()).collect::<Vec<_>>();
    assert_eq!(names(got), names(&want), "{what}: lut names");
}

#[test]
fn math_tan_matches_v8() {
    let doc = doc();
    for pair in arr(g(&doc, "tan")) {
        let (x, want) = (f(&arr(pair)[0]), f(&arr(pair)[1]));
        assert!(same(js_tan(x), want), "tan({x:e}) = {:e}, V8 {want:e}", js_tan(x));
    }
}

#[test]
fn blend_matches() {
    let doc = doc();
    let built_in = built_in_grades();
    for (i, case) in arr(g(&doc, "blends")).iter().enumerate() {
        let profiles: Vec<(GradeProfile, f64)> = arr(g(case, "sources"))
            .iter()
            .map(|src| {
                let p = match opt(src, "builtIn") {
                    Some(name) => built_in
                        .iter()
                        .find(|(n, _)| *n == s(name))
                        .expect("built-in")
                        .1
                        .clone(),
                    None => profile(g(src, "profile")),
                };
                (p, f(g(src, "weight")))
            })
            .collect();
        let sources: Vec<(&GradeProfile, f64)> = profiles.iter().map(|(p, w)| (p, *w)).collect();
        check_state(&format!("blend {i}"), &blend(&sources), g(case, "out"));
    }
}

#[test]
fn grade_mixer_matches() {
    let doc = doc();
    for (run, mixer_doc) in arr(g(&doc, "mixers")).iter().enumerate() {
        let mut mixer = GradeMixer::new();
        for (i, step) in arr(g(mixer_doc, "steps")).iter().enumerate() {
            let what = format!("mixer {run} step {i}");
            let name = opt(step, "name").map(s);
            match s(g(step, "op")) {
                "define" => mixer.define(name.expect("name"), profile(g(step, "profile"))),
                "push" => mixer.push(
                    name.expect("name"),
                    opt(step, "fade").map(f),
                    opt(step, "weight").map(f),
                ),
                "pop" => mixer.pop(name, opt(step, "fade").map(f)),
                "clear" => mixer.clear(),
                "zones" => mixer.set_zones(
                    arr(g(step, "zones"))
                        .iter()
                        .map(|z| GradeZone {
                            profile: s(g(z, "profile")).to_owned(),
                            x: f(g(z, "x")),
                            y: f(g(z, "y")),
                            z: f(g(z, "z")),
                            radius: f(g(z, "radius")),
                            falloff: f(g(z, "falloff")),
                            strength: opt(z, "strength").map(f),
                        })
                        .collect(),
                ),
                "update" => {
                    let point = opt(step, "point").map(f3);
                    let out = mixer.update(f(g(step, "dt")), s(g(step, "base")), point);
                    check_state(&what, &out, g(step, "out"));
                    let weights = mixer.weights();
                    let want = arr(g(step, "weights"));
                    assert_eq!(weights.len(), want.len(), "{what}: layers");
                    for ((name, w), pair) in weights.iter().zip(want) {
                        assert_eq!(name, s(&arr(pair)[0]), "{what}");
                        assert!(same(*w, f(&arr(pair)[1])), "{what}: {name} {w}");
                    }
                }
                op => panic!("unknown op {op}"),
            }
        }
        let names: Vec<String> = arr(g(mixer_doc, "names")).iter().map(|n| s(n).to_owned()).collect();
        assert_eq!(mixer.names(), names, "mixer {run} names");
    }
}

#[test]
fn lut_strip_matches() {
    let doc = doc();
    let strip = lut_strip(|[r, g, b]| [r * 1.2 - 0.05, g * g, b.sqrt() * 0.9 + r * 0.1]);
    assert_eq!(strip, bytes(g(&doc, "strip")));
}

fn cone(v: &Value) -> ConeLightSettings {
    ConeLightSettings {
        strength: f(g(v, "strength")),
        position: f3(g(v, "position")),
        direction: f3(g(v, "direction")),
        range: f(g(v, "range")),
        inner: f(g(v, "inner")),
        outer: f(g(v, "outer")),
        bands: f(g(v, "bands")),
        pixel: f(g(v, "pixel")),
        core_color: f3(g(v, "coreColor")),
        edge_color: f3(g(v, "edgeColor")),
        gain: f(g(v, "gain")),
        lift: f(g(v, "lift")),
        bright: f(g(v, "bright")),
        shadow: f(g(v, "shadow")),
        thickness: f(g(v, "thickness")),
        spill: f(g(v, "spill")),
        spill_strength: f(g(v, "spillStrength")),
        flare: f(g(v, "flare")),
        clearance: f(g(v, "clearance")),
        debug: opt(v, "debug").map_or(0.0, f),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn diorama_uniforms_match() {
    let doc = doc();
    for (i, case) in arr(g(&doc, "diorama")).iter().enumerate() {
        let v = g(case, "settings");
        let n = |k: &str| f(g(v, k));
        let c = |k: &str| f3(g(v, k));
        let settings = shagger_shared::effects::diorama_post_process::DioramaPostProcessSettings {
            blur: n("blur"),
            taps: n("taps"),
            focus_band: n("focusBand"),
            falloff: n("falloff"),
            mist_density: n("mistDensity"),
            mist_start: n("mistStart"),
            mist_max: n("mistMax"),
            mist_color: c("mistColor"),
            sky_mist: n("skyMist"),
            saturation: n("saturation"),
            split_tone: n("splitTone"),
            contrast: n("contrast"),
            near_blur: n("nearBlur"),
            shadow_tint: c("shadowTint"),
            highlight_tint: c("highlightTint"),
            haze_amount: n("hazeAmount"),
            haze_base: n("hazeBase"),
            haze_height: n("hazeHeight"),
            haze_distance: n("hazeDistance"),
            haze_color: c("hazeColor"),
            sun_direction: c("sunDirection"),
            sun_glow: n("sunGlow"),
            lens: n("lens"),
            grain: n("grain"),
            sharpen: n("sharpen"),
            grade: opt(case, "grade").map(state),
            vignette: n("vignette"),
            vignette_inner: n("vignetteInner"),
            vignette_outer: n("vignetteOuter"),
            vignette_roundness: n("vignetteRoundness"),
            vignette_color: c("vignetteColor"),
            edge_blur: n("edgeBlur"),
            spot: n("spot"),
            spot_centre: c("spotCentre"),
            spot_half_x: n("spotHalfX"),
            spot_half_z: n("spotHalfZ"),
            spot_soft: n("spotSoft"),
            spot_top: n("spotTop"),
            spot_top_soft: n("spotTopSoft"),
            spot_dim: n("spotDim"),
            spot_saturation: n("spotSaturation"),
            spot_blur: n("spotBlur"),
            spot_gain: n("spotGain"),
            spot_tint: c("spotTint"),
            shade: n("shade"),
            shade_origin_x: n("shadeOriginX"),
            shade_origin_z: n("shadeOriginZ"),
            shade_size_x: n("shadeSizeX"),
            shade_size_z: n("shadeSizeZ"),
            shade_top: n("shadeTop"),
            shade_dark: n("shadeDark"),
            shade_dark_tint: c("shadeDarkTint"),
            shade_fog: n("shadeFog"),
            shade_fog_saturation: n("shadeFogSaturation"),
            cone: cone(g(case, "cone")),
        };
        if i == 0 {
            assert_eq!(settings, DEFAULT_PASS_SETTINGS, "the first case is the defaults");
        }
        let ready = arr(g(case, "lutsReady"));
        let frame = DioramaFrame {
            focus_distance: f(g(case, "focus")),
            width: f(g(case, "width")),
            height: f(g(case, "height")),
            fov: f(g(case, "fov")),
            far: f(g(case, "far")),
            extra_depth: g(case, "extraDepth").as_bool().expect("bool"),
            luts_ready: [ready[0].as_bool().expect("bool"), ready[1].as_bool().expect("bool")],
            shade_ready: g(case, "shadeReady").as_bool().expect("bool"),
            // The pass's frame counter: one onApply per case, from 1
            frame: (i + 1) as f64,
        };
        let u = diorama_uniforms(&settings, &frame);
        let w = g(case, "uniforms");
        let what = |name: &str| format!("diorama {i} {name}");
        let pairs: Vec<(&str, Vec<f64>)> = vec![
            ("texelSize", u.texel_size.to_vec()),
            ("focus", u.focus.to_vec()),
            ("maxBlur", vec![u.max_blur]),
            ("dofTaps", vec![u.dof_taps]),
            ("mistColor", u.mist_color.to_vec()),
            ("mist", u.mist.to_vec()),
            ("grade", u.grade.to_vec()),
            ("shape", u.shape.to_vec()),
            ("shadowTint", u.shadow_tint.to_vec()),
            ("skyMist", vec![u.sky_mist]),
            ("highlightTint", u.highlight_tint.to_vec()),
            ("useExtraDepth", vec![u.use_extra_depth]),
            ("haze", u.haze.to_vec()),
            ("hazeColor", u.haze_color.to_vec()),
            ("sunGlow", u.sun_glow.to_vec()),
            ("viewScale", u.view_scale.to_vec()),
            ("gradeR", u.grade_r.to_vec()),
            ("gradeG", u.grade_g.to_vec()),
            ("gradeB", u.grade_b.to_vec()),
            ("gradeLift", u.grade_lift.to_vec()),
            ("gradeGammaInv", u.grade_gamma_inv.to_vec()),
            ("gradeGain", u.grade_gain.to_vec()),
            ("gradeTint", u.grade_tint.to_vec()),
            ("gradeShape", u.grade_shape.to_vec()),
            ("vignette", u.vignette.to_vec()),
            ("vignetteColor", u.vignette_color.to_vec()),
            ("edgeBlur", vec![u.edge_blur]),
            ("spot", u.spot.to_vec()),
            ("spotBox", u.spot_box.to_vec()),
            ("spotEdge", u.spot_edge.to_vec()),
            ("spotLook", u.spot_look.to_vec()),
            ("spotTint", u.spot_tint.to_vec()),
            ("shade", u.shade.to_vec()),
            ("shadeBox", u.shade_box.to_vec()),
            ("shadeTint", u.shade_tint.to_vec()),
            ("aspect", vec![u.aspect]),
            ("lutAmounts", u.lut_amounts.to_vec()),
            ("grain", u.grain.to_vec()),
            ("sharpen", vec![u.sharpen]),
            ("coneLamp", u.cone.lamp.to_vec()),
            ("coneDir", u.cone.dir.to_vec()),
            ("coneShape", u.cone.shape.to_vec()),
            ("coneCore", u.cone.core.to_vec()),
            ("coneEdge", u.cone.edge.to_vec()),
            ("coneLook", u.cone.look.to_vec()),
            ("coneSpill", u.cone.spill.to_vec()),
            ("coneExtra", u.cone.extra.to_vec()),
        ];
        let keys = match w {
            Value::Object(o) => o.len(),
            _ => panic!("uniforms"),
        };
        assert_eq!(keys, pairs.len(), "every uniform is checked");
        for (name, got) in pairs {
            check(&what(name), &got, g(w, name));
        }
    }
}

#[test]
fn kuwahara_matches() {
    let doc = doc();
    let mut attached = false;
    for (i, case) in arr(g(&doc, "kuwahara")).iter().enumerate() {
        let (r, l, c) = (f(g(case, "radius")), f(g(case, "levels")), f(g(case, "cell")));
        let on = kuwahara_on(r, l, c);
        assert_eq!(on, g(case, "on").as_bool().expect("bool"), "kuwahara {i}");
        assert_eq!(
            on != attached,
            g(case, "changed").as_bool().expect("bool"),
            "kuwahara {i}"
        );
        attached = on;
        if on {
            let u = g(case, "uniforms");
            let (w, h) = (f(g(case, "width")), f(g(case, "height")));
            check(&format!("kuwahara {i}"), &[1.0 / w, 1.0 / h], g(u, "texelSize"));
            check(&format!("kuwahara {i}"), &kuwahara_params(r, l, c), g(u, "params"));
        }
    }
}

#[test]
fn ink_matches() {
    let doc = doc();
    for (i, case) in arr(g(&doc, "ink")).iter().enumerate() {
        let v = g(case, "settings");
        let settings = InkSettings {
            step: f(g(v, "step")),
            crease: f(g(v, "crease")),
            style: f(g(v, "style")),
            marked_style: f(g(v, "markedStyle")),
            marked_width: f(g(v, "markedWidth")),
            width: f(g(v, "width")),
            opacity: f(g(v, "opacity")),
            wobble: f(g(v, "wobble")),
            grain: f(g(v, "grain")),
            color: f3(g(v, "color")),
        };
        let b = |k: &str| g(case, k).as_bool().expect("bool");
        let (w, h) = (f(g(case, "width")), f(g(case, "height")));
        let frame = InkMaskFrame {
            width: f(g(case, "depthWidth")).min(w),
            height: f(g(case, "depthHeight")).min(h),
            fov: f(g(case, "fov")),
            far: f(g(case, "far")),
            depth: b("depth"),
            extra_depth: b("extra"),
            mark: b("mark"),
            depth_precision: f(g(case, "precision")),
        };
        let m = ink_mask_uniforms(&settings, &frame);
        let what = format!("ink {i}");
        let mask = g(case, "mask");
        check(&what, &m.depth_texel, g(mask, "depthTexel"));
        check(&what, &m.edge, g(mask, "edge"));
        check(&what, &m.pixel_angle, g(mask, "pixelAngle"));
        check(&what, &[m.use_mark], g(mask, "useMark"));
        let l = ink_line_uniforms(&settings, w, h, b("mark"));
        let lines = g(case, "lines");
        check(&what, &l.texel_size, g(lines, "texelSize"));
        check(&what, &l.line, g(lines, "line"));
        check(&what, &l.marked, g(lines, "marked"));
        check(&what, &l.ink_color, g(lines, "inkColor"));
    }
    assert_eq!(DEFAULT_INK.step, 6.0);
}
