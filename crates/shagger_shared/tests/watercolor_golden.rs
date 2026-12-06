//! The watercolour's headless parts against SHAG's own TypeScript
//! (`tools/golden/watercolor.mjs`): the paper, the texture-space painter
//! and the pass's pigment and view angles. Every byte and number must agree.

mod common;

use common::{bytes, f};
use shagger_shared::effects::watercolor_paper::{make_paper_height, paper_rgba};
use shagger_shared::effects::watercolor_post_process::{ViewAngles, pigment_absorbance};
use shagger_shared::effects::watercolor_texture_painter::{
    AtlasSource, LightmapPaintInput, LightmapPaintSettings, LightmapSurface, PaintParams, PaintSurface, dilate,
    paint_layer, paint_lightmap, paper_height, rasterise,
};
use shagger_shared::js::{js_exp, js_log, js_pow};
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/watercolor.json")).expect("golden json")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn usize_of(v: &Value) -> usize {
    v.as_f64().expect("number") as usize
}

fn rgb(v: &Value) -> [f64; 3] {
    let a = arr(v);
    [f(&a[0]), f(&a[1]), f(&a[2])]
}

fn f32s(v: &Value) -> Vec<f32> {
    bytes(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn fnv(data: &[u8]) -> String {
    let mut h: u32 = 0x811c_9dc5;
    for &b in data {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    format!("{h:08x}")
}

fn fnv32(values: &[f32]) -> String {
    fnv(&le_bytes(values))
}

fn params(v: &Value) -> PaintParams {
    let g = |k: &str| f(v.get(k).unwrap_or_else(|| panic!("param {k}")));
    PaintParams {
        seed: g("seed"),
        spacing: g("spacing"),
        dab_length: g("dabLength"),
        dab_width: g("dabWidth"),
        load_jitter: g("loadJitter"),
        glaze: g("glaze"),
        tooth: g("tooth"),
        flow_scale: g("flowScale"),
        water: g("water"),
        steps: g("steps"),
        spread: g("spread"),
        evaporate: g("evaporate"),
        edge_evaporate: g("edgeEvaporate"),
        seep: g("seep"),
        absorb: g("absorb"),
        grain: g("grain"),
        paper_scale: g("paperScale"),
    }
}

fn surface(v: &Value) -> LightmapSurface {
    LightmapSurface {
        positions: f32s(v.get("positions").unwrap()),
        uvs: f32s(v.get("uvs").unwrap()),
        indices: arr(v.get("indices").unwrap())
            .iter()
            .map(|i| i.as_f64().unwrap() as u32)
            .collect(),
    }
}

#[test]
fn paper_matches() {
    let d = doc();
    assert_eq!(fnv32(&make_paper_height(40.0)), s(d.get("paperHeight").unwrap()));
    assert_eq!(fnv(&paper_rgba()), s(d.get("paperRgba").unwrap()));
}

#[test]
fn pigment_and_view_match() {
    let d = doc();
    for case in arr(d.get("absorbance").unwrap()) {
        let c = arr(case);
        let got = pigment_absorbance(&rgb(&c[0]), &rgb(&c[1]));
        let want = rgb(&c[2]);
        for i in 0..3 {
            assert_eq!(got[i].to_bits(), want[i].to_bits(), "{case:?}");
        }
    }
    let mut view = ViewAngles::default();
    for (step, case) in arr(d.get("view").unwrap()).iter().enumerate() {
        let c = arr(case);
        view.update(rgb(&c[0]));
        assert_eq!(view.yaw.to_bits(), f(&c[3]).to_bits(), "yaw at {step}");
        assert_eq!(view.pitch.to_bits(), f(&c[4]).to_bits(), "pitch at {step}");
        let offset = view.paper_offset(f(&c[1]), f(&c[2]));
        let want = arr(&c[5]);
        assert_eq!(offset[0].to_bits(), f(&want[0]).to_bits(), "offset x at {step}");
        assert_eq!(offset[1].to_bits(), f(&want[1]).to_bits(), "offset y at {step}");
    }
}

#[test]
fn painter_noise_and_charts_match() {
    let d = doc();
    for case in arr(d.get("paperHeights").unwrap()) {
        let c = arr(case);
        let h = paper_height(usize_of(&c[0]), f(&c[1]), f(&c[2]));
        assert_eq!(fnv32(&h), s(&c[3]), "{case:?}");
    }
    for case in arr(d.get("rasterise").unwrap()) {
        let size = usize_of(case.get("size").unwrap());
        let sf = surface(case.get("surface").unwrap());
        let normals = f32s(case.get("normals").unwrap());
        let colors = f32s(case.get("colors").unwrap());
        for (key, with) in [("all", true), ("bare", false)] {
            let t = rasterise(
                &AtlasSource {
                    positions: &sf.positions,
                    normals: with.then_some(normals.as_slice()),
                    colors: with.then_some(colors.as_slice()),
                    uvs: &sf.uvs,
                    indices: &sf.indices,
                },
                size,
            );
            let want = arr(case.get(key).unwrap());
            assert_eq!(t.mask, bytes(&want[0]), "{key} mask");
            assert_eq!(fnv32(&t.pos), s(&want[1]), "{key} pos");
            assert_eq!(fnv32(&t.nrm), s(&want[2]), "{key} nrm");
            assert_eq!(fnv32(&t.col), s(&want[3]), "{key} col");
        }
    }
    for case in arr(d.get("dilate").unwrap()) {
        let size = usize_of(case.get("size").unwrap());
        let mut rgb = f32s(case.get("rgb").unwrap());
        dilate(
            size,
            &bytes(case.get("mask").unwrap()),
            &mut rgb,
            usize_of(case.get("passes").unwrap()),
        );
        assert_eq!(le_bytes(&rgb), bytes(case.get("out").unwrap()));
    }
}

#[test]
fn paint_layer_matches() {
    let d = doc();
    for (n, case) in arr(d.get("paintLayer").unwrap()).iter().enumerate() {
        let mask = bytes(case.get("mask").unwrap());
        let pos = f32s(case.get("pos").unwrap());
        let target = f32s(case.get("target").unwrap());
        let out = paint_layer(
            &PaintSurface {
                size: usize_of(case.get("size").unwrap()),
                mask: &mask,
                pos: &pos,
                target: &target,
            },
            &params(case.get("params").unwrap()),
        );
        assert_eq!(fnv32(&out), s(case.get("out").unwrap()), "paintLayer case {n}");
    }
}

#[test]
fn paint_lightmap_matches() {
    let d = doc();
    for (n, case) in arr(d.get("paintLightmap").unwrap()).iter().enumerate() {
        let g = |k: &str| f(case.get(k).unwrap());
        let input = LightmapPaintInput {
            size: usize_of(case.get("size").unwrap()),
            pixels: bytes(case.get("pixels").unwrap()),
            level: g("level"),
            scale: g("scale"),
            surfaces: arr(case.get("surfaces").unwrap()).iter().map(surface).collect(),
        };
        let tones = rgb(case.get("tones").unwrap());
        let cuts = arr(case.get("cuts").unwrap());
        let settings = LightmapPaintSettings {
            tones,
            cuts: [f(&cuts[0]), f(&cuts[1])],
            full_light: g("fullLight"),
            softness: g("softness"),
            uneven: g("uneven"),
            blotch: g("blotch"),
            paint: params(case.get("paint").unwrap()),
        };
        let out = paint_lightmap(&input, &settings);
        let want = bytes(case.get("out").unwrap());
        let first = out.iter().zip(&want).position(|(a, b)| a != b);
        assert_eq!(out.len(), want.len(), "paintLightmap case {n} size");
        assert_eq!(first, None, "paintLightmap case {n}: first differing byte");
    }
}

#[test]
fn math_matches_v8() {
    let d = doc();
    let math = d.get("math").unwrap();
    type Case = (&'static str, fn(f64) -> f64);
    let cases: [Case; 4] = [
        ("exp", js_exp),
        ("log", js_log),
        ("cube", |x: f64| js_pow(x.abs(), 3.0)),
        ("asin", libm::asin),
    ];
    for (name, func) in cases {
        for case in arr(math.get(name).unwrap()) {
            let c = arr(case);
            let (x, want) = (f(&c[0]), f(&c[1]));
            let got = func(x);
            assert!(
                (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                "{name}({x:e}) = {got:e}, V8 {want:e}"
            );
        }
    }
}
