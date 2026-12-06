//! SHAG's pixel layer and see-through against golden vectors from the
//! TypeScript (`tools/golden/see_through.mjs`, run on a Babylon NullEngine):
//! SeeThroughBlockers on synthetic brushes, SeeThrough's cut state, `cuts`
//! and ink uniforms, and the PixelLayer composite's uniforms, bit for bit.
//! The view transform is the one Babylon computed, given back as recorded.

use shagger::babylon::maths::math_vector::{Vector3, from_values};
use shagger::rendering::pixel_layer::{PixelLayerSettings, layer_cells, layer_pixel_size, pixel_layer_uniforms};
use shagger::rendering::see_through::{
    SeeThrough, SeeThroughBlocker, SeeThroughSettings, SeeView, ghost_size, see_ink_uniforms,
};
use shagger_shared::bsp::bsp_loader::{BspBrush, BspBrushSide, BspModel, BspPlane, BspTexture};
use shagger_shared::json::{self, Value};
use shagger_shared::rendering::see_through_blockers::{
    BrushSource, BuildingFilter, DEFAULT_FILTER, SeeThroughBlockers,
};

fn doc() -> Value {
    json::parse(include_str!("golden/see_through.json")).expect("golden json")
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

fn b(v: &Value) -> bool {
    v.as_bool().expect("bool")
}

fn is_null(v: &Value) -> bool {
    matches!(v, Value::Null)
}

/// A hex f64 bit pattern.
fn f(v: &Value) -> f64 {
    let text = v.as_str().expect("string");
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

fn vec3(v: &Value) -> Vector3 {
    let [x, y, z] = fs::<3>(v);
    Vector3::new(x, y, z)
}

fn int(v: &Value, key: &str) -> i32 {
    n(g(v, key)) as i32
}

fn blocker(v: &Value) -> SeeThroughBlocker {
    SeeThroughBlocker {
        min: fs(g(v, "min")),
        max: fs(g(v, "max")),
        fade: f(g(v, "fade")),
    }
}

struct Map {
    textures: Vec<BspTexture>,
    planes: Vec<BspPlane>,
    models: Vec<BspModel>,
    brushes: Vec<BspBrush>,
    brush_sides: Vec<BspBrushSide>,
}

impl Map {
    fn parse(v: &Value) -> Self {
        Self {
            textures: arr(g(v, "textures"))
                .iter()
                .map(|t| BspTexture {
                    name: g(t, "name").as_str().expect("name").to_owned(),
                    surface_flags: int(t, "surfaceFlags"),
                    content_flags: int(t, "contentFlags"),
                })
                .collect(),
            planes: arr(g(v, "planes"))
                .iter()
                .map(|p| BspPlane {
                    normal: fs::<3>(g(p, "normal")).map(|x| x as f32),
                    dist: f(g(p, "dist")) as f32,
                })
                .collect(),
            models: arr(g(v, "models"))
                .iter()
                .map(|m| BspModel {
                    mins: [0.0; 3],
                    maxs: [0.0; 3],
                    first_face: 0,
                    num_faces: 0,
                    first_brush: int(m, "firstBrush"),
                    num_brushes: int(m, "numBrushes"),
                })
                .collect(),
            brushes: arr(g(v, "brushes"))
                .iter()
                .map(|b| BspBrush {
                    first_side: int(b, "firstSide"),
                    num_sides: int(b, "numSides"),
                    shader_index: int(b, "shaderIndex"),
                })
                .collect(),
            brush_sides: arr(g(v, "brushSides"))
                .iter()
                .map(|s| BspBrushSide {
                    plane_index: int(s, "planeIndex"),
                    shader_index: int(s, "shaderIndex"),
                    surface_num: None,
                })
                .collect(),
        }
    }

    fn source(&self) -> BrushSource<'_> {
        BrushSource {
            textures: &self.textures,
            planes: &self.planes,
            models: &self.models,
            brushes: &self.brushes,
            brush_sides: &self.brush_sides,
        }
    }
}

#[test]
fn blockers_find_buildings_and_fade_them_as_shag_does() {
    let doc = doc();
    for (run, case) in arr(g(&doc, "blockers")).iter().enumerate() {
        let maps: Vec<Map> = arr(g(case, "maps")).iter().map(Map::parse).collect();
        let fv = g(case, "filter");
        let opt = |key: &str, d: f64| fv.get(key).map_or(d, f);
        let filter = BuildingFilter {
            min_width: opt("minWidth", DEFAULT_FILTER.min_width),
            min_height: opt("minHeight", DEFAULT_FILTER.min_height),
            min_top: opt("minTop", DEFAULT_FILTER.min_top),
            pad: opt("pad", DEFAULT_FILTER.pad),
        };
        let mut finder = SeeThroughBlockers::from_bsp(maps[0].source(), filter);
        for (map, offset) in maps[1..].iter().zip(arr(g(case, "adds"))) {
            let o = arr(offset);
            finder.add_bsp(map.source(), [n(&o[0]), n(&o[1]), n(&o[2])], filter);
        }
        finder.fade_seconds = f(g(case, "fadeSeconds"));
        finder.reach = f(g(case, "reach"));
        assert_eq!(finder.count(), n(g(case, "count")) as usize, "run {run} count");
        for (i, q) in arr(g(case, "onBuilding")).iter().enumerate() {
            let foot = q.get("foot").map_or(16.0, f);
            let reach = q.get("reach").map_or(0.0, f);
            assert_eq!(
                finder.on_building(fs(g(q, "point")), foot, reach),
                b(g(q, "out")),
                "run {run} onBuilding {i}"
            );
        }
        for (i, frame) in arr(g(case, "frames")).iter().enumerate() {
            let points: Vec<[f64; 3]> = arr(g(frame, "points")).iter().map(fs).collect();
            let out = finder.update(fs(g(frame, "eye")), &points, f(g(frame, "dt")));
            let want: Vec<SeeThroughBlocker> = arr(g(frame, "out")).iter().map(blocker).collect();
            assert_eq!(out.len(), want.len(), "run {run} frame {i} blockers");
            for (a, w) in out.iter().zip(&want) {
                assert_eq!(bits(a.min), bits(w.min), "run {run} frame {i} min");
                assert_eq!(bits(a.max), bits(w.max), "run {run} frame {i} max");
                assert_eq!(a.fade.to_bits(), w.fade.to_bits(), "run {run} frame {i} fade");
            }
        }
    }
}

fn see_settings(v: &Value) -> SeeThroughSettings {
    SeeThroughSettings {
        radius: f(g(v, "radius")),
        softness: f(g(v, "softness")),
        lift: f(g(v, "lift")),
        margin: f(g(v, "margin")),
        line_opacity: f(g(v, "lineOpacity")),
        wash_opacity: f(g(v, "washOpacity")),
        ink_color: fs(g(v, "inkColor")),
        step: f(g(v, "step")),
        crease: f(g(v, "crease")),
        depth_scale: f(g(v, "depthScale")),
        cap: b(g(v, "cap")),
        cap_color: fs(g(v, "capColor")),
        outlines: b(g(v, "outlines")),
        keep: f(g(v, "keep")),
    }
}

#[test]
fn the_cut_follows_the_target_as_shag_places_it() {
    let doc = doc();
    let mut see = SeeThrough::new();
    see.set_enabled(true);
    for (i, case) in arr(g(&doc, "seeThrough")).iter().enumerate() {
        see.settings = see_settings(g(case, "settings"));
        let target = g(case, "target");
        see.target = (!is_null(target)).then(|| vec3(target));
        let blockers = g(case, "blockers");
        see.blockers = (!is_null(blockers)).then(|| arr(blockers).iter().map(blocker).collect());
        let size = arr(g(case, "size"));
        let view = SeeView {
            eye: vec3(g(case, "eye")),
            transform: from_values(fs(g(case, "transform"))),
            width: n(&size[0]),
            height: n(&size[1]),
            half_z: b(g(case, "halfZ")),
        };
        see.before_render(&view);
        let want = g(case, "state");
        let s = see.state();
        assert_eq!(bits(s.target), bits(fs(g(want, "target"))), "case {i} target");
        assert_eq!(bits(s.circle), bits(fs(g(want, "circle"))), "case {i} circle");
        assert_eq!(s.height.to_bits(), f(g(want, "height")).to_bits(), "case {i} height");
        assert_eq!(bits(s.params), bits(fs(g(want, "params"))), "case {i} params");
        assert_eq!(bits(s.cap), bits(fs(g(want, "cap"))), "case {i} cap");
        assert_eq!(bits(s.mode), bits(fs(g(want, "mode"))), "case {i} mode");
        for (j, (a, w)) in s.boxes.iter().zip(arr(g(want, "boxes"))).enumerate() {
            assert_eq!(bits(*a), bits(fs(w)), "case {i} box {j}");
        }
        for (j, c) in arr(g(case, "cuts")).iter().enumerate() {
            assert_eq!(
                see.cuts(vec3(g(c, "point")), &view),
                b(g(c, "out")),
                "case {i} cuts {j}"
            );
        }
        let ghost = ghost_size(view.width, view.height, see.settings.depth_scale);
        let want_ghost = arr(g(case, "ghost"));
        assert_eq!(ghost, (n(&want_ghost[0]), n(&want_ghost[1])), "case {i} ghost");
        let ink = see_ink_uniforms(&see.settings, ghost, see.target.is_some());
        let want = g(case, "ink");
        assert_eq!(bits(ink.texel), bits(fs(g(want, "texel"))), "case {i} texel");
        assert_eq!(bits(ink.ink), bits(fs(g(want, "ink"))), "case {i} ink");
        assert_eq!(
            bits(ink.ink_color),
            bits(fs(g(want, "inkColor"))),
            "case {i} ink colour"
        );
    }
}

#[test]
fn the_pixel_layer_sizes_and_composites_as_shag_does() {
    let doc = doc();
    for (i, case) in arr(g(&doc, "pixelLayer")).iter().enumerate() {
        let v = g(case, "settings");
        let settings = PixelLayerSettings {
            pixel_size: f(g(v, "pixelSize")),
            outline: f(g(v, "outline")),
            outline_color: fs(g(v, "outlineColor")),
            levels: f(g(v, "levels")),
            depth_tolerance: f(g(v, "depthTolerance")),
            edges: f(g(v, "edges")),
            edge_depth: f(g(v, "edgeDepth")),
            edge_normal: f(g(v, "edgeNormal")),
            clean: f(g(v, "clean")),
        };
        let size = layer_pixel_size(&settings);
        assert_eq!(size.is_some(), b(g(case, "active")), "case {i} active");
        let Some(size) = size else { continue };
        let screen = arr(g(case, "size"));
        let cells = layer_cells(n(&screen[0]), n(&screen[1]), size);
        let want_cells = arr(g(case, "cells"));
        assert_eq!(cells, (n(&want_cells[0]), n(&want_cells[1])), "case {i} cells");
        let u = pixel_layer_uniforms(&settings, cells, Some(f(g(case, "fov"))), true);
        let want = g(case, "uniforms");
        assert_eq!(bits(u.layer_size), bits(fs(g(want, "layerSize"))), "case {i} layerSize");
        assert_eq!(bits(u.params), bits(fs(g(want, "params"))), "case {i} params");
        assert_eq!(
            bits(u.outline_color),
            bits(fs(g(want, "outlineColor"))),
            "case {i} outlineColor"
        );
        assert_eq!(bits(u.edges), bits(fs(g(want, "edges"))), "case {i} edges");
        assert_eq!(
            u.clean.to_bits(),
            fs::<1>(g(want, "clean"))[0].to_bits(),
            "case {i} clean"
        );
    }
}
