//! SHAG's sprite stacks against golden vectors from the TypeScript
//! (`tools/golden/sprite_stacks.mjs`): `VoxelGrid` and `bakeStack` over
//! scripted grids, `fillFor`, `stackGeometry`, `StackedSprite`'s light,
//! paint, root matrix and planar shadow, and `StackBatch`'s instance
//! buffers, bit for bit.

use std::cell::Cell;

use shagger::babylon::maths::math_vector::Vector3;
use shagger::loader::bsp::light_grid_sampling::LightSample;
use shagger::sprites::lit_sprite::SpriteLightContext;
use shagger::sprites::stack_batch::{StackBatch, StackBatchOptions};
use shagger::sprites::stacked_sprite::{
    StackAtlas, StackShadow, StackSheet, StackedSprite, StackedSpriteOptions, fill_for, stack_geometry,
};
use shagger::sprites::voxel_grid::{BakeOptions, Paint, VoxelGrid, bake_stack, parts_from_table, parts_table};
use shagger_shared::js::js_pow;
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/sprite_stacks.json")).expect("golden json")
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

fn f64s(v: &Value) -> Vec<u64> {
    bytes(v)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b))
        .collect()
}

fn f32s(v: &Value) -> Vec<u32> {
    bytes(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn bits32(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn bits64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[allow(clippy::cast_possible_truncation)]
fn table(v: &Value) -> Vec<[i64; 7]> {
    arr(v)
        .iter()
        .map(|row| {
            let row = arr(row);
            std::array::from_fn(|i| n(&row[i]) as i64)
        })
        .collect()
}

fn sheet(v: &Value) -> StackSheet {
    let a = arr(v);
    StackSheet {
        slice_width: n(&a[0]),
        slice_height: n(&a[1]),
        columns: n(&a[2]),
        count: n(&a[3]),
        atlas: (!is_null(&a[4])).then(|| {
            let atlas = arr(&a[4]);
            StackAtlas {
                width: n(&atlas[0]),
                height: n(&atlas[1]),
                parts: parts_from_table(&table(&atlas[2])),
            }
        }),
    }
}

fn shape(v: &Value) -> Box<dyn Fn(f64, f64, f64) -> bool> {
    let a = arr(v);
    let p: Vec<f64> = a[1..].iter().map(f).collect();
    match s(&a[0]) {
        "all" => Box::new(|_, _, _| true),
        "ellipsoid" => Box::new(move |x, y, z| {
            js_pow((x - p[0]) / p[3], 2.0) + js_pow((y - p[1]) / p[4], 2.0) + js_pow((z - p[2]) / p[5], 2.0) <= 1.0
        }),
        "below" => Box::new(move |_, y, z| z + y * p[0] < p[1]),
        "checker" => Box::new(move |x, y, z| (x + y + z) % p[0] == 0.0),
        other => panic!("shape {other}"),
    }
}

/// A paint per voxel.
type EachPaint = Box<dyn Fn(f64, f64, f64) -> f64>;

fn paint_fn(v: &Value) -> (Option<f64>, EachPaint) {
    let a = arr(v);
    let p: Vec<f64> = a[1..].iter().map(n).collect();
    match s(&a[0]) {
        "index" => (Some(p[0]), Box::new(|_, _, _| 0.0)),
        "stripes" => (
            None,
            Box::new(move |x, _, _| if x % p[0] < p[0] / 2.0 { p[1] } else { p[2] }),
        ),
        "holes" => (
            None,
            Box::new(move |x, _, z| if (x + z) % p[0] == 0.0 { 0.0 } else { p[1] }),
        ),
        other => panic!("paint {other}"),
    }
}

fn with_paint(v: &Value, run: impl FnOnce(&Paint<'_>)) {
    let (index, each) = paint_fn(v);
    match index {
        Some(c) => run(&Paint::Index(c)),
        None => run(&Paint::Each(&*each)),
    }
}

fn rgb(v: &Value) -> [f64; 3] {
    let a = arr(v);
    [n(&a[0]), n(&a[1]), n(&a[2])]
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn voxel_grids_and_bakes_match_shag() {
    let doc = doc();
    let mut bakes = 0;
    for (c, case) in arr(g(&doc, "grids")).iter().enumerate() {
        let size = arr(g(case, "size"));
        let mut grid = VoxelGrid::new(n(&size[0]) as usize, n(&size[1]) as usize, n(&size[2]) as usize);
        for op in arr(g(case, "ops")) {
            let op = arr(op);
            match s(&op[0]) {
                "color" => assert_eq!(f64::from(grid.color(rgb(&op[1])).expect("colour")), n(&op[2])),
                "glow" => assert_eq!(f64::from(grid.glow(rgb(&op[1])).expect("colour")), n(&op[2])),
                "solid" => {
                    let test = shape(&op[2]);
                    with_paint(&op[3], |paint| grid.solid(fs(&op[1]), &*test, paint));
                }
                "repaint" => {
                    let test = shape(&op[2]);
                    with_paint(&op[3], |paint| grid.repaint(fs(&op[1]), &*test, paint));
                }
                "box" => {
                    let b: [f64; 6] = fs(&op[1]);
                    with_paint(&op[2], |paint| grid.box_(b[0], b[1], b[2], b[3], b[4], b[5], paint));
                }
                "set" => {
                    let p: [f64; 3] = fs(&op[1]);
                    grid.set(p[0], p[1], p[2], n(&op[2]));
                }
                "mirrorY" => grid.mirror_y(),
                other => panic!("op {other}"),
            }
        }
        assert_eq!(grid.data, bytes(g(case, "data")), "grid {c}: data");
        let palette: Vec<[f64; 3]> = arr(g(case, "palette")).iter().map(rgb).collect();
        assert_eq!(grid.palette, palette, "grid {c}: palette");
        let glowing: Vec<u8> = arr(g(case, "glowing")).iter().map(|v| n(v) as u8).collect();
        assert_eq!(grid.glowing.iter().copied().collect::<Vec<_>>(), glowing);

        let o = arr(g(case, "options"));
        let options = BakeOptions {
            gap: (!is_null(&o[0])).then(|| n(&o[0]) as i64),
            atlas_width: (!is_null(&o[1])).then(|| n(&o[1]) as i64),
            underside: opt(&o[2]),
            side: opt(&o[3]),
        };
        let want = g(case, "baked");
        let baked = bake_stack(&grid, &options);
        if let Some(error) = want.get("error") {
            assert_eq!(baked.expect_err("an error").0, s(error));
            continue;
        }
        let baked = baked.expect("baked");
        let size: Vec<usize> = arr(g(want, "size")).iter().map(|v| n(v) as usize).collect();
        assert_eq!(
            vec![
                baked.width,
                baked.height,
                baked.slice_width,
                baked.slice_height,
                baked.count
            ],
            size,
            "grid {c}: size"
        );
        assert_eq!(parts_table(&baked.parts), table(g(want, "parts")), "grid {c}: parts");
        assert_eq!(baked.rgba, bytes(g(want, "rgba")), "grid {c}: rgba");
        let glow = g(want, "glow");
        assert_eq!(baked.glow, (!is_null(glow)).then(|| bytes(glow)), "grid {c}: glow");
        bakes += 1;
    }
    assert!(bakes > 40);

    let too_many = g(&doc, "tooManyColours");
    let mut grid = VoxelGrid::new(2, 2, 2);
    let mut error = None;
    for i in 0..300 {
        if let Err(e) = grid.color([f64::from(i & 255), f64::from(i >> 8), 7.0]) {
            error = Some(e.0);
            break;
        }
    }
    assert_eq!(error.as_deref(), Some(s(g(too_many, "error"))));
    assert_eq!(grid.palette.len() as f64, n(g(too_many, "palette")));

    let mut grid = VoxelGrid::new(30, 4, 2);
    let c = grid.color([10.0, 20.0, 30.0]).expect("colour");
    grid.box_(0.0, 0.0, 0.0, 29.0, 3.0, 1.0, &Paint::Index(f64::from(c)));
    let error = bake_stack(
        &grid,
        &BakeOptions {
            atlas_width: Some(16),
            ..BakeOptions::default()
        },
    )
    .expect_err("too wide");
    assert_eq!(error.0, s(g(&doc, "tooWide")));
}

#[test]
fn fill_for_and_geometry_match_shag() {
    let doc = doc();
    for v in arr(g(&doc, "fillFor")) {
        let [beta, layer, upp, want] = fs(v);
        assert_eq!(fill_for(beta, layer, upp).to_bits(), want.to_bits());
    }
    for (c, case) in arr(g(&doc, "geometry")).iter().enumerate() {
        let [upp, layer, fill, shade] = fs(g(case, "args"));
        let geometry = stack_geometry(&sheet(g(case, "sheet")), upp, layer, fill, shade);
        assert_eq!(bits64(&geometry.positions), f64s(g(case, "positions")), "geometry {c}");
        assert_eq!(bits64(&geometry.normals), f64s(g(case, "normals")), "geometry {c}");
        assert_eq!(bits64(&geometry.uvs), f64s(g(case, "uvs")), "geometry {c}");
        assert_eq!(bits64(&geometry.colors), f64s(g(case, "colors")), "geometry {c}");
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let indices: Vec<u32> = arr(g(case, "indices")).iter().map(|v| n(v) as u32).collect();
        assert_eq!(geometry.indices, indices, "geometry {c}");
    }
}

/// The scripted light grid: each call must ask at the recorded probe.
fn with_grid(calls: &Value, keep_hue: bool, run: impl FnOnce(&SpriteLightContext<'_>)) {
    let calls = arr(calls);
    let at = Cell::new(0);
    let grid = |probe: Vector3| {
        let call = &calls[at.get()];
        at.set(at.get() + 1);
        let want: [f64; 3] = fs(g(call, "probe"));
        assert_eq!(
            [probe.x, probe.y, probe.z].map(f64::to_bits),
            want.map(f64::to_bits),
            "probe"
        );
        let answer = g(call, "answer");
        if is_null(answer) {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let dir = arr(g(answer, "dir")).iter().map(|v| n(v) as u8).collect::<Vec<_>>();
        Some(LightSample {
            ambient: fs(g(answer, "a")),
            directional: fs(g(answer, "d")),
            direction: [dir[0], dir[1]],
        })
    };
    let mut random = || 0.5;
    let ctx = SpriteLightContext {
        keep_hue,
        grid: &grid,
        occlusion: None,
        dt: 0.016,
        random: &mut random,
    };
    run(&ctx);
    assert_eq!(at.get(), calls.len(), "every grid call");
}

fn assert_bits(got: &[f64], want: &Value, what: &str) {
    let want: Vec<f64> = arr(want).iter().map(f).collect();
    assert_eq!(bits64(got), bits64(&want), "{what}");
}

#[test]
fn stacked_sprites_match_shag() {
    let doc = doc();
    let mut steps = 0;
    for (c, case) in arr(g(&doc, "stacked")).iter().enumerate() {
        let o = arr(g(case, "options"));
        let options = StackedSpriteOptions {
            units_per_pixel: f(&o[0]),
            layer_height: opt(&o[1]),
            fill: opt(&o[2]),
            base_shade: opt(&o[3]),
            grid_scale: opt(&o[4]),
            exposure: opt(&o[5]),
            wrap: opt(&o[6]),
            fallback: (!is_null(&o[7])).then(|| fs(&o[7])),
            shadow: (!is_null(&o[8])).then(|| {
                let [slice, opacity] = fs(&o[8]);
                StackShadow { slice, opacity }
            }),
            paint: boolean(&o[9]),
            light_height: opt(&o[10]),
        };
        let mut sprite = StackedSprite::new(sheet(g(case, "sheet")), &options);
        assert_bits(&[sprite.length, sprite.width, sprite.height], g(case, "size"), "size");
        let mut keep_hue = false;
        for (k, step) in arr(g(case, "steps")).iter().enumerate() {
            for op in arr(g(step, "ops")) {
                let op = arr(op);
                match s(&op[0]) {
                    "position" => sprite.position = Vector3::new(f(&op[1]), f(&op[2]), f(&op[3])),
                    "heading" => sprite.set_heading(f(&op[1])),
                    "tilt" => {
                        sprite.rotation.x = f(&op[1]);
                        sprite.rotation.z = f(&op[2]);
                    }
                    "shadowDir" => {
                        sprite.shadow_direction =
                            (!is_null(&op[1])).then(|| Vector3::new(f(&op[1]), f(&op[2]), f(&op[3])));
                    }
                    "exposure" => sprite.exposure = f(&op[1]),
                    "wrap" => sprite.wrap = f(&op[1]),
                    "paint" => sprite.paint_color = [f(&op[1]), f(&op[2]), f(&op[3])],
                    "keepHue" => keep_hue = boolean(&op[1]),
                    "shadowOpacity" => sprite.shadow_opacity = f(&op[1]),
                    "enabled" => sprite.set_enabled(boolean(&op[1])),
                    other => panic!("op {other}"),
                }
            }
            with_grid(g(step, "calls"), keep_hue, |ctx| sprite.update(ctx));
            let what = format!("stack {c} step {k}");
            assert_bits(&sprite.light, g(step, "light"), &what);
            assert_bits(&sprite.emissive(), g(step, "emissive"), &what);
            let paint = g(step, "paint");
            assert_eq!(sprite.paint_emissive().is_some(), !is_null(paint), "{what}: paint");
            if let Some(p) = sprite.paint_emissive() {
                assert_bits(&p, paint, &what);
            }
            assert_eq!(bits32(&sprite.world_matrix()), f32s(g(step, "world")), "{what}: world");
            let shadow = g(step, "shadow");
            match sprite.shadow_state() {
                None => assert!(is_null(shadow), "{what}: shadow"),
                Some((enabled, position, alpha)) => {
                    let want = arr(shadow);
                    assert_eq!(enabled, boolean(&want[0]), "{what}: shadow on");
                    assert_bits(&[position.x, position.y, position.z], &want[1], &what);
                    assert_eq!(alpha.to_bits(), f(&want[2]).to_bits(), "{what}: shadow alpha");
                }
            }
            steps += 1;
        }
    }
    assert!(steps > 300);
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn stack_batches_match_shag() {
    let doc = doc();
    let mut steps = 0;
    for (c, case) in arr(g(&doc, "batches")).iter().enumerate() {
        let o = arr(g(case, "options"));
        let options = StackBatchOptions {
            units_per_pixel: f(&o[0]),
            layer_height: opt(&o[1]),
            fill: opt(&o[2]),
            base_shade: opt(&o[3]),
            grid_scale: opt(&o[4]),
            exposure: opt(&o[5]),
            wrap: opt(&o[6]),
            fallback: (!is_null(&o[7])).then(|| fs(&o[7])),
            light_height: opt(&o[8]),
            relight_every: opt(&o[9]),
            glow: boolean(&o[10]),
            glow_layers: n(&o[11]) as usize,
            bob: opt(&o[12]),
        };
        let mut batch = StackBatch::new(sheet(g(case, "sheet")), &options);
        assert_bits(&[batch.length, batch.width, batch.height], g(case, "size"), "size");
        let adds = arr(g(case, "adds"));
        let add = |batch: &mut StackBatch, a: &Value| {
            let [x, y, z, heading, scale, glow, stretch] = fs(a);
            batch.add(Vector3::new(x, y, z), heading, scale, glow, stretch);
        };
        // The copies added before the first build: those the steps do not add.
        let later = arr(g(case, "steps"))
            .iter()
            .flat_map(|step| arr(g(step, "ops")))
            .filter(|op| s(&arr(op)[0]) == "add")
            .count();
        for a in &adds[..adds.len() - later] {
            add(&mut batch, a);
        }
        for (k, step) in arr(g(case, "steps")).iter().enumerate() {
            let calls = g(step, "calls");
            for op in arr(g(step, "ops")) {
                let op = arr(op);
                match s(&op[0]) {
                    "setGlow" => batch.set_glow(f(&op[1]) as usize, f(&op[2])),
                    "setGlowLayer" => {
                        let layer = f(&op[2]);
                        if layer >= 0.0 {
                            batch.set_glow_layer(f(&op[1]) as usize, layer as usize, f(&op[3]));
                        }
                    }
                    "glowLevel" => batch.glow_level = f(&op[1]),
                    "exposure" => batch.exposure = f(&op[1]),
                    "enabled" => batch.set_enabled(boolean(&op[1])),
                    "add" => add(&mut batch, &op[1]),
                    "build" => with_grid(calls, false, |ctx| batch.build(f(&op[1]), ctx)),
                    "update" => with_grid(calls, false, |ctx| batch.update(f(&op[1]), ctx)),
                    other => panic!("op {other}"),
                }
            }
            let what = format!("batch {c} step {k}");
            assert_eq!(bits32(batch.matrices()), f32s(g(step, "matrices")), "{what}: matrices");
            assert_eq!(bits32(batch.colors()), f32s(g(step, "colors")), "{what}: colors");
            let glow = g(step, "glow");
            if is_null(glow) {
                assert!(!options.glow);
            } else {
                assert_eq!(bits32(batch.glow_colors()), f32s(glow), "{what}: glow");
            }
            for (layer, want) in arr(g(step, "layers")).iter().enumerate() {
                assert_eq!(bits32(batch.layer_colors(layer)), f32s(want), "{what}: layer {layer}");
            }
            let enabled = arr(g(step, "enabled"));
            assert_eq!(batch.is_enabled(), boolean(&enabled[0]), "{what}: enabled");
            if !is_null(&enabled[1]) {
                assert_eq!(batch.glow_enabled(), boolean(&enabled[1]), "{what}: glow enabled");
            }
            steps += 1;
        }
    }
    assert!(steps > 300);
}
