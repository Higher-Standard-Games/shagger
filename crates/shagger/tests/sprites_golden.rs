//! SHAG's HD-2D sprites against golden vectors from the TypeScript
//! (`tools/golden/sprites.mjs`, run on a Babylon NullEngine): fitSpriteLight,
//! LitSprite, LitSpriteBatch and ScatterSprites, bit for bit. The light grid,
//! occlusion and `Math.random` answers are the recorded ones, given back at
//! the probes they were asked at.

use std::cell::RefCell;

use shagger::babylon::maths::math_vector::Vector3;
use shagger::loader::bsp::light_grid_sampling::LightSample;
use shagger::sprites::lit_sprite::{
    LitSprite, LitSpriteOptions, LitSpriteShadow, SpriteLightContext, fit_sprite_light,
};
use shagger::sprites::lit_sprite_batch::{LitSpriteBatch, LitSpriteBatchEntry, LitSpriteBatchOptions};
use shagger::sprites::scatter_sprites::{ScatterItem, ScatterSprites};
use shagger::sprites::sprite_materials::FrameSheet;
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/sprites.json")).expect("golden json")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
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
    let text = s(v);
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn fs<const N: usize>(v: &Value) -> [f64; N] {
    let a = arr(v);
    std::array::from_fn(|i| f(&a[i]))
}

fn vec3(v: &Value) -> Vector3 {
    let [x, y, z] = fs::<3>(v);
    Vector3::new(x, y, z)
}

fn bytes(v: &Value) -> Vec<u8> {
    let text = s(v);
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex byte"))
        .collect()
}

fn le<T: Copy>(values: &[T], to_bytes: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    values.iter().flat_map(|&v| to_bytes(v)).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    le(values, f32::to_le_bytes)
}

fn bits<const N: usize>(values: [f64; N]) -> [u64; N] {
    values.map(f64::to_bits)
}

fn sheet(v: &Value) -> FrameSheet {
    let a = arr(v);
    FrameSheet {
        frame_width: n(&a[0]),
        frame_height: n(&a[1]),
        columns: n(&a[2]),
        rows: n(&a[3]),
    }
}

fn opt_num(options: &Value, key: &str) -> Option<f64> {
    options.get(key).map(n)
}

fn shadow_option(options: &Value) -> Option<LitSpriteShadow> {
    options.get("shadow").map(|shadow| LitSpriteShadow {
        opacity: n(shadow.get("opacity").expect("opacity")),
        sun_level: opt_num(shadow, "sunLevel"),
    })
}

fn fallback(options: &Value) -> Option<[f64; 3]> {
    options.get("fallback").map(|a| {
        let a = arr(a);
        [n(&a[0]), n(&a[1]), n(&a[2])]
    })
}

/// The recorded answers of one update, handed out in order.
struct Calls<'a> {
    grid: RefCell<std::slice::Iter<'a, Value>>,
    occlusion: RefCell<std::slice::Iter<'a, Value>>,
    random: std::slice::Iter<'a, Value>,
}

impl<'a> Calls<'a> {
    fn new(calls: &'a Value) -> Self {
        Self {
            grid: RefCell::new(arr(calls.get("grid").expect("grid")).iter()),
            occlusion: RefCell::new(arr(calls.get("occlusion").expect("occlusion")).iter()),
            random: arr(calls.get("random").expect("random")).iter(),
        }
    }

    fn grid(&self, probe: Vector3) -> Option<LightSample> {
        let call = self.grid.borrow_mut().next().expect("a grid call was recorded");
        assert_eq!(
            bits([probe.x, probe.y, probe.z]),
            bits(fs::<3>(call.get("probe").unwrap())),
            "grid probe"
        );
        let answer = call.get("answer").unwrap();
        if is_null(answer) {
            return None;
        }
        let dir = arr(answer.get("dir").unwrap());
        Some(LightSample {
            ambient: fs::<3>(answer.get("a").unwrap()),
            directional: fs::<3>(answer.get("d").unwrap()),
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            direction: [n(&dir[0]) as u8, n(&dir[1]) as u8],
        })
    }

    fn occlusion(&self, probe: Vector3) -> f64 {
        let call = self
            .occlusion
            .borrow_mut()
            .next()
            .expect("an occlusion call was recorded");
        assert_eq!(
            bits([probe.x, probe.y, probe.z]),
            bits(fs::<3>(call.get("probe").unwrap())),
            "occlusion probe"
        );
        f(call.get("answer").unwrap())
    }

    fn finish(&self) {
        assert!(self.grid.borrow_mut().next().is_none(), "grid calls left over");
        assert!(
            self.occlusion.borrow_mut().next().is_none(),
            "occlusion calls left over"
        );
    }
}

#[test]
fn fit_sprite_light_matches() {
    let doc = doc();
    for case in arr(doc.get("fit").unwrap()) {
        let [r, g, bl] = fs::<3>(case.get("rgb").unwrap());
        let out = fit_sprite_light(b(case.get("keepHue").unwrap()), r, g, bl);
        assert_eq!(bits(out), bits(fs::<3>(case.get("out").unwrap())));
    }
}

#[allow(clippy::cast_possible_truncation)]
fn apply_sprite_op(sprite: &mut LitSprite, keep_hue: &mut bool, op: &[Value]) {
    let name = s(&op[0]);
    match name {
        "position" => sprite.position = Vector3::new(f(&op[1]), f(&op[2]), f(&op[3])),
        "flip" => sprite.set_flipped(b(&op[1])),
        "frame" => sprite.set_frame(f(&op[1]) as i64, f(&op[2]) as i64),
        "outline" => sprite.outline = f(&op[1]),
        "rim" => sprite.rim = f(&op[1]),
        "rimFront" => sprite.rim_front = f(&op[1]),
        "pixelAA" => sprite.pixel_aa = b(&op[1]),
        "shadowDir" => {
            sprite.shadow_direction = if is_null(&op[1]) {
                None
            } else {
                Some(Vector3::new(f(&op[1]), f(&op[2]), f(&op[3])))
            };
        }
        "exposure" => sprite.exposure = f(&op[1]),
        "wrap" => sprite.wrap = f(&op[1]),
        "keepHue" => *keep_hue = b(&op[1]),
        "glow" => {
            let g = &op[1];
            sprite.set_glow(|settings| {
                settings.color = fs::<3>(g.get("color").unwrap());
                settings.opacity = f(g.get("opacity").unwrap());
                settings.size = f(g.get("size").unwrap());
                settings.blur = f(g.get("blur").unwrap());
                settings.offset_x = f(g.get("offsetX").unwrap());
                settings.offset_y = f(g.get("offsetY").unwrap());
                settings.pulse = f(g.get("pulse").unwrap());
                settings.pulse_rate = f(g.get("pulseRate").unwrap());
            });
        }
        "noGlow" => sprite.clear_glow(),
        "visible" => sprite.visible = b(&op[1]),
        "shadowOpacity" => sprite.shadow_opacity = f(&op[1]),
        "sunLevel" => sprite.sun_level = f(&op[1]),
        other => panic!("unknown op {other}"),
    }
}

#[test]
fn lit_sprite_matches() {
    let doc = doc();
    for (case_index, case) in arr(doc.get("litSprites").unwrap()).iter().enumerate() {
        let options = case.get("options").unwrap();
        let mut sprite = LitSprite::new(
            sheet(case.get("sheet").unwrap()),
            &LitSpriteOptions {
                units_per_pixel: n(options.get("unitsPerPixel").unwrap()),
                grid_scale: opt_num(options, "gridScale"),
                exposure: opt_num(options, "exposure"),
                wrap: opt_num(options, "wrap"),
                fallback: fallback(options),
                shadow: shadow_option(options),
            },
        );
        let occluded = b(case.get("occlusion").unwrap());
        let mut keep_hue = false;
        for (step_index, step) in arr(case.get("steps").unwrap()).iter().enumerate() {
            let at = format!("sprite {case_index} step {step_index}");
            for op in arr(step.get("ops").unwrap()) {
                apply_sprite_op(&mut sprite, &mut keep_hue, arr(op));
            }
            let calls = Calls::new(step.get("calls").unwrap());
            let mut randoms = calls.random.clone();
            let grid = |p| calls.grid(p);
            let occlusion = |p| calls.occlusion(p);
            let mut random = || f(randoms.next().expect("a random call was recorded"));
            let mut ctx = SpriteLightContext {
                keep_hue,
                grid: &grid,
                occlusion: if occluded { Some(&occlusion) } else { None },
                dt: f(step.get("dt").unwrap()),
                random: &mut random,
            };
            sprite.update_lighting(vec3(step.get("eye").unwrap()), &mut ctx);
            calls.finish();
            assert!(randoms.next().is_none(), "{at}: random calls left over");

            assert_eq!(
                sprite.rotation_y().to_bits(),
                f(step.get("rotationY").unwrap()).to_bits(),
                "{at}: rotation"
            );
            assert_eq!(
                bits(sprite.light),
                bits(fs::<3>(step.get("light").unwrap())),
                "{at}: light"
            );
            assert_eq!(
                bits(sprite.emissive()),
                bits(fs::<3>(step.get("emissive").unwrap())),
                "{at}: emissive"
            );
            assert_eq!(
                f32_bytes(&sprite.world_matrix()),
                bytes(step.get("world").unwrap()),
                "{at}: world"
            );
            assert_eq!(f32_bytes(sprite.uvs()), bytes(step.get("uvs").unwrap()), "{at}: uvs");
            let direction = step.get("lightDirection").unwrap();
            match sprite.light_direction() {
                Some(d) => assert_eq!(bits([d.x, d.y, d.z]), bits(fs::<3>(direction)), "{at}: light direction"),
                None => assert!(is_null(direction), "{at}: light direction"),
            }
            let edges = step.get("edges").unwrap();
            match sprite.edges() {
                Some(e) => {
                    let want = arr(edges);
                    let got = [
                        e.outline, e.texel_u, e.texel_v, e.rim_r, e.rim_g, e.rim_b, e.dir_u, e.dir_v,
                    ];
                    for (i, value) in got.iter().enumerate() {
                        assert_eq!(value.to_bits(), f(&want[i]).to_bits(), "{at}: edges {i}");
                    }
                    assert_eq!(e.pixel_aa, b(&want[8]), "{at}: pixel aa");
                }
                None => assert!(is_null(edges), "{at}: edges"),
            }
            let shadow = step.get("shadow").unwrap();
            if !is_null(shadow) {
                let (visible, alpha) = sprite.shadow_state();
                assert_eq!(visible, b(shadow.get("visible").unwrap()), "{at}: shadow visible");
                assert_eq!(
                    alpha.to_bits(),
                    f(shadow.get("alpha").unwrap()).to_bits(),
                    "{at}: shadow alpha"
                );
                assert_eq!(
                    f32_bytes(sprite.shadow_positions()),
                    bytes(shadow.get("positions").unwrap()),
                    "{at}: shadow positions"
                );
            }
            let glow = step.get("glow").unwrap();
            match &sprite.glow {
                Some(g) => {
                    assert_eq!(
                        f32_bytes(g.positions()),
                        bytes(glow.get("positions").unwrap()),
                        "{at}: glow quad"
                    );
                    assert_eq!(f32_bytes(g.uvs()), bytes(glow.get("uvs").unwrap()), "{at}: glow uvs");
                    assert_eq!(bits(g.glow()), bits(fs::<4>(glow.get("glow").unwrap())), "{at}: glow");
                    assert_eq!(
                        bits(g.frame()),
                        bits(fs::<4>(glow.get("frame").unwrap())),
                        "{at}: glow frame"
                    );
                    assert_eq!(g.visible(), b(glow.get("visible").unwrap()), "{at}: glow visible");
                    assert!(sprite.glow_instance().is_some() == g.visible(), "{at}: glow instance");
                }
                None => assert!(is_null(glow), "{at}: glow"),
            }
            assert_eq!(sprite.instance().is_some(), sprite.visible, "{at}: instance");
        }
    }
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn lit_sprite_batch_matches() {
    let doc = doc();
    for (case_index, case) in arr(doc.get("batches").unwrap()).iter().enumerate() {
        let options = case.get("options").unwrap();
        let mut batch = LitSpriteBatch::new(
            sheet(case.get("sheet").unwrap()),
            &LitSpriteBatchOptions {
                units_per_pixel: n(options.get("unitsPerPixel").unwrap()),
                grid_scale: opt_num(options, "gridScale"),
                fallback: fallback(options),
                shadow: shadow_option(options),
                relight_every: opt_num(options, "relightEvery"),
            },
        );
        for entry in arr(case.get("entries").unwrap()) {
            let scale = entry.get("scale").unwrap();
            batch.add(&LitSpriteBatchEntry {
                position: vec3(entry.get("position").unwrap()),
                column: n(entry.get("column").unwrap()) as i64,
                row: n(entry.get("row").unwrap()) as i64,
                flipped: b(entry.get("flipped").unwrap()),
                scale: (!is_null(scale)).then(|| f(scale)),
            });
        }
        let occluded = b(case.get("occlusion").unwrap());
        let keep_hue = b(case.get("keepHue").unwrap());
        for (step_index, step) in arr(case.get("steps").unwrap()).iter().enumerate() {
            let at = format!("batch {case_index} step {step_index}");
            for op in arr(step.get("ops").unwrap()) {
                let op = arr(op);
                match s(&op[0]) {
                    "lean" => batch.set_lean(n(&op[1]) as usize, f(&op[2])),
                    "outline" => batch.outline = f(&op[1]),
                    "rim" => batch.rim = f(&op[1]),
                    "pixelAA" => batch.pixel_aa = b(&op[1]),
                    "shadowDir" => {
                        batch.shadow_direction =
                            (!is_null(&op[1])).then(|| Vector3::new(f(&op[1]), f(&op[2]), f(&op[3])));
                    }
                    "revision" => batch.light_revision = (!is_null(&op[1])).then(|| n(&op[1]) as u64),
                    "exposure" => batch.exposure = f(&op[1]),
                    "wrap" => batch.wrap = f(&op[1]),
                    other => panic!("unknown op {other}"),
                }
            }
            let calls = Calls::new(step.get("calls").unwrap());
            let mut randoms = calls.random.clone();
            let grid = |p| calls.grid(p);
            let occlusion = |p| calls.occlusion(p);
            let mut random = || f(randoms.next().expect("a random call was recorded"));
            let mut ctx = SpriteLightContext {
                keep_hue,
                grid: &grid,
                occlusion: if occluded { Some(&occlusion) } else { None },
                dt: f(step.get("dt").unwrap()),
                random: &mut random,
            };
            batch.update(vec3(step.get("eye").unwrap()), &mut ctx);
            calls.finish();
            assert!(randoms.next().is_none(), "{at}: random calls left over");

            let edges = arr(step.get("edges").unwrap());
            let e = batch.edges();
            assert_eq!(
                bits([e.outline, e.texel_u, e.texel_v]),
                bits([f(&edges[0]), f(&edges[1]), f(&edges[2])]),
                "{at}: edges"
            );
            assert_eq!(e.pixel_aa, b(&edges[3]), "{at}: pixel aa");
            let kinds = arr(step.get("kinds").unwrap());
            assert_eq!(batch.kinds().len(), kinds.len(), "{at}: kinds");
            for (kind, want) in batch.kinds().iter().zip(kinds) {
                let name = s(want.get("name").unwrap());
                assert!(
                    name.ends_with(&format!("-{}-{}", kind.column, kind.row)),
                    "{at}: kind {name}"
                );
                assert_eq!(kind.count, n(want.get("count").unwrap()) as usize, "{at}: {name} count");
                assert_eq!(
                    f32_bytes(&kind.matrices),
                    bytes(want.get("matrices").unwrap()),
                    "{at}: {name} matrices"
                );
                assert_eq!(
                    f32_bytes(&kind.colors),
                    bytes(want.get("colors").unwrap()),
                    "{at}: {name} colours"
                );
                assert_eq!(
                    f32_bytes(&kind.rims),
                    bytes(want.get("rims").unwrap()),
                    "{at}: {name} rims"
                );
                assert_eq!(
                    f32_bytes(&kind.rim_dirs),
                    bytes(want.get("rimDirs").unwrap()),
                    "{at}: {name} rim dirs"
                );
                let shadow_matrices = want.get("shadowMatrices").unwrap();
                match &kind.shadow_matrices {
                    Some(m) => assert_eq!(f32_bytes(m), bytes(shadow_matrices), "{at}: {name} shadow matrices"),
                    None => assert!(is_null(shadow_matrices)),
                }
                let shadow_colors = want.get("shadowColors").unwrap();
                match &kind.shadow_colors {
                    Some(c) => assert_eq!(f32_bytes(c), bytes(shadow_colors), "{at}: {name} shadow colours"),
                    None => assert!(is_null(shadow_colors)),
                }
                let shadow_visible = want.get("shadowVisible").unwrap();
                if !is_null(shadow_visible) {
                    assert_eq!(
                        batch.shadows_visible(),
                        b(shadow_visible),
                        "{at}: {name} shadows visible"
                    );
                }
            }
            let (mut sprites, mut shadows) = (Vec::new(), Vec::new());
            batch.instances_into(&mut sprites, &mut shadows);
            assert_eq!(sprites.len(), batch.count(), "{at}: sprite instances");
        }
    }
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn scatter_sprites_match() {
    let doc = doc();
    for (case_index, case) in arr(doc.get("scatter").unwrap()).iter().enumerate() {
        let mut scatter = ScatterSprites::new(sheet(case.get("sheet").unwrap()));
        scatter.relight_per_frame = n(case.get("relightPerFrame").unwrap()) as usize;
        let items: Vec<ScatterItem> = arr(case.get("items").unwrap())
            .iter()
            .map(|item| {
                let angle = item.get("angle").unwrap();
                ScatterItem {
                    position: vec3(item.get("position").unwrap()),
                    frame: n(item.get("frame").unwrap()) as u32,
                    units_per_pixel: f(item.get("unitsPerPixel").unwrap()),
                    flat: b(item.get("flat").unwrap()),
                    angle: (!is_null(angle)).then(|| f(angle)),
                    flip: b(item.get("flip").unwrap()),
                }
            })
            .collect();
        let light_calls = |calls: &Value| arr(calls.get("light").unwrap()).to_vec();
        let answer_from = |calls: Vec<Value>| {
            let mut calls = calls.into_iter();
            move |probe: Vector3| {
                let call = calls.next().expect("a light call was recorded");
                assert_eq!(
                    bits([probe.x, probe.y, probe.z]),
                    bits(fs::<3>(call.get("probe").unwrap()))
                );
                let answer = call.get("answer").unwrap();
                (!is_null(answer)).then(|| fs::<3>(answer))
            }
        };
        let build = case.get("build").unwrap();
        let mut light = answer_from(light_calls(build.get("calls").unwrap()));
        scatter.build(&items, Some(&mut light));
        let buffers = scatter.buffers();
        let at = format!("scatter {case_index}");
        assert_eq!(
            f32_bytes(buffers.positions),
            bytes(build.get("positions").unwrap()),
            "{at}: positions"
        );
        assert_eq!(f32_bytes(buffers.uvs), bytes(build.get("uvs").unwrap()), "{at}: uvs");
        assert_eq!(
            f32_bytes(buffers.corners),
            bytes(build.get("corners").unwrap()),
            "{at}: corners"
        );
        assert_eq!(
            le(buffers.indices, u32::to_le_bytes),
            bytes(build.get("indices").unwrap()),
            "{at}: indices"
        );
        assert_eq!(
            f32_bytes(buffers.lights),
            bytes(build.get("lights").unwrap()),
            "{at}: lights"
        );
        for (frame_index, frame) in arr(case.get("frames").unwrap()).iter().enumerate() {
            let revision = frame.get("revision").unwrap();
            scatter.light_revision = (!is_null(revision)).then(|| n(revision) as u64);
            let calls = light_calls(frame.get("calls").unwrap());
            let expected = calls.len();
            let mut asked = 0;
            let mut answers = answer_from(calls);
            let mut light = |p| {
                asked += 1;
                answers(p)
            };
            scatter.before_render(Some(&mut light));
            assert_eq!(asked, expected, "{at} frame {frame_index}: light calls");
            assert_eq!(
                f32_bytes(scatter.buffers().lights),
                bytes(frame.get("lights").unwrap()),
                "{at} frame {frame_index}: lights"
            );
        }
    }
}
