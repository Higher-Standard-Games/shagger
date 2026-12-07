//! SHAG's `ModelSprite` against golden vectors from the TypeScript
//! (`tools/golden/model_sprite.mjs`): the flat materials and their
//! `FlatBands` uniforms, the body, band, level and merge settings, and
//! `update` (the capture camera's box, place, up vector, rotation, view and
//! projection, the sprite's place, stretch and world matrix, the capture key
//! and when it captures again), bit for bit; and `Math.asin` and
//! `Number.prototype.toFixed`, which they run through.

use shagger::babylon::maths::math_vector::{Quaternion, Vector3};
use shagger::sprites::lit_sprite::{LitSpriteOptions, SpriteLightContext};
use shagger::sprites::model_sprite::{
    BodyLook, MODEL_SPRITE_LAYER, ModelRoot, ModelSprite, ModelSpriteOptions, SourceMaterial, SourceTexture,
};
use shagger_shared::fdlibm_asin::js_asin;
use shagger_shared::js_to_fixed::js_to_fixed;
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/model_sprite.json")).expect("golden json")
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

fn opt3(v: &Value) -> Option<[f64; 3]> {
    if is_null(v) { None } else { Some(fs(v)) }
}

fn f32s(v: &Value) -> Vec<u32> {
    let text = s(v);
    (0..text.len())
        .step_by(8)
        .map(|i| {
            let b: [u8; 4] =
                std::array::from_fn(|k| u8::from_str_radix(&text[i + 2 * k..i + 2 * k + 2], 16).expect("hex"));
            u32::from_le_bytes(b)
        })
        .collect()
}

fn bits32(m: &[f32; 16]) -> Vec<u32> {
    m.iter().map(|v| v.to_bits()).collect()
}

fn bits3(v: Vector3) -> [u64; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn asin_matches_v8() {
    let doc = doc();
    let cases = arr(g(&doc, "asin"));
    for case in cases {
        let [x, want] = fs(case);
        assert!(same(js_asin(x), want), "asin({x:e}) = {:e}, V8 {want:e}", js_asin(x));
    }
    assert!(cases.len() > 4000);
}

#[test]
fn to_fixed_matches_v8() {
    let doc = doc();
    for case in arr(g(&doc, "toFixed")) {
        let c = arr(case);
        let x = f(&c[0]);
        assert_eq!(js_to_fixed(x, 2), s(&c[1]), "({x:e}).toFixed(2)");
        assert_eq!(js_to_fixed(x, 3), s(&c[2]), "({x:e}).toFixed(3)");
    }
}

fn source(spec: &Value) -> SourceMaterial {
    let texture = g(spec, "texture");
    let color = g(spec, "color");
    let pbr = s(g(spec, "kind")) == "pbr";
    SourceMaterial {
        id: n(g(spec, "id")) as u64,
        texture: (!is_null(texture)).then(|| SourceTexture {
            srgb_buffer: boolean(g(texture, "srgb")),
            gamma_space: boolean(g(texture, "gamma")),
        }),
        // A PBR material's albedoColor is white unless set; a standard one has none.
        albedo_color: if pbr {
            Some(if is_null(color) { [1.0; 3] } else { fs(color) })
        } else {
            None
        },
        back_face_culling: boolean(g(spec, "backFaceCulling")),
    }
}

fn check_bands(sprite: &ModelSprite, want: &Value, what: &str) {
    let want = arr(want);
    assert_eq!(sprite.materials().len(), want.len(), "{what}: bands");
    for (b, (material, want)) in sprite.materials().iter().zip(want).enumerate() {
        let got = material.bands.uniforms();
        for (u, name) in ["modelKey", "modelParams", "modelTint", "modelFill"].iter().enumerate() {
            let w: [f64; 4] = fs(&arr(want)[u]);
            assert!(
                got[u].iter().zip(w).all(|(a, b)| same(*a, b)),
                "{what}: band {b} {name} {:?} != {w:?}",
                got[u]
            );
        }
    }
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::too_many_lines)]
fn model_sprites_match_shag() {
    let doc = doc();
    let mut steps_checked = 0;
    for (c, case) in arr(g(&doc, "sprites")).iter().enumerate() {
        let size = arr(g(case, "size"));
        let upp = f(g(case, "upp"));
        let specs: Vec<SourceMaterial> = arr(g(case, "specs")).iter().map(source).collect();
        let meshes: Vec<Option<SourceMaterial>> = arr(g(case, "meshMaterials"))
            .iter()
            .map(|m| (!is_null(m)).then(|| specs[n(m) as usize]))
            .collect();
        let foot = g(case, "footMargin");
        let mut sprite = ModelSprite::new(
            upp,
            &ModelSpriteOptions {
                width: n(&size[0]) as u32,
                height: n(&size[1]) as u32,
                foot_margin: (!is_null(foot)).then(|| n(foot)),
                sprite: LitSpriteOptions {
                    units_per_pixel: upp,
                    ..LitSpriteOptions::default()
                },
            },
            &meshes,
        );
        assert_eq!(n(g(case, "layer")) as u32, MODEL_SPRITE_LAYER);

        // The flat materials
        let what = format!("model sprite {c}");
        for (i, mesh) in arr(g(case, "meshes")).iter().enumerate() {
            let want = g(mesh, "material");
            assert_eq!(
                sprite.mesh_material(i),
                (!is_null(want)).then(|| n(want) as usize),
                "{what}: mesh {i} material"
            );
            assert_eq!(
                sprite.mesh_layer_mask(),
                n(g(mesh, "layerMask")) as u32,
                "{what}: mesh {i} layer"
            );
        }
        assert_eq!(sprite.mesh_count(), arr(g(case, "meshes")).len());
        let flats = arr(g(case, "flats"));
        assert_eq!(sprite.materials().len(), flats.len(), "{what}: flat materials");
        for (m, (got, want)) in sprite.materials().iter().zip(flats).enumerate() {
            let d: [f64; 3] = fs(g(want, "diffuse"));
            assert_eq!(
                got.diffuse_color.map(f64::to_bits),
                d.map(f64::to_bits),
                "{what}: flat {m} diffuse"
            );
            assert_eq!(got.texture, boolean(g(want, "texture")), "{what}: flat {m} texture");
            assert_eq!(
                got.back_face_culling,
                boolean(g(want, "backFaceCulling")),
                "{what}: flat {m} culling"
            );
            assert_eq!(got.bands.linear, boolean(g(want, "linear")), "{what}: flat {m} linear");
        }

        for (k, step) in arr(g(case, "steps")).iter().enumerate() {
            let what = format!("model sprite {c} step {k}");
            for op in arr(g(step, "ops")) {
                match s(g(op, "op")) {
                    "body" => sprite.set_body(boolean(g(op, "on"))),
                    "look" => sprite.set_body_look(&BodyLook {
                        tint: opt3(g(op, "tint")),
                        fill: opt3(g(op, "fill")),
                        fill_amount: opt(g(op, "fillAmount")),
                        shade_low: opt(g(op, "shadeLow")),
                        key: opt3(g(op, "key")).map(|[x, y, z]| Vector3::new(x, y, z)),
                    }),
                    "bands" => sprite.set_band_count(f(g(op, "value"))),
                    "flat" => sprite.set_flat_levels(f(g(op, "value"))),
                    "levels" => sprite.set_color_levels(f(g(op, "value"))),
                    "merge" => sprite.set_merge(f(g(op, "tolerance")), f(g(op, "passes")), opt(g(op, "levels"))),
                    "directions" => sprite.directions = f(g(op, "value")),
                    "snap" => sprite.snap = boolean(g(op, "value")),
                    other => panic!("unknown op {other}"),
                }
            }
            let [x, y, z] = fs(g(step, "feet"));
            let facing = g(step, "facing");
            let rotation_quaternion = facing.get("quaternion").map(|q| {
                let [qx, qy, qz, qw] = fs(q);
                Quaternion {
                    x: qx,
                    y: qy,
                    z: qz,
                    w: qw,
                }
            });
            let root = ModelRoot {
                position: Vector3::new(x, y, z),
                rotation_y: facing.get("y").map_or(0.0, f),
                rotation_quaternion,
            };
            let [ex, ey, ez] = fs(g(step, "eye"));
            let eye = Vector3::new(ex, ey, ez);
            // The last frame captured: does this one ask again?
            sprite.mark_captured();
            sprite.update(s(g(step, "poseKey")), &root, eye);
            let grid = |_| None;
            let mut random = || 0.5;
            let mut ctx = SpriteLightContext {
                keep_hue: false,
                grid: &grid,
                occlusion: None,
                dt: 0.016,
                random: &mut random,
            };
            sprite.sprite.update_lighting(eye, &mut ctx);

            let p = sprite.sprite.position;
            let want: [f64; 3] = fs(g(step, "position"));
            assert_eq!(bits3(p), want.map(f64::to_bits), "{what}: position");
            assert!(same(sprite.scale_y, f(g(step, "scaleY"))), "{what}: scale");
            assert_eq!(bits32(&sprite.world_matrix()), f32s(g(step, "world")), "{what}: world");

            let camera = sprite.capture_camera();
            let ortho: [f64; 4] = fs(g(step, "ortho"));
            assert_eq!(
                [
                    camera.ortho_left,
                    camera.ortho_right,
                    camera.ortho_top,
                    camera.ortho_bottom
                ]
                .map(f64::to_bits),
                ortho.map(f64::to_bits),
                "{what}: ortho"
            );
            let want: [f64; 3] = fs(g(step, "camera"));
            assert_eq!(bits3(camera.position), want.map(f64::to_bits), "{what}: camera");
            let want: [f64; 3] = fs(g(step, "up"));
            assert_eq!(bits3(camera.up_vector), want.map(f64::to_bits), "{what}: up");
            let want: [f64; 3] = fs(g(step, "rotation"));
            assert_eq!(bits3(camera.rotation), want.map(f64::to_bits), "{what}: rotation");
            assert_eq!(bits32(&camera.view_matrix()), f32s(g(step, "view")), "{what}: view");
            assert_eq!(
                bits32(&camera.projection_matrix(false)),
                f32s(g(step, "projection")),
                "{what}: projection"
            );
            assert_eq!(
                bits32(&camera.projection_matrix(true)),
                f32s(g(step, "projectionHalfZ")),
                "{what}: projection, depth 0..1"
            );

            assert_eq!(sprite.key(), s(g(step, "key")), "{what}: key");
            assert_eq!(
                sprite.needs_capture(),
                boolean(g(step, "reset")),
                "{what}: capture again"
            );
            for layer in arr(g(step, "meshLayer")) {
                assert_eq!(sprite.mesh_layer_mask(), n(layer) as u32, "{what}: mesh layer");
            }
            assert_eq!(
                sprite.sprite_layer_mask(),
                n(g(step, "spriteLayer")) as u32,
                "{what}: sprite layer"
            );
            let merge = arr(g(step, "merge"));
            let (passes, tolerance, levels, target) = sprite.merge();
            assert_eq!(passes, n(&merge[0]) as u32, "{what}: merge passes");
            assert!(same(tolerance, f(&merge[1])), "{what}: merge tolerance");
            assert!(same(levels, f(&merge[2])), "{what}: merge levels");
            assert_eq!(target, boolean(&merge[3]), "{what}: merge target");
            check_bands(&sprite, g(step, "bands"), &what);
            steps_checked += 1;
        }
    }
    assert!(steps_checked > 150);
}
