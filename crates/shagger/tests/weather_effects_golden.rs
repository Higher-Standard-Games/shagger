//! SHAG's weather effects against golden vectors from the TypeScript
//! (`tools/golden/weather_effects.mjs`): `WindSystem` stepped with a
//! scripted `Math.random`, `PixelParticles` (motes, rain, snow, embers),
//! the `Flutter` and `SnowCover` uniforms and attach rules, and
//! `StylizedWater`'s shore field and uniforms, bit for bit.

use std::cell::RefCell;
use std::rc::Rc;

use glam::Mat4;
use shagger::babylon::maths::math_vector::Vector3;
use shagger::effects::flutter::{Flutter, MaterialClass, PluginTarget};
use shagger::effects::pixel_particles::{
    EmberSettings, MoteSettings, PixelParticles, PrecipitationKind, PrecipitationSettings,
};
use shagger::effects::snow_cover::SnowCover;
use shagger::effects::stylized_water::{StylizedWater, WaterMesh};
use shagger::effects::wind_system::{WindSettingsPatch, WindState, WindSystem};
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/weather_effects.json")).expect("golden json")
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

fn opt<const N: usize>(v: &Value) -> Option<[f64; N]> {
    (!is_null(v)).then(|| fs(v))
}

fn opt_f(v: &Value) -> Option<f64> {
    (!is_null(v)).then(|| f(v))
}

fn vec3(v: &Value) -> Vector3 {
    let [x, y, z] = fs(v);
    Vector3::new(x, y, z)
}

fn opt_vec3(v: &Value) -> Option<Vector3> {
    (!is_null(v)).then(|| vec3(v))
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
    arr(v).iter().map(|x| n(x) as u32).collect()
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

/// The script's xorshift32.
fn xorshift(start: u32) -> impl FnMut() -> f64 {
    let mut seed = start;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed) / 4_294_967_296.0
    }
}

/// A hex f64 as JavaScript's `${number}` would not be needed: the log keeps
/// the bit patterns.
fn hex(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    format!("{:016x}", x.to_bits())
}

fn patch(v: &Value) -> WindSettingsPatch {
    let k = |key: &str| opt_f(g(v, key));
    WindSettingsPatch {
        base_strength: k("baseStrength"),
        gust_frequency: k("gustFrequency"),
        gust_intensity: k("gustIntensity"),
        variability: k("variability"),
        angle: k("angle"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn wind_matches_shag() {
    let doc = doc();
    let mut frames = 0;
    for (c, case) in arr(g(&doc, "wind")).iter().enumerate() {
        let mut wind = WindSystem::new(xorshift(n(g(case, "seed")) as u32));
        let heard: Rc<RefCell<Vec<String>>> = Rc::default();
        let mut listeners = 0u64;
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("wind {c} op {o}");
            match s(g(op, "op")) {
                "start" => {
                    let p = g(op, "patch");
                    let p = (!is_null(p)).then(|| patch(p));
                    wind.start(p.as_ref());
                }
                "stop" => wind.stop(),
                "settings" => wind.update_settings(&patch(g(op, "patch"))),
                "strength" => wind.set_strength(f(g(op, "value"))),
                "angle" => wind.set_angle(f(g(op, "value"))),
                "gust" => wind.trigger_gust(f(g(op, "value"))),
                "listen" => {
                    let id = listeners;
                    listeners += 1;
                    let log = heard.clone();
                    let got = wind.add_listener(Box::new(move |state: &WindState| {
                        log.borrow_mut().push(format!("{id}:{}", hex(state.strength)));
                    }));
                    assert_eq!(got, id, "{what}: listener id");
                }
                "unlisten" => wind.remove_listener(n(g(op, "id")) as u64),
                "calmBreeze" => wind.calm_breeze(),
                "moderateWind" => wind.moderate_wind(),
                "stormWind" => wind.storm_wind(),
                "frame" => {
                    wind.before_render(f(g(op, "deltaMs")));
                    frames += 1;
                }
                other => panic!("{what}: op {other}"),
            }
            let st = g(op, "state");
            let state = wind.get_state();
            let dir = state.direction;
            assert_eq!(
                [dir.x.to_bits(), dir.y.to_bits(), dir.z.to_bits()],
                fs::<3>(g(st, "direction")).map(f64::to_bits),
                "{what}: direction"
            );
            assert_eq!(
                state.strength.to_bits(),
                f(g(st, "strength")).to_bits(),
                "{what}: strength"
            );
            assert_eq!(
                state.base_strength.to_bits(),
                f(g(st, "baseStrength")).to_bits(),
                "{what}: base"
            );
            assert_eq!(
                state.gust_strength.to_bits(),
                f(g(st, "gustStrength")).to_bits(),
                "{what}: gust"
            );
            assert_eq!(state.angle.to_bits(), f(g(st, "angle")).to_bits(), "{what}: angle");
            let want = patch(g(op, "settings"));
            let got = wind.get_settings();
            assert_eq!(
                [
                    got.base_strength,
                    got.gust_frequency,
                    got.gust_intensity,
                    got.variability,
                    got.angle
                ]
                .map(f64::to_bits),
                [
                    want.base_strength,
                    want.gust_frequency,
                    want.gust_intensity,
                    want.variability,
                    want.angle
                ]
                .map(|x| x.expect("setting").to_bits()),
                "{what}: settings"
            );
            assert_eq!(wind.is_windy(), b(g(op, "windy")), "{what}: windy");
            let want: Vec<String> = arr(g(op, "heard")).iter().map(|x| s(x).to_owned()).collect();
            assert_eq!(*heard.borrow(), want, "{what}: listeners");
            heard.borrow_mut().clear();
        }
    }
    assert!(frames > 1000, "{frames} frames");
}

fn view_of(v: &Value) -> Option<Mat4> {
    (!is_null(v)).then(|| Mat4::from_cols_array(&f32s(v).try_into().expect("16 values")))
}

#[test]
#[allow(clippy::too_many_lines)]
fn pixel_particles_match_shag() {
    let doc = doc();
    let mut frames = 0;
    for (c, case) in arr(g(&doc, "particles")).iter().enumerate() {
        let st = g(case, "settings");
        let set = |key: &str, default: f64| st.get(key).map_or(default, f);
        let mut field = match s(g(case, "kind")) {
            "motes" => {
                let d = MoteSettings::default();
                PixelParticles::motes(MoteSettings {
                    count: set("count", d.count),
                    size: set("size", d.size),
                    speck: set("speck", d.speck),
                })
            }
            "embers" => {
                let d = EmberSettings::default();
                let origins: Vec<Vector3> = arr(g(case, "origins")).iter().map(vec3).collect();
                PixelParticles::embers(
                    &origins,
                    EmberSettings {
                        per_origin: set("perOrigin", d.per_origin),
                        rise: set("rise", d.rise),
                        life: set("life", d.life),
                        speck: set("speck", d.speck),
                    },
                )
            }
            kind => {
                let kind = if kind == "rain" {
                    PrecipitationKind::Rain
                } else {
                    PrecipitationKind::Snow
                };
                let d = PrecipitationSettings::for_kind(kind);
                PixelParticles::precipitation(
                    kind,
                    PrecipitationSettings {
                        count: set("count", d.count),
                        size: set("size", d.size),
                        speck: set("speck", d.speck),
                        streak: set("streak", d.streak),
                        sway: set("sway", d.sway),
                        height: set("height", d.height),
                    },
                )
            }
        };
        let what = format!("particles {c}");
        assert_eq!(field.name, s(g(case, "name")), "{what}: name");
        assert_eq!(field.count(), n(g(case, "count")) as usize, "{what}: count");
        match field.mesh() {
            None => assert!(is_null(g(case, "positions")), "{what}: no mesh"),
            Some(mesh) => {
                assert_eq!(
                    f32_bytes(&mesh.positions),
                    bytes(g(case, "positions")),
                    "{what}: positions"
                );
                assert_eq!(f32_bytes(&mesh.uvs), bytes(g(case, "uvs")), "{what}: uvs");
                assert_eq!(f32_bytes(&mesh.specks), bytes(g(case, "specks")), "{what}: specks");
                assert_eq!(mesh.indices, indices(g(case, "indices")), "{what}: indices");
            }
        }
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("{what} op {o}");
            if s(g(op, "op")) == "shape" {
                field.set_precipitation_shape(f(g(op, "streak")), f(g(op, "sway")));
                continue;
            }
            field.intensity = f(g(op, "intensity"));
            field.centre = vec3(g(op, "centre"));
            field.drift = vec3(g(op, "drift"));
            field.color = fs(g(op, "color"));
            field.before_render(f(g(op, "deltaMs")), view_of(g(op, "camera")));
            let visible = g(op, "visible");
            if !is_null(visible) {
                assert_eq!(field.visible(), b(visible), "{what}: visible");
            }
            assert_eq!(field.time().to_bits(), f(g(op, "time")).to_bits(), "{what}: time");
            let u = field.uniforms();
            assert_eq!(
                bits3(u.camera_right),
                bits3(opt_vec3(g(op, "cameraRight"))),
                "{what}: right"
            );
            assert_eq!(bits3(u.camera_up), bits3(opt_vec3(g(op, "cameraUp"))), "{what}: up");
            assert_eq!(
                bits1(u.time),
                bits1(opt_f(g(op, "timeUniform"))),
                "{what}: time uniform"
            );
            assert_eq!(bits(u.kind), bits(opt::<4>(g(op, "kind"))), "{what}: kind");
            assert_eq!(bits(u.box_), bits(opt::<4>(g(op, "box"))), "{what}: box");
            assert_eq!(bits3(u.drift), bits3(opt_vec3(g(op, "driftUniform"))), "{what}: drift");
            assert_eq!(bits(u.shape), bits(opt::<4>(g(op, "shape"))), "{what}: shape");
            assert_eq!(bits(u.color), bits(opt::<3>(g(op, "colorUniform"))), "{what}: colour");
            assert_eq!(bits(u.hot_color), bits(opt::<3>(g(op, "hotColor"))), "{what}: hot");
            assert_eq!(
                bits1(u.intensity),
                bits1(opt_f(g(op, "intensityUniform"))),
                "{what}: intensity"
            );
            frames += 1;
        }
    }
    assert!(frames > 400, "{frames} frames");
}

fn targets(kinds: &[Value], ids: &[Value]) -> Vec<PluginTarget> {
    ids.iter()
        .map(|id| {
            let id = n(id) as u64;
            let class = match s(&kinds[id as usize]) {
                "standard" => Some(MaterialClass::Standard),
                "pbr" => Some(MaterialClass::Pbr),
                "other" => Some(MaterialClass::Other),
                _ => None,
            };
            PluginTarget {
                material: class.map(|class| (id, class)),
            }
        })
        .collect()
}

#[test]
fn flutter_and_snow_match_shag() {
    let doc = doc();
    let mut binds = 0;
    for (c, case) in arr(g(&doc, "flutter")).iter().enumerate() {
        let kinds = arr(g(case, "kinds"));
        let mut flutter = Flutter::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("flutter {c} op {o}");
            if s(g(op, "op")) == "attach" {
                let took = flutter.attach(&targets(kinds, arr(g(op, "meshes"))));
                assert_eq!(took, n(g(op, "took")) as usize, "{what}: took");
                assert_eq!(flutter.count(), n(g(op, "count")) as usize, "{what}: count");
                continue;
            }
            let [time, amplitude, wind, calm, wind_x, wind_z, fps] = fs(g(op, "settings"));
            flutter.settings.time = time;
            flutter.settings.amplitude = amplitude;
            flutter.settings.wind = wind;
            flutter.settings.calm = calm;
            flutter.settings.wind_x = wind_x;
            flutter.settings.wind_z = wind_z;
            flutter.settings.fps = fps;
            let got = (flutter.count() > 0).then(|| flutter.params());
            assert_eq!(bits(got), bits(opt::<4>(g(op, "params"))), "{what}: params");
            binds += 1;
        }
    }
    for (c, case) in arr(g(&doc, "snow")).iter().enumerate() {
        let kinds = arr(g(case, "kinds"));
        let mut snow = SnowCover::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("snow {c} op {o}");
            if s(g(op, "op")) == "attach" {
                let skipped: Vec<u64> = arr(g(op, "skipped")).iter().map(|x| n(x) as u64).collect();
                let took = snow.attach(&targets(kinds, arr(g(op, "materials"))), |id| skipped.contains(&id));
                assert_eq!(took, n(g(op, "took")) as usize, "{what}: took");
                assert_eq!(snow.count(), n(g(op, "count")) as usize, "{what}: count");
                continue;
            }
            let [amount, r, gr, bl, texel, flat, detail] = fs(g(op, "settings"));
            snow.settings.amount = amount;
            snow.settings.tint = [r, gr, bl];
            snow.settings.texel = texel;
            snow.settings.flat = flat;
            snow.settings.detail = detail;
            let got = (snow.count() > 0).then(|| snow.uniforms());
            assert_eq!(
                bits(got.map(|u| u.0)),
                bits(opt::<4>(g(op, "params"))),
                "{what}: params"
            );
            assert_eq!(bits(got.map(|u| u.1)), bits(opt::<4>(g(op, "tint"))), "{what}: tint");
            binds += 1;
        }
    }
    assert!(binds > 300, "{binds} binds");
}

#[test]
fn stylized_water_matches_shag() {
    let doc = doc();
    let mut shores = 0;
    let mut frames = 0;
    for (c, case) in arr(g(&doc, "water")).iter().enumerate() {
        let mut water = StylizedWater::new();
        for (o, op) in arr(g(case, "ops")).iter().enumerate() {
            let what = format!("water {c} op {o}");
            match s(g(op, "op")) {
                "apply" => {
                    let meshes: Vec<WaterMesh> = arr(g(op, "meshes"))
                        .iter()
                        .map(|m| WaterMesh {
                            id: n(g(m, "id")) as u64,
                            positions: f32s(g(m, "positions")),
                            indices: indices(g(m, "indices")),
                            world: f32s(g(m, "world")).try_into().expect("16 values"),
                        })
                        .collect();
                    let took = water.apply(&meshes);
                    assert_eq!(took, n(g(op, "took")) as usize, "{what}: took");
                    let shore = g(op, "shore");
                    if !is_null(shore) {
                        let got = water.shore().expect("shore");
                        assert_eq!(got.width, n(g(shore, "width")) as u32, "{what}: width");
                        assert_eq!(got.height, n(g(shore, "height")) as u32, "{what}: height");
                        assert_eq!(got.bytes, bytes(g(shore, "bytes")), "{what}: shore");
                        shores += 1;
                    }
                    assert_eq!(
                        bits(water.shore().map(|s| s.rect)),
                        bits(opt::<4>(g(op, "shoreRect"))),
                        "{what}: shore rect"
                    );
                }
                "restore" => {
                    water.restore();
                }
                "sun" => water.set_sun(vec3(g(op, "direction"))),
                _ => {
                    let st = g(op, "settings");
                    water.settings.shallow_color = fs(g(st, "shallow"));
                    water.settings.deep_color = fs(g(st, "deep"));
                    water.settings.foam_color = fs(g(st, "foam"));
                    let [brightness, foam, glints, pixel] = fs(g(st, "look"));
                    water.settings.brightness = brightness;
                    water.settings.foam = foam;
                    water.settings.glints = glints;
                    water.settings.pixel = pixel;
                    let [flow_x, flow_z] = fs(g(st, "flow"));
                    water.settings.flow_x = flow_x;
                    water.settings.flow_z = flow_z;
                    water.before_render(f(g(op, "deltaMs")), opt_vec3(g(op, "eye")));
                    assert_eq!(water.count(), n(g(op, "count")) as usize, "{what}: count");
                    assert_eq!(water.time().to_bits(), f(g(op, "time")).to_bits(), "{what}: time");
                    let u = water.uniforms();
                    assert_eq!(
                        bits1(u.time),
                        bits1(opt_f(g(op, "timeUniform"))),
                        "{what}: time uniform"
                    );
                    assert_eq!(
                        bits(u.shallow_color),
                        bits(opt::<3>(g(op, "shallowColor"))),
                        "{what}: shallow"
                    );
                    assert_eq!(bits(u.deep_color), bits(opt::<3>(g(op, "deepColor"))), "{what}: deep");
                    assert_eq!(bits(u.foam_color), bits(opt::<3>(g(op, "foamColor"))), "{what}: foam");
                    assert_eq!(bits3(u.to_sun), bits3(opt_vec3(g(op, "toSun"))), "{what}: to sun");
                    assert_eq!(bits(u.look), bits(opt::<4>(g(op, "look"))), "{what}: look");
                    assert_eq!(bits(u.flow), bits(opt::<2>(g(op, "flow"))), "{what}: flow");
                    assert_eq!(bits3(u.eye), bits3(opt_vec3(g(op, "eyeUniform"))), "{what}: eye");
                    frames += 1;
                }
            }
        }
    }
    assert!(shores > 10 && frames > 100, "{shores} shores, {frames} frames");
}
