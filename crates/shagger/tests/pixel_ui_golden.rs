//! SHAG's pixel UI pieces, part 1, against golden vectors from the
//! TypeScript (`tools/golden/pixel_ui.mjs`, run on jsdom with a recording
//! canvas): `PixelFont`, `FogOfWar`, `PixelBeams`, `PixelSnow`,
//! `ParallaxBackdrop` (layouts, and every canvas call each frame),
//! `Cutscene` (its state and draw calls frame by frame) and `PixelSwitch`
//! (its state), bit for bit.

use std::cell::RefCell;
use std::rc::Rc;

use serde_json::Value;
use shagger::effects::pixel_beams::{PixelBeam, RgbaBuffer, beam_angle, draw_pixel_beams};
use shagger::effects::pixel_snow::{PixelFlake, draw_pixel_snow};
use shagger::ui::canvas2d::{RgbaImage, fnv1a};
use shagger::ui::cutscene::{Cutscene, CutsceneOptions};
use shagger::ui::fog_of_war::FogOfWar;
use shagger::ui::parallax_backdrop::{
    BackdropLayer, BackdropLayout, BackdropManifest, BackdropView, ParallaxBackdrop, ParallaxBackdropOptions,
};
use shagger::ui::pixel_font::{pixel_text_width, plot_pixel_text};
use shagger::ui::pixel_switch::PixelSwitch;
use shagger_shared::js::js_number_to_string;

fn doc() -> Value {
    serde_json::from_str(include_str!("golden/pixel_ui.json")).expect("golden json")
}

fn f(v: &Value) -> f64 {
    let text = v.as_str().expect("hex string");
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn hex(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    format!("{:016x}", x.to_bits())
}

fn arr(v: &Value) -> &Vec<Value> {
    v.as_array().expect("array")
}

fn calls(v: &Value) -> Vec<Vec<String>> {
    arr(v)
        .iter()
        .map(|c| arr(c).iter().map(|s| s.as_str().expect("string").to_string()).collect())
        .collect()
}

#[test]
fn pixel_font() {
    let d = doc();
    for case in arr(&d["pixelFont"]) {
        let text = case["text"].as_str().unwrap();
        let (scale, x, y) = (f(&case["scale"]), f(&case["x"]), f(&case["y"]));
        assert_eq!(
            hex(pixel_text_width(text, scale)),
            case["width"].as_str().unwrap(),
            "{text:?}"
        );
        let mut points = Vec::new();
        plot_pixel_text(text, x, y, |px, py| points.extend([hex(px), hex(py)]), scale);
        let want: Vec<String> = arr(&case["points"])
            .iter()
            .map(|p| p.as_str().unwrap().into())
            .collect();
        assert_eq!(points, want, "{text:?} at {scale}");
    }
}

#[test]
fn fog_of_war() {
    let d = doc();
    for case in arr(&d["fog"]) {
        let cols = case["cols"].as_u64().unwrap() as usize;
        let rows = case["rows"].as_u64().unwrap() as usize;
        let mut fog = FogOfWar::new(cols, rows);
        for (i, op) in arr(&case["ops"]).iter().enumerate() {
            let a: Vec<f64> = op
                .get("args")
                .map(|a| arr(a).iter().map(f).collect())
                .unwrap_or_default();
            let at = format!("{cols}x{rows} op {i} {}", op["kind"]);
            match op["kind"].as_str().unwrap() {
                "reveal" => assert_eq!(
                    fog.reveal(a[0], a[1], a[2]) as u64,
                    op["result"].as_u64().unwrap(),
                    "{at}"
                ),
                "rect" => assert_eq!(
                    fog.reveal_rect(a[0], a[1], a[2], a[3]) as u64,
                    op["result"].as_u64().unwrap(),
                    "{at}"
                ),
                "seen" => assert_eq!(fog.seen(a[0], a[1]), op["result"].as_bool().unwrap(), "{at}"),
                "serialize" => assert_eq!(fog.serialize(), op["result"].as_str().unwrap(), "{at}"),
                "deserialize" => assert_eq!(
                    fog.deserialize(op["text"].as_str().unwrap()),
                    op["result"].as_bool().unwrap(),
                    "{at} {}",
                    op["text"]
                ),
                "all" => fog.reveal_all(),
                "clear" => fog.clear(),
                k => panic!("{k}"),
            }
            assert_eq!(fog.revision, op["revision"].as_u64().unwrap(), "{at}");
            let cells: String = fog.cells.iter().map(|c| char::from(b'0' + c)).collect();
            assert_eq!(cells, op["cells"].as_str().unwrap(), "{at}");
        }
    }
}

fn color(v: &Value) -> [f64; 3] {
    let a = arr(v);
    std::array::from_fn(|i| a[i].as_f64().unwrap())
}

fn beam(v: &Value) -> PixelBeam {
    PixelBeam {
        x: f(&v["x"]),
        y: f(&v["y"]),
        angle: f(&v["angle"]),
        swing: f(&v["swing"]),
        period: f(&v["period"]),
        phase: f(&v["phase"]),
        width: f(&v["width"]),
        reach: f(&v["reach"]),
        color: color(&v["color"]),
        strength: f(&v["strength"]),
    }
}

fn flake(v: &Value) -> PixelFlake {
    PixelFlake {
        x: f(&v["x"]),
        y: f(&v["y"]),
        speed: f(&v["speed"]),
        sway: f(&v["sway"]),
        period: f(&v["period"]),
        phase: f(&v["phase"]),
        size: f(&v["size"]),
        color: color(&v["color"]),
    }
}

#[test]
fn pixel_beams_and_snow() {
    let d = doc();
    for (k, case) in arr(&d["beams"]).iter().enumerate() {
        let width = case["width"].as_u64().unwrap() as u32;
        let height = case["height"].as_u64().unwrap() as u32;
        let beams: Vec<PixelBeam> = arr(&case["beams"]).iter().map(beam).collect();
        let flakes: Vec<PixelFlake> = arr(&case["flakes"]).iter().map(flake).collect();
        let mut buffer = RgbaBuffer::new(width, height);
        for frame in arr(&case["frames"]) {
            let time = f(&frame["time"]);
            let angles: Vec<String> = beams.iter().map(|b| hex(beam_angle(b, time))).collect();
            let want: Vec<String> = arr(&frame["angles"])
                .iter()
                .map(|a| a.as_str().unwrap().into())
                .collect();
            assert_eq!(angles, want, "case {k}");
            draw_pixel_beams(&mut buffer, &beams, time, frame["clear"].as_bool().unwrap());
            assert_eq!(
                format!("{:08x}", fnv1a(&buffer.data)),
                frame["beams"].as_str().unwrap(),
                "case {k}"
            );
            draw_pixel_snow(&mut buffer, &flakes, time, frame["snowClear"].as_bool().unwrap());
            assert_eq!(
                format!("{:08x}", fnv1a(&buffer.data)),
                frame["snow"].as_str().unwrap(),
                "case {k}"
            );
        }
    }
}

fn layout_matches(got: &BackdropLayout, want: &Value) -> bool {
    hex(got.scale) == want["scale"].as_str().unwrap()
        && hex(got.left) == want["left"].as_str().unwrap()
        && hex(got.top) == want["top"].as_str().unwrap()
        && match (&got.overlay, want.get("overlay")) {
            (Some(o), Some(w)) => layout_matches(o, w),
            (None, None) => true,
            _ => false,
        }
}

#[test]
fn parallax_backdrop() {
    let d = doc();
    for (k, case) in arr(&d["backdrops"]).iter().enumerate() {
        let m = &case["manifest"];
        let view = BackdropView {
            width: m["view"]["width"].as_u64().unwrap() as u32,
            height: m["view"]["height"].as_u64().unwrap() as u32,
            pad: m["view"]["pad"].as_u64().unwrap() as u32,
        };
        let manifest = BackdropManifest {
            view,
            layers: arr(&m["layers"])
                .iter()
                .map(|l| BackdropLayer {
                    name: l["name"].as_str().unwrap().into(),
                    file: l["file"].as_str().unwrap().into(),
                    depth: f(&l["depth"]),
                    animated: l.get("animated").and_then(Value::as_str).map(Into::into),
                })
                .collect(),
            beams: m.get("beams").map(|b| arr(b).iter().map(beam).collect()),
            snow: m.get("snow").map(|s| arr(s).iter().map(flake).collect()),
            logo: m.get("logo").and_then(Value::as_str).map(Into::into),
        };
        let size = |v: &Value| {
            let a = arr(v);
            (a[0].as_u64().unwrap() as u32, a[1].as_u64().unwrap() as u32)
        };
        let images = arr(&case["images"])
            .iter()
            .map(|i| {
                let (w, h) = size(i);
                RgbaImage::from_rgba(w, h, &[])
            })
            .collect();
        let logo = case.get("logo").filter(|l| !l.is_null()).map(|l| {
            let (w, h) = size(l);
            RgbaImage::from_rgba(w, h, &[])
        });
        let o = &case["options"];
        let layouts = Rc::new(RefCell::new(Vec::<BackdropLayout>::new()));
        let sink = layouts.clone();
        let options = ParallaxBackdropOptions {
            reach: o.get("reach").map(f),
            sway: o.get("sway").and_then(Value::as_bool),
            keep_visible: o.get("keepVisible").map(f),
            fit_overlay: o.get("fitOverlay").and_then(Value::as_bool).unwrap_or(false),
            on_layout: Some(Box::new(move |l| sink.borrow_mut().push(l.clone()))),
        };
        let parent = {
            let a = arr(&case["parent"]);
            [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]
        };
        let mut backdrop = ParallaxBackdrop::new(
            manifest,
            images,
            logo,
            options,
            parent,
            case["reducedMotion"].as_bool().unwrap(),
            f(&case["start"]),
        );
        let check_layouts = |want: &Value, at: &str| {
            let got = std::mem::take(&mut *layouts.borrow_mut());
            let want = arr(want);
            assert_eq!(got.len(), want.len(), "{at}");
            for (g, w) in got.iter().zip(want) {
                assert!(layout_matches(g, w), "{at}: {g:?} vs {w}");
            }
        };
        check_layouts(&case["initialLayout"], &format!("backdrop {k} new"));
        backdrop.canvas_mut().record(true);
        backdrop.play();
        for (i, step) in arr(&case["steps"]).iter().enumerate() {
            let at = format!("backdrop {k} step {i} {}", step["kind"]);
            match step["kind"].as_str().unwrap() {
                "pointer" => {
                    let rect = arr(&step["rect"]);
                    backdrop.on_pointer(f(&step["clientX"]), f(&rect[0]), f(&rect[1]));
                }
                "leave" => backdrop.on_leave(),
                "resize" => {
                    let s = arr(&step["size"]);
                    backdrop.layout([s[0].as_f64().unwrap(), s[1].as_f64().unwrap()]);
                }
                _ => {
                    backdrop.frame(f(&step["now"]));
                    assert_eq!(
                        format!("{:08x}", fnv1a(&backdrop.live_data().data)),
                        step["live"].as_str().unwrap(),
                        "{at}"
                    );
                }
            }
            assert_eq!(backdrop.canvas_mut().take_calls(), calls(&step["calls"]), "{at}");
            check_layouts(&step["layout"], &at);
        }
    }
}

#[test]
fn cutscene() {
    let d = doc();
    for (k, case) in arr(&d["cutscenes"]).iter().enumerate() {
        let o = &case["options"];
        let base = CutsceneOptions::default();
        let options = CutsceneOptions {
            width: o.get("width").map_or(base.width, |v| f(v) as u32),
            height: o.get("height").map_or(base.height, |v| f(v) as u32),
            seconds: o.get("seconds").map_or(base.seconds, f),
            fade: o.get("fade").map_or(base.fade, f),
            bars: o.get("bars").map_or(base.bars, f),
            hold: o.get("hold").and_then(Value::as_bool).unwrap_or(false),
            lead: o.get("lead").map_or(base.lead, f),
        };
        let draws = Rc::new(RefCell::new(Vec::<Vec<String>>::new()));
        let sink = draws.clone();
        let mut scene = Cutscene::new(
            Box::new(move |_ctx, w, h, t, s| sink.borrow_mut().push(vec![hex(w), hex(h), hex(t), hex(s)])),
            options,
        );
        let mut resolved = false;
        for (i, tick) in arr(&case["ticks"]).iter().enumerate() {
            let now = f(&tick["now"]);
            let at = format!("cutscene {k} tick {i} {}", tick["op"]);
            match tick["op"].as_str().unwrap() {
                "play" => scene.play(now),
                "release" => scene.release(now, f(&tick["seconds"])),
                _ => {
                    draws.borrow_mut().clear();
                    resolved |= scene.frame(now);
                    let want = &tick["draw"];
                    let got = draws.borrow().first().cloned();
                    match got {
                        Some(g) => {
                            let w: Vec<String> = arr(want).iter().map(|x| x.as_str().unwrap().into()).collect();
                            assert_eq!(g, w, "{at}");
                        }
                        None => assert!(want.is_null(), "{at}"),
                    }
                    assert_eq!(resolved, tick["resolved"].as_bool().unwrap(), "{at}");
                }
            }
            assert_eq!(if scene.shown { "block" } else { "none" }, tick["display"], "{at}");
            assert_eq!(
                if scene.background_black { "#000" } else { "transparent" },
                tick["background"],
                "{at}"
            );
            assert_eq!(
                if scene.canvas_hidden { "hidden" } else { "" },
                tick["visibility"],
                "{at}"
            );
            assert_eq!(
                if scene.canvas_removed { "none" } else { "" },
                tick["canvasDisplay"],
                "{at}"
            );
            assert_eq!(js_number_to_string(scene.veil_opacity), tick["opacity"], "{at}");
        }
    }
}

#[test]
fn pixel_switch() {
    let d = doc();
    for case in arr(&d["switches"]) {
        let word = case["word"].as_str().unwrap();
        let tip = case["tip"].as_str().unwrap();
        let mut sw = PixelSwitch::new(word, case["on"].as_bool().unwrap(), tip);
        assert_eq!(sw.tip, case["title"].as_str().unwrap());
        assert_eq!(sw.word, case["label"].as_str().unwrap());
        let changes = Rc::new(RefCell::new(Vec::<bool>::new()));
        let sink = changes.clone();
        sw.on_change = Some(Box::new(move |v| sink.borrow_mut().push(v)));
        for op in arr(&case["ops"]) {
            match op["op"].as_str().unwrap() {
                "click" => sw.click(),
                "set" => sw.set(op["value"].as_bool().unwrap()),
                _ => {}
            }
            assert_eq!(sw.aria_checked(), op["aria"].as_str().unwrap());
            assert_eq!(sw.on(), op["on"].as_bool().unwrap());
            if let Some(want) = op.get("changes") {
                let want: Vec<bool> = arr(want).iter().map(|v| v.as_bool().unwrap()).collect();
                assert_eq!(std::mem::take(&mut *changes.borrow_mut()), want);
            }
        }
    }
}
