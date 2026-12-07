//! SHAG's pixel UI pieces, part 2, against golden vectors from the
//! TypeScript (`tools/golden/ui_cards.mjs`, run on jsdom with a recording
//! canvas): `CursorSet` (every cursor's drawing at several sizes and
//! scales, call for call, and its hotspot), `GuideLayer` (fades, holds,
//! pointer places, the line, the card's contents and the pointer's
//! drawing) and `SpeechBubbles` (each bubble's drawing and its place,
//! display and opacity frame by frame through a Babylon camera), bit for
//! bit.

use std::cell::RefCell;
use std::rc::Rc;

use serde_json::Value;
use shagger::babylon::maths::math_vector::Vector3;
use shagger::ui::canvas2d::{FontSpec, TextMeasure};
use shagger::ui::cursor_set::{CURSOR_NAMES, CursorPalette, CursorSet, CursorSetOptions, CursorShadow};
use shagger::ui::guide_card::{CardIcon, Guide, GuideLayer, GuideLayerOptions, GuideMouse, GuideTarget};
use shagger::ui::speech_bubbles::{BubbleView, SayOptions, SpeechBubbleStyle, SpeechBubbles};
use shagger_shared::js::js_number_to_string;

fn doc() -> Value {
    serde_json::from_str(include_str!("golden/ui_cards.json")).expect("golden json")
}

fn f(v: &Value) -> f64 {
    let text = v.as_str().expect("hex string");
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn hex(x: f64) -> String {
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

/// The recording canvas's text widths (canvas_recorder.mjs).
fn measure() -> TextMeasure {
    Rc::new(|text: &str, spec: &FontSpec| text.encode_utf16().count() as f64 * spec.size * 0.55)
}

fn palette(i: usize) -> CursorPalette {
    let p = |a: &str, b: &str| if i == 0 { a.to_string() } else { b.to_string() };
    CursorPalette {
        ink: p("#1a1410", "#000"),
        fill: p("#d8c8a8", "rgb(200, 200, 200)"),
        fill_hi: p("#f4ead5", "#fff"),
        fill_lo: p("#a08868", "#888"),
        shadow: p("rgba(0, 0, 0, 0.5)", "rgba(10, 20, 30, 0.35)"),
        danger: p("#c03030", "#f00"),
        danger_hi: p("#ff6060", "#f88"),
        info: p("#3070c0", "#00f"),
        info_hi: p("#70b0ff", "#88f"),
        friend: p("#30a060", "#0f0"),
        friend_hi: p("#70e0a0", "#8f8"),
    }
}

#[test]
fn cursor_set() {
    let d = doc();
    for case in arr(&d["cursors"]) {
        let o = &case["options"];
        let mut options = CursorSetOptions::default();
        if let Some(size) = o.get("size").and_then(Value::as_f64) {
            options.size = size;
        }
        if let Some(s) = o.get("shadow") {
            options.shadow = CursorShadow {
                x: s["x"].as_f64().unwrap(),
                y: s["y"].as_f64().unwrap(),
                blur: s["blur"].as_f64().unwrap(),
            };
        }
        let mut set = CursorSet::new(palette(case["palette"].as_u64().unwrap() as usize), options);
        set.record = true;
        for (name, c) in CURSOR_NAMES.iter().zip(arr(&case["cursors"])) {
            assert_eq!(name.name(), c["name"].as_str().unwrap());
            for r in arr(&c["renders"]) {
                let (mut canvas, mut layer) = set.render_layers(*name, f(&r["scale"]));
                let at = format!("{} at {} size {}", name.name(), f(&r["scale"]), options.size);
                assert_eq!(u64::from(canvas.width()), r["size"].as_u64().unwrap(), "{at}");
                assert_eq!(layer.take_calls(), calls(&r["layer"]), "{at} layer");
                assert_eq!(canvas.take_calls(), calls(&r["canvas"]), "{at}");
            }
            let css = set.css(*name);
            let hot = arr(&c["hotspot"]);
            assert_eq!(css.hotspot, [hot[0].as_f64().unwrap(), hot[1].as_f64().unwrap()]);
            assert_eq!(css.fallback, c["fallback"].as_str().unwrap());
        }
    }
}

fn guide(v: &Value) -> Guide {
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(String::from);
    Guide {
        id: s("id").unwrap(),
        text: s("text").unwrap(),
        sub: s("sub"),
        keys: v
            .get("keys")
            .map(|k| arr(k).iter().map(|x| x.as_str().unwrap().to_string()).collect())
            .unwrap_or_default(),
        mouse: s("mouse").map(|m| {
            if m == "right" {
                GuideMouse::Right
            } else {
                GuideMouse::Left
            }
        }),
        touch_text: s("touchText"),
        no_pointer: v.get("noPointer").and_then(Value::as_bool).unwrap_or(false),
    }
}

fn raw(v: Option<String>) -> String {
    v.unwrap_or_default()
}

#[test]
#[allow(clippy::too_many_lines)]
fn guide_layer() {
    let d = doc();
    let guides: Vec<Guide> = arr(&d["guideList"]).iter().map(guide).collect();
    for (k, case) in arr(&d["guides"]).iter().enumerate() {
        let o = &case["options"];
        let mut layer = GuideLayer::new(GuideLayerOptions {
            bottom: o.get("bottom").and_then(Value::as_f64),
            touch: o.get("touch").and_then(Value::as_bool),
            fade: o.get("fade").map(f),
        });
        layer.record = true;
        layer.pointer_canvas().record(true);
        let dismissed = Rc::new(RefCell::new(Vec::<String>::new()));
        let sink = dismissed.clone();
        layer.on_dismiss = Some(Box::new(move |id| sink.borrow_mut().push(id.to_string())));
        let view = {
            let v = arr(&case["view"]);
            [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]
        };
        let card = {
            let c = arr(&case["card"]);
            [f(&c[0]), f(&c[1])]
        };
        for (i, op) in arr(&case["ops"]).iter().enumerate() {
            let at = format!("guide {k} op {i} {}", op["op"]);
            match op["op"].as_str().unwrap() {
                "show" => {
                    let g = guides[op["guide"].as_u64().unwrap() as usize].clone();
                    let hold = match &op["hold"] {
                        Value::Null => None,
                        Value::String(s) if s == "default" => Some(8.0),
                        v => Some(f(v)),
                    };
                    layer.show(g, hold);
                    let want = &op["card"];
                    let c = layer.card_mut();
                    let icons = arr(&want["icon"]);
                    assert_eq!(c.icon.len(), icons.len(), "{at}");
                    for (got, w) in c.icon.iter_mut().zip(icons) {
                        let w = arr(w);
                        match got {
                            CardIcon::Glyph(canvas) => {
                                assert_eq!(w[0], "glyph", "{at}");
                                assert_eq!(canvas.take_calls(), calls(&w[1]), "{at} glyph");
                            }
                            CardIcon::Or => assert_eq!(w[0], "or", "{at}"),
                            CardIcon::Key(key) => {
                                assert_eq!(w[0], "key", "{at}");
                                assert_eq!(key, w[1].as_str().unwrap(), "{at}");
                            }
                        }
                    }
                    assert_eq!(c.text, want["text"].as_str().unwrap(), "{at}");
                    assert_eq!(c.sub.as_deref(), want["sub"].as_str(), "{at}");
                }
                "hide" => layer.hide(),
                "clear" => layer.clear(),
                "dismiss" => layer.dismiss(),
                "bottom" => layer.set_bottom(f(&op["px"])),
                _ => {
                    let target = op.get("target").map(|t| {
                        let t = arr(t);
                        match t[0].as_str().unwrap() {
                            "point" => GuideTarget::Point {
                                x: f(&t[1]),
                                y: f(&t[2]),
                            },
                            "element" => GuideTarget::Element {
                                left: f(&t[1]),
                                top: f(&t[2]),
                                width: f(&t[3]),
                                height: f(&t[4]),
                            },
                            _ => GuideTarget::Edge {
                                dx: f(&t[1]),
                                dy: f(&t[2]),
                            },
                        }
                    });
                    layer.update(f(&op["dt"]), target, view, card);
                }
            }
            assert_eq!(layer.hidden, op["hidden"].as_bool().unwrap(), "{at}");
            assert_eq!(raw(layer.opacity.map(js_number_to_string)), op["opacity"], "{at}");
            assert_eq!(raw(layer.card_bottom_css()), op["bottom"], "{at}");
            let display = |v: Option<bool>| match v {
                Some(true) => "block",
                Some(false) => "none",
                None => "",
            };
            assert_eq!(display(layer.pointer_display), op["pointerDisplay"], "{at}");
            assert_eq!(raw(layer.pointer_transform_css()), op["transform"], "{at}");
            assert_eq!(display(layer.line_display), op["svgDisplay"], "{at}");
            let line: Vec<Value> = match layer.line_ends {
                Some(e) => e.iter().map(|v| Value::from(js_number_to_string(*v))).collect(),
                None => vec![Value::Null; 4],
            };
            assert_eq!(&line, arr(&op["line"]), "{at}");
            assert_eq!(layer.shown_id(), op["shownId"].as_str(), "{at}");
            assert_eq!(layer.visible(), op["visible"].as_bool().unwrap(), "{at}");
            assert_eq!(
                layer.pointer_canvas().take_calls(),
                calls(&op["pointer"]),
                "{at} pointer"
            );
            let want: Vec<String> = arr(&op["dismissed"])
                .iter()
                .map(|v| v.as_str().unwrap().into())
                .collect();
            assert_eq!(std::mem::take(&mut *dismissed.borrow_mut()), want, "{at}");
        }
    }
}

/// Each bubble's anchor point, by id.
type Anchors = Vec<(String, Option<Vector3>)>;

#[test]
#[allow(clippy::too_many_lines)]
fn speech_bubbles() {
    let d = doc();
    for (k, case) in arr(&d["bubbles"]).iter().enumerate() {
        let s = &case["style"];
        let mut style = SpeechBubbleStyle::default();
        let num = |key: &str, into: &mut f64| {
            if let Some(v) = s.get(key) {
                *into = f(v);
            }
        };
        num("fontSize", &mut style.font_size);
        num("scale", &mut style.scale);
        num("maxWidth", &mut style.max_width);
        num("padding", &mut style.padding);
        num("textDetail", &mut style.text_detail);
        num("insetTop", &mut style.inset_top);
        num("insetBottom", &mut style.inset_bottom);
        if let Some(ink) = s.get("ink").and_then(Value::as_str) {
            style.ink = ink.into();
        }
        if let Some(font) = s.get("font").and_then(Value::as_str) {
            style.font = font.into();
        }
        let mut bubbles = SpeechBubbles::new(style);
        bubbles.measure = Some(measure());
        bubbles.record = true;
        let anchors: Rc<RefCell<Anchors>> = Rc::new(RefCell::new(Vec::new()));
        for (i, op) in arr(&case["ops"]).iter().enumerate() {
            let at = format!("bubbles {k} op {i} {}", op["op"]);
            match op["op"].as_str().unwrap() {
                "say" => {
                    let id = op["id"].as_str().unwrap().to_string();
                    let o = &op["options"];
                    {
                        let mut a = anchors.borrow_mut();
                        match a.iter_mut().find(|(k, _)| *k == id) {
                            Some(slot) => slot.1 = None,
                            None => a.push((id.clone(), None)),
                        }
                    }
                    let (table, key) = (anchors.clone(), id.clone());
                    bubbles.say(
                        &id,
                        Box::new(move || table.borrow().iter().find(|(k, _)| *k == key).and_then(|(_, v)| *v)),
                        op["text"].as_str().unwrap(),
                        SayOptions {
                            seconds: o.get("seconds").map(f),
                            fade: o.get("fade").map(f),
                        },
                    );
                    let b = bubbles.bubble_mut(&id).unwrap();
                    let size: Vec<String> = [b.width, b.height, b.tail_x].iter().map(|v| hex(*v)).collect();
                    let want: Vec<String> = arr(&op["size"]).iter().map(|v| v.as_str().unwrap().into()).collect();
                    assert_eq!(size, want, "{at}");
                    let canvases = arr(&op["canvases"]);
                    assert_eq!(b.canvas.take_calls(), calls(&canvases[0]), "{at} bubble");
                    for (j, log) in bubbles.draw_logs.iter().enumerate() {
                        assert_eq!(*log, calls(&canvases[j + 1]), "{at} canvas {}", j + 1);
                    }
                }
                "silence" => bubbles.silence(op["id"].as_str().unwrap()),
                _ => {
                    for a in arr(&op["anchors"]) {
                        let a = arr(a);
                        let id = a[0].as_str().unwrap();
                        let v = (!a[1].is_null()).then(|| {
                            let p = arr(&a[1]);
                            Vector3::new(f(&p[0]), f(&p[1]), f(&p[2]))
                        });
                        let mut table = anchors.borrow_mut();
                        if let Some(slot) = table.iter_mut().find(|(k, _)| k == id) {
                            slot.1 = v;
                        }
                    }
                    let v = &op["view"];
                    let four = |x: &Value| -> [f64; 4] {
                        let x = arr(x);
                        [f(&x[0]), f(&x[1]), f(&x[2]), f(&x[3])]
                    };
                    let m = arr(&v["transform"]);
                    let render = arr(&v["render"]);
                    let view = BubbleView {
                        rect: four(&v["rect"]),
                        render: [render[0].as_f64().unwrap(), render[1].as_f64().unwrap()],
                        transform: std::array::from_fn(|i| f(&m[i]) as f32),
                        viewport: four(&v["viewport"]),
                        half_z: v["halfZ"].as_bool().unwrap(),
                    };
                    bubbles.update(f(&op["dt"]), &view);
                    let got: Vec<Value> = bubbles
                        .bubbles()
                        .map(|(id, b)| {
                            let display = match b.display {
                                Some(true) => "block",
                                Some(false) => "none",
                                None => "",
                            };
                            let transform = match (b.left, b.top) {
                                (Some(l), Some(t)) => {
                                    format!("translate({}px, {}px)", js_number_to_string(l), js_number_to_string(t))
                                }
                                _ => String::new(),
                            };
                            serde_json::json!([id, display, transform, js_number_to_string(b.opacity), hex(b.age)])
                        })
                        .collect();
                    assert_eq!(&got, arr(&op["bubbles"]), "{at}");
                }
            }
            assert_eq!(bubbles.count() as u64, op["count"].as_u64().unwrap(), "{at}");
        }
    }
}
