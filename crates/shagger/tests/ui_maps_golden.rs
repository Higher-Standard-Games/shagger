//! SHAG's pixel UI pieces, part 3, against golden vectors from the
//! TypeScript (`tools/golden/ui_maps.mjs`, run on jsdom with a recording
//! canvas): `Minimap` (frame by frame, with the fog, markers, the goal and
//! north up changing, and the frames it skips) and `MapOverlay` (both
//! themes: every canvas's calls per step, the zoom, the centre, drags,
//! keys, the wheel, the list and its picks), call for call and bit for bit.

use std::cell::RefCell;
use std::rc::Rc;

use serde_json::Value;
use shagger::ui::canvas2d::{FontSpec, RgbaImage, TextMeasure};
use shagger::ui::fog_of_war::FogOfWar;
use shagger::ui::map_overlay::{
    MapLabel, MapLabelStyle, MapListItem, MapMarker, MapMarkerIcon, MapMissionMark, MapOverlay, MapOverlayOptions,
    MapPlayer, MapTheme, MapZoom,
};
use shagger::ui::minimap::{Minimap, MinimapColors, MinimapOptions, MinimapPointer, MinimapView};

fn doc() -> Value {
    serde_json::from_str(include_str!("golden/ui_maps.json")).expect("golden json")
}

fn f(v: &Value) -> f64 {
    let text = v.as_str().expect("hex string");
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn of(v: &Value, key: &str) -> Option<f64> {
    v.get(key).filter(|x| !x.is_null()).map(f)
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

fn text(v: &Value, key: &str) -> String {
    v[key].as_str().expect("string").to_string()
}

fn flag(v: &Value, key: &str) -> bool {
    v.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// The recording canvas's text widths (canvas_recorder.mjs).
fn measure() -> TextMeasure {
    Rc::new(|text: &str, spec: &FontSpec| text.encode_utf16().count() as f64 * spec.size * 0.55)
}

/// The sheet: its size, or none until it loads.
fn sheet(v: &Value) -> (u32, u32, Option<Rc<RgbaImage>>) {
    let s = arr(v);
    let (w, h) = (s[0].as_u64().unwrap() as u32, s[1].as_u64().unwrap() as u32);
    let image = s[2]
        .as_bool()
        .unwrap()
        .then(|| Rc::new(RgbaImage::from_rgba(w, h, &[])));
    (w, h, image)
}

fn fog_step(fog: &mut FogOfWar, step: &Value) {
    let a = arr(step);
    let n = |i: usize| f(&a[i]);
    match a[0].as_str().unwrap() {
        "reveal" => {
            fog.reveal(n(1), n(2), n(3));
        }
        "rect" => {
            fog.reveal_rect(n(1), n(2), n(3), n(4));
        }
        "all" => fog.reveal_all(),
        "clear" => fog.clear(),
        _ => {}
    }
}

fn icon(v: &Value) -> MapMarkerIcon {
    match v.as_str().unwrap() {
        "landmark" => MapMarkerIcon::Landmark,
        "outpost" => MapMarkerIcon::Outpost,
        "exit" => MapMarkerIcon::Exit,
        _ => MapMarkerIcon::Stop,
    }
}

fn markers(v: &Value) -> Vec<MapMarker> {
    arr(v)
        .iter()
        .map(|m| MapMarker {
            name: text(m, "name"),
            x: f(&m["x"]),
            y: f(&m["y"]),
            icon: icon(&m["icon"]),
            known: flag(m, "known"),
        })
        .collect()
}

#[test]
fn minimap() {
    let d = doc();
    let mut frames = 0;
    let mut skipped = 0;
    for (k, case) in arr(&d["minimaps"]).iter().enumerate() {
        let (w, h, image) = sheet(&case["sheet"]);
        let cell_size = case["cellSize"].as_f64().unwrap();
        let colors = if case["colors"].as_u64() == Some(1) {
            MinimapColors {
                ink: "#000".into(),
                rim: "#405060".into(),
                rim_light: "#a0b0c0".into(),
                shade: "20, 30, 40".into(),
                text: "#fff".into(),
                accent: "#f0a020".into(),
                exit: "#20c0f0".into(),
                player: "#ff0000".into(),
                player_blink: "#ffffff".into(),
            }
        } else {
            MinimapColors::default()
        };
        let cs = cell_size as u32;
        let mut fog = FogOfWar::new(w.div_ceil(cs) as usize, h.div_ceil(cs) as usize);
        let mut minimap = Minimap::new(MinimapOptions {
            image,
            cell_size,
            size: case["size"].as_f64(),
            pixel_scale: case["pixelScale"].as_f64(),
            inline: false,
            colors,
        });
        let size = arr(&case["canvasSize"]);
        assert_eq!(
            u64::from(minimap.canvas_mut().width()),
            size[0].as_u64().unwrap(),
            "case {k}"
        );
        minimap.canvas_mut().record(true);
        minimap.fog_canvas_mut().record(true);
        for (s, step) in arr(&case["steps"]).iter().enumerate() {
            let at = format!("minimap {k} step {s} ({})", step["kind"]);
            match step["kind"].as_str().unwrap() {
                "fog" => fog_step(&mut fog, &step["fog"]),
                "markers" => minimap.set_markers(markers(&step["markers"])),
                "pointer" => {
                    minimap.pointer = step["pointer"].as_object().map(|_| {
                        let p = &step["pointer"];
                        MinimapPointer {
                            x: f(&p["x"]),
                            y: f(&p["y"]),
                            color: text(p, "color"),
                            pulse: of(p, "pulse"),
                            radius: of(p, "radius"),
                        }
                    });
                }
                "north" => minimap.north_up = !minimap.north_up,
                _ => {}
            }
            let Some(v) = step.get("view") else { continue };
            let view = MinimapView {
                x: f(&v["x"]),
                y: f(&v["y"]),
                camera: f(&v["camera"]),
                facing: of(v, "facing"),
            };
            minimap.draw(&view, &fog, f(&step["now"]));
            let canvas = calls(&step["canvas"]);
            frames += 1;
            if canvas.is_empty() {
                skipped += 1;
            }
            assert_eq!(minimap.canvas_mut().take_calls(), canvas, "{at}");
            assert_eq!(
                minimap.fog_canvas_mut().take_calls(),
                calls(&step["fogCanvas"]),
                "{at} fog"
            );
        }
    }
    assert!(frames > 100 && skipped > 5, "{frames} frames, {skipped} skipped");
}

fn label_style(v: &Value) -> MapLabelStyle {
    match v.as_str().unwrap() {
        "district" => MapLabelStyle::District,
        "special" => MapLabelStyle::Special,
        "sealed" => MapLabelStyle::Sealed,
        "water" => MapLabelStyle::Water,
        "area" => MapLabelStyle::Area,
        _ => MapLabelStyle::Stamp,
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn map_overlay() {
    let d = doc();
    let mut drawn = 0;
    for (k, case) in arr(&d["overlays"]).iter().enumerate() {
        let (w, h, image) = sheet(&case["sheet"]);
        let o = &case["options"];
        let cell_size = o["cellSize"].as_f64().unwrap();
        let cs = cell_size as u32;
        let mut fog = FogOfWar::new(w.div_ceil(cs) as usize, h.div_ceil(cs) as usize);
        let mut overlay = MapOverlay::new(MapOverlayOptions {
            image,
            cell_size,
            title: text(o, "title"),
            subtitle: o.get("subtitle").and_then(Value::as_str).map(String::from),
            close_zoom: o["closeZoom"].as_f64(),
            font: o["font"].as_str().map(String::from),
            theme: if o["theme"].as_str() == Some("paper") {
                MapTheme::Paper
            } else {
                MapTheme::Dark
            },
            cartouche: o
                .get("cartouche")
                .map(|c| arr(c).iter().map(|l| l.as_str().unwrap().to_string()).collect())
                .unwrap_or_default(),
            colors: None,
        });
        overlay.set_text_measure(Some(measure()));
        overlay.record(true);
        overlay.labels = arr(&case["labels"])
            .iter()
            .map(|l| MapLabel {
                text: text(l, "text"),
                x: f(&l["x"]),
                y: f(&l["y"]),
                style: label_style(&l["style"]),
                known: flag(l, "known"),
                close: flag(l, "close"),
                angle: of(l, "angle"),
            })
            .collect();
        overlay.markers = markers(&case["markers"]);
        let closed = Rc::new(RefCell::new(0_u64));
        let c = closed.clone();
        overlay.on_close = Some(Box::new(move || *c.borrow_mut() += 1));
        let picked = Rc::new(RefCell::new(Vec::<String>::new()));
        let p = picked.clone();
        overlay.on_list_pick = Some(Box::new(move |id: &str| p.borrow_mut().push(id.to_string())));
        for (s, step) in arr(&case["steps"]).iter().enumerate() {
            let at = format!("overlay {k} step {s} ({})", step["kind"]);
            let client = arr(&step["client"]);
            let client = [f(&client[0]), f(&client[1])];
            let dpr = f(&step["dpr"]);
            match step["kind"].as_str().unwrap() {
                "fog" => fog_step(&mut fog, &step["fog"]),
                "player" => {
                    overlay.player = step["player"].as_object().map(|_| {
                        let p = &step["player"];
                        MapPlayer {
                            x: f(&p["x"]),
                            y: f(&p["y"]),
                            heading: of(p, "heading"),
                        }
                    });
                }
                "missions" => {
                    overlay.missions = arr(&step["missions"])
                        .iter()
                        .map(|m| MapMissionMark {
                            x: f(&m["x"]),
                            y: f(&m["y"]),
                            text: text(m, "text"),
                            tracked: flag(m, "tracked"),
                            search: flag(m, "search"),
                            rects: m.get("rects").filter(|r| !r.is_null()).map(|r| {
                                arr(r)
                                    .iter()
                                    .map(|q| {
                                        let q = arr(q);
                                        [f(&q[0]), f(&q[1]), f(&q[2]), f(&q[3])]
                                    })
                                    .collect()
                            }),
                        })
                        .collect();
                }
                "list" => {
                    overlay.list = arr(&step["list"])
                        .iter()
                        .map(|it| MapListItem {
                            id: text(it, "id"),
                            text: text(it, "text"),
                            sub: it.get("sub").and_then(Value::as_str).map(String::from),
                            on: flag(it, "on"),
                        })
                        .collect();
                }
                "zoom" => overlay.set_zoom(if step["zoom"] == "close" {
                    MapZoom::Close
                } else {
                    MapZoom::Full
                }),
                "focus" => {
                    let a = arr(&step["focus"]);
                    overlay.focus(f(&a[0]), f(&a[1]));
                }
                "key" => {
                    let taken = overlay.key(step["key"].as_str().unwrap());
                    assert_eq!(taken, step["taken"].as_bool().unwrap(), "{at}");
                }
                "down" => {
                    let a = arr(&step["at"]);
                    overlay.pointer_down(f(&a[0]), f(&a[1]));
                }
                "move" => {
                    let a = arr(&step["at"]);
                    overlay.pointer_move(f(&a[0]), f(&a[1]), dpr);
                }
                "up" => overlay.pointer_up(),
                "wheel" => overlay.wheel(step["deltaY"].as_f64().unwrap()),
                "open" => overlay.open(),
                "close" => overlay.close(),
                "toggle" => overlay.toggle(),
                "pick" => overlay.list_click(step["index"].as_u64().unwrap() as usize),
                "night" => {
                    overlay.night = step["night"].as_array().map(|n| {
                        let image = if n[0].as_bool().unwrap() {
                            RgbaImage::from_rgba(w, h, &[])
                        } else {
                            RgbaImage::from_rgba(0, 0, &[])
                        };
                        (Rc::new(image), f(&n[1]))
                    });
                }
                "draw" => {
                    overlay.draw(client, dpr, &fog, f(&step["now"]));
                    drawn += 1;
                }
                _ => {}
            }
            assert_eq!(overlay.canvas_mut().take_calls(), calls(&step["canvas"]), "{at}");
            assert_eq!(
                overlay.fog_canvas_mut().take_calls(),
                calls(&step["fogCanvas"]),
                "{at} fog"
            );
            let paper = overlay.paper_fog_mut().map(|c| c.take_calls()).unwrap_or_default();
            assert_eq!(paper, calls(&step["paperFog"]), "{at} paper fog");
            let st = &step["state"];
            assert_eq!(overlay.is_open(), st["open"].as_bool().unwrap(), "{at} open");
            let zoom = if overlay.zoom_level() == MapZoom::Full {
                "full"
            } else {
                "close"
            };
            assert_eq!(zoom, st["zoom"], "{at} zoom");
            assert_eq!(overlay.zoom_button_text(), st["zoomText"], "{at} zoom text");
            let centre = arr(&st["centre"]);
            assert_eq!(
                [hex(overlay.centre().0), hex(overlay.centre().1)],
                [centre[0].as_str().unwrap(), centre[1].as_str().unwrap()],
                "{at} centre"
            );
            assert_eq!(overlay.dragging(), st["dragging"].as_bool().unwrap(), "{at} dragging");
            assert_eq!(*closed.borrow(), st["closed"].as_u64().unwrap(), "{at} closed");
            let want: Vec<String> = arr(&st["picked"]).iter().map(|x| x.as_str().unwrap().into()).collect();
            assert_eq!(*picked.borrow(), want, "{at} picked");
            assert_eq!(
                !overlay.list_rows().is_empty(),
                st["listShown"].as_bool().unwrap(),
                "{at} list"
            );
            let rows: Vec<Value> = overlay
                .list_rows()
                .iter()
                .map(|r| serde_json::json!([r.text, r.sub, r.on]))
                .collect();
            assert_eq!(&rows, arr(&st["rows"]), "{at} rows");
        }
    }
    assert!(drawn > 40, "{drawn} frames");
}
