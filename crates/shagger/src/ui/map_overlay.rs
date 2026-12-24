//! SHAG `src/engine/ui/MapOverlay.ts`: a full-screen map screen over the
//! game. A map sheet (one image, drawn pixel-crisp), fog of war over it,
//! names and markers drawn in code on top, and the player's position. It
//! does not pause anything.
//!
//! - Two zoom levels: "full" fits the whole sheet in the window; "close" is
//!   `close_zoom` times that, centred on the player, and can be dragged.
//! - Fog: a coarse [`FogOfWar`] grid, drawn as tinted, see-through black
//!   with a dithered rim (or blank paper with pencil hatching in the paper
//!   theme). Names and markers under fog are not drawn at all.
//! - A name or marker shows once the fog cell at its anchor is seen, or
//!   when the game marks it `known`.
//! - Esc or the close button closes it; Z, + and - or the wheel change the zoom.
//!
//! Everything is in sheet pixels; the caller converts world positions.
//!
//! What changed (SHAG's is a DOM layer: a top bar, a canvas and a list of
//! buttons): the overlay keeps the canvas (window-sized, in device pixels)
//! and the state of the bar and list, and [`MapOverlay::draw_hud`] draws
//! them into a [`Hud2d`] (the canvas as a HUD image the game uploads each
//! frame: it is drawn one to one, so its linear sampling does not blur).
//! The game passes what the page gave: the window's size and
//! `devicePixelRatio` and the clock to `draw`, the fog (shared with the
//! minimap), pointer drags (`pointer_down`, `pointer_move`, `pointer_up`),
//! the wheel and keys (`key` says whether the map took it), and clicks on
//! the bar's buttons and the list's rows. The colours are a whole
//! [`MapOverlayColors`] (start from `MapOverlayColors::dark()` or
//! `paper()`), where SHAG merges a partial one over the theme's.

use std::f64::consts::PI;
use std::rc::Rc;

use shagger_shared::js::{js_cos, js_max, js_min, js_number_to_string as jn, js_round, js_sin, js_string_to_number};

use crate::ui::canvas2d::{Canvas2d, CanvasImageSource, RgbaImage, TextMeasure, parse_css_color};
use crate::ui::fog_of_war::FogOfWar;
use crate::ui::hud_2d::{FontId, Hud2d, HudImage, TextStyle};

/// `MapLabelStyle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapLabelStyle {
    District,
    Special,
    Sealed,
    Water,
    Area,
    Stamp,
}

/// `MapLabel`.
#[derive(Debug, Clone, PartialEq)]
pub struct MapLabel {
    pub text: String,
    /// Anchor on the sheet, pixels.
    pub x: f64,
    pub y: f64,
    pub style: MapLabelStyle,
    /// Shown even under fog (the player knows of it).
    pub known: bool,
    /// Only at close zoom.
    pub close: bool,
    /// A stamp's turn, degrees (default -8).
    pub angle: Option<f64>,
}

/// `MapMissionMark`: a mission's place on the map.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MapMissionMark {
    pub x: f64,
    pub y: f64,
    pub text: String,
    pub tracked: bool,
    pub search: bool,
    /// The area, as rects in sheet pixels `[x0, y0, x1, y1]`.
    pub rects: Option<Vec<[f64; 4]>>,
}

/// `MapListItem`: a row of the list down the right edge.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MapListItem {
    pub id: String,
    pub text: String,
    pub sub: Option<String>,
    pub on: bool,
}

/// `MapTheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MapTheme {
    #[default]
    Dark,
    Paper,
}

/// `MapMarkerIcon`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapMarkerIcon {
    Landmark,
    Outpost,
    Exit,
    /// A stop for a ride (a taxi stand, a bus stop), a yellow T.
    Stop,
}

/// `MapMarker`.
#[derive(Debug, Clone, PartialEq)]
pub struct MapMarker {
    pub name: String,
    pub x: f64,
    pub y: f64,
    pub icon: MapMarkerIcon,
    pub known: bool,
}

/// `MapPlayer`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapPlayer {
    pub x: f64,
    pub y: f64,
    /// Facing on the sheet, radians clockwise from north; none draws a dot.
    pub heading: Option<f64>,
}

/// `MapOverlayColors`: every colour the map screen draws with.
#[derive(Debug, Clone, PartialEq)]
pub struct MapOverlayColors {
    pub panel: String,
    pub frame: String,
    pub frame_light: String,
    pub text: String,
    pub muted: String,
    pub accent: String,
    pub ink: String,
    pub outline: String,
    pub halo: String,
    pub light: String,
    /// "r, g, b".
    pub fog: String,
    /// "r, g, b".
    pub pencil: String,
    pub backdrop: String,
    pub bar: String,
    pub list_row: String,
    pub list_text: String,
    pub district: String,
    pub water: String,
    pub sealed: String,
    pub special: String,
    pub stamp: String,
    pub mission: String,
    pub landmark: String,
    pub outpost: String,
    pub exit: String,
    pub stop: String,
    pub player: String,
    pub player_blink: String,
    /// "r, g, b".
    pub pulse: String,
}

impl MapOverlayColors {
    /// The dark theme's defaults: neutral greys, white names.
    #[must_use]
    pub fn dark() -> Self {
        let s = |v: &str| v.to_string();
        Self {
            panel: s("#16181c"),
            frame: s("#3c3f45"),
            frame_light: s("#6a6e76"),
            text: s("#eeeeee"),
            muted: s("#a0a3a8"),
            accent: s("#e0c060"),
            ink: s("#101114"),
            outline: s("#101114"),
            halo: s("#101114"),
            light: s("#e6e6e6"),
            fog: s("10, 11, 14"),
            pencil: s("90, 90, 90"),
            backdrop: s("rgba(6, 8, 12, 0.72)"),
            bar: s("rgba(22, 24, 28, 0.8)"),
            list_row: s("rgba(22, 24, 28, 0.86)"),
            list_text: s("#eeeeee"),
            district: s("#eeeeee"),
            water: s("#b8d4e0"),
            sealed: s("#b4b4b4"),
            special: s("#e0c060"),
            stamp: s("#c03030"),
            mission: s("#d03030"),
            landmark: s("#eeeeee"),
            outpost: s("#e0c060"),
            exit: s("#80c8c0"),
            stop: s("#f0c040"),
            player: s("#ff5a3c"),
            player_blink: s("#ffd0a0"),
            pulse: s("224, 192, 96"),
        }
    }

    /// The paper theme's defaults: a plain grey print with black ink and red marks.
    #[must_use]
    pub fn paper() -> Self {
        let s = |v: &str| v.to_string();
        Self {
            panel: s("#2a2a2a"),
            frame: s("#4a4a4a"),
            frame_light: s("#808080"),
            text: s("#e8e8e8"),
            muted: s("#a8a8a8"),
            accent: s("#d0d0d0"),
            ink: s("#222222"),
            outline: s("#101114"),
            halo: s("#f0f0ec"),
            light: s("#f0f0ec"),
            fog: s("228, 228, 222"),
            pencil: s("100, 100, 100"),
            backdrop: s("rgba(6, 8, 12, 0.72)"),
            bar: s("rgba(42, 42, 42, 0.94)"),
            list_row: s("rgba(240, 240, 236, 0.94)"),
            list_text: s("#222222"),
            district: s("#222222"),
            water: s("#2e5070"),
            sealed: s("#222222"),
            special: s("#902020"),
            stamp: s("#b02a20"),
            mission: s("#c02820"),
            landmark: s("#f0f0f0"),
            outpost: s("#e0c060"),
            exit: s("#80c8c0"),
            stop: s("#f0c040"),
            player: s("#ff5a3c"),
            player_blink: s("#ffd0a0"),
            pulse: s("224, 192, 96"),
        }
    }
}

/// `MapOverlayOptions`.
#[derive(Clone, Default)]
pub struct MapOverlayOptions {
    /// The sheet; `None` until loaded.
    pub image: Option<Rc<RgbaImage>>,
    /// Sheet pixels per fog cell.
    pub cell_size: f64,
    pub title: String,
    pub subtitle: Option<String>,
    /// Close zoom as a multiple of the full view's scale (default 3).
    pub close_zoom: Option<f64>,
    /// Font family for everything written (default the browser's monospace).
    pub font: Option<String>,
    pub theme: MapTheme,
    /// Lines for the paper theme's cartouche (the first is the big one).
    pub cartouche: Vec<String>,
    /// The colours (default the theme's).
    pub colors: Option<MapOverlayColors>,
}

/// The font when none is given.
pub const DEFAULT_FONT: &str = "ui-monospace, monospace";
/// The top bar's hint.
pub const HINT: &str = "Z: zoom · drag: pan · Esc: close";

/// "r, g, b" as numbers.
fn rgb(value: &str) -> [f64; 3] {
    let mut parts = value.split(',').map(|n| js_string_to_number(n.trim()));
    let mut next = || {
        let v = parts.next().unwrap_or(0.0);
        if v == 0.0 || v.is_nan() { 0.0 } else { v }
    };
    [next(), next(), next()]
}

/// `Math.floor(now / 400) % 2 === 0`.
fn blink_on(now: f64) -> bool {
    (now / 400.0).floor() % 2.0 == 0.0
}

#[derive(Debug, Clone, Copy)]
struct Taken {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

#[derive(Debug, Clone, Copy)]
struct Drag {
    x: f64,
    y: f64,
    cx: f64,
    cy: f64,
}

/// Zoom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapZoom {
    Full,
    Close,
}

/// `onListPick`: called with a row's id.
pub type OnListPick = Box<dyn FnMut(&str)>;

/// `MapOverlay`.
pub struct MapOverlay {
    pub labels: Vec<MapLabel>,
    pub markers: Vec<MapMarker>,
    pub player: Option<MapPlayer>,
    /// Missions on the map, drawn over the fog.
    pub missions: Vec<MapMissionMark>,
    /// The list down the right edge; empty hides it.
    pub list: Vec<MapListItem>,
    pub on_list_pick: Option<OnListPick>,
    /// A second sheet laid over the first with this opacity (0 to 1): the city at night.
    pub night: Option<(Rc<RgbaImage>, f64)>,
    /// Called after the overlay closes.
    pub on_close: Option<Box<dyn FnMut()>>,
    /// SHAG's `fitMissionText` option: a mission's text that would run past the
    /// right edge goes to the left of its ring (false: always to the right).
    pub fit_mission_text: bool,
    options: MapOverlayOptions,
    canvas: Canvas2d,
    fog_canvas: Canvas2d,
    fog_revision: i64,
    paper_fog: Option<Canvas2d>,
    paper_fog_revision: i64,
    list_rows: Option<Vec<MapListItem>>,
    paper: bool,
    c: MapOverlayColors,
    font: String,
    zoom: MapZoom,
    centre: (f64, f64),
    drag: Option<Drag>,
    opened: bool,
    taken: Vec<Taken>,
    measure: Option<TextMeasure>,
    record: bool,
}

impl MapOverlay {
    #[must_use]
    pub fn new(options: MapOverlayOptions) -> Self {
        let paper = options.theme == MapTheme::Paper;
        let c = options.colors.clone().unwrap_or_else(|| {
            if paper {
                MapOverlayColors::paper()
            } else {
                MapOverlayColors::dark()
            }
        });
        let font = options.font.clone().unwrap_or_else(|| DEFAULT_FONT.to_string());
        Self {
            labels: Vec::new(),
            markers: Vec::new(),
            player: None,
            missions: Vec::new(),
            list: Vec::new(),
            on_list_pick: None,
            night: None,
            on_close: None,
            fit_mission_text: false,
            options,
            canvas: Canvas2d::new(300, 150),
            fog_canvas: Canvas2d::new(300, 150),
            fog_revision: -1,
            paper_fog: None,
            paper_fog_revision: -1,
            list_rows: None,
            paper,
            c,
            font,
            zoom: MapZoom::Full,
            centre: (0.0, 0.0),
            drag: None,
            opened: false,
            taken: Vec::new(),
            measure: None,
            record: false,
        }
    }

    /// Measure text with `measure` instead of the fonts, on every canvas.
    pub fn set_text_measure(&mut self, measure: Option<TextMeasure>) {
        self.canvas.set_text_measure(measure.clone());
        self.measure = measure;
    }

    /// Keep a call log on every canvas (see `Canvas2d::record`).
    pub fn record(&mut self, on: bool) {
        self.record = on;
        self.canvas.record(on);
        self.fog_canvas.record(on);
        if let Some(p) = &mut self.paper_fog {
            p.record(on);
        }
    }

    /// The fonts the canvas writes with.
    pub fn fonts_mut(&mut self) -> &mut crate::ui::canvas2d::FontBook {
        &mut self.canvas.fonts
    }

    pub fn canvas_mut(&mut self) -> &mut Canvas2d {
        &mut self.canvas
    }

    pub fn fog_canvas_mut(&mut self) -> &mut Canvas2d {
        &mut self.fog_canvas
    }

    pub fn paper_fog_mut(&mut self) -> Option<&mut Canvas2d> {
        self.paper_fog.as_mut()
    }

    /// The sheet, once loaded.
    pub fn set_image(&mut self, image: Option<Rc<RgbaImage>>) {
        self.options.image = image;
    }

    #[must_use]
    pub fn colors(&self) -> &MapOverlayColors {
        &self.c
    }

    #[must_use]
    pub fn is_open(&self) -> bool {
        self.opened
    }

    #[must_use]
    pub fn zoom_level(&self) -> MapZoom {
        self.zoom
    }

    /// The close view's centre, sheet pixels.
    #[must_use]
    pub fn centre(&self) -> (f64, f64) {
        self.centre
    }

    /// The zoom button's glyph.
    #[must_use]
    pub fn zoom_button_text(&self) -> &'static str {
        if self.zoom == MapZoom::Full { "+" } else { "−" }
    }

    /// The list's rows as last built by `draw` (none hides it).
    #[must_use]
    pub fn list_rows(&self) -> &[MapListItem] {
        self.list_rows.as_deref().unwrap_or(&[])
    }

    /// A row of the list was clicked.
    pub fn list_click(&mut self, index: usize) {
        let Some(id) = self.list_rows().get(index).map(|r| r.id.clone()) else {
            return;
        };
        if let Some(f) = &mut self.on_list_pick {
            f(&id);
        }
    }

    /// Open the map (the game then calls `draw` every frame while it is open).
    pub fn open(&mut self) {
        if self.opened {
            return;
        }
        self.opened = true;
        if let Some(p) = self.player {
            self.centre = (p.x, p.y);
        }
    }

    pub fn close(&mut self) {
        if !self.opened {
            return;
        }
        self.opened = false;
        if let Some(f) = &mut self.on_close {
            f();
        }
    }

    pub fn toggle(&mut self) {
        if self.opened {
            self.close();
        } else {
            self.open();
        }
    }

    /// `setZoom`.
    pub fn set_zoom(&mut self, zoom: MapZoom) {
        if zoom == self.zoom {
            return;
        }
        self.zoom = zoom;
        if zoom == MapZoom::Close
            && let Some(p) = self.player
        {
            self.centre = (p.x, p.y);
        }
    }

    /// Close zoom centred on a sheet point (show a mission's place).
    pub fn focus(&mut self, x: f64, y: f64) {
        self.set_zoom(MapZoom::Close);
        self.centre = (x, y);
    }

    /// The zoom button was clicked.
    pub fn zoom_click(&mut self) {
        self.set_zoom(if self.zoom == MapZoom::Full {
            MapZoom::Close
        } else {
            MapZoom::Full
        });
    }

    /// A key while open (`KeyboardEvent.key`); true when the map took it.
    pub fn key(&mut self, key: &str) -> bool {
        match key {
            "Escape" => self.close(),
            "z" | "Z" => self.zoom_click(),
            "+" | "=" => self.set_zoom(MapZoom::Close),
            "-" => self.set_zoom(MapZoom::Full),
            _ => return false,
        }
        true
    }

    /// The wheel over the map.
    pub fn wheel(&mut self, delta_y: f64) {
        self.set_zoom(if delta_y < 0.0 { MapZoom::Close } else { MapZoom::Full });
    }

    /// A press on the map at `client` CSS pixels: starts a drag at close zoom.
    pub fn pointer_down(&mut self, client_x: f64, client_y: f64) {
        if self.zoom != MapZoom::Close {
            return;
        }
        self.drag = Some(Drag {
            x: client_x,
            y: client_y,
            cx: self.centre.0,
            cy: self.centre.1,
        });
    }

    /// The pointer moved, with the page's `devicePixelRatio`.
    pub fn pointer_move(&mut self, client_x: f64, client_y: f64, dpr: f64) {
        let Some(d) = self.drag else {
            return;
        };
        let s = self.scale();
        let dpr = if dpr == 0.0 || dpr.is_nan() { 1.0 } else { dpr };
        self.centre.0 = d.cx - ((client_x - d.x) * dpr) / s.0;
        self.centre.1 = d.cy - ((client_y - d.y) * dpr) / s.1;
    }

    /// The press ended (or was cancelled).
    pub fn pointer_up(&mut self) {
        self.drag = None;
    }

    /// Whether a drag is under way (the cursor is `grabbing`).
    #[must_use]
    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Is the sheet pixel (`x`, `y`) under seen fog?
    #[must_use]
    pub fn seen_at(&self, fog: &FogOfWar, x: f64, y: f64) -> bool {
        let cs = self.options.cell_size;
        fog.seen((x / cs).floor(), (y / cs).floor())
    }

    fn image_size(&self) -> (f64, f64) {
        self.options
            .image
            .as_ref()
            .map_or((0.0, 0.0), |i| (f64::from(i.size().0), f64::from(i.size().1)))
    }

    /// Device pixels per sheet pixel in the current zoom, across and down.
    fn scale(&self) -> (f64, f64) {
        let (w, h) = self.image_size();
        let w = if w == 0.0 { 1.0 } else { w };
        let h = if h == 0.0 { 1.0 } else { h };
        let z = if self.zoom == MapZoom::Full {
            1.0
        } else {
            self.options.close_zoom.unwrap_or(3.0)
        };
        (
            (f64::from(self.canvas.width()) / w) * z,
            (f64::from(self.canvas.height()) / h) * z,
        )
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]
    fn redraw_fog(&mut self, fog: &FogOfWar) {
        let revision = fog.revision as i64;
        if revision == self.fog_revision && self.fog_canvas.width() != 0 {
            return;
        }
        self.fog_revision = revision;
        // Two fog pixels per cell, so the rim can be dithered
        let (w, h) = (fog.cols * 2, fog.rows * 2);
        self.fog_canvas.set_size(w as u32, h as u32);
        let mut img = self.fog_canvas.create_image_data(w as u32, h as u32);
        let [fr, fg, fb] = rgb(&self.c.fog).map(crate::effects::pixel_beams::to_uint8_clamp);
        let seen = |c: i64, r: i64| fog.seen(c as f64, r as f64);
        for r in 0..fog.rows as i64 {
            for c in 0..fog.cols as i64 {
                if seen(c, r) {
                    continue;
                }
                let rim = seen(c - 1, r)
                    || seen(c + 1, r)
                    || seen(c, r - 1)
                    || seen(c, r + 1)
                    || seen(c - 1, r - 1)
                    || seen(c + 1, r + 1)
                    || seen(c + 1, r - 1)
                    || seen(c - 1, r + 1);
                for dy in 0..2 {
                    for dx in 0..2 {
                        let x = c * 2 + dx;
                        let y = r * 2 + dy;
                        let full = if self.paper { 255 } else { 222 };
                        let a = if rim {
                            if (x + y) % 2 != 0 { 150 } else { full }
                        } else {
                            full
                        };
                        let o = ((y as usize) * w + x as usize) * 4;
                        img.data[o] = fr;
                        img.data[o + 1] = fg;
                        img.data[o + 2] = fb;
                        img.data[o + 3] = a;
                    }
                }
            }
        }
        self.fog_canvas.put_image_data(&img, 0, 0);
    }

    /// Draw one frame in a window of `client` CSS pixels at `dpr` device
    /// pixels per CSS pixel, at `now` (milliseconds).
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn draw(&mut self, client: [f64; 2], dpr: f64, fog: &FogOfWar, now: f64) {
        let dpr = if dpr == 0.0 || dpr.is_nan() { 1.0 } else { dpr };
        let cw = js_round(client[0] * dpr);
        let ch = js_round(client[1] * dpr);
        if f64::from(self.canvas.width()) != cw || f64::from(self.canvas.height()) != ch {
            let size = |v: f64| if v > 0.0 { v as u32 } else { 0 };
            self.canvas.set_size(size(cw), size(ch));
        }
        let panel = self.c.panel.clone();
        self.canvas.set_image_smoothing_enabled(false);
        self.canvas.set_fill_style(&panel);
        self.canvas.fill_rect(0.0, 0.0, cw, ch);
        self.draw_list();
        let Some(image) = self.options.image.clone().filter(|i| i.size().0 > 0) else {
            return;
        };
        let (iw, ih) = self.image_size();
        let s = self.scale();
        let mut ox = 0.0;
        let mut oy = 0.0;
        if self.zoom == MapZoom::Close {
            // Keep the view on the sheet
            let hx = cw / s.0 / 2.0;
            let hy = ch / s.1 / 2.0;
            self.centre.0 = js_min(iw - hx, js_max(hx, self.centre.0));
            self.centre.1 = js_min(ih - hy, js_max(hy, self.centre.1));
            ox = js_round(cw / 2.0 - self.centre.0 * s.0);
            oy = js_round(ch / 2.0 - self.centre.1 * s.1);
        }
        let xf = move |x: f64| ox + x * s.0;
        let yf = move |y: f64| oy + y * s.1;
        self.canvas
            .draw_image_scaled(image.as_ref(), ox, oy, iw * s.0, ih * s.1);
        if let Some((night, alpha)) = self.night.clone()
            && alpha > 0.01
            && night.size().0 > 0
        {
            self.canvas.set_global_alpha(js_min(1.0, alpha));
            self.canvas
                .draw_image_scaled(night.as_ref(), ox, oy, iw * s.0, ih * s.1);
            self.canvas.set_global_alpha(1.0);
        }

        self.redraw_fog(fog);
        let cell_size = self.options.cell_size;
        #[allow(clippy::cast_precision_loss)]
        let (cols, rows) = (fog.cols as f64, fog.rows as f64);
        if self.paper {
            if self.redraw_paper_fog(fog, iw, ih)
                && let Some(paper_fog) = &self.paper_fog
            {
                self.canvas.draw_image_scaled(paper_fog, ox, oy, iw * s.0, ih * s.1);
            }
        } else {
            self.canvas
                .draw_image_scaled(&self.fog_canvas, ox, oy, cols * cell_size * s.0, rows * cell_size * s.1);
        }

        let font = self.font.clone();
        let big = self.zoom == MapZoom::Close;

        // Marker icons
        let shown: Vec<MapMarker> = self
            .markers
            .iter()
            .filter(|m| m.known || self.seen_at(fog, m.x, m.y))
            .cloned()
            .collect();
        for m in &shown {
            self.draw_marker(m, xf(m.x), yf(m.y), dpr);
        }
        // Screen boxes already holding text, so names never print over each other
        self.taken.clear();

        // Area names
        self.canvas.set_text_align("center");
        self.canvas.set_text_baseline("middle");
        let labels = self.labels.clone();
        for l in &labels {
            if !l.known && !self.seen_at(fog, l.x, l.y) {
                continue;
            }
            if l.close && !big {
                continue;
            }
            if l.style == MapLabelStyle::Stamp {
                self.draw_stamp(l, xf(l.x), yf(l.y), dpr, &font, big);
                continue;
            }
            if self.paper {
                self.draw_paper_label(l, xf(l.x), yf(l.y), dpr, &font, big);
                continue;
            }
            let district = l.style == MapLabelStyle::District;
            let size = js_round(
                (if district {
                    if big { 26.0 } else { 17.0 }
                } else if big {
                    18.0
                } else {
                    13.0
                }) * dpr,
            );
            let ctx = &mut self.canvas;
            ctx.set_font(&format!("{} {}px {font}", if district { 600 } else { 400 }, jn(size)));
            // Thin spaces (U+2009) between letters here; the paper theme uses plain ones
            let spaced = spaced(
                &l.text,
                if l.style == MapLabelStyle::Water {
                    "\u{2009}\u{2009}"
                } else {
                    "\u{2009}"
                },
            );
            ctx.set_line_width(js_max(2.0, js_round(3.0 * dpr)));
            ctx.set_line_join("round");
            ctx.set_stroke_style(&self.c.halo);
            ctx.stroke_text(&spaced, xf(l.x), yf(l.y));
            let color = self.label_color(l.style).to_string();
            let ctx = &mut self.canvas;
            ctx.set_fill_style(&color);
            ctx.fill_text(&spaced, xf(l.x), yf(l.y));
            let w = ctx.measure_text(&spaced);
            self.taken.push(Taken {
                x0: xf(l.x) - w / 2.0,
                y0: yf(l.y) - size / 2.0,
                x1: xf(l.x) + w / 2.0,
                y1: yf(l.y) + size / 2.0,
            });
        }

        // Marker names, up close, where they fit
        if big {
            for m in &shown {
                self.draw_marker_name(m, xf(m.x), yf(m.y), dpr, &font);
            }
        }

        // Missions: always shown, the tracked one last, on top
        let mut marks = self.missions.clone();
        marks.sort_by_key(|m| m.tracked);
        for m in &marks {
            self.draw_mission(m, &xf, &yf, s, dpr, &font, big, now);
        }

        // The printed sheet's cartouche and compass, at full zoom
        if self.paper && !big {
            self.draw_furniture(cw, ch, dpr);
        }

        // The player, blinking
        if let Some(player) = self.player {
            let on = blink_on(now);
            let px = xf(player.x);
            let py = yf(player.y);
            let u = js_max(2.0, js_round(2.0 * dpr));
            let ring = (6.0 + ((now / 60.0) % 10.0)) * u;
            let ctx = &mut self.canvas;
            ctx.set_stroke_style(&format!(
                "rgba({}, {})",
                self.c.pulse,
                jn(js_max(0.0, 1.0 - (ring / u - 6.0) / 10.0))
            ));
            ctx.set_line_width(u);
            ctx.stroke_rect(
                js_round(px - ring / 2.0),
                js_round(py - ring / 2.0),
                js_round(ring),
                js_round(ring),
            );
            self.draw_player(px, py, u, on);
        }
    }

    /// A name's fill by its style.
    fn label_color(&self, style: MapLabelStyle) -> &str {
        let c = &self.c;
        match style {
            MapLabelStyle::District => &c.district,
            MapLabelStyle::Special => &c.special,
            MapLabelStyle::Water => &c.water,
            _ => &c.sealed,
        }
    }

    fn draw_marker(&mut self, m: &MapMarker, x: f64, y: f64, dpr: f64) {
        let u = js_max(2.0, js_round(2.0 * dpr));
        // 5 x 5 pixel icons with a dark outline
        let (rows, fill): ([&[u8; 5]; 5], &str) = match m.icon {
            MapMarkerIcon::Landmark => ([b"..#..", b".#o#.", b"#ooo#", b".#o#.", b"..#.."], &self.c.landmark),
            MapMarkerIcon::Outpost => ([b"#####", b"#ooo#", b"#ooo#", b"#ooo#", b"#####"], &self.c.outpost),
            MapMarkerIcon::Exit => ([b"..#..", b".#o#.", b"#ooo#", b"..o..", b"..o.."], &self.c.exit),
            MapMarkerIcon::Stop => ([b"#####", b"#ooo#", b"##o##", b".#o#.", b".###."], &self.c.stop),
        };
        let fill = fill.to_string();
        let outline = self.c.outline.clone();
        let ctx = &mut self.canvas;
        for (r, row) in rows.iter().enumerate() {
            for (c, &ch) in row.iter().enumerate() {
                if ch == b'.' {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let (dx, dy) = (c as f64 - 2.0, r as f64 - 2.0);
                ctx.set_fill_style(if ch == b'#' { &outline } else { &fill });
                ctx.fill_rect(js_round(x + dx * u), js_round(y + dy * u), u, u);
            }
        }
    }

    /// A marker's name to its right, or to its left, or not at all when
    /// both would cover another name.
    fn draw_marker_name(&mut self, m: &MapMarker, x: f64, y: f64, dpr: f64, font: &str) {
        let u = js_max(2.0, js_round(2.0 * dpr));
        let size = js_round(14.0 * dpr);
        let ctx = &mut self.canvas;
        ctx.set_font(&format!("400 {}px {font}", jn(size)));
        ctx.set_text_baseline("middle");
        let w = ctx.measure_text(&m.name);
        let pad = 8.0 * dpr;
        let free = |taken: &[Taken], x0: f64| {
            !taken
                .iter()
                .any(|t| x0 - pad < t.x1 && x0 + w + pad > t.x0 && y - size / 2.0 < t.y1 && y + size / 2.0 > t.y0)
        };
        let mut x0 = x + 4.0 * u;
        if !free(&self.taken, x0) {
            x0 = x - 4.0 * u - w;
            if !free(&self.taken, x0) {
                return;
            }
        }
        self.taken.push(Taken {
            x0,
            y0: y - size / 2.0,
            x1: x0 + w,
            y1: y + size / 2.0,
        });
        let c = &self.c;
        let fill = if self.paper {
            if m.icon == MapMarkerIcon::Outpost {
                &c.special
            } else {
                &c.ink
            }
        } else if m.icon == MapMarkerIcon::Outpost {
            &c.accent
        } else {
            &c.district
        };
        let ctx = &mut self.canvas;
        ctx.set_text_align("left");
        ctx.set_line_width(js_max(2.0, js_round(3.0 * dpr)));
        ctx.set_stroke_style(&c.halo);
        ctx.stroke_text(&m.name, x0, y);
        ctx.set_fill_style(fill);
        ctx.fill_text(&m.name, x0, y);
    }

    /// Blank paper with pencil hatching where the fog is, the sheet's
    /// size; redrawn when the fog changes. False where SHAG returns null.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]
    fn redraw_paper_fog(&mut self, fog: &FogOfWar, iw: f64, ih: f64) -> bool {
        if self.paper_fog.is_some() && self.paper_fog_revision == fog.revision as i64 {
            return true;
        }
        self.paper_fog_revision = fog.revision as i64;
        let canvas = self.paper_fog.get_or_insert_with(|| {
            let mut c = Canvas2d::new(300, 150);
            c.record(self.record);
            c.set_text_measure(self.measure.clone());
            c
        });
        canvas.set_size(iw as u32, ih as u32);
        let cs = self.options.cell_size;
        #[allow(clippy::cast_precision_loss)]
        let (cols, rows) = (fog.cols as f64, fog.rows as f64);
        canvas.set_image_smoothing_enabled(false);
        canvas.clear_rect(0.0, 0.0, iw, ih);
        // The fog's shape (dithered rim), scaled up crisp
        canvas.draw_image_scaled(&self.fog_canvas, 0.0, 0.0, cols * cs, rows * cs);
        // Paper over it, kept only where the fog is
        canvas.set_global_composite_operation("source-in");
        canvas.set_fill_style(&format!("rgb({})", self.c.fog));
        canvas.fill_rect(0.0, 0.0, iw, ih);
        canvas.set_global_composite_operation("source-atop");
        // Pencil: two diagonal hatchings and a faint survey grid
        canvas.set_fill_style(&format!("rgba({}, 0.16)", self.c.pencil));
        let mut y = 0.0;
        while y < ih {
            let mut x = (y * 1.0) % 9.0;
            while x < iw {
                canvas.fill_rect(x, y, 1.0, 1.0);
                x += 9.0;
            }
            let mut x = (iw - y) % 15.0;
            while x < iw {
                canvas.fill_rect(x, y, 1.0, 1.0);
                x += 15.0;
            }
            y += 1.0;
        }
        canvas.set_fill_style(&format!("rgba({}, 0.12)", self.c.pencil));
        let mut x = 0.0;
        while x < iw {
            canvas.fill_rect(x, 0.0, 1.0, ih);
            x += 64.0;
        }
        let mut y = 0.0;
        while y < ih {
            canvas.fill_rect(0.0, y, iw, 1.0);
            y += 64.0;
        }
        canvas.set_global_composite_operation("source-over");
        true
    }

    /// A name on the paper sheet: ink with a paper edge; districts boxed; areas small.
    fn draw_paper_label(&mut self, l: &MapLabel, x: f64, y: f64, dpr: f64, font: &str, big: bool) {
        let district = l.style == MapLabelStyle::District;
        let size = js_round(
            (if district {
                if big { 26.0 } else { 18.0 }
            } else if l.style == MapLabelStyle::Area {
                14.0
            } else if big {
                18.0
            } else {
                14.0
            }) * dpr,
        );
        let c = self.c.clone();
        let label_color = self.label_color(l.style).to_string();
        let ctx = &mut self.canvas;
        ctx.set_font(&format!("{} {}px {font}", if district { 600 } else { 400 }, jn(size)));
        ctx.set_text_align("center");
        ctx.set_text_baseline("middle");
        let spaced = if l.style == MapLabelStyle::Area {
            l.text.clone()
        } else {
            spaced(&l.text, if l.style == MapLabelStyle::Water { "  " } else { " " })
        };
        let w = ctx.measure_text(&spaced);
        if district {
            let pad_x = 8.0 * dpr;
            let pad_y = size * 0.62;
            ctx.set_fill_style(&c.light);
            ctx.fill_rect(
                js_round(x - w / 2.0 - pad_x),
                js_round(y - pad_y),
                js_round(w + pad_x * 2.0),
                js_round(pad_y * 2.0),
            );
            ctx.set_line_width(js_max(2.0, js_round(2.0 * dpr)));
            ctx.set_stroke_style(&c.ink);
            ctx.stroke_rect(
                js_round(x - w / 2.0 - pad_x),
                js_round(y - pad_y),
                js_round(w + pad_x * 2.0),
                js_round(pad_y * 2.0),
            );
            ctx.set_fill_style(&c.district);
            ctx.fill_text(&spaced, x, y + dpr);
        } else {
            // Areas give way to names already written
            if l.style == MapLabelStyle::Area
                && self
                    .taken
                    .iter()
                    .any(|t| x - w / 2.0 < t.x1 && x + w / 2.0 > t.x0 && y - size / 2.0 < t.y1 && y + size / 2.0 > t.y0)
            {
                return;
            }
            let ctx = &mut self.canvas;
            ctx.set_line_width(js_max(3.0, js_round(4.0 * dpr)));
            ctx.set_line_join("round");
            ctx.set_stroke_style(&c.halo);
            ctx.stroke_text(&spaced, x, y);
            ctx.set_fill_style(if l.style == MapLabelStyle::Area {
                &c.ink
            } else {
                &label_color
            });
            ctx.fill_text(&spaced, x, y);
        }
        self.taken.push(Taken {
            x0: x - w / 2.0,
            y0: y - size / 2.0,
            x1: x + w / 2.0,
            y1: y + size / 2.0,
        });
    }

    /// A worn red rubber stamp (QUARANTINE, ARMY CORDON) over a closed area.
    fn draw_stamp(&mut self, l: &MapLabel, x: f64, y: f64, dpr: f64, font: &str, big: bool) {
        let size = js_round((if big { 34.0 } else { 22.0 }) * dpr);
        let c = self.c.clone();
        let ctx = &mut self.canvas;
        ctx.save();
        ctx.translate(js_round(x), js_round(y));
        ctx.rotate((l.angle.unwrap_or(-8.0) * PI) / 180.0);
        ctx.set_font(&format!("600 {}px {font}", jn(size)));
        ctx.set_text_align("center");
        ctx.set_text_baseline("middle");
        let spaced = spaced(&l.text, " ");
        let w = ctx.measure_text(&spaced);
        ctx.set_global_alpha(0.72);
        ctx.set_stroke_style(&c.stamp);
        ctx.set_line_width(js_max(2.0, js_round(3.0 * dpr)));
        ctx.stroke_rect(
            js_round(-w / 2.0 - 10.0 * dpr),
            js_round(-size * 0.75),
            js_round(w + 20.0 * dpr),
            js_round(size * 1.5),
        );
        ctx.set_fill_style(&c.stamp);
        ctx.fill_text(&spaced, 0.0, dpr);
        // Worn ink: paper showing through in a fixed speckle
        ctx.set_global_alpha(0.5);
        ctx.set_fill_style(&c.light);
        let u = js_max(2.0, js_round(2.0 * dpr));
        #[allow(clippy::cast_precision_loss)]
        let mut seed = l.text.encode_utf16().count() as f64 * 977.0;
        for _ in 0..90 {
            seed = (seed * 16807.0) % 2_147_483_647.0;
            let px = ((seed % 1000.0) / 1000.0 - 0.5) * (w + 20.0 * dpr);
            seed = (seed * 16807.0) % 2_147_483_647.0;
            let py = ((seed % 1000.0) / 1000.0 - 0.5) * size * 1.5;
            ctx.fill_rect(js_round(px), js_round(py), u, u);
        }
        ctx.restore();
    }

    /// A mission's ring, its area and its text.
    #[allow(clippy::too_many_arguments)]
    fn draw_mission(
        &mut self,
        m: &MapMissionMark,
        xf: &dyn Fn(f64) -> f64,
        yf: &dyn Fn(f64) -> f64,
        s: (f64, f64),
        dpr: f64,
        font: &str,
        big: bool,
        now: f64,
    ) {
        let red = self.c.mission.clone();
        let halo = self.c.halo.clone();
        let has_player = self.player;
        let ctx = &mut self.canvas;
        let u = js_max(2.0, js_round(2.0 * dpr));
        let x = xf(m.x);
        let y = yf(m.y);
        // The area, outlined in dashes
        if let Some(rects) = &m.rects
            && (m.tracked || big)
        {
            ctx.save();
            ctx.set_line_dash(&[4.0 * u, 3.0 * u]);
            ctx.set_line_width(u);
            ctx.set_stroke_style(&red);
            ctx.set_global_alpha(if m.tracked { 0.9 } else { 0.5 });
            for [x0, y0, x1, y1] in rects {
                ctx.stroke_rect(
                    js_round(xf(*x0)),
                    js_round(yf(*y0)),
                    js_round((x1 - x0) * s.0),
                    js_round((y1 - y0) * s.1),
                );
            }
            ctx.restore();
        }
        // The dashed route from the player
        if m.tracked
            && big
            && let Some(player) = has_player
        {
            ctx.save();
            ctx.set_line_dash(&[6.0 * u, 4.0 * u]);
            ctx.set_line_width(1.5 * u);
            ctx.set_stroke_style(&red);
            ctx.begin_path();
            ctx.move_to(xf(player.x), yf(player.y));
            ctx.line_to(x, y);
            ctx.stroke();
            ctx.restore();
        }
        // The ring: three wobbly passes of a grease pencil, or a dashed circle for a lead
        let r = (if m.tracked { 16.0 } else { 10.0 }) * u * (if big { 1.4 } else { 1.0 });
        ctx.save();
        ctx.set_stroke_style(&red);
        ctx.set_line_width((if m.tracked { 1.5 } else { 1.0 }) * u);
        if m.search {
            ctx.set_line_dash(&[3.0 * u, 3.0 * u]);
            ctx.begin_path();
            ctx.ellipse(x, y, r * 1.6, r * 1.4, 0.0, 0.0, PI * 2.0, false);
            ctx.stroke();
        } else {
            let pulse = if m.tracked {
                1.0 + 0.08 * js_sin(now / 260.0)
            } else {
                1.0
            };
            for k in 0..3 {
                let k = f64::from(k);
                ctx.begin_path();
                let mut a = 0.0;
                while a <= 380.0 {
                    let t = (a * PI) / 180.0;
                    let rr = r * pulse * (1.0 + 0.06 * js_sin(t * 3.0 + k * 1.7)) + k * u * 0.5;
                    let px = x + js_cos(t) * rr * 1.15;
                    let py = y + js_sin(t) * rr;
                    if a == 0.0 {
                        ctx.move_to(px, py);
                    } else {
                        ctx.line_to(px, py);
                    }
                    a += 10.0;
                }
                ctx.stroke();
            }
        }
        ctx.restore();
        // The text beside it (the tracked one always, others up close)
        if !m.tracked && !big {
            return;
        }
        let size = js_round((if m.tracked { 17.0 } else { 14.0 }) * dpr);
        ctx.set_font(&format!("600 {}px {font}", jn(size)));
        ctx.set_text_align("left");
        ctx.set_text_baseline("middle");
        let mut tx = x + r * 1.3 + 4.0 * u;
        if self.fit_mission_text {
            tx = fit_beside(x, tx, ctx.measure_text(&m.text), f64::from(ctx.width()), 4.0 * u);
        }
        ctx.set_line_width(js_max(3.0, js_round(4.0 * dpr)));
        ctx.set_line_join("round");
        ctx.set_stroke_style(&halo);
        ctx.stroke_text(&m.text, tx, y - r * 0.6);
        ctx.set_fill_style(&red);
        ctx.fill_text(&m.text, tx, y - r * 0.6);
    }

    /// The cartouche (bottom left) and the compass rose (bottom right) of the printed sheet.
    #[allow(clippy::cast_precision_loss)]
    fn draw_furniture(&mut self, cw: f64, ch: f64, dpr: f64) {
        let c = self.c.clone();
        let font = self.font.clone();
        let lines = self.options.cartouche.clone();
        let u = dpr;
        let ctx = &mut self.canvas;
        if !lines.is_empty() {
            let w = 330.0 * u;
            let h = (44.0 + lines.len() as f64 * 22.0) * u;
            let x0 = 24.0 * u;
            let y0 = ch - h - 24.0 * u;
            ctx.set_fill_style(&c.light);
            ctx.fill_rect(x0, y0, w, h);
            ctx.set_stroke_style(&c.ink);
            ctx.set_line_width(3.0 * u);
            ctx.stroke_rect(x0, y0, w, h);
            ctx.set_line_width(u);
            ctx.stroke_rect(x0 + 6.0 * u, y0 + 6.0 * u, w - 12.0 * u, h - 12.0 * u);
            ctx.set_text_align("center");
            ctx.set_text_baseline("middle");
            for (k, line) in lines.iter().enumerate() {
                let first = k == 0;
                ctx.set_font(&format!(
                    "{} {}px {font}",
                    if first { 600 } else { 400 },
                    jn(js_round((if first { 24.0 } else { 14.0 }) * u))
                ));
                ctx.set_fill_style(if k == lines.len() - 1 && lines.len() > 2 {
                    &c.stamp
                } else {
                    &c.ink
                });
                ctx.fill_text(
                    line,
                    x0 + w / 2.0,
                    y0 + (if first { 30.0 } else { 40.0 + k as f64 * 22.0 }) * u,
                );
            }
        }
        // Compass
        let cx = cw - 70.0 * u;
        let cy = ch - 80.0 * u;
        ctx.set_stroke_style(&c.ink);
        ctx.set_fill_style(&c.ink);
        ctx.set_line_width(2.0 * u);
        ctx.begin_path();
        ctx.arc(cx, cy, 40.0 * u, 0.0, PI * 2.0, false);
        ctx.stroke();
        ctx.begin_path();
        ctx.move_to(cx, cy - 52.0 * u);
        ctx.line_to(cx + 8.0 * u, cy);
        ctx.line_to(cx, cy + 52.0 * u);
        ctx.line_to(cx - 8.0 * u, cy);
        ctx.close_path();
        ctx.fill();
        ctx.begin_path();
        ctx.move_to(cx - 52.0 * u, cy);
        ctx.line_to(cx, cy - 8.0 * u);
        ctx.line_to(cx + 52.0 * u, cy);
        ctx.line_to(cx, cy + 8.0 * u);
        ctx.close_path();
        ctx.set_fill_style(&c.light);
        ctx.fill();
        ctx.stroke();
        ctx.set_fill_style(&c.ink);
        ctx.set_font(&format!("600 {}px {font}", jn(js_round(18.0 * u))));
        ctx.set_text_align("center");
        ctx.fill_text("N", cx, cy - 64.0 * u);
    }

    fn draw_player(&mut self, x: f64, y: f64, u: f64, on: bool) {
        let heading = self.player.and_then(|p| p.heading);
        let fill = if on {
            self.c.player.clone()
        } else {
            self.c.player_blink.clone()
        };
        let outline = self.c.outline.clone();
        let ctx = &mut self.canvas;
        let Some(heading) = heading else {
            ctx.set_fill_style(&outline);
            ctx.fill_rect(js_round(x - 3.0 * u), js_round(y - 3.0 * u), 6.0 * u, 6.0 * u);
            ctx.set_fill_style(&fill);
            ctx.fill_rect(js_round(x - 2.0 * u), js_round(y - 2.0 * u), 4.0 * u, 4.0 * u);
            return;
        };
        // A chunky arrow, drawn as a path and snapped to the pixel grid by its outline width
        ctx.save();
        ctx.translate(js_round(x), js_round(y));
        ctx.rotate(heading);
        ctx.begin_path();
        ctx.move_to(0.0, -6.0 * u);
        ctx.line_to(4.5 * u, 5.0 * u);
        ctx.line_to(0.0, 2.5 * u);
        ctx.line_to(-4.5 * u, 5.0 * u);
        ctx.close_path();
        ctx.set_line_width(2.0 * u);
        ctx.set_stroke_style(&outline);
        ctx.stroke();
        ctx.set_fill_style(&fill);
        ctx.fill();
        ctx.restore();
    }

    /// The list down the right edge, rebuilt only when it changes.
    fn draw_list(&mut self) {
        if self.list_rows.as_ref() == Some(&self.list) {
            return;
        }
        self.list_rows = Some(self.list.clone());
    }

    /// Draws the screen into a HUD batch over a `client`-sized window:
    /// the backdrop, the canvas (`canvas`, the game's upload of
    /// [`Self::canvas_mut`] this frame, drawn one to one), the top bar and
    /// the list, in `font` (SHAG's `font` option).
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn draw_hud(&self, hud: &mut Hud2d, client: [f64; 2], canvas: Option<HudImage>, font: FontId) {
        if !self.opened {
            return;
        }
        let col = |css: &str| parse_css_color(css).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let [w, h] = [client[0] as f32, client[1] as f32];
        let c = &self.c;
        hud.rect(0.0, 0.0, w, h, col(&c.backdrop));
        if let Some(image) = canvas {
            hud.image(image, 0.0, 0.0, w, h, [0.0, 0.0], [1.0, 1.0], [1.0; 4]);
        }
        // The bar: 44 px, a 3 px border below; title, subtitle (growing), hint, two buttons
        hud.rect(0.0, 0.0, w, 44.0, col(&c.bar));
        hud.rect(0.0, 44.0, w, 3.0, col(&c.frame));
        let title = TextStyle::new(font, 20.0, col(&c.text)).spacing(20.0 * 0.08);
        let mut x = 16.0;
        x += hud.text_in_box(x, 0.0, 44.0, &self.options.title, &title) + 16.0;
        let sub = TextStyle::new(font, 15.0, col(&c.muted)).spacing(15.0 * 0.08);
        if let Some(subtitle) = &self.options.subtitle {
            hud.text_in_box(x, 0.0, 44.0, subtitle, &sub);
        }
        let hint = TextStyle::new(font, 14.0, col(&c.muted)).spacing(14.0 * 0.08);
        let buttons_x = w - 16.0 - 32.0 - 16.0 - 32.0;
        let hint_w = hud.measure(HINT, &hint);
        hud.text_in_box(buttons_x - 16.0 - hint_w, 0.0, 44.0, HINT, &hint);
        let glyph = TextStyle::new(font, 20.0, col(&c.text)).align(crate::ui::hud_2d::Align::Center);
        for (i, text) in [self.zoom_button_text(), "×"].iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let bx = buttons_x + i as f32 * 48.0;
            hud.rect(bx, 6.0, 32.0, 32.0, col(&c.frame));
            hud.outline(bx, 6.0, 32.0, 32.0, 2.0, col(&c.frame_light));
            hud.text_in_box(bx + 16.0, 6.0, 32.0, text, &glyph);
        }
        // The list: rows down the right edge from 60 px, 6 apart, at most 300 wide
        let row_text = TextStyle::new(font, 17.0, col(&c.list_text));
        let row_sub = TextStyle::new(font, 14.0, {
            let mut v = col(&c.list_text);
            v[3] *= 0.75;
            v
        });
        let mut y = 60.0;
        for item in self.list_rows() {
            let tw = hud.measure(&item.text, &row_text);
            let sw = item.sub.as_deref().map_or(0.0, |s| hud.measure(s, &row_sub));
            let left = if item.on { 6.0 } else { 2.0 };
            let rw = (tw.max(sw) + 20.0 + left + 2.0).min(300.0);
            let rh = 6.0 + 7.0 + 4.0 + 20.0 + if item.sub.is_some() { 17.0 } else { 0.0 };
            let rx = w - 16.0 - rw;
            hud.rect(rx, y, rw, rh, col(&c.list_row));
            hud.outline(rx, y, rw, rh, 2.0, col(&c.frame));
            if item.on {
                hud.rect(rx, y, 6.0, rh, col(&c.mission));
            }
            hud.text_in_box(rx + left + 10.0, y + 8.0, 20.0, &item.text, &row_text);
            if let Some(s) = &item.sub {
                hud.text_in_box(rx + left + 10.0, y + 28.0, 17.0, s, &row_sub);
            }
            y += rh + 6.0;
        }
    }
}

/// Where a text of `width` starts beside a point at `x`: at `right` of it
/// where that fits, else as far to its left, else against the right edge (never past
/// the left one). A point off the screen keeps its text to the right.
fn fit_beside(x: f64, right: f64, width: f64, screen: f64, margin: f64) -> f64 {
    if x < 0.0 || x > screen || right + width <= screen - margin {
        return right;
    }
    let left = x - (right - x) - width;
    if left >= margin {
        left
    } else {
        js_max(margin, screen - margin - width)
    }
}

/// `text.split("").join(gap)`, by UTF-16 code units as JavaScript splits.
fn spaced(text: &str, gap: &str) -> String {
    let units: Vec<u16> = text.encode_utf16().collect();
    let parts: Vec<String> = units.iter().map(|u| String::from_utf16_lossy(&[*u])).collect();
    parts.join(gap)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LETTER: f64 = 8.0;

    /// Where the mission's text starts, for a mission at `x` on a 100 wide
    /// sheet on an 800 wide screen.
    fn start(x: f64, text: &str, fit: bool) -> f64 {
        let mut overlay = MapOverlay::new(MapOverlayOptions {
            image: Some(Rc::new(RgbaImage::from_rgba(100, 40, &[]))),
            cell_size: 10.0,
            ..Default::default()
        });
        overlay.set_text_measure(Some(Rc::new(|t: &str, _: &_| t.len() as f64 * LETTER)));
        overlay.fit_mission_text = fit;
        overlay.missions = vec![MapMissionMark {
            x,
            y: 20.0,
            text: text.to_string(),
            tracked: true,
            search: false,
            rects: None,
        }];
        overlay.canvas.record(true);
        overlay.draw([800.0, 400.0], 1.0, &FogOfWar::new(10, 4), 0.0);
        let calls = overlay.canvas.take_calls();
        let call = calls
            .iter()
            .find(|c| c[0] == "fillText" && c[1].contains(text))
            .expect("the text is drawn");
        f64::from_bits(u64::from_str_radix(&call[2], 16).expect("a number's bits"))
    }

    #[test]
    fn mission_text_stays_on_the_screen_when_asked() {
        let text = "Find the man by the church";
        let width = text.len() as f64 * LETTER;
        // Off, as always: to the right, past the edge
        assert!(start(95.0, text, false) + width > 800.0);
        // On: to the left of the ring
        let fitted = start(95.0, text, true);
        assert!(fitted > 0.0 && fitted + width < 760.0, "{fitted}");
        // Where it fits, nothing changes
        assert_eq!(start(20.0, text, true).to_bits(), start(20.0, text, false).to_bits());
        // No room on either side: it ends at the right edge
        let long = "x".repeat(80);
        let at = start(50.0, &long, true);
        assert!(at > 0.0 && at + 640.0 < 800.0, "{at}");
    }
}
