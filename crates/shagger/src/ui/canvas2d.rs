//! A Canvas 2D stand-in for the pixel UI pieces (`CursorSet`, `GuideCard`,
//! `SpeechBubbles`, `Minimap`, `MapOverlay`, ...), which SHAG draws with the
//! browser's `CanvasRenderingContext2D` into canvases that become textures
//! or CSS images. Not a SHAG file: it mirrors the calls those modules make,
//! by the same names in snake_case, and draws into an RGBA image.
//!
//! - Paths, fills, strokes (caps, joins, dashes), clips, gradients and
//!   images are drawn with `tiny-skia` (BSD-3-Clause), anti-aliased as a
//!   browser draws them; text with `swash` glyph outlines through
//!   [`crate::ui::font::Font`] metrics.
//! - Points go through the current transform when they are added to the
//!   path, and a stroke is widened in the transform current when it is
//!   drawn, as the canvas specification says.
//! - With `image_smoothing_enabled` off, scaled images are sampled nearest,
//!   so pixel art stays hard; a fill on whole pixels covers whole pixels.
//! - `record` keeps a log of every call and property set, with numbers as
//!   their f64 bit patterns: the golden tests compare it with what SHAG's
//!   own code asks of a recording context in V8, so what a module draws
//!   where is checked bit for bit. The pixels are not: they are tiny-skia's,
//!   not a browser's, and tests check them against known shapes.
//!
//! Differences from a browser: fonts are the ones added to the canvas's
//! [`FontBook`] (no system fonts, no kerning or shaping, a weight picks the
//! nearest face added); the compositing modes act only where the shape
//! covers (a browser's `source-in` and `copy` also clear the rest); a
//! shadow is drawn only for `draw_image`; colours are the CSS forms SHAG's
//! code writes (hex, `rgb()`, `rgba()`, a few names).

use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::Arc;

use swash::FontRef;
use swash::scale::ScaleContext;
use swash::zeno::{Command, PathData};
use tiny_skia::{
    BlendMode, Color, FillRule, FilterQuality, GradientStop, LineCap, LineJoin, LinearGradient, Mask, Paint, Path,
    PathBuilder, Pattern, Pixmap, PixmapRef, Point, RadialGradient, Rect, Shader, SpreadMode, Stroke, StrokeDash,
    Transform,
};

use crate::ui::font::Font;

/// A font a canvas can write with: `ui::font` metrics and the outlines.
pub struct CanvasFont {
    /// CSS family name, lower case (`"pixelify sans"`).
    pub family: String,
    /// CSS weight (400 normal, 700 bold).
    pub weight: u16,
    metrics: Font,
    data: Arc<Vec<u8>>,
}

impl CanvasFont {
    /// The first font in a file, as `family` at `weight`.
    pub fn from_bytes(family: &str, weight: u16, data: Vec<u8>) -> Result<Self, String> {
        let metrics = Font::from_bytes(data.clone())?;
        Ok(Self {
            family: family.trim().trim_matches(['"', '\'']).to_ascii_lowercase(),
            weight,
            metrics,
            data: Arc::new(data),
        })
    }

    /// The metrics (`glyph`, `advance`, `vertical`).
    #[must_use]
    pub fn metrics(&self) -> &Font {
        &self.metrics
    }

    fn font_ref(&self) -> Option<FontRef<'_>> {
        FontRef::from_index(&self.data, 0)
    }
}

/// The fonts a canvas can pick from by its `font` string. Cheap to clone.
#[derive(Clone, Default)]
pub struct FontBook {
    fonts: Vec<Arc<CanvasFont>>,
}

impl FontBook {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, font: CanvasFont) {
        self.fonts.push(Arc::new(font));
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }

    /// The face for a font: the first listed family the book has, at the
    /// nearest weight; any font when none is listed.
    #[must_use]
    pub fn pick(&self, spec: &FontSpec) -> Option<&Arc<CanvasFont>> {
        let distance = |f: &&Arc<CanvasFont>| (i32::from(f.weight) - i32::from(spec.weight)).unsigned_abs();
        for family in &spec.families {
            if let Some(f) = self.fonts.iter().filter(|f| &f.family == family).min_by_key(distance) {
                return Some(f);
            }
        }
        self.fonts.iter().min_by_key(distance)
    }
}

/// A CSS `font` shorthand as the canvas reads it (`"600 20px ui-monospace, monospace"`).
#[derive(Debug, Clone, PartialEq)]
pub struct FontSpec {
    pub weight: u16,
    /// Size in pixels.
    pub size: f64,
    /// Families in order, lower case and unquoted.
    pub families: Vec<String>,
}

impl Default for FontSpec {
    /// The canvas's default, `10px sans-serif`.
    fn default() -> Self {
        Self {
            weight: 400,
            size: 10.0,
            families: vec!["sans-serif".into()],
        }
    }
}

impl FontSpec {
    /// Reads a CSS font shorthand; `None` when it has no size in pixels
    /// (the canvas then keeps its font).
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let mut weight = 400u16;
        let mut rest = text.trim();
        loop {
            let (word, after) = rest.split_once(char::is_whitespace)?;
            if let Some(px) = word.split('/').next().and_then(|w| w.strip_suffix("px")) {
                let size: f64 = px.parse().ok()?;
                let families = after
                    .split(',')
                    .map(|f| f.trim().trim_matches(['"', '\'']).to_ascii_lowercase())
                    .filter(|f| !f.is_empty())
                    .collect();
                return Some(Self { weight, size, families });
            }
            match word {
                "bold" => weight = 700,
                "normal" | "italic" | "oblique" | "small-caps" => {}
                w => weight = w.parse().ok()?,
            }
            rest = after.trim_start();
        }
    }
}

/// Reads a CSS colour as straight RGBA from 0 to 1: `#rgb`, `#rgba`,
/// `#rrggbb`, `#rrggbbaa`, `rgb()`, `rgba()` (comma or space separated, with
/// `/ alpha`), and `black`, `white`, `transparent`.
#[must_use]
pub fn parse_css_color(text: &str) -> Option<[f32; 4]> {
    let t = text.trim().to_ascii_lowercase();
    if let Some(hex) = t.strip_prefix('#') {
        let digit = |i: usize, n: usize| -> Option<f32> {
            let v = u8::from_str_radix(hex.get(i * n..i * n + n)?, 16).ok()?;
            Some(f32::from(if n == 1 { v * 17 } else { v }) / 255.0)
        };
        return match hex.len() {
            3 => Some([digit(0, 1)?, digit(1, 1)?, digit(2, 1)?, 1.0]),
            4 => Some([digit(0, 1)?, digit(1, 1)?, digit(2, 1)?, digit(3, 1)?]),
            6 => Some([digit(0, 2)?, digit(1, 2)?, digit(2, 2)?, 1.0]),
            8 => Some([digit(0, 2)?, digit(1, 2)?, digit(2, 2)?, digit(3, 2)?]),
            _ => None,
        };
    }
    match t.as_str() {
        "black" => return Some([0.0, 0.0, 0.0, 1.0]),
        "white" => return Some([1.0, 1.0, 1.0, 1.0]),
        "transparent" => return Some([0.0; 4]),
        _ => {}
    }
    let inner = t
        .strip_prefix("rgba(")
        .or_else(|| t.strip_prefix("rgb("))?
        .strip_suffix(')')?;
    let parts: Vec<&str> = inner
        .split([',', '/', ' '])
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() != 3 && parts.len() != 4 {
        return None;
    }
    let channel = |p: &str| -> Option<f32> {
        let v = if let Some(pc) = p.strip_suffix('%') {
            pc.parse::<f32>().ok()? * 2.55
        } else {
            p.parse::<f32>().ok()?
        };
        Some(v.round().clamp(0.0, 255.0) / 255.0)
    };
    let alpha = match parts.get(3) {
        Some(p) => {
            let v = if let Some(pc) = p.strip_suffix('%') {
                pc.parse::<f32>().ok()? / 100.0
            } else {
                p.parse::<f32>().ok()?
            };
            v.clamp(0.0, 1.0)
        }
        None => 1.0,
    };
    Some([channel(parts[0])?, channel(parts[1])?, channel(parts[2])?, alpha])
}

/// A canvas gradient (`createLinearGradient`, `createRadialGradient`) and
/// its stops. Its points are read in the transform current when it fills.
#[derive(Debug, Clone, PartialEq)]
pub struct Gradient {
    kind: GradientKind,
    stops: Vec<(f64, String)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum GradientKind {
    Linear([f64; 4]),
    Radial([f64; 6]),
}

impl Gradient {
    /// `addColorStop`; a colour it cannot read is skipped.
    pub fn add_color_stop(&mut self, offset: f64, color: &str) {
        if (0.0..=1.0).contains(&offset) && parse_css_color(color).is_some() {
            self.stops.push((offset, color.to_string()));
        }
    }

    /// The recorded form (see [`Canvas2d::record`]).
    fn describe(&self) -> String {
        let mut s = String::new();
        match self.kind {
            GradientKind::Linear(v) => {
                s.push_str("linear");
                for x in v {
                    let _ = write!(s, ",{}", bits(x));
                }
            }
            GradientKind::Radial(v) => {
                s.push_str("radial");
                for x in v {
                    let _ = write!(s, ",{}", bits(x));
                }
            }
        }
        for (o, c) in &self.stops {
            let _ = write!(s, "|{},{c}", bits(*o));
        }
        s
    }
}

/// A fill or stroke style.
#[derive(Debug, Clone, PartialEq)]
pub enum Style {
    Color([f32; 4]),
    Gradient(Gradient),
}

/// What `get_image_data` returns and `put_image_data` takes: straight
/// (not premultiplied) RGBA rows, as the browser's `ImageData`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl ImageData {
    /// `createImageData(w, h)`: all transparent black.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0; (width * height * 4) as usize],
        }
    }
}

/// An image a canvas draws (`drawImage`'s source): another canvas, or an
/// [`RgbaImage`] (a decoded PNG).
pub trait CanvasImageSource {
    /// Premultiplied pixels, or `None` for an image of no size.
    fn pixels(&self) -> Option<PixmapRef<'_>>;
    /// Its size in pixels (`naturalWidth`, `naturalHeight`).
    fn size(&self) -> (u32, u32);
}

/// A decoded image to draw (`HTMLImageElement`).
#[derive(Clone)]
pub struct RgbaImage {
    width: u32,
    height: u32,
    pixmap: Option<Pixmap>,
}

impl RgbaImage {
    /// From straight RGBA rows (`width * height * 4` bytes; shorter is padded transparent).
    #[must_use]
    pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Self {
        let pixmap = Pixmap::new(width, height).map(|mut p| {
            for (dst, src) in p
                .data_mut()
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(rgba.as_chunks::<4>().0)
            {
                dst.copy_from_slice(&premultiply(*src));
            }
            p
        });
        Self { width, height, pixmap }
    }

    /// Straight RGBA rows.
    #[must_use]
    pub fn to_rgba(&self) -> Vec<u8> {
        self.pixmap
            .as_ref()
            .map_or_else(Vec::new, |p| unpremultiply_all(p.data()))
    }
}

impl CanvasImageSource for RgbaImage {
    fn pixels(&self) -> Option<PixmapRef<'_>> {
        self.pixmap.as_ref().map(Pixmap::as_ref)
    }
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// How text is measured instead of from the fonts (see [`Canvas2d::set_text_measure`]).
pub type TextMeasure = Rc<dyn Fn(&str, &FontSpec) -> f64>;

#[derive(Clone)]
struct State {
    /// `[a, b, c, d, e, f]` as `setTransform` takes them.
    transform: [f64; 6],
    fill: Style,
    stroke: Style,
    line_width: f64,
    line_cap: LineCap,
    line_join: LineJoin,
    dash: Vec<f64>,
    dash_offset: f64,
    global_alpha: f64,
    blend: BlendMode,
    smoothing: bool,
    font: FontSpec,
    text_align: String,
    text_baseline: String,
    shadow_color: [f32; 4],
    shadow_offset: [f64; 2],
    shadow_blur: f64,
    clip: Option<Rc<Mask>>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            fill: Style::Color([0.0, 0.0, 0.0, 1.0]),
            stroke: Style::Color([0.0, 0.0, 0.0, 1.0]),
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            dash: Vec::new(),
            dash_offset: 0.0,
            global_alpha: 1.0,
            blend: BlendMode::SourceOver,
            smoothing: true,
            font: FontSpec::default(),
            text_align: "start".into(),
            text_baseline: "alphabetic".into(),
            shadow_color: [0.0; 4],
            shadow_offset: [0.0; 2],
            shadow_blur: 0.0,
            clip: None,
        }
    }
}

/// One argument of a recorded call.
enum Arg<'a> {
    N(f64),
    S(&'a str),
    B(bool),
}

/// The canvas and its 2D context in one: `canvas.width`, `canvas.height`
/// and the context's calls.
pub struct Canvas2d {
    pixmap: Option<Pixmap>,
    width: u32,
    height: u32,
    state: State,
    stack: Vec<State>,
    path: PathBuilder,
    /// The current point and the start of the subpath, device pixels.
    current: Option<(f32, f32)>,
    subpath_start: Option<(f32, f32)>,
    /// The fonts `font` picks from.
    pub fonts: FontBook,
    measure: Option<TextMeasure>,
    calls: Option<Vec<Vec<String>>>,
    scaler: ScaleContext,
}

/// `x` as its f64 bit pattern in hex, as the golden scripts write numbers.
fn bits(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else {
        format!("{:016x}", x.to_bits())
    }
}

/// FNV-1a over bytes: how recorded image data is named.
#[must_use]
pub fn fnv1a(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn premultiply(c: [u8; 4]) -> [u8; 4] {
    let a = u32::from(c[3]);
    let m = |v: u8| ((u32::from(v) * a + 127) / 255) as u8;
    [m(c[0]), m(c[1]), m(c[2]), c[3]]
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn unpremultiply(c: [u8; 4]) -> [u8; 4] {
    let a = u32::from(c[3]);
    if a == 0 {
        return [0; 4];
    }
    let m = |v: u8| ((u32::from(v) * 255 + a / 2) / a).min(255) as u8;
    [m(c[0]), m(c[1]), m(c[2]), c[3]]
}

fn unpremultiply_all(data: &[u8]) -> Vec<u8> {
    data.as_chunks::<4>().0.iter().flat_map(|c| unpremultiply(*c)).collect()
}

#[allow(clippy::cast_possible_truncation)]
fn ts(m: [f64; 6]) -> Transform {
    Transform::from_row(
        m[0] as f32,
        m[1] as f32,
        m[2] as f32,
        m[3] as f32,
        m[4] as f32,
        m[5] as f32,
    )
}

/// `a` then `b` (b applied after a), as `[a, b, c, d, e, f]` matrices.
fn concat(m: [f64; 6], n: [f64; 6]) -> [f64; 6] {
    // m * n, points as columns: p' = m(n(p))
    [
        m[0] * n[0] + m[2] * n[1],
        m[1] * n[0] + m[3] * n[1],
        m[0] * n[2] + m[2] * n[3],
        m[1] * n[2] + m[3] * n[3],
        m[0] * n[4] + m[2] * n[5] + m[4],
        m[1] * n[4] + m[3] * n[5] + m[5],
    ]
}

fn color(c: [f32; 4], alpha: f64) -> Color {
    #[allow(clippy::cast_possible_truncation)]
    let a = (f64::from(c[3]) * alpha.clamp(0.0, 1.0)) as f32;
    Color::from_rgba(c[0], c[1], c[2], a).unwrap_or(Color::TRANSPARENT)
}

impl Canvas2d {
    /// A transparent canvas of `width` by `height` pixels.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            pixmap: Pixmap::new(width, height),
            width,
            height,
            state: State::default(),
            stack: Vec::new(),
            path: PathBuilder::new(),
            current: None,
            subpath_start: None,
            fonts: FontBook::new(),
            measure: None,
            calls: None,
            scaler: ScaleContext::new(),
        }
    }

    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// `canvas.width = w; canvas.height = h`: a new size clears the canvas
    /// and resets the context's state, as setting either does in a browser.
    pub fn set_size(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.pixmap = Pixmap::new(width, height);
        self.state = State::default();
        self.stack.clear();
        self.begin_path_quiet();
    }

    /// Premultiplied RGBA rows (empty for a canvas of no size).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        self.pixmap.as_ref().map_or(&[], |p| p.data())
    }

    /// Straight RGBA rows, for a texture or a cursor image.
    #[must_use]
    pub fn to_rgba(&self) -> Vec<u8> {
        unpremultiply_all(self.data())
    }

    /// The straight RGBA of one pixel (transparent off the canvas).
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        if x >= self.width || y >= self.height {
            return [0; 4];
        }
        let o = ((y * self.width + x) * 4) as usize;
        let d = self.data();
        unpremultiply([d[o], d[o + 1], d[o + 2], d[o + 3]])
    }

    /// Measure text with `measure` instead of the fonts (a game's own
    /// metrics; the golden tests' stand-in for the browser's).
    pub fn set_text_measure(&mut self, measure: Option<TextMeasure>) {
        self.measure = measure;
    }

    /// Start (or stop) keeping a log of every call, with numbers as f64 bit
    /// patterns; `take_calls` hands it over.
    pub fn record(&mut self, on: bool) {
        self.calls = on.then(Vec::new);
    }

    /// The calls logged since the last take.
    pub fn take_calls(&mut self) -> Vec<Vec<String>> {
        self.calls.as_mut().map(std::mem::take).unwrap_or_default()
    }

    fn rec(&mut self, name: &str, args: &[Arg<'_>]) {
        if let Some(calls) = &mut self.calls {
            let mut call = Vec::with_capacity(args.len() + 1);
            call.push(name.to_string());
            for a in args {
                call.push(match a {
                    Arg::N(x) => bits(*x),
                    Arg::S(s) => (*s).to_string(),
                    Arg::B(b) => b.to_string(),
                });
            }
            calls.push(call);
        }
    }

    // State

    pub fn save(&mut self) {
        self.rec("save", &[]);
        self.stack.push(self.state.clone());
    }

    pub fn restore(&mut self) {
        self.rec("restore", &[]);
        if let Some(s) = self.stack.pop() {
            self.state = s;
        }
    }

    /// `fillStyle = color` (a CSS colour; one it cannot read is ignored, as in a browser).
    pub fn set_fill_style(&mut self, css: &str) {
        self.rec("fillStyle", &[Arg::S(css)]);
        if let Some(c) = parse_css_color(css) {
            self.state.fill = Style::Color(c);
        }
    }

    /// `strokeStyle = color`.
    pub fn set_stroke_style(&mut self, css: &str) {
        self.rec("strokeStyle", &[Arg::S(css)]);
        if let Some(c) = parse_css_color(css) {
            self.state.stroke = Style::Color(c);
        }
    }

    /// `fillStyle = gradient`.
    pub fn set_fill_gradient(&mut self, gradient: &Gradient) {
        let d = gradient.describe();
        self.rec("fillStyle", &[Arg::S(&d)]);
        self.state.fill = Style::Gradient(gradient.clone());
    }

    /// `strokeStyle = gradient`.
    pub fn set_stroke_gradient(&mut self, gradient: &Gradient) {
        let d = gradient.describe();
        self.rec("strokeStyle", &[Arg::S(&d)]);
        self.state.stroke = Style::Gradient(gradient.clone());
    }

    /// `createLinearGradient`.
    #[must_use]
    pub fn create_linear_gradient(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> Gradient {
        Gradient {
            kind: GradientKind::Linear([x0, y0, x1, y1]),
            stops: Vec::new(),
        }
    }

    /// `createRadialGradient`.
    #[must_use]
    pub fn create_radial_gradient(&self, x0: f64, y0: f64, r0: f64, x1: f64, y1: f64, r1: f64) -> Gradient {
        Gradient {
            kind: GradientKind::Radial([x0, y0, r0, x1, y1, r1]),
            stops: Vec::new(),
        }
    }

    pub fn set_line_width(&mut self, w: f64) {
        self.rec("lineWidth", &[Arg::N(w)]);
        if w.is_finite() && w > 0.0 {
            self.state.line_width = w;
        }
    }

    /// `lineCap`: `"butt"`, `"round"` or `"square"`.
    pub fn set_line_cap(&mut self, cap: &str) {
        self.rec("lineCap", &[Arg::S(cap)]);
        self.state.line_cap = match cap {
            "round" => LineCap::Round,
            "square" => LineCap::Square,
            "butt" => LineCap::Butt,
            _ => self.state.line_cap,
        };
    }

    /// `lineJoin`: `"miter"`, `"round"` or `"bevel"`.
    pub fn set_line_join(&mut self, join: &str) {
        self.rec("lineJoin", &[Arg::S(join)]);
        self.state.line_join = match join {
            "round" => LineJoin::Round,
            "bevel" => LineJoin::Bevel,
            "miter" => LineJoin::Miter,
            _ => self.state.line_join,
        };
    }

    /// `setLineDash`; a list with a negative or non-finite length is ignored.
    pub fn set_line_dash(&mut self, segments: &[f64]) {
        if let Some(calls) = &mut self.calls {
            let mut call = vec!["setLineDash".to_string()];
            call.extend(segments.iter().map(|&x| bits(x)));
            calls.push(call);
        }
        if segments.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return;
        }
        let mut dash = segments.to_vec();
        if dash.len() % 2 == 1 {
            dash.extend_from_slice(segments);
        }
        self.state.dash = dash;
    }

    pub fn set_line_dash_offset(&mut self, offset: f64) {
        self.rec("lineDashOffset", &[Arg::N(offset)]);
        if offset.is_finite() {
            self.state.dash_offset = offset;
        }
    }

    pub fn set_global_alpha(&mut self, alpha: f64) {
        self.rec("globalAlpha", &[Arg::N(alpha)]);
        if (0.0..=1.0).contains(&alpha) {
            self.state.global_alpha = alpha;
        }
    }

    /// `globalCompositeOperation`: `source-over`, `source-in`, `source-atop`,
    /// `destination-in`, `destination-out`, `destination-over`, `copy`,
    /// `lighter`, `multiply`, `screen`; others are ignored.
    pub fn set_global_composite_operation(&mut self, op: &str) {
        self.rec("globalCompositeOperation", &[Arg::S(op)]);
        self.state.blend = match op {
            "source-over" => BlendMode::SourceOver,
            "source-in" => BlendMode::SourceIn,
            "source-atop" => BlendMode::SourceAtop,
            "destination-in" => BlendMode::DestinationIn,
            "destination-out" => BlendMode::DestinationOut,
            "destination-over" => BlendMode::DestinationOver,
            "copy" => BlendMode::Source,
            "lighter" => BlendMode::Plus,
            "multiply" => BlendMode::Multiply,
            "screen" => BlendMode::Screen,
            _ => self.state.blend,
        };
    }

    pub fn set_image_smoothing_enabled(&mut self, on: bool) {
        self.rec("imageSmoothingEnabled", &[Arg::B(on)]);
        self.state.smoothing = on;
    }

    /// `font = "600 20px family"`; one without a pixel size is ignored.
    pub fn set_font(&mut self, font: &str) {
        self.rec("font", &[Arg::S(font)]);
        if let Some(spec) = FontSpec::parse(font) {
            self.state.font = spec;
        }
    }

    /// The font now set.
    #[must_use]
    pub fn font(&self) -> &FontSpec {
        &self.state.font
    }

    /// `textAlign`: `start`, `end`, `left`, `right`, `center`.
    pub fn set_text_align(&mut self, align: &str) {
        self.rec("textAlign", &[Arg::S(align)]);
        self.state.text_align = align.to_string();
    }

    /// `textBaseline`: `alphabetic`, `top`, `hanging`, `middle`, `ideographic`, `bottom`.
    pub fn set_text_baseline(&mut self, baseline: &str) {
        self.rec("textBaseline", &[Arg::S(baseline)]);
        self.state.text_baseline = baseline.to_string();
    }

    pub fn set_shadow_color(&mut self, css: &str) {
        self.rec("shadowColor", &[Arg::S(css)]);
        if let Some(c) = parse_css_color(css) {
            self.state.shadow_color = c;
        }
    }

    pub fn set_shadow_offset_x(&mut self, x: f64) {
        self.rec("shadowOffsetX", &[Arg::N(x)]);
        self.state.shadow_offset[0] = x;
    }

    pub fn set_shadow_offset_y(&mut self, y: f64) {
        self.rec("shadowOffsetY", &[Arg::N(y)]);
        self.state.shadow_offset[1] = y;
    }

    pub fn set_shadow_blur(&mut self, blur: f64) {
        self.rec("shadowBlur", &[Arg::N(blur)]);
        if blur.is_finite() && blur >= 0.0 {
            self.state.shadow_blur = blur;
        }
    }

    // Transforms

    pub fn translate(&mut self, x: f64, y: f64) {
        self.rec("translate", &[Arg::N(x), Arg::N(y)]);
        self.state.transform = concat(self.state.transform, [1.0, 0.0, 0.0, 1.0, x, y]);
    }

    pub fn rotate(&mut self, angle: f64) {
        self.rec("rotate", &[Arg::N(angle)]);
        let (s, c) = angle.sin_cos();
        self.state.transform = concat(self.state.transform, [c, s, -s, c, 0.0, 0.0]);
    }

    pub fn scale(&mut self, x: f64, y: f64) {
        self.rec("scale", &[Arg::N(x), Arg::N(y)]);
        self.state.transform = concat(self.state.transform, [x, 0.0, 0.0, y, 0.0, 0.0]);
    }

    pub fn set_transform(&mut self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        self.rec(
            "setTransform",
            &[Arg::N(a), Arg::N(b), Arg::N(c), Arg::N(d), Arg::N(e), Arg::N(f)],
        );
        self.state.transform = [a, b, c, d, e, f];
    }

    pub fn transform(&mut self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        self.rec(
            "transform",
            &[Arg::N(a), Arg::N(b), Arg::N(c), Arg::N(d), Arg::N(e), Arg::N(f)],
        );
        self.state.transform = concat(self.state.transform, [a, b, c, d, e, f]);
    }

    /// The current transform, `[a, b, c, d, e, f]`.
    #[must_use]
    pub fn get_transform(&self) -> [f64; 6] {
        self.state.transform
    }

    #[allow(clippy::cast_possible_truncation)]
    fn device(&self, x: f64, y: f64) -> (f32, f32) {
        let m = self.state.transform;
        ((m[0] * x + m[2] * y + m[4]) as f32, (m[1] * x + m[3] * y + m[5]) as f32)
    }

    // Paths

    fn begin_path_quiet(&mut self) {
        self.path = PathBuilder::new();
        self.current = None;
        self.subpath_start = None;
    }

    pub fn begin_path(&mut self) {
        self.rec("beginPath", &[]);
        self.begin_path_quiet();
    }

    fn move_dev(&mut self, p: (f32, f32)) {
        self.path.move_to(p.0, p.1);
        self.current = Some(p);
        self.subpath_start = Some(p);
    }

    fn line_dev(&mut self, p: (f32, f32)) {
        if self.current.is_none() {
            self.move_dev(p);
            return;
        }
        self.path.line_to(p.0, p.1);
        self.current = Some(p);
    }

    pub fn move_to(&mut self, x: f64, y: f64) {
        self.rec("moveTo", &[Arg::N(x), Arg::N(y)]);
        if x.is_finite() && y.is_finite() {
            let p = self.device(x, y);
            self.move_dev(p);
        }
    }

    pub fn line_to(&mut self, x: f64, y: f64) {
        self.rec("lineTo", &[Arg::N(x), Arg::N(y)]);
        if x.is_finite() && y.is_finite() {
            let p = self.device(x, y);
            self.line_dev(p);
        }
    }

    pub fn quadratic_curve_to(&mut self, cx: f64, cy: f64, x: f64, y: f64) {
        self.rec("quadraticCurveTo", &[Arg::N(cx), Arg::N(cy), Arg::N(x), Arg::N(y)]);
        if ![cx, cy, x, y].iter().all(|v| v.is_finite()) {
            return;
        }
        let c = self.device(cx, cy);
        let p = self.device(x, y);
        if self.current.is_none() {
            self.move_dev(c);
        }
        self.path.quad_to(c.0, c.1, p.0, p.1);
        self.current = Some(p);
    }

    pub fn bezier_curve_to(&mut self, c1x: f64, c1y: f64, c2x: f64, c2y: f64, x: f64, y: f64) {
        self.rec(
            "bezierCurveTo",
            &[Arg::N(c1x), Arg::N(c1y), Arg::N(c2x), Arg::N(c2y), Arg::N(x), Arg::N(y)],
        );
        if ![c1x, c1y, c2x, c2y, x, y].iter().all(|v| v.is_finite()) {
            return;
        }
        let a = self.device(c1x, c1y);
        let b = self.device(c2x, c2y);
        let p = self.device(x, y);
        if self.current.is_none() {
            self.move_dev(a);
        }
        self.path.cubic_to(a.0, a.1, b.0, b.1, p.0, p.1);
        self.current = Some(p);
    }

    pub fn close_path(&mut self) {
        self.rec("closePath", &[]);
        if self.current.is_some() {
            self.path.close();
            self.current = self.subpath_start;
        }
    }

    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.rec("rect", &[Arg::N(x), Arg::N(y), Arg::N(w), Arg::N(h)]);
        self.rect_quiet(x, y, w, h);
    }

    fn rect_quiet(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let p = self.device(x, y);
        self.move_dev(p);
        let p = self.device(x + w, y);
        self.line_dev(p);
        let p = self.device(x + w, y + h);
        self.line_dev(p);
        let p = self.device(x, y + h);
        self.line_dev(p);
        self.path.close();
        let start = self.device(x, y);
        self.move_dev(start);
    }

    /// `arc(x, y, r, start, end, anticlockwise)`.
    #[allow(clippy::too_many_arguments)]
    pub fn arc(&mut self, x: f64, y: f64, r: f64, start: f64, end: f64, anticlockwise: bool) {
        // Recorded as JavaScript calls it: the flag only when given (true).
        let mut args = vec![Arg::N(x), Arg::N(y), Arg::N(r), Arg::N(start), Arg::N(end)];
        if anticlockwise {
            args.push(Arg::B(true));
        }
        self.rec("arc", &args);
        self.ellipse_quiet(x, y, r, r, 0.0, start, end, anticlockwise);
    }

    /// `ellipse(x, y, rx, ry, rotation, start, end, anticlockwise)`.
    #[allow(clippy::too_many_arguments)]
    pub fn ellipse(
        &mut self,
        x: f64,
        y: f64,
        rx: f64,
        ry: f64,
        rotation: f64,
        start: f64,
        end: f64,
        anticlockwise: bool,
    ) {
        let mut args = vec![
            Arg::N(x),
            Arg::N(y),
            Arg::N(rx),
            Arg::N(ry),
            Arg::N(rotation),
            Arg::N(start),
            Arg::N(end),
        ];
        if anticlockwise {
            args.push(Arg::B(true));
        }
        self.rec("ellipse", &args);
        self.ellipse_quiet(x, y, rx, ry, rotation, start, end, anticlockwise);
    }

    #[allow(clippy::too_many_arguments)]
    fn ellipse_quiet(&mut self, x: f64, y: f64, rx: f64, ry: f64, rotation: f64, start: f64, end: f64, ccw: bool) {
        use std::f64::consts::{FRAC_PI_2, TAU};
        if ![x, y, rx, ry, rotation, start, end].iter().all(|v| v.is_finite()) || rx < 0.0 || ry < 0.0 {
            return;
        }
        let sweep = if !ccw {
            if end - start >= TAU {
                TAU
            } else {
                (end - start).rem_euclid(TAU)
            }
        } else if start - end >= TAU {
            -TAU
        } else {
            -(start - end).rem_euclid(TAU)
        };
        let (rs, rc) = rotation.sin_cos();
        let at = |a: f64| -> (f64, f64) {
            let (s, c) = a.sin_cos();
            let (ex, ey) = (rx * c, ry * s);
            (x + ex * rc - ey * rs, y + ex * rs + ey * rc)
        };
        let p0 = at(start);
        let d0 = self.device(p0.0, p0.1);
        self.line_dev(d0);
        if sweep == 0.0 {
            return;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = ((sweep.abs() / FRAC_PI_2).ceil() as usize).max(1);
        #[allow(clippy::cast_precision_loss)]
        let step = sweep / n as f64;
        let k = 4.0 / 3.0 * (step / 4.0).tan();
        // A point and its derivative on the (unrotated, unit-angle) ellipse, rotated and moved.
        let deriv = |a: f64| -> (f64, f64) {
            let (s, c) = a.sin_cos();
            let (dx, dy) = (-rx * s, ry * c);
            (dx * rc - dy * rs, dx * rs + dy * rc)
        };
        let mut a = start;
        for _ in 0..n {
            let b = a + step;
            let pa = at(a);
            let pb = at(b);
            let da = deriv(a);
            let db = deriv(b);
            let c1 = self.device(pa.0 + k * da.0, pa.1 + k * da.1);
            let c2 = self.device(pb.0 - k * db.0, pb.1 - k * db.1);
            let p = self.device(pb.0, pb.1);
            self.path.cubic_to(c1.0, c1.1, c2.0, c2.1, p.0, p.1);
            self.current = Some(p);
            a = b;
        }
    }

    /// `roundRect(x, y, w, h, r)` with one radius for every corner.
    pub fn round_rect(&mut self, x: f64, y: f64, w: f64, h: f64, r: f64) {
        use std::f64::consts::{FRAC_PI_2, PI};
        self.rec("roundRect", &[Arg::N(x), Arg::N(y), Arg::N(w), Arg::N(h), Arg::N(r)]);
        if ![x, y, w, h, r].iter().all(|v| v.is_finite()) || r < 0.0 {
            return;
        }
        // Corners too big for a side are scaled down together, as the spec says.
        let scale = (w.abs() / (2.0 * r)).min(h.abs() / (2.0 * r)).min(1.0);
        let r = if r > 0.0 { r * scale } else { 0.0 };
        let (sx, sy) = (w.signum(), h.signum());
        let (x0, y0, x1, y1) = (x, y, x + w, y + h);
        let p = self.device(x0 + sx * r, y0);
        self.move_dev(p);
        let p = self.device(x1 - sx * r, y0);
        self.line_dev(p);
        self.ellipse_quiet(x1 - sx * r, y0 + sy * r, r, r, 0.0, -FRAC_PI_2, 0.0, false);
        let p = self.device(x1, y1 - sy * r);
        self.line_dev(p);
        self.ellipse_quiet(x1 - sx * r, y1 - sy * r, r, r, 0.0, 0.0, FRAC_PI_2, false);
        let p = self.device(x0 + sx * r, y1);
        self.line_dev(p);
        self.ellipse_quiet(x0 + sx * r, y1 - sy * r, r, r, 0.0, FRAC_PI_2, PI, false);
        let p = self.device(x0, y0 + sy * r);
        self.line_dev(p);
        self.ellipse_quiet(x0 + sx * r, y0 + sy * r, r, r, 0.0, PI, PI + FRAC_PI_2, false);
        self.path.close();
        let p = self.device(x, y);
        self.move_dev(p);
    }

    fn built_path(&self) -> Option<Path> {
        self.path.clone().finish()
    }

    // Painting

    /// The style's shader; `in_user_space` when the path is drawn through
    /// the transform (its points in user space), else the path is in device
    /// pixels and a gradient is placed by the transform here.
    fn shader(&self, style: &Style, in_user_space: bool) -> Option<Shader<'static>> {
        let alpha = self.state.global_alpha;
        match style {
            Style::Color(c) => Some(Shader::SolidColor(color(*c, alpha))),
            Style::Gradient(g) => {
                let mut stops: Vec<(f64, String)> = g.stops.clone();
                // Stops with equal offsets keep their order (a hard edge).
                stops.sort_by(|a, b| a.0.total_cmp(&b.0));
                #[allow(clippy::cast_possible_truncation)]
                let stops: Vec<GradientStop> = stops
                    .iter()
                    .filter_map(|(o, c)| Some(GradientStop::new(*o as f32, color(parse_css_color(c)?, alpha))))
                    .collect();
                if stops.is_empty() {
                    // A gradient with no stops paints nothing.
                    return Some(Shader::SolidColor(Color::TRANSPARENT));
                }
                let t = if in_user_space {
                    Transform::identity()
                } else {
                    ts(self.state.transform)
                };
                #[allow(clippy::cast_possible_truncation)]
                let f = |v: f64| v as f32;
                match g.kind {
                    GradientKind::Linear([x0, y0, x1, y1]) => {
                        if x0 == x1 && y0 == y1 {
                            return Some(Shader::SolidColor(Color::TRANSPARENT));
                        }
                        LinearGradient::new(
                            Point::from_xy(f(x0), f(y0)),
                            Point::from_xy(f(x1), f(y1)),
                            stops,
                            SpreadMode::Pad,
                            t,
                        )
                    }
                    GradientKind::Radial([x0, y0, r0, x1, y1, r1]) => RadialGradient::new(
                        Point::from_xy(f(x0), f(y0)),
                        f(r0),
                        Point::from_xy(f(x1), f(y1)),
                        f(r1),
                        stops,
                        SpreadMode::Pad,
                        t,
                    ),
                }
            }
        }
    }

    fn paint(&self, style: &Style, in_user_space: bool) -> Option<Paint<'static>> {
        Some(Paint {
            shader: self.shader(style, in_user_space)?,
            blend_mode: self.state.blend,
            anti_alias: true,
            ..Paint::default()
        })
    }

    fn fill_device_path(&mut self, path: &Path, style: &Style) {
        let Some(paint) = self.paint(style, false) else {
            return;
        };
        let clip = self.state.clip.clone();
        if let Some(p) = &mut self.pixmap {
            p.fill_path(path, &paint, FillRule::Winding, Transform::identity(), clip.as_deref());
        }
    }

    /// The stroke settings in user space (the path is taken back there and
    /// drawn through the transform, so the width follows it).
    #[allow(clippy::cast_possible_truncation)]
    fn stroke_settings(&self) -> Stroke {
        let s = &self.state;
        Stroke {
            width: s.line_width as f32,
            miter_limit: 10.0,
            line_cap: s.line_cap,
            line_join: s.line_join,
            dash: if s.dash.is_empty() || s.dash.iter().all(|&d| d == 0.0) {
                None
            } else {
                StrokeDash::new(s.dash.iter().map(|&d| d as f32).collect(), s.dash_offset as f32)
            },
        }
    }

    fn stroke_device_path(&mut self, path: Path, style: &Style) {
        let t = ts(self.state.transform);
        let Some(inv) = t.invert() else {
            return;
        };
        let Some(user) = path.transform(inv) else {
            return;
        };
        let Some(paint) = self.paint(style, true) else {
            return;
        };
        let stroke = self.stroke_settings();
        let clip = self.state.clip.clone();
        if let Some(p) = &mut self.pixmap {
            p.stroke_path(&user, &paint, &stroke, t, clip.as_deref());
        }
    }

    /// `fill()`, nonzero.
    pub fn fill(&mut self) {
        self.rec("fill", &[]);
        if let Some(path) = self.built_path() {
            let style = self.state.fill.clone();
            self.fill_device_path(&path, &style);
        }
    }

    pub fn stroke(&mut self) {
        self.rec("stroke", &[]);
        if let Some(path) = self.built_path() {
            let style = self.state.stroke.clone();
            self.stroke_device_path(path, &style);
        }
    }

    /// `clip()`, nonzero: later drawing only where the path and every
    /// earlier clip cover.
    pub fn clip(&mut self) {
        self.rec("clip", &[]);
        let mask = match self.built_path() {
            Some(path) => {
                let mut mask = match &self.state.clip {
                    Some(m) => (**m).clone(),
                    None => {
                        let Some(mut m) = Mask::new(self.width.max(1), self.height.max(1)) else {
                            return;
                        };
                        m.data_mut().fill(255);
                        m
                    }
                };
                mask.intersect_path(&path, FillRule::Winding, true, Transform::identity());
                mask
            }
            None => {
                let Some(m) = Mask::new(self.width.max(1), self.height.max(1)) else {
                    return;
                };
                m
            }
        };
        self.state.clip = Some(Rc::new(mask));
    }

    fn rect_path(&self, x: f64, y: f64, w: f64, h: f64) -> Option<Path> {
        let mut b = PathBuilder::new();
        let p = [
            self.device(x, y),
            self.device(x + w, y),
            self.device(x + w, y + h),
            self.device(x, y + h),
        ];
        b.move_to(p[0].0, p[0].1);
        for q in &p[1..] {
            b.line_to(q.0, q.1);
        }
        b.close();
        b.finish()
    }

    pub fn fill_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.rec("fillRect", &[Arg::N(x), Arg::N(y), Arg::N(w), Arg::N(h)]);
        if ![x, y, w, h].iter().all(|v| v.is_finite()) || w == 0.0 || h == 0.0 {
            return;
        }
        if let Some(path) = self.rect_path(x, y, w, h) {
            let style = self.state.fill.clone();
            self.fill_device_path(&path, &style);
        }
    }

    pub fn stroke_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.rec("strokeRect", &[Arg::N(x), Arg::N(y), Arg::N(w), Arg::N(h)]);
        if ![x, y, w, h].iter().all(|v| v.is_finite()) {
            return;
        }
        if let Some(path) = self.rect_path(x, y, w, h) {
            let style = self.state.stroke.clone();
            self.stroke_device_path(path, &style);
        }
    }

    pub fn clear_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.rec("clearRect", &[Arg::N(x), Arg::N(y), Arg::N(w), Arg::N(h)]);
        if ![x, y, w, h].iter().all(|v| v.is_finite()) || w == 0.0 || h == 0.0 {
            return;
        }
        let Some(path) = self.rect_path(x, y, w, h) else {
            return;
        };
        let paint = Paint {
            shader: Shader::SolidColor(Color::BLACK),
            blend_mode: BlendMode::Clear,
            anti_alias: true,
            ..Paint::default()
        };
        let clip = self.state.clip.clone();
        if let Some(p) = &mut self.pixmap {
            p.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), clip.as_deref());
        }
    }

    // Images

    /// `drawImage(image, dx, dy)`.
    pub fn draw_image(&mut self, image: &dyn CanvasImageSource, dx: f64, dy: f64) {
        let (w, h) = image.size();
        let label = format!("img:{w}x{h}");
        self.rec("drawImage", &[Arg::S(&label), Arg::N(dx), Arg::N(dy)]);
        self.draw_image_quiet(image, dx, dy, f64::from(w), f64::from(h));
    }

    /// `drawImage(image, dx, dy, dw, dh)`.
    pub fn draw_image_scaled(&mut self, image: &dyn CanvasImageSource, dx: f64, dy: f64, dw: f64, dh: f64) {
        let (w, h) = image.size();
        let label = format!("img:{w}x{h}");
        self.rec(
            "drawImage",
            &[Arg::S(&label), Arg::N(dx), Arg::N(dy), Arg::N(dw), Arg::N(dh)],
        );
        self.draw_image_quiet(image, dx, dy, dw, dh);
    }

    fn draw_image_quiet(&mut self, image: &dyn CanvasImageSource, dx: f64, dy: f64, dw: f64, dh: f64) {
        let (w, h) = image.size();
        let Some(src) = image.pixels() else {
            return;
        };
        if w == 0 || h == 0 || ![dx, dy, dw, dh].iter().all(|v| v.is_finite()) || dw == 0.0 || dh == 0.0 {
            return;
        }
        let m = concat(
            self.state.transform,
            [dw / f64::from(w), 0.0, 0.0, dh / f64::from(h), dx, dy],
        );
        let t = ts(m);
        let quality = if self.state.smoothing {
            FilterQuality::Bilinear
        } else {
            FilterQuality::Nearest
        };
        #[allow(clippy::cast_precision_loss)]
        let Some(rect) = Rect::from_xywh(0.0, 0.0, w as f32, h as f32) else {
            return;
        };
        let path = PathBuilder::from_rect(rect);
        let clip = self.state.clip.clone();
        let s = &self.state;
        if s.shadow_color[3] > 0.0
            && (s.shadow_blur > 0.0 || s.shadow_offset[0] != 0.0 || s.shadow_offset[1] != 0.0)
            && let Some(shadow) = self.shadow_of(src, &path, t, quality)
            && let Some(p) = &mut self.pixmap
        {
            p.draw_pixmap(
                0,
                0,
                shadow.as_ref(),
                &tiny_skia::PixmapPaint {
                    blend_mode: self.state.blend,
                    ..tiny_skia::PixmapPaint::default()
                },
                Transform::identity(),
                clip.as_deref(),
            );
        }
        #[allow(clippy::cast_possible_truncation)]
        let paint = Paint {
            shader: Pattern::new(
                src,
                SpreadMode::Pad,
                quality,
                self.state.global_alpha as f32,
                Transform::identity(),
            ),
            blend_mode: self.state.blend,
            anti_alias: true,
            ..Paint::default()
        };
        if let Some(p) = &mut self.pixmap {
            p.fill_path(&path, &paint, FillRule::Winding, t, clip.as_deref());
        }
    }

    /// The image's shadow over the whole canvas: its alpha in the shadow
    /// colour, blurred (a Gaussian of `shadowBlur / 2`) and moved by the
    /// offsets in canvas pixels.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]
    fn shadow_of(&self, src: PixmapRef<'_>, path: &Path, t: Transform, quality: FilterQuality) -> Option<Pixmap> {
        let (w, h) = (self.width, self.height);
        let mut layer = Pixmap::new(w, h)?;
        let paint = Paint {
            shader: Pattern::new(src, SpreadMode::Pad, quality, 1.0, Transform::identity()),
            anti_alias: true,
            ..Paint::default()
        };
        layer.fill_path(path, &paint, FillRule::Winding, t, None);
        let mut alpha: Vec<f32> = layer
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from(c[3]) / 255.0)
            .collect();
        let sigma = self.state.shadow_blur / 2.0;
        if sigma > 0.0 {
            gaussian_blur(&mut alpha, w as usize, h as usize, sigma);
        }
        let [r, g, b, a] = self.state.shadow_color;
        let a = a * self.state.global_alpha as f32;
        let (ox, oy) = (
            self.state.shadow_offset[0].round() as i64,
            self.state.shadow_offset[1].round() as i64,
        );
        let mut out = Pixmap::new(w, h)?;
        let data = out.data_mut();
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let (sx, sy) = (x - ox, y - oy);
                if sx < 0 || sy < 0 || sx >= w as i64 || sy >= h as i64 {
                    continue;
                }
                let k = alpha[(sy * w as i64 + sx) as usize] * a;
                let o = ((y * w as i64 + x) * 4) as usize;
                data[o] = (r * k * 255.0).round() as u8;
                data[o + 1] = (g * k * 255.0).round() as u8;
                data[o + 2] = (b * k * 255.0).round() as u8;
                data[o + 3] = (k * 255.0).round() as u8;
            }
        }
        Some(out)
    }

    /// `createImageData(w, h)`.
    #[must_use]
    pub fn create_image_data(&self, width: u32, height: u32) -> ImageData {
        ImageData::new(width, height)
    }

    /// `getImageData(x, y, w, h)`: straight RGBA; pixels off the canvas are transparent.
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    pub fn get_image_data(&mut self, x: i32, y: i32, width: u32, height: u32) -> ImageData {
        self.rec(
            "getImageData",
            &[
                Arg::N(f64::from(x)),
                Arg::N(f64::from(y)),
                Arg::N(f64::from(width)),
                Arg::N(f64::from(height)),
            ],
        );
        let mut out = ImageData::new(width, height);
        for j in 0..height as i32 {
            for i in 0..width as i32 {
                let (sx, sy) = (x + i, y + j);
                if sx < 0 || sy < 0 {
                    continue;
                }
                let c = self.pixel(sx as u32, sy as u32);
                let o = ((j as u32 * width + i as u32) * 4) as usize;
                out.data[o..o + 4].copy_from_slice(&c);
            }
        }
        out
    }

    /// `putImageData(data, x, y)`: the pixels as they are, ignoring the
    /// transform, alpha, compositing and clip, as in a browser.
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    pub fn put_image_data(&mut self, image: &ImageData, x: i32, y: i32) {
        let label = format!("data:{}x{}:{:08x}", image.width, image.height, fnv1a(&image.data));
        self.rec(
            "putImageData",
            &[Arg::S(&label), Arg::N(f64::from(x)), Arg::N(f64::from(y))],
        );
        let (w, h) = (self.width as i32, self.height as i32);
        let Some(p) = &mut self.pixmap else {
            return;
        };
        let data = p.data_mut();
        for j in 0..image.height as i32 {
            for i in 0..image.width as i32 {
                let (dx, dy) = (x + i, y + j);
                if dx < 0 || dy < 0 || dx >= w || dy >= h {
                    continue;
                }
                let s = ((j as u32 * image.width + i as u32) * 4) as usize;
                let o = ((dy * w + dx) * 4) as usize;
                let c = [image.data[s], image.data[s + 1], image.data[s + 2], image.data[s + 3]];
                data[o..o + 4].copy_from_slice(&premultiply(c));
            }
        }
    }

    // Text

    /// `measureText(text).width`.
    pub fn measure_text(&mut self, text: &str) -> f64 {
        self.rec("measureText", &[Arg::S(text)]);
        self.text_width(text)
    }

    fn text_width(&self, text: &str) -> f64 {
        let spec = &self.state.font;
        if let Some(m) = &self.measure {
            return m(text, spec);
        }
        let Some(font) = self.fonts.pick(spec) else {
            return 0.0;
        };
        #[allow(clippy::cast_possible_truncation)]
        let size = spec.size as f32;
        text.chars()
            .map(|ch| f64::from(font.metrics.advance(font.metrics.glyph(ch), size)))
            .sum()
    }

    /// The text's outline in user space, placed by `textAlign` and `textBaseline`.
    fn text_path(&mut self, text: &str, x: f64, y: f64) -> Option<Path> {
        let width = self.text_width(text);
        let spec = self.state.font.clone();
        let font = self.fonts.pick(&spec)?.clone();
        #[allow(clippy::cast_possible_truncation)]
        let size = spec.size as f32;
        let (ascent, descent) = font.metrics.vertical(size);
        let (ascent, descent) = (f64::from(ascent), f64::from(descent));
        let left = match self.state.text_align.as_str() {
            "center" => x - width / 2.0,
            "right" | "end" => x - width,
            _ => x,
        };
        let baseline = match self.state.text_baseline.as_str() {
            "top" => y + ascent,
            "hanging" => y + ascent * 0.8,
            "middle" => y + (ascent - descent) / 2.0,
            "bottom" | "ideographic" => y - descent,
            _ => y,
        };
        let font_ref = font.font_ref()?;
        let mut scaler = self.scaler.builder(font_ref).size(size).hint(false).build();
        let mut b = PathBuilder::new();
        let mut pen = left;
        for ch in text.chars() {
            let glyph = font.metrics.glyph(ch);
            if let Some(outline) = scaler.scale_outline(glyph) {
                #[allow(clippy::cast_possible_truncation)]
                let at = |p: swash::zeno::Point| ((pen + f64::from(p.x)) as f32, (baseline - f64::from(p.y)) as f32);
                for cmd in outline.path().commands() {
                    match cmd {
                        Command::MoveTo(p) => {
                            let (px, py) = at(p);
                            b.move_to(px, py);
                        }
                        Command::LineTo(p) => {
                            let (px, py) = at(p);
                            b.line_to(px, py);
                        }
                        Command::QuadTo(c, p) => {
                            let (cx, cy) = at(c);
                            let (px, py) = at(p);
                            b.quad_to(cx, cy, px, py);
                        }
                        Command::CurveTo(c1, c2, p) => {
                            let (ax, ay) = at(c1);
                            let (bx, by) = at(c2);
                            let (px, py) = at(p);
                            b.cubic_to(ax, ay, bx, by, px, py);
                        }
                        Command::Close => b.close(),
                    }
                }
            }
            pen += f64::from(font.metrics.advance(glyph, size));
        }
        b.finish()
    }

    pub fn fill_text(&mut self, text: &str, x: f64, y: f64) {
        self.rec("fillText", &[Arg::S(text), Arg::N(x), Arg::N(y)]);
        let Some(path) = self.text_path(text, x, y) else {
            return;
        };
        let style = self.state.fill.clone();
        let Some(paint) = self.paint(&style, true) else {
            return;
        };
        let t = ts(self.state.transform);
        let clip = self.state.clip.clone();
        if let Some(p) = &mut self.pixmap {
            p.fill_path(&path, &paint, FillRule::Winding, t, clip.as_deref());
        }
    }

    pub fn stroke_text(&mut self, text: &str, x: f64, y: f64) {
        self.rec("strokeText", &[Arg::S(text), Arg::N(x), Arg::N(y)]);
        let Some(path) = self.text_path(text, x, y) else {
            return;
        };
        let style = self.state.stroke.clone();
        let Some(paint) = self.paint(&style, true) else {
            return;
        };
        let stroke = self.stroke_settings();
        let t = ts(self.state.transform);
        let clip = self.state.clip.clone();
        if let Some(p) = &mut self.pixmap {
            p.stroke_path(&path, &paint, &stroke, t, clip.as_deref());
        }
    }
}

impl Canvas2d {
    /// Draws the canvas into a HUD batch as hard pixels, without a texture:
    /// each run of equal pixels in a row becomes one rectangle. Its top-left
    /// at (`x`, `y`) CSS pixels, `sx` by `sy` CSS pixels per canvas pixel,
    /// cut to `clip` (`[x, y, w, h]`) when given, times `opacity`. For
    /// pixel art shown scaled up (`image-rendering: pixelated`), which the
    /// HUD's images, sampled linearly, would blur.
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    pub fn draw_to_hud(
        &self,
        hud: &mut crate::ui::hud_2d::Hud2d,
        x: f32,
        y: f32,
        sx: f32,
        sy: f32,
        clip: Option<[f32; 4]>,
        opacity: f32,
    ) {
        if opacity <= 0.0 {
            return;
        }
        let [cx0, cy0, cx1, cy1] = clip.map_or(
            [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY],
            |c| [c[0], c[1], c[0] + c[2], c[1] + c[3]],
        );
        for row in 0..self.height {
            let top = (y + row as f32 * sy).max(cy0);
            let bottom = (y + (row + 1) as f32 * sy).min(cy1);
            if bottom <= top {
                continue;
            }
            let mut col = 0;
            while col < self.width {
                let c = self.pixel(col, row);
                let mut end = col + 1;
                while end < self.width && self.pixel(end, row) == c {
                    end += 1;
                }
                if c[3] > 0 {
                    let left = (x + col as f32 * sx).max(cx0);
                    let right = (x + end as f32 * sx).min(cx1);
                    if right > left {
                        let f = |v: u8| f32::from(v) / 255.0;
                        hud.rect(
                            left,
                            top,
                            right - left,
                            bottom - top,
                            [f(c[0]), f(c[1]), f(c[2]), f(c[3]) * opacity],
                        );
                    }
                }
                col = end;
            }
        }
    }
}

impl CanvasImageSource for Canvas2d {
    fn pixels(&self) -> Option<PixmapRef<'_>> {
        self.pixmap.as_ref().map(Pixmap::as_ref)
    }
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// A separable Gaussian blur of a single channel, `sigma` pixels, edges transparent.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]
fn gaussian_blur(data: &mut [f32], w: usize, h: usize, sigma: f64) {
    let radius = (sigma * 3.0).ceil() as i64;
    #[allow(clippy::cast_precision_loss)]
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32)
        .collect();
    let sum: f32 = kernel.iter().sum();
    let kernel: Vec<f32> = kernel.iter().map(|k| k / sum).collect();
    let mut tmp = vec![0.0f32; data.len()];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (k, weight) in kernel.iter().enumerate() {
                let sx = x as i64 + k as i64 - radius;
                if sx >= 0 && (sx as usize) < w {
                    acc += data[y * w + sx as usize] * weight;
                }
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (k, weight) in kernel.iter().enumerate() {
                let sy = y as i64 + k as i64 - radius;
                if sy >= 0 && (sy as usize) < h {
                    acc += tmp[sy as usize * w + x] * weight;
                }
            }
            data[y * w + x] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(c: &Canvas2d, f: impl Fn([u8; 4]) -> bool) -> usize {
        let mut n = 0;
        for y in 0..c.height() {
            for x in 0..c.width() {
                if f(c.pixel(x, y)) {
                    n += 1;
                }
            }
        }
        n
    }

    #[test]
    fn whole_pixel_rects_are_hard() {
        let mut c = Canvas2d::new(8, 8);
        c.set_fill_style("#ff0000");
        c.fill_rect(2.0, 3.0, 4.0, 2.0);
        for y in 0..8 {
            for x in 0..8 {
                let inside = (2..6).contains(&x) && (3..5).contains(&y);
                assert_eq!(c.pixel(x, y), if inside { [255, 0, 0, 255] } else { [0; 4] }, "{x},{y}");
            }
        }
        c.clear_rect(3.0, 3.0, 1.0, 1.0);
        assert_eq!(c.pixel(3, 3), [0; 4]);
    }

    #[test]
    fn nearest_scaling_keeps_pixel_art_hard() {
        let mut art = Canvas2d::new(2, 2);
        art.set_fill_style("#fff");
        art.fill_rect(0.0, 0.0, 1.0, 1.0);
        art.set_fill_style("#00f");
        art.fill_rect(1.0, 1.0, 1.0, 1.0);
        let mut big = Canvas2d::new(8, 8);
        big.set_image_smoothing_enabled(false);
        big.draw_image_scaled(&art, 0.0, 0.0, 8.0, 8.0);
        for y in 0..8 {
            for x in 0..8 {
                let want = match (x < 4, y < 4) {
                    (true, true) => [255, 255, 255, 255],
                    (false, false) => [0, 0, 255, 255],
                    _ => [0; 4],
                };
                assert_eq!(big.pixel(x, y), want, "{x},{y}");
            }
        }
        // Smoothed, the middle blends
        let mut soft = Canvas2d::new(8, 8);
        soft.draw_image_scaled(&art, 0.0, 0.0, 8.0, 8.0);
        let mid = soft.pixel(3, 3);
        assert!(mid[3] > 0 && mid != [255, 255, 255, 255], "{mid:?}");
    }

    #[test]
    fn circles_fill_their_area_and_strokes_their_width() {
        let mut c = Canvas2d::new(64, 64);
        c.set_fill_style("#000");
        c.begin_path();
        c.arc(32.0, 32.0, 20.0, 0.0, std::f64::consts::TAU, false);
        c.fill();
        let n = count(&c, |p| p[3] >= 128);
        let area = std::f64::consts::PI * 400.0;
        #[allow(clippy::cast_precision_loss)]
        let err = (n as f64 - area).abs() / area;
        assert!(err < 0.02, "{n} vs {area}");

        let mut s = Canvas2d::new(40, 20);
        s.set_line_width(4.0);
        s.begin_path();
        s.move_to(5.0, 10.0);
        s.line_to(35.0, 10.0);
        s.stroke();
        assert_eq!(count(&s, |p| p[3] == 255), 30 * 4);
        // Dashed: half of it
        let mut d = Canvas2d::new(40, 20);
        d.set_line_width(4.0);
        d.set_line_dash(&[5.0, 5.0]);
        d.begin_path();
        d.move_to(5.0, 10.0);
        d.line_to(35.0, 10.0);
        d.stroke();
        assert_eq!(count(&d, |p| p[3] == 255), 15 * 4);
        // The width follows the transform
        let mut t = Canvas2d::new(40, 20);
        t.scale(2.0, 2.0);
        t.set_line_width(2.0);
        t.begin_path();
        t.move_to(2.5, 5.0);
        t.line_to(17.5, 5.0);
        t.stroke();
        assert_eq!(count(&t, |p| p[3] == 255), 30 * 4);
    }

    #[test]
    fn transforms_clips_alpha_and_compositing() {
        let mut c = Canvas2d::new(10, 10);
        c.translate(5.0, 5.0);
        c.rotate(std::f64::consts::FRAC_PI_2);
        c.set_fill_style("#0f0");
        // (0..3, 0..1) turned a quarter: x 4..5, y 5..8
        c.fill_rect(0.0, 0.0, 3.0, 1.0);
        assert_eq!(count(&c, |p| p[3] == 255), 3);
        assert_eq!(c.pixel(4, 6), [0, 255, 0, 255]);

        let mut k = Canvas2d::new(10, 10);
        k.begin_path();
        k.rect(0.0, 0.0, 5.0, 10.0);
        k.save();
        k.clip();
        k.set_fill_style("#fff");
        k.fill_rect(0.0, 0.0, 10.0, 10.0);
        k.restore();
        assert_eq!(count(&k, |p| p[3] == 255), 50);
        k.set_global_alpha(0.5);
        k.set_fill_style("#000");
        k.fill_rect(5.0, 0.0, 1.0, 1.0);
        assert_eq!(k.pixel(5, 0)[3], 128);
        k.set_global_alpha(1.0);
        // source-in: only where there is something
        k.set_global_composite_operation("source-in");
        k.set_fill_style("#f00");
        k.fill_rect(0.0, 0.0, 1.0, 1.0);
        assert_eq!(k.pixel(0, 0), [255, 0, 0, 255]);
        k.fill_rect(9.0, 9.0, 1.0, 1.0);
        assert_eq!(k.pixel(9, 9), [0; 4]);
    }

    #[test]
    fn gradients_image_data_and_shadows() {
        let mut c = Canvas2d::new(20, 1);
        let mut g = c.create_linear_gradient(0.0, 0.0, 20.0, 0.0);
        g.add_color_stop(0.0, "#000000");
        g.add_color_stop(1.0, "#ffffff");
        c.set_fill_gradient(&g);
        c.fill_rect(0.0, 0.0, 20.0, 1.0);
        let row: Vec<u8> = (0..20).map(|x| c.pixel(x, 0)[0]).collect();
        assert!(
            row.windows(2).all(|w| w[0] <= w[1]) && row[0] < 20 && row[19] > 235,
            "{row:?}"
        );

        let mut d = Canvas2d::new(3, 2);
        let mut img = d.create_image_data(3, 2);
        img.data[4..8].copy_from_slice(&[10, 200, 30, 255]);
        d.put_image_data(&img, 0, 0);
        assert_eq!(d.get_image_data(0, 0, 3, 2), img);

        let mut dot = Canvas2d::new(4, 4);
        dot.set_fill_style("#fff");
        dot.fill_rect(0.0, 0.0, 4.0, 4.0);
        let mut s = Canvas2d::new(16, 16);
        s.set_shadow_color("rgba(0, 0, 0, 1)");
        s.set_shadow_offset_x(4.0);
        s.set_shadow_offset_y(4.0);
        s.set_shadow_blur(0.0001);
        s.draw_image(&dot, 2.0, 2.0);
        assert_eq!(s.pixel(3, 3), [255, 255, 255, 255]);
        assert_eq!(s.pixel(8, 8)[..3], [0, 0, 0]);
        assert!(s.pixel(8, 8)[3] > 200);
        assert_eq!(s.pixel(12, 12)[3], 0);
    }

    #[test]
    fn records_calls_as_bits() {
        let mut c = Canvas2d::new(4, 4);
        c.record(true);
        c.set_fill_style("#123456");
        c.fill_rect(0.5, 1.0, 2.0, 3.0);
        c.set_line_dash(&[2.0, 2.0]);
        let calls = c.take_calls();
        assert_eq!(calls[0], ["fillStyle", "#123456"]);
        assert_eq!(calls[1][0], "fillRect");
        assert_eq!(calls[1][1], "3fe0000000000000");
        assert_eq!(calls[2], ["setLineDash", "4000000000000000", "4000000000000000"]);
    }

    #[test]
    fn colours_and_fonts_parse() {
        assert_eq!(parse_css_color("#fff"), Some([1.0; 4]));
        assert_eq!(parse_css_color("rgba(255,255,255,0.45)"), Some([1.0, 1.0, 1.0, 0.45]));
        assert_eq!(parse_css_color("rgb(10, 11, 14)").map(|c| c[3]), Some(1.0));
        assert_eq!(parse_css_color("nonsense"), None);
        let f = FontSpec::parse("600 20px \"Game Font\", monospace").unwrap();
        assert_eq!(f.weight, 600);
        assert_eq!(f.size, 20.0);
        assert_eq!(f.families, ["game font", "monospace"]);
        assert_eq!(FontSpec::parse("9px ui-monospace, monospace").unwrap().weight, 400);
        assert!(FontSpec::parse("bold").is_none());
    }

    /// Text draws in the font's glyphs (needs a TrueType file:
    /// `SHAGGER_TEST_FONT`, or DejaVu Sans Mono where the system has it).
    #[test]
    fn text_draws_glyphs() {
        let path = std::env::var("SHAGGER_TEST_FONT")
            .unwrap_or_else(|_| "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf".into());
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let mut c = Canvas2d::new(60, 30);
        c.fonts.add(CanvasFont::from_bytes("mono", 400, bytes).unwrap());
        c.set_font("20px mono");
        let w = c.measure_text("HI");
        assert!(w > 15.0 && w < 30.0, "{w}");
        c.set_fill_style("#000");
        c.set_text_baseline("top");
        c.fill_text("HI", 2.0, 2.0);
        let ink = count(&c, |p| p[3] > 128);
        assert!(ink > 40, "{ink}");
        // Nothing above the top
        assert_eq!((0..60).filter(|&x| c.pixel(x, 0)[3] > 0).count(), 0);
        // Centred text sits round its x
        let mut m = Canvas2d::new(60, 30);
        m.fonts = c.fonts.clone();
        m.set_font("20px mono");
        m.set_text_align("center");
        m.set_text_baseline("middle");
        m.fill_text("I", 30.0, 15.0);
        let xs: Vec<u32> = (0..60).filter(|&x| (0..30).any(|y| m.pixel(x, y)[3] > 128)).collect();
        let mid = f64::from(xs[0] + xs[xs.len() - 1]) / 2.0;
        assert!((mid - 30.0).abs() < 2.0, "{xs:?}");
    }
}
