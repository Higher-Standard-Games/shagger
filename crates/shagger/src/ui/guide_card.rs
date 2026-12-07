//! SHAG `src/engine/ui/GuideCard.ts`: guide cards. A bobbing pixel hand
//! that points at the thing to use, joined by a dotted line to a big pixel
//! card that says what to do (a key cap or a mouse button, and a short
//! line). One card at a time; it fades in, holds, and fades out. Used for
//! tutorials and live help.
//!
//! Generic: the game says what a card reads ([`Guide`]) and, each frame,
//! where its pointer goes ([`GuideTarget`]: a screen point, an element's
//! box, or a direction off screen). Colours and sizes are
//! [`GuideStyle`] (SHAG's `--guide-*` variables with their neutral grey
//! defaults). Nothing shows until a game makes a `GuideLayer` and calls
//! `show`.
//!
//! What changed (SHAG's is DOM: a card element, an SVG line and a pointer
//! canvas): the layer keeps the state SHAG writes into those elements
//! (opacity, the card's `bottom`, the pointer's place and turn, the line's
//! ends, what the card holds), and [`GuideLayer::draw_hud`] draws it into a
//! [`Hud2d`] at SHAG's CSS sizes ([`GuideLayer::card_size`] lays the card
//! out). `update` takes the window's size and the card's (SHAG reads them
//! from the page); an element target is its box on screen. The game calls
//! [`GuideLayer::dismiss`] when the card is clicked or tapped. The pointer
//! and the card's pictures are `Canvas2d`s drawn as SHAG draws them.

use std::f64::consts::PI;

use shagger_shared::js::{js_atan2, js_cos, js_hypot, js_max, js_min, js_number_to_string, js_round, js_sin};

use crate::ui::canvas2d::{Canvas2d, parse_css_color};
use crate::ui::hud_2d::{FontId, Hud2d, TextStyle};

/// `GuideMouse`: the mouse button a card shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuideMouse {
    Left,
    Right,
}

/// `Guide`: what a card reads.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Guide {
    /// Stable id: showing the same id again only refreshes the hold.
    pub id: String,
    /// The line, short (the card is big).
    pub text: String,
    /// A quieter second line (where, how far).
    pub sub: Option<String>,
    /// Key caps, in order ("Q", "E", "Shift").
    pub keys: Vec<String>,
    pub mouse: Option<GuideMouse>,
    /// The line on a touch screen (keys and the mouse are not drawn there).
    pub touch_text: Option<String>,
    /// No pointer for this card, even with a target.
    pub no_pointer: bool,
}

/// `GuideTarget`: where the pointer goes this frame (CSS pixels of the viewport).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GuideTarget {
    Point {
        x: f64,
        y: f64,
    },
    /// An element's box on screen (`getBoundingClientRect`).
    Element {
        left: f64,
        top: f64,
        width: f64,
        height: f64,
    },
    /// Off screen that way: a unit direction on the screen (y down).
    Edge {
        dx: f64,
        dy: f64,
    },
}

/// `GuideLayerOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GuideLayerOptions {
    /// Space kept free at the bottom of the screen (an action bar), CSS pixels. Default 120.
    pub bottom: Option<f64>,
    /// Touch screen: tap icons and `touch_text` (SHAG asks `(pointer: coarse)`). Default false.
    pub touch: Option<bool>,
    /// Seconds a fade takes. Default 0.35.
    pub fade: Option<f64>,
}

/// SHAG's `--guide-*` colours (CSS colours) and text size.
#[derive(Debug, Clone, PartialEq)]
pub struct GuideStyle {
    pub panel: String,
    pub text: String,
    pub ink: String,
    pub edge: String,
    pub pin: String,
    pub key: String,
    pub key_lo: String,
    pub key_hi: String,
    pub dim: String,
    pub lit: String,
    /// `--guide-size`, pixels.
    pub size: f64,
}

impl Default for GuideStyle {
    fn default() -> Self {
        Self {
            panel: "#2b2b2b".into(),
            text: "#e8e8e8".into(),
            ink: "#111111".into(),
            edge: "#4a4a4a".into(),
            pin: "rgba(232, 232, 232, 0.35)".into(),
            key: "#d0d0d0".into(),
            key_lo: "#8a8a8a".into(),
            key_hi: "#f2f2f2".into(),
            dim: "#9a9a9a".into(),
            lit: "#4f8f88".into(),
            size: 26.0,
        }
    }
}

/// A hand pointing up, 16 by 16: X ink, o fill, O shade. Drawn flipped to point down.
pub const HAND: [&str; 16] = [
    "......XX........",
    ".....XooX.......",
    ".....XooX.......",
    ".....XooX.......",
    ".....XooXXX.....",
    ".....XooXooXXX..",
    "..XX.XooXooXooX.",
    ".XooXXooXooXooXX",
    ".XoooXoooooooXoX",
    "..XooXooooooooOX",
    "..XoooooooooooOX",
    "...XooooooooooX.",
    "....XoooooooooX.",
    "....XooooooooX..",
    ".....XooooooX...",
    ".....XXXXXXXX...",
];

/// An arrow pointing right, 16 by 16, for a target off screen.
pub const ARROW: [&str; 16] = [
    "................",
    "........XX......",
    "........XoX.....",
    "........XooX....",
    "........XoooX...",
    "XXXXXXXXXooooX..",
    "XoooooooooooooX.",
    "XoooooooooooooOX",
    "XoooooooooooooOX",
    "XOOOOOOOOOoooOX.",
    "XXXXXXXXXoooOX..",
    "........XooOX...",
    "........XoOX....",
    "........XOX.....",
    "........XX......",
    "................",
];

/// A mouse, 12 by 16: L the lit button side, l the other.
pub const MOUSE: [&str; 16] = [
    "..XXXXXXXX..",
    ".XLLLLXllllX",
    "XLLLLLXlllll",
    "XLLLLLXlllll",
    "XLLLLLXlllll",
    "XXXXXXXXXXXX",
    "XoooooooooOX",
    "XoooooooooOX",
    "XoooooooooOX",
    "XoooooooooOX",
    "XoooooooooOX",
    "XoooooooooOX",
    ".XoooooooOX.",
    ".XooooooOOX.",
    "..XOOOOOOX..",
    "...XXXXXX...",
];

/// The phase of the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Off,
    In,
    Hold,
    Out,
}

/// The pointer's picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointerShape {
    Down,
    Up,
    Edge,
}

/// One part of the card's icon.
pub enum CardIcon {
    /// A small pixel picture (`ui-guide__glyph`, 36 x 48 on screen): the
    /// mouse, or a hand on touch screens.
    Glyph(Box<Canvas2d>),
    /// The gap between key caps when there are more than two.
    Or,
    /// A key cap and its label.
    Key(String),
}

/// What the card holds (SHAG's `drawCard`).
#[derive(Default)]
pub struct CardContent {
    pub icon: Vec<CardIcon>,
    pub text: String,
    pub sub: Option<String>,
}

/// The pointer as SHAG places it: its box's top-left (rounded) and its turn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointerPlace {
    pub left: f64,
    pub top: f64,
    pub shape: PointerShape,
    /// Degrees, for the edge arrow.
    pub angle: f64,
}

/// The pointer's box on screen, CSS pixels.
pub const POINTER_SIZE: f64 = 48.0;

/// `onDismiss`.
pub type OnDismiss = Box<dyn FnMut(&str)>;

/// `GuideLayer`.
pub struct GuideLayer {
    /// Called when the player clicks or taps a card away.
    pub on_dismiss: Option<OnDismiss>,
    pub style: GuideStyle,
    /// Canvases made from now on keep a call log (`Canvas2d::record`).
    pub record: bool,
    pub touch: bool,
    guide: Option<Guide>,
    phase: Phase,
    alpha: f64,
    hold: Option<f64>,
    time: f64,
    bottom: f64,
    drawn_pointer: Option<PointerShape>,
    fade_seconds: f64,
    pointer: Canvas2d,
    card: CardContent,
    /// `root.hidden`.
    pub hidden: bool,
    /// `root.style.opacity`, once set.
    pub opacity: Option<f64>,
    /// The card's `bottom`, CSS pixels, once set.
    pub card_bottom: Option<f64>,
    /// The pointer as last placed (kept while it is hidden, as its style keeps it).
    pub pointer_place: Option<PointerPlace>,
    /// Whether the pointer shows (`display: block` or `none`), once set.
    pub pointer_display: Option<bool>,
    /// The dotted line's ends `[x1, y1, x2, y2]` (whole pixels) as last written.
    pub line_ends: Option<[f64; 4]>,
    /// Whether the line shows, once set.
    pub line_display: Option<bool>,
}

impl GuideLayer {
    #[must_use]
    pub fn new(options: GuideLayerOptions) -> Self {
        Self {
            on_dismiss: None,
            style: GuideStyle::default(),
            record: false,
            touch: options.touch.unwrap_or(false),
            guide: None,
            phase: Phase::Off,
            alpha: 0.0,
            hold: None,
            time: 0.0,
            bottom: options.bottom.unwrap_or(120.0),
            drawn_pointer: None,
            fade_seconds: options.fade.unwrap_or(0.35),
            pointer: Canvas2d::new(16, 16),
            card: CardContent::default(),
            hidden: true,
            opacity: None,
            card_bottom: None,
            pointer_place: None,
            pointer_display: None,
            line_ends: None,
            line_display: None,
        }
    }

    /// `shownId`: the card shown or fading in.
    #[must_use]
    pub fn shown_id(&self) -> Option<&str> {
        match self.phase {
            Phase::In | Phase::Hold => self.guide.as_ref().map(|g| g.id.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn visible(&self) -> bool {
        self.phase != Phase::Off
    }

    #[must_use]
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// The pointer's canvas (16 x 16).
    pub fn pointer_canvas(&mut self) -> &mut Canvas2d {
        &mut self.pointer
    }

    /// What the card holds.
    #[must_use]
    pub fn card(&self) -> &CardContent {
        &self.card
    }

    pub fn card_mut(&mut self) -> &mut CardContent {
        &mut self.card
    }

    /// `setBottom`: space to keep free at the bottom (an action bar's height).
    pub fn set_bottom(&mut self, px: f64) {
        self.bottom = px;
    }

    /// Show a card, holding it `hold` seconds before it fades (`None`:
    /// until `hide`; SHAG's default is 8). The same id again refreshes the
    /// hold and the words.
    pub fn show(&mut self, guide: Guide, hold: Option<f64>) {
        let same =
            self.guide.as_ref().is_some_and(|g| g.id == guide.id) && matches!(self.phase, Phase::In | Phase::Hold);
        self.guide = Some(guide);
        self.hold = hold;
        if !same {
            self.phase = Phase::In;
            self.time = 0.0;
        }
        self.draw_card();
        self.hidden = false;
    }

    /// Fade the card out.
    pub fn hide(&mut self) {
        if matches!(self.phase, Phase::Off | Phase::Out) {
            return;
        }
        self.phase = Phase::Out;
    }

    /// Put it away at once (no fade).
    pub fn clear(&mut self) {
        self.phase = Phase::Off;
        self.alpha = 0.0;
        self.guide = None;
        self.hidden = true;
    }

    /// The card was clicked or tapped away (SHAG's `pointerup` on it).
    pub fn dismiss(&mut self) {
        let id = self.guide.as_ref().map(|g| g.id.clone());
        self.hide();
        if let (Some(id), Some(f)) = (id, &mut self.on_dismiss)
            && !id.is_empty()
        {
            f(&id);
        }
    }

    /// Each frame: fade, bob, and put the pointer on the target. `view` is
    /// the window's size and `card` the card's ([`Self::card_size`]), CSS pixels.
    pub fn update(&mut self, dt: f64, target: Option<GuideTarget>, view: [f64; 2], card: [f64; 2]) {
        if self.phase == Phase::Off {
            return;
        }
        self.time += dt;
        let step = dt / js_max(0.01, self.fade_seconds);
        match self.phase {
            Phase::In => {
                self.alpha = js_min(1.0, self.alpha + step);
                if self.alpha >= 1.0 {
                    self.phase = Phase::Hold;
                }
            }
            Phase::Hold => {
                if let Some(hold) = &mut self.hold {
                    *hold -= dt;
                    if *hold <= 0.0 {
                        self.phase = Phase::Out;
                    }
                }
            }
            Phase::Out => {
                self.alpha = js_max(0.0, self.alpha - step);
                if self.alpha <= 0.0 {
                    self.clear();
                    return;
                }
            }
            Phase::Off => {}
        }
        self.opacity = Some(self.alpha);
        // The card slides up a little as it comes in
        let rise = js_round((1.0 - self.alpha) * 18.0);
        self.card_bottom = Some(self.bottom + 16.0 - rise);
        let no_pointer = self.guide.as_ref().is_some_and(|g| g.no_pointer);
        self.place(if no_pointer { None } else { target }, view, card);
    }

    /// The card's box on screen: centred, `bottom` up from the window's foot.
    #[must_use]
    pub fn card_rect(&self, view: [f64; 2], card: [f64; 2]) -> [f64; 4] {
        let bottom = view[1] - self.card_bottom.unwrap_or(0.0);
        [view[0] / 2.0 - card[0] / 2.0, bottom - card[1], card[0], card[1]]
    }

    #[allow(clippy::too_many_lines)]
    fn place(&mut self, target: Option<GuideTarget>, view: [f64; 2], card: [f64; 2]) {
        let [w, h] = view;
        let Some(target) = target else {
            self.pointer_display = Some(false);
            self.line_display = Some(false);
            return;
        };
        let (x, y);
        let mut shape = PointerShape::Down;
        let mut angle = 0.0;
        match target {
            GuideTarget::Element {
                left,
                top,
                width,
                height,
            } => {
                if width == 0.0 && height == 0.0 {
                    self.place(None, view, card);
                    return;
                }
                x = left + width / 2.0;
                // Point down at its top, or up at its bottom when it sits high on the screen
                if top > 90.0 {
                    y = top - 4.0;
                } else {
                    y = top + height + 4.0;
                    shape = PointerShape::Up;
                }
            }
            GuideTarget::Point { x: px, y: py } => {
                x = px;
                y = py;
                if y < 90.0 {
                    shape = PointerShape::Up;
                }
            }
            GuideTarget::Edge { dx, dy } => {
                // Off screen: an arrow on the edge, that way from the middle
                let len = js_hypot(&[dx, dy]);
                let len = if len == 0.0 || len.is_nan() { 1.0 } else { len };
                let dx = dx / len;
                let dy = dy / len;
                let margin = 46.0;
                let sx = if dx != 0.0 && !dx.is_nan() {
                    (w / 2.0 - margin) / dx.abs()
                } else {
                    f64::INFINITY
                };
                let sy = if dy != 0.0 && !dy.is_nan() {
                    (h / 2.0 - margin) / dy.abs()
                } else {
                    f64::INFINITY
                };
                let s = js_min(sx, sy);
                x = w / 2.0 + dx * s;
                y = h / 2.0 + dy * s;
                shape = PointerShape::Edge;
                // Snapped to eighths, so the pixel arrow stays clean
                angle = js_round(js_atan2(dy, dx) / (PI / 4.0)) * 45.0;
            }
        }
        let bob = js_round(js_sin(self.time * 4.2).abs() * 8.0);
        let size = POINTER_SIZE;
        let (mut left, mut top) = match shape {
            PointerShape::Down => (x - size * 0.42, y - size - bob),
            PointerShape::Up => (x - size * 0.42, y + bob),
            PointerShape::Edge => {
                let ex = js_cos((angle * PI) / 180.0);
                let ey = js_sin((angle * PI) / 180.0);
                (x - size / 2.0 - ex * bob, y - size / 2.0 - ey * bob)
            }
        };
        left = js_max(2.0, js_min(w - size - 2.0, left));
        top = js_max(2.0, js_min(h - size - 2.0, top));
        self.draw_pointer(shape);
        self.pointer_display = Some(true);
        self.pointer_place = Some(PointerPlace {
            left: js_round(left),
            top: js_round(top),
            shape,
            angle,
        });
        // The line: from the card's nearest edge to the hand's wrist
        let [cl, ct, cw, ch] = self.card_rect(view, card);
        let (cr, cb) = (cl + cw, ct + ch);
        let wrist_x = if shape == PointerShape::Edge {
            left + size / 2.0
        } else {
            left + size * 0.55
        };
        let wrist_y = match shape {
            PointerShape::Down => top + 4.0,
            PointerShape::Up => top + size - 4.0,
            PointerShape::Edge => top + size / 2.0,
        };
        let from_x = js_max(cl + 12.0, js_min(cr - 12.0, wrist_x));
        let from_y = if wrist_y < ct {
            ct
        } else if wrist_y > cb {
            cb
        } else {
            ct
        };
        let hidden = js_hypot(&[wrist_x - from_x, wrist_y - from_y]) < 24.0 || (wrist_y >= ct && wrist_y <= cb);
        let ends = [js_round(from_x), js_round(from_y), js_round(wrist_x), js_round(wrist_y)];
        self.line_display = Some(!hidden);
        self.line_ends = Some(ends);
    }

    fn draw_pointer(&mut self, shape: PointerShape) {
        if self.drawn_pointer == Some(shape) {
            return;
        }
        self.drawn_pointer = Some(shape);
        self.pointer.clear_rect(0.0, 0.0, 16.0, 16.0);
        let art: &[&str] = if shape == PointerShape::Edge { &ARROW } else { &HAND };
        let flip = shape == PointerShape::Down;
        let palette = self.palette();
        paint(&mut self.pointer, art, flip, &palette, false);
    }

    fn palette(&self) -> Palette {
        Palette {
            ink: self.style.ink.clone(),
            fill: self.style.text.clone(),
            shade: self.style.dim.clone(),
            lit: self.style.lit.clone(),
        }
    }

    fn glyph(&self, art: &[&str], mirror: bool, mouse: bool) -> Canvas2d {
        #[allow(clippy::cast_possible_truncation)]
        let mut canvas = Canvas2d::new(art[0].len() as u32, art.len() as u32);
        canvas.record(self.record);
        paint(&mut canvas, art, false, &self.palette(), mirror && mouse);
        canvas
    }

    fn draw_card(&mut self) {
        let Some(g) = self.guide.clone() else {
            return;
        };
        let mut icon = Vec::new();
        if self.touch {
            if !g.keys.is_empty() || g.mouse.is_some() {
                icon.push(CardIcon::Glyph(Box::new(self.glyph(&HAND, false, false))));
            }
        } else {
            if let Some(m) = g.mouse {
                icon.push(CardIcon::Glyph(Box::new(self.glyph(
                    &MOUSE,
                    m == GuideMouse::Right,
                    true,
                ))));
            }
            for (i, key) in g.keys.iter().enumerate() {
                if i > 0 && g.keys.len() > 2 {
                    icon.push(CardIcon::Or);
                }
                icon.push(CardIcon::Key(key.clone()));
            }
        }
        let text = match (&g.touch_text, self.touch) {
            (Some(t), true) if !t.is_empty() => t.clone(),
            _ => g.text.clone(),
        };
        self.card = CardContent {
            icon,
            text,
            sub: g.sub.clone().filter(|s| !s.is_empty()),
        };
    }

    /// Lays the card out at SHAG's CSS sizes in a `view`-sized window and
    /// returns its size (for `update`).
    #[must_use]
    pub fn card_size(&self, hud: &Hud2d, view: [f64; 2], font: FontId) -> [f64; 2] {
        let l = self.card_layout(hud, view, font);
        [l.width, l.height]
    }

    #[allow(clippy::cast_possible_truncation)]
    fn card_layout(&self, hud: &Hud2d, view: [f64; 2], font: FontId) -> CardLayout {
        let s = &self.style;
        let text_style = TextStyle::new(font, s.size as f32, [1.0; 4]);
        let sub_style = TextStyle::new(font, (s.size * 0.72) as f32, [1.0; 4]);
        let key_style = TextStyle::new(font, 22.0, [1.0; 4]);
        let or_style = TextStyle::new(font, 18.0, [1.0; 4]);
        // The icon: items 6 apart, centred on the tallest
        let mut items = Vec::new();
        let mut icon_w = 0.0;
        let mut icon_h: f64 = 0.0;
        for item in &self.card.icon {
            let (w, h) = match item {
                CardIcon::Glyph(_) => (36.0, 48.0),
                CardIcon::Or => (f64::from(hud.measure(" ", &or_style)), 18.0),
                CardIcon::Key(k) => ((f64::from(hud.measure(k, &key_style)) + 16.0 + 6.0).max(40.0), 40.0),
            };
            if !items.is_empty() {
                icon_w += 6.0;
            }
            items.push((icon_w, w, h));
            icon_w += w;
            icon_h = icon_h.max(h);
        }
        let min_w = 380f64.min(0.86 * view[0]);
        let max_w = 620f64.min(0.92 * view[0]);
        let chrome = 16.0 + 20.0 + 6.0 + if items.is_empty() { 0.0 } else { icon_w + 16.0 };
        let room = (max_w - chrome).max(0.0);
        let wrap = |text: &str, style: &TextStyle| -> Vec<(String, f64)> {
            let mut lines = Vec::new();
            let mut line = String::new();
            for word in text.split_whitespace() {
                let next = if line.is_empty() {
                    word.to_string()
                } else {
                    format!("{line} {word}")
                };
                if !line.is_empty() && f64::from(hud.measure(&next, style)) > room {
                    lines.push(std::mem::replace(&mut line, word.to_string()));
                } else {
                    line = next;
                }
            }
            if !line.is_empty() || lines.is_empty() {
                lines.push(line);
            }
            lines
                .into_iter()
                .map(|l| {
                    let w = f64::from(hud.measure(&l, style));
                    (l, w)
                })
                .collect()
        };
        let text = wrap(&self.card.text, &text_style);
        let sub = self
            .card
            .sub
            .as_deref()
            .map(|t| wrap(t, &sub_style))
            .unwrap_or_default();
        let text_lh = s.size * 1.15;
        let sub_lh = s.size * 0.72 * 1.2;
        let words_w = text.iter().chain(&sub).map(|l| l.1).fold(0.0, f64::max);
        let words_h = text.len() as f64 * text_lh
            + if sub.is_empty() {
                0.0
            } else {
                4.0 + sub.len() as f64 * sub_lh
            };
        let width = (chrome + words_w).clamp(min_w.min(max_w), max_w);
        let content_h = icon_h.max(words_h);
        CardLayout {
            width,
            height: content_h + 28.0 + 6.0,
            items,
            icon_h,
            icon_w,
            words_h,
            text,
            sub,
            text_lh,
            sub_lh,
        }
    }

    /// Draws the layer into a HUD batch in a `view`-sized window, text in
    /// `font` (SHAG's `--guide-font`; key caps at 700 weight).
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn draw_hud(&self, hud: &mut Hud2d, view: [f64; 2], font: FontId) {
        if self.hidden || self.phase == Phase::Off {
            return;
        }
        let a = self.opacity.unwrap_or(0.0) as f32;
        if a <= 0.0 {
            return;
        }
        let c = |css: &str| {
            let mut v = parse_css_color(css).unwrap_or([0.0, 0.0, 0.0, 1.0]);
            v[3] *= a;
            v
        };
        let s = &self.style;
        let l = self.card_layout(hud, view, font);
        let [x, y, w, h] = self.card_rect(view, [l.width, l.height]);
        // The dotted line under the card and pointer: ink, then paper
        if let (Some(true), Some([x1, y1, x2, y2])) = (self.line_display, self.line_ends) {
            dashed(hud, [x1, y1], [x2, y2], 6.0, c(&s.ink));
            dashed(hud, [x1, y1], [x2, y2], 3.0, c(&s.text));
        }
        // The pointer: 16 x 16 art over 48 px, turned round its centre
        if let (Some(true), Some(p)) = (self.pointer_display, self.pointer_place) {
            let k = POINTER_SIZE / 16.0;
            let (cx, cy) = (p.left + POINTER_SIZE / 2.0, p.top + POINTER_SIZE / 2.0);
            let (sa, ca) = (js_sin(p.angle * PI / 180.0), js_cos(p.angle * PI / 180.0));
            for py in 0..16u32 {
                for px in 0..16u32 {
                    let colour = self.pointer.pixel(px, py);
                    if colour[3] == 0 {
                        continue;
                    }
                    let f = |v: u8| f32::from(v) / 255.0;
                    let col = [f(colour[0]), f(colour[1]), f(colour[2]), f(colour[3]) * a];
                    let corner = |u: f64, v: f64| {
                        let (dx, dy) = (p.left + u * k - cx, p.top + v * k - cy);
                        [(cx + dx * ca - dy * sa) as f32, (cy + dx * sa + dy * ca) as f32]
                    };
                    let (u, v) = (f64::from(px), f64::from(py));
                    let pts = [
                        corner(u, v),
                        corner(u + 1.0, v),
                        corner(u + 1.0, v + 1.0),
                        corner(u, v + 1.0),
                    ];
                    hud.polygon_hard(&pts, &[col; 4]);
                }
            }
        }
        // The card: drop, panel, pin, panel and edge rings, border
        let (fx, fy, fw, fh) = (x as f32, y as f32, w as f32, h as f32);
        hud.rect(fx, fy + 4.0, fw, fh, c(&s.ink));
        hud.rect(fx, fy, fw, fh, c(&s.panel));
        hud.outline(fx + 7.0, fy + 7.0, fw - 14.0, fh - 14.0, 1.0, c(&s.pin));
        hud.outline(fx + 3.0, fy + 3.0, fw - 6.0, fh - 6.0, 2.0, c(&s.edge));
        hud.outline(fx, fy, fw, fh, 3.0, c(&s.ink));
        let content_top = y + 3.0 + 14.0;
        let content_h = h - 34.0;
        let mut cx = x + 3.0 + 16.0;
        if !l.items.is_empty() {
            let icon_top = content_top + (content_h - l.icon_h) / 2.0;
            for (item, (ix, iw, ih)) in self.card.icon.iter().zip(&l.items) {
                let ix = cx + ix;
                let iy = icon_top + (l.icon_h - ih) / 2.0;
                match item {
                    CardIcon::Glyph(canvas) => canvas.draw_to_hud(hud, ix as f32, iy as f32, 3.0, 3.0, None, a),
                    CardIcon::Or => {}
                    CardIcon::Key(k) => {
                        let (kx, ky, kw, kh) = (ix as f32, iy as f32, *iw as f32, *ih as f32);
                        hud.rect(kx, ky, kw, kh, c(&s.key));
                        // inset 3px 3px hi (top, left), inset -3px -4px lo (bottom, right) over it
                        hud.rect(kx + 3.0, ky + 3.0, kw - 6.0, 3.0, c(&s.key_hi));
                        hud.rect(kx + 3.0, ky + 3.0, 3.0, kh - 6.0, c(&s.key_hi));
                        hud.rect(kx + 3.0, ky + kh - 7.0, kw - 6.0, 4.0, c(&s.key_lo));
                        hud.rect(kx + kw - 6.0, ky + 3.0, 3.0, kh - 6.0, c(&s.key_lo));
                        hud.outline(kx, ky, kw, kh, 3.0, c(&s.ink));
                        let style = TextStyle::new(font, 22.0, c(&s.ink)).align(crate::ui::hud_2d::Align::Center);
                        hud.text_in_box(kx + kw / 2.0, ky, kh, k, &style);
                    }
                }
            }
            cx += l.icon_w + 16.0;
        }
        let mut ty = content_top + (content_h - l.words_h) / 2.0;
        let text_style = TextStyle::new(font, s.size as f32, c(&s.text));
        for (line, _) in &l.text {
            hud.text_in_box(cx as f32, ty as f32, l.text_lh as f32, line, &text_style);
            ty += l.text_lh;
        }
        if !l.sub.is_empty() {
            ty += 4.0;
            let sub_style = TextStyle::new(font, (s.size * 0.72) as f32, c(&s.dim));
            for (line, _) in &l.sub {
                hud.text_in_box(cx as f32, ty as f32, l.sub_lh as f32, line, &sub_style);
                ty += l.sub_lh;
            }
        }
    }

    /// The card's `bottom` as SHAG writes it (`"136px"`).
    #[must_use]
    pub fn card_bottom_css(&self) -> Option<String> {
        self.card_bottom.map(|b| format!("{}px", js_number_to_string(b)))
    }

    /// The pointer's `transform` as SHAG writes it.
    #[must_use]
    pub fn pointer_transform_css(&self) -> Option<String> {
        self.pointer_place.map(|p| {
            let turn = if p.shape == PointerShape::Edge {
                format!(" rotate({}deg)", js_number_to_string(p.angle))
            } else {
                String::new()
            };
            format!(
                "translate({}px, {}px){turn}",
                js_number_to_string(p.left),
                js_number_to_string(p.top)
            )
        })
    }
}

struct CardLayout {
    width: f64,
    height: f64,
    /// Each icon item's x from the icon's left, width and height.
    items: Vec<(f64, f64, f64)>,
    icon_h: f64,
    icon_w: f64,
    words_h: f64,
    text: Vec<(String, f64)>,
    sub: Vec<(String, f64)>,
    text_lh: f64,
    sub_lh: f64,
}

/// A dashed line (`stroke-dasharray: 6 6`, square caps) `width` wide.
#[allow(clippy::cast_possible_truncation)]
fn dashed(hud: &mut Hud2d, a: [f64; 2], b: [f64; 2], width: f64, color: [f32; 4]) {
    let len = js_hypot(&[b[0] - a[0], b[1] - a[1]]);
    if len == 0.0 {
        return;
    }
    let (ux, uy) = ((b[0] - a[0]) / len, (b[1] - a[1]) / len);
    let (nx, ny) = (-uy * width / 2.0, ux * width / 2.0);
    let cap = width / 2.0;
    let mut t = 0.0;
    while t < len {
        let t0 = t - cap;
        let t1 = (t + 6.0).min(len) + cap;
        let p = |s: f64, side: f64| [(a[0] + ux * s + nx * side) as f32, (a[1] + uy * s + ny * side) as f32];
        hud.polygon_hard(&[p(t0, -1.0), p(t1, -1.0), p(t1, 1.0), p(t0, 1.0)], &[color; 4]);
        t += 12.0;
    }
}

struct Palette {
    ink: String,
    fill: String,
    shade: String,
    lit: String,
}

#[allow(clippy::cast_precision_loss)]
fn paint(ctx: &mut Canvas2d, art: &[&str], flip: bool, p: &Palette, mirror: bool) {
    for y in 0..art.len() {
        let row = art[if flip { art.len() - 1 - y } else { y }].as_bytes();
        for x in 0..row.len() {
            let mut c = row[if mirror { row.len() - 1 - x } else { x }];
            // A mirrored mouse lights the other button
            if mirror && (c == b'L' || c == b'l') {
                c = if c == b'L' { b'l' } else { b'L' };
            }
            let color = match c {
                b'X' => &p.ink,
                b'o' | b'l' => &p.fill,
                b'O' => &p.shade,
                b'L' => &p.lit,
                _ => continue,
            };
            ctx.set_fill_style(color);
            ctx.fill_rect(x as f64, y as f64, 1.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_fades_in_holds_and_out() {
        let mut layer = GuideLayer::new(GuideLayerOptions::default());
        layer.show(
            Guide {
                id: "move".into(),
                text: "Walk".into(),
                keys: vec!["W".into()],
                ..Guide::default()
            },
            Some(1.0),
        );
        assert_eq!(layer.shown_id(), Some("move"));
        let view = [800.0, 600.0];
        layer.update(
            0.35,
            Some(GuideTarget::Point { x: 400.0, y: 300.0 }),
            view,
            [380.0, 80.0],
        );
        assert_eq!(layer.phase(), Phase::Hold);
        assert_eq!(layer.card_bottom_css().as_deref(), Some("136px"));
        let p = layer.pointer_place.unwrap();
        assert_eq!(p.shape, PointerShape::Down);
        // The hand, pointing down, drawn in ink at its wrist row
        assert_eq!(layer.pointer_canvas().pixel(6, 0), [0x11, 0x11, 0x11, 255]);
        layer.update(1.0, None, view, [380.0, 80.0]);
        assert_eq!(layer.phase(), Phase::Out);
        layer.update(0.4, None, view, [380.0, 80.0]);
        assert!(!layer.visible() && layer.hidden);
    }
}
