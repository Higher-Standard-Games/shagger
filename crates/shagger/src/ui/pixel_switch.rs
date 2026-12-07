//! SHAG `src/engine/ui/PixelSwitch.ts`: a pixel toggle switch with a word
//! beside it ("[■■■ ] HELP"): a chunky track, a knob that slides, and a
//! lamp in the track that lights when on. A click, a tap, Space or Enter
//! flips it.
//!
//! What changed (SHAG's is a `<button role="switch">` styled by CSS): the
//! state is here and the game draws it into a [`Hud2d`] with
//! [`PixelSwitch::draw`], at the sizes SHAG's CSS gives
//! ([`PixelSwitch::layout`]); the colours are [`PixelSwitchStyle`]
//! (SHAG's `--switch-*` variables with their neutral grey defaults). The
//! game calls [`PixelSwitch::click`] when the switch is pressed (it hit
//! [`PixelSwitchLayout::size`] at the switch's corner) and
//! [`PixelSwitch::update`] each frame for the knob's slide (`left 0.12s
//! steps(4, end)`). Nothing shows until a game draws one.

use crate::ui::canvas2d::parse_css_color;
use crate::ui::hud_2d::{FontId, Hud2d, TextStyle};

/// SHAG's `--switch-*` colours, as CSS colours, and its text size.
#[derive(Debug, Clone, PartialEq)]
pub struct PixelSwitchStyle {
    pub panel: String,
    pub text: String,
    pub ink: String,
    pub edge: String,
    pub lit: String,
    pub well: String,
    pub well_edge: String,
    pub lamp_off: String,
    pub knob: String,
    pub knob_lo: String,
    pub knob_hi: String,
    pub dim: String,
    /// `--switch-size`, pixels.
    pub size: f64,
    /// `letter-spacing: 0.08em`.
    pub letter_spacing: f64,
}

impl Default for PixelSwitchStyle {
    fn default() -> Self {
        Self {
            panel: "#2b2b2b".into(),
            text: "#e8e8e8".into(),
            ink: "#111111".into(),
            edge: "#4a4a4a".into(),
            lit: "#4f8f88".into(),
            well: "#111111".into(),
            well_edge: "#1f1f1f".into(),
            lamp_off: "#333333".into(),
            knob: "#d0d0d0".into(),
            knob_lo: "#8a8a8a".into(),
            knob_hi: "#f2f2f2".into(),
            dim: "#9a9a9a".into(),
            size: 20.0,
            letter_spacing: 0.08,
        }
    }
}

/// A box, `[x, y, w, h]` CSS pixels from the switch's top-left corner.
pub type Rect = [f64; 4];

/// The switch's boxes as SHAG's CSS lays them out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelSwitchLayout {
    /// The button's border box.
    pub size: [f64; 2],
    pub track: Rect,
    pub lamp: Rect,
    pub knob: Rect,
    /// The word's line box (`line-height: 1`).
    pub word: Rect,
}

/// The knob's `left` off and on, CSS pixels inside the track.
pub const KNOB_OFF: f64 = 1.0;
pub const KNOB_ON: f64 = 31.0;
/// The knob's slide (`transition: left 0.12s steps(4, end)`).
pub const KNOB_SECONDS: f64 = 0.12;

/// `PixelSwitch`.
pub struct PixelSwitch {
    pub word: String,
    /// The button's `title`.
    pub tip: String,
    /// Called after a click or tap flips it (not after `set`).
    pub on_change: Option<Box<dyn FnMut(bool)>>,
    value: bool,
    /// The slide: from where, and seconds into it.
    slide: Option<(f64, f64)>,
    knob: f64,
}

impl PixelSwitch {
    #[must_use]
    pub fn new(word: &str, on: bool, tip: &str) -> Self {
        Self {
            word: word.to_string(),
            tip: tip.to_string(),
            on_change: None,
            value: on,
            slide: None,
            knob: if on { KNOB_ON } else { KNOB_OFF },
        }
    }

    #[must_use]
    pub fn on(&self) -> bool {
        self.value
    }

    /// `aria-checked`.
    #[must_use]
    pub fn aria_checked(&self) -> &'static str {
        if self.value { "true" } else { "false" }
    }

    /// Show a state without calling `on_change`.
    pub fn set(&mut self, on: bool) {
        if on != self.value {
            self.slide = Some((self.knob, 0.0));
        }
        self.value = on;
    }

    /// A click or tap: flips it and calls `on_change`.
    pub fn click(&mut self) {
        self.set(!self.value);
        let value = self.value;
        if let Some(f) = &mut self.on_change {
            f(value);
        }
    }

    /// Steps the knob's slide by `dt` seconds.
    pub fn update(&mut self, dt: f64) {
        let to = if self.value { KNOB_ON } else { KNOB_OFF };
        match &mut self.slide {
            Some((from, t)) => {
                *t += dt;
                // steps(4, end): a quarter of the way at the end of each quarter
                let step = ((*t / KNOB_SECONDS) * 4.0).floor().min(4.0) / 4.0;
                self.knob = *from + (to - *from) * step;
                if step >= 1.0 {
                    self.slide = None;
                }
            }
            None => self.knob = to,
        }
    }

    /// The knob's `left` now.
    #[must_use]
    pub fn knob_left(&self) -> f64 {
        self.knob
    }

    /// The boxes, for a word `word_width` pixels wide at the style's size.
    #[must_use]
    pub fn layout(&self, word_width: f64, style: &PixelSwitchStyle) -> PixelSwitchLayout {
        // border 3, padding 4 12 4 6, gap 10, min-height 44; a 60 x 26 track
        let line = style.size;
        let height = (3.0 + 4.0 + line.max(26.0) + 4.0 + 3.0).max(44.0);
        let inner_top = 3.0 + 4.0;
        let inner_h = height - 2.0 * inner_top;
        let track = [9.0, inner_top + (inner_h - 26.0) / 2.0, 60.0, 26.0];
        let (px, py) = (track[0] + 3.0, track[1] + 3.0);
        let lamp_x = if self.value { 6.0 } else { 60.0 - 6.0 - 6.0 - 10.0 };
        PixelSwitchLayout {
            size: [3.0 + 6.0 + 60.0 + 10.0 + word_width + 12.0 + 3.0, height],
            track,
            lamp: [px + lamp_x, py + 5.0, 10.0, 10.0],
            knob: [px + self.knob, py + 1.0, 22.0, 18.0],
            word: [79.0, inner_top + (inner_h - line) / 2.0, word_width, line],
        }
    }

    /// Draws the switch with its top-left corner at (`x`, `y`) CSS pixels,
    /// the word in `font` (SHAG's is 700 weight). Returns its layout.
    #[allow(clippy::cast_possible_truncation)]
    pub fn draw(&self, hud: &mut Hud2d, x: f64, y: f64, font: FontId, style: &PixelSwitchStyle) -> PixelSwitchLayout {
        let c = |css: &str| parse_css_color(css).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let size = style.size as f32;
        let word_color = if self.value { c(&style.text) } else { c(&style.dim) };
        let text = TextStyle::new(font, size, word_color).spacing(size * style.letter_spacing as f32);
        let word_width = f64::from(hud.measure(&self.word, &text));
        let l = self.layout(word_width, style);
        let r = |b: Rect| [(x + b[0]) as f32, (y + b[1]) as f32, b[2] as f32, b[3] as f32];
        let [w, h] = [l.size[0] as f32, l.size[1] as f32];
        let (fx, fy) = (x as f32, y as f32);
        // The drop (0 3px 0 ink), the panel, its inset edge, the border
        hud.rect(fx, fy + 3.0, w, h, c(&style.ink));
        hud.rect(fx, fy, w, h, c(&style.panel));
        hud.outline(fx + 3.0, fy + 3.0, w - 6.0, h - 6.0, 2.0, c(&style.edge));
        hud.outline(fx, fy, w, h, 3.0, c(&style.ink));
        // The track: the well, its inset edge, the border
        let [tx, ty, tw, th] = r(l.track);
        hud.rect(tx, ty, tw, th, c(&style.well));
        hud.outline(tx + 3.0, ty + 3.0, tw - 6.0, th - 6.0, 2.0, c(&style.well_edge));
        hud.outline(tx, ty, tw, th, 3.0, c(&style.ink));
        // The lamp, glowing when on
        let [lx, ly, lw, lh] = r(l.lamp);
        if self.value {
            hud.rounded_shadow(lx, ly, lw, lh, 0.0, 6.0, c(&style.lit));
            hud.rect(lx, ly, lw, lh, c(&style.lit));
        } else {
            hud.rect(lx, ly, lw, lh, c(&style.lamp_off));
        }
        // The knob: lit top and left, shaded bottom and right over them
        let [kx, ky, kw, kh] = r(l.knob);
        hud.rect(kx, ky, kw, kh, c(&style.knob));
        hud.rect(kx, ky, kw, 3.0, c(&style.knob_hi));
        hud.rect(kx, ky, 3.0, kh, c(&style.knob_hi));
        hud.rect(kx, ky + kh - 3.0, kw, 3.0, c(&style.knob_lo));
        hud.rect(kx + kw - 3.0, ky, 3.0, kh, c(&style.knob_lo));
        let [wx, wy, _, wh] = r(l.word);
        hud.text_in_box(wx, wy, wh, &self.word, &text);
        l
    }
}
