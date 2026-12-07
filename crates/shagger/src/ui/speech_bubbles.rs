//! SHAG `src/engine/ui/SpeechBubbles.ts`: pixel-art speech bubbles over
//! things in the world. A short line of text in a small bubble with a tail,
//! drawn at art resolution on a canvas and scaled up with hard pixels, that
//! follows a point in the world (a person's head), stays a while and fades
//! away.
//!
//! The bubbles are placed each frame by projecting their anchor through the
//! camera; a bubble whose anchor is behind the camera or off screen hides.
//! Text is drawn with the given font and thresholded to hard pixels, so any
//! face reads as pixel art.
//!
//! Generic: ids are the caller's (one bubble per id; a new line replaces the
//! old), anchors are functions so a bubble follows whatever moves. Nothing
//! shows until a game calls `say`.
//!
//! What changed (SHAG's bubbles are canvases in a DOM layer): each bubble
//! keeps its canvas and the place, display and opacity SHAG writes into its
//! style; [`SpeechBubbles::draw_hud`] draws them into a [`Hud2d`] as hard
//! pixels. `update` takes a [`BubbleView`]: the game canvas's box on
//! screen, its render size, the scene's transform matrix and the camera's
//! viewport (SHAG reads them from the engine and the camera). The text's
//! font comes from [`SpeechBubbles::fonts`] by the style's family.

use shagger_shared::js::{js_max, js_min, js_round};

use crate::babylon::maths::math_vector::{Matrix, Vector3, project};
use crate::ui::canvas2d::{Canvas2d, FontBook, TextMeasure};
use crate::ui::hud_2d::Hud2d;

/// `SpeechBubbleStyle`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechBubbleStyle {
    /// Bubble fill, outline, text and drop shadow colours (CSS).
    pub fill: String,
    pub edge: String,
    pub ink: String,
    pub shadow: String,
    /// CSS font family for the text.
    pub font: String,
    /// Text size in art pixels.
    pub font_size: f64,
    /// Screen pixels per art pixel.
    pub scale: f64,
    /// Longest line in art pixels before the text wraps.
    pub max_width: f64,
    /// Space round the text, art pixels.
    pub padding: f64,
    /// Text pixels per art pixel.
    pub text_detail: f64,
    /// Screen pixels kept clear at the top and bottom of the canvas (a HUD bar).
    pub inset_top: f64,
    pub inset_bottom: f64,
}

impl Default for SpeechBubbleStyle {
    /// `DEFAULT_BUBBLE`: white paper, grey edge, near-black ink, in a monospace face.
    fn default() -> Self {
        Self {
            fill: "#f2f2f2".into(),
            edge: "#4a4a4a".into(),
            ink: "#1a1a1a".into(),
            shadow: "rgba(0, 0, 0, 0.4)".into(),
            font: "ui-monospace, monospace".into(),
            font_size: 9.0,
            scale: 2.0,
            max_width: 110.0,
            padding: 3.0,
            text_detail: 2.0,
            inset_top: 0.0,
            inset_bottom: 0.0,
        }
    }
}

/// `SayOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SayOptions {
    /// Seconds the bubble stays, fade included. Default 5.
    pub seconds: Option<f64>,
    /// Seconds of the fade out at the end. Default 1.
    pub fade: Option<f64>,
}

/// Where a bubble's tail points: a point in the world, or `None` to hide it.
pub type BubbleAnchor = Box<dyn Fn() -> Option<Vector3>>;

/// One bubble.
pub struct Bubble {
    pub canvas: Canvas2d,
    anchor: BubbleAnchor,
    pub age: f64,
    pub seconds: f64,
    pub fade: f64,
    /// Art-pixel size; the tail's tip is at (`tail_x`, `height`).
    pub width: f64,
    pub height: f64,
    pub tail_x: f64,
    /// `display`, once set (`Some(true)`: block).
    pub display: Option<bool>,
    /// The `translate` SHAG writes, screen pixels.
    pub left: Option<f64>,
    pub top: Option<f64>,
    pub opacity: f64,
}

/// What `update` reads from the engine and camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleView {
    /// The game canvas's box on screen, `[left, top, width, height]`.
    pub rect: [f64; 4],
    /// The engine's render width and height.
    pub render: [f64; 2],
    /// `scene.getTransformMatrix()`.
    pub transform: Matrix,
    /// The camera's viewport, `[x, y, width, height]` as fractions.
    pub viewport: [f64; 4],
    /// The engine's `isNDCHalfZRange` (false for WebGL, true for SHAGGER's wgpu).
    pub half_z: bool,
}

const TAIL: f64 = 4.0;

/// `SpeechBubbles`.
pub struct SpeechBubbles {
    pub style: SpeechBubbleStyle,
    /// The faces the bubbles' text is drawn in.
    pub fonts: FontBook,
    /// Measures text instead of the fonts (see `Canvas2d::set_text_measure`).
    pub measure: Option<TextMeasure>,
    /// Canvases made from now on keep a call log; `say` then keeps its
    /// measuring, ink and colour canvases' logs in `draw_logs`.
    pub record: bool,
    pub draw_logs: Vec<Vec<Vec<String>>>,
    bubbles: Vec<(String, Bubble)>,
}

impl SpeechBubbles {
    #[must_use]
    pub fn new(style: SpeechBubbleStyle) -> Self {
        Self {
            style,
            fonts: FontBook::new(),
            measure: None,
            record: false,
            draw_logs: Vec::new(),
            bubbles: Vec::new(),
        }
    }

    /// How many bubbles show now.
    #[must_use]
    pub fn count(&self) -> usize {
        self.bubbles.len()
    }

    /// Whether `id` has a bubble up.
    #[must_use]
    pub fn speaking(&self, id: &str) -> bool {
        self.bubbles.iter().any(|(k, _)| k == id)
    }

    /// `id`'s bubble.
    #[must_use]
    pub fn bubble(&self, id: &str) -> Option<&Bubble> {
        self.bubbles.iter().find(|(k, _)| k == id).map(|(_, b)| b)
    }

    pub fn bubble_mut(&mut self, id: &str) -> Option<&mut Bubble> {
        self.bubbles.iter_mut().find(|(k, _)| k == id).map(|(_, b)| b)
    }

    /// The bubbles in the order they were said.
    pub fn bubbles(&self) -> impl Iterator<Item = (&str, &Bubble)> {
        self.bubbles.iter().map(|(k, b)| (k.as_str(), b))
    }

    fn canvas(&self, width: u32, height: u32) -> Canvas2d {
        let mut c = Canvas2d::new(width, height);
        c.fonts = self.fonts.clone();
        c.set_text_measure(self.measure.clone());
        c.record(self.record);
        c
    }

    /// Show `text` over `anchor` (world space, the bubble's tail tip) for a
    /// while; replaces `id`'s bubble.
    pub fn say(&mut self, id: &str, anchor: BubbleAnchor, text: &str, options: SayOptions) {
        self.silence(id);
        let mut canvas = self.canvas(0, 0);
        let (width, height, tail_x) = self.draw(&mut canvas, text);
        self.bubbles.push((
            id.to_string(),
            Bubble {
                canvas,
                anchor,
                age: 0.0,
                seconds: options.seconds.unwrap_or(5.0),
                fade: options.fade.unwrap_or(1.0),
                width,
                height,
                tail_x,
                display: None,
                left: None,
                top: None,
                opacity: 0.0,
            },
        ));
    }

    /// Take `id`'s bubble down now.
    pub fn silence(&mut self, id: &str) {
        self.bubbles.retain(|(k, _)| k != id);
    }

    /// Age, fade and place the bubbles; call once a frame.
    pub fn update(&mut self, delta_seconds: f64, view: &BubbleView) {
        if self.bubbles.is_empty() {
            return;
        }
        let [rl, rt, rw, rh] = view.rect;
        let (rr, rb) = (rl + rw, rt + rh);
        let [width, height] = view.render;
        let [vx, vy, vw, vh] = view.viewport;
        let viewport = [vx * width, vy * height, vw * width, vh * height];
        let sx = rw / width;
        let sy = rh / height;
        let scale = self.style.scale;
        let (inset_top, inset_bottom) = (self.style.inset_top, self.style.inset_bottom);
        let mut i = 0;
        while i < self.bubbles.len() {
            let b = &mut self.bubbles[i].1;
            b.age += delta_seconds;
            if b.age >= b.seconds {
                self.bubbles.remove(i);
                continue;
            }
            i += 1;
            let Some(at) = (b.anchor)() else {
                b.display = Some(false);
                continue;
            };
            let p = project(at, &view.transform, viewport, view.half_z);
            let x = rl + p.x * sx;
            let y = rt + p.y * sy;
            let off = p.z < 0.0
                || p.z > 1.0
                || x < rl
                || x > rr
                || y < rt + inset_top + b.height * scale
                || y > rb - inset_bottom;
            b.display = Some(!off);
            if off {
                continue;
            }
            // A quick rise in, a fade out at the end
            let appear = js_min(1.0, b.age / 0.15);
            let fade = if b.fade > 0.0 {
                js_min(1.0, (b.seconds - b.age) / b.fade)
            } else {
                1.0
            };
            // Kept on screen; the tail points from wherever the bubble ends up
            let w = b.width * scale;
            b.left = Some(js_round(js_max(rl + 2.0, js_min(rr - w - 2.0, x - b.tail_x * scale))));
            b.top = Some(js_round(y - b.height * scale - (1.0 - appear) * 2.0 * scale));
            b.opacity = appear * fade;
        }
    }

    pub fn clear(&mut self) {
        self.bubbles.clear();
    }

    /// Draws the bubbles shown into a HUD batch as hard pixels, `scale`
    /// screen pixels per art pixel (CSS pixels of the page).
    #[allow(clippy::cast_possible_truncation)]
    pub fn draw_hud(&self, hud: &mut Hud2d) {
        let scale = self.style.scale;
        let detail = js_max(1.0, js_round(self.style.text_detail));
        for (_, b) in &self.bubbles {
            if b.display != Some(true) {
                continue;
            }
            let (Some(left), Some(top)) = (b.left, b.top) else {
                continue;
            };
            let k = (scale / detail) as f32;
            b.canvas
                .draw_to_hud(hud, left as f32, top as f32, k, k, None, b.opacity as f32);
        }
    }

    /// Draw the bubble at art resolution: outline, fill, tail, shadow and
    /// hard-pixel text. Returns its width, height and the tail's x.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn draw(&mut self, canvas: &mut Canvas2d, text: &str) -> (f64, f64, f64) {
        let s = self.style.clone();
        let font = format!("{}px {}", js_number(s.font_size), s.font);
        // A new canvas element is 300 x 150
        let mut measure = self.canvas(300, 150);
        measure.set_font(&font);
        let lines = wrap(text, s.max_width, |t| measure.measure_text(t));
        let line_height = js_round(s.font_size * 1.15);
        let text_width = lines
            .iter()
            .map(|l| measure.measure_text(l))
            .fold(f64::NEG_INFINITY, js_max)
            .ceil();
        let box_w = text_width + s.padding * 2.0 + 2.0;
        let box_h = lines.len() as f64 * line_height + s.padding * 2.0 + 1.0;
        // Room for the drop shadow (1 px right and down) and the tail below
        let width = box_w + 1.0;
        let height = box_h + TAIL + 1.0;
        let detail = js_max(1.0, js_round(s.text_detail));
        let size = |v: f64| if v > 0.0 { v as u32 } else { 0 };
        canvas.set_size(size(width * detail), size(height * detail));
        canvas.set_image_smoothing_enabled(false);
        canvas.scale(detail, detail);

        let tail_at = |dx: f64| dx + js_min(box_w - 6.0, js_max(3.0, js_round(box_w / 3.0)));
        let draw_box = |ctx: &mut Canvas2d, dx: f64, dy: f64, color: &str| {
            ctx.set_fill_style(color);
            // Rounded by one pixel at each corner
            ctx.fill_rect(dx + 1.0, dy, box_w - 2.0, box_h);
            ctx.fill_rect(dx, dy + 1.0, box_w, box_h - 2.0);
            // The tail: a step triangle below, a third of the way in
            let tx = tail_at(dx);
            let mut i = 0.0;
            while i < TAIL {
                ctx.fill_rect(tx, dy + box_h - 1.0 + i, TAIL - i, 1.0);
                i += 1.0;
            }
        };
        draw_box(canvas, 1.0, 1.0, &s.shadow);
        draw_box(canvas, 0.0, 0.0, &s.edge);
        // The fill: the same shape one pixel in
        canvas.set_fill_style(&s.fill);
        canvas.fill_rect(2.0, 1.0, box_w - 4.0, box_h - 2.0);
        canvas.fill_rect(1.0, 2.0, box_w - 2.0, box_h - 4.0);
        let tx = tail_at(0.0);
        let mut i = 0.0;
        while i < TAIL - 1.0 {
            canvas.fill_rect(tx + 1.0, box_h - 2.0 + i, TAIL - 2.0 - i, 1.0);
            i += 1.0;
        }

        // Text on its own layer, thresholded to hard pixels
        let mut ink = self.canvas(size(width * detail), size(height * detail));
        ink.set_font(&format!("{}px {}", js_number(s.font_size * detail), s.font));
        ink.set_fill_style("#000");
        ink.set_text_baseline("alphabetic");
        for (i, line) in lines.iter().enumerate() {
            ink.fill_text(
                line,
                (1.0 + s.padding) * detail,
                (1.0 + s.padding + js_round(s.font_size * 0.85) + i as f64 * line_height) * detail,
            );
        }
        let mut pixels = ink.get_image_data(0, 0, ink.width(), ink.height());
        let (rgb, rgb_log) = self.css_rgb(&s.ink);
        for d in pixels.data.as_chunks_mut::<4>().0 {
            let on = d[3] >= 100;
            d[0] = rgb[0];
            d[1] = rgb[1];
            d[2] = rgb[2];
            d[3] = if on { 255 } else { 0 };
        }
        ink.put_image_data(&pixels, 0, 0);
        canvas.set_transform(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        canvas.draw_image(&ink, 0.0, 0.0);
        if self.record {
            self.draw_logs = vec![measure.take_calls(), ink.take_calls(), rgb_log];
        }
        (width, height, tx + 1.0)
    }

    /// `cssRgb`: a CSS colour as RGB bytes, read back from a pixel.
    fn css_rgb(&self, color: &str) -> ([u8; 3], Vec<Vec<String>>) {
        let mut c = self.canvas(300, 150);
        c.set_fill_style(color);
        c.fill_rect(0.0, 0.0, 1.0, 1.0);
        let d = c.get_image_data(0, 0, 1, 1).data;
        ([d[0], d[1], d[2]], c.take_calls())
    }
}

/// A number as JavaScript writes it in a template string.
fn js_number(x: f64) -> String {
    shagger_shared::js::js_number_to_string(x)
}

/// Greedy word wrap to `max_width`.
fn wrap(text: &str, max_width: f64, mut width: impl FnMut(&str) -> f64) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let next = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if !line.is_empty() && width(&next) > max_width {
            lines.push(std::mem::replace(&mut line, word.to_string()));
        } else {
            line = next;
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bubble's paper, edge, tail and drop shadow land where SHAG
    /// draws them, as hard pixels.
    #[test]
    fn a_bubble_is_hard_pixels_with_a_tail() {
        let mut bubbles = SpeechBubbles::new(SpeechBubbleStyle {
            text_detail: 1.0,
            ..SpeechBubbleStyle::default()
        });
        bubbles.measure = Some(std::rc::Rc::new(|t: &str, f: &crate::ui::canvas2d::FontSpec| {
            t.len() as f64 * f.size * 0.5
        }));
        bubbles.say(
            "a",
            Box::new(|| Some(Vector3::zero())),
            "Hi there",
            SayOptions::default(),
        );
        let b = bubbles.bubble("a").unwrap();
        // "Hi there": 8 x 4.5 = 36 -> box 36 + 6 + 2 = 44 wide, 10 + 6 + 1 = 17 high
        assert_eq!((b.width, b.height, b.tail_x), (45.0, 22.0, 16.0));
        let c = &b.canvas;
        assert_eq!(c.pixel(0, 0)[3], 0, "the corner is cut");
        assert_eq!(c.pixel(1, 0), [0x4a, 0x4a, 0x4a, 255], "edge");
        assert_eq!(c.pixel(5, 5), [0xf2, 0xf2, 0xf2, 255], "paper");
        assert_eq!(c.pixel(15, 17), [0x4a, 0x4a, 0x4a, 255], "tail");
        assert_eq!(c.pixel(44, 5)[3], 102, "shadow");
    }
}
