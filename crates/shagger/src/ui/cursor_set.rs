//! SHAG `src/engine/ui/CursorSet.ts`: mouse cursors drawn in code, in a
//! game's own palette.
//!
//! Each cursor is a small vector drawing on a 32 by 32 grid: an outline in
//! ink, a fill with a soft top-to-bottom shade, and a drop shadow under it.
//! `CursorSet` paints each one at any scale ([`CursorSet::render`]).
//!
//! What changed (SHAG's puts PNG data URLs into CSS `cursor` values and
//! `--ui-cursor-*` variables): natively a cursor is a [`CursorImage`]
//! (straight RGBA, its size and hotspot), and [`CursorSet::cursor_art`]
//! fills a `ui::cursor_theme::CursorArt` with the four cursors SHAG's own UI
//! reads (`--ui-cursor`, `--ui-cursor-hover`, `--ui-cursor-disabled`,
//! `--ui-cursor-text`), for `cursor_theme::install`. [`CursorSet::css`]
//! gives the hotspot and fallback SHAG writes into its value, and
//! [`CursorSet::show`] tracks an element's cursor as SHAG's `show` does
//! (true when it changed). The drawing is SHAG's call for call
//! ([`draw_cursor`]); the pixels are `ui::canvas2d`'s.

use std::collections::HashMap;
use std::f64::consts::PI;

use shagger_shared::js::{js_cos, js_hypot, js_round, js_sin};

use crate::ui::canvas2d::{Canvas2d, Gradient};
use crate::ui::cursor_theme::{CursorArt, CursorImage};

/// `CursorPalette`: colours as CSS strings (`#rrggbb` or `rgba()`).
#[derive(Debug, Clone, PartialEq)]
pub struct CursorPalette {
    /// Outline.
    pub ink: String,
    /// Main fill: light, top highlight and bottom shade.
    pub fill: String,
    pub fill_hi: String,
    pub fill_lo: String,
    /// Drop shadow.
    pub shadow: String,
    /// Attack and refusal marks.
    pub danger: String,
    pub danger_hi: String,
    /// Walking and information.
    pub info: String,
    pub info_hi: String,
    /// Friendly marks (talk, start).
    pub friend: String,
    pub friend_hi: String,
}

/// `CursorName`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CursorName {
    Default,
    Hover,
    Walk,
    Attack,
    Noaim,
    Enter,
    Start,
    Read,
    Talk,
    Turn,
    Text,
    Busy,
    Help,
    Disabled,
}

/// `CURSOR_NAMES`, in SHAG's order.
pub const CURSOR_NAMES: [CursorName; 14] = [
    CursorName::Default,
    CursorName::Hover,
    CursorName::Walk,
    CursorName::Attack,
    CursorName::Noaim,
    CursorName::Enter,
    CursorName::Start,
    CursorName::Read,
    CursorName::Talk,
    CursorName::Turn,
    CursorName::Text,
    CursorName::Busy,
    CursorName::Help,
    CursorName::Disabled,
];

impl CursorName {
    /// SHAG's name (`"noaim"`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Hover => "hover",
            Self::Walk => "walk",
            Self::Attack => "attack",
            Self::Noaim => "noaim",
            Self::Enter => "enter",
            Self::Start => "start",
            Self::Read => "read",
            Self::Talk => "talk",
            Self::Turn => "turn",
            Self::Text => "text",
            Self::Busy => "busy",
            Self::Help => "help",
            Self::Disabled => "disabled",
        }
    }

    /// `CURSOR_VARIABLES`: the CSS variable it goes into; SHAG reads the
    /// first three.
    #[must_use]
    pub fn variable(self) -> &'static str {
        match self {
            Self::Default => "--ui-cursor",
            Self::Hover => "--ui-cursor-hover",
            Self::Disabled => "--ui-cursor-disabled",
            Self::Walk => "--ui-cursor-walk",
            Self::Attack => "--ui-cursor-attack",
            Self::Noaim => "--ui-cursor-noaim",
            Self::Enter => "--ui-cursor-enter",
            Self::Start => "--ui-cursor-start",
            Self::Read => "--ui-cursor-read",
            Self::Talk => "--ui-cursor-talk",
            Self::Turn => "--ui-cursor-turn",
            Self::Text => "--ui-cursor-text",
            Self::Busy => "--ui-cursor-busy",
            Self::Help => "--ui-cursor-help",
        }
    }

    /// The point that clicks, in grid units.
    #[must_use]
    pub fn hotspot(self) -> [f64; 2] {
        match self {
            Self::Default | Self::Hover | Self::Help | Self::Disabled => [3.0, 2.0],
            Self::Walk => [16.0, 22.0],
            Self::Start => [8.0, 28.0],
            _ => [16.0, 16.0],
        }
    }

    /// The browser's own cursor when the image cannot be used.
    #[must_use]
    pub fn fallback(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Attack => "crosshair",
            Self::Noaim | Self::Disabled => "not-allowed",
            Self::Turn => "grabbing",
            Self::Text => "text",
            Self::Busy => "wait",
            Self::Help => "help",
            _ => "pointer",
        }
    }
}

const GRID: f64 = 32.0;
/// Outline width in grid units.
const LINE: f64 = 1.7;

type Point = [f64; 2];

fn lerp(a: Point, b: Point, t: f64) -> Point {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn toward(a: Point, b: Point, d: f64) -> Point {
    let len = js_hypot(&[b[0] - a[0], b[1] - a[1]]);
    let len = if len == 0.0 || len.is_nan() { 1.0 } else { len };
    lerp(a, b, d / len)
}

/// The arrowhead: a triangle with no tail, its tip at `tip`, its bottom
/// edge bowed out into a smooth curve and its two lower corners rounded.
fn arrow_path(ctx: &mut Canvas2d, tip: Point, left: Point, right: Point, bow: f64, round: f64) {
    let mid = lerp(left, right, 0.5);
    // The bow pushes the middle of the bottom edge away from the tip
    let away = toward(mid, [2.0 * mid[0] - tip[0], 2.0 * mid[1] - tip[1]], bow);
    let tip_r = 0.9;
    ctx.begin_path();
    let t1 = toward(tip, left, tip_r);
    ctx.move_to(t1[0], t1[1]);
    let l1 = toward(left, tip, round);
    ctx.line_to(l1[0], l1[1]);
    let l2 = toward(left, away, round);
    ctx.quadratic_curve_to(left[0], left[1], l2[0], l2[1]);
    let r2 = toward(right, away, round);
    ctx.quadratic_curve_to(
        away[0] + (away[0] - mid[0]) * 0.6,
        away[1] + (away[1] - mid[1]) * 0.6,
        r2[0],
        r2[1],
    );
    let r1 = toward(right, tip, round);
    ctx.quadratic_curve_to(right[0], right[1], r1[0], r1[1]);
    let t2 = toward(tip, right, tip_r);
    ctx.line_to(t2[0], t2[1]);
    ctx.quadratic_curve_to(tip[0], tip[1], t1[0], t1[1]);
    ctx.close_path();
}

const TIP: Point = [3.0, 2.0];
const LEFT: Point = [5.2, 23.5];
const RIGHT: Point = [19.5, 15.8];

fn shade(ctx: &Canvas2d, top: f64, bottom: f64, hi: &str, mid: &str, lo: &str) -> Gradient {
    let mut g = ctx.create_linear_gradient(0.0, top, 0.0, bottom);
    g.add_color_stop(0.0, hi);
    g.add_color_stop(0.45, mid);
    g.add_color_stop(1.0, lo);
    g
}

/// A fill: a colour or a gradient.
enum Fill<'a> {
    Color(&'a str),
    Gradient(Gradient),
}

fn ink_fill(ctx: &mut Canvas2d, ink: &str, fill: Fill<'_>, width: f64) {
    match fill {
        Fill::Color(c) => ctx.set_fill_style(c),
        Fill::Gradient(g) => ctx.set_fill_gradient(&g),
    }
    ctx.fill();
    ctx.set_line_width(width);
    ctx.set_line_join("round");
    ctx.set_line_cap("round");
    ctx.set_stroke_style(ink);
    ctx.stroke();
}

fn arrow(ctx: &mut Canvas2d, p: &CursorPalette, hi: &str, mid: &str, lo: &str) {
    arrow_path(ctx, TIP, LEFT, RIGHT, 2.2, 3.2);
    let g = shade(ctx, 2.0, 24.0, hi, mid, lo);
    ink_fill(ctx, &p.ink, Fill::Gradient(g), LINE);
    // A thin glint down the left edge
    ctx.begin_path();
    let a = toward(TIP, LEFT, 3.2);
    let b = toward(LEFT, TIP, 6.0);
    ctx.move_to(a[0] + 1.5, a[1] + 0.6);
    ctx.line_to(b[0] + 1.6, b[1] - 0.4);
    ctx.set_line_width(1.0);
    ctx.set_stroke_style("rgba(255,255,255,0.45)");
    ctx.stroke();
}

fn circle(ctx: &mut Canvas2d, x: f64, y: f64, r: f64) {
    ctx.begin_path();
    ctx.arc(x, y, r, 0.0, PI * 2.0, false);
}

/// A small round badge at the arrow's lower right, for help and refusal.
fn badge(ctx: &mut Canvas2d, p: &CursorPalette, fill: &str) {
    circle(ctx, 22.5, 23.5, 6.0);
    ink_fill(ctx, &p.ink, Fill::Color(fill), LINE);
}

fn round_rect(ctx: &mut Canvas2d, x: f64, y: f64, w: f64, h: f64, r: f64) {
    ctx.begin_path();
    ctx.round_rect(x, y, w, h, r);
}

/// A ring with four notches pointing in and a dot at the middle.
fn reticle(ctx: &mut Canvas2d, p: &CursorPalette, hi: &str, mid: &str) {
    circle(ctx, 16.0, 16.0, 9.5);
    ctx.set_line_width(6.0);
    ctx.set_stroke_style(&p.ink);
    ctx.stroke();
    ctx.set_line_width(2.6);
    ctx.set_stroke_style(mid);
    ctx.stroke();
    for i in 0..4 {
        let a = (f64::from(i) * PI) / 2.0;
        let c = js_cos(a);
        let s = js_sin(a);
        // A wedge from outside the ring pointing at the middle
        let at = |r: f64, side: f64| -> Point { [16.0 + c * r - s * side, 16.0 + s * r + c * side] };
        let tip = at(8.2, 0.0);
        let b1 = at(14.6, -2.6);
        let b2 = at(14.6, 2.6);
        ctx.begin_path();
        ctx.move_to(tip[0], tip[1]);
        ctx.line_to(b1[0], b1[1]);
        ctx.line_to(b2[0], b2[1]);
        ctx.close_path();
        ink_fill(ctx, &p.ink, Fill::Color(hi), 1.4);
    }
    circle(ctx, 16.0, 16.0, 2.2);
    ink_fill(ctx, &p.ink, Fill::Color(hi), 1.4);
}

/// `SPECS[name].draw`: draws a cursor on a 32-unit grid (the shadow is
/// added by the set).
#[allow(clippy::too_many_lines)]
pub fn draw_cursor(ctx: &mut Canvas2d, name: CursorName, p: &CursorPalette) {
    match name {
        CursorName::Default => arrow(ctx, p, &p.fill_hi, &p.fill, &p.fill_lo),
        CursorName::Hover => {
            // The same arrow, lit up, with a spark at the tip
            arrow(ctx, p, "#ffffff", &p.fill_hi, &p.fill);
            ctx.set_line_cap("round");
            for (dx, dy, len) in [(1.0, 0.0, 4.0), (0.72, -0.72, 3.2), (0.0, -1.0, 2.4)] {
                let sx = 11.0 + dx * 2.0;
                let sy = 6.0 + dy * 2.0;
                ctx.begin_path();
                ctx.move_to(sx, sy);
                ctx.line_to(sx + dx * len, sy + dy * len);
                ctx.set_line_width(3.4);
                ctx.set_stroke_style(&p.ink);
                ctx.stroke();
                ctx.set_line_width(1.5);
                ctx.set_stroke_style(&p.fill_hi);
                ctx.stroke();
            }
        }
        CursorName::Walk => {
            // A ring on the ground, seen at the game's angle, and a chevron over it
            ctx.begin_path();
            ctx.ellipse(16.0, 22.0, 10.0, 5.0, 0.0, 0.0, PI * 2.0, false);
            ctx.set_line_width(5.0);
            ctx.set_stroke_style(&p.ink);
            ctx.stroke();
            ctx.set_line_width(2.4);
            ctx.set_stroke_style(&p.info_hi);
            ctx.stroke();
            ctx.begin_path();
            ctx.move_to(10.0, 6.0);
            ctx.line_to(22.0, 6.0);
            ctx.quadratic_curve_to(23.5, 6.0, 22.6, 7.4);
            ctx.line_to(17.2, 16.0);
            ctx.quadratic_curve_to(16.0, 17.6, 14.8, 16.0);
            ctx.line_to(9.4, 7.4);
            ctx.quadratic_curve_to(8.5, 6.0, 10.0, 6.0);
            ctx.close_path();
            let g = shade(ctx, 6.0, 17.0, &p.fill_hi, &p.fill, &p.fill_lo);
            ink_fill(ctx, &p.ink, Fill::Gradient(g), LINE);
        }
        CursorName::Attack => reticle(ctx, p, &p.danger_hi, &p.danger),
        CursorName::Noaim => {
            reticle(ctx, p, &p.fill_lo, &p.fill_lo);
            ctx.begin_path();
            ctx.move_to(9.0, 23.0);
            ctx.line_to(23.0, 9.0);
            ctx.set_line_cap("round");
            ctx.set_line_width(5.0);
            ctx.set_stroke_style(&p.ink);
            ctx.stroke();
            ctx.set_line_width(2.4);
            ctx.set_stroke_style(&p.danger);
            ctx.stroke();
        }
        CursorName::Enter => {
            // An arched doorway with a step and a dark way in
            ctx.begin_path();
            ctx.move_to(7.0, 27.0);
            ctx.line_to(7.0, 12.0);
            ctx.arc(16.0, 12.0, 9.0, PI, 0.0, false);
            ctx.line_to(25.0, 27.0);
            ctx.close_path();
            let g = shade(ctx, 3.0, 27.0, &p.fill_hi, &p.fill, &p.fill_lo);
            ink_fill(ctx, &p.ink, Fill::Gradient(g), LINE);
            ctx.begin_path();
            ctx.move_to(11.0, 27.0);
            ctx.line_to(11.0, 13.0);
            ctx.arc(16.0, 13.0, 5.0, PI, 0.0, false);
            ctx.line_to(21.0, 27.0);
            ctx.close_path();
            ctx.set_fill_style(&p.ink);
            ctx.fill();
            // A warm light inside
            ctx.begin_path();
            ctx.move_to(16.0, 15.5);
            ctx.line_to(16.0, 23.0);
            ctx.move_to(12.8, 20.0);
            ctx.line_to(16.0, 23.4);
            ctx.line_to(19.2, 20.0);
            ctx.set_line_cap("round");
            ctx.set_line_join("round");
            ctx.set_line_width(2.0);
            ctx.set_stroke_style(&p.fill_hi);
            ctx.stroke();
            round_rect(ctx, 4.5, 26.0, 23.0, 3.4, 1.2);
            ink_fill(ctx, &p.ink, Fill::Color(&p.fill_lo), 1.4);
        }
        CursorName::Start => {
            // A pennant on a pole: a mission starts here
            round_rect(ctx, 6.6, 3.0, 3.0, 26.0, 1.5);
            ink_fill(ctx, &p.ink, Fill::Color(&p.fill_lo), 1.4);
            ctx.begin_path();
            ctx.move_to(9.6, 4.5);
            ctx.quadratic_curve_to(17.0, 2.5, 26.0, 7.5);
            ctx.quadratic_curve_to(20.0, 11.0, 26.0, 15.5);
            ctx.quadratic_curve_to(17.0, 13.0, 9.6, 16.0);
            ctx.close_path();
            let g = shade(ctx, 3.0, 16.0, &p.friend_hi, &p.friend, &p.friend);
            ink_fill(ctx, &p.ink, Fill::Gradient(g), LINE);
        }
        CursorName::Read => {
            // A paper with a turned corner and lines of type
            ctx.begin_path();
            ctx.move_to(8.0, 4.0);
            ctx.line_to(19.5, 4.0);
            ctx.line_to(25.0, 9.5);
            ctx.line_to(25.0, 27.0);
            ctx.quadratic_curve_to(25.0, 28.0, 24.0, 28.0);
            ctx.line_to(8.0, 28.0);
            ctx.quadratic_curve_to(7.0, 28.0, 7.0, 27.0);
            ctx.line_to(7.0, 5.0);
            ctx.quadratic_curve_to(7.0, 4.0, 8.0, 4.0);
            ctx.close_path();
            let g = shade(ctx, 4.0, 28.0, "#ffffff", &p.fill_hi, &p.fill);
            ink_fill(ctx, &p.ink, Fill::Gradient(g), LINE);
            ctx.begin_path();
            ctx.move_to(19.5, 4.0);
            ctx.line_to(19.5, 9.5);
            ctx.line_to(25.0, 9.5);
            ctx.set_line_join("round");
            ctx.set_line_width(1.4);
            ctx.set_stroke_style(&p.ink);
            ctx.stroke();
            ctx.set_line_cap("round");
            ctx.set_line_width(1.6);
            ctx.set_stroke_style(&p.fill_lo);
            for (y, w) in [(13.0, 12.0), (17.0, 14.0), (21.0, 10.0), (25.0, 13.0)] {
                ctx.begin_path();
                ctx.move_to(10.5, y);
                ctx.line_to(10.5 + w, y);
                ctx.stroke();
            }
        }
        CursorName::Talk => {
            // A speech bubble with three dots
            ctx.begin_path();
            ctx.ellipse(16.0, 13.5, 12.0, 9.0, 0.0, 0.72 * PI, 0.55 * PI + 2.0 * PI, false);
            ctx.quadratic_curve_to(14.0, 25.0, 8.0, 28.2);
            ctx.quadratic_curve_to(10.5, 25.0, 9.5, 20.6);
            ctx.close_path();
            let g = shade(ctx, 4.0, 23.0, "#ffffff", &p.fill_hi, &p.fill);
            ink_fill(ctx, &p.ink, Fill::Gradient(g), LINE);
            ctx.set_fill_style(&p.ink);
            for x in [10.5, 16.0, 21.5] {
                circle(ctx, x, 13.5, 1.9);
                ctx.fill();
            }
        }
        CursorName::Turn => {
            // A bowed two-way arrow: the view swings round
            let (cx, cy, rx, ry) = (16.0, 11.0, 11.0, 7.0);
            let from = 0.2 * PI;
            let to = 0.8 * PI;
            ctx.set_line_cap("round");
            ctx.begin_path();
            ctx.ellipse(cx, cy, rx, ry, 0.0, from, to, false);
            ctx.set_line_width(6.4);
            ctx.set_stroke_style(&p.ink);
            ctx.stroke();
            ctx.set_line_width(3.0);
            ctx.set_stroke_style(&p.fill);
            ctx.stroke();
            // An arrowhead at each end, along the curve and pointing out of it
            for (a, sign) in [(from, -1.0), (to, 1.0)] {
                let end: Point = [cx + rx * js_cos(a), cy + ry * js_sin(a)];
                let mut dx = sign * -rx * js_sin(a);
                let mut dy = sign * ry * js_cos(a);
                let len = js_hypot(&[dx, dy]);
                dx /= len;
                dy /= len;
                ctx.begin_path();
                ctx.move_to(end[0] + dx * 5.5, end[1] + dy * 5.5);
                ctx.line_to(end[0] - dy * 4.6 - dx * 1.5, end[1] + dx * 4.6 - dy * 1.5);
                ctx.line_to(end[0] + dy * 4.6 - dx * 1.5, end[1] - dx * 4.6 - dy * 1.5);
                ctx.close_path();
                ink_fill(ctx, &p.ink, Fill::Color(&p.fill_hi), 1.5);
            }
            circle(ctx, cx, 24.0, 2.6);
            ink_fill(ctx, &p.ink, Fill::Color(&p.info_hi), 1.4);
        }
        CursorName::Text => {
            // An I-beam with serifs, in fill with an ink edge so it shows on paper and on walnut
            let beam = |ctx: &mut Canvas2d| {
                ctx.begin_path();
                ctx.move_to(11.0, 5.0);
                ctx.quadratic_curve_to(16.0, 5.0, 16.0, 9.0);
                ctx.line_to(16.0, 23.0);
                ctx.quadratic_curve_to(16.0, 27.0, 11.0, 27.0);
                ctx.move_to(21.0, 5.0);
                ctx.quadratic_curve_to(16.0, 5.0, 16.0, 9.0);
                ctx.move_to(21.0, 27.0);
                ctx.quadratic_curve_to(16.0, 27.0, 16.0, 23.0);
                ctx.move_to(13.0, 16.0);
                ctx.line_to(19.0, 16.0);
            };
            ctx.set_line_cap("round");
            ctx.set_line_join("round");
            beam(ctx);
            ctx.set_line_width(5.0);
            ctx.set_stroke_style(&p.ink);
            ctx.stroke();
            beam(ctx);
            ctx.set_line_width(2.0);
            ctx.set_stroke_style(&p.fill_hi);
            ctx.stroke();
        }
        CursorName::Busy => {
            // An hourglass in a walnut frame, the sand run half through
            ctx.begin_path();
            ctx.move_to(10.0, 7.0);
            ctx.line_to(22.0, 7.0);
            ctx.quadratic_curve_to(22.0, 13.0, 17.4, 16.0);
            ctx.quadratic_curve_to(22.0, 19.0, 22.0, 25.0);
            ctx.line_to(10.0, 25.0);
            ctx.quadratic_curve_to(10.0, 19.0, 14.6, 16.0);
            ctx.quadratic_curve_to(10.0, 13.0, 10.0, 7.0);
            ctx.close_path();
            ink_fill(ctx, &p.ink, Fill::Color("rgba(255,255,255,0.85)"), 1.5);
            ctx.begin_path();
            ctx.move_to(12.6, 11.0);
            ctx.line_to(19.4, 11.0);
            ctx.quadratic_curve_to(18.4, 13.6, 16.0, 15.4);
            ctx.quadratic_curve_to(13.6, 13.6, 12.6, 11.0);
            ctx.move_to(16.0, 16.0);
            ctx.line_to(16.6, 20.0);
            ctx.line_to(20.4, 24.2);
            ctx.line_to(11.6, 24.2);
            ctx.line_to(15.4, 20.0);
            ctx.close_path();
            ctx.set_fill_style(&p.fill);
            ctx.fill();
            for y in [4.5, 25.2] {
                round_rect(ctx, 7.5, y, 17.0, 3.2, 1.4);
                ink_fill(ctx, &p.ink, Fill::Color(&p.fill_lo), 1.4);
            }
        }
        CursorName::Help => {
            arrow(ctx, p, &p.fill_hi, &p.fill, &p.fill_lo);
            badge(ctx, p, &p.info);
            ctx.begin_path();
            ctx.move_to(20.3, 21.9);
            ctx.quadratic_curve_to(20.3, 19.6, 22.5, 19.6);
            ctx.quadratic_curve_to(24.7, 19.6, 24.7, 21.6);
            ctx.quadratic_curve_to(24.7, 23.0, 22.5, 23.8);
            ctx.line_to(22.5, 24.6);
            ctx.set_line_cap("round");
            ctx.set_line_join("round");
            ctx.set_line_width(1.7);
            ctx.set_stroke_style(&p.fill_hi);
            ctx.stroke();
            circle(ctx, 22.5, 27.0, 0.95);
            ctx.set_fill_style(&p.fill_hi);
            ctx.fill();
        }
        CursorName::Disabled => {
            ctx.set_global_alpha(0.75);
            arrow(ctx, p, &p.fill, &p.fill_lo, &p.fill_lo);
            ctx.set_global_alpha(1.0);
            badge(ctx, p, &p.danger);
            ctx.begin_path();
            ctx.move_to(19.6, 26.4);
            ctx.line_to(25.4, 20.6);
            ctx.set_line_cap("round");
            ctx.set_line_width(2.0);
            ctx.set_stroke_style(&p.fill_hi);
            ctx.stroke();
        }
    }
}

/// `CursorSetOptions`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CursorSetOptions {
    /// Size on screen in CSS pixels (default 32).
    pub size: f64,
    /// Shadow offset and blur in grid units (default 1.4, 2.2, 1.6).
    pub shadow: CursorShadow,
}

/// The drop shadow, in grid units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CursorShadow {
    pub x: f64,
    pub y: f64,
    pub blur: f64,
}

impl Default for CursorSetOptions {
    fn default() -> Self {
        Self {
            size: GRID,
            shadow: CursorShadow {
                x: 1.4,
                y: 2.2,
                blur: 1.6,
            },
        }
    }
}

/// What SHAG's `css(name)` writes besides the images: the hotspot in CSS
/// pixels and the browser's own cursor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CursorCss {
    pub hotspot: [f64; 2],
    pub fallback: &'static str,
}

/// `CursorSet`.
pub struct CursorSet {
    pub palette: CursorPalette,
    size: f64,
    shadow: CursorShadow,
    shown: HashMap<String, CursorName>,
    /// Canvases made from now on keep a call log (`Canvas2d::record`).
    pub record: bool,
}

impl CursorSet {
    #[must_use]
    pub fn new(palette: CursorPalette, options: CursorSetOptions) -> Self {
        Self {
            palette,
            size: options.size,
            shadow: options.shadow,
            shown: HashMap::new(),
            record: false,
        }
    }

    /// One cursor painted at `scale` device pixels per CSS pixel: drawn
    /// once into a layer, then laid over its own blurred shadow. Returns
    /// the cursor and the layer.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn render_layers(&self, name: CursorName, scale: f64) -> (Canvas2d, Canvas2d) {
        let px = js_round(self.size * scale);
        let side = if px > 0.0 { px as u32 } else { 0 };
        let mut canvas = Canvas2d::new(side, side);
        canvas.record(self.record);
        let k = px / GRID;
        let mut layer = Canvas2d::new(side, side);
        layer.record(self.record);
        layer.set_transform(k, 0.0, 0.0, k, 0.0, 0.0);
        draw_cursor(&mut layer, name, &self.palette);
        canvas.save();
        canvas.set_shadow_color(&self.palette.shadow);
        canvas.set_shadow_offset_x(self.shadow.x * k);
        canvas.set_shadow_offset_y(self.shadow.y * k);
        canvas.set_shadow_blur(self.shadow.blur * k);
        canvas.draw_image(&layer, 0.0, 0.0);
        canvas.restore();
        (canvas, layer)
    }

    /// `render`: one cursor painted at `scale` device pixels per CSS pixel.
    #[must_use]
    pub fn render(&self, name: CursorName, scale: f64) -> Canvas2d {
        self.render_layers(name, scale).0
    }

    /// What `css(name)` puts round the images: the hotspot in CSS pixels
    /// (rounded) and the fallback.
    #[must_use]
    pub fn css(&self, name: CursorName) -> CursorCss {
        let k = self.size / GRID;
        let [x, y] = name.hotspot();
        CursorCss {
            hotspot: [js_round(x * k), js_round(y * k)],
            fallback: name.fallback(),
        }
    }

    /// One cursor as a native cursor image at `scale` (its hotspot scaled too).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn cursor_image(&self, name: CursorName, scale: f64) -> CursorImage {
        let canvas = self.render(name, scale);
        let k = self.size * scale / GRID;
        let [x, y] = name.hotspot();
        let side = canvas.width().min(u32::from(u16::MAX)) as u16;
        let clamp = |v: f64| (js_round(v * k).max(0.0) as u16).min(side.saturating_sub(1));
        CursorImage {
            rgba: canvas.to_rgba(),
            size: [side, side],
            hotspot: [clamp(x), clamp(y)],
        }
    }

    /// The four cursors SHAG's own UI reads, at `scale`, for
    /// `ui::cursor_theme::install` (SHAG's `install`): `default` is the
    /// arrow, `hover` the hand, `disabled` and `text`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn cursor_art(&self, scale: f64) -> CursorArt {
        CursorArt {
            scale: scale as f32,
            arrow: self.cursor_image(CursorName::Default, scale),
            hand: self.cursor_image(CursorName::Hover, scale),
            disabled: self.cursor_image(CursorName::Disabled, scale),
            text: self.cursor_image(CursorName::Text, scale),
        }
    }

    /// `show`: sets the cursor of the element `key` (the game's name for
    /// it); true only when it changed, so it can be called every frame.
    pub fn show(&mut self, key: &str, name: CursorName) -> bool {
        if self.shown.get(key) == Some(&name) {
            return false;
        }
        self.shown.insert(key.to_string(), name);
        true
    }

    /// The cursor last shown on `key`.
    #[must_use]
    pub fn shown(&self, key: &str) -> Option<CursorName> {
        self.shown.get(key).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn palette() -> CursorPalette {
        CursorPalette {
            ink: "#1a1410".into(),
            fill: "#d8c8a8".into(),
            fill_hi: "#f4ead5".into(),
            fill_lo: "#a08868".into(),
            shadow: "rgba(0, 0, 0, 0.5)".into(),
            danger: "#c03030".into(),
            danger_hi: "#ff6060".into(),
            info: "#3070c0".into(),
            info_hi: "#70b0ff".into(),
            friend: "#30a060".into(),
            friend_hi: "#70e0a0".into(),
        }
    }

    /// Every cursor draws ink near its hotspot's grid and leaves the
    /// corner far from it clear; the 2x copy has four times the ink.
    #[test]
    fn cursors_draw_round_their_hotspots() {
        let set = CursorSet::new(palette(), CursorSetOptions::default());
        for name in CURSOR_NAMES {
            let one = set.render(name, 1.0);
            let two = set.render(name, 2.0);
            assert_eq!((one.width(), two.width()), (32, 64));
            let ink = |c: &Canvas2d| c.to_rgba().chunks(4).filter(|p| p[3] > 200).count();
            let (a, b) = (ink(&one), ink(&two));
            assert!(a > 30, "{name:?} {a}");
            assert!(b > a * 3 && b < a * 5, "{name:?} {a} {b}");
            let image = set.cursor_image(name, 2.0);
            let [hx, hy] = name.hotspot();
            assert_eq!(image.hotspot, [(hx * 2.0) as u16, (hy * 2.0) as u16]);
        }
        let art = set.cursor_art(1.0);
        assert_eq!(art.arrow.size, [32, 32]);
        let mut set = set;
        assert!(set.show("canvas", CursorName::Walk));
        assert!(!set.show("canvas", CursorName::Walk));
        assert!(set.show("canvas", CursorName::Attack));
    }
}
