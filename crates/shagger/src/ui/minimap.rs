//! SHAG `src/engine/ui/Minimap.ts`: a round minimap in a corner of the
//! screen, the same map sheet and fog of war as the full map screen,
//! centred on the player.
//!
//! - **Rotating** (the default): the map turns with the camera, so up on the
//!   screen is up on the map, and the player's arrow shows their facing
//!   relative to the view. An N on the rim marks north. `north_up` holds the
//!   map still with north up instead.
//! - It is drawn into a small canvas at `pixel_scale` screen pixels per map
//!   pixel and scaled up without smoothing, so it stays as chunky as the map.
//! - Fogged parts are dark; markers show only where the fog is cleared.
//! - Clicking it calls `on_click` (the game opens the full map).
//!
//! Positions are sheet pixels and headings radians clockwise from north, as
//! in `map_overlay`.
//!
//! What changed (SHAG's is a DOM element holding the canvas): the minimap
//! keeps its canvas, visibility and place, and [`Minimap::draw_hud`] draws
//! it into a [`Hud2d`] as hard pixels at [`Minimap::root_rect`]. The fog is
//! passed to `draw` (the game owns it, shared with the map screen), and so
//! is the clock (`performance.now()`, milliseconds). The sheet is an
//! [`RgbaImage`]; none is an image not loaded yet. Markers are set with
//! `set_markers` (SHAG redraws when the array is replaced). The game calls
//! [`Minimap::click`] when the minimap is clicked.

use std::f64::consts::PI;
use std::rc::Rc;

use shagger_shared::js::{js_atan2, js_cos, js_hypot, js_number_to_string as jn, js_round, js_sin};

use crate::ui::canvas2d::{Canvas2d, CanvasImageSource, RgbaImage};
use crate::ui::fog_of_war::FogOfWar;
use crate::ui::hud_2d::Hud2d;
use crate::ui::map_overlay::{MapMarker, MapMarkerIcon};

/// `MinimapColors`.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimapColors {
    /// Outline, background and the N's letter.
    pub ink: String,
    /// The rim and its light edge.
    pub rim: String,
    pub rim_light: String,
    /// The dark edge inside the rim, as "r, g, b".
    pub shade: String,
    /// Plain markers.
    pub text: String,
    /// The N tab and outpost markers.
    pub accent: String,
    /// Exit markers.
    pub exit: String,
    /// The player's arrow, blinking between the two.
    pub player: String,
    pub player_blink: String,
}

impl Default for MinimapColors {
    fn default() -> Self {
        Self {
            ink: "#101114".into(),
            rim: "#3c3f45".into(),
            rim_light: "#6a6e76".into(),
            shade: "10, 11, 14".into(),
            text: "#eeeeee".into(),
            accent: "#e0c060".into(),
            exit: "#80c8c0".into(),
            player: "#ff5a3c".into(),
            player_blink: "#ffd0a0".into(),
        }
    }
}

/// `MinimapOptions`.
#[derive(Clone)]
pub struct MinimapOptions {
    /// The sheet, the same image the map screen shows; `None` until loaded.
    pub image: Option<Rc<RgbaImage>>,
    /// Sheet pixels per fog cell.
    pub cell_size: f64,
    /// Diameter on screen, CSS pixels (default 200).
    pub size: Option<f64>,
    /// Screen pixels per sheet pixel (default 2): how far it reaches.
    pub pixel_scale: Option<f64>,
    /// Sit in the parent's layout instead of being fixed to the screen;
    /// `place` then does nothing.
    pub inline: bool,
    pub colors: MinimapColors,
}

/// `MinimapPointer`: where the tracked goal is, in sheet pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct MinimapPointer {
    pub x: f64,
    pub y: f64,
    pub color: String,
    /// A time (milliseconds) the pointer pulses after, for a new step.
    pub pulse: Option<f64>,
    /// A lead, not a place: a dashed circle of this radius (sheet pixels).
    pub radius: Option<f64>,
}

/// `MinimapView`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinimapView {
    /// The player on the sheet, pixels.
    pub x: f64,
    pub y: f64,
    /// The camera's heading: what is up on the screen.
    pub camera: f64,
    /// The player's facing; the camera's when unknown.
    pub facing: Option<f64>,
}

/// `Minimap`.
pub struct Minimap {
    /// The tracked goal (none by default).
    pub pointer: Option<MinimapPointer>,
    /// Hold north up instead of turning with the camera.
    pub north_up: bool,
    pub on_click: Option<Box<dyn FnMut()>>,
    options: MinimapOptions,
    markers: Vec<MapMarker>,
    markers_serial: u64,
    canvas: Canvas2d,
    size: f64,
    scale: f64,
    fog_canvas: Canvas2d,
    fog_revision: i64,
    drawn: String,
    drawn_markers: Option<u64>,
    visible: bool,
    left: f64,
    top: f64,
}

/// `Math.floor(now / 400) % 2`, as JavaScript computes it.
fn blink(now: f64) -> f64 {
    (now / 400.0).floor() % 2.0
}

/// The goal's pulse growth.
fn grow_of(goal: &MinimapPointer, now: f64) -> f64 {
    let pulse = goal.pulse.map_or(f64::INFINITY, |p| now - p);
    if pulse < 1800.0 {
        1.0 + 0.6 * js_sin((pulse / 600.0) * PI).abs()
    } else {
        1.0
    }
}

impl Minimap {
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn new(options: MinimapOptions) -> Self {
        let size = options.size.unwrap_or(200.0);
        let scale = options.pixel_scale.unwrap_or(2.0);
        let art = js_round(size / scale);
        let art = if art > 0.0 { art as u32 } else { 0 };
        Self {
            pointer: None,
            north_up: false,
            on_click: None,
            markers: Vec::new(),
            markers_serial: 0,
            canvas: Canvas2d::new(art, art),
            size,
            scale,
            fog_canvas: Canvas2d::new(300, 150),
            fog_revision: -1,
            drawn: String::new(),
            drawn_markers: None,
            visible: false,
            left: 16.0,
            top: 16.0,
            options,
        }
    }

    /// The markers (SHAG's `markers`).
    #[must_use]
    pub fn markers(&self) -> &[MapMarker] {
        &self.markers
    }

    /// `markers = list`: the next `draw` redraws.
    pub fn set_markers(&mut self, markers: Vec<MapMarker>) {
        self.markers = markers;
        self.markers_serial += 1;
    }

    /// The sheet, once loaded.
    pub fn set_image(&mut self, image: Option<Rc<RgbaImage>>) {
        self.options.image = image;
    }

    pub fn set_visible(&mut self, on: bool) {
        self.visible = on;
    }

    #[must_use]
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// Where its top-left corner sits, CSS pixels.
    pub fn place(&mut self, left: f64, top: f64) {
        if self.options.inline {
            return;
        }
        self.left = js_round(left);
        self.top = js_round(top);
    }

    /// Its box, `[left, top, size, size]` CSS pixels (for an inline one,
    /// from where the game lays it).
    #[must_use]
    pub fn root_rect(&self) -> [f64; 4] {
        [self.left, self.top, self.size, self.size]
    }

    /// The canvas.
    pub fn canvas_mut(&mut self) -> &mut Canvas2d {
        &mut self.canvas
    }

    /// The fog's picture, one pixel per cell.
    pub fn fog_canvas_mut(&mut self) -> &mut Canvas2d {
        &mut self.fog_canvas
    }

    /// The minimap was clicked.
    pub fn click(&mut self) {
        if let Some(f) = &mut self.on_click {
            f();
        }
    }

    fn redraw_fog(&mut self, fog: &FogOfWar) {
        #[allow(clippy::cast_possible_wrap)]
        let revision = fog.revision as i64;
        if revision == self.fog_revision {
            return;
        }
        self.fog_revision = revision;
        #[allow(clippy::cast_possible_truncation)]
        let (cols, rows) = (fog.cols as u32, fog.rows as u32);
        self.fog_canvas.set_size(cols, rows);
        let mut img = self.fog_canvas.create_image_data(cols, rows);
        for r in 0..fog.rows {
            for c in 0..fog.cols {
                #[allow(clippy::cast_precision_loss)]
                if !fog.seen(c as f64, r as f64) {
                    img.data[(r * fog.cols + c) * 4 + 3] = 255;
                }
            }
        }
        self.fog_canvas.put_image_data(&img, 0, 0);
    }

    fn frame_key(&self, view: &MinimapView, turn: f64, fog: &FogOfWar, now: f64) -> String {
        let blink = blink(now);
        let goal_key = self.pointer.as_ref().map_or(String::new(), |goal| {
            let grow = grow_of(goal, now);
            format!(
                "{},{},{},{},{},{}",
                jn(goal.x),
                jn(goal.y),
                goal.color,
                jn(goal.radius.unwrap_or(0.0)),
                jn(grow),
                jn(((now / 120.0) % 4.0).floor())
            )
        });
        let loaded = u8::from(self.options.image.as_ref().is_some_and(|i| i.size().0 > 0));
        format!(
            "{},{},{},{},{},{loaded},{},{goal_key}",
            jn(view.x),
            jn(view.y),
            jn(turn),
            jn(view.facing.unwrap_or(view.camera)),
            fog.revision,
            jn(blink)
        )
    }

    /// Draw it for this frame at `now` (skipped when nothing in it changed
    /// since the last).
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn draw(&mut self, view: &MinimapView, fog: &FogOfWar, now: f64) {
        let turn_now = if self.north_up { 0.0 } else { view.camera };
        let key = self.frame_key(view, turn_now, fog, now);
        if key == self.drawn && self.drawn_markers == Some(self.markers_serial) {
            return;
        }
        self.drawn = key;
        self.drawn_markers = Some(self.markers_serial);
        let colors = self.options.colors.clone();
        let ink = colors.ink.as_str();
        let cell_size = self.options.cell_size;
        let image = self.options.image.clone();
        let n = f64::from(self.canvas.width());
        let c = n / 2.0;
        let radius = c - 3.0;
        let turn = if self.north_up { 0.0 } else { view.camera };
        let ctx = &mut self.canvas;
        ctx.set_image_smoothing_enabled(false);
        ctx.clear_rect(0.0, 0.0, n, n);

        // The map, turned round the player
        ctx.save();
        ctx.begin_path();
        ctx.arc(c, c, radius, 0.0, PI * 2.0, false);
        ctx.clip();
        ctx.set_fill_style(ink);
        ctx.fill_rect(0.0, 0.0, n, n);
        ctx.translate(c, c);
        ctx.rotate(-turn);
        if let Some(image) = &image
            && image.size().0 > 0
        {
            ctx.draw_image(image.as_ref(), -view.x, -view.y);
        }
        self.redraw_fog(fog);
        let ctx = &mut self.canvas;
        ctx.set_global_alpha(0.86);
        ctx.draw_image_scaled(
            &self.fog_canvas,
            -view.x,
            -view.y,
            fog.cols as f64 * cell_size,
            fog.rows as f64 * cell_size,
        );
        ctx.set_global_alpha(1.0);
        // Markers where the fog is cleared, upright whatever the turn
        for m in &self.markers {
            let dx = m.x - view.x;
            let dy = m.y - view.y;
            if dx * dx + dy * dy > (radius + 4.0) * (radius + 4.0) {
                continue;
            }
            if !m.known && !fog.seen((m.x / cell_size).floor(), (m.y / cell_size).floor()) {
                continue;
            }
            ctx.save();
            ctx.translate(js_round(dx), js_round(dy));
            ctx.rotate(turn);
            let fill = match m.icon {
                MapMarkerIcon::Outpost => &colors.accent,
                MapMarkerIcon::Exit => &colors.exit,
                _ => &colors.text,
            };
            ctx.set_fill_style(ink);
            ctx.fill_rect(-2.0, -2.0, 4.0, 4.0);
            ctx.set_fill_style(fill);
            ctx.fill_rect(-1.0, -1.0, 2.0, 2.0);
            ctx.restore();
        }
        ctx.restore();

        // The goal inside the circle, where it is
        let goal = self.pointer.clone();
        let mut rim_goal: Option<(f64, bool, f64)> = None;
        if let Some(goal) = &goal {
            let dx = goal.x - view.x;
            let dy = goal.y - view.y;
            let d = js_hypot(&[dx, dy]);
            let grow = grow_of(goal, now);
            let lead = goal.radius.filter(|r| *r != 0.0 && !r.is_nan());
            if let Some(goal_radius) = lead.filter(|r| d < radius + r) {
                // A lead's circle, turned with the map
                ctx.save();
                ctx.begin_path();
                ctx.arc(c, c, radius, 0.0, PI * 2.0, false);
                ctx.clip();
                let sx = c + js_cos(-turn) * dx - js_sin(-turn) * dy;
                let sy = c + js_sin(-turn) * dx + js_cos(-turn) * dy;
                ctx.set_line_dash(&[2.0, 2.0]);
                ctx.set_line_width(1.5);
                ctx.set_stroke_style(&goal.color);
                ctx.begin_path();
                ctx.arc(sx, sy, goal_radius * grow, 0.0, PI * 2.0, false);
                ctx.stroke();
                ctx.restore();
                if d > goal_radius {
                    rim_goal = (d > radius - 6.0).then(|| (js_atan2(sy - c, sx - c), true, grow));
                }
            } else if d < radius - 6.0 {
                let sx = js_round(c + js_cos(-turn) * dx - js_sin(-turn) * dy);
                let sy = js_round(c + js_sin(-turn) * dx + js_cos(-turn) * dy);
                let k = js_round(4.0 * grow);
                ctx.set_fill_style(ink);
                ctx.begin_path();
                ctx.move_to(sx, sy - k - 1.0);
                ctx.line_to(sx + k + 1.0, sy);
                ctx.line_to(sx, sy + k + 1.0);
                ctx.line_to(sx - k - 1.0, sy);
                ctx.close_path();
                ctx.fill();
                ctx.set_fill_style(&goal.color);
                ctx.begin_path();
                ctx.move_to(sx, sy - k);
                ctx.line_to(sx + k, sy);
                ctx.line_to(sx, sy + k);
                ctx.line_to(sx - k, sy);
                ctx.close_path();
                ctx.fill();
                ctx.set_stroke_style(&goal.color);
                ctx.set_line_width(1.0);
                ctx.begin_path();
                ctx.arc(sx, sy, 7.0 + ((now / 120.0) % 4.0).floor(), 0.0, PI * 2.0, false);
                ctx.stroke();
            } else {
                // Screen direction of the goal on the turned map
                let ax = js_cos(-turn) * dx - js_sin(-turn) * dy;
                let ay = js_sin(-turn) * dx + js_cos(-turn) * dy;
                rim_goal = Some((js_atan2(ay, ax), d < radius * 2.2, grow));
            }
        }

        // A soft dark edge inside the rim, so the map sinks into the frame
        let mut shade = ctx.create_radial_gradient(c, c, radius * 0.7, c, c, radius);
        shade.add_color_stop(0.0, &format!("rgba({}, 0)", colors.shade));
        shade.add_color_stop(1.0, &format!("rgba({}, 0.86)", colors.shade));
        ctx.set_fill_gradient(&shade);
        ctx.begin_path();
        ctx.arc(c, c, radius, 0.0, PI * 2.0, false);
        ctx.fill();

        // The rim
        ctx.set_line_width(3.0);
        ctx.set_stroke_style(ink);
        ctx.begin_path();
        ctx.arc(c, c, radius + 1.5, 0.0, PI * 2.0, false);
        ctx.stroke();
        ctx.set_line_width(2.0);
        ctx.set_stroke_style(&colors.rim);
        ctx.begin_path();
        ctx.arc(c, c, radius, 0.0, PI * 2.0, false);
        ctx.stroke();
        ctx.set_line_width(1.0);
        ctx.set_stroke_style(&colors.rim_light);
        ctx.begin_path();
        ctx.arc(c, c, radius - 1.5, PI, PI * 1.5, false);
        ctx.stroke();

        // The goal off the minimap: a dot on the rim and a chevron inside pointing out
        if let (Some(goal), Some((a, near, grow))) = (&goal, rim_goal) {
            let rx = js_round(c + js_cos(a) * radius);
            let ry = js_round(c + js_sin(a) * radius);
            let k = (if near { 5.0 } else { 4.0 }) * grow;
            ctx.set_fill_style(ink);
            ctx.begin_path();
            ctx.arc(rx, ry, k + 1.5, 0.0, PI * 2.0, false);
            ctx.fill();
            ctx.set_fill_style(&goal.color);
            ctx.begin_path();
            ctx.arc(rx, ry, k, 0.0, PI * 2.0, false);
            ctx.fill();
            let ix = c + js_cos(a) * (radius - 11.0);
            let iy = c + js_sin(a) * (radius - 11.0);
            ctx.begin_path();
            ctx.move_to(ix + js_cos(a) * 4.0, iy + js_sin(a) * 4.0);
            ctx.line_to(ix + js_cos(a + 2.4) * 4.0, iy + js_sin(a + 2.4) * 4.0);
            ctx.line_to(ix + js_cos(a - 2.4) * 4.0, iy + js_sin(a - 2.4) * 4.0);
            ctx.close_path();
            ctx.fill();
        }

        // N on the rim, where north is
        let nx = js_round(c + js_sin(-turn) * radius);
        let ny = js_round(c - js_cos(-turn) * radius);
        ctx.set_fill_style(ink);
        ctx.fill_rect(nx - 5.0, ny - 5.0, 10.0, 10.0);
        ctx.set_fill_style(&colors.accent);
        ctx.fill_rect(nx - 4.0, ny - 4.0, 8.0, 8.0);
        self.letter_n(nx - 2.0, ny - 2.0);

        // The player at the centre, pointing their facing on this view
        let facing = view.facing.unwrap_or(view.camera) - turn;
        let ctx = &mut self.canvas;
        ctx.save();
        ctx.translate(c, c);
        ctx.rotate(facing);
        ctx.begin_path();
        ctx.move_to(0.0, -7.0);
        ctx.line_to(5.0, 5.0);
        ctx.line_to(0.0, 2.0);
        ctx.line_to(-5.0, 5.0);
        ctx.close_path();
        ctx.set_line_join("round");
        ctx.set_line_width(3.0);
        ctx.set_stroke_style(ink);
        ctx.stroke();
        ctx.set_fill_style(if blink(now) != 0.0 {
            &colors.player_blink
        } else {
            &colors.player
        });
        ctx.fill();
        ctx.restore();
    }

    /// A 4 x 4 pixel N in ink.
    fn letter_n(&mut self, x: f64, y: f64) {
        const ROWS: [&[u8; 4]; 4] = [b"#..#", b"##.#", b"#.##", b"#..#"];
        self.canvas.set_fill_style(&self.options.colors.ink);
        for (r, row) in ROWS.iter().enumerate() {
            for (k, &ch) in row.iter().enumerate() {
                if ch == b'#' {
                    #[allow(clippy::cast_precision_loss)]
                    self.canvas.fill_rect(x + k as f64, y + r as f64, 1.0, 1.0);
                }
            }
        }
    }

    /// Draws it into a HUD batch as hard pixels at its box, when visible.
    #[allow(clippy::cast_possible_truncation)]
    pub fn draw_hud(&self, hud: &mut Hud2d) {
        if !self.visible {
            return;
        }
        let [x, y, w, _] = self.root_rect();
        let k = (w / f64::from(self.canvas.width().max(1))) as f32;
        self.canvas.draw_to_hud(hud, x as f32, y as f32, k, k, None, 1.0);
    }

    /// The pixel scale (screen pixels per sheet pixel).
    #[must_use]
    pub fn pixel_scale(&self) -> f64 {
        self.scale
    }
}
