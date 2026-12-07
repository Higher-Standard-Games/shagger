//! SHAG `src/engine/ui/Cutscene.ts`: a short full-screen cutscene over the
//! game. A small pixel canvas (drawn crisp, scaled up to fill the window)
//! between black letterbox bars, faded in from black and out to black. What
//! is on the canvas is the caller's: a `draw` callback gets the canvas, the
//! art size and the time, once per frame. Meant for in-between moments (a
//! taxi ride, a run through smoke).
//!
//! What changed (SHAG's is a DOM layer): the scene's state is kept here and
//! the game draws it each frame with [`Cutscene::draw_hud`] (or reads
//! [`Cutscene::layout`] and the state): the black root, the picture (the
//! [`Canvas2d`] as a texture, sampled nearest, covering its box between the
//! bars) and the black veil over it. The clock is the game's, in
//! milliseconds (`performance.now()`): `play(now)` starts, and `frame(now)`
//! is SHAG's `requestAnimationFrame` tick; it returns true once the scene
//! has faded out (SHAG's promise settling). `release(now, seconds)` and
//! later frames do what SHAG's `release` does with its frame and timer.

use shagger_shared::js::{js_max, js_min};

use crate::ui::canvas2d::Canvas2d;
use crate::ui::hud_2d::{Hud2d, HudImage};

/// `CutsceneOptions`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutsceneOptions {
    /// Art pixels across and down (the picture between the bars).
    pub width: u32,
    pub height: u32,
    /// Seconds of picture, fades included.
    pub seconds: f64,
    /// Fade in and out (seconds).
    pub fade: f64,
    /// Letterbox bar height as a share of the window height, each.
    pub bars: f64,
    /// Keep the screen black after the scene until `release`.
    pub hold: bool,
    /// Seconds fading the game itself to black before the picture (0: start on black).
    pub lead: f64,
}

impl Default for CutsceneOptions {
    fn default() -> Self {
        Self {
            width: 320,
            height: 136,
            seconds: 3.0,
            fade: 0.35,
            bars: 0.12,
            hold: false,
            lead: 0.0,
        }
    }
}

/// `CutsceneDraw`: `(canvas, w, h, t, seconds)`.
pub type CutsceneDraw = Box<dyn FnMut(&mut Canvas2d, f64, f64, f64, f64)>;

/// Where the scene's parts are in a window, CSS pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutsceneLayout {
    /// The canvas element's box (`top: bars`, `height: 1 - 2 bars`), `[x, y, w, h]`.
    pub picture: [f64; 4],
    /// Where the art lands in it (`object-fit: cover`, centred), `[x, y, w, h]`;
    /// it is cut to `picture`.
    pub art: [f64; 4],
}

#[derive(Debug, Clone, Copy)]
struct Playing {
    begin: f64,
    start: f64,
}

#[derive(Debug, Clone, Copy)]
struct Release {
    /// When the veil starts to fade (the next frame), and the timer.
    fade_from: Option<f64>,
    seconds: f64,
    done_at: f64,
}

/// `Cutscene`.
pub struct Cutscene {
    draw: CutsceneDraw,
    options: CutsceneOptions,
    canvas: Canvas2d,
    /// `root.style.display` is `block`.
    pub shown: bool,
    /// `root.style.background` is `#000` (else transparent).
    pub background_black: bool,
    /// `canvas.style.visibility` is `hidden`.
    pub canvas_hidden: bool,
    /// `canvas.style.display` is `none`.
    pub canvas_removed: bool,
    /// `veil.style.opacity`.
    pub veil_opacity: f64,
    playing: Option<Playing>,
    release: Option<Release>,
}

impl Cutscene {
    #[must_use]
    pub fn new(draw: CutsceneDraw, options: CutsceneOptions) -> Self {
        Self {
            draw,
            canvas: Canvas2d::new(options.width, options.height),
            options,
            shown: false,
            background_black: true,
            canvas_hidden: false,
            canvas_removed: false,
            veil_opacity: 1.0,
            playing: None,
            release: None,
        }
    }

    #[must_use]
    pub fn options(&self) -> &CutsceneOptions {
        &self.options
    }

    /// The art canvas.
    #[must_use]
    pub fn canvas(&self) -> &Canvas2d {
        &self.canvas
    }

    pub fn canvas_mut(&mut self) -> &mut Canvas2d {
        &mut self.canvas
    }

    /// Whether a `play` is running (its promise not settled).
    #[must_use]
    pub fn playing(&self) -> bool {
        self.playing.is_some()
    }

    /// Fade in from black, play, fade out to black, from `now` on.
    pub fn play(&mut self, now: f64) {
        let o = self.options;
        self.shown = true;
        self.veil_opacity = if o.lead > 0.0 { 0.0 } else { 1.0 };
        self.background_black = o.lead <= 0.0;
        self.canvas_hidden = o.lead > 0.0;
        self.canvas.set_image_smoothing_enabled(false);
        self.playing = Some(Playing {
            begin: now,
            start: now + o.lead * 1000.0,
        });
    }

    /// One animation frame at `now` (milliseconds). Returns true when a
    /// `play` finished in it.
    pub fn frame(&mut self, now: f64) -> bool {
        self.release_frame(now);
        let Some(p) = self.playing else {
            return false;
        };
        let o = self.options;
        if now < p.start {
            // The game fades to black first
            self.veil_opacity = js_min(1.0, (now - p.begin) / js_max(1.0, o.lead * 1000.0));
            return false;
        }
        self.background_black = true;
        self.canvas_hidden = false;
        let t = (now - p.start) / 1000.0;
        (self.draw)(
            &mut self.canvas,
            f64::from(o.width),
            f64::from(o.height),
            js_min(t, o.seconds),
            o.seconds,
        );
        let edge = js_min(t, o.seconds - t);
        self.veil_opacity = js_max(0.0, js_min(1.0, 1.0 - edge / js_max(0.01, o.fade)));
        if t >= o.seconds {
            self.finish();
            return true;
        }
        false
    }

    fn finish(&mut self) {
        self.veil_opacity = 1.0;
        if !self.options.hold {
            self.shown = false;
        }
        self.playing = None;
    }

    /// Fade the held black away over `seconds` and hide the scene.
    pub fn release(&mut self, now: f64, seconds: f64) {
        self.background_black = false;
        self.canvas_removed = true;
        self.release = Some(Release {
            fade_from: None,
            seconds,
            done_at: now + seconds * 1000.0 + 50.0,
        });
    }

    fn release_frame(&mut self, now: f64) {
        let Some(r) = &mut self.release else {
            return;
        };
        if r.fade_from.is_none() {
            r.fade_from = Some(now);
            self.veil_opacity = 0.0;
        }
        if now >= r.done_at {
            self.release = None;
            self.shown = false;
            self.background_black = true;
            self.canvas_removed = false;
            self.veil_opacity = 1.0;
        }
    }

    /// The veil's opacity on screen at `now`: `veil_opacity`, or during a
    /// release's CSS transition (linear over its seconds) the value on the
    /// way from 1 to 0.
    #[must_use]
    pub fn veil_alpha(&self, now: f64) -> f64 {
        match self.release {
            Some(Release {
                fade_from: Some(from),
                seconds,
                ..
            }) if seconds > 0.0 => (1.0 - (now - from) / (seconds * 1000.0)).clamp(0.0, 1.0),
            _ => self.veil_opacity,
        }
    }

    /// Where the picture and the art go in a `width` x `height` window.
    #[must_use]
    pub fn layout(&self, width: f64, height: f64) -> CutsceneLayout {
        let o = self.options;
        let picture = [0.0, o.bars * height, width, (1.0 - 2.0 * o.bars) * height];
        let (aw, ah) = (f64::from(o.width), f64::from(o.height));
        let cover = js_max(picture[2] / aw, picture[3] / ah);
        let (w, h) = (aw * cover, ah * cover);
        let art = [
            picture[0] + (picture[2] - w) / 2.0,
            picture[1] + (picture[3] - h) / 2.0,
            w,
            h,
        ];
        CutsceneLayout { picture, art }
    }

    /// Draws the scene over a `width` x `height` window into a HUD batch,
    /// with `image` the game's upload of [`Self::canvas`] (sampled
    /// nearest). The art is cut to its box by its texture coordinates.
    #[allow(clippy::cast_possible_truncation)]
    pub fn draw_hud(&self, hud: &mut Hud2d, image: HudImage, width: f64, height: f64, now: f64) {
        if !self.shown {
            return;
        }
        let black = [0.0, 0.0, 0.0, 1.0];
        if self.background_black {
            hud.rect(0.0, 0.0, width as f32, height as f32, black);
        }
        if !self.canvas_hidden && !self.canvas_removed {
            let CutsceneLayout { picture, art } = self.layout(width, height);
            // The art's part inside the picture box, in texture coordinates.
            let x0 = js_max(art[0], picture[0]);
            let y0 = js_max(art[1], picture[1]);
            let x1 = js_min(art[0] + art[2], picture[0] + picture[2]);
            let y1 = js_min(art[1] + art[3], picture[1] + picture[3]);
            let uv = |x: f64, y: f64| [((x - art[0]) / art[2]) as f32, ((y - art[1]) / art[3]) as f32];
            hud.image(
                image,
                x0 as f32,
                y0 as f32,
                (x1 - x0) as f32,
                (y1 - y0) as f32,
                uv(x0, y0),
                uv(x1, y1),
                [1.0; 4],
            );
        }
        let veil = self.veil_alpha(now);
        if veil > 0.0 {
            hud.rect(0.0, 0.0, width as f32, height as f32, [0.0, 0.0, 0.0, veil as f32]);
        }
    }
}
