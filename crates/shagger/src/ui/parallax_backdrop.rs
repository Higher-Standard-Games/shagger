//! SHAG `src/engine/ui/ParallaxBackdrop.ts`: a pixel-art title screen
//! backdrop, a stack of PNG layers that slide apart with the pointer
//! (parallax), with live searchlight beams and falling snow
//! (`effects::pixel_beams`, `effects::pixel_snow`) drawn into their layers
//! each frame.
//!
//! The layers come from a manifest (`layers.json`):
//!
//! ```text
//! { view: { width, height, pad }, layers: [{ name, file, depth, animated? }],
//!   beams?: PixelBeam[], snow?: PixelFlake[], logo?: "logo.png" }
//! ```
//!
//! Layers are `width + 2 * pad` wide so they can slide; `depth` is how far
//! a layer moves (0 fixed, 1 the foreground). A layer marked
//! `animated: "beams"` or `"snow"` is drawn live from the manifest's lists,
//! its PNG only a still for reduced motion. The logo stays put over
//! everything.
//!
//! The canvas keeps the art's own pixels (480 x 270, say) and is scaled up
//! with nearest-neighbour sampling to cover its parent; `layout` says where
//! a view pixel lands on screen, so a game can lay real buttons over the
//! art. With `fit_overlay` the logo goes on its own canvas and
//! `layout.overlay` gives a second, never larger scale at which the whole
//! view height fits the window, for the logo and the buttons.
//!
//! What changed (SHAG's is DOM): the canvases are [`Canvas2d`]s the game
//! shows as textures, sampled nearest, at [`ParallaxBackdrop::canvas_rect`]
//! and [`ParallaxBackdrop::logo_rect`] (the CSS boxes SHAG sets). The
//! parent's size comes to `new` and `layout` (SHAG's `ResizeObserver`),
//! the pointer to `on_pointer` and `on_leave`, the clock (milliseconds,
//! `performance.now()`) to `new` and `frame`, which draws while playing
//! (SHAG's `requestAnimationFrame` loop). Reduced motion is the game's
//! answer to `prefers-reduced-motion`.

use std::path::Path;

use serde::Deserialize;
use shagger_shared::js::{js_max, js_min, js_round, js_sin};

use crate::effects::pixel_beams::{PixelBeam, draw_pixel_beams};
use crate::effects::pixel_snow::{PixelFlake, draw_pixel_snow};
use crate::ui::canvas2d::{Canvas2d, ImageData, RgbaImage};

/// `BackdropLayer`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct BackdropLayer {
    pub name: String,
    pub file: String,
    pub depth: f64,
    /// `"beams"` or `"snow"`.
    #[serde(default)]
    pub animated: Option<String>,
}

/// The manifest's `view`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct BackdropView {
    pub width: u32,
    pub height: u32,
    pub pad: u32,
}

/// `BackdropManifest`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct BackdropManifest {
    pub view: BackdropView,
    pub layers: Vec<BackdropLayer>,
    #[serde(default)]
    pub beams: Option<Vec<PixelBeam>>,
    #[serde(default)]
    pub snow: Option<Vec<PixelFlake>>,
    #[serde(default)]
    pub logo: Option<String>,
}

/// `BackdropLayout`: where the view sits on screen, CSS pixels per view
/// pixel and the view's top-left corner in its parent.
#[derive(Debug, Clone, PartialEq)]
pub struct BackdropLayout {
    pub scale: f64,
    pub left: f64,
    pub top: f64,
    /// With `fit_overlay`: where the logo sits, at a scale that keeps the
    /// whole view height on screen.
    pub overlay: Option<Box<BackdropLayout>>,
}

/// `onLayout`.
pub type OnLayout = Box<dyn FnMut(&BackdropLayout)>;

/// `ParallaxBackdropOptions`.
#[derive(Default)]
pub struct ParallaxBackdropOptions {
    /// How far (in view pixels) the foreground slides from the centre to an edge. Default 14.
    pub reach: Option<f64>,
    /// Gentle sway while the pointer is away. Default true (off with reduced motion).
    pub sway: Option<bool>,
    /// View pixels across the centre that must stay on screen on narrow windows.
    pub keep_visible: Option<f64>,
    /// Keep the logo (and `layout.overlay`) inside the window height. Default false.
    pub fit_overlay: bool,
    /// Called whenever the layout changes.
    pub on_layout: Option<OnLayout>,
}

/// `ParallaxBackdrop`.
pub struct ParallaxBackdrop {
    pub manifest: BackdropManifest,
    canvas: Canvas2d,
    live: Canvas2d,
    live_data: ImageData,
    logo_canvas: Option<Canvas2d>,
    images: Vec<RgbaImage>,
    logo: Option<RgbaImage>,
    options: ParallaxBackdropOptions,
    still: bool,
    running: bool,
    target: Option<f64>,
    shift: f64,
    start: f64,
    current: BackdropLayout,
    parent: [f64; 2],
}

impl ParallaxBackdrop {
    /// `load`: reads the manifest at `path` and its images (PNGs, relative
    /// to it), then builds the backdrop as [`Self::new`] does.
    pub fn load(
        path: &Path,
        options: ParallaxBackdropOptions,
        parent: [f64; 2],
        reduced_motion: bool,
        now: f64,
    ) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("Could not load {}: {e}", path.display()))?;
        let manifest: BackdropManifest =
            serde_json::from_str(&text).map_err(|e| format!("Could not load {}: {e}", path.display()))?;
        let base = path.parent().unwrap_or_else(|| Path::new(""));
        let read = |file: &str| -> Result<RgbaImage, String> {
            let image = image::open(base.join(file)).map_err(|e| format!("Could not load {file}: {e}"))?;
            let rgba = image.to_rgba8();
            Ok(RgbaImage::from_rgba(rgba.width(), rgba.height(), rgba.as_raw()))
        };
        let images = manifest
            .layers
            .iter()
            .map(|l| read(&l.file))
            .collect::<Result<Vec<_>, _>>()?;
        let logo = manifest.logo.as_deref().map(read).transpose()?;
        Ok(Self::new(manifest, images, logo, options, parent, reduced_motion, now))
    }

    /// The backdrop over a parent of `parent` CSS pixels (its client size),
    /// drawn once at `now`. `images` are the layers' images in order.
    #[must_use]
    pub fn new(
        manifest: BackdropManifest,
        images: Vec<RgbaImage>,
        logo: Option<RgbaImage>,
        options: ParallaxBackdropOptions,
        parent: [f64; 2],
        reduced_motion: bool,
        now: f64,
    ) -> Self {
        let BackdropView { width, height, pad } = manifest.view;
        let mut canvas = Canvas2d::new(width, height);
        canvas.set_image_smoothing_enabled(false);
        let live = Canvas2d::new(width + 2 * pad, height);
        let live_data = live.create_image_data(width + 2 * pad, height);
        let logo_canvas = match (&logo, options.fit_overlay) {
            (Some(image), true) => {
                use crate::ui::canvas2d::CanvasImageSource;
                let (w, h) = image.size();
                let mut c = Canvas2d::new(w, h);
                c.set_image_smoothing_enabled(false);
                c.draw_image(image, 0.0, 0.0);
                Some(c)
            }
            _ => None,
        };
        let mut backdrop = Self {
            manifest,
            canvas,
            live,
            live_data,
            logo_canvas,
            images,
            logo,
            options,
            still: reduced_motion,
            running: false,
            target: None,
            shift: 0.0,
            start: now,
            current: BackdropLayout {
                scale: 1.0,
                left: 0.0,
                top: 0.0,
                overlay: None,
            },
            parent,
        };
        backdrop.layout(parent);
        backdrop.draw(now);
        backdrop
    }

    /// `layoutNow`: where the view is on screen now.
    #[must_use]
    pub fn layout_now(&self) -> &BackdropLayout {
        &self.current
    }

    /// The canvas (the view's pixels).
    #[must_use]
    pub fn canvas(&self) -> &Canvas2d {
        &self.canvas
    }

    /// The canvas, to record or read its calls.
    pub fn canvas_mut(&mut self) -> &mut Canvas2d {
        &mut self.canvas
    }

    /// The logo's own canvas, with `fit_overlay` and a logo.
    #[must_use]
    pub fn logo_canvas(&self) -> Option<&Canvas2d> {
        self.logo_canvas.as_ref()
    }

    /// Where the canvas is drawn in the parent, `[left, top, width, height]` CSS pixels.
    #[must_use]
    pub fn canvas_rect(&self) -> [f64; 4] {
        let v = self.manifest.view;
        let s = self.current.scale;
        [
            self.current.left,
            self.current.top,
            f64::from(v.width) * s,
            f64::from(v.height) * s,
        ]
    }

    /// Where the logo canvas is drawn, with `fit_overlay` and a logo.
    #[must_use]
    pub fn logo_rect(&self) -> Option<[f64; 4]> {
        self.logo_canvas.as_ref()?;
        let o = self.current.overlay.as_ref()?;
        let v = self.manifest.view;
        Some([
            o.left,
            o.top,
            f64::from(v.width) * o.scale,
            f64::from(v.height) * o.scale,
        ])
    }

    /// `layout`: scale the view to cover the parent (`parent` CSS pixels),
    /// centred, at a whole or half number of screen pixels per art pixel.
    pub fn layout(&mut self, parent: [f64; 2]) {
        self.parent = parent;
        let width = f64::from(self.manifest.view.width);
        let height = f64::from(self.manifest.view.height);
        let [w, h] = parent;
        let cover = js_max(w / width, h / height);
        let mut scale = if cover >= 2.0 {
            (cover * 2.0).ceil() / 2.0
        } else {
            cover
        };
        if let Some(keep) = self.options.keep_visible
            && keep != 0.0
            && !keep.is_nan()
        {
            scale = js_min(scale, w / keep);
        }
        let left = js_round((w - width * scale) / 2.0);
        let top = js_round((h - height * scale) / 2.0);
        self.current = BackdropLayout {
            scale,
            left,
            top,
            overlay: None,
        };
        if self.options.fit_overlay {
            let fit = h / height;
            let fitted = js_min(scale, if fit >= 2.0 { (fit * 2.0).floor() / 2.0 } else { fit });
            self.current.overlay = Some(Box::new(BackdropLayout {
                scale: fitted,
                left: js_round((w - width * fitted) / 2.0),
                top: js_round((h - height * fitted) / 2.0),
                overlay: None,
            }));
        }
        if let Some(on_layout) = &mut self.options.on_layout {
            on_layout(&self.current);
        }
    }

    /// Start animating (beams, snow, parallax).
    pub fn play(&mut self) {
        self.running = true;
    }

    /// Stop animating; the last frame stays.
    pub fn pause(&mut self) {
        self.running = false;
    }

    #[must_use]
    pub fn playing(&self) -> bool {
        self.running
    }

    /// One animation frame at `now` (milliseconds): draws while playing.
    pub fn frame(&mut self, now: f64) {
        if self.running {
            self.draw(now);
        }
    }

    /// `pointermove` over the parent: the pointer's `client_x` and the
    /// parent's left edge and width on screen.
    pub fn on_pointer(&mut self, client_x: f64, rect_left: f64, rect_width: f64) {
        self.target = Some(((client_x - rect_left) / rect_width - 0.5) * -2.0 * self.options.reach.unwrap_or(14.0));
    }

    /// `pointerleave`.
    pub fn on_leave(&mut self) {
        self.target = None;
    }

    fn draw(&mut self, now: f64) {
        let BackdropView { width, height, pad } = self.manifest.view;
        let seconds = (now - self.start) / 1000.0;
        let moving = !self.still;
        let sway = if moving && self.options.sway != Some(false) {
            js_sin(seconds / 2.6) * 10.0
        } else {
            0.0
        };
        self.shift += (self.target.unwrap_or(sway) - self.shift) * if moving { 0.08 } else { 1.0 };
        self.canvas.clear_rect(0.0, 0.0, f64::from(width), f64::from(height));
        for (i, layer) in self.manifest.layers.iter().enumerate() {
            let x = js_round(-f64::from(pad) + self.shift * layer.depth);
            let animated = layer.animated.as_deref();
            if moving {
                let drawn = match animated {
                    Some("beams") => self.manifest.beams.as_deref().map(|list| {
                        draw_pixel_beams(&mut self.live_data, list, seconds, true);
                    }),
                    Some("snow") => self.manifest.snow.as_deref().map(|list| {
                        draw_pixel_snow(&mut self.live_data, list, seconds, true);
                    }),
                    _ => None,
                };
                if drawn.is_some() {
                    self.live.put_image_data(&self.live_data, 0, 0);
                    self.canvas.draw_image(&self.live, x, 0.0);
                    continue;
                }
            }
            if let Some(image) = self.images.get(i) {
                self.canvas.draw_image(image, x, 0.0);
            }
        }
        if let Some(logo) = &self.logo
            && self.logo_canvas.is_none()
        {
            self.canvas.draw_image(logo, 0.0, 0.0);
        }
    }

    /// The live layer's buffer as last drawn (beams or snow).
    #[must_use]
    pub fn live_data(&self) -> &ImageData {
        &self.live_data
    }
}
