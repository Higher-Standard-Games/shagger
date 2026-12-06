//! Port of SHAG `src/engine/effects/PostProcessingManager.ts`, its
//! watercolour section (`initWatercolor`): `r_watercolor` switches the
//! painting pass and the flat tones together, an `r_watercolor_*` cvar
//! tunes each of their settings (`watercolor_cvars`), and
//! `r_watercolor_mode 1` paints the world's lightmaps once instead.
//!
//! What changed: SHAG wires cvar `onChange` callbacks, a 150 ms timer and the
//! `map:loaded` / `map:unloading` events. SHAGGER's cvars keep no callbacks
//! and its games own the frame, so a game calls:
//! - [`Watercolor::set_map`] when a map loads (and with `None` before it
//!   unloads),
//! - [`Watercolor::update`] once a frame before `WorldRenderer::prepare`,
//! - [`Watercolor::image_processing`] for the frame's configuration (a
//!   watercolour is paper and pigment: bare paper must not vignette),
//! - [`Watercolor::apply`] between the scene and image processing, and
//!   hands what it returns to [`HdrTarget::resolve_through`].
//!
//! [`HdrTarget::resolve_through`]: crate::rendering::hdr_target::HdrTarget::resolve_through

use super::painted_lightmaps::PaintedLightmaps;
use super::watercolor_cvars::{read_paint_settings, read_texture_settings, read_tone_settings};
use super::watercolor_post_process::WatercolorPostProcess;
use crate::babylon::post_processes::image_processing_post_process::ImageProcessingConfiguration;
use crate::core::cvar::Cvars;
use crate::rendering::camera::Camera;
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HdrTarget;
use crate::rendering::world_renderer::WorldRenderer;
use shagger_shared::effects::wash_tones_plugin::WashTonesSettings;
use shagger_shared::effects::watercolor_texture_painter::LightmapPaintSettings;

/// `repaint`'s timer: a burst of changes (a config, a slider) settles into
/// one paint.
const REPAINT_DELAY: f64 = 0.15;

/// The watercolour style's state (`initWatercolor`'s closures).
pub struct Watercolor {
    pub pass: WatercolorPostProcess,
    lightmaps: Option<PaintedLightmaps>,
    /// The cvars' serial last read; `None` reads them on the next update.
    serial: Option<u64>,
    enabled: bool,
    tones: Option<WashTonesSettings>,
    texture_mode: bool,
    /// Seconds until the paint `repaint` asked for starts.
    paint_timer: Option<f64>,
    /// The texture cvars the last paint used, to repaint only on a change.
    paint_key: Option<(f64, LightmapPaintSettings)>,
}

impl Default for Watercolor {
    fn default() -> Self {
        Self::new()
    }
}

impl Watercolor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pass: WatercolorPostProcess::new(),
            lightmaps: None,
            serial: None,
            enabled: false,
            tones: None,
            texture_mode: false,
            paint_timer: None,
            paint_key: None,
        }
    }

    /// `r_watercolor`, as last read.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Whether the world's lightmaps are painted now (texture mode).
    #[must_use]
    pub fn lightmaps_painted(&self) -> bool {
        self.lightmaps.as_ref().is_some_and(|l| l.count() > 0)
    }

    /// A new map (`map:loaded`), or none (`map:unloading`, which drops the
    /// paint; the renderer goes with the map). In texture mode the new
    /// map's lightmaps are painted.
    pub fn set_map(&mut self, lightmaps: Option<PaintedLightmaps>) {
        self.lightmaps = lightmaps;
        self.paint_key = None;
        if self.texture_mode && self.lightmaps.is_some() {
            self.paint_timer = Some(REPAINT_DELAY);
        }
    }

    /// Reads the cvars when they changed, switches the pass and the tones,
    /// and paints or restores the lightmaps. `dt` is the frame's seconds.
    pub fn update(&mut self, cvars: &Cvars, gpu: &Gpu, world: Option<&mut WorldRenderer>, dt: f64) {
        if self.serial != Some(cvars.serial()) {
            self.serial = Some(cvars.serial());
            self.read(cvars);
        }
        if let Some(world) = world {
            if let Some(lightmaps) = &mut self.lightmaps {
                if !self.texture_mode {
                    lightmaps.dispose(gpu, world);
                    self.paint_key = None;
                    self.paint_timer = None;
                } else if let Some(timer) = &mut self.paint_timer {
                    *timer -= dt;
                    if *timer <= 0.0 {
                        self.paint_timer = None;
                        let tones = read_tone_settings(cvars);
                        let (scale, paint) = read_texture_settings(cvars);
                        let settings = LightmapPaintSettings {
                            tones: tones.tones,
                            cuts: tones.cuts,
                            full_light: tones.full_light,
                            softness: tones.softness,
                            uneven: tones.uneven,
                            blotch: tones.blotch,
                            paint,
                        };
                        if self.paint_key != Some((scale, settings)) {
                            self.paint_key = Some((scale, settings));
                            lightmaps.paint(settings, scale);
                        }
                    }
                }
                lightmaps.poll(gpu, world);
            }
            let painted = self.lightmaps_painted();
            world.set_wash_tones(self.tones.as_ref(), painted);
        }
    }

    /// `applyEnabled`, `applyTones`, `applyPaint`, `applyMode` and
    /// `applyToneSettings` at once.
    fn read(&mut self, cvars: &Cvars) {
        self.enabled = cvars.get_bool("r_watercolor");
        self.pass.set_enabled(self.enabled);
        self.pass.set(read_paint_settings(cvars));
        self.tones = (self.enabled && cvars.get_bool("r_watercolor_tones")).then(|| read_tone_settings(cvars));
        let texture_mode = self.enabled && cvars.get_int("r_watercolor_mode") == 1.0;
        self.pass.texture_space = texture_mode;
        self.texture_mode = texture_mode;
        if texture_mode {
            // Settled by the timer; a paint whose settings did not change is skipped.
            self.paint_timer = Some(REPAINT_DELAY);
        }
    }

    /// The frame's image processing: bare paper must not vignette while
    /// painting (bloom, which SHAG turns off too, SHAGGER does not draw).
    #[must_use]
    pub fn image_processing(&self, config: &ImageProcessingConfiguration) -> ImageProcessingConfiguration {
        let mut config = *config;
        if self.enabled {
            config.vignette = None;
        }
        config
    }

    /// Paints the scene in `hdr`: the colour to hand image processing, or
    /// `None` when the watercolour is off ([`WatercolorPostProcess::apply`]).
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &HdrTarget,
        camera: &Camera,
    ) -> Option<&wgpu::TextureView> {
        self.pass.apply(gpu, encoder, hdr, camera)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::watercolor_cvars::register_watercolor_cvars;

    #[test]
    fn the_cvars_switch_the_pass_tones_and_mode() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut cvars = Cvars::new(None, false);
        register_watercolor_cvars(&mut cvars);
        let mut w = Watercolor::new();
        w.update(&cvars, &gpu, None, 0.016);
        assert!(!w.is_enabled() && !w.pass.is_enabled() && w.tones.is_none());
        cvars.set("r_watercolor", 1);
        cvars.set("r_watercolor_outline", 0.75);
        w.update(&cvars, &gpu, None, 0.016);
        assert!(w.pass.is_enabled() && !w.pass.texture_space);
        assert_eq!(w.pass.settings.outline, 0.75);
        assert_eq!(w.tones, Some(WashTonesSettings::default()));
        cvars.set("r_watercolor_tones", 0);
        cvars.set("r_watercolor_mode", 1);
        w.update(&cvars, &gpu, None, 0.016);
        assert!(w.tones.is_none() && w.pass.texture_space && w.paint_timer.is_some());
        let config = ImageProcessingConfiguration {
            vignette: Some(Default::default()),
            ..ImageProcessingConfiguration::default()
        };
        assert_eq!(w.image_processing(&config).vignette, None);
        cvars.set("r_watercolor", 0);
        w.update(&cvars, &gpu, None, 0.016);
        assert!(!w.pass.is_enabled() && !w.pass.texture_space);
        assert!(w.image_processing(&config).vignette.is_some());
    }
}
