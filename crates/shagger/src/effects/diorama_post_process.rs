//! Port of SHAG `src/engine/effects/DioramaPostProcess.ts`: the diorama
//! pass, one full-screen pass for the HD-2D look, run on the HDR scene
//! colour before image processing (bloom, tone mapping, vignette).
//!
//!  1. Tilt-shift depth of field. Each pixel's blur radius grows with its
//!     camera-space distance from a focus plane, so the diorama reads as a
//!     miniature: a sharp band around what the camera looks at, soft near
//!     and far. A gather blur over a golden-angle disc; a sample nearer the
//!     camera than the pixel only counts if its own blur reaches it, so
//!     sharp edges do not halo into a blurred background.
//!  2. Mist: distance fog towards a haze colour, starting behind the focus band.
//!  3. Height haze: a low-lying haze, thickest near the ground and behind
//!     the focus, glowing towards the sun (world height rebuilt from depth).
//!  4. Grade: saturation, a split tone (cool shadows, warm highlights) and
//!     contrast; then the mood grade (blended profiles: matrix, lift / gamma
//!     / gain, tint, lookup tables), a shaped vignette, and film grain.
//!  5. Spotlight (off unless `spot` > 0): everything outside a box on the
//!     ground (world XZ, a soft edge) is dimmed, greyed and blurred, and the
//!     inside can be lifted, so a fight board reads as the one lit stage.
//!  6. Shade field (off unless `shade` > 0): a small texture laid over a box
//!     of ground (one texel a cell, filtered), red for "dark" and green for
//!     "unseen": dark cells keep `shade_dark` of their brightness in a cold
//!     tint, unseen ones fall to `shade_fog` and lose their colour.
//!     Everything over the field below `shade_top` takes it, so a room whose
//!     lamps go out goes dark and an unexplored one stays fogged.
//!
//! The cone light (`lighting::pixel_cone_light`) runs inside this pass,
//! after the depth of field.
//!
//! What changed:
//! - The TypeScript attaches a Babylon post-process to the camera ahead of
//!   DefaultRenderingPipeline. Here [`DioramaPostProcess::apply`] runs over
//!   a [`PassInput`] and returns its colour for the next pass, or for
//!   [`HdrTarget::resolve_through`](crate::rendering::hdr_target::HdrTarget::resolve_through).
//! - Depth: SHAG renders its own `DepthRenderer` (camera-space Z, blended
//!   meshes left out, `skipDepth` meshes too). Here [`ViewDepth`] turns the
//!   scene's depth buffer into the same values; leave a mesh out by not
//!   writing its depth.
//! - `focusDistance` is an argument of `apply`, and `extraDepth` too (a
//!   camera-space Z texture, 0 = empty, [`VIEW_DEPTH_FORMAT`]).
//! - `lutTextures` and `shadeMap` are [`DioramaPostProcess::lut_textures`]
//!   and [`DioramaPostProcess::shade_map`] (raw RGBA uploads, sampled
//!   without a flip as Babylon loads them). A bound texture counts as ready.
//! - `refresh` (a WebGPU workaround for a stale depth map) is not needed.
//! - The settings and the uniform numbers are
//!   `shagger_shared::effects::diorama_post_process`, re-exported here.

use bytemuck::{Pod, Zeroable};

use super::post_pass::{
    Bind, PassInput, bind_group, blank_texture, clamp_sampler, fullscreen_pass, fullscreen_pipeline, render_target,
    sampler_entry, texture_entry, uniform_buffer, uniform_entry,
};
use super::view_depth::{VIEW_DEPTH_FORMAT, ViewDepth};
use crate::lighting::pixel_cone_light::CONE_LIGHT_WGSL;
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HDR_FORMAT;
pub use shagger_shared::effects::diorama_post_process::*;

/// The shader's `Uniforms`, every member a `vec4f` or a `mat4x4f`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Uniforms {
    texel: [f32; 4],
    focus: [f32; 4],
    mist_color: [f32; 4],
    mist: [f32; 4],
    grade: [f32; 4],
    shadow_tint: [f32; 4],
    highlight_tint: [f32; 4],
    haze: [f32; 4],
    haze_color: [f32; 4],
    sun_glow: [f32; 4],
    view_scale: [f32; 4],
    grade_r: [f32; 4],
    grade_g: [f32; 4],
    grade_b: [f32; 4],
    grade_lift: [f32; 4],
    grade_gamma_inv: [f32; 4],
    grade_gain: [f32; 4],
    grade_tint: [f32; 4],
    grade_shape: [f32; 4],
    vignette: [f32; 4],
    vignette_color: [f32; 4],
    lut_amounts: [f32; 4],
    spot: [f32; 4],
    spot_box: [f32; 4],
    spot_edge: [f32; 4],
    spot_look: [f32; 4],
    spot_tint: [f32; 4],
    shade: [f32; 4],
    shade_box: [f32; 4],
    shade_tint: [f32; 4],
    cone_lamp: [f32; 4],
    cone_dir: [f32; 4],
    cone_shape: [f32; 4],
    cone_core: [f32; 4],
    cone_edge: [f32; 4],
    cone_look: [f32; 4],
    cone_spill: [f32; 4],
    cone_extra: [f32; 4],
    inv_view: [f32; 16],
    cone_view: [f32; 16],
}

fn v4(v: [f64; 4]) -> [f32; 4] {
    v.map(|x| x as f32)
}

fn rgb(c: [f64; 3], w: f64) -> [f32; 4] {
    v4([c[0], c[1], c[2], w])
}

impl Uniforms {
    /// The numbers `onApply` sets, packed for the shader.
    fn new(u: &DioramaUniforms, height: f64, view: glam::Mat4) -> Self {
        let c = &u.cone;
        Self {
            texel: v4([u.texel_size[0], u.texel_size[1], u.max_blur, u.dof_taps]),
            focus: v4(u.focus),
            mist_color: rgb(u.mist_color, u.sky_mist),
            mist: v4([u.mist[0], u.mist[1], u.mist[2], u.use_extra_depth]),
            grade: v4([u.grade[0], u.grade[1], u.shape[0], u.shape[1]]),
            shadow_tint: rgb(u.shadow_tint, u.aspect),
            highlight_tint: rgb(u.highlight_tint, u.edge_blur),
            haze: v4(u.haze),
            haze_color: rgb(u.haze_color, u.sharpen),
            sun_glow: v4(u.sun_glow),
            view_scale: v4([u.view_scale[0], u.view_scale[1], u.grain[0], u.grain[1]]),
            grade_r: rgb(u.grade_r, 0.0),
            grade_g: rgb(u.grade_g, 0.0),
            grade_b: rgb(u.grade_b, 0.0),
            grade_lift: rgb(u.grade_lift, 0.0),
            grade_gamma_inv: rgb(u.grade_gamma_inv, 0.0),
            grade_gain: rgb(u.grade_gain, 0.0),
            grade_tint: rgb(u.grade_tint, 0.0),
            grade_shape: rgb(u.grade_shape, 0.0),
            vignette: v4(u.vignette),
            vignette_color: rgb(u.vignette_color, 0.0),
            lut_amounts: v4([u.lut_amounts[0], u.lut_amounts[1], height, 0.0]),
            spot: v4(u.spot),
            spot_box: v4(u.spot_box),
            spot_edge: rgb(u.spot_edge, 0.0),
            spot_look: v4(u.spot_look),
            spot_tint: rgb(u.spot_tint, 0.0),
            shade: v4(u.shade),
            shade_box: v4(u.shade_box),
            shade_tint: v4(u.shade_tint),
            cone_lamp: v4(c.lamp),
            cone_dir: v4(c.dir),
            cone_shape: v4(c.shape),
            cone_core: rgb(c.core, 0.0),
            cone_edge: rgb(c.edge, 0.0),
            cone_look: v4(c.look),
            cone_spill: v4(c.spill),
            cone_extra: v4(c.extra),
            inv_view: view.inverse().to_cols_array(),
            cone_view: view.to_cols_array(),
        }
    }
}

/// The GPU side, made when the pass is first used.
struct Resources {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    linear: wgpu::Sampler,
    nearest: wgpu::Sampler,
    /// Bound where a lookup table or the shade field is missing.
    blank: wgpu::TextureView,
    /// Bound where there is no extra depth (0: empty).
    blank_depth: wgpu::TextureView,
    target: Option<((u32, u32), wgpu::TextureView)>,
}

/// `DioramaPostProcess`.
pub struct DioramaPostProcess {
    settings: DioramaPostProcessSettings,
    /// Lookup tables for `grade.luts`, in the same order (256x16 strips).
    pub lut_textures: [Option<wgpu::TextureView>; 2],
    /// The shade field (R dark, G unseen; `None` = off).
    pub shade_map: Option<wgpu::TextureView>,
    enabled: bool,
    frame: u32,
    depth: ViewDepth,
    resources: Option<Resources>,
}

impl Default for DioramaPostProcess {
    fn default() -> Self {
        Self::new(DEFAULT_PASS_SETTINGS)
    }
}

impl DioramaPostProcess {
    /// Off until [`Self::enable`]. Build `settings` from
    /// [`DEFAULT_PASS_SETTINGS`] with `..DEFAULT_PASS_SETTINGS`.
    #[must_use]
    pub fn new(settings: DioramaPostProcessSettings) -> Self {
        Self {
            settings,
            lut_textures: [None, None],
            shade_map: None,
            enabled: false,
            frame: 0,
            depth: ViewDepth::new(),
            resources: None,
        }
    }

    /// `enabled`.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// `current`.
    #[must_use]
    pub fn current(&self) -> &DioramaPostProcessSettings {
        &self.settings
    }

    /// `set`: the settings to change in place (the cone light's position
    /// and direction too); they apply on the next frame.
    pub fn settings_mut(&mut self) -> &mut DioramaPostProcessSettings {
        &mut self.settings
    }

    /// `set` with whole settings.
    pub fn set(&mut self, settings: DioramaPostProcessSettings) {
        self.settings = settings;
    }

    pub fn enable(&mut self) {
        self.enabled = true;
    }

    /// `disable`: frees the targets and the depth; the pipeline stays.
    pub fn disable(&mut self) {
        self.enabled = false;
        self.depth.release();
        if let Some(r) = &mut self.resources {
            r.target = None;
        }
    }

    /// `depthMap`: the scene depth this pass reads (camera-space Z, 0 where
    /// nothing is drawn, [`VIEW_DEPTH_FORMAT`]), while it is on. For the
    /// ink pass.
    #[must_use]
    pub fn depth_map(&self) -> Option<&wgpu::TextureView> {
        if self.enabled { self.depth.map() } else { None }
    }

    /// Runs the pass over `input` and returns its colour ([`HDR_FORMAT`],
    /// the scene's size), or `None` when the pass is off.
    /// `focus_distance` is the camera-space distance to keep sharp (an
    /// orbit camera's radius); `extra_depth` more camera-space depth to
    /// merge (nearest wins).
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: PassInput<'_>,
        focus_distance: f64,
        extra_depth: Option<&wgpu::TextureView>,
    ) -> Option<&wgpu::TextureView> {
        if !self.enabled {
            return None;
        }
        let size = input.hdr.size;
        let camera = input.camera;
        self.frame = (self.frame + 1) % 997;
        let frame = DioramaFrame {
            focus_distance,
            width: f64::from(size.0),
            height: f64::from(size.1),
            fov: f64::from(camera.fov_y),
            far: f64::from(camera.far),
            extra_depth: extra_depth.is_some(),
            luts_ready: [self.lut_textures[0].is_some(), self.lut_textures[1].is_some()],
            shade_ready: self.shade_map.is_some(),
            frame: f64::from(self.frame),
        };
        let numbers = diorama_uniforms(&self.settings, &frame);
        let uniforms = Uniforms::new(&numbers, frame.height, camera.view());
        let depth = self.depth.update(gpu, encoder, input.hdr, camera);
        let r = self.resources.get_or_insert_with(|| Resources::new(gpu));
        if r.target.as_ref().is_none_or(|(s, _)| *s != size) {
            r.target = Some((size, render_target(gpu, "diorama", size, HDR_FORMAT)));
        }
        gpu.queue.write_buffer(&r.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let group = bind_group(
            gpu,
            "diorama",
            &r.layout,
            &[
                (0, Bind::Buffer(&r.uniforms)),
                (1, Bind::View(input.source)),
                (2, Bind::View(depth)),
                (3, Bind::View(extra_depth.unwrap_or(&r.blank_depth))),
                (4, Bind::View(self.lut_textures[0].as_ref().unwrap_or(&r.blank))),
                (5, Bind::View(self.lut_textures[1].as_ref().unwrap_or(&r.blank))),
                (6, Bind::View(self.shade_map.as_ref().unwrap_or(&r.blank))),
                (7, Bind::Sampler(&r.linear)),
                (8, Bind::Sampler(&r.nearest)),
            ],
        );
        let (_, target) = r.target.as_ref().expect("made above");
        fullscreen_pass(encoder, "diorama", target, &r.pipeline, &group);
        Some(target)
    }
}

/// The diorama's shader with the cone light appended.
fn shader_source() -> String {
    format!("{}\n{}", include_str!("diorama_post_process.wgsl"), CONE_LIGHT_WGSL)
}

impl Resources {
    fn new(gpu: &Gpu) -> Self {
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("diorama"),
            entries: &[
                uniform_entry(0),
                texture_entry(1, true),
                texture_entry(2, false),
                texture_entry(3, false),
                texture_entry(4, true),
                texture_entry(5, true),
                texture_entry(6, true),
                sampler_entry(7, true),
                sampler_entry(8, false),
            ],
        });
        let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diorama"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        Self {
            pipeline: fullscreen_pipeline(gpu, "diorama", &shader, &layout, "fs_main", HDR_FORMAT),
            layout,
            uniforms: uniform_buffer(gpu, "diorama", std::mem::size_of::<Uniforms>()),
            linear: clamp_sampler(gpu, "diorama", true),
            nearest: clamp_sampler(gpu, "diorama depth", false),
            blank: blank_texture(gpu, "diorama blank", wgpu::TextureFormat::Rgba8Unorm, &[0, 0, 0, 255]),
            blank_depth: blank_texture(gpu, "diorama blank depth", VIEW_DEPTH_FORMAT, &[0; 4]),
            target: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::post_pass::test_frames::{close, finish, grey, scene, validate};
    use crate::rendering::camera::Camera;

    #[test]
    fn the_shader_validates_and_its_uniforms_match() {
        assert_eq!(validate(&shader_source()), std::mem::size_of::<Uniforms>());
    }

    /// Everything that changes colour turned off.
    fn neutral() -> DioramaPostProcessSettings {
        DioramaPostProcessSettings {
            blur: 0.0,
            mist_density: 0.0,
            mist_max: 0.0,
            sky_mist: 0.0,
            saturation: 1.0,
            split_tone: 0.0,
            ..DEFAULT_PASS_SETTINGS
        }
    }

    fn run(gpu: &Gpu, pass: &mut DioramaPostProcess, clear: wgpu::Color, depth: f32) -> [f64; 3] {
        let camera = Camera::default();
        let (hdr, mut encoder) = scene(gpu, clear, depth);
        let painted = pass.apply(gpu, &mut encoder, PassInput::scene(&hdr, &camera), 300.0, None);
        finish(gpu, &hdr, encoder, painted)
    }

    #[test]
    fn neutral_settings_keep_the_picture_and_the_defaults_mist_the_sky() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut pass = DioramaPostProcess::new(neutral());
        let grey_scene = run(&gpu, &mut pass, grey(0.3), 0.5);
        pass.enable();
        let painted = run(&gpu, &mut pass, grey(0.3), 0.5);
        assert!(close(painted, grey_scene, 1.0), "{painted:?} vs {grey_scene:?}");
        assert!(pass.depth_map().is_some());

        // Defaults: a black sky takes 45% of the bluish mist
        pass.set(DEFAULT_PASS_SETTINGS);
        let sky = run(&gpu, &mut pass, grey(0.0), 1.0);
        assert!(sky[2] > sky[0] && sky[0] > 20.0, "misted sky: {sky:?}");

        // The cone light, the spotlight, haze, grain and a mood grade run without breaking the picture
        let mut busy = DEFAULT_PASS_SETTINGS;
        busy.cone.strength = 1.0;
        busy.cone.position = [0.0, 0.0, -50.0];
        busy.cone.direction = [0.0, 0.0, 1.0];
        busy.spot = 1.0;
        busy.haze_amount = 0.5;
        busy.grain = 0.1;
        busy.sharpen = 0.5;
        busy.vignette = 0.5;
        busy.grade = Some(GradeMixer::new().update(0.0, "burning", None));
        pass.set(busy);
        let lit = run(&gpu, &mut pass, grey(0.3), 0.5);
        assert!(lit.iter().all(|c| c.is_finite() && *c > 0.0), "{lit:?}");

        pass.disable();
        assert!(pass.depth_map().is_none());
        assert!(close(run(&gpu, &mut pass, grey(0.3), 0.5), grey_scene, 0.0));
    }

    use crate::effects::grade_profiles::GradeMixer;
}
