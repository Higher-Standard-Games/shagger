//! SHAG `src/engine/effects/SmokePlumes.ts`: chimney smoke, soft puffs that
//! rise from points, drift with the wind, grow and fade. All puffs of all
//! plumes are one mesh and one draw; the vertex shader moves them (each
//! puff loops through its life on its own phase), so nothing runs per puff
//! on the CPU.
//!
//! Puffs are camera-facing quads with a soft round falloff and a little
//! noise at the rim, alpha-blended, depth-tested, never written to depth
//! (depth of field and mist see through them). Their colour is a light grey
//! lifted by the sun on the side facing it, so a plume reads as volume
//! against a dark roof and as haze against the sky.
//!
//! Nothing is drawn until `add` is called; `dispose` removes everything.
//!
//! What changed: no scene observer. The game calls
//! [`SmokePlumes::before_render`] once a frame with the frame's
//! milliseconds (`engine.getDeltaTime()`) and the active camera's view
//! matrix (`None`: no camera), then [`SmokePlumes::prepare`] and
//! [`SmokePlumes::draw`] with the blended surfaces. The uniforms the
//! observer sets are kept in [`SmokePlumeUniforms`].

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use shagger_shared::js::{js_hypot, js_max, js_round, js_sin};

use crate::babylon::maths::math_vector::Vector3;
use crate::core::color::Rgb;
use crate::rendering::effect_mesh::{
    EFFECT_COMMON_WGSL, EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectUniforms,
};
use crate::rendering::gpu::Gpu;

/// The shaders, in WGSL.
pub const SMOKE_PLUMES_WGSL: &str = include_str!("smoke_plumes.wgsl");

/// `SmokePlumeSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmokePlumeSettings {
    /// How high a puff rises over its life, world units.
    pub rise: f64,
    /// Puff size at birth and at the end, world units.
    pub start_size: f64,
    pub end_size: f64,
    /// Seconds a puff lives.
    pub life: f64,
    /// Puffs per plume.
    pub puffs: f64,
}

impl Default for SmokePlumeSettings {
    fn default() -> Self {
        Self {
            rise: 170.0,
            start_size: 16.0,
            end_size: 90.0,
            life: 7.0,
            puffs: 12.0,
        }
    }
}

/// The material's uniforms as the before-render observer last set them
/// (`None`: not set yet).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SmokePlumeUniforms {
    pub camera_right: Option<Vector3>,
    pub camera_up: Option<Vector3>,
    pub sun_on_screen: Option<[f64; 2]>,
    pub wind: Option<Vector3>,
    /// Rise, start size, end size, seconds per life.
    pub plume: Option<[f64; 4]>,
    pub time: Option<f64>,
    pub color: Option<Rgb>,
    pub lit_color: Option<Rgb>,
    pub opacity: Option<f64>,
    /// World units per art pixel, alpha levels.
    pub pixel: Option<[f64; 2]>,
}

/// The mesh's vertex data (f32, as Babylon's buffers hold it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SmokePlumeMesh {
    pub positions: Vec<f32>,
    pub uvs: Vec<f32>,
    /// `puff`: life phase, random, plume seed.
    pub puffs: Vec<f32>,
    pub indices: Vec<u32>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SmokeGpuUniforms {
    view_proj: [[f32; 4]; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    wind: [f32; 4],
    plume: [f32; 4],
    color: [f32; 4],
    lit_color: [f32; 4],
    // xy sunOnScreen, z time, w opacity
    sun_time_opacity: [f32; 4],
    // xy pixel
    pixel: [f32; 4],
}

struct SmokeGpu {
    mesh: EffectMesh,
    uniforms: EffectUniforms,
}

/// `SmokePlumes`.
pub struct SmokePlumes {
    /// 0 hides the smoke.
    pub opacity: f64,
    pub color: Rgb,
    pub lit_color: Rgb,
    /// World units per art pixel; 0 draws smooth puffs.
    pub pixel_size: f64,
    /// Alpha levels of pixel puffs (with an ordered dither between them); 0
    /// = smooth.
    pub alpha_levels: f64,
    /// Drift in world units per second.
    pub wind: Vector3,
    to_sun: Vector3,
    origins: Vec<Vector3>,
    mesh: Option<SmokePlumeMesh>,
    /// `mesh.isVisible`.
    visible: bool,
    time: f64,
    settings: SmokePlumeSettings,
    uniforms: SmokePlumeUniforms,
    gpu: Option<SmokeGpu>,
    mesh_dirty: bool,
}

/// `fract`.
fn fract(x: f64) -> f64 {
    x - x.floor()
}

/// `screenDirection`: a world direction as a 2D screen direction (x right,
/// y up), normalised.
#[must_use]
pub fn screen_direction(direction: Vector3, right: Vector3, up: Vector3) -> [f64; 2] {
    let x = Vector3::dot(direction, right);
    let y = Vector3::dot(direction, up);
    let mut l = js_hypot(&[x, y]);
    if l == 0.0 || l.is_nan() {
        l = 1.0;
    }
    [x / l, y / l]
}

/// The camera's right and up in world space: the rows of its view matrix
/// (Babylon's `view.m[0], m[4], m[8]` and `m[1], m[5], m[9]`).
#[must_use]
pub fn camera_axes(view: Mat4) -> (Vector3, Vector3) {
    let m = view.to_cols_array().map(f64::from);
    (Vector3::new(m[0], m[4], m[8]), Vector3::new(m[1], m[5], m[9]))
}

impl SmokePlumes {
    /// `new SmokePlumes(scene, settings)`.
    #[must_use]
    pub fn new(settings: SmokePlumeSettings) -> Self {
        Self {
            opacity: 0.5,
            color: [0.62, 0.64, 0.68],
            lit_color: [1.0, 0.94, 0.84],
            pixel_size: 0.0,
            alpha_levels: 0.0,
            wind: Vector3::new(14.0, 0.0, 6.0),
            to_sun: Vector3::new(0.0, 1.0, 0.0),
            origins: Vec::new(),
            mesh: None,
            visible: true,
            time: 0.0,
            settings,
            uniforms: SmokePlumeUniforms::default(),
            gpu: None,
            mesh_dirty: false,
        }
    }

    /// The settings it was made with.
    #[must_use]
    pub fn settings(&self) -> &SmokePlumeSettings {
        &self.settings
    }

    /// The uniforms as last set. `wind`, `color` and `litColor` hold the
    /// smoke's own vectors (Babylon keeps the references), so once set they
    /// follow those fields.
    #[must_use]
    pub fn uniforms(&self) -> SmokePlumeUniforms {
        let mut u = self.uniforms;
        u.wind = u.wind.map(|_| self.wind);
        u.color = u.color.map(|_| self.color);
        u.lit_color = u.lit_color.map(|_| self.lit_color);
        u
    }

    /// The mesh, once there are plumes.
    #[must_use]
    pub fn mesh(&self) -> Option<&SmokePlumeMesh> {
        self.mesh.as_ref()
    }

    /// `mesh.isVisible`.
    #[must_use]
    pub fn visible(&self) -> bool {
        self.mesh.is_some() && self.visible
    }

    /// The seconds the smoke has run.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The direction towards the sun.
    #[must_use]
    pub fn to_sun(&self) -> Vector3 {
        self.to_sun
    }

    /// The before-render observer: `delta_ms` is the frame's milliseconds,
    /// `view` the active camera's view matrix.
    pub fn before_render(&mut self, delta_ms: f64, view: Option<Mat4>) {
        if self.mesh.is_none() {
            return;
        }
        self.time += delta_ms / 1000.0;
        self.visible = self.opacity > 0.0;
        let u = &mut self.uniforms;
        if let Some(view) = view {
            let (right, up) = camera_axes(view);
            u.camera_right = Some(right);
            u.camera_up = Some(up);
            u.sun_on_screen = Some(screen_direction(self.to_sun, right, up));
        }
        let s = self.settings;
        u.wind = Some(self.wind);
        u.plume = Some([s.rise, s.start_size, s.end_size, js_max(0.5, s.life)]);
        u.time = Some(self.time);
        u.color = Some(self.color);
        u.lit_color = Some(self.lit_color);
        u.opacity = Some(self.opacity);
        u.pixel = Some([
            self.pixel_size,
            if self.pixel_size > 0.0 { self.alpha_levels } else { 0.0 },
        ]);
    }

    /// Direction the sunlight travels (pointing down); puffs are lit on the
    /// side facing the sun.
    pub fn set_sun(&mut self, direction: Vector3) {
        self.to_sun = direction.scale(-1.0).normalize();
    }

    /// Add plumes rising from these points; the mesh is rebuilt once per
    /// call.
    pub fn add(&mut self, origins: &[Vector3]) {
        self.origins.extend_from_slice(origins);
        self.rebuild();
    }

    /// `count`: how many plumes.
    #[must_use]
    pub fn count(&self) -> usize {
        self.origins.len()
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn rebuild(&mut self) {
        self.mesh = None;
        self.mesh_dirty = true;
        if self.origins.is_empty() {
            return;
        }
        let puffs = js_max(1.0, js_round(self.settings.puffs));
        let mut mesh = SmokePlumeMesh::default();
        let mut quad = 0u32;
        for (plume, origin) in self.origins.iter().enumerate() {
            let plume = plume as f64;
            let seed = fract(js_sin(plume * 91.7 + origin.x * 0.013) * 43758.5453);
            let mut i = 0.0;
            while i < puffs {
                let random = fract(js_sin((plume * 37.0 + i) * 12.9898) * 43758.5453);
                for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                    mesh.positions
                        .extend_from_slice(&[origin.x as f32, origin.y as f32, origin.z as f32]);
                    mesh.uvs.extend_from_slice(&[u, v]);
                    mesh.puffs
                        .extend_from_slice(&[((i + seed) / puffs) as f32, random as f32, seed as f32]);
                }
                let base = quad * 4;
                mesh.indices
                    .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                quad += 1;
                i += 1.0;
            }
        }
        self.mesh = Some(mesh);
        // A new Babylon mesh is visible until the observer says otherwise.
        self.visible = true;
    }

    /// Uploads the mesh (after a rebuild) and the frame's uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &SmokePlumePipelines, view_proj: Mat4) {
        let Some(mesh) = &self.mesh else {
            self.gpu = None;
            return;
        };
        if self.gpu.is_none() || self.mesh_dirty {
            self.gpu = Some(SmokeGpu {
                mesh: EffectMesh::new(
                    gpu,
                    "smoke plumes",
                    &[&mesh.positions, &mesh.uvs, &mesh.puffs],
                    &mesh.indices,
                ),
                uniforms: EffectUniforms::new(gpu, &pipelines.pipeline, std::mem::size_of::<SmokeGpuUniforms>()),
            });
            self.mesh_dirty = false;
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        let u = &self.uniforms();
        let v3 = |v: Option<Vector3>| v.map_or([0.0; 4], |v| [v.x as f32, v.y as f32, v.z as f32, 0.0]);
        let c3 = |c: Option<Rgb>| c.map_or([0.0; 4], |c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0]);
        let sun = u.sun_on_screen.unwrap_or([0.0; 2]);
        let pixel = u.pixel.unwrap_or([0.0; 2]);
        let plume = u.plume.unwrap_or([0.0; 4]);
        let uniforms = SmokeGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            camera_right: v3(u.camera_right),
            camera_up: v3(u.camera_up),
            wind: v3(u.wind),
            plume: plume.map(|x| x as f32),
            color: c3(u.color),
            lit_color: c3(u.lit_color),
            sun_time_opacity: [
                sun[0] as f32,
                sun[1] as f32,
                u.time.unwrap_or(0.0) as f32,
                u.opacity.unwrap_or(0.0) as f32,
            ],
            pixel: [pixel[0] as f32, pixel[1] as f32, 0.0, 0.0],
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the puffs (blended, after the opaque world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &SmokePlumePipelines) {
        if !self.visible() {
            return;
        }
        if let Some(on_gpu) = &self.gpu {
            on_gpu.mesh.draw(pass, &pipelines.pipeline, &on_gpu.uniforms, None);
        }
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.mesh = None;
        self.gpu = None;
        self.origins.clear();
    }
}

/// The smoke's `ShaderMaterial`: `ALPHA_COMBINE`, two-sided, no depth
/// write.
#[derive(Debug)]
pub struct SmokePlumePipelines {
    pipeline: EffectPipeline,
}

impl SmokePlumePipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        let wgsl = format!("{EFFECT_COMMON_WGSL}{SMOKE_PLUMES_WGSL}");
        Self {
            pipeline: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "smoke plumes",
                    wgsl: &wgsl,
                    vertex_entry: "vs_smoke",
                    fragment_entry: "fs_smoke",
                    attributes: &[
                        wgpu::VertexFormat::Float32x3,
                        wgpu::VertexFormat::Float32x2,
                        wgpu::VertexFormat::Float32x3,
                    ],
                    blend: EffectBlend::Combine,
                    depth_write: false,
                    cull: false,
                    textures: &[],
                    depth_bias: 0.0,
                    color_format,
                },
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::camera::Camera;
    use crate::rendering::effect_mesh::test_depth;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};

    #[test]
    fn puffs_loop_on_their_own_phases() {
        let mut smoke = SmokePlumes::new(SmokePlumeSettings {
            puffs: 3.4,
            ..SmokePlumeSettings::default()
        });
        smoke.before_render(16.0, None);
        assert_eq!(smoke.time(), 0.0);
        smoke.add(&[Vector3::new(10.0, 0.0, 0.0), Vector3::new(0.0, 5.0, 0.0)]);
        let mesh = smoke.mesh().expect("mesh");
        assert_eq!(mesh.indices.len(), 2 * 3 * 6);
        assert_eq!(mesh.puffs.len(), 2 * 3 * 4 * 3);
        smoke.before_render(500.0, Some(Mat4::IDENTITY));
        assert_eq!(smoke.time(), 0.5);
        assert_eq!(smoke.uniforms().sun_on_screen, Some([0.0, 1.0]));
        assert_eq!(smoke.uniforms().pixel, Some([0.0, 0.0]));
    }

    #[test]
    fn smoke_draws_round_its_chimney() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = SmokePlumePipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut smoke = SmokePlumes::new(SmokePlumeSettings::default());
        smoke.opacity = 1.0;
        smoke.pixel_size = 2.0;
        smoke.alpha_levels = 4.0;
        smoke.add(&[Vector3::new(0.0, 0.0, 0.0)]);
        let camera = Camera {
            position: glam::Vec3::new(0.0, 100.0, -400.0),
            ..Camera::default()
        };
        smoke.before_render(3000.0, Some(camera.view()));
        smoke.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            smoke.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let lit = rgba.chunks(4).filter(|p| p[0] > 10).count();
        assert!(lit > 20, "{lit} pixels of smoke");
    }
}
