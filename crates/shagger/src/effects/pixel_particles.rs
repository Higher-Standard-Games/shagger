//! SHAG `src/engine/effects/PixelParticles.ts`: pixel particles, square,
//! glowing specks one or two art pixels wide, the dust motes and embers of
//! HD-2D scenes.
//!
//! One shader, everything moved in the vertex shader (one mesh, one draw,
//! nothing per particle on the CPU):
//!
//! - **Motes** float in a box that follows a point (the camera's focus),
//!   drifting slowly and twinkling. A mote leaving the box comes back in on
//!   the other side, so the box is always full and never pops.
//! - **Embers** rise from points (chimneys, braziers), sway, cool from
//!   yellow to red and go out; each loops through its life on its own
//!   phase.
//! - **Rain and snow** fall through a box that follows a point, like motes:
//!   rain as streaks along its fall (slanted by the wind), snow as specks
//!   that sway. A drop leaving the bottom comes back in at the top.
//!
//! Specks are camera-facing squares, added to the colour (they glow) and
//! never written to depth. Nothing is drawn until `motes`, `precipitation`
//! or `embers` makes a field.
//!
//! What changed: no scene observer. The game calls
//! [`PixelParticles::before_render`] once a frame with the frame's
//! milliseconds and the active camera's view matrix (`None`: no camera),
//! then [`PixelParticles::prepare`] and [`PixelParticles::draw`] with the
//! blended surfaces. Partial settings are whole structs with SHAG's
//! defaults (`PrecipitationSettings::for_kind` for rain and snow).

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use shagger_shared::js::{js_max, js_round};

use super::smoke_plumes::camera_axes;
use crate::babylon::maths::math_vector::Vector3;
use crate::core::color::Rgb;
use crate::core::random::hash01;
use crate::rendering::effect_mesh::{EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectUniforms};
use crate::rendering::gpu::Gpu;

/// The shaders, in WGSL.
pub const PIXEL_PARTICLES_WGSL: &str = include_str!("pixel_particles.wgsl");

/// `MoteSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoteSettings {
    /// Specks in the box.
    pub count: f64,
    /// Box edge, world units.
    pub size: f64,
    /// Speck size, world units.
    pub speck: f64,
}

impl Default for MoteSettings {
    fn default() -> Self {
        Self {
            count: 220.0,
            size: 420.0,
            speck: 2.0,
        }
    }
}

/// Rain or snow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecipitationKind {
    Rain,
    Snow,
}

/// `PrecipitationSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrecipitationSettings {
    /// Drops or flakes in the box.
    pub count: f64,
    /// Box edge, world units.
    pub size: f64,
    /// Width of a drop or flake, world units.
    pub speck: f64,
    /// Rain streak length, world units (0 = square specks).
    pub streak: f64,
    /// Snow sway, world units.
    pub sway: f64,
    /// Box height, world units; 0 makes the box a cube of `size`.
    pub height: f64,
}

impl PrecipitationSettings {
    /// SHAG's defaults for rain or snow.
    #[must_use]
    pub fn for_kind(kind: PrecipitationKind) -> Self {
        let rain = kind == PrecipitationKind::Rain;
        Self {
            count: if rain { 1400.0 } else { 2200.0 },
            size: 900.0,
            speck: if rain { 2.0 } else { 3.0 },
            streak: if rain { 18.0 } else { 0.0 },
            sway: if rain { 0.0 } else { 14.0 },
            height: 0.0,
        }
    }
}

/// `EmberSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmberSettings {
    /// Specks per origin.
    pub per_origin: f64,
    /// How high an ember rises over its life, world units.
    pub rise: f64,
    /// Seconds an ember lives.
    pub life: f64,
    pub speck: f64,
}

impl Default for EmberSettings {
    fn default() -> Self {
        Self {
            per_origin: 10.0,
            rise: 150.0,
            life: 3.2,
            speck: 2.0,
        }
    }
}

/// The material's uniforms as the observer last set them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PixelParticleUniforms {
    pub camera_right: Option<Vector3>,
    pub camera_up: Option<Vector3>,
    pub time: Option<f64>,
    /// x: 0 motes, 1 embers, 2 fall; y: speck size; z: seconds per life;
    /// w: rise.
    pub kind: Option<[f64; 4]>,
    /// Box centre and size.
    pub box_: Option<[f64; 4]>,
    pub drift: Option<Vector3>,
    /// Streak, sway, box height, 0.
    pub shape: Option<[f64; 4]>,
    pub color: Option<Rgb>,
    pub hot_color: Option<Rgb>,
    pub intensity: Option<f64>,
}

/// The mesh's vertex data (f32, as Babylon's buffers hold it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParticleMesh {
    pub positions: Vec<f32>,
    pub uvs: Vec<f32>,
    /// `speck`: three random numbers and the life phase.
    pub specks: Vec<f32>,
    pub indices: Vec<u32>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParticleGpuUniforms {
    view_proj: [[f32; 4]; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    kind: [f32; 4],
    box_: [f32; 4],
    // xyz drift, w time
    drift_time: [f32; 4],
    shape: [f32; 4],
    color: [f32; 4],
    // rgb hot colour, w intensity
    hot_intensity: [f32; 4],
}

struct ParticleGpu {
    mesh: EffectMesh,
    uniforms: EffectUniforms,
}

/// `PixelParticles`.
pub struct PixelParticles {
    /// The material's name (`pixelMotes`, `pixelRain`, `pixelSnow`,
    /// `pixelEmbers`).
    pub name: &'static str,
    /// 0 hides them.
    pub intensity: f64,
    /// Motes: their colour; embers: the colour they cool to.
    pub color: Rgb,
    /// Embers: the colour they start at.
    pub hot_color: Rgb,
    /// Motes: the point their box follows.
    pub centre: Vector3,
    /// Motes: drift, world units a second.
    pub drift: Vector3,
    mesh: Option<ParticleMesh>,
    visible: bool,
    time: f64,
    kind_value: [f64; 4],
    shape_value: [f64; 4],
    box_size: f64,
    uniforms: PixelParticleUniforms,
    gpu: Option<ParticleGpu>,
}

impl PixelParticles {
    fn new(name: &'static str, color: Rgb) -> Self {
        Self {
            name,
            intensity: 1.0,
            color,
            hot_color: [1.0, 0.85, 0.4],
            centre: Vector3::zero(),
            drift: Vector3::new(4.0, 1.5, 2.0),
            mesh: None,
            visible: true,
            time: 0.0,
            kind_value: [0.0, 2.0, 3.0, 120.0],
            shape_value: [0.0; 4],
            box_size: 400.0,
            uniforms: PixelParticleUniforms::default(),
            gpu: None,
        }
    }

    /// Dust motes floating round `centre`.
    #[must_use]
    pub fn motes(s: MoteSettings) -> Self {
        let mut field = Self::new("pixelMotes", [1.0, 0.93, 0.75]);
        field.kind_value = [0.0, s.speck, 1.0, 0.0];
        field.box_size = s.size;
        field.build(&[Vector3::zero()], s.count);
        field
    }

    /// Rain (streaks) or snow (swaying specks) falling round `centre`.
    /// `drift` is the fall velocity: point it a little sideways for wind.
    #[must_use]
    pub fn precipitation(kind: PrecipitationKind, s: PrecipitationSettings) -> Self {
        let rain = kind == PrecipitationKind::Rain;
        let mut field = Self::new(
            if rain { "pixelRain" } else { "pixelSnow" },
            if rain { [0.55, 0.62, 0.75] } else { [0.9, 0.93, 1.0] },
        );
        field.kind_value = [2.0, s.speck, 1.0, 0.0];
        field.shape_value = [s.streak, s.sway, js_max(0.0, s.height), 0.0];
        field.box_size = s.size;
        field.drift = Vector3::new(0.0, if rain { -520.0 } else { -55.0 }, 0.0);
        field.build(&[Vector3::zero()], s.count);
        field
    }

    /// Embers rising from points.
    #[must_use]
    pub fn embers(origins: &[Vector3], s: EmberSettings) -> Self {
        let mut field = Self::new("pixelEmbers", [0.9, 0.22, 0.05]);
        field.kind_value = [1.0, s.speck, js_max(0.3, s.life), s.rise];
        field.build(origins, s.per_origin);
        field
    }

    /// Precipitation: rain streak length and snow sway, world units; can
    /// change live.
    pub fn set_precipitation_shape(&mut self, streak: f64, sway: f64) {
        self.shape_value = [js_max(0.0, streak), js_max(0.0, sway), self.shape_value[2], 0.0];
    }

    /// `count`: specks in the mesh.
    #[must_use]
    pub fn count(&self) -> usize {
        self.mesh.as_ref().map_or(0, |m| m.positions.len() / 3) / 4
    }

    /// The mesh, once built.
    #[must_use]
    pub fn mesh(&self) -> Option<&ParticleMesh> {
        self.mesh.as_ref()
    }

    /// `mesh.isVisible`.
    #[must_use]
    pub fn visible(&self) -> bool {
        self.mesh.is_some() && self.visible
    }

    /// The seconds the field has run.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The uniforms as last set. `kind`, `drift`, `shape` and the colours
    /// hold the field's own values (Babylon keeps the references), so once
    /// set they follow them.
    #[must_use]
    pub fn uniforms(&self) -> PixelParticleUniforms {
        let mut u = self.uniforms;
        u.kind = u.kind.map(|_| self.kind_value);
        u.drift = u.drift.map(|_| self.drift);
        u.shape = u.shape.map(|_| self.shape_value);
        u.color = u.color.map(|_| self.color);
        u.hot_color = u.hot_color.map(|_| self.hot_color);
        u
    }

    /// The before-render observer: `delta_ms` is the frame's milliseconds,
    /// `view` the active camera's view matrix.
    pub fn before_render(&mut self, delta_ms: f64, view: Option<Mat4>) {
        if self.mesh.is_none() {
            return;
        }
        self.time += delta_ms / 1000.0;
        self.visible = self.intensity > 0.0;
        let u = &mut self.uniforms;
        if let Some(view) = view {
            let (right, up) = camera_axes(view);
            u.camera_right = Some(right);
            u.camera_up = Some(up);
        }
        u.time = Some(self.time);
        u.kind = Some(self.kind_value);
        u.box_ = Some([self.centre.x, self.centre.y, self.centre.z, self.box_size]);
        u.drift = Some(self.drift);
        u.shape = Some(self.shape_value);
        u.color = Some(self.color);
        u.hot_color = Some(self.hot_color);
        u.intensity = Some(self.intensity);
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn build(&mut self, origins: &[Vector3], per_origin: f64) {
        self.mesh = None;
        self.gpu = None;
        let count = js_max(1.0, js_round(per_origin));
        if origins.is_empty() {
            return;
        }
        let mut mesh = ParticleMesh::default();
        let mut quad = 0u32;
        for (o, origin) in origins.iter().enumerate() {
            let o = o as f64;
            let mut i = 0.0;
            while i < count {
                let n = o * 1009.0 + i;
                let r = [hash01(n * 3.1 + 0.7), hash01(n * 5.7 + 1.3), hash01(n * 7.3 + 2.9)];
                let phase = (i + hash01(o * 13.1)) / count;
                for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                    mesh.positions
                        .extend_from_slice(&[origin.x as f32, origin.y as f32, origin.z as f32]);
                    mesh.uvs.extend_from_slice(&[u, v]);
                    mesh.specks
                        .extend_from_slice(&[r[0] as f32, r[1] as f32, r[2] as f32, phase as f32]);
                }
                let base = quad * 4;
                mesh.indices
                    .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                quad += 1;
                i += 1.0;
            }
        }
        self.mesh = Some(mesh);
    }

    /// Uploads the mesh (once) and the frame's uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &PixelParticlePipelines, view_proj: Mat4) {
        let Some(mesh) = &self.mesh else {
            return;
        };
        if self.gpu.is_none() {
            self.gpu = Some(ParticleGpu {
                mesh: EffectMesh::new(
                    gpu,
                    self.name,
                    &[&mesh.positions, &mesh.uvs, &mesh.specks],
                    &mesh.indices,
                ),
                uniforms: EffectUniforms::new(gpu, &pipelines.pipeline, std::mem::size_of::<ParticleGpuUniforms>()),
            });
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        let u = self.uniforms();
        let v3 = |v: Option<Vector3>| v.map_or([0.0; 4], |v| [v.x as f32, v.y as f32, v.z as f32, 0.0]);
        let four = |v: Option<[f64; 4]>| v.unwrap_or([0.0; 4]).map(|x| x as f32);
        let c = u.color.unwrap_or([0.0; 3]);
        let h = u.hot_color.unwrap_or([0.0; 3]);
        let d = v3(u.drift);
        let uniforms = ParticleGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            camera_right: v3(u.camera_right),
            camera_up: v3(u.camera_up),
            kind: four(u.kind),
            box_: four(u.box_),
            drift_time: [d[0], d[1], d[2], u.time.unwrap_or(0.0) as f32],
            shape: four(u.shape),
            color: [c[0] as f32, c[1] as f32, c[2] as f32, 1.0],
            hot_intensity: [h[0] as f32, h[1] as f32, h[2] as f32, u.intensity.unwrap_or(0.0) as f32],
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the specks (added, after the opaque world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &PixelParticlePipelines) {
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
    }
}

/// The specks' `ShaderMaterial`: `ALPHA_ONEONE`, two-sided, no depth
/// write.
#[derive(Debug)]
pub struct PixelParticlePipelines {
    pipeline: EffectPipeline,
}

impl PixelParticlePipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        Self {
            pipeline: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "pixel particles",
                    wgsl: PIXEL_PARTICLES_WGSL,
                    vertex_entry: "vs_particles",
                    fragment_entry: "fs_particles",
                    attributes: &[
                        wgpu::VertexFormat::Float32x3,
                        wgpu::VertexFormat::Float32x2,
                        wgpu::VertexFormat::Float32x4,
                    ],
                    blend: EffectBlend::OneOne,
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
    use crate::rendering::effect_mesh::{test_depth, validate_wgsl};
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};

    #[test]
    fn fields_take_their_kinds() {
        validate_wgsl(PIXEL_PARTICLES_WGSL);
        let motes = PixelParticles::motes(MoteSettings::default());
        assert_eq!(motes.count(), 220);
        let mut snow = PixelParticles::precipitation(
            PrecipitationKind::Snow,
            PrecipitationSettings::for_kind(PrecipitationKind::Snow),
        );
        snow.set_precipitation_shape(-1.0, 5.0);
        snow.before_render(16.0, None);
        assert_eq!(snow.uniforms().shape, Some([0.0, 5.0, 0.0, 0.0]));
        let none = PixelParticles::embers(&[], EmberSettings::default());
        assert_eq!(none.count(), 0);
    }

    #[test]
    fn motes_glow_round_the_centre() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = PixelParticlePipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut motes = PixelParticles::motes(MoteSettings {
            count: 400.0,
            speck: 8.0,
            ..MoteSettings::default()
        });
        let camera = Camera {
            position: glam::Vec3::new(0.0, 0.0, -300.0),
            ..Camera::default()
        };
        motes.before_render(500.0, Some(camera.view()));
        motes.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            motes.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let lit = rgba.chunks(4).filter(|p| p[0] > 10).count();
        assert!(lit > 20, "{lit} pixels of motes");
    }
}
