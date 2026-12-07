//! SHAG `src/engine/effects/LightShafts.ts`: soft beams of sunlight,
//! additive quads that rise from a point on the ground towards the sun,
//! turned about their own axis to face the camera.
//!
//! The cheap, art-directed kind of light shaft (placed, not simulated): the
//! caller says where beams land; each is a single quad in one merged mesh
//! with one draw call. They fade in from the ground, fade out towards the
//! sky, have a few soft streaks and breathe slowly, so a row of them does
//! not look stamped. Depth-tested against the world (a house in front hides
//! a beam) and never written to depth, so depth-of-field and mist passes see
//! through them.
//!
//! Nothing is drawn until `add` is called; `dispose` removes everything.
//!
//! What changed: no scene observer. The game calls
//! [`LightShafts::before_render`] once a frame with the frame's
//! milliseconds and the active camera's position (`None`: no camera), then
//! [`LightShafts::prepare`] and [`LightShafts::draw`] with the blended
//! surfaces.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use shagger_shared::js::js_sin;

use crate::babylon::maths::math_vector::Vector3;
use crate::core::color::Rgb;
use crate::rendering::effect_mesh::{EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectUniforms};
use crate::rendering::gpu::Gpu;

/// The shaders, in WGSL.
pub const LIGHT_SHAFTS_WGSL: &str = include_str!("light_shafts.wgsl");

/// `LightShaft`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightShaft {
    /// Where the beam meets the ground.
    pub base: Vector3,
    /// Width across the beam, world units.
    pub width: f64,
    /// Length towards the sun, world units.
    pub length: f64,
}

/// The material's uniforms as the before-render observer last set them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LightShaftUniforms {
    pub eye: Option<Vector3>,
    pub to_sun: Option<Vector3>,
    pub color: Option<Rgb>,
    pub intensity: Option<f64>,
    pub time: Option<f64>,
}

/// The mesh's vertex data (f32, as Babylon's buffers hold it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LightShaftMesh {
    pub positions: Vec<f32>,
    pub uvs: Vec<f32>,
    /// `shaft`: width, length, phase.
    pub shafts: Vec<f32>,
    pub indices: Vec<u32>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShaftGpuUniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    to_sun: [f32; 4],
    // rgb colour, w intensity
    color: [f32; 4],
    // x time
    time: [f32; 4],
}

struct ShaftGpu {
    mesh: EffectMesh,
    uniforms: EffectUniforms,
}

/// `LightShafts`.
pub struct LightShafts {
    /// Overall brightness; 0 hides the beams.
    pub intensity: f64,
    pub color: Rgb,
    to_sun: Vector3,
    shafts: Vec<LightShaft>,
    mesh: Option<LightShaftMesh>,
    visible: bool,
    time: f64,
    uniforms: LightShaftUniforms,
    gpu: Option<ShaftGpu>,
    mesh_dirty: bool,
}

impl Default for LightShafts {
    fn default() -> Self {
        Self::new()
    }
}

fn fract(x: f64) -> f64 {
    x - x.floor()
}

impl LightShafts {
    /// `new LightShafts(scene)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            intensity: 0.3,
            color: [1.0, 0.86, 0.62],
            to_sun: Vector3::new(0.0, 1.0, 0.0),
            shafts: Vec::new(),
            mesh: None,
            visible: true,
            time: 0.0,
            uniforms: LightShaftUniforms::default(),
            gpu: None,
            mesh_dirty: false,
        }
    }

    /// The uniforms as last set. `toSun` and `color` hold the beams' own
    /// vectors (Babylon keeps the references), so once set they follow
    /// those fields (and `set_sun`).
    #[must_use]
    pub fn uniforms(&self) -> LightShaftUniforms {
        let mut u = self.uniforms;
        u.to_sun = u.to_sun.map(|_| self.to_sun);
        u.color = u.color.map(|_| self.color);
        u
    }

    /// The mesh, once there are beams.
    #[must_use]
    pub fn mesh(&self) -> Option<&LightShaftMesh> {
        self.mesh.as_ref()
    }

    /// `mesh.isVisible`.
    #[must_use]
    pub fn visible(&self) -> bool {
        self.mesh.is_some() && self.visible
    }

    /// The seconds the beams have run.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The before-render observer: `delta_ms` is the frame's milliseconds,
    /// `eye` the active camera's `globalPosition`.
    pub fn before_render(&mut self, delta_ms: f64, eye: Option<Vector3>) {
        if self.mesh.is_none() {
            return;
        }
        self.time += delta_ms / 1000.0;
        self.visible = self.intensity > 0.0;
        let u = &mut self.uniforms;
        if let Some(eye) = eye {
            u.eye = Some(eye);
        }
        u.to_sun = Some(self.to_sun);
        u.color = Some(self.color);
        u.intensity = Some(self.intensity);
        u.time = Some(self.time);
    }

    /// Direction the sunlight travels (pointing down); beams rise against
    /// it.
    pub fn set_sun(&mut self, direction: Vector3) {
        self.to_sun = direction.scale(-1.0).normalize();
    }

    /// Add beams; the mesh is rebuilt once per call.
    pub fn add(&mut self, shafts: &[LightShaft]) {
        self.shafts.extend_from_slice(shafts);
        self.rebuild();
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.shafts.len()
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn rebuild(&mut self) {
        self.mesh = None;
        self.mesh_dirty = true;
        if self.shafts.is_empty() {
            return;
        }
        let mut mesh = LightShaftMesh::default();
        for (i, shaft) in self.shafts.iter().enumerate() {
            let phase = fract(js_sin(i as f64 * 12.9898 + shaft.base.x * 0.017 + shaft.base.z * 0.031) * 43758.5453);
            for (x, y) in [(-1.0, 0.0), (1.0, 0.0), (1.0, 1.0), (-1.0, 1.0)] {
                mesh.positions
                    .extend_from_slice(&[shaft.base.x as f32, shaft.base.y as f32, shaft.base.z as f32]);
                mesh.uvs.extend_from_slice(&[x, y]);
                mesh.shafts
                    .extend_from_slice(&[shaft.width as f32, shaft.length as f32, phase as f32]);
            }
            let v = i as u32 * 4;
            mesh.indices.extend_from_slice(&[v, v + 1, v + 2, v, v + 2, v + 3]);
        }
        self.mesh = Some(mesh);
        self.visible = true;
    }

    /// Uploads the mesh (after a rebuild) and the frame's uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &LightShaftPipelines, view_proj: Mat4) {
        let Some(mesh) = &self.mesh else {
            self.gpu = None;
            return;
        };
        if self.gpu.is_none() || self.mesh_dirty {
            self.gpu = Some(ShaftGpu {
                mesh: EffectMesh::new(
                    gpu,
                    "light shafts",
                    &[&mesh.positions, &mesh.uvs, &mesh.shafts],
                    &mesh.indices,
                ),
                uniforms: EffectUniforms::new(gpu, &pipelines.pipeline, std::mem::size_of::<ShaftGpuUniforms>()),
            });
            self.mesh_dirty = false;
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        let u = &self.uniforms();
        let v3 = |v: Option<Vector3>| v.map_or([0.0; 4], |v| [v.x as f32, v.y as f32, v.z as f32, 0.0]);
        let c = u.color.unwrap_or([0.0; 3]);
        let uniforms = ShaftGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            eye: v3(u.eye),
            to_sun: v3(u.to_sun),
            color: [c[0] as f32, c[1] as f32, c[2] as f32, u.intensity.unwrap_or(0.0) as f32],
            time: [u.time.unwrap_or(0.0) as f32, 0.0, 0.0, 0.0],
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the beams (added, after the opaque world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &LightShaftPipelines) {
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
        self.shafts.clear();
    }
}

/// The beams' `ShaderMaterial`: `ALPHA_ONEONE`, two-sided, no depth write.
#[derive(Debug)]
pub struct LightShaftPipelines {
    pipeline: EffectPipeline,
}

impl LightShaftPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        Self {
            pipeline: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "light shafts",
                    wgsl: LIGHT_SHAFTS_WGSL,
                    vertex_entry: "vs_shaft",
                    fragment_entry: "fs_shaft",
                    attributes: &[
                        wgpu::VertexFormat::Float32x3,
                        wgpu::VertexFormat::Float32x2,
                        wgpu::VertexFormat::Float32x3,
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
    use crate::rendering::effect_mesh::test_depth;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};

    #[test]
    fn beams_rise_against_the_sun() {
        let mut shafts = LightShafts::new();
        shafts.set_sun(Vector3::new(0.0, -2.0, 0.0));
        shafts.before_render(16.0, None);
        assert!(shafts.uniforms().to_sun.is_none());
        shafts.add(&[LightShaft {
            base: Vector3::zero(),
            width: 40.0,
            length: 200.0,
        }]);
        shafts.before_render(250.0, Some(Vector3::new(0.0, 0.0, -10.0)));
        assert_eq!(shafts.uniforms().to_sun, Some(Vector3::new(0.0, 1.0, 0.0)));
        assert_eq!(shafts.time(), 0.25);
        assert_eq!(
            shafts.mesh().expect("mesh").uvs,
            vec![-1.0, 0.0, 1.0, 0.0, 1.0, 1.0, -1.0, 1.0]
        );
    }

    #[test]
    fn a_beam_lights_the_view() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = LightShaftPipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut shafts = LightShafts::new();
        shafts.intensity = 1.0;
        shafts.set_sun(Vector3::new(0.2, -1.0, 0.1));
        shafts.add(&[LightShaft {
            base: Vector3::new(0.0, -100.0, 0.0),
            width: 120.0,
            length: 400.0,
        }]);
        let camera = Camera {
            position: glam::Vec3::new(0.0, 0.0, -400.0),
            ..Camera::default()
        };
        shafts.before_render(1000.0, Some(Vector3::new(0.0, 0.0, -400.0)));
        shafts.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            shafts.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let lit = rgba.chunks(4).filter(|p| p[0] > 10).count();
        assert!(lit > 50, "{lit} pixels of light");
    }
}
