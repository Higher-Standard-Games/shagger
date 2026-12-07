//! SHAG `src/engine/effects/Searchlight.ts`: searchlight beams, a soft cone
//! of light from a lamp, sweeping back and forth round its heading, drawn
//! as an additive glow (no real light, no shadows). Brightest at the lamp,
//! fading along its length and towards the cone's edge as seen from the
//! camera.
//!
//! Off unless created: [`Searchlights::new`], [`Searchlights::add`] a
//! lamp, and set `intensity` (for example from the clock: 0 by day).
//!
//! What changed:
//! - No scene observer: the game calls [`Searchlights::before_render`] once
//!   a frame with the clock in seconds (`performance.now() / 1000`) and the
//!   active camera's position, then [`Searchlights::prepare`] and
//!   [`Searchlights::draw`] with the blended surfaces.
//! - Each beam keeps its lamp node's rotation; [`SearchlightBeam::world_matrix`]
//!   is the cone's world matrix as Babylon computes it (cone, arm, lamp).
//!   The cones are moved to the world on the CPU each frame and drawn as one
//!   mesh.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use shagger_shared::js::js_sin;

use crate::babylon::maths::math_vector::{
    Matrix, Quaternion, Vector3, compose, multiply, transform_coordinates, transform_normal,
};
use crate::babylon::meshes::cylinder_builder::{CylinderCap, create_cylinder};
use crate::babylon::meshes::vertex_data::VertexData;
use crate::core::color::Rgb;
use crate::rendering::effect_mesh::{EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectUniforms};
use crate::rendering::gpu::Gpu;

/// The shaders, in WGSL.
pub const SEARCHLIGHT_WGSL: &str = include_str!("searchlight.wgsl");

/// `SearchlightLamp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchlightLamp {
    /// Where the lamp is (Babylon axes).
    pub position: Vector3,
    /// Middle of the sweep, radians round the vertical (0 looks along +x).
    pub heading: f64,
    /// Full width of the sweep, radians.
    pub sweep: f64,
    /// Seconds for one sweep there and back.
    pub period: f64,
    /// Tilt below the horizon, radians.
    pub tilt: f64,
    /// Beam length and its width at the far end, world units.
    pub length: f64,
    pub width: f64,
}

/// One beam: its lamp, the cone and the lamp node's turn.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchlightBeam {
    pub lamp: SearchlightLamp,
    /// `CreateCylinder` with the lamp at the top, open at both ends.
    pub cone: VertexData,
    pub phase: f64,
    /// The lamp node's `rotation` (Euler, Babylon's order).
    pub rotation: Vector3,
    /// `mesh.setEnabled`.
    pub enabled: bool,
}

const ONE: Vector3 = Vector3::new(1.0, 1.0, 1.0);

impl SearchlightBeam {
    /// The cone's world matrix: the cone (down its length), the arm (turned
    /// to lie along +x) and the lamp node (at the lamp, turned).
    #[must_use]
    pub fn world_matrix(&self) -> Matrix {
        let node = compose(
            ONE,
            Quaternion::rotation_yaw_pitch_roll(self.rotation.y, self.rotation.x, self.rotation.z),
            self.lamp.position,
        );
        let arm = compose(
            ONE,
            Quaternion::rotation_yaw_pitch_roll(0.0, 0.0, std::f64::consts::PI / 2.0),
            Vector3::zero(),
        );
        let mesh = compose(
            ONE,
            Quaternion::rotation_yaw_pitch_roll(0.0, 0.0, 0.0),
            Vector3::new(0.0, -self.lamp.length / 2.0, 0.0),
        );
        multiply(&mesh, &multiply(&arm, &node))
    }
}

/// The material's uniforms as the observer last set them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SearchlightUniforms {
    pub eye: Option<Vector3>,
    pub beam_color: Option<Rgb>,
    pub intensity: Option<f64>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SearchlightGpuUniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    // rgb beam colour, w intensity
    color: [f32; 4],
}

struct SearchlightGpu {
    mesh: EffectMesh,
    uniforms: EffectUniforms,
    vertices: usize,
}

/// `Searchlights`.
pub struct Searchlights {
    /// 0 off .. 1 full.
    pub intensity: f64,
    pub color: Rgb,
    beams: Vec<SearchlightBeam>,
    uniforms: SearchlightUniforms,
    gpu: Option<SearchlightGpu>,
}

impl Default for Searchlights {
    fn default() -> Self {
        Self::new()
    }
}

impl Searchlights {
    /// `new Searchlights(scene)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            intensity: 0.0,
            color: [0.95, 0.92, 0.78],
            beams: Vec::new(),
            uniforms: SearchlightUniforms::default(),
            gpu: None,
        }
    }

    /// `add`.
    #[allow(clippy::cast_precision_loss)]
    pub fn add(&mut self, lamp: SearchlightLamp) {
        // A cone along +y, lamp at the top; turned to lie along +x
        let cone = create_cylinder(lamp.length, 6.0, lamp.width, 16, CylinderCap::None);
        let phase = self.beams.len() as f64 * 1.7;
        self.beams.push(SearchlightBeam {
            lamp,
            cone,
            phase,
            rotation: Vector3::zero(),
            enabled: true,
        });
    }

    /// The beams.
    #[must_use]
    pub fn beams(&self) -> &[SearchlightBeam] {
        &self.beams
    }

    /// The uniforms as last set. `beamColor` holds the lights' own
    /// `color` (Babylon keeps the reference), so once set it follows it.
    #[must_use]
    pub fn uniforms(&self) -> SearchlightUniforms {
        let mut u = self.uniforms;
        u.beam_color = u.beam_color.map(|_| self.color);
        u
    }

    /// The before-render observer (`update`): `now` is the clock in
    /// seconds, `eye` the active camera's `globalPosition`.
    pub fn before_render(&mut self, now: f64, eye: Option<Vector3>) {
        let on = self.intensity > 0.01;
        let t = now;
        for beam in &mut self.beams {
            beam.enabled = on;
            if !on {
                continue;
            }
            let lamp = &beam.lamp;
            let swing = js_sin((t / lamp.period) * std::f64::consts::PI * 2.0 + beam.phase) * lamp.sweep * 0.5;
            // Yaw round the vertical, then tilt the arm down
            beam.rotation = Vector3::new(0.0, -(lamp.heading + swing), -lamp.tilt);
        }
        if !on {
            return;
        }
        if let Some(eye) = eye {
            self.uniforms.eye = Some(eye);
        }
        self.uniforms.beam_color = Some(self.color);
        self.uniforms.intensity = Some(self.intensity);
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.beams.len()
    }

    /// Moves the cones to the world and uploads them with the frame's
    /// uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &SearchlightPipelines, view_proj: Mat4) {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut along = Vec::new();
        let mut indices = Vec::new();
        for beam in self.beams.iter().filter(|b| b.enabled) {
            let world = beam.world_matrix();
            let base = (positions.len() / 3) as u32;
            let cone = &beam.cone;
            for v in 0..cone.vertex_count() {
                let p = |a: &[f32]| Vector3::new(f64::from(a[v * 3]), f64::from(a[v * 3 + 1]), f64::from(a[v * 3 + 2]));
                let w = transform_coordinates(p(&cone.positions), &world);
                let n = transform_normal(p(&cone.normals), &world);
                positions.extend_from_slice(&[w.x as f32, w.y as f32, w.z as f32]);
                normals.extend_from_slice(&[n.x as f32, n.y as f32, n.z as f32]);
                along.push(cone.uvs[v * 2 + 1]);
            }
            indices.extend(cone.indices.iter().map(|i| i + base));
        }
        if positions.is_empty() {
            self.gpu = None;
            return;
        }
        let fresh = match &self.gpu {
            Some(g) if g.vertices == positions.len() => {
                g.mesh.write_attribute(gpu, 0, &positions);
                g.mesh.write_attribute(gpu, 1, &normals);
                false
            }
            _ => true,
        };
        if fresh {
            self.gpu = Some(SearchlightGpu {
                mesh: EffectMesh::new(gpu, "searchlights", &[&positions, &normals, &along], &indices),
                uniforms: EffectUniforms::new(gpu, &pipelines.pipeline, std::mem::size_of::<SearchlightGpuUniforms>()),
                vertices: positions.len(),
            });
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        let u = &self.uniforms();
        let eye = u.eye.unwrap_or_default();
        let c = u.beam_color.unwrap_or([0.0; 3]);
        let uniforms = SearchlightGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            eye: [eye.x as f32, eye.y as f32, eye.z as f32, 0.0],
            color: [c[0] as f32, c[1] as f32, c[2] as f32, u.intensity.unwrap_or(0.0) as f32],
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the beams (added, after the opaque world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &SearchlightPipelines) {
        if let Some(on_gpu) = &self.gpu {
            on_gpu.mesh.draw(pass, &pipelines.pipeline, &on_gpu.uniforms, None);
        }
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.beams.clear();
        self.gpu = None;
    }
}

/// The beams' `ShaderMaterial`: `ALPHA_ADD`, two-sided, no depth write.
#[derive(Debug)]
pub struct SearchlightPipelines {
    pipeline: EffectPipeline,
}

impl SearchlightPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        Self {
            pipeline: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "searchlights",
                    wgsl: SEARCHLIGHT_WGSL,
                    vertex_entry: "vs_searchlight",
                    fragment_entry: "fs_searchlight",
                    attributes: &[
                        wgpu::VertexFormat::Float32x3,
                        wgpu::VertexFormat::Float32x3,
                        wgpu::VertexFormat::Float32,
                    ],
                    blend: EffectBlend::Add,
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

    fn lamp() -> SearchlightLamp {
        SearchlightLamp {
            position: Vector3::new(0.0, 100.0, 0.0),
            heading: 0.0,
            sweep: 0.0,
            period: 8.0,
            tilt: 0.3,
            length: 400.0,
            width: 120.0,
        }
    }

    #[test]
    fn a_beam_reaches_out_along_its_heading() {
        let mut lights = Searchlights::new();
        lights.add(lamp());
        lights.intensity = 1.0;
        lights.before_render(0.0, None);
        let world = lights.beams()[0].world_matrix();
        // The lamp end (local y + length / 2) sits at the lamp.
        let top = transform_coordinates(Vector3::new(0.0, 200.0, 0.0), &world);
        assert!(Vector3::distance(top, Vector3::new(0.0, 100.0, 0.0)) < 1e-3, "{top:?}");
        // The far end lies along +x, below the lamp.
        let far = transform_coordinates(Vector3::new(0.0, -200.0, 0.0), &world);
        assert!(far.x > 300.0 && far.y < 100.0, "{far:?}");
    }

    #[test]
    fn a_beam_glows() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = SearchlightPipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut lights = Searchlights::new();
        lights.add(lamp());
        lights.intensity = 1.0;
        let eye = Vector3::new(200.0, 100.0, -600.0);
        lights.before_render(1.0, Some(eye));
        let camera = Camera {
            position: glam::Vec3::new(200.0, 100.0, -600.0),
            ..Camera::default()
        };
        lights.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            lights.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let lit = rgba.chunks(4).filter(|p| p[0] > 10).count();
        assert!(lit > 50, "{lit} pixels of beam");
    }
}
