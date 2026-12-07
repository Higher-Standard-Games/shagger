//! SHAG `src/engine/effects/LowMist.ts`: low mist lying over water or a
//! hollow, a few soft, slowly drifting layers of noise just above a
//! surface, thick in the middle of the area and thin at its edges, in
//! pixel-art steps (art pixels and dithered alpha). No textures; flat quads
//! with a procedural shader, blended, no depth write.
//!
//! Off unless created: [`LowMist::new`], [`LowMist::add`] per area (Babylon
//! axes, `min.y` the surface), then set `amount` (0 = gone).
//!
//! What changed:
//! - No scene observer: the game calls [`LowMist::before_render`] once a
//!   frame with the clock in seconds (`performance.now() / 1000`), then
//!   [`LowMist::prepare`] and [`LowMist::draw`] with the blended surfaces.
//! - Each layer is a Babylon ground with its own material; here every
//!   layer's quad is one mesh (moved to its place, its seed per vertex) and
//!   one draw, since the layers share every uniform but the seed.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use crate::babylon::maths::math_vector::Vector3;
use crate::babylon::meshes::ground_builder::create_ground;
use crate::babylon::meshes::vertex_data::VertexData;
use crate::core::color::Rgb;
use crate::rendering::effect_mesh::{
    EFFECT_COMMON_WGSL, EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectUniforms,
};
use crate::rendering::gpu::Gpu;

/// The shaders, in WGSL.
pub const LOW_MIST_WGSL: &str = include_str!("low_mist.wgsl");

/// One layer: its ground quad, where it lies and its seed.
#[derive(Debug, Clone, PartialEq)]
pub struct LowMistLayer {
    /// `CreateGround("lowMist", { width, height: depth, subdivisions: 1 })`.
    pub ground: VertexData,
    /// The mesh's position.
    pub position: Vector3,
    pub seed: f64,
    /// `mesh.setEnabled`.
    pub enabled: bool,
    /// Whether the material's `mistColor` was set: it holds the mist's own
    /// `color` (Babylon keeps the reference), so it follows that colour
    /// after ([`LowMist::mist_color`]).
    pub color_set: bool,
    /// The material's `mist` (amount, time, art pixel, seed), once set.
    pub mist: Option<[f64; 4]>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LowMistUniforms {
    view_proj: [[f32; 4]; 4],
    color: [f32; 4],
    // x amount, y time, z art pixel size.
    mist: [f32; 4],
}

struct LowMistGpu {
    mesh: EffectMesh,
    uniforms: EffectUniforms,
    layers: usize,
}

/// `LowMist`.
pub struct LowMist {
    /// 0 gone .. 1 thick.
    pub amount: f64,
    pub color: Rgb,
    /// Art pixel size, world units.
    pub pixel: f64,
    layers: Vec<LowMistLayer>,
    gpu: Option<LowMistGpu>,
}

impl Default for LowMist {
    fn default() -> Self {
        Self::new()
    }
}

impl LowMist {
    /// `new LowMist(scene)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            amount: 0.0,
            color: [0.82, 0.84, 0.86],
            pixel: 8.0,
            layers: Vec::new(),
            gpu: None,
        }
    }

    /// An area to lie over: three layers from `min.y` up.
    #[allow(clippy::cast_precision_loss)]
    pub fn add(&mut self, min: Vector3, max: Vector3) {
        let width = max.x - min.x;
        let depth = max.z - min.z;
        if width <= 0.0 || depth <= 0.0 {
            return;
        }
        for (k, lift) in [6.0, 18.0, 32.0].into_iter().enumerate() {
            let seed = self.layers.len() as f64 + k as f64 * 0.37;
            self.layers.push(LowMistLayer {
                ground: create_ground(width, depth, 1, 1),
                position: Vector3::new((min.x + max.x) / 2.0, min.y + lift, (min.z + max.z) / 2.0),
                seed,
                enabled: true,
                color_set: false,
                mist: None,
            });
        }
    }

    /// The layers, in the order they were made.
    #[must_use]
    pub fn layers(&self) -> &[LowMistLayer] {
        &self.layers
    }

    /// Layer `i`'s `mistColor` uniform, once set.
    #[must_use]
    pub fn mist_color(&self, i: usize) -> Option<Rgb> {
        self.layers.get(i).filter(|l| l.color_set).map(|_| self.color)
    }

    /// The before-render observer (`update`): `now` is the clock in seconds.
    pub fn before_render(&mut self, now: f64) {
        let on = self.amount > 0.01;
        for layer in &mut self.layers {
            layer.enabled = on;
            if !on {
                continue;
            }
            layer.color_set = true;
            layer.mist = Some([self.amount, now, self.pixel, layer.seed]);
        }
    }

    /// Uploads the mesh (once, and again after `add`) and the frame's
    /// uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &LowMistPipelines, view_proj: Mat4) {
        if self.layers.is_empty() {
            return;
        }
        if self.gpu.as_ref().is_none_or(|g| g.layers != self.layers.len()) {
            let mut positions = Vec::new();
            let mut uvs = Vec::new();
            let mut seeds = Vec::new();
            let mut indices = Vec::new();
            for layer in &self.layers {
                let base = (positions.len() / 3) as u32;
                for p in layer.ground.positions.chunks(3) {
                    positions.extend_from_slice(&[
                        (f64::from(p[0]) + layer.position.x) as f32,
                        (f64::from(p[1]) + layer.position.y) as f32,
                        (f64::from(p[2]) + layer.position.z) as f32,
                    ]);
                    seeds.push(layer.seed as f32);
                }
                uvs.extend_from_slice(&layer.ground.uvs);
                indices.extend(layer.ground.indices.iter().map(|i| i + base));
            }
            self.gpu = Some(LowMistGpu {
                mesh: EffectMesh::new(gpu, "low mist", &[&positions, &uvs, &seeds], &indices),
                uniforms: EffectUniforms::new(gpu, &pipelines.pipeline, std::mem::size_of::<LowMistUniforms>()),
                layers: self.layers.len(),
            });
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        let [r, g, b] = self.color;
        let now = self.layers[0].mist.map_or(0.0, |m| m[1]);
        let uniforms = LowMistUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            color: [r as f32, g as f32, b as f32, 1.0],
            mist: [self.amount as f32, now as f32, self.pixel as f32, 0.0],
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the mist (blended, after the opaque world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &LowMistPipelines) {
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        if !self.layers.iter().any(|l| l.enabled) {
            return;
        }
        on_gpu.mesh.draw(pass, &pipelines.pipeline, &on_gpu.uniforms, None);
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.layers.clear();
        self.gpu = None;
    }
}

/// The mist's `ShaderMaterial`: blended (`ALPHA_COMBINE`), two-sided, no
/// depth write.
#[derive(Debug)]
pub struct LowMistPipelines {
    pipeline: EffectPipeline,
}

impl LowMistPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        let wgsl = format!("{EFFECT_COMMON_WGSL}{LOW_MIST_WGSL}");
        Self {
            pipeline: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "low mist",
                    wgsl: &wgsl,
                    vertex_entry: "vs_low_mist",
                    fragment_entry: "fs_low_mist",
                    attributes: &[
                        wgpu::VertexFormat::Float32x3,
                        wgpu::VertexFormat::Float32x2,
                        wgpu::VertexFormat::Float32,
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
    fn layers_lie_over_the_area_and_go_with_the_amount() {
        let mut mist = LowMist::new();
        mist.add(Vector3::new(0.0, 10.0, 0.0), Vector3::new(0.0, 20.0, 50.0));
        assert!(mist.layers().is_empty());
        mist.add(Vector3::new(-100.0, 10.0, -50.0), Vector3::new(100.0, 20.0, 50.0));
        let seeds: Vec<f64> = mist.layers().iter().map(|l| l.seed).collect();
        assert_eq!(seeds, vec![0.0, 1.37, 2.74]);
        assert_eq!(mist.layers()[2].position, Vector3::new(0.0, 42.0, 0.0));
        mist.before_render(3.0);
        assert!(mist.layers().iter().all(|l| !l.enabled && l.mist.is_none()));
        mist.amount = 0.5;
        mist.before_render(3.0);
        assert_eq!(mist.layers()[1].mist, Some([0.5, 3.0, 8.0, 1.37]));
    }

    #[test]
    fn mist_draws_over_the_ground() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = LowMistPipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut mist = LowMist::new();
        mist.pixel = 1.0;
        mist.amount = 1.0;
        mist.add(Vector3::new(-400.0, 0.0, -400.0), Vector3::new(400.0, 0.0, 400.0));
        mist.before_render(1.0);
        let camera = Camera {
            position: glam::Vec3::new(0.0, 300.0, 0.0),
            pitch: 89.0_f32.to_radians(),
            ..Camera::default()
        };
        mist.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            mist.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let lit = rgba.chunks(4).filter(|p| p[0] > 20).count();
        assert!(lit > 50, "{lit} pixels of mist");
    }
}
