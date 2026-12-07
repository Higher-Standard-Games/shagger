//! SHAG `src/engine/effects/GlowMarker.ts`: a glowing ring on the ground
//! with a soft column of light rising from it, the mark of a place the
//! player can use (a door, a way down, a start). Additive, unlit, no depth
//! write, so it reads as light spilling on the ground. `pixel` > 0 snaps
//! the ring to blocks of that many world units and steps the glow into
//! dithered bands, to sit with pixel art.
//!
//! Generic (no game names); a game makes and places the markers and calls
//! `update` each frame. The shaders sample no textures.
//!
//! What changed:
//! - The start of the marker's clock (`Math.random() * 10`) takes the
//!   random number from the caller ([`GlowMarker::new`]).
//! - The ring and column are kept as vertex data under the root's place;
//!   [`GlowMarker::prepare`] uploads them with the uniforms `update` set,
//!   and [`GlowMarker::draw`] draws both (ring, then column).

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose, from_values, multiply};
use crate::babylon::meshes::cylinder_builder::{CylinderCap, create_cylinder_vertex_data};
use crate::babylon::meshes::ground_builder::create_ground;
use crate::babylon::meshes::vertex_data::VertexData;
use crate::core::color::Rgb;
use crate::rendering::effect_mesh::{
    EFFECT_COMMON_WGSL, EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectUniforms,
};
use crate::rendering::gpu::Gpu;

/// The shaders, in WGSL.
pub const GLOW_MARKER_WGSL: &str = include_str!("glow_marker.wgsl");

/// `GlowMarkerOptions`; `None` takes SHAG's default.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GlowMarkerOptions {
    /// Ring radius, world units (40).
    pub radius: Option<f64>,
    /// Column height, world units (90; 0: no column).
    pub height: Option<f64>,
    /// Linear RGB; brighter than 1 glows more.
    pub color: Option<Rgb>,
    /// Pixel block size, world units (0: smooth).
    pub pixel: Option<f64>,
    /// Turning dashes on the rim instead of a whole ring.
    pub dashed: Option<bool>,
}

/// The uniforms `update` last set: `params` and `tint` of the ring and
/// the column.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GlowMarkerUniforms {
    pub ring_params: Option<[f64; 4]>,
    pub ring_tint: Option<[f64; 4]>,
    pub column_params: Option<[f64; 4]>,
    pub column_tint: Option<[f64; 4]>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlowGpuUniforms {
    view_proj: [[f32; 4]; 4],
    ring_world: [[f32; 4]; 4],
    column_world: [[f32; 4]; 4],
    ring_params: [f32; 4],
    column_params: [f32; 4],
    tint: [f32; 4],
}

struct GlowGpu {
    ring: EffectMesh,
    column: Option<EffectMesh>,
    uniforms: EffectUniforms,
}

/// `GlowMarker`.
pub struct GlowMarker {
    /// The root's name.
    pub name: String,
    /// The root's position.
    pub position: Vector3,
    /// 0..1 and above: how bright the marker burns.
    pub intensity: f64,
    pub color: Rgb,
    pub dashed: bool,
    enabled: bool,
    ring: VertexData,
    column: Option<VertexData>,
    radius: f64,
    height: f64,
    pixel: f64,
    time: f64,
    uniforms: GlowMarkerUniforms,
    gpu: Option<GlowGpu>,
}

const ONE: Vector3 = Vector3::new(1.0, 1.0, 1.0);

impl GlowMarker {
    /// `new GlowMarker(scene, name, options)`; `random` is the
    /// `Math.random()` that starts its clock.
    #[must_use]
    pub fn new(name: &str, options: GlowMarkerOptions, random: impl FnOnce() -> f64) -> Self {
        let time = random() * 10.0;
        let radius = options.radius.unwrap_or(40.0);
        let height = options.height.unwrap_or(90.0);
        // The disc reaches past the rim for the halo
        let size = radius * 2.8;
        let ring = create_ground(size, size, 1, 1);
        let column = (height > 0.0).then(|| {
            // The cylinder's own origin is its middle: its foot goes on the ground
            let lift = from_values([
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                height / 2.0,
                0.0,
                1.0,
            ]);
            create_cylinder_vertex_data(height, radius * 1.7, radius * 1.7, 20, CylinderCap::None)
                .bake(&lift)
                .to_vertex_data()
        });
        Self {
            name: name.to_owned(),
            position: Vector3::zero(),
            intensity: 1.0,
            color: options.color.unwrap_or([1.2, 0.85, 0.4]),
            dashed: options.dashed.unwrap_or(false),
            enabled: true,
            ring,
            column,
            radius,
            height,
            pixel: options.pixel.unwrap_or(0.0),
            time,
            uniforms: GlowMarkerUniforms::default(),
            gpu: None,
        }
    }

    /// `setPosition`.
    pub fn set_position(&mut self, x: f64, y: f64, z: f64) {
        self.position = Vector3::new(x, y, z);
    }

    /// `setEnabled`.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    /// `enabled`.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// The ring's vertex data (a ground under the root, lifted 1.5).
    #[must_use]
    pub fn ring(&self) -> &VertexData {
        &self.ring
    }

    /// The column's vertex data, its foot baked onto the ground.
    #[must_use]
    pub fn column(&self) -> Option<&VertexData> {
        self.column.as_ref()
    }

    /// The marker's clock, seconds.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The uniforms as last set.
    #[must_use]
    pub fn uniforms(&self) -> &GlowMarkerUniforms {
        &self.uniforms
    }

    /// The ring's world matrix (Babylon's).
    #[must_use]
    pub fn ring_world(&self) -> Matrix {
        let root = self.root_world();
        let ring = compose(
            ONE,
            Quaternion::rotation_yaw_pitch_roll(0.0, 0.0, 0.0),
            Vector3::new(0.0, 1.5, 0.0),
        );
        multiply(&ring, &root)
    }

    /// The column's world matrix (Babylon's).
    #[must_use]
    pub fn column_world(&self) -> Matrix {
        let root = self.root_world();
        let column = compose(ONE, Quaternion::rotation_yaw_pitch_roll(0.0, 0.0, 0.0), Vector3::zero());
        multiply(&column, &root)
    }

    fn root_world(&self) -> Matrix {
        compose(ONE, Quaternion::rotation_yaw_pitch_roll(0.0, 0.0, 0.0), self.position)
    }

    /// `update(dt)`, `dt` in seconds.
    pub fn update(&mut self, dt: f64) {
        if !self.enabled {
            return;
        }
        self.time += dt;
        let c = self.color;
        let tint = [c[0], c[1], c[2], if self.dashed { 1.0 } else { 0.0 }];
        self.uniforms.ring_params = Some([self.radius, self.time, self.pixel, self.intensity]);
        self.uniforms.ring_tint = Some(tint);
        if self.column.is_some() {
            self.uniforms.column_params = Some([self.height, self.time, self.pixel, self.intensity]);
            self.uniforms.column_tint = Some(tint);
        }
    }

    /// Uploads the marker (once) and the uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &GlowMarkerPipelines, view_proj: Mat4) {
        if self.gpu.is_none() {
            let column = self
                .column
                .as_ref()
                .map(|c| EffectMesh::new(gpu, "glow marker column", &[&c.positions], &c.indices));
            self.gpu = Some(GlowGpu {
                ring: EffectMesh::new(gpu, "glow marker ring", &[&self.ring.positions], &self.ring.indices),
                column,
                uniforms: EffectUniforms::new(gpu, &pipelines.ring, std::mem::size_of::<GlowGpuUniforms>()),
            });
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        let u = &self.uniforms;
        let four = |v: Option<[f64; 4]>| v.unwrap_or([0.0; 4]).map(|x| x as f32);
        let matrix = |m: Matrix| Mat4::from_cols_array(&m).to_cols_array_2d();
        let uniforms = GlowGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            ring_world: matrix(self.ring_world()),
            column_world: matrix(self.column_world()),
            ring_params: four(u.ring_params),
            column_params: four(u.column_params),
            tint: four(u.ring_tint),
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the ring and the column (added, after the opaque world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &GlowMarkerPipelines) {
        if !self.enabled {
            return;
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        on_gpu.ring.draw(pass, &pipelines.ring, &on_gpu.uniforms, None);
        if let Some(column) = &on_gpu.column {
            column.draw(pass, &pipelines.column, &on_gpu.uniforms, None);
        }
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.gpu = None;
    }
}

/// The ring's and the column's `ShaderMaterial`s: `ALPHA_ADD`, two-sided,
/// no depth write. One uniform block serves both.
#[derive(Debug)]
pub struct GlowMarkerPipelines {
    ring: EffectPipeline,
    column: EffectPipeline,
}

impl GlowMarkerPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        let wgsl = format!("{EFFECT_COMMON_WGSL}{GLOW_MARKER_WGSL}");
        let pipeline = |label, vertex_entry, fragment_entry| {
            EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label,
                    wgsl: &wgsl,
                    vertex_entry,
                    fragment_entry,
                    attributes: &[wgpu::VertexFormat::Float32x3],
                    blend: EffectBlend::Add,
                    depth_write: false,
                    cull: false,
                    textures: &[],
                    depth_bias: 0.0,
                    color_format,
                },
            )
        };
        Self {
            ring: pipeline("glow marker ring", "vs_ring", "fs_ring"),
            column: pipeline("glow marker column", "vs_column", "fs_column"),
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
    fn a_marker_without_a_column_and_its_clock() {
        let mut marker = GlowMarker::new(
            "door",
            GlowMarkerOptions {
                height: Some(0.0),
                dashed: Some(true),
                ..GlowMarkerOptions::default()
            },
            || 0.5,
        );
        assert!(marker.column().is_none());
        assert_eq!(marker.time(), 5.0);
        marker.update(0.25);
        assert_eq!(marker.uniforms().ring_tint, Some([1.2, 0.85, 0.4, 1.0]));
        assert_eq!(marker.uniforms().ring_params, Some([40.0, 5.25, 0.0, 1.0]));
        marker.set_enabled(false);
        marker.update(1.0);
        assert_eq!(marker.time(), 5.25);
    }

    #[test]
    fn the_ring_and_column_glow() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = GlowMarkerPipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut marker = GlowMarker::new(
            "start",
            GlowMarkerOptions {
                pixel: Some(2.0),
                ..GlowMarkerOptions::default()
            },
            || 0.0,
        );
        marker.set_position(0.0, 0.0, 0.0);
        marker.update(0.0);
        let camera = Camera {
            position: glam::Vec3::new(0.0, 150.0, -150.0),
            pitch: 45.0_f32.to_radians(),
            ..Camera::default()
        };
        marker.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            marker.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let lit = rgba.chunks(4).filter(|p| p[0] > 30).count();
        assert!(lit > 50, "{lit} pixels of glow");
    }
}
