//! SHAG `src/engine/rendering/SkyBackdrop.ts`: a painted sky round the
//! world: a vertical gradient (zenith, horizon, and the ground haze below
//! the horizon) with up to three skyline layers, each a strip of pixel art
//! on a virtual ring round the map. Every pixel finds where its view ray
//! meets each ring, so the near skyline slides past the far one as the
//! camera moves: real parallax from one dome, without far geometry.
//!
//! Drawn after the world, behind it (no depth write), blended.
//!
//! Each layer's texture holds the art in its top half (colour and alpha)
//! and a glow mask in its bottom half (lit windows, a beacon), which `glow`
//! brightens, for example at night.
//!
//! Side-scrolling views can pin the layers to a horizon line
//! (`foot_slope`): each layer's foot then sits on that line, give or take
//! its own `lift`, however high the eye is. `None` (the default) traces
//! from the eye as it is.
//!
//! Off by default: nothing is made until it is enabled.
//!
//! What changed:
//! - The camera is not held: [`SkyBackdrop::set_enabled`] takes its `maxZ`
//!   (the dome's size) and [`SkyBackdrop::before_render`] its global
//!   position (the scene's `onBeforeRenderObservable` observer).
//! - A layer names its texture by a key ([`SkyLayer::texture`]);
//!   [`SkyBackdrop::prepare`] finds the views and samplers in the list it is
//!   given. Like Babylon's `setTexture`, a slot keeps its last texture when
//!   no layer sets one, and the dome is not drawn until every slot has one
//!   (Babylon's material is not ready before).
//! - `centre` and the colours, which Babylon's material holds by
//!   reference, are read live once set.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use shagger_shared::js::js_max;

use super::effect_mesh::{EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectTexture, EffectUniforms};
use super::gpu::Gpu;
use crate::babylon::maths::math_vector::Vector3;
use crate::babylon::meshes::sphere_builder::create_sphere;
use crate::babylon::meshes::vertex_data::VertexData;
use crate::core::color::Rgb;

/// The shaders, in WGSL.
pub const SKY_BACKDROP_WGSL: &str = include_str!("sky_backdrop.wgsl");

/// `SkyLayer`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyLayer {
    /// The texture's key: art in the top half, glow mask in the bottom
    /// half. Nearest sampling suits pixel art.
    pub texture: u64,
    /// Ring radius round `centre`, world units: nearer rings slide faster.
    pub radius: f64,
    /// Height of the art on the ring, world units, and the height of its
    /// foot.
    pub height: f64,
    pub base: f64,
    /// Times the art repeats round the ring.
    pub repeat: f64,
    /// How much the layer fades into the horizon colour (aerial haze),
    /// 0..1.
    pub haze: f64,
    /// With `foot_slope` set: how far above the horizon line the foot
    /// sits, world units on its ring (negative sinks it). 0 by default.
    pub lift: Option<f64>,
}

/// `SkyColors`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyColors {
    pub zenith: Rgb,
    pub horizon: Rgb,
    /// Below the horizon (seen past the map's edge).
    pub ground: Rgb,
    /// Glow colour of the layers' masks.
    pub glow: Rgb,
}

impl Default for SkyColors {
    fn default() -> Self {
        Self {
            zenith: [0.32, 0.36, 0.42],
            horizon: [0.62, 0.6, 0.55],
            ground: [0.2, 0.2, 0.2],
            glow: [1.0, 0.78, 0.45],
        }
    }
}

/// `layer{i}` of a missing layer.
pub const NO_LAYER: [f64; 4] = [1.0, 1.0, -1e9, 1.0];

/// The material's uniforms as the observer last set them; `None` before
/// the first frame after enabling.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SkyBackdropUniforms {
    pub eye: Option<Vector3>,
    pub centre: Option<Vector3>,
    pub zenith: Option<Rgb>,
    pub horizon: Option<Rgb>,
    pub ground: Option<Rgb>,
    pub glow_color: Option<Rgb>,
    pub levels: Option<[f64; 3]>,
    pub layers: [Option<[f64; 4]>; 3],
    /// The textures' keys bound to `tex0`..`tex2`.
    pub textures: [Option<u64>; 3],
    pub hazes: Option<[f64; 3]>,
    pub foot: Option<[f64; 2]>,
    pub lifts: Option<[f64; 3]>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkyGpuUniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    centre: [f32; 4],
    zenith: [f32; 4],
    horizon: [f32; 4],
    ground: [f32; 4],
    glow_color: [f32; 4],
    levels: [f32; 4],
    layers: [[f32; 4]; 3],
    hazes: [f32; 4],
    foot: [f32; 4],
    lifts: [f32; 4],
}

struct SkyGpu {
    mesh: EffectMesh,
    uniforms: EffectUniforms,
    textures: Option<(wgpu::BindGroup, [u64; 3])>,
}

struct Built {
    dome: VertexData,
    radius: f64,
    uniforms: SkyBackdropUniforms,
    colors_set: bool,
    gpu: Option<SkyGpu>,
}

/// `SkyBackdrop`.
pub struct SkyBackdrop {
    /// Nearest first, at most three.
    pub layers: Vec<SkyLayer>,
    pub colors: SkyColors,
    /// The rings' centre (Babylon axes), usually the map's middle.
    pub centre: Vector3,
    /// Scales the whole sky (the clock's sky light).
    pub light: f64,
    /// Glow masks' strength (0 by day).
    pub glow: f64,
    /// Pin the layers' feet to a horizon line: the tangent of the line's
    /// angle from the eye (negative is below level). `None` traces from the
    /// eye.
    pub foot_slope: Option<f64>,
    built: Option<Built>,
}

impl Default for SkyBackdrop {
    fn default() -> Self {
        Self::new()
    }
}

impl SkyBackdrop {
    /// `new SkyBackdrop(scene, camera)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            colors: SkyColors::default(),
            centre: Vector3::zero(),
            light: 1.0,
            glow: 0.0,
            foot_slope: None,
            built: None,
        }
    }

    /// `enabled`.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.built.is_some()
    }

    /// `enabled = value`; `camera_max_z` is the camera's `maxZ` when the
    /// dome is built.
    pub fn set_enabled(&mut self, value: bool, camera_max_z: f64) {
        if value == self.enabled() {
            return;
        }
        if value {
            // Inside the far plane; infinite distance keeps it round the eye
            let radius = js_max(100.0, camera_max_z * 0.45);
            self.built = Some(Built {
                dome: create_sphere(radius * 2.0, 24),
                radius,
                uniforms: SkyBackdropUniforms::default(),
                colors_set: false,
                gpu: None,
            });
        } else {
            self.built = None;
        }
    }

    /// The dome's radius and vertex data, while enabled.
    #[must_use]
    pub fn dome(&self) -> Option<(f64, &VertexData)> {
        self.built.as_ref().map(|b| (b.radius, &b.dome))
    }

    /// The uniforms as set, with `centre` and the colours live once set.
    #[must_use]
    pub fn uniforms(&self) -> Option<SkyBackdropUniforms> {
        let built = self.built.as_ref()?;
        let mut u = built.uniforms;
        if built.colors_set {
            let c = self.colors;
            u.centre = Some(self.centre);
            u.zenith = Some(c.zenith);
            u.horizon = Some(c.horizon);
            u.ground = Some(c.ground);
            u.glow_color = Some(c.glow);
        }
        Some(u)
    }

    /// The observer, before each frame: `eye` is the camera's global
    /// position.
    pub fn before_render(&mut self, eye: Vector3) {
        let Some(built) = &mut self.built else {
            return;
        };
        let u = &mut built.uniforms;
        built.colors_set = true;
        u.eye = Some(eye);
        let layers = &self.layers[..self.layers.len().min(3)];
        #[allow(clippy::cast_precision_loss)]
        let count = layers.len() as f64;
        u.levels = Some([self.light, self.glow, count]);
        let mut hazes = [0.0; 3];
        let mut lifts = [0.0; 3];
        for i in 0..3 {
            let layer = layers.get(i);
            lifts[i] = layer.and_then(|l| l.lift).unwrap_or(0.0);
            u.layers[i] = Some(layer.map_or(NO_LAYER, |l| [l.radius, l.height, l.base, l.repeat]));
            if let Some(texture) = layer.or(layers.first()).map(|l| l.texture) {
                u.textures[i] = Some(texture);
            }
            hazes[i] = layer.map_or(0.0, |l| l.haze);
        }
        u.hazes = Some(hazes);
        u.foot = Some([
            if self.foot_slope.is_none() { 0.0 } else { 1.0 },
            self.foot_slope.unwrap_or(0.0),
        ]);
        u.lifts = Some(lifts);
    }

    /// Uploads the dome (once), binds the textures named by key in
    /// `textures`, and writes the uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        pipelines: &SkyBackdropPipelines,
        view_proj: Mat4,
        textures: &[(u64, &wgpu::TextureView, &wgpu::Sampler)],
    ) {
        let Some(u) = self.uniforms() else {
            return;
        };
        let Some(built) = &mut self.built else {
            return;
        };
        let on_gpu = built.gpu.get_or_insert_with(|| SkyGpu {
            mesh: EffectMesh::new(gpu, "sky backdrop", &[&built.dome.positions], &built.dome.indices),
            uniforms: EffectUniforms::new(gpu, &pipelines.pipeline, std::mem::size_of::<SkyGpuUniforms>()),
            textures: None,
        });
        if let [Some(a), Some(b), Some(c)] = u.textures
            && on_gpu.textures.as_ref().is_none_or(|(_, keys)| *keys != [a, b, c])
        {
            let find = |key: u64| textures.iter().find(|t| t.0 == key).map(|t| (t.1, t.2));
            if let (Some(ta), Some(tb), Some(tc)) = (find(a), find(b), find(c)) {
                on_gpu.textures = Some((pipelines.pipeline.texture_bind_group(gpu, &[ta, tb, tc]), [a, b, c]));
            }
        }
        let f = |v: f64| v as f32;
        let v = |v: Option<Vector3>| v.map_or([0.0; 4], |v| [f(v.x), f(v.y), f(v.z), 0.0]);
        let c = |c: Option<Rgb>| c.map_or([0.0; 4], |c| [f(c[0]), f(c[1]), f(c[2]), 0.0]);
        let three = |t: Option<[f64; 3]>| {
            let t = t.unwrap_or([0.0; 3]);
            [f(t[0]), f(t[1]), f(t[2]), 0.0]
        };
        let foot = u.foot.unwrap_or([0.0; 2]);
        let uniforms = SkyGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            eye: v(u.eye),
            centre: v(u.centre),
            zenith: c(u.zenith),
            horizon: c(u.horizon),
            ground: c(u.ground),
            glow_color: c(u.glow_color),
            levels: three(u.levels),
            layers: u.layers.map(|l| l.unwrap_or(NO_LAYER).map(f)),
            hazes: three(u.hazes),
            foot: [f(foot[0]), f(foot[1]), 0.0, 0.0],
            lifts: three(u.lifts),
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the dome (after the world, before other blended meshes).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &SkyBackdropPipelines) {
        let Some(on_gpu) = self.built.as_ref().and_then(|b| b.gpu.as_ref()) else {
            return;
        };
        let Some((textures, _)) = &on_gpu.textures else {
            return;
        };
        on_gpu
            .mesh
            .draw(pass, &pipelines.pipeline, &on_gpu.uniforms, Some(textures));
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.built = None;
    }
}

/// The dome's `ShaderMaterial`: `ALPHA_COMBINE`, two-sided, no depth
/// write, three textures.
#[derive(Debug)]
pub struct SkyBackdropPipelines {
    pipeline: EffectPipeline,
}

impl SkyBackdropPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        Self {
            pipeline: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "sky backdrop",
                    wgsl: SKY_BACKDROP_WGSL,
                    vertex_entry: "vs_sky",
                    fragment_entry: "fs_sky",
                    attributes: &[wgpu::VertexFormat::Float32x3],
                    blend: EffectBlend::Combine,
                    depth_write: false,
                    cull: false,
                    textures: &[EffectTexture::D2; 3],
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
    use crate::rendering::effect_mesh::{RawRgbaTexture, test_depth, validate_wgsl};
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};

    #[test]
    fn the_shaders_validate() {
        validate_wgsl(SKY_BACKDROP_WGSL);
    }

    #[test]
    fn layers_fall_back_to_the_first_texture() {
        let mut sky = SkyBackdrop::new();
        sky.before_render(Vector3::zero());
        assert!(sky.uniforms().is_none());
        sky.set_enabled(true, 10.0);
        assert_eq!(sky.dome().map(|d| d.0), Some(100.0));
        let layer = SkyLayer {
            texture: 7,
            radius: 500.0,
            height: 80.0,
            base: 0.0,
            repeat: 3.0,
            haze: 0.2,
            lift: Some(4.0),
        };
        sky.layers = vec![layer];
        sky.foot_slope = Some(-0.1);
        sky.before_render(Vector3::new(1.0, 2.0, 3.0));
        let u = sky.uniforms().expect("enabled");
        assert_eq!(u.textures, [Some(7); 3]);
        assert_eq!(u.layers[1], Some(NO_LAYER));
        assert_eq!(u.foot, Some([1.0, -0.1]));
        assert_eq!(u.lifts, Some([4.0, 0.0, 0.0]));
        sky.set_enabled(false, 0.0);
        sky.set_enabled(true, 1000.0);
        assert_eq!(sky.uniforms().map(|u| u.textures), Some([None; 3]));
    }

    #[test]
    fn the_dome_paints_the_sky_and_a_skyline() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = SkyBackdropPipelines::new(&gpu, OFFSCREEN_FORMAT);
        // 4x4: the art (top rows) opaque red, the glow mask (bottom) black
        let mut bytes = Vec::new();
        for row in 0..4 {
            for _ in 0..4 {
                bytes.extend_from_slice(if row < 2 { &[0, 0, 0, 255] } else { &[255, 0, 0, 255] });
            }
        }
        let texture = RawRgbaTexture::new(&gpu, "skyline", 4, 4, &bytes, false);
        let mut sky = SkyBackdrop::new();
        sky.set_enabled(true, 4000.0);
        sky.layers = vec![SkyLayer {
            texture: 1,
            radius: 800.0,
            height: 200.0,
            base: -100.0,
            repeat: 2.0,
            haze: 0.0,
            lift: None,
        }];
        let camera = Camera {
            position: glam::Vec3::new(0.0, 0.0, 0.0),
            far: 4000.0,
            ..Camera::default()
        };
        sky.before_render(Vector3::zero());
        sky.prepare(
            &gpu,
            &pipelines,
            camera.view_projection(1.0),
            &[(1, &texture.view, &texture.sampler)],
        );
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            sky.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let red = rgba.chunks(4).filter(|p| p[0] > 200 && p[1] < 50).count();
        let sky_tone = rgba.chunks(4).filter(|p| p[1] > 60 && p[2] > 60).count();
        assert!(red > 100, "{red} skyline pixels");
        assert!(sky_tone > 100, "{sky_tone} sky pixels");
    }
}
