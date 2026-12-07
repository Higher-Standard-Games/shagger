//! SHAG `src/engine/rendering/WindowViews.ts`: views out of a building:
//! surfaces that show a captured outside instead of their own texture, with
//! parallax. For cutaway (side-view) interiors whose windows and edges look
//! out on a place modelled elsewhere, for example the district street a
//! building stands on.
//!
//! The outside is captured once into a cubemap: any meshes the caller hands
//! over are rendered from one point, with a gradient sky behind them. A
//! view surface then casts each pixel's view ray into a box round that
//! point (box projection) and samples the cube where the ray leaves the
//! box, so what a window shows slides behind its frame as the camera moves.
//! Rays are cast from points snapped to a grid of `pixel` units, so the
//! view is drawn in the same chunky pixels as the world's textures.
//!
//! Two kinds of surface: a "window" keeps a little of its own lit glass
//! over the view; a "backdrop" shows only the view.
//!
//! Off unless used: nothing is made until `set_source` and `attach` are
//! called.
//!
//! What changed:
//! - There are no material plugins or reflection probes.
//!   [`WindowViews::attach`] keeps which materials took it (by the caller's
//!   id) and their surface; [`WindowViews::uniforms`] is a plugin's
//!   `hardBindForSubMesh`, and [`WINDOW_VIEWS_WGSL`] its WGSL code as
//!   functions. Not drawn on world surfaces yet: SHAGGER's world shader has
//!   no hook for it (the view mixed in before the fog).
//! - Meshes are named by the caller's ids. The capture is the caller's:
//!   [`WindowViews::before_render`] (the scene observer) calls it while one
//!   is pending, and it answers whether it could take it (SHAG waits for
//!   the meshes and the cube to be ready). [`WindowViewCube`] holds the
//!   cube, draws the capture's sky into each face and hands each face's
//!   pass and matrix to the caller for the meshes. `onCaptured` is the
//!   caller's own business after a capture that answers `true`.
//! - SHAGGER's cube is upright, where Babylon's probe cubes are stored
//!   upside down: [`WindowViews::uniforms`] reports `viewCentre.w` as SHAG
//!   binds it (-1 once a capture cube exists), and
//!   [`WindowViews::gpu_uniforms`] writes 1, the flip SHAGGER's cube needs.

use std::collections::HashSet;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use shagger_shared::effects::flutter::{MaterialClass, PluginTarget};
use shagger_shared::js::{js_max, js_min};

use super::effect_mesh::{EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectUniforms};
use super::gpu::Gpu;
use super::hdr_target::HDR_FORMAT;
use super::world_renderer::DEPTH_FORMAT;
use crate::babylon::maths::math_vector::Vector3;
use crate::babylon::meshes::sphere_builder::{SphereVertexData, create_sphere_vertex_data};
use crate::core::color::Rgb;
use crate::lighting::reflection_volumes::face_matrices;

/// `ViewSurface`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewSurface {
    /// Keeps a little of its own lit glass over the view.
    Window,
    /// Shows only the view.
    Backdrop,
}

/// `ViewPlacement`: where the view is seen from, in the scene the view
/// surfaces are in (Babylon space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewPlacement {
    /// The capture point, as it stands in this scene.
    pub centre: Vector3,
    /// The box rays are cast into: roughly the street canyon outside.
    pub min: Vector3,
    pub max: Vector3,
}

/// `ViewSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewSettings {
    /// Size of a view pixel, world units (the world's art pixel is 3).
    pub pixel: f64,
    /// Brightness of the view.
    pub strength: f64,
    /// Aerial haze over the view: colour and amount 0..1.
    pub haze: Rgb,
    pub haze_amount: f64,
    /// Share of a window's own glass kept over the view, 0..1.
    pub glass: f64,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            pixel: 3.0,
            strength: 1.0,
            haze: [0.62, 0.6, 0.55],
            haze_amount: 0.12,
            glass: 0.15,
        }
    }
}

/// `ViewSky`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewSky {
    pub zenith: Rgb,
    pub horizon: Rgb,
    /// Below the horizon, past the captured meshes.
    pub ground: Rgb,
}

/// `VIEW_SOURCE_LAYER`: meshes in this layer are drawn only by the
/// capture, not by the scene's cameras.
pub const VIEW_SOURCE_LAYER: u32 = 0x1000_0000;

/// `CUBE_SIZE`.
pub const CUBE_SIZE: u32 = 512;

/// The placeholder cube's texel until the capture is in: a dark grey.
pub const PLACEHOLDER_TEXEL: [u8; 4] = [24, 24, 26, 255];

/// The capture's sky (`makeSky`): a sphere of radius 40000 round the
/// capture point, seen from inside, unlit, coloured per vertex.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowViewSky {
    /// Where it stands (the capture point).
    pub from: Vector3,
    pub radius: f64,
    /// Kept in f64, as Babylon keeps the arrays it built the mesh from
    /// (`setSky` reads them).
    pub mesh: SphereVertexData,
    /// RGBA per vertex (`setSky`).
    pub colors: Vec<f32>,
}

/// A plugin's uniforms, as SHAG binds them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewUniforms {
    pub view_centre: [f64; 4],
    pub view_min: [f64; 4],
    pub view_max: [f64; 4],
    pub view_eye: [f64; 4],
    pub view_haze: [f64; 4],
}

/// `WindowViews`.
#[derive(Debug, Clone)]
pub struct WindowViews {
    pub settings: ViewSettings,
    placement: ViewPlacement,
    eye: Vector3,
    cube: bool,
    placeholder: bool,
    plugins: Vec<(u64, ViewSurface)>,
    attached: HashSet<u64>,
    sky: Option<WindowViewSky>,
    source: Vec<u64>,
    pending: bool,
    observing: bool,
}

impl Default for WindowViews {
    fn default() -> Self {
        Self::new()
    }
}

fn minimize(a: Vector3, b: Vector3) -> Vector3 {
    let m = |a: f64, b: f64| if b < a { b } else { a };
    Vector3::new(m(a.x, b.x), m(a.y, b.y), m(a.z, b.z))
}

fn maximize(a: Vector3, b: Vector3) -> Vector3 {
    let m = |a: f64, b: f64| if b > a { b } else { a };
    Vector3::new(m(a.x, b.x), m(a.y, b.y), m(a.z, b.z))
}

impl WindowViews {
    /// `new WindowViews(scene)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            settings: ViewSettings::default(),
            placement: ViewPlacement {
                centre: Vector3::zero(),
                min: Vector3::new(-1.0, -1.0, -1.0),
                max: Vector3::new(1.0, 1.0, 1.0),
            },
            eye: Vector3::zero(),
            cube: false,
            placeholder: false,
            plugins: Vec::new(),
            attached: HashSet::new(),
            sky: None,
            source: Vec::new(),
            pending: false,
            observing: false,
        }
    }

    /// `placement`.
    #[must_use]
    pub fn placement(&self) -> ViewPlacement {
        self.placement
    }

    /// `setSource(meshes, from, placement, sky)`: what the view shows
    /// (`meshes`, to be drawn only by the capture, in
    /// [`VIEW_SOURCE_LAYER`]), seen from `from`, and how that point maps
    /// into this scene.
    pub fn set_source(&mut self, meshes: &[u64], from: Vector3, placement: ViewPlacement, sky: &ViewSky) {
        self.dispose_capture();
        self.placement = ViewPlacement {
            centre: placement.centre,
            min: minimize(placement.min, placement.max),
            max: maximize(placement.min, placement.max),
        };
        self.source = meshes.to_vec();
        let radius = 40000.0;
        self.sky = Some(WindowViewSky {
            from,
            radius,
            mesh: create_sphere_vertex_data(radius * 2.0, 24, true),
            colors: Vec::new(),
        });
        self.set_sky(sky);
        self.cube = true;
        self.pending = true;
        self.observing = true;
    }

    /// The meshes the capture draws.
    #[must_use]
    pub fn source(&self) -> &[u64] {
        &self.source
    }

    /// The capture's sky, once a source is set.
    #[must_use]
    pub fn sky(&self) -> Option<&WindowViewSky> {
        self.sky.as_ref()
    }

    /// `setSky`: the capture's sky; call `recapture` after changing it.
    #[allow(clippy::cast_possible_truncation)]
    pub fn set_sky(&mut self, sky: &ViewSky) {
        let Some(mesh) = &mut self.sky else {
            return;
        };
        let lerp = |a: Rgb, b: Rgb, t: f64| [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t);
        let mut colors = Vec::with_capacity(mesh.mesh.positions.len() / 3 * 4);
        for p in mesh.mesh.positions.as_chunks::<3>().0 {
            let up = p[1] / mesh.radius;
            let c = if up >= 0.0 {
                lerp(sky.horizon, sky.zenith, js_min(1.0, (up * 2.2).sqrt()))
            } else {
                lerp(sky.horizon, sky.ground, js_min(1.0, -up * 8.0))
            };
            colors.extend([c[0], c[1], c[2], 1.0].map(|x| x as f32));
        }
        mesh.colors = colors;
    }

    /// `attach(meshes, surfaceOf)`: put the view on the materials of
    /// `meshes` that `surface_of` (given the mesh's index) names a kind
    /// for. Returns how many took it.
    pub fn attach(
        &mut self,
        meshes: &[PluginTarget],
        mut surface_of: impl FnMut(usize) -> Option<ViewSurface>,
    ) -> usize {
        self.placeholder = true;
        let mut count = 0;
        let mut done = HashSet::new();
        for (i, mesh) in meshes.iter().enumerate() {
            let surface = surface_of(i);
            let (Some((id, class)), Some(surface)) = (mesh.material, surface) else {
                continue;
            };
            if !done.insert(id) {
                continue;
            }
            if class != MaterialClass::Standard || self.attached.contains(&id) {
                continue;
            }
            self.attached.insert(id);
            self.plugins.push((id, surface));
            count += 1;
        }
        count
    }

    /// The materials that took the view and their surfaces, in order.
    #[must_use]
    pub fn plugins(&self) -> &[(u64, ViewSurface)] {
        &self.plugins
    }

    /// Whether the placeholder cube has been made (the first `attach`).
    #[must_use]
    pub fn has_placeholder(&self) -> bool {
        self.placeholder
    }

    /// `recapture`: take the capture again on the next frame that can.
    pub fn recapture(&mut self) {
        if self.cube {
            self.pending = true;
        }
    }

    /// `captured`.
    #[must_use]
    pub fn captured(&self) -> bool {
        self.cube && !self.pending
    }

    /// Whether a capture is waiting.
    #[must_use]
    pub fn pending(&self) -> bool {
        self.pending
    }

    /// `update(eye)`: follow the camera; call once a frame.
    pub fn update(&mut self, eye: Vector3) {
        self.eye = eye;
    }

    /// The scene observer, before each frame: while a capture is pending,
    /// `capture` is asked to take it and answers whether it could.
    pub fn before_render(&mut self, capture: impl FnOnce() -> bool) {
        if self.observing && self.pending {
            self.pending = !capture();
        }
    }

    /// The uniforms material `id` binds now (`hardBindForSubMesh`), as SHAG
    /// binds them.
    #[must_use]
    pub fn uniforms(&self, id: u64) -> Option<ViewUniforms> {
        let surface = self.plugins.iter().find(|p| p.0 == id)?.1;
        let (p, s, eye) = (&self.placement, &self.settings, self.eye);
        let flip = if self.cube { -1.0 } else { 1.0 };
        let glass = if surface == ViewSurface::Window {
            js_max(0.0, js_min(1.0, s.glass))
        } else {
            0.0
        };
        Some(ViewUniforms {
            view_centre: [p.centre.x, p.centre.y, p.centre.z, flip],
            view_min: [p.min.x, p.min.y, p.min.z, js_max(0.25, s.pixel)],
            view_max: [p.max.x, p.max.y, p.max.z, js_max(0.0, s.strength)],
            view_eye: [eye.x, eye.y, eye.z, glass],
            view_haze: [s.haze[0], s.haze[1], s.haze[2], js_max(0.0, js_min(1.0, s.haze_amount))],
        })
    }

    /// [`ViewUniforms`] as the WGSL's `ViewUniforms` struct, with
    /// `viewCentre.w` 1: SHAGGER's cube is upright.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn gpu_uniforms(u: &ViewUniforms) -> [[f32; 4]; 5] {
        let f = |v: [f64; 4]| v.map(|x| x as f32);
        let mut centre = f(u.view_centre);
        centre[3] = 1.0;
        [centre, f(u.view_min), f(u.view_max), f(u.view_eye), f(u.view_haze)]
    }

    fn dispose_capture(&mut self) {
        self.observing = false;
        self.cube = false;
        self.sky = None;
        self.source.clear();
        self.pending = false;
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.dispose_capture();
        self.plugins.clear();
        self.attached.clear();
        self.placeholder = false;
    }
}

/// The plugin's fragment code as WGSL functions. A world surface with a
/// view, with `cube` and `cube_sampler` bound (the capture's cube, or the
/// placeholder) and `view` its [`WindowViews::gpu_uniforms`], before the
/// fog (`CUSTOM_FRAGMENT_BEFORE_FOG`):
/// `color = window_view(view, cube, cube_sampler, position, color);`
pub const WINDOW_VIEWS_WGSL: &str = r"
struct ViewUniforms {
    // xyz capture point, w the cube's y flip
    centre: vec4f,
    // xyz box min, w view pixel
    min: vec4f,
    // xyz box max, w strength
    max: vec4f,
    // xyz eye, w glass kept
    eye: vec4f,
    // rgb haze, w amount
    haze: vec4f,
};
fn wv_look(view: ViewUniforms, cube: texture_cube<f32>, cube_sampler: sampler, p: vec3f, v: vec3f) -> vec3f {
    let q = (floor(p / view.min.w) + 0.5) * view.min.w;
    let vv = v + select(vec3f(-1e-4), vec3f(1e-4), v >= vec3f(0.0));
    let tf = max((view.max.xyz - q) / vv, (view.min.xyz - q) / vv);
    let d = max(0.0, min(min(tf.x, tf.y), tf.z));
    var dir = q + vv * d - view.centre.xyz;
    dir.y *= view.centre.w;
    return textureSampleLevel(cube, cube_sampler, dir, 0.0).rgb;
}
fn window_view(view: ViewUniforms, cube: texture_cube<f32>, cube_sampler: sampler, pw: vec3f, color: vec4f) -> vec4f {
    let seen = mix(wv_look(view, cube, cube_sampler, pw, normalize(pw - view.eye.xyz)), view.haze.rgb, view.haze.a) * view.max.w;
    return vec4f(mix(seen, color.rgb, view.eye.w), color.a);
}
";

const SKY_WGSL: &str = r"
struct Face {
    view_proj: mat4x4f,
    origin: vec4f,
};
@group(0) @binding(0) var<uniform> face: Face;
struct SkyOut {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
};
@vertex
fn vs_sky(@location(0) position: vec3f, @location(1) color: vec4f) -> SkyOut {
    var out: SkyOut;
    out.color = color;
    out.position = face.view_proj * vec4f(position + face.origin.xyz, 1.0);
    return out;
}
// Unlit, white emissive: the vertex colour, clamped as the standard material clamps it
@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4f {
    return vec4f(clamp(in.color.rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}
";

/// The capture sky's material: unlit vertex colours, two-sided, drawn into
/// HDR cube faces.
#[derive(Debug)]
pub struct WindowViewPipelines {
    sky: EffectPipeline,
}

impl WindowViewPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            sky: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "window view sky",
                    wgsl: SKY_WGSL,
                    vertex_entry: "vs_sky",
                    fragment_entry: "fs_sky",
                    attributes: &[wgpu::VertexFormat::Float32x3, wgpu::VertexFormat::Float32x4],
                    blend: EffectBlend::Opaque,
                    depth_write: true,
                    cull: false,
                    textures: &[],
                    depth_bias: 0.0,
                    color_format: HDR_FORMAT,
                },
            ),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FaceUniforms {
    view_proj: [[f32; 4]; 4],
    from: [f32; 4],
}

/// A cube texture and its sampler, for a view surface to sample.
pub struct ViewCubeTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

impl std::fmt::Debug for ViewCubeTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ViewCubeTexture").finish_non_exhaustive()
    }
}

fn cube_texture(gpu: &Gpu, label: &str, size: u32, format: wgpu::TextureFormat, render: bool) -> ViewCubeTexture {
    let mut usage =
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC;
    if render {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    ViewCubeTexture { texture, view, sampler }
}

/// The placeholder cube (`RawCubeTexture` of [`PLACEHOLDER_TEXEL`]).
#[must_use]
pub fn placeholder_cube(gpu: &Gpu) -> ViewCubeTexture {
    let cube = cube_texture(
        gpu,
        "window view placeholder",
        1,
        wgpu::TextureFormat::Rgba8Unorm,
        false,
    );
    for layer in 0..6 {
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &cube.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            &PLACEHOLDER_TEXEL,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }
    cube
}

/// The capture's cube ([`CUBE_SIZE`], HDR, upright) with its sky.
pub struct WindowViewCube {
    pub cube: ViewCubeTexture,
    depth: wgpu::TextureView,
    sky: EffectMesh,
    faces: Vec<EffectUniforms>,
    from: Vector3,
}

impl std::fmt::Debug for WindowViewCube {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowViewCube").finish_non_exhaustive()
    }
}

impl WindowViewCube {
    /// Makes the cube and uploads the sky of `views` (after `set_source`).
    #[must_use]
    pub fn new(gpu: &Gpu, pipelines: &WindowViewPipelines, sky: &WindowViewSky) -> Self {
        let depth = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("window view depth"),
                size: wgpu::Extent3d {
                    width: CUBE_SIZE,
                    height: CUBE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            cube: cube_texture(gpu, "window view", CUBE_SIZE, HDR_FORMAT, true),
            depth,
            sky: EffectMesh::new(
                gpu,
                "window view sky",
                &[&sky.mesh.to_vertex_data().positions, &sky.colors],
                &sky.mesh.indices,
            ),
            faces: (0..6)
                .map(|_| EffectUniforms::new(gpu, &pipelines.sky, std::mem::size_of::<FaceUniforms>()))
                .collect(),
            from: sky.from,
        }
    }

    /// Uploads the sky's colours again (after `set_sky`).
    pub fn update_sky(&self, gpu: &Gpu, sky: &WindowViewSky) {
        self.sky.write_attribute(gpu, 1, &sky.colors);
    }

    /// Renders the six faces from the capture point: each cleared to black,
    /// the sky drawn, then `draw` given the face's pass, index and
    /// world-to-face matrix for the source meshes. One submit per face, so
    /// `draw` may write its own uniforms for each.
    #[allow(clippy::cast_possible_truncation)]
    pub fn capture(
        &self,
        gpu: &Gpu,
        pipelines: &WindowViewPipelines,
        near: f32,
        far: f32,
        mut draw: impl FnMut(&mut wgpu::RenderPass<'_>, usize, Mat4),
    ) {
        let from = Vec3::new(self.from.x as f32, self.from.y as f32, self.from.z as f32);
        for (i, matrix) in face_matrices(from, near, far).into_iter().enumerate() {
            self.faces[i].write(
                gpu,
                bytemuck::bytes_of(&FaceUniforms {
                    view_proj: matrix.to_cols_array_2d(),
                    from: [from.x, from.y, from.z, 0.0],
                }),
            );
            let target = self.cube.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("window view capture"),
            });
            {
                let mut pass =
                    super::offscreen::begin_main_pass(&mut encoder, &target, &self.depth, wgpu::Color::BLACK);
                self.sky.draw(&mut pass, &pipelines.sky, &self.faces[i], None);
                draw(&mut pass, i, matrix);
            }
            gpu.queue.submit([encoder.finish()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::effect_mesh::validate_wgsl;

    fn sky() -> ViewSky {
        ViewSky {
            zenith: [0.2, 0.4, 0.9],
            horizon: [0.8, 0.8, 0.7],
            ground: [0.1, 0.1, 0.1],
        }
    }

    #[test]
    fn the_wgsl_validates() {
        validate_wgsl(WINDOW_VIEWS_WGSL);
        validate_wgsl(SKY_WGSL);
    }

    #[test]
    fn the_capture_waits_until_it_is_taken() {
        let mut views = WindowViews::new();
        views.recapture();
        assert!(!views.captured());
        let t = |id, class| PluginTarget {
            material: Some((id, class)),
        };
        let meshes = [
            t(1, MaterialClass::Standard),
            t(2, MaterialClass::Standard),
            t(1, MaterialClass::Standard),
        ];
        let count = views.attach(&meshes, |i| (i != 1).then_some(ViewSurface::Window));
        assert_eq!(count, 1);
        assert_eq!(views.uniforms(1).map(|u| u.view_centre[3]), Some(1.0));
        views.set_source(
            &[7, 8],
            Vector3::new(0.0, 10.0, 0.0),
            ViewPlacement {
                centre: Vector3::zero(),
                min: Vector3::new(5.0, -5.0, 5.0),
                max: Vector3::new(-5.0, 5.0, -5.0),
            },
            &sky(),
        );
        let u = views.uniforms(1).expect("attached");
        assert_eq!(u.view_centre[3], -1.0);
        assert_eq!(u.view_min, [-5.0, -5.0, -5.0, 3.0]);
        assert_eq!(u.view_eye[3], 0.15);
        views.before_render(|| false);
        assert!(!views.captured());
        views.before_render(|| true);
        assert!(views.captured());
        views.before_render(|| panic!("no capture pending"));
        let colors = &views.sky().expect("sky").colors;
        // The top vertex is the zenith, the bottom the ground
        assert_eq!(&colors[0..3], &[0.2, 0.4, 0.9]);
        assert_eq!(&colors[colors.len() - 4..colors.len() - 1], &[0.1, 0.1, 0.1]);
    }

    #[test]
    fn the_sky_fills_the_cube() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut views = WindowViews::new();
        views.set_source(
            &[],
            Vector3::zero(),
            ViewPlacement {
                centre: Vector3::zero(),
                min: Vector3::new(-1.0, -1.0, -1.0),
                max: Vector3::new(1.0, 1.0, 1.0),
            },
            &sky(),
        );
        let pipelines = WindowViewPipelines::new(&gpu);
        let cube = WindowViewCube::new(&gpu, &pipelines, views.sky().expect("sky"));
        let mut faces = 0;
        cube.capture(&gpu, &pipelines, 1.0, 100_000.0, |_, _, _| faces += 1);
        assert_eq!(faces, 6);
        // Read the middle texel of the +Y face: the zenith
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &cube.cube.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: CUBE_SIZE / 2,
                    y: CUBE_SIZE / 2,
                    z: 2,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let bytes = buffer.slice(..).get_mapped_range().expect("mapped").to_vec();
        let half = |i: usize| half::f16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32();
        let (r, g, b) = (half(0), half(2), half(4));
        assert!(b > 0.8 && r < 0.3 && g > 0.3 && g < 0.5, "{r} {g} {b}");
        let _ = placeholder_cube(&gpu);
    }
}
