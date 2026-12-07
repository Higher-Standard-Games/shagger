//! SHAG `src/engine/effects/StylizedWater.ts`: a stylised outdoor water
//! surface for a diorama, a bright, mostly opaque river with soft shallows,
//! foam at the banks, ripple lines that run along the shore, and sparse sun
//! glints, all snapped to a pixel grid so it sits with pixel-art textures.
//!
//! The shore comes from the meshes themselves: their triangles are
//! rasterised from above into a grid, and a distance transform gives every
//! water cell its distance to the nearest bank, stored in a small texture.
//!
//! It does not reflect or refract; the renderer's full water
//! (`rendering::water`) does that, and this is the cheap, art-directed
//! alternative for top-down views where the bank and the colour matter
//! more.
//!
//! What changed:
//! - SHAG swaps the meshes' materials. Here `apply` takes the meshes'
//!   triangles and world matrices ([`WaterMesh`], by the caller's id), and
//!   the game draws them with [`StylizedWater::draw`] instead of their own
//!   material until `restore` (which returns the ids it gives back).
//! - No scene observer: the game calls [`StylizedWater::before_render`] once
//!   a frame with the frame's milliseconds and the camera's position.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use shagger_shared::js::{js_max, js_min, js_round};

use crate::babylon::maths::math_vector::{Matrix, Vector3, transform_coordinates};
use crate::core::color::Rgb;
use crate::rendering::effect_mesh::{
    EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectTexture, EffectUniforms, RawRgbaTexture,
};
use crate::rendering::gpu::Gpu;

/// The shaders, in WGSL.
pub const STYLIZED_WATER_WGSL: &str = include_str!("stylized_water.wgsl");

/// `StylizedWaterSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StylizedWaterSettings {
    pub shallow_color: Rgb,
    pub deep_color: Rgb,
    pub foam_color: Rgb,
    /// Overall brightness (the surface is not lightmapped).
    pub brightness: f64,
    /// Foam and ripple strength, 0..1.
    pub foam: f64,
    /// Glint strength.
    pub glints: f64,
    /// Pixel size of the pattern, world units.
    pub pixel: f64,
    /// Current, world units per second along x and z.
    pub flow_x: f64,
    pub flow_z: f64,
}

impl Default for StylizedWaterSettings {
    fn default() -> Self {
        Self {
            shallow_color: [0.3, 0.62, 0.66],
            deep_color: [0.07, 0.26, 0.46],
            foam_color: [0.92, 0.97, 1.0],
            brightness: 0.8,
            foam: 0.85,
            glints: 1.0,
            pixel: 4.0,
            flow_x: 0.0,
            flow_z: 10.0,
        }
    }
}

/// Grid cell for the shore distance field, world units.
pub const CELL: f64 = 4.0;
/// Distances are stored up to this many units.
pub const MAX_DISTANCE: f64 = 64.0;

/// A water mesh: the caller's id, its local positions and triangles, and
/// its world matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterMesh {
    pub id: u64,
    pub positions: Vec<f32>,
    pub indices: Vec<u32>,
    pub world: Matrix,
}

/// The shore distance field: RGBA bytes (the distance in r, g and b) and
/// `shoreRect` (grid origin x, z and one over the grid's size).
#[derive(Debug, Clone, PartialEq)]
pub struct ShoreField {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
    pub rect: [f64; 4],
}

/// The material's uniforms as last set.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StylizedWaterUniforms {
    pub time: Option<f64>,
    pub shallow_color: Option<Rgb>,
    pub deep_color: Option<Rgb>,
    pub foam_color: Option<Rgb>,
    pub to_sun: Option<Vector3>,
    /// Brightness, foam, glints, pixel.
    pub look: Option<[f64; 4]>,
    pub flow: Option<[f64; 2]>,
    pub eye: Option<Vector3>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaterGpuUniforms {
    view_proj: [[f32; 4]; 4],
    shore_rect: [f32; 4],
    shallow: [f32; 4],
    deep: [f32; 4],
    foam: [f32; 4],
    eye: [f32; 4],
    to_sun: [f32; 4],
    look: [f32; 4],
    // xy flow, z time, w maxDistance
    flow_time: [f32; 4],
}

struct WaterGpu {
    mesh: EffectMesh,
    uniforms: EffectUniforms,
    /// Kept with the bind group that samples it.
    _shore: RawRgbaTexture,
    textures: wgpu::BindGroup,
}

/// `StylizedWater`.
pub struct StylizedWater {
    pub settings: StylizedWaterSettings,
    to_sun: Vector3,
    originals: Vec<WaterMesh>,
    shore: Option<ShoreField>,
    time: f64,
    uniforms: StylizedWaterUniforms,
    gpu: Option<WaterGpu>,
    dirty: bool,
}

impl Default for StylizedWater {
    fn default() -> Self {
        Self::new()
    }
}

impl StylizedWater {
    /// `new StylizedWater(scene)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            settings: StylizedWaterSettings::default(),
            to_sun: Vector3::new(0.0, 1.0, 0.0),
            originals: Vec::new(),
            shore: None,
            time: 0.0,
            uniforms: StylizedWaterUniforms::default(),
            gpu: None,
            dirty: false,
        }
    }

    /// The before-render observer: `delta_ms` is the frame's milliseconds,
    /// `eye` the active camera's `globalPosition`.
    pub fn before_render(&mut self, delta_ms: f64, eye: Option<Vector3>) {
        if self.originals.is_empty() {
            return;
        }
        self.time += delta_ms / 1000.0;
        let s = self.settings;
        let u = &mut self.uniforms;
        u.time = Some(self.time);
        u.shallow_color = Some(s.shallow_color);
        u.deep_color = Some(s.deep_color);
        u.foam_color = Some(s.foam_color);
        u.to_sun = Some(self.to_sun);
        u.look = Some([s.brightness, s.foam, s.glints, s.pixel]);
        u.flow = Some([s.flow_x, s.flow_z]);
        if let Some(eye) = eye {
            u.eye = Some(eye);
        }
    }

    /// The uniforms as last set. `toSun` and the colours hold the water's
    /// own values (Babylon keeps the references), so once set they follow
    /// them.
    #[must_use]
    pub fn uniforms(&self) -> StylizedWaterUniforms {
        let mut u = self.uniforms;
        u.to_sun = u.to_sun.map(|_| self.to_sun);
        u.shallow_color = u.shallow_color.map(|_| self.settings.shallow_color);
        u.deep_color = u.deep_color.map(|_| self.settings.deep_color);
        u.foam_color = u.foam_color.map(|_| self.settings.foam_color);
        u
    }

    /// The seconds the water has run.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The shore field, once built.
    #[must_use]
    pub fn shore(&self) -> Option<&ShoreField> {
        self.shore.as_ref()
    }

    /// Direction the sunlight travels (pointing down), for the glints.
    pub fn set_sun(&mut self, direction: Vector3) {
        self.to_sun = direction.scale(-1.0).normalize();
    }

    /// Take over these meshes' surfaces. Returns how many.
    pub fn apply(&mut self, meshes: &[WaterMesh]) -> usize {
        // Fresh is judged before any is taken, so a mesh named twice in one
        // call counts twice (the Map keeps it once).
        let fresh: Vec<&WaterMesh> = meshes
            .iter()
            .filter(|mesh| !self.originals.iter().any(|m| m.id == mesh.id))
            .collect();
        for mesh in &fresh {
            if !self.originals.iter().any(|m| m.id == mesh.id) {
                self.originals.push((*mesh).clone());
            }
        }
        let fresh = fresh.len();
        if fresh > 0 {
            self.build_shore();
            self.dirty = true;
        }
        fresh
    }

    /// Give the meshes their own materials back: the ids given back.
    pub fn restore(&mut self) -> Vec<u64> {
        self.dirty = true;
        self.originals.drain(..).map(|m| m.id).collect()
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.originals.len()
    }

    /// Rasterise the water from above and store each cell's distance to the
    /// bank.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::many_single_char_names
    )]
    fn build_shore(&mut self) {
        let mut triangles: Vec<f64> = Vec::new();
        let mut min_x = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for mesh in &self.originals {
            for &index in &mesh.indices {
                let i = index as usize * 3;
                let at = |k: usize| mesh.positions.get(i + k).map_or(f64::NAN, |&v| f64::from(v));
                let p = transform_coordinates(Vector3::new(at(0), at(1), at(2)), &mesh.world);
                triangles.push(p.x);
                triangles.push(p.z);
                min_x = js_min(min_x, p.x);
                max_x = js_max(max_x, p.x);
                min_z = js_min(min_z, p.z);
                max_z = js_max(max_z, p.z);
            }
        }
        if triangles.is_empty() {
            return;
        }
        // A margin of land around the water, so the edge cells see a bank
        min_x -= CELL * 2.0;
        min_z -= CELL * 2.0;
        let width = ((max_x - min_x) / CELL).ceil() + 3.0;
        let height = ((max_z - min_z) / CELL).ceil() + 3.0;
        let (w, h) = (width as usize, height as usize);
        let mut water = vec![0u8; w * h];
        let mut t = 0;
        while t + 5 < triangles.len() {
            let [ax, az, bx, bz, cx, cz] = std::array::from_fn(|k| triangles[t + k]);
            let x0 = js_max(0.0, ((js_min(js_min(ax, bx), cx) - min_x) / CELL).floor());
            let x1 = js_min(width - 1.0, ((js_max(js_max(ax, bx), cx) - min_x) / CELL).ceil());
            let z0 = js_max(0.0, ((js_min(js_min(az, bz), cz) - min_z) / CELL).floor());
            let z1 = js_min(height - 1.0, ((js_max(js_max(az, bz), cz) - min_z) / CELL).ceil());
            let mut z = z0;
            while z <= z1 {
                let mut x = x0;
                while x <= x1 {
                    if inside_triangle(
                        min_x + (x + 0.5) * CELL,
                        min_z + (z + 0.5) * CELL,
                        [ax, az, bx, bz, cx, cz],
                    ) {
                        water[z as usize * w + x as usize] = 1;
                    }
                    x += 1.0;
                }
                z += 1.0;
            }
            t += 6;
        }
        let distance = chamfer_distance(&water, w, h);
        let mut bytes = vec![0u8; w * h * 4];
        for i in 0..w * h {
            let value = js_round(js_min(1.0, (f64::from(distance[i]) * CELL) / MAX_DISTANCE) * 255.0) as u8;
            bytes[i * 4..i * 4 + 4].copy_from_slice(&[value, value, value, 255]);
        }
        self.shore = Some(ShoreField {
            width: w as u32,
            height: h as u32,
            bytes,
            rect: [min_x, min_z, 1.0 / (width * CELL), 1.0 / (height * CELL)],
        });
    }

    /// Uploads the water (after `apply` or `restore`), its shore and the
    /// frame's uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &StylizedWaterPipelines, view_proj: Mat4) {
        if self.originals.is_empty() {
            self.gpu = None;
            return;
        }
        let Some(shore) = &self.shore else {
            return;
        };
        if self.gpu.is_none() || self.dirty {
            let mut positions = Vec::new();
            let mut indices = Vec::new();
            for mesh in &self.originals {
                let base = (positions.len() / 3) as u32;
                for p in mesh.positions.chunks(3) {
                    let w = transform_coordinates(
                        Vector3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])),
                        &mesh.world,
                    );
                    positions.extend_from_slice(&[w.x as f32, w.y as f32, w.z as f32]);
                }
                indices.extend(mesh.indices.iter().map(|i| i + base));
            }
            let texture = RawRgbaTexture::new(
                gpu,
                "stylized water shore",
                shore.width,
                shore.height,
                &shore.bytes,
                true,
            );
            let textures = pipelines
                .pipeline
                .texture_bind_group(gpu, &[(&texture.view, &texture.sampler)]);
            self.gpu = Some(WaterGpu {
                mesh: EffectMesh::new(gpu, "stylized water", &[&positions], &indices),
                uniforms: EffectUniforms::new(gpu, &pipelines.pipeline, std::mem::size_of::<WaterGpuUniforms>()),
                _shore: texture,
                textures,
            });
            self.dirty = false;
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        let u = self.uniforms();
        let c = |c: Option<Rgb>| c.map_or([0.0; 4], |c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0]);
        let v = |v: Option<Vector3>| v.map_or([0.0; 4], |v| [v.x as f32, v.y as f32, v.z as f32, 0.0]);
        let flow = u.flow.unwrap_or([0.0; 2]);
        let uniforms = WaterGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            shore_rect: shore.rect.map(|x| x as f32),
            shallow: c(u.shallow_color),
            deep: c(u.deep_color),
            foam: c(u.foam_color),
            eye: v(u.eye),
            to_sun: v(u.to_sun),
            look: u.look.unwrap_or([0.0; 4]).map(|x| x as f32),
            flow_time: [
                flow[0] as f32,
                flow[1] as f32,
                u.time.unwrap_or(0.0) as f32,
                MAX_DISTANCE as f32,
            ],
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the water surfaces (opaque, with the world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &StylizedWaterPipelines) {
        if let Some(on_gpu) = &self.gpu {
            on_gpu
                .mesh
                .draw(pass, &pipelines.pipeline, &on_gpu.uniforms, Some(&on_gpu.textures));
        }
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.restore();
        self.shore = None;
        self.gpu = None;
    }
}

/// `insideTriangle`.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn inside_triangle(px: f64, pz: f64, t: [f64; 6]) -> bool {
    let [ax, az, bx, bz, cx, cz] = t;
    let d1 = (px - bx) * (az - bz) - (ax - bx) * (pz - bz);
    let d2 = (px - cx) * (bz - cz) - (bx - cx) * (pz - cz);
    let d3 = (px - ax) * (cz - az) - (cx - ax) * (pz - az);
    let negative = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let positive = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(negative && positive)
}

/// `chamferDistance`: distance in cells from each water cell to the nearest
/// dry one (two-pass chamfer, 1 and 1.4), in a `Float32Array`.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::float_cmp)]
pub fn chamfer_distance(water: &[u8], width: usize, height: usize) -> Vec<f32> {
    let far = (width + height) as f32;
    let mut d: Vec<f32> = water.iter().map(|&w| if w != 0 { far } else { 0.0 }).collect();
    let at = |d: &[f32], x: isize, z: isize| -> f64 {
        if x < 0 || z < 0 || x >= width as isize || z >= height as isize {
            0.0
        } else {
            f64::from(d[z as usize * width + x as usize])
        }
    };
    for z in 0..height as isize {
        for x in 0..width as isize {
            let i = z as usize * width + x as usize;
            if d[i] == 0.0 {
                continue;
            }
            let m = [
                f64::from(d[i]),
                at(&d, x - 1, z) + 1.0,
                at(&d, x, z - 1) + 1.0,
                at(&d, x - 1, z - 1) + 1.4,
                at(&d, x + 1, z - 1) + 1.4,
            ]
            .into_iter()
            .fold(f64::INFINITY, js_min);
            d[i] = m as f32;
        }
    }
    for z in (0..height as isize).rev() {
        for x in (0..width as isize).rev() {
            let i = z as usize * width + x as usize;
            if d[i] == 0.0 {
                continue;
            }
            let m = [
                f64::from(d[i]),
                at(&d, x + 1, z) + 1.0,
                at(&d, x, z + 1) + 1.0,
                at(&d, x + 1, z + 1) + 1.4,
                at(&d, x - 1, z + 1) + 1.4,
            ]
            .into_iter()
            .fold(f64::INFINITY, js_min);
            d[i] = m as f32;
        }
    }
    d
}

/// The water's `ShaderMaterial`: opaque, two-sided, writing depth, the
/// shore field sampled bilinear.
#[derive(Debug)]
pub struct StylizedWaterPipelines {
    pipeline: EffectPipeline,
}

impl StylizedWaterPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        Self {
            pipeline: EffectPipeline::new(
                gpu,
                &EffectPipelineDesc {
                    label: "stylized water",
                    wgsl: STYLIZED_WATER_WGSL,
                    vertex_entry: "vs_water",
                    fragment_entry: "fs_water",
                    attributes: &[wgpu::VertexFormat::Float32x3],
                    blend: EffectBlend::Opaque,
                    depth_write: true,
                    cull: false,
                    textures: &[EffectTexture::D2],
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
    use crate::babylon::maths::math_vector::from_values;
    use crate::rendering::camera::Camera;
    use crate::rendering::effect_mesh::{test_depth, validate_wgsl};
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};

    fn river() -> WaterMesh {
        WaterMesh {
            id: 7,
            positions: vec![
                -100.0, 0.0, -40.0, 100.0, 0.0, -40.0, 100.0, 0.0, 40.0, -100.0, 0.0, 40.0,
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            world: from_values([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
        }
    }

    #[test]
    fn the_middle_of_a_river_is_furthest_from_the_banks() {
        validate_wgsl(STYLIZED_WATER_WGSL);
        let mut water = StylizedWater::new();
        assert_eq!(water.apply(&[river()]), 1);
        assert_eq!(water.apply(&[river()]), 0);
        let shore = water.shore().expect("shore");
        let at = |x: u32, z: u32| shore.bytes[((z * shore.width + x) * 4) as usize];
        let mid = shore.height / 2;
        assert_eq!(at(0, mid), 0);
        assert!(
            at(shore.width / 2, mid) > at(shore.width / 2, 4),
            "deeper in the middle"
        );
        assert_eq!(water.restore(), vec![7]);
    }

    #[test]
    fn water_draws_its_colours() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = StylizedWaterPipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut water = StylizedWater::new();
        water.apply(&[river()]);
        let camera = Camera {
            position: glam::Vec3::new(0.0, 200.0, 0.0),
            pitch: 89.0_f32.to_radians(),
            ..Camera::default()
        };
        water.before_render(100.0, Some(Vector3::new(0.0, 200.0, 0.0)));
        water.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            water.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let blue = rgba.chunks(4).filter(|p| p[2] > 40 && p[2] >= p[0]).count();
        assert!(blue > 500, "{blue} pixels of water");
    }
}
