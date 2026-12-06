//! SHAG `src/engine/sprites/ScatterSprites.ts`: ground scatter, thousands
//! of small pixel-art sprites (grass tufts, weeds, litter, rubble) in one
//! mesh and one draw. Each item is a quad of one sheet frame: upright items
//! turn about the vertical axis to face the camera in the vertex shader;
//! flat items lie on the ground at their own angle.
//!
//! Nothing runs per item on the CPU each frame except the light: every item
//! keeps a colour sampled from a light source the caller gives (for example
//! the map's light grid, mixed by time of day), refreshed a slice of the
//! items per frame so a clock moving the light costs little. Items are
//! alpha-tested, write depth and cast no shadows (they are too small to
//! need them; the baked light already darkens them in shade).
//!
//! Nothing is drawn until `build` is called.
//!
//! What changed:
//! - The TypeScript keeps the light source from its constructor and re-lights
//!   in the scene's before-render observer. Here the game calls
//!   [`ScatterSprites::before_render`] once a frame and passes the light
//!   source to it and to [`ScatterSprites::build`]; the clock (`time`) comes
//!   in [`ScatterSprites::prepare`] instead of `performance.now()`.
//! - The Babylon mesh's buffers are kept here and uploaded to the scatter
//!   pipeline ([`super::sprite_materials::SpritePipelines`]). The mesh is
//!   always drawn (no bounding box to cull).

use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use shagger_shared::js::{js_cos, js_max, js_min, js_sin};

use super::sprite_materials::{FrameSheet, SpritePipelines, SpriteSheetTexture};
use crate::babylon::maths::math_vector::Vector3;
use crate::rendering::gpu::Gpu;

/// `ScatterSheet`.
pub type ScatterSheet = FrameSheet;

/// `ScatterItem`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatterItem {
    /// Where the item stands (Babylon axes): the middle of its foot, or its
    /// centre if flat.
    pub position: Vector3,
    /// Frame index in the sheet, row-major.
    pub frame: u32,
    /// World units per art pixel.
    pub units_per_pixel: f64,
    /// Lies on the ground (litter, rubble) instead of standing up (grass,
    /// bottles).
    pub flat: bool,
    /// Flat items: turn on the ground, radians.
    pub angle: Option<f64>,
    /// Mirror the frame.
    pub flip: bool,
}

/// `ScatterLightSource`: light at a point (Babylon axes) as linear RGB;
/// `None` when there is none.
pub type ScatterLightSource<'a> = &'a mut dyn FnMut(Vector3) -> Option<[f64; 3]>;

/// The scatter mesh's vertex data.
#[derive(Debug, Clone, Copy)]
pub struct ScatterBuffers<'a> {
    pub positions: &'a [f32],
    pub uvs: &'a [f32],
    /// x, y: the corner's offset; z: 1 for a flat item.
    pub corners: &'a [f32],
    pub indices: &'a [u32],
    pub lights: &'a [f32],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScatterUniforms {
    view_proj: [[f32; 4]; 4],
    right_exposure: [f32; 4],
    time_wind: [f32; 4],
}

/// The mesh on the GPU.
struct ScatterGpu {
    positions: wgpu::Buffer,
    uvs: wgpu::Buffer,
    corners: wgpu::Buffer,
    lights: wgpu::Buffer,
    indices: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    index_count: u32,
}

/// `ScatterSprites`.
pub struct ScatterSprites {
    pub exposure: f64,
    /// Wind, 0 (calm: a slow small sway) .. 1 (strong swings in gusts).
    pub wind: f64,
    /// Items re-lit per frame.
    pub relight_per_frame: usize,
    /// `None`: items are re-lit all the time, `relight_per_frame` a frame.
    /// A number: a revision of the light (the game changes it when the
    /// light changes); every item is re-lit once after each change, then no
    /// more.
    pub light_revision: Option<u64>,
    /// `setEnabled`.
    pub enabled: bool,
    sheet: ScatterSheet,
    lit_revision: Option<u64>,
    /// Items still to re-light since the light last changed.
    pending: usize,
    items: Vec<ScatterItem>,
    positions: Vec<f32>,
    uvs: Vec<f32>,
    corners: Vec<f32>,
    indices: Vec<u32>,
    lights: Vec<f32>,
    cursor: usize,
    /// Whether the mesh exists (`build` with items).
    built: bool,
    geometry_dirty: bool,
    lights_dirty: bool,
    gpu: Option<ScatterGpu>,
}

impl ScatterSprites {
    /// `new ScatterSprites(scene, sheet, lightAt)`.
    #[must_use]
    pub fn new(sheet: ScatterSheet) -> Self {
        Self {
            exposure: 1.0,
            wind: 0.0,
            relight_per_frame: 600,
            light_revision: None,
            enabled: true,
            sheet,
            lit_revision: None,
            pending: 0,
            items: Vec::new(),
            positions: Vec::new(),
            uvs: Vec::new(),
            corners: Vec::new(),
            indices: Vec::new(),
            lights: Vec::new(),
            cursor: 0,
            built: false,
            geometry_dirty: false,
            lights_dirty: false,
            gpu: None,
        }
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.items.len()
    }

    /// The mesh's buffers, as its f32 and u32 buffers hold them.
    #[must_use]
    pub fn buffers(&self) -> ScatterBuffers<'_> {
        ScatterBuffers {
            positions: &self.positions,
            uvs: &self.uvs,
            corners: &self.corners,
            indices: &self.indices,
            lights: &self.lights,
        }
    }

    /// `build`: replace the items and build the mesh; every item is lit
    /// once now.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn build(&mut self, items: &[ScatterItem], light_at: Option<ScatterLightSource<'_>>) {
        self.built = false;
        self.gpu = None;
        self.items = items.to_vec();
        self.positions.clear();
        self.uvs.clear();
        self.corners.clear();
        self.indices.clear();
        self.lights.clear();
        if self.items.is_empty() {
            return;
        }
        let FrameSheet {
            frame_width,
            frame_height,
            columns,
            rows,
        } = self.sheet;
        let n_items = self.items.len();
        self.positions.reserve(n_items * 12);
        self.uvs.reserve(n_items * 8);
        self.corners.reserve(n_items * 12);
        self.indices.reserve(n_items * 6);
        self.lights = vec![1.0; n_items * 12];
        // Half a texel in from each frame's edge, so neighbours do not bleed
        // in.
        let in_u = 0.5 / (frame_width * columns);
        let in_v = 0.5 / (frame_height * rows);
        for (n, item) in self.items.iter().enumerate() {
            let frame = f64::from(item.frame);
            let column = frame % columns;
            let row = (frame / columns).floor() % rows;
            let u0 = column / columns + in_u;
            let u1 = (column + 1.0) / columns - in_u;
            // Row 0 at the top of the image; textures load with invertY, so v
            // grows upwards.
            let v1 = 1.0 - row / rows - in_v;
            let v0 = 1.0 - (row + 1.0) / rows + in_v;
            let (ua, ub) = if item.flip { (u1, u0) } else { (u0, u1) };
            let w = frame_width * item.units_per_pixel;
            let h = frame_height * item.units_per_pixel;
            let quad = [
                (-w / 2.0, 0.0, ua, v0),
                (w / 2.0, 0.0, ub, v0),
                (w / 2.0, h, ub, v1),
                (-w / 2.0, h, ua, v1),
            ];
            let angle = item.angle.unwrap_or(0.0);
            let cos = js_cos(angle);
            let sin = js_sin(angle);
            for (x, y, u, v) in quad {
                let p = item.position;
                self.positions.extend([p.x as f32, p.y as f32, p.z as f32]);
                self.uvs.extend([u as f32, v as f32]);
                if item.flat {
                    // Centred on its position, turned by its angle.
                    let fx = x;
                    let fy = y - h / 2.0;
                    self.corners
                        .extend([(fx * cos - fy * sin) as f32, (fx * sin + fy * cos) as f32, 1.0]);
                } else {
                    self.corners.extend([x as f32, y as f32, 0.0]);
                }
            }
            let base = (n * 4) as u32;
            self.indices
                .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        self.built = true;
        self.geometry_dirty = true;
        self.cursor = 0;
        self.relight(self.items.len(), light_at);
    }

    /// `relight`: re-light the next `count` items from the light source.
    fn relight(&mut self, count: usize, light_at: Option<ScatterLightSource<'_>>) {
        let Some(light_at) = light_at else {
            return;
        };
        if !self.built || self.items.is_empty() {
            return;
        }
        let n = count.min(self.items.len());
        for _ in 0..n {
            let index = self.cursor;
            self.cursor = (self.cursor + 1) % self.items.len();
            let mut probe = self.items[index].position;
            probe.y += 8.0;
            let Some(sample) = light_at(probe) else {
                continue;
            };
            #[allow(clippy::cast_possible_truncation)]
            let rgb = sample.map(|v| v as f32);
            for k in 0..4 {
                let at = (index * 4 + k) * 3;
                self.lights[at..at + 3].copy_from_slice(&rgb);
            }
        }
        self.lights_dirty = true;
    }

    /// The before-render observer: re-lights a slice of the items. Call once
    /// a frame, before [`Self::prepare`].
    pub fn before_render(&mut self, light_at: Option<ScatterLightSource<'_>>) {
        if !self.built {
            return;
        }
        let Some(revision) = self.light_revision else {
            self.relight(self.relight_per_frame, light_at);
            return;
        };
        if Some(revision) != self.lit_revision {
            self.lit_revision = Some(revision);
            self.pending = self.items.len();
        }
        if self.pending > 0 {
            let n = self.pending.min(self.relight_per_frame);
            self.pending -= n;
            self.relight(n, light_at);
        }
    }

    /// The vertex shader's `cameraRightFlat`: the camera's right axis from
    /// its view matrix (Babylon's, as wgpu takes it), flattened so upright
    /// items stay upright.
    #[must_use]
    pub fn camera_right_flat(view: Mat4) -> Vector3 {
        let mut right = Vector3::new(f64::from(view.x_axis.x), 0.0, f64::from(view.z_axis.x));
        if right.length_squared() < 1e-6 {
            right = Vector3::new(1.0, 0.0, 0.0);
        }
        right.normalize()
    }

    /// Uploads what changed and the frame's uniforms. `time` is the clock in
    /// seconds (`performance.now() / 1000`).
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &SpritePipelines, view_proj: Mat4, view: Mat4, time: f64) {
        if !self.built {
            return;
        }
        let device = &gpu.device;
        if self.gpu.is_none() || self.geometry_dirty {
            let buffer = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
                wgpu::util::DeviceExt::create_buffer_init(
                    device,
                    &wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage,
                    },
                )
            };
            let vertex = wgpu::BufferUsages::VERTEX;
            let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scatter sprites"),
                size: std::mem::size_of::<ScatterUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scatter sprites"),
                layout: &pipelines.scatter_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                }],
            });
            self.gpu = Some(ScatterGpu {
                positions: buffer("scatter positions", bytemuck::cast_slice(&self.positions), vertex),
                uvs: buffer("scatter uvs", bytemuck::cast_slice(&self.uvs), vertex),
                corners: buffer("scatter corners", bytemuck::cast_slice(&self.corners), vertex),
                lights: buffer(
                    "scatter lights",
                    bytemuck::cast_slice(&self.lights),
                    vertex | wgpu::BufferUsages::COPY_DST,
                ),
                indices: buffer(
                    "scatter indices",
                    bytemuck::cast_slice(&self.indices),
                    wgpu::BufferUsages::INDEX,
                ),
                uniforms,
                bind_group,
                index_count: self.indices.len() as u32,
            });
            self.geometry_dirty = false;
            self.lights_dirty = false;
        }
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        if self.lights_dirty {
            gpu.queue
                .write_buffer(&on_gpu.lights, 0, bytemuck::cast_slice(&self.lights));
            self.lights_dirty = false;
        }
        let right = Self::camera_right_flat(view);
        let uniforms = ScatterUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            right_exposure: [right.x as f32, right.y as f32, right.z as f32, self.exposure as f32],
            time_wind: [
                (time % 3600.0) as f32,
                js_max(0.0, js_min(1.0, self.wind)) as f32,
                0.0,
                0.0,
            ],
        };
        gpu.queue
            .write_buffer(&on_gpu.uniforms, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Draws the items (opaque: alpha-tested, writing depth).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &SpritePipelines, sheet: &SpriteSheetTexture) {
        let Some(on_gpu) = self.gpu.as_ref().filter(|_| self.enabled && self.built) else {
            return;
        };
        pass.set_pipeline(&pipelines.scatter);
        pass.set_bind_group(0, &on_gpu.bind_group, &[]);
        pass.set_bind_group(1, &sheet.bind_group, &[]);
        pass.set_vertex_buffer(0, on_gpu.positions.slice(..));
        pass.set_vertex_buffer(1, on_gpu.uvs.slice(..));
        pass.set_vertex_buffer(2, on_gpu.corners.slice(..));
        pass.set_vertex_buffer(3, on_gpu.lights.slice(..));
        pass.set_index_buffer(on_gpu.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..on_gpu.index_count, 0, 0..1);
    }
}
