//! SHAG `src/engine/rendering/GroundLight.ts`: light on the ground for a
//! board of square cells (a tactics grid): soft glowing shapes drawn by one
//! shader over the board, plus see-through columns of light rising from
//! chosen cells. Additive, unlit, no depth write, so it reads as light
//! spilling onto the street.
//!
//! - **Area** (`set_cell` area): the cells' values are kept in a small
//!   texture (one texel a cell) sampled with linear filtering, so a set of
//!   cells becomes one rounded pool with a bright rim along its border.
//! - **Danger**: a pulsing fill with moving hatching.
//! - **Path**: a glowing dot in each cell's middle.
//! - **Grid** (open): faint cell lines, strongest inside the area.
//! - **Rings** (`set_ring`): up to four circles with a smooth rim and a
//!   soft inner glow; style 1 pulses, style 2 has turning dashes.
//! - **Columns** (`set_columns`): a box of light per cell, fading upwards.
//! - `pixel` > 0 snaps the drawing to blocks of that many world units and
//!   steps the glow into dithered bands, to sit with pixel art.
//!
//! Generic (no game names); nothing is drawn until a game makes one.
//!
//! What changed:
//! - The board and column meshes are kept as arrays (`board_positions`,
//!   [`GroundColumnMesh`]); [`GroundLight::prepare`] uploads them, the
//!   field texture when `update` found it changed, and the uniforms;
//!   [`GroundLight::draw`] draws the board, then the columns.
//! - The rings, which Babylon's material holds by reference, are read when
//!   the uniforms are written, as Babylon reads them when it binds.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use shagger_shared::js::{js_max, js_min, js_round, to_uint8};

use super::effect_mesh::{
    EFFECT_COMMON_WGSL, EffectBlend, EffectMesh, EffectPipeline, EffectPipelineDesc, EffectTexture, EffectUniforms,
    RawRgbaTexture,
};
use super::gpu::Gpu;
use crate::core::color::Rgb;

/// The shaders, in WGSL.
pub const GROUND_LIGHT_WGSL: &str = include_str!("ground_light.wgsl");

/// `areaColor`, `dangerColor`, `pathColor`.
pub const AREA_COLOR: Rgb = [0.55, 0.8, 1.1];
pub const DANGER_COLOR: Rgb = [1.3, 0.55, 0.12];
pub const PATH_COLOR: Rgb = [1.5, 0.95, 0.35];

/// `GroundLightCell`: a cell's centre at feet height (Babylon, Y up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundLightCell {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// `GroundLightBoard`.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundLightBoard {
    pub cells: Vec<GroundLightCell>,
    pub cols: u32,
    pub rows: u32,
    /// Cell size, world units.
    pub size: f64,
    /// World x, z of cell (0, 0)'s outer corner.
    pub origin_x: f64,
    pub origin_z: f64,
}

/// `GroundColumn`: where a column rises, and its linear RGB (0..1,
/// brighter than 1 glows more).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundColumn {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub r: f64,
    pub g: f64,
    pub b: f64,
}

/// The columns' vertex data, as `setColumns` builds it (f32, as the mesh
/// stores it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GroundColumnMesh {
    pub positions: Vec<f32>,
    pub uvs: Vec<f32>,
    pub colors: Vec<f32>,
    pub indices: Vec<u32>,
}

/// The uniforms `update` last set (`params` of the board and of the
/// columns); `None` before the first `update`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GroundLightUniforms {
    pub params: Option<[f64; 4]>,
    pub column_params: Option<[f64; 3]>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GroundGpuUniforms {
    view_proj: [[f32; 4]; 4],
    board: [f32; 4],
    params: [f32; 4],
    area_color: [f32; 4],
    danger_color: [f32; 4],
    path_color: [f32; 4],
    rings: [[f32; 4]; 4],
    ring_colors: [[f32; 4]; 4],
    column_params: [f32; 4],
}

struct GroundGpu {
    board: EffectMesh,
    field: RawRgbaTexture,
    textures: wgpu::BindGroup,
    uniforms: EffectUniforms,
    columns: Option<EffectMesh>,
}

/// `GroundLight`.
pub struct GroundLight {
    /// The mesh's and material's name.
    pub name: String,
    board: GroundLightBoard,
    board_positions: Vec<f32>,
    board_indices: Vec<u32>,
    data: Vec<u8>,
    rings: [[f64; 4]; 4],
    ring_colors: [[f64; 4]; 4],
    dirty: bool,
    uploads: u32,
    upload_pending: bool,
    time: f64,
    /// World units per pixel block (0 = smooth).
    pub pixel: f64,
    /// 0..1, fades everything.
    pub opacity: f64,
    /// Column height, world units.
    pub column_height: f64,
    mesh_enabled: bool,
    columns: Option<GroundColumnMesh>,
    columns_enabled: bool,
    columns_changed: bool,
    uniforms: GroundLightUniforms,
    gpu: Option<GroundGpu>,
}

impl GroundLight {
    /// `new GroundLight(name, scene, board)`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(name: &str, board: GroundLightBoard) -> Self {
        let half = board.size / 2.0;
        let mut positions = Vec::with_capacity(board.cells.len() * 12);
        let mut indices = Vec::with_capacity(board.cells.len() * 6);
        for (i, c) in board.cells.iter().enumerate() {
            let y = c.y + 1.5;
            positions.extend(
                [
                    c.x - half,
                    y,
                    c.z - half,
                    c.x + half,
                    y,
                    c.z - half,
                    c.x + half,
                    y,
                    c.z + half,
                    c.x - half,
                    y,
                    c.z + half,
                ]
                .map(|v| v as f32),
            );
            let v = (i * 4) as u32;
            indices.extend_from_slice(&[v, v + 2, v + 1, v, v + 3, v + 2]);
        }
        let data = vec![0; board.cols as usize * board.rows as usize * 4];
        Self {
            name: name.to_owned(),
            board,
            board_positions: positions,
            board_indices: indices,
            data,
            rings: [[0.0; 4]; 4],
            ring_colors: [[0.0; 4]; 4],
            dirty: false,
            uploads: 0,
            upload_pending: false,
            time: 0.0,
            pixel: 0.0,
            opacity: 1.0,
            column_height: 72.0,
            mesh_enabled: true,
            columns: None,
            columns_enabled: false,
            columns_changed: false,
            uniforms: GroundLightUniforms::default(),
            gpu: None,
        }
    }

    /// The board's positions: one quad per cell at its own height, edge
    /// to edge.
    #[must_use]
    pub fn board_positions(&self) -> &[f32] {
        &self.board_positions
    }

    #[must_use]
    pub fn board_indices(&self) -> &[u32] {
        &self.board_indices
    }

    /// The field's bytes: per cell area, danger, open, path.
    #[must_use]
    pub fn field(&self) -> &[u8] {
        &self.data
    }

    /// How many times `update` uploaded the field.
    #[must_use]
    pub fn field_uploads(&self) -> u32 {
        self.uploads
    }

    /// The rings (xyz centre, w radius) and their colours (rgb, w style).
    #[must_use]
    pub fn rings(&self) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
        (self.rings, self.ring_colors)
    }

    #[must_use]
    pub fn uniforms(&self) -> &GroundLightUniforms {
        &self.uniforms
    }

    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The board mesh's `isEnabled()`.
    #[must_use]
    pub fn mesh_enabled(&self) -> bool {
        self.mesh_enabled
    }

    /// The columns mesh's `isEnabled()`.
    #[must_use]
    pub fn columns_enabled(&self) -> bool {
        self.columns_enabled
    }

    /// The columns' vertex data as last built.
    #[must_use]
    pub fn columns(&self) -> Option<&GroundColumnMesh> {
        self.columns.as_ref()
    }

    /// `setCell`: one cell open (grid lines), in the area, danger, on the
    /// path (each 0..1).
    pub fn set_cell(&mut self, index: i64, open: f64, area: f64, danger: f64, path: f64) {
        let o = index * 4;
        if o < 0 || o as usize >= self.data.len() {
            return;
        }
        let o = o as usize;
        let v = [area, danger, open, path].map(|x| js_round(js_max(0.0, js_min(1.0, x)) * 255.0));
        #[allow(clippy::float_cmp)]
        if v.iter().enumerate().all(|(i, &x)| f64::from(self.data[o + i]) == x) {
            return;
        }
        for (i, x) in v.into_iter().enumerate() {
            self.data[o + i] = to_uint8(x);
        }
        self.dirty = true;
    }

    /// `setRing`: ring `slot` (0..3) at a point, radius in world units (0
    /// hides it), colour, style 0 still, 1 pulse, 2 dashes. SHAG's
    /// defaults: radius 0, colour white, style 0.
    pub fn set_ring(&mut self, slot: usize, at: Option<[f64; 3]>, radius: f64, color: Rgb, style: f64) {
        let Some(ring) = self.rings.get_mut(slot) else {
            return;
        };
        // `!at || radius <= 0` hides it: a NaN radius does not
        *ring = match at {
            Some(at) if radius > 0.0 || radius.is_nan() => [at[0], at[1], at[2], radius],
            _ => [0.0; 4],
        };
        self.ring_colors[slot] = [color[0], color[1], color[2], style];
    }

    /// `setColumns`: columns of light rising from cells (replaces the last
    /// set).
    #[allow(clippy::cast_possible_truncation)]
    pub fn set_columns(&mut self, list: &[GroundColumn]) {
        if list.is_empty() {
            self.columns_enabled = false;
            return;
        }
        let half = self.board.size / 2.0 - 2.0;
        let h = self.column_height;
        let mut mesh = GroundColumnMesh::default();
        for c in list {
            let corners = [
                [c.x - half, c.z - half],
                [c.x + half, c.z - half],
                [c.x + half, c.z + half],
                [c.x - half, c.z + half],
            ];
            for s in 0..4 {
                let [ax, az] = corners[s];
                let [bx, bz] = corners[(s + 1) % 4];
                let v = (mesh.positions.len() / 3) as u32;
                mesh.positions
                    .extend([ax, c.y, az, bx, c.y, bz, bx, c.y + h, bz, ax, c.y + h, az].map(|x| x as f32));
                mesh.uvs.extend_from_slice(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
                for _ in 0..4 {
                    mesh.colors.extend([c.r, c.g, c.b, 1.0].map(|x| x as f32));
                }
                mesh.indices.extend_from_slice(&[v, v + 1, v + 2, v, v + 2, v + 3]);
            }
        }
        self.columns = Some(mesh);
        self.columns_changed = true;
        self.columns_enabled = true;
    }

    /// `update(dt)`: advances the animation and marks what changed for
    /// upload.
    pub fn update(&mut self, dt: f64) {
        self.time += dt;
        if self.dirty {
            self.dirty = false;
            self.uploads += 1;
            self.upload_pending = true;
        }
        let pixel = js_max(0.0, self.pixel);
        self.uniforms.params = Some([self.board.size, self.time, pixel, self.opacity]);
        self.uniforms.column_params = Some([self.time, pixel, self.opacity]);
        self.mesh_enabled = self.opacity > 0.001;
    }

    /// Uploads the board (once), the field and columns when changed, and
    /// the uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare(&mut self, gpu: &Gpu, pipelines: &GroundLightPipelines, view_proj: Mat4) {
        if self.gpu.is_none() {
            let field = RawRgbaTexture::new(
                gpu,
                "ground light field",
                self.board.cols.max(1),
                self.board.rows.max(1),
                &self.padded_field(),
                true,
            );
            let textures = pipelines
                .board
                .texture_bind_group(gpu, &[(&field.view, &field.sampler)]);
            self.gpu = Some(GroundGpu {
                board: EffectMesh::new(gpu, "ground light", &[&self.board_positions], &self.board_indices),
                field,
                textures,
                uniforms: EffectUniforms::new(gpu, &pipelines.board, std::mem::size_of::<GroundGpuUniforms>()),
                columns: None,
            });
            self.upload_pending = false;
            self.columns_changed = true;
        }
        let padded = self.upload_pending.then(|| self.padded_field());
        let Some(on_gpu) = &mut self.gpu else {
            return;
        };
        if let Some(bytes) = padded {
            on_gpu.field.update(gpu, &bytes);
            self.upload_pending = false;
        }
        if self.columns_changed {
            self.columns_changed = false;
            on_gpu.columns = self.columns.as_ref().map(|c| {
                EffectMesh::new(
                    gpu,
                    "ground light columns",
                    &[&c.positions, &c.uvs, &c.colors],
                    &c.indices,
                )
            });
        }
        let f = |v: f64| v as f32;
        let rgb = |c: Rgb| [f(c[0]), f(c[1]), f(c[2]), 0.0];
        let params = self.uniforms.params.unwrap_or([0.0; 4]).map(f);
        let cp = self.uniforms.column_params.unwrap_or([0.0; 3]);
        let b = &self.board;
        let uniforms = GroundGpuUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            board: [f(b.origin_x), f(b.origin_z), b.cols as f32, b.rows as f32],
            params,
            area_color: rgb(AREA_COLOR),
            danger_color: rgb(DANGER_COLOR),
            path_color: rgb(PATH_COLOR),
            rings: self.rings.map(|r| r.map(f)),
            ring_colors: self.ring_colors.map(|r| r.map(f)),
            column_params: [f(cp[0]), f(cp[1]), f(cp[2]), 0.0],
        };
        on_gpu.uniforms.write(gpu, bytemuck::bytes_of(&uniforms));
    }

    fn padded_field(&self) -> Vec<u8> {
        if self.data.is_empty() {
            vec![0; 4]
        } else {
            self.data.clone()
        }
    }

    /// Draws the board, then the columns (added, after the opaque world).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &GroundLightPipelines) {
        let Some(on_gpu) = &self.gpu else {
            return;
        };
        if self.mesh_enabled {
            on_gpu
                .board
                .draw(pass, &pipelines.board, &on_gpu.uniforms, Some(&on_gpu.textures));
        }
        if self.columns_enabled
            && let Some(columns) = &on_gpu.columns
        {
            columns.draw(pass, &pipelines.columns, &on_gpu.uniforms, None);
        }
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.gpu = None;
    }
}

/// The board's and the columns' `ShaderMaterial`s: `ALPHA_ADD`, two-sided,
/// no depth write; the board with `zOffset` -2.
#[derive(Debug)]
pub struct GroundLightPipelines {
    board: EffectPipeline,
    columns: EffectPipeline,
}

impl GroundLightPipelines {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        use wgpu::VertexFormat::{Float32x2, Float32x3, Float32x4};
        let wgsl = format!("{EFFECT_COMMON_WGSL}{GROUND_LIGHT_WGSL}");
        let board = EffectPipeline::new(
            gpu,
            &EffectPipelineDesc {
                label: "ground light",
                wgsl: &wgsl,
                vertex_entry: "vs_board",
                fragment_entry: "fs_board",
                attributes: &[Float32x3],
                blend: EffectBlend::Add,
                depth_write: false,
                cull: false,
                textures: &[EffectTexture::D2],
                depth_bias: -2.0,
                color_format,
            },
        );
        let columns = EffectPipeline::new(
            gpu,
            &EffectPipelineDesc {
                label: "ground light columns",
                wgsl: &wgsl,
                vertex_entry: "vs_column",
                fragment_entry: "fs_column",
                attributes: &[Float32x3, Float32x2, Float32x4],
                blend: EffectBlend::Add,
                depth_write: false,
                cull: false,
                textures: &[],
                depth_bias: 0.0,
                color_format,
            },
        );
        Self { board, columns }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::camera::Camera;
    use crate::rendering::effect_mesh::{test_depth, validate_wgsl};
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};

    fn board() -> GroundLightBoard {
        let mut cells = Vec::new();
        for r in 0..4 {
            for c in 0..4 {
                cells.push(GroundLightCell {
                    x: f64::from(c) * 32.0 + 16.0 - 64.0,
                    y: 0.0,
                    z: f64::from(r) * 32.0 + 16.0 - 64.0,
                });
            }
        }
        GroundLightBoard {
            cells,
            cols: 4,
            rows: 4,
            size: 32.0,
            origin_x: -64.0,
            origin_z: -64.0,
        }
    }

    #[test]
    fn the_shaders_validate() {
        validate_wgsl(&format!("{EFFECT_COMMON_WGSL}{GROUND_LIGHT_WGSL}"));
    }

    #[test]
    fn cells_mark_the_field_dirty_once() {
        let mut light = GroundLight::new("board", board());
        light.set_cell(1, 1.0, 0.5, 2.0, -1.0);
        assert_eq!(&light.field()[4..8], &[128, 255, 255, 0]);
        light.set_cell(16, 1.0, 1.0, 1.0, 1.0);
        light.update(0.5);
        light.set_cell(1, 1.0, 0.5, 2.0, -1.0);
        light.update(0.5);
        assert_eq!(light.field_uploads(), 1);
        assert_eq!(light.uniforms().params, Some([32.0, 1.0, 0.0, 1.0]));
    }

    #[test]
    fn the_board_glows() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (64, 64);
        let pipelines = GroundLightPipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mut light = GroundLight::new("board", board());
        for i in 0..16 {
            light.set_cell(i, 1.0, if i % 3 == 0 { 1.0 } else { 0.0 }, 0.0, 1.0);
        }
        light.set_ring(0, Some([0.0, 0.0, 0.0]), 30.0, [1.0, 1.0, 1.0], 1.0);
        light.set_columns(&[GroundColumn {
            x: 16.0,
            y: 0.0,
            z: 16.0,
            r: 1.0,
            g: 0.5,
            b: 0.2,
        }]);
        light.update(0.1);
        let camera = Camera {
            position: glam::Vec3::new(0.0, 150.0, -150.0),
            pitch: 45.0_f32.to_radians(),
            ..Camera::default()
        };
        light.prepare(&gpu, &pipelines, camera.view_projection(1.0));
        let out = output_texture(&gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = test_depth(&gpu, w, h);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            light.draw(&mut pass, &pipelines);
        }
        let rgba = read_back(&gpu, encoder, &out, w, h);
        let lit = rgba.chunks(4).filter(|p| p[0] > 20 || p[2] > 20).count();
        assert!(lit > 50, "{lit} pixels of light");
    }
}
