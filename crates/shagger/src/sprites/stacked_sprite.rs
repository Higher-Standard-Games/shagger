//! SHAG `src/engine/sprites/StackedSprite.ts`: a sprite stack, a
//! solid-looking pixel object (a car, a crate, a lamp post) drawn as a pile
//! of flat, horizontal pixel slices, the way "sprite stacking" games draw
//! theirs. Slice 0 is the object's bottom; each slice above it is one layer
//! higher. Seen from an isometric camera the pile reads as one chunky
//! voxel-like object that turns smoothly to any angle.
//!
//! The slices are real horizontal quads in the 3D world, so the stack sorts
//! with the map by depth and can pitch and roll (a car dipping when it
//! brakes). All slices are one mesh and one draw.
//!
//! Gaps: from a camera tilted `beta` from straight down, the gap between two
//! layers shows as a see-through line once a layer is taller than its pixels
//! are long on screen. Each slice is therefore drawn `fill` times, evenly
//! spaced through its layer; [`fill_for`] gives the count for a beta.
//!
//! Light: like `LitSprite`, the stack samples the light grid at its middle
//! each `update` and shades itself with the ambient plus the directional
//! light (half-Lambert against straight up). Lower layers are darkened a
//! little (`baseShade`). An optional planar shadow lays one slice's
//! silhouette on the ground along the sun.
//!
//! What changed:
//! - The stack keeps its state (the root's position, rotation and scaling,
//!   the light, the shadow); [`StackedSprite::instance`],
//!   [`StackedSprite::paint_instance`] and [`StackedSprite::shadow_instance`]
//!   hand it to the GPU in place of the Babylon meshes. The light grid and
//!   `LitSprite.keepHue` come in a [`SpriteLightContext`].
//! - The sheet's textures are the game's: [`stack_texture`] uploads one
//!   (`stackTexture`), [`StackMesh`] holds the slices
//!   ([`stack_geometry`]) on the GPU and [`StackPipelines`] draws them as
//!   `sliceMaterial` (`cutoutMaterial`) shows them, with
//!   [`StackDraw`] holding a frame's instances. The planar shadow draws
//!   with the sprite shadow pipeline (`SpriteDrawList::shadows`) over the
//!   slices' sheet ([`stack_texture`] or the shadow's own).
//! - `paint` says whether there is a paint layer; its texture is the game's.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use shagger_shared::js::{js_cos, js_max, js_min, js_round, js_sin, js_tan};
use wgpu::util::DeviceExt;

use super::lit_sprite::{SpriteLightContext, fit_sprite_light, grid_light_direction};
use super::sprite_materials::{SpritePipelines, SpriteShadowInstance, SpriteSheetTexture};
use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose, transform_coordinates};
use crate::rendering::gpu::Gpu;
use crate::rendering::world_renderer::{DEPTH_FORMAT, Rgba8Image};

pub use shagger_shared::sprites::voxel_grid::StackPart as StackAtlasPart;

/// `StackSheet.atlas`: trimmed slice pieces packed on an atlas
/// (`bake_stack`), for big, sparse objects.
#[derive(Debug, Clone, PartialEq)]
pub struct StackAtlas {
    pub width: f64,
    pub height: f64,
    pub parts: Vec<StackAtlasPart>,
}

/// `StackSheet`: slices laid out on one sheet, a grid of equal cells, slice
/// 0 (the bottom) first, row by row; or parts on an atlas.
#[derive(Debug, Clone, PartialEq)]
pub struct StackSheet {
    /// Slice size in art pixels: width runs along the object's forward axis
    /// (local +X), height across it (local Z).
    pub slice_width: f64,
    pub slice_height: f64,
    pub columns: f64,
    /// Number of slices.
    pub count: f64,
    /// Parts on an atlas, each drawn as its own quad (`columns` is then
    /// unused); `None` for the plain grid of equal cells.
    pub atlas: Option<StackAtlas>,
}

/// `StackedSpriteOptions.shadow`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StackShadow {
    pub slice: f64,
    pub opacity: f64,
}

/// `StackedSpriteOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StackedSpriteOptions {
    /// World units per art pixel across a slice.
    pub units_per_pixel: f64,
    /// World units between two slices; `units_per_pixel` (cube voxels) when
    /// left out.
    pub layer_height: Option<f64>,
    /// Copies of each slice through its layer, against gaps (see
    /// [`fill_for`]); 3 when left out.
    pub fill: Option<f64>,
    /// Brightness of the bottom layer against the top one (1 = no
    /// darkening); 0.72 when left out.
    pub base_shade: Option<f64>,
    /// Linear light per light grid byte step (1/255 for q3map2 grids).
    pub grid_scale: Option<f64>,
    pub exposure: Option<f64>,
    /// Share of the directional light that reaches surfaces facing away
    /// from it.
    pub wrap: Option<f64>,
    /// Light without a grid.
    pub fallback: Option<[f64; 3]>,
    /// A planar sun shadow made from one slice's silhouette; off when left
    /// out (and ignored for a sheet with an atlas).
    pub shadow: Option<StackShadow>,
    /// A paint layer: a second sheet in the same layout holding only the
    /// painted pixels, in grey, multiplied by `paint_color`.
    pub paint: bool,
    /// Height above the root where the light grid is sampled; half the
    /// stack's height when left out.
    pub light_height: Option<f64>,
}

/// `fillFor`: copies per slice that keep a stack solid when seen `beta`
/// radians from straight down.
#[must_use]
pub fn fill_for(beta: f64, layer_height: f64, units_per_pixel: f64) -> f64 {
    js_max(
        1.0,
        ((layer_height * js_tan(js_min(beta, 1.45))) / units_per_pixel).ceil() + 1.0,
    )
}

/// `StackGeometry`: a stack's slices as plain arrays: local x forward, y up
/// (slice height), z to the left; footprint centred.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StackGeometry {
    pub positions: Vec<f64>,
    pub normals: Vec<f64>,
    pub uvs: Vec<f64>,
    pub colors: Vec<f64>,
    pub indices: Vec<u32>,
}

/// `stackGeometry`: the quads of a stack sheet, each slice (or each atlas
/// part) `fill` times through its layer, its vertex colour darkened towards
/// the bottom (`base_shade`). Shared by `StackedSprite` and `StackBatch`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn stack_geometry(sheet: &StackSheet, upp: f64, layer: f64, fill: f64, base_shade: f64) -> StackGeometry {
    let length = sheet.slice_width * upp;
    let width = sheet.slice_height * upp;
    let height = sheet.count * layer;
    let rows = (sheet.count / sheet.columns).ceil();
    let du = 1.0 / sheet.columns;
    let dv = 1.0 / rows;
    let hl = length / 2.0;
    let hw = width / 2.0;
    let mut g = StackGeometry::default();
    let quad = |g: &mut StackGeometry, y: f64, corners: [f64; 4], uv: [f64; 4]| {
        let shade = base_shade + (1.0 - base_shade) * (y / js_max(1e-6, height - layer));
        let base = (g.positions.len() / 3) as u32;
        let [x0, x1, z_top, z_bottom] = corners;
        g.positions
            .extend([x0, y, z_top, x1, y, z_top, x1, y, z_bottom, x0, y, z_bottom]);
        let [u0, v0, u1, v1] = uv;
        g.uvs.extend([u0, v0, u1, v0, u1, v1, u0, v1]);
        for _ in 0..4 {
            g.normals.extend([0.0, 1.0, 0.0]);
            g.colors.extend([shade, shade, shade, 1.0]);
        }
        g.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    if let Some(atlas) = &sheet.atlas {
        let sw = sheet.slice_width / 2.0;
        let sh = sheet.slice_height / 2.0;
        for p in &atlas.parts {
            let slice = p.slice as f64;
            if slice < 0.0 || slice >= sheet.count {
                continue;
            }
            let (sx, sy, w, h, ax, ay) = (
                p.sx as f64,
                p.sy as f64,
                p.w as f64,
                p.h as f64,
                p.ax as f64,
                p.ay as f64,
            );
            let x0 = (sx - sw) * upp;
            let x1 = (sx + w - sw) * upp;
            let z_top = (sh - sy) * upp;
            let z_bottom = (sh - sy - h) * upp;
            let u0 = ax / atlas.width;
            let u1 = (ax + w) / atlas.width;
            let v0 = ay / atlas.height;
            let v1 = (ay + h) / atlas.height;
            let mut c = 0.0;
            while c < fill {
                let y = (slice + c / fill) * layer;
                quad(&mut g, y, [x0, x1, z_top, z_bottom], [u0, v0, u1, v1]);
                c += 1.0;
            }
        }
    }
    let slices = if sheet.atlas.is_some() { 0.0 } else { sheet.count };
    let mut s = 0.0;
    while s < slices {
        let u0 = (s % sheet.columns) * du;
        let v0 = (s / sheet.columns).floor() * dv;
        let mut c = 0.0;
        while c < fill {
            let y = (s + c / fill) * layer;
            // Sheet pixel (px, py) lands at local (x, z) = (px - w/2, h/2 -
            // py) * upp: the slice's top edge is local +Z.
            quad(&mut g, y, [-hl, hl, hw, -hw], [u0, v0, u0 + du, v0 + dv]);
            c += 1.0;
        }
        s += 1.0;
    }
    g
}

/// The planar shadow's state (`shadowMesh`, `shadowMaterial`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct ShadowQuad {
    /// The slice's cell: u0, v0, u0 + du, v0 + dv.
    uv: [f64; 4],
    enabled: bool,
    /// Local to the root.
    position: Vector3,
    alpha: f64,
}

/// `StackedSprite`.
#[derive(Debug, Clone)]
pub struct StackedSprite {
    pub sheet: StackSheet,
    /// The slices, as the mesh holds them (see [`StackMesh::new`]).
    pub geometry: StackGeometry,
    /// Length (local X), width (local Z) and height of the stack, world
    /// units.
    pub length: f64,
    pub width: f64,
    pub height: f64,
    /// The sampled light, before exposure.
    pub light: [f64; 3],
    pub exposure: f64,
    pub wrap: f64,
    /// Direction sunlight travels (Babylon axes, pointing down); the shadow
    /// needs it.
    pub shadow_direction: Option<Vector3>,
    pub shadow_opacity: f64,
    /// The paint layer's colour.
    pub paint_color: [f64; 3],
    /// `root.position`: the middle of the stack's footprint on the ground.
    pub position: Vector3,
    /// `root.rotation`: y is the heading; x and z pitch and roll it.
    pub rotation: Vector3,
    /// `root.scaling`.
    pub scaling: Vector3,
    /// `root.isEnabled()`.
    pub enabled: bool,
    /// `material.emissiveColor`: the light the slices are shown in.
    emissive: [f64; 3],
    /// `paintMaterial.emissiveColor`, when there is a paint layer.
    paint_emissive: Option<[f64; 3]>,
    grid_scale: f64,
    light_height: Option<f64>,
    fallback: [f64; 3],
    shadow: Option<ShadowQuad>,
}

impl StackedSprite {
    /// `new StackedSprite(name, sheet, scene, options)`.
    #[must_use]
    pub fn new(sheet: StackSheet, options: &StackedSpriteOptions) -> Self {
        let upp = options.units_per_pixel;
        let layer = options.layer_height.unwrap_or(upp);
        let fill = js_max(1.0, js_round(options.fill.unwrap_or(3.0)));
        let base_shade = options.base_shade.unwrap_or(0.72);
        let geometry = stack_geometry(&sheet, upp, layer, fill, base_shade);
        // An atlas sheet has no whole slice to cast (bake its shadow into
        // the map instead).
        let shadow = options.shadow.filter(|_| sheet.atlas.is_none()).map(|shadow| {
            let rows = (sheet.count / sheet.columns).ceil();
            let du = 1.0 / sheet.columns;
            let dv = 1.0 / rows;
            let s = js_min(sheet.count - 1.0, js_max(0.0, shadow.slice));
            let u0 = (s % sheet.columns) * du;
            let v0 = (s / sheet.columns).floor() * dv;
            ShadowQuad {
                uv: [u0, v0, u0 + du, v0 + dv],
                enabled: true,
                position: Vector3::zero(),
                alpha: 1.0,
            }
        });
        Self {
            length: sheet.slice_width * upp,
            width: sheet.slice_height * upp,
            height: sheet.count * layer,
            sheet,
            geometry,
            light: [1.0; 3],
            exposure: options.exposure.unwrap_or(1.0),
            wrap: options.wrap.unwrap_or(0.5),
            shadow_direction: None,
            shadow_opacity: options.shadow.map_or(0.0, |s| s.opacity),
            paint_color: [1.0; 3],
            position: Vector3::zero(),
            rotation: Vector3::zero(),
            scaling: Vector3::new(1.0, 1.0, 1.0),
            enabled: true,
            emissive: [1.0; 3],
            paint_emissive: options.paint.then_some([1.0; 3]),
            grid_scale: options.grid_scale.unwrap_or(1.0 / 255.0),
            light_height: options.light_height,
            fallback: options.fallback.unwrap_or([1.0; 3]),
            shadow,
        }
    }

    /// `heading`: radians about the vertical axis; 0 points the stack's
    /// front (sheet right) along +X.
    #[must_use]
    pub const fn heading(&self) -> f64 {
        self.rotation.y
    }

    pub const fn set_heading(&mut self, value: f64) {
        self.rotation.y = value;
    }

    /// `setEnabled`.
    pub const fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    /// The light the slices are shown in (`material.emissiveColor`).
    #[must_use]
    pub const fn emissive(&self) -> [f64; 3] {
        self.emissive
    }

    /// The paint layer's light (`paintMaterial.emissiveColor`), when there
    /// is one.
    #[must_use]
    pub const fn paint_emissive(&self) -> Option<[f64; 3]> {
        self.paint_emissive
    }

    /// The shadow quad: whether it is enabled, its position in the root's
    /// frame and its opacity (`shadowMaterial.alpha`); `None` without a
    /// shadow.
    #[must_use]
    pub fn shadow_state(&self) -> Option<(bool, Vector3, f64)> {
        self.shadow.map(|s| (s.enabled, s.position, s.alpha))
    }

    /// `update`: re-light from the light grid and place the shadow. Call
    /// once a frame, after moving.
    pub fn update(&mut self, ctx: &SpriteLightContext<'_>) {
        let mut probe = self.position;
        probe.y += self.light_height.unwrap_or(self.height * 0.5);
        let grid = (ctx.grid)(probe);
        let mut sun = 1.0;
        if let Some(grid) = grid {
            let to_light = grid_light_direction(grid.direction);
            let up = js_max(0.0, Vector3::dot(to_light, Vector3::new(0.0, 1.0, 0.0)));
            let direct = self.wrap + (1.0 - self.wrap) * up;
            let s = self.grid_scale;
            self.light = [
                grid.ambient[0] * s + grid.directional[0] * s * direct,
                grid.ambient[1] * s + grid.directional[1] * s * direct,
                grid.ambient[2] * s + grid.directional[2] * s * direct,
            ];
            sun = js_min(
                1.0,
                ((grid.directional[0] + grid.directional[1] + grid.directional[2]) * s) / 3.0 / 0.6,
            );
        } else {
            self.light = self.fallback;
        }
        let e = self.exposure;
        self.emissive = fit_sprite_light(ctx.keep_hue, self.light[0] * e, self.light[1] * e, self.light[2] * e);
        if let Some(paint) = &mut self.paint_emissive {
            *paint = [
                self.emissive[0] * self.paint_color[0],
                self.emissive[1] * self.paint_color[1],
                self.emissive[2] * self.paint_color[2],
            ];
        }
        let (height, heading, opacity, direction) =
            (self.height, self.rotation.y, self.shadow_opacity, self.shadow_direction);
        if let Some(shadow) = &mut self.shadow {
            let d = direction.filter(|d| opacity > 0.0 && d.y < -0.05);
            shadow.enabled = d.is_some();
            if let Some(d) = d {
                // Offset in world space along the sun, then back into the
                // root's turned frame.
                let reach = (height * 0.45) / js_max(0.35, -d.y);
                let wx = d.x * reach;
                let wz = d.z * reach;
                let cos = js_cos(heading);
                let sin = js_sin(heading);
                shadow.position = Vector3::new(wx * cos - wz * sin, 0.6, wx * sin + wz * cos);
                shadow.alpha = opacity * sun;
            }
        }
    }

    /// The root's world matrix, as Babylon composes a transform node's from
    /// its scaling, rotation (yaw y, pitch x, roll z) and position.
    #[must_use]
    pub fn world_matrix(&self) -> Matrix {
        compose(
            self.scaling,
            Quaternion::rotation_yaw_pitch_roll(self.rotation.y, self.rotation.x, self.rotation.z),
            self.position,
        )
    }

    /// The slices for [`StackPipelines`]; `None` when disabled.
    #[must_use]
    pub fn instance(&self) -> Option<StackInstance> {
        self.enabled
            .then(|| stack_instance(&self.world_matrix(), self.emissive, true, [1.0; 4]))
    }

    /// The paint layer for [`StackPipelines`] (drawn with the paint sheet);
    /// `None` without one or when disabled.
    #[must_use]
    pub fn paint_instance(&self) -> Option<StackInstance> {
        let paint = self.paint_emissive.filter(|_| self.enabled)?;
        Some(stack_instance(&self.world_matrix(), paint, true, [1.0; 4]))
    }

    /// The planar shadow for the sprite shadow pipeline; `None` when it
    /// does not draw.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn shadow_instance(&self) -> Option<SpriteShadowInstance> {
        let shadow = self.shadow.filter(|s| s.enabled && self.enabled)?;
        let world = self.world_matrix();
        let (hl, hw) = (self.length / 2.0, self.width / 2.0);
        let corner = |x: f64, z: f64| {
            let p = shadow.position;
            let w = transform_coordinates(Vector3::new(p.x + x, p.y, p.z + z), &world);
            [w.x as f32, w.y as f32, w.z as f32]
        };
        let [a, b, c, d] = [corner(-hl, hw), corner(hl, hw), corner(hl, -hw), corner(-hl, -hw)];
        let [u0, v0, u1, v1] = shadow.uv;
        // The sprite shader reads v from the bottom (invertY); stack sheets
        // are made with invertY off, v from the top.
        Some([
            [a[0], a[1], a[2], shadow.alpha as f32],
            [b[0], b[1], b[2], 0.0],
            [c[0], c[1], c[2], 0.0],
            [d[0], d[1], d[2], 0.0],
            [u0 as f32, (1.0 - v0) as f32, u1 as f32, (1.0 - v1) as f32],
        ])
    }
}

/// One copy of a stack mesh as [`StackPipelines`] draws it: six vec4s. The
/// world matrix's four rows as Babylon stores them, the material's
/// emissive colour (rgb; w is 1 when the mesh's vertex colours shade it),
/// and the instance colour (Babylon's thin-instance `color`, white for a
/// mesh without).
pub type StackInstance = [[f32; 4]; 6];

/// Packs a [`StackInstance`].
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn stack_instance(world: &Matrix, emissive: [f64; 3], vertex_colors: bool, color: [f64; 4]) -> StackInstance {
    [
        [world[0], world[1], world[2], world[3]],
        [world[4], world[5], world[6], world[7]],
        [world[8], world[9], world[10], world[11]],
        [world[12], world[13], world[14], world[15]],
        [
            emissive[0] as f32,
            emissive[1] as f32,
            emissive[2] as f32,
            if vertex_colors { 1.0 } else { 0.0 },
        ],
        color.map(|v| v as f32),
    ]
}

/// The slices' shader (MIT).
const STACK_WGSL: &str = include_str!("stacked_sprite.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
}

/// One stack vertex: position, UV, vertex colour.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StackVertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

/// `sliceMaterial` (`cutoutMaterial`) for stack meshes: unlit, alpha-tested
/// at half alpha, two-sided, the sheet times the clamped emissive colour
/// times the vertex and instance colours; and the glow layers' version,
/// additive (`ALPHA_ADD`) without depth write, pulled forward as
/// `zOffset = -1`.
pub struct StackPipelines {
    globals: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    slices: wgpu::RenderPipeline,
    glow: wgpu::RenderPipeline,
}

/// `ALPHA_ADD`: SRC_ALPHA, ONE; alpha ZERO, ONE.
const ALPHA_ADD: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

impl StackPipelines {
    /// Pipelines drawing into `color_format` over the scene's depth, with
    /// the sprite sheets' bind group layout.
    #[must_use]
    pub fn new(gpu: &Gpu, sprites: &SpritePipelines, color_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stack globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stack globals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stack globals"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stacks"),
            bind_group_layouts: &[Some(&globals_layout), Some(&sprites.sheet_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stacks"),
            source: wgpu::ShaderSource::Wgsl(STACK_WGSL.into()),
        });
        let vertex_attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x4];
        let instance_attributes = wgpu::vertex_attr_array![
            3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4
        ];
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<StackVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &vertex_attributes,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<StackInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &instance_attributes,
            }),
        ];
        let pipeline = |label: &str, fs: &str, write: bool, slope_scale: f32, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_stack"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // backFaceCulling = false.
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 0,
                        slope_scale,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let slices = pipeline("stack slices", "fs_stack", true, 0.0, None);
        // zOffset = -1: polygonOffset(-1, 0).
        let glow = pipeline("stack glow", "fs_stack", false, -1.0, Some(ALPHA_ADD));
        Self {
            globals,
            globals_bind_group,
            slices,
            glow,
        }
    }

    /// Writes the frame's camera.
    pub fn prepare(&self, gpu: &Gpu, view_proj: Mat4) {
        let globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
        };
        gpu.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
    }

    /// The slices of every copy in `draw`: alpha-tested, writing depth
    /// (with the world's opaque surfaces).
    pub fn draw_slices(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: &StackMesh,
        sheet: &SpriteSheetTexture,
        draw: &StackDraw,
    ) {
        self.draw(pass, &self.slices, mesh, sheet, draw);
    }

    /// A glow layer of every copy in `draw`: added over what is drawn,
    /// without writing depth (with the blended surfaces).
    pub fn draw_glow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: &StackMesh,
        sheet: &SpriteSheetTexture,
        draw: &StackDraw,
    ) {
        self.draw(pass, &self.glow, mesh, sheet, draw);
    }

    fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        mesh: &StackMesh,
        sheet: &SpriteSheetTexture,
        draw: &StackDraw,
    ) {
        let Some(instances) = draw.buffer.as_ref().filter(|_| draw.count > 0 && mesh.index_count > 0) else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.globals_bind_group, &[]);
        pass.set_bind_group(1, &sheet.bind_group, &[]);
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        pass.set_vertex_buffer(1, instances.slice(..));
        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..mesh.index_count, 0, 0..draw.count);
    }
}

/// A stack's slices on the GPU ([`stack_geometry`]).
pub struct StackMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

impl StackMesh {
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(gpu: &Gpu, geometry: &StackGeometry) -> Self {
        let count = geometry.positions.len() / 3;
        let vertices: Vec<StackVertex> = (0..count)
            .map(|i| StackVertex {
                position: std::array::from_fn(|k| geometry.positions[i * 3 + k] as f32),
                uv: std::array::from_fn(|k| geometry.uvs[i * 2 + k] as f32),
                color: std::array::from_fn(|k| geometry.colors.get(i * 4 + k).map_or(1.0, |&c| c as f32)),
            })
            .collect();
        // A buffer may not be empty.
        let vertex_bytes: &[u8] = if vertices.is_empty() {
            &[0; std::mem::size_of::<StackVertex>()]
        } else {
            bytemuck::cast_slice(&vertices)
        };
        let index_bytes: &[u8] = if geometry.indices.is_empty() {
            &[0; 4]
        } else {
            bytemuck::cast_slice(&geometry.indices)
        };
        let vertices = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stack slices"),
            contents: vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stack slices"),
            contents: index_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vertices,
            indices,
            index_count: geometry.indices.len() as u32,
        }
    }
}

/// A frame's copies of one stack mesh: filled on the CPU, uploaded once,
/// drawn by [`StackPipelines`].
#[derive(Default)]
pub struct StackDraw {
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    count: u32,
}

impl StackDraw {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffer: None,
            capacity: 0,
            count: 0,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn upload(&mut self, gpu: &Gpu, instances: &[StackInstance]) {
        self.count = instances.len() as u32;
        if instances.is_empty() {
            return;
        }
        if instances.len() > self.capacity || self.buffer.is_none() {
            self.capacity = instances.len().next_power_of_two();
            self.buffer = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stack instances"),
                size: (self.capacity * std::mem::size_of::<StackInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.buffer {
            gpu.queue.write_buffer(buffer, 0, bytemuck::cast_slice(instances));
        }
    }
}

/// `stackTexture`: a nearest-sampled, clamped texture without mipmaps for a
/// stack sheet made in code (RGBA, row 0 at the top, which is v = 0), bound
/// as the sprite pipelines bind a sheet.
#[must_use]
pub fn stack_texture(gpu: &Gpu, pipelines: &SpritePipelines, label: &str, image: &Rgba8Image) -> SpriteSheetTexture {
    let device = &gpu.device;
    let size = wgpu::Extent3d {
        width: image.width.max(1),
        height: image.height.max(1),
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    if image.width > 0 && image.height > 0 {
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &image.pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * image.width),
                rows_per_image: Some(image.height),
            },
            size,
        );
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("stack sheet nearest"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipelines.sheet_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    SpriteSheetTexture {
        bind_group,
        width: image.width,
        height: image.height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::camera::Camera;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};
    use crate::sprites::lit_sprite::SpriteLightContext;
    use crate::sprites::sprite_materials::SpriteDrawList;
    use crate::sprites::stack_batch::{StackBatch, StackBatchOptions};
    use shagger_shared::sprites::voxel_grid::{BakeOptions, BakedStack, Paint, VoxelGrid, bake_stack};

    const W: u32 = 128;
    const H: u32 = 128;
    const CLEAR: u8 = 128;

    #[test]
    fn shader_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(STACK_WGSL).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
    }

    /// A red block, 8 × 6 voxels and 4 high, with a dim yellow lamp on top.
    fn baked() -> BakedStack {
        let mut grid = VoxelGrid::new(8, 6, 4);
        let red = grid.color([255.0, 0.0, 0.0]).expect("colour");
        let lamp = grid.glow([160.0, 160.0, 0.0]).expect("colour");
        grid.box_(0.0, 0.0, 0.0, 7.0, 5.0, 3.0, &Paint::Index(f64::from(red)));
        grid.box_(3.0, 2.0, 3.0, 4.0, 3.0, 3.0, &Paint::Index(f64::from(lamp)));
        bake_stack(&grid, &BakeOptions::default()).expect("baked")
    }

    fn sheet_of(b: &BakedStack) -> StackSheet {
        StackSheet {
            slice_width: b.slice_width as f64,
            slice_height: b.slice_height as f64,
            columns: 1.0,
            count: b.count as f64,
            atlas: Some(StackAtlas {
                width: b.width as f64,
                height: b.height as f64,
                parts: b.parts.clone(),
            }),
        }
    }

    fn image(b: &BakedStack, rgba: &[u8]) -> Rgba8Image {
        Rgba8Image {
            width: b.width as u32,
            height: b.height as u32,
            pixels: rgba.to_vec(),
        }
    }

    /// Looking down at 45 degrees from the south.
    fn camera() -> Camera {
        Camera {
            position: glam::Vec3::new(0.0, 70.0, -70.0),
            pitch: std::f32::consts::FRAC_PI_4,
            ..Camera::default()
        }
    }

    /// No light grid: everything in its fallback light.
    fn unlit(run: impl FnOnce(&SpriteLightContext<'_>)) {
        let grid = |_| None;
        let mut random = || 0.5;
        run(&SpriteLightContext {
            keep_hue: false,
            grid: &grid,
            occlusion: None,
            dt: 0.016,
            random: &mut random,
        });
    }

    fn render(
        gpu: &Gpu,
        draw: impl FnOnce(&Gpu, &SpritePipelines, &StackPipelines, &mut wgpu::RenderPass<'_>),
    ) -> Vec<u8> {
        let sprites = SpritePipelines::new(gpu, OFFSCREEN_FORMAT);
        let stacks = StackPipelines::new(gpu, &sprites, OFFSCREEN_FORMAT);
        let view_proj = camera().view_projection(1.0);
        sprites.prepare(gpu, view_proj);
        stacks.prepare(gpu, view_proj);
        let out = output_texture(gpu, W, H);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test depth"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let grey = f64::from(CLEAR) / 255.0;
            let mut pass = begin_main_pass(
                &mut encoder,
                &view,
                &depth_view,
                wgpu::Color {
                    r: grey,
                    g: grey,
                    b: grey,
                    a: 1.0,
                },
            );
            draw(gpu, &sprites, &stacks, &mut pass);
        }
        read_back(gpu, encoder, &out, W, H)
    }

    fn count(rgba: &[u8], test: impl Fn([u8; 4]) -> bool) -> usize {
        rgba.as_chunks::<4>().0.iter().filter(|p| test(**p)).count()
    }

    fn red(p: [u8; 4]) -> bool {
        p[0] > 100 && p[1] < 30 && p[2] < 30
    }

    fn yellow(p: [u8; 4]) -> bool {
        p[0] > 120 && p[1] > 120 && p[2] < 60
    }

    #[test]
    fn a_stacked_sprite_draws_its_slices_paint_and_shadow() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let b = baked();
        let mut sprite = StackedSprite::new(
            sheet_of(&b),
            &StackedSpriteOptions {
                units_per_pixel: 4.0,
                ..StackedSpriteOptions::default()
            },
        );
        unlit(|ctx| sprite.update(ctx));
        let draw = |sprite: &StackedSprite| {
            render(&gpu, |gpu, sprites, stacks, pass| {
                let sheet = stack_texture(gpu, sprites, "stack", &image(&b, &b.rgba));
                let mesh = StackMesh::new(gpu, &sprite.geometry);
                let mut copies = StackDraw::new();
                copies.upload(gpu, &sprite.instance().into_iter().collect::<Vec<_>>());
                stacks.draw_slices(pass, &mesh, &sheet, &copies);
            })
        };
        let drawn = draw(&sprite);
        let reds = count(&drawn, red);
        // 32 × 24 × 16 world units at about 100 units.
        assert!(reds > 300, "the block shows: {reds}");
        assert!(count(&drawn, yellow) > 4, "the lamp on top shows");
        // Lower layers are darker: the reds span shades.
        let darkest = drawn.as_chunks::<4>().0.iter().filter(|p| red(**p)).map(|p| p[0]).min();
        assert!(darkest.is_some_and(|d| d < 235), "the bottom is darker: {darkest:?}");

        // A dim light darkens the slices.
        sprite.exposure = 0.5;
        unlit(|ctx| sprite.update(ctx));
        let dim = draw(&sprite);
        assert!(count(&dim, |p| p[0] > 140 && p[1] < 30) < reds / 4, "dimmed");

        sprite.exposure = 1.0;
        sprite.set_enabled(false);
        unlit(|ctx| sprite.update(ctx));
        assert_eq!(count(&draw(&sprite), red), 0, "disabled");
    }

    #[test]
    fn a_grid_sheet_casts_its_planar_shadow() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        // Two 8 × 6 slices one above the other, solid blue.
        let image = Rgba8Image {
            width: 8,
            height: 12,
            pixels: [0u8, 0, 255, 255].repeat(8 * 12),
        };
        let sheet = StackSheet {
            slice_width: 8.0,
            slice_height: 6.0,
            columns: 1.0,
            count: 2.0,
            atlas: None,
        };
        let mut sprite = StackedSprite::new(
            sheet,
            &StackedSpriteOptions {
                units_per_pixel: 3.0,
                shadow: Some(StackShadow {
                    slice: 0.0,
                    opacity: 0.8,
                }),
                ..StackedSpriteOptions::default()
            },
        );
        sprite.shadow_direction = Some(Vector3::new(0.7, -0.5, -0.5));
        unlit(|ctx| sprite.update(ctx));
        assert!(sprite.shadow_instance().is_some());
        let drawn = render(&gpu, |gpu, sprites, stacks, pass| {
            let texture = stack_texture(gpu, sprites, "stack", &image);
            let mesh = StackMesh::new(gpu, &sprite.geometry);
            let mut copies = StackDraw::new();
            copies.upload(gpu, &sprite.instance().into_iter().collect::<Vec<_>>());
            stacks.draw_slices(pass, &mesh, &texture, &copies);
            let mut list = SpriteDrawList::new();
            list.shadows.extend(sprite.shadow_instance());
            list.upload(gpu);
            list.draw_blended(pass, sprites, &texture);
        });
        assert!(count(&drawn, |p| p[2] > 200 && p[0] < 40) > 200, "the stack shows");
        let dark = |p: [u8; 4]| p[0] < CLEAR - 40 && p[0] == p[1] && p[1] == p[2];
        assert!(count(&drawn, dark) > 50, "its shadow on the ground");
    }

    #[test]
    fn a_batch_draws_every_copy_and_its_glow() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let b = baked();
        let mut batch = StackBatch::new(
            sheet_of(&b),
            &StackBatchOptions {
                units_per_pixel: 2.0,
                glow: true,
                ..StackBatchOptions::default()
            },
        );
        for x in [-30.0, 0.0, 30.0] {
            batch.add(Vector3::new(x, 0.0, 0.0), 0.3, 1.0, 1.0, 1.0);
        }
        unlit(|ctx| batch.build(0.0, ctx));
        let draw = |batch: &StackBatch| {
            render(&gpu, |gpu, sprites, stacks, pass| {
                let sheet = stack_texture(gpu, sprites, "stack", &image(&b, &b.rgba));
                let glow_sheet = stack_texture(gpu, sprites, "glow", &image(&b, b.glow.as_ref().expect("glow")));
                let mesh = StackMesh::new(gpu, &batch.geometry);
                let mut copies = StackDraw::new();
                copies.upload(gpu, &batch.instances());
                stacks.draw_slices(pass, &mesh, &sheet, &copies);
                let mut glows = StackDraw::new();
                glows.upload(gpu, &batch.glow_instances(0));
                stacks.draw_glow(pass, &mesh, &glow_sheet, &glows);
            })
        };
        let lit = draw(&batch);
        let reds = count(&lit, red);
        assert!(reds > 3 * 60, "three blocks: {reds}");
        // The glow adds over the lamps: brighter than the unlit lamp.
        let bright = count(&lit, |p| p[0] > 250 && p[1] > 250);
        assert!(bright >= 3, "three glowing lamps: {bright}");

        batch.glow_level = 0.0;
        unlit(|ctx| batch.update(0.1, ctx));
        assert!(batch.glow_instances(0).is_empty());
        let dark = draw(&batch);
        assert_eq!(count(&dark, red), reds, "the slices stay");
        let unlit_bright = count(&dark, |p| p[0] > 250 && p[1] > 250);
        assert!(
            unlit_bright < bright,
            "the glow brightened the lamps: {unlit_bright} < {bright}"
        );

        batch.set_enabled(false);
        assert!(batch.instances().is_empty());
    }
}
