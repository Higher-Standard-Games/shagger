//! Port of SHAG `src/engine/lighting/CasterShadowMap.ts`: a sun shadow map
//! that holds only moving casters (sprites, props), for maps whose static
//! shadows are already baked into lightmaps.
//!
//! Each frame it renders the casters' depth along the sun into a float
//! target, from an orthographic view fitted around a point (the view's
//! target). The world's lightmapped surfaces receive it
//! (`WorldRenderer::set_caster_shadow`, SHAG's `BspCasterShadowPlugin`):
//! they project their world position with [`CasterShadowMap::matrix`] and
//! compare depths. Alpha-tested casters cut their silhouette out of their
//! image's alpha, so a sprite casts its own shape.
//!
//! What changed:
//! - SHAG draws the casters' own Babylon meshes with a depth material.
//!   Here a caster is a mesh handed over once ([`CasterShadowMap::add_mesh`]:
//!   positions, Babylon UVs and indices) and drawn with world matrices given
//!   each frame ([`CasterShadowMap::set_instances`]), each with an image
//!   rectangle (SHAGGER only: a sprite sheet's frame).
//! - The view is SHAGGER's own left-handed look-at and orthographic
//!   projection (wgpu's 0..1 depth), not Babylon's camera: the map and its
//!   receiver use the same matrix, so only the map's turn about the sun
//!   differs from SHAG's.
//! - [`CasterShadowMap::render`] draws it; call it each frame before the
//!   world draws. `setLive(false)` draws one more frame, then stops.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::rendering::gpu::Gpu;
use crate::rendering::world_renderer::DEPTH_FORMAT;

/// The map's format: full float depth, sampled nearest.
pub const CASTER_SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// The view's near and far planes along the sun (SHAG's camera).
const MIN_Z: f32 = 1.0;
const MAX_Z: f32 = 8000.0;

/// A caster mesh: positions, Babylon UVs (v up) and triangle indices.
#[derive(Debug, Clone, Default)]
pub struct CasterMesh {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl CasterMesh {
    /// A unit quad standing on its bottom edge's middle, x -0.5..0.5 and y
    /// 0..1, facing -z: a sprite's shape for [`CasterShadowMap::add_caster`]
    /// with `face_sun`.
    #[must_use]
    pub fn sprite_quad() -> Self {
        Self {
            positions: vec![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [-0.5, 1.0, 0.0]],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }
}

/// A mesh handed to the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CasterMeshId(usize);

/// A caster in the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CasterId(usize);

/// One drawing of a caster: its world matrix and image rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasterInstance {
    pub world: Mat4,
    /// xy offset, zw scale of the UVs (`[0, 0, 1, 1]` for the whole image).
    pub uv_rect: [f32; 4],
}

impl CasterInstance {
    #[must_use]
    pub fn new(world: Mat4) -> Self {
        Self {
            world,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    world: [f32; 16],
    uv_rect: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [f32; 16],
    sun: [f32; 4],
}

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

struct Caster {
    mesh: usize,
    group: wgpu::BindGroup,
    instances: Option<(wgpu::Buffer, usize)>,
    count: u32,
    removed: bool,
}

/// `CasterShadowMap`.
pub struct CasterShadowMap {
    /// The map's width and height in texels.
    pub size: u32,
    sun: Vec3,
    matrix: Mat4,
    half_extent: f32,
    live: bool,
    draw_once: bool,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    depth: wgpu::TextureView,
    globals: wgpu::Buffer,
    globals_group: wgpu::BindGroup,
    caster_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    alpha_sampler: wgpu::Sampler,
    blank: wgpu::TextureView,
    meshes: Vec<GpuMesh>,
    casters: Vec<Caster>,
}

impl CasterShadowMap {
    /// A map of `size` texels each way (SHAG's default is 2048).
    #[must_use]
    pub fn new(gpu: &Gpu, size: u32) -> Self {
        let device = &gpu.device;
        let size = size.max(1);
        let texture = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let map_texture = texture(
            "caster shadow map",
            CASTER_SHADOW_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let view = map_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = texture(
            "caster shadow depth",
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
        .create_view(&wgpu::TextureViewDescriptor::default());
        let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("caster shadow globals"),
            entries: &[uniform(0, wgpu::ShaderStages::VERTEX)],
        });
        let caster_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("caster shadow caster"),
            entries: &[
                uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("caster shadow globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("caster shadow globals"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("caster_shadow_map.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("caster shadow"),
            bind_group_layouts: &[Some(&globals_layout), Some(&caster_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("caster shadow"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Instance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4
                        ],
                    }),
                ],
            },
            // backFaceCulling = false
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: CASTER_SHADOW_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // A caster without a cut-out still binds an image (a white texel)
        let blank_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("caster shadow blank"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            blank_texture.as_image_copy(),
            &[255; 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let mut map = Self {
            size,
            sun: Vec3::new(0.0, -1.0, 0.0),
            matrix: Mat4::IDENTITY,
            half_extent: 1000.0,
            live: true,
            draw_once: false,
            texture: map_texture,
            view,
            depth,
            globals,
            globals_group,
            caster_layout,
            pipeline,
            alpha_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("caster shadow alpha"),
                ..wgpu::SamplerDescriptor::default()
            }),
            blank: blank_texture.create_view(&wgpu::TextureViewDescriptor::default()),
            meshes: Vec::new(),
            casters: Vec::new(),
        };
        map.fit(Vec3::ZERO, 1000.0);
        map
    }

    /// The map (camera-space depth along the sun, 0..1; 1 where nothing
    /// casts), [`CASTER_SHADOW_FORMAT`]: what the receiver samples.
    #[must_use]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The map's texture (for copies and read-backs).
    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// `matrix`: the light's view-projection; receivers project with the
    /// same matrix and compare its depth (`p.z / p.w`).
    #[must_use]
    pub fn matrix(&self) -> Mat4 {
        self.matrix
    }

    /// `setLive`: draw the map every frame (true, the default) or not at all
    /// (false), for when nothing reads it. Off draws one more frame, then stops.
    pub fn set_live(&mut self, live: bool) {
        if self.live == live {
            return;
        }
        self.live = live;
        self.draw_once = !live;
    }

    /// `setSun`: the direction the sunlight travels (pointing down).
    pub fn set_sun(&mut self, direction: Vec3) {
        self.sun = direction.normalize_or(Vec3::new(0.0, -1.0, 0.0));
    }

    /// `sunDirection` (normalised).
    #[must_use]
    pub fn sun_direction(&self) -> Vec3 {
        self.sun
    }

    /// `fit`: cover a square of `half_extent` units around `center` (call
    /// each frame with the view's target).
    pub fn fit(&mut self, center: Vec3, half_extent: f32) {
        self.half_extent = half_extent;
        let eye = center - self.sun * (MAX_Z / 2.0);
        // Straight down has no turn from the world's up: take +z for it
        let up = if self.sun.cross(Vec3::Y).length_squared() < 1e-8 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let view = glam::camera::lh::view::look_at_mat4(eye, center, up);
        let projection = glam::camera::lh::proj::directx::orthographic(
            -half_extent,
            half_extent,
            -half_extent,
            half_extent,
            MIN_Z,
            MAX_Z,
        );
        self.matrix = projection * view;
    }

    /// `texelSize`: world units per shadow texel at the current fit.
    #[must_use]
    pub fn texel_size(&self) -> f32 {
        (self.half_extent * 2.0) / self.size as f32
    }

    /// `depthPerUnit`: depth units per world unit along the sun, for biasing.
    #[must_use]
    pub fn depth_per_unit(&self) -> f64 {
        1.0 / f64::from(MAX_Z - MIN_Z)
    }

    /// Hands a caster mesh to the map, for any number of casters.
    pub fn add_mesh(&mut self, gpu: &Gpu, mesh: &CasterMesh) -> CasterMeshId {
        use wgpu::util::DeviceExt;
        let vertices: Vec<Vertex> = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, &position)| Vertex {
                position,
                uv: mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            })
            .collect();
        let buffer = |label, contents: &[u8], usage| {
            gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        self.meshes.push(GpuMesh {
            vertices: buffer(
                "caster shadow vertices",
                bytemuck::cast_slice(&vertices),
                wgpu::BufferUsages::VERTEX,
            ),
            indices: buffer(
                "caster shadow indices",
                bytemuck::cast_slice(&mesh.indices),
                wgpu::BufferUsages::INDEX,
            ),
            index_count: mesh.indices.len() as u32,
        });
        CasterMeshId(self.meshes.len() - 1)
    }

    /// `addCaster`: draw `mesh` into the map. `alpha` cuts its silhouette out
    /// of an image's alpha (Babylon UVs). `face_sun` is for upright quads
    /// (sprites): the shadow pass turns the quad across the sun about its
    /// vertical axis, so a sprite facing the view still casts its full shape
    /// instead of a sliver. Draws nothing until [`Self::set_instances`].
    pub fn add_caster(
        &mut self,
        gpu: &Gpu,
        mesh: CasterMeshId,
        alpha: Option<&wgpu::TextureView>,
        face_sun: bool,
    ) -> CasterId {
        use wgpu::util::DeviceExt;
        let flags = [
            if alpha.is_some() { 1.0f32 } else { 0.0 },
            if face_sun { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ];
        let uniforms = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("caster shadow caster"),
            contents: bytemuck::cast_slice(&flags),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("caster shadow caster"),
            layout: &self.caster_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(alpha.unwrap_or(&self.blank)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.alpha_sampler),
                },
            ],
        });
        self.casters.push(Caster {
            mesh: mesh.0,
            group,
            instances: None,
            count: 0,
            removed: false,
        });
        CasterId(self.casters.len() - 1)
    }

    /// Where and how often `caster` is drawn this frame (none: not at all).
    pub fn set_instances(&mut self, gpu: &Gpu, caster: CasterId, instances: &[CasterInstance]) {
        let Some(c) = self.casters.get_mut(caster.0) else {
            return;
        };
        let data: Vec<Instance> = instances
            .iter()
            .map(|i| Instance {
                world: i.world.to_cols_array(),
                uv_rect: i.uv_rect,
            })
            .collect();
        c.count = data.len() as u32;
        if data.is_empty() {
            return;
        }
        if c.instances.as_ref().is_none_or(|(_, n)| *n < data.len()) {
            let capacity = data.len().next_power_of_two();
            c.instances = Some((
                gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("caster shadow instances"),
                    size: (capacity * std::mem::size_of::<Instance>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                capacity,
            ));
        }
        let (buffer, _) = c.instances.as_ref().expect("made above");
        gpu.queue.write_buffer(buffer, 0, bytemuck::cast_slice(&data));
    }

    /// `removeCaster`.
    pub fn remove_caster(&mut self, caster: CasterId) {
        if let Some(c) = self.casters.get_mut(caster.0) {
            c.removed = true;
            c.instances = None;
            c.count = 0;
        }
    }

    /// Draws the casters' depth, while live (the scene's custom render
    /// target, refreshed every frame). Returns whether it drew.
    pub fn render(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) -> bool {
        if !self.live && !self.draw_once {
            return false;
        }
        self.draw_once = false;
        let s = self.sun;
        gpu.queue.write_buffer(
            &self.globals,
            0,
            bytemuck::bytes_of(&Globals {
                view_proj: self.matrix.to_cols_array(),
                sun: [s.x, s.y, s.z, 0.0],
            }),
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("caster shadow map"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.globals_group, &[]);
        for c in &self.casters {
            let Some((instances, _)) = c.instances.as_ref().filter(|_| !c.removed && c.count > 0) else {
                continue;
            };
            let mesh = &self.meshes[c.mesh];
            pass.set_bind_group(1, &c.group, &[]);
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_vertex_buffer(1, instances.slice(..));
            pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..c.count);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::offscreen::read_back;

    #[test]
    fn the_shader_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(include_str!("caster_shadow_map.wgsl")).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
    }

    #[test]
    fn the_fit_covers_the_square_round_the_centre() {
        for sun in [Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.4, -0.8, 0.3)] {
            let Ok(gpu) = Gpu::headless() else {
                eprintln!("skipped: no GPU adapter");
                return;
            };
            let mut map = CasterShadowMap::new(&gpu, 16);
            map.set_sun(sun);
            map.fit(Vec3::new(100.0, 0.0, 50.0), 200.0);
            let p = map.matrix().project_point3(Vec3::new(100.0, 0.0, 50.0));
            assert!(p.x.abs() < 1e-4 && p.y.abs() < 1e-4 && p.z > 0.0 && p.z < 1.0, "{p}");
            // Higher along the sun is nearer the light
            let up = map.matrix().project_point3(Vec3::new(100.0, 0.0, 50.0) - sun * 100.0);
            assert!(up.z < p.z);
            assert!((map.texel_size() - 25.0).abs() < 1e-6);
        }
    }

    #[test]
    fn a_caster_writes_its_depth_and_the_rest_stays_far() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut map = CasterShadowMap::new(&gpu, 16);
        map.fit(Vec3::ZERO, 100.0);
        // A flat square 40 units across, 50 up
        let mesh = map.add_mesh(
            &gpu,
            &CasterMesh {
                positions: vec![
                    [-20.0, 0.0, -20.0],
                    [20.0, 0.0, -20.0],
                    [20.0, 0.0, 20.0],
                    [-20.0, 0.0, 20.0],
                ],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                indices: vec![0, 1, 2, 0, 2, 3],
            },
        );
        let caster = map.add_caster(&gpu, mesh, None, false);
        map.set_instances(
            &gpu,
            caster,
            &[CasterInstance::new(Mat4::from_translation(Vec3::new(0.0, 50.0, 0.0)))],
        );
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        assert!(map.render(&gpu, &mut encoder));
        let bytes = read_back(&gpu, encoder, map.texture(), 16, 16);
        let at = |x: usize, y: usize| {
            let i = (y * 16 + x) * 4;
            f32::from_le_bytes(bytes[i..i + 4].try_into().expect("4"))
        };
        let want = map.matrix().project_point3(Vec3::new(0.0, 50.0, 0.0)).z;
        assert!((at(8, 8) - want).abs() < 1e-4, "{} {want}", at(8, 8));
        assert_eq!(at(0, 0), 1.0);
        // Off: one more frame, then none
        map.set_live(false);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        assert!(map.render(&gpu, &mut encoder));
        assert!(!map.render(&gpu, &mut encoder));
        gpu.queue.submit([encoder.finish()]);
    }
}
