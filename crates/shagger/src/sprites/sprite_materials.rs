//! SHAG `src/engine/sprites/SpriteMaterials.ts`: what every pixel sprite
//! system draws with, the sprite itself (unlit, alpha-tested cut-out,
//! two-sided) and its blob shadow on the ground (the same cut-out, black,
//! blended over the floor without writing depth). `LitSprite`,
//! `LitSpriteBatch` and `ScatterSprites` share them.
//!
//! What changed: the TypeScript builds Babylon `StandardMaterial`s
//! (`cutoutMaterial`, `shadowMaterial`) and the batches' `ShaderMaterial`s.
//! Here one set of wgpu pipelines ([`SpritePipelines`]) draws every sprite as
//! an instance of one quad:
//!
//! - `sprite`: the cut-out at half alpha, the art times the sprite's light
//!   (`StandardMaterial` with lighting off: `clamp(emissive) * texture`),
//!   with the edge plugin's outline, rim light and anti-aliasing, writing
//!   depth (the opaque pass);
//! - `shadow`: the cut-out in black at the shadow's opacity, blended
//!   (`ALPHA_COMBINE`), no depth write, pulled towards the camera as
//!   `zOffset = -2` pulls it;
//! - `glow`: [`super::sprite_glow`]'s soft silhouette, blended, no depth
//!   write;
//! - `scatter`: [`super::scatter_sprites`]' ground items.
//!
//! Sheets ([`SpriteSheetTexture`]) sample nearest with linear mips
//! (`usePixelSampling`, `TEXTURE_NEAREST_NEAREST_MIPLINEAR`), or trilinear
//! for a sprite with pixel-art anti-aliasing on, as the TypeScript switches
//! the sheet's sampling mode for it. A game draws the opaque sprites with
//! the world and the shadows and glows with the blended surfaces
//! ([`SpriteDrawList`]).

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

use super::sprite_glow::SpriteGlowInstance;
use crate::babylon::maths::math_vector::Matrix;
use crate::rendering::gpu::Gpu;
use crate::rendering::world_renderer::{DEPTH_FORMAT, Rgba8Image, mip_chain, sampler_entry, texture_entry};

/// `FrameSheet`: a sheet of equal frames, row-major.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSheet {
    pub frame_width: f64,
    pub frame_height: f64,
    pub columns: f64,
    pub rows: f64,
}

/// One sprite as the sprite pipeline draws it: ten vec4s. The world
/// matrix's four rows as Babylon stores them, the light (rgb) and alpha,
/// the edge plugin's three uniforms (`spriteEdgeParams`, `spriteRim`,
/// `spriteRimDir`), the frame's UVs (u0, v0, u1, v1) and the quad's local
/// rectangle (x0, y0, x1, y1).
pub type SpriteInstance = [[f32; 4]; 10];

/// One planar shadow: its four corners in world space (bottom left, bottom
/// right, top right, top left; the first's w is the opacity, the second's
/// whether the sheet samples bilinear) and the frame's UVs.
pub type SpriteShadowInstance = [[f32; 4]; 5];

/// Packs a [`SpriteInstance`].
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn sprite_instance(
    world: &Matrix,
    color: [f64; 4],
    edges: Option<[[f32; 4]; 3]>,
    uvs: &[f32; 8],
    rect: [f64; 4],
) -> SpriteInstance {
    let [params, rim, rim_dir] = edges.unwrap_or([[0.0; 4]; 3]);
    [
        [world[0], world[1], world[2], world[3]],
        [world[4], world[5], world[6], world[7]],
        [world[8], world[9], world[10], world[11]],
        [world[12], world[13], world[14], world[15]],
        color.map(|v| v as f32),
        params,
        rim,
        rim_dir,
        [uvs[0], uvs[1], uvs[4], uvs[5]],
        rect.map(|v| v as f32),
    ]
}

/// What the sprite, shadow and glow shaders share: the camera.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
}

/// The sprite shaders (MIT).
const SPRITE_WGSL: &str = include_str!("sprite.wgsl");
/// The ground scatter's shader (MIT).
const SCATTER_WGSL: &str = include_str!("scatter_sprites.wgsl");

/// The quad every sprite instance draws: corners (0, 0) bottom left to
/// (1, 1) top right, in Babylon's triangle order.
const QUAD_CORNERS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
const QUAD_INDICES: [u32; 6] = [0, 2, 1, 0, 3, 2];

/// The pipelines and shared buffers every sprite draws with.
pub struct SpritePipelines {
    globals: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    pub(crate) sheet_layout: wgpu::BindGroupLayout,
    pub(crate) scatter_layout: wgpu::BindGroupLayout,
    sprite: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    glow: wgpu::RenderPipeline,
    pub(crate) scatter: wgpu::RenderPipeline,
    quad_vertices: wgpu::Buffer,
    quad_indices: wgpu::Buffer,
}

fn instance_layout<'a>(stride: usize, attributes: &'a [wgpu::VertexAttribute]) -> wgpu::VertexBufferLayout<'a> {
    wgpu::VertexBufferLayout {
        array_stride: stride as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes,
    }
}

/// `ALPHA_COMBINE`: SRC_ALPHA, ONE_MINUS_SRC_ALPHA; alpha ONE, ONE.
const ALPHA_COMBINE: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

impl SpritePipelines {
    /// Pipelines drawing into `color_format` (the HDR target's) over the
    /// scene's depth.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sprite globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprite globals"),
            entries: &[uniform_entry],
        });
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sprite globals"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        let scatter_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter sprites"),
            entries: &[uniform_entry],
        });
        let sheet_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprite sheet"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                sampler_entry(1),
                sampler_entry(2),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sprites"),
            bind_group_layouts: &[Some(&globals_layout), Some(&sheet_layout)],
            immediate_size: 0,
        });
        let scatter_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter sprites"),
            bind_group_layouts: &[Some(&scatter_layout), Some(&sheet_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprites"),
            source: wgpu::ShaderSource::Wgsl(SPRITE_WGSL.into()),
        });
        let scatter_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter sprites"),
            source: wgpu::ShaderSource::Wgsl(SCATTER_WGSL.into()),
        });

        let corner_attributes = wgpu::vertex_attr_array![0 => Float32x2];
        let corner_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[f32; 2]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &corner_attributes,
        };
        let ten = wgpu::vertex_attr_array![
            1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4,
            6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4
        ];
        let five =
            wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4];

        let depth = |write: bool, slope_scale: f32| wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(write),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 0,
                slope_scale,
                clamp: 0.0,
            },
        };
        let pipeline = |label: &str,
                        module: &wgpu::ShaderModule,
                        layout: &wgpu::PipelineLayout,
                        vs: &str,
                        fs: &str,
                        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                        depth_stencil: wgpu::DepthStencilState,
                        blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // backFaceCulling = false.
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(depth_stencil),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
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
        let sprite = pipeline(
            "sprite",
            &shader,
            &layout,
            "vs_sprite",
            "fs_sprite",
            &[
                Some(corner_layout.clone()),
                Some(instance_layout(std::mem::size_of::<SpriteInstance>(), &ten)),
            ],
            depth(true, 0.0),
            None,
        );
        let shadow = pipeline(
            "sprite shadow",
            &shader,
            &layout,
            "vs_shadow",
            "fs_shadow",
            &[
                Some(corner_layout.clone()),
                Some(instance_layout(std::mem::size_of::<SpriteShadowInstance>(), &five)),
            ],
            // zOffset = -2: polygonOffset(-2, 0).
            depth(false, -2.0),
            Some(ALPHA_COMBINE),
        );
        let glow = pipeline(
            "sprite glow",
            &shader,
            &layout,
            "vs_glow",
            "fs_glow",
            &[
                Some(corner_layout),
                Some(instance_layout(std::mem::size_of::<SpriteGlowInstance>(), &ten)),
            ],
            depth(false, 0.0),
            Some(ALPHA_COMBINE),
        );
        let scatter_attributes = [
            wgpu::vertex_attr_array![0 => Float32x3],
            wgpu::vertex_attr_array![1 => Float32x2],
            wgpu::vertex_attr_array![2 => Float32x3],
            wgpu::vertex_attr_array![3 => Float32x3],
        ];
        let scatter_buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = scatter_attributes
            .iter()
            .map(|attributes| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: attributes[0].format.size(),
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes,
                })
            })
            .collect();
        let scatter = pipeline(
            "scatter sprites",
            &scatter_shader,
            &scatter_pipeline_layout,
            "vs_scatter",
            "fs_scatter",
            &scatter_buffers,
            depth(true, 0.0),
            None,
        );
        let quad_vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sprite quad"),
            contents: bytemuck::cast_slice(&QUAD_CORNERS),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let quad_indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sprite quad"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            globals,
            globals_bind_group,
            sheet_layout,
            scatter_layout,
            sprite,
            shadow,
            glow,
            scatter,
            quad_vertices,
            quad_indices,
        }
    }

    /// Writes the frame's camera.
    pub fn prepare(&self, gpu: &Gpu, view_proj: Mat4) {
        let globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
        };
        gpu.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
    }
}

/// A sprite sheet on the GPU: its texture with mipmaps, sampled nearest or
/// trilinear.
pub struct SpriteSheetTexture {
    pub(crate) bind_group: wgpu::BindGroup,
    pub width: u32,
    pub height: u32,
}

impl SpriteSheetTexture {
    /// Uploads `image` (RGBA8, row 0 at the top, as an image file stores
    /// it) with its mipmaps.
    #[must_use]
    pub fn new(gpu: &Gpu, pipelines: &SpritePipelines, label: &str, image: &Rgba8Image) -> Self {
        let device = &gpu.device;
        let levels = mip_chain(image);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: image.width.max(1),
                height: image.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Babylon samples the bytes as they are (no sRGB decode).
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, data) in levels.iter().enumerate() {
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data.pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * data.width),
                    rows_per_image: Some(data.height),
                },
                wgpu::Extent3d {
                    width: data.width,
                    height: data.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        // Babylon's default wrap is repeat.
        let nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sprite sheet nearest"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let smooth = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sprite sheet trilinear"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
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
                    resource: wgpu::BindingResource::Sampler(&nearest),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&smooth),
                },
            ],
        });
        Self {
            bind_group,
            width: image.width,
            height: image.height,
        }
    }
}

/// A growable instance buffer.
struct InstanceBuffer {
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    count: u32,
}

impl InstanceBuffer {
    const fn new() -> Self {
        Self {
            buffer: None,
            capacity: 0,
            count: 0,
        }
    }

    fn upload<T: Pod>(&mut self, gpu: &Gpu, label: &str, data: &[T]) {
        self.count = data.len() as u32;
        if data.is_empty() {
            return;
        }
        if data.len() > self.capacity || self.buffer.is_none() {
            self.capacity = data.len().next_power_of_two();
            self.buffer = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (self.capacity * std::mem::size_of::<T>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.buffer {
            gpu.queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipelines: &SpritePipelines, pipeline: &wgpu::RenderPipeline) {
        let Some(buffer) = self.buffer.as_ref().filter(|_| self.count > 0) else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &pipelines.globals_bind_group, &[]);
        pass.set_vertex_buffer(0, pipelines.quad_vertices.slice(..));
        pass.set_vertex_buffer(1, buffer.slice(..));
        pass.set_index_buffer(pipelines.quad_indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..QUAD_INDICES.len() as u32, 0, 0..self.count);
    }
}

/// One sheet's sprites, shadows and glows for a frame: filled on the CPU
/// ([`Self::clear`], the `push_*` calls), uploaded once ([`Self::upload`]),
/// drawn in the opaque pass ([`Self::draw_opaque`]) and the blended pass
/// ([`Self::draw_blended`]).
pub struct SpriteDrawList {
    pub sprites: Vec<SpriteInstance>,
    pub shadows: Vec<SpriteShadowInstance>,
    pub glows: Vec<SpriteGlowInstance>,
    sprite_buffer: InstanceBuffer,
    shadow_buffer: InstanceBuffer,
    glow_buffer: InstanceBuffer,
}

impl Default for SpriteDrawList {
    fn default() -> Self {
        Self::new()
    }
}

impl SpriteDrawList {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sprites: Vec::new(),
            shadows: Vec::new(),
            glows: Vec::new(),
            sprite_buffer: InstanceBuffer::new(),
            shadow_buffer: InstanceBuffer::new(),
            glow_buffer: InstanceBuffer::new(),
        }
    }

    pub fn clear(&mut self) {
        self.sprites.clear();
        self.shadows.clear();
        self.glows.clear();
    }

    /// A lone sprite with its shadow and glow, where they draw.
    pub fn push_lit_sprite(&mut self, sprite: &super::lit_sprite::LitSprite) {
        self.sprites.extend(sprite.instance());
        self.shadows.extend(sprite.shadow_instance());
        self.glows.extend(sprite.glow_instance());
    }

    /// Every sprite of a batch, and its shadows.
    pub fn push_batch(&mut self, batch: &super::lit_sprite_batch::LitSpriteBatch) {
        batch.instances_into(&mut self.sprites, &mut self.shadows);
    }

    pub fn upload(&mut self, gpu: &Gpu) {
        self.sprite_buffer.upload(gpu, "sprites", &self.sprites);
        self.shadow_buffer.upload(gpu, "sprite shadows", &self.shadows);
        self.glow_buffer.upload(gpu, "sprite glows", &self.glows);
    }

    /// The sprites: alpha-tested, writing depth.
    pub fn draw_opaque(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &SpritePipelines,
        sheet: &SpriteSheetTexture,
    ) {
        pass.set_bind_group(1, &sheet.bind_group, &[]);
        self.sprite_buffer.draw(pass, pipelines, &pipelines.sprite);
    }

    /// The shadows, then the glows: blended over what is drawn, without
    /// writing depth.
    pub fn draw_blended(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &SpritePipelines,
        sheet: &SpriteSheetTexture,
    ) {
        pass.set_bind_group(1, &sheet.bind_group, &[]);
        self.shadow_buffer.draw(pass, pipelines, &pipelines.shadow);
        self.glow_buffer.draw(pass, pipelines, &pipelines.glow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babylon::maths::math_vector::Vector3;
    use crate::rendering::camera::Camera;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};
    use crate::sprites::lit_sprite::{LitSprite, LitSpriteOptions, LitSpriteShadow, SpriteLightContext};
    use crate::sprites::lit_sprite_batch::{LitSpriteBatch, LitSpriteBatchEntry, LitSpriteBatchOptions};
    use crate::sprites::scatter_sprites::{ScatterItem, ScatterSprites};

    const W: u32 = 128;
    const H: u32 = 128;
    const CLEAR: u8 = 128;

    fn validate(source: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(source).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
    }

    #[test]
    fn shaders_validate() {
        validate(SPRITE_WGSL);
        validate(SCATTER_WGSL);
    }

    /// A 2 × 1 sheet of 8 × 8 frames: a red square with a clear border, and
    /// a blue one.
    fn sheet_image() -> Rgba8Image {
        let mut pixels = vec![0u8; 16 * 8 * 4];
        for y in 1..7 {
            for x in 1..15 {
                if x == 7 || x == 8 {
                    continue;
                }
                let at = (y * 16 + x) * 4;
                let color = if x < 8 { [255, 0, 0, 255] } else { [0, 0, 255, 255] };
                pixels[at..at + 4].copy_from_slice(&color);
            }
        }
        Rgba8Image {
            width: 16,
            height: 8,
            pixels,
        }
    }

    const SHEET: FrameSheet = FrameSheet {
        frame_width: 8.0,
        frame_height: 8.0,
        columns: 2.0,
        rows: 1.0,
    };

    fn camera() -> Camera {
        Camera {
            position: glam::Vec3::new(0.0, 16.0, -100.0),
            ..Camera::default()
        }
    }

    fn eye() -> Vector3 {
        Vector3::new(0.0, 16.0, -100.0)
    }

    /// No light grid: the sprites show in their fallback light.
    fn relight(update: impl FnOnce(&mut SpriteLightContext<'_>)) {
        let grid = |_| None;
        let mut random = || 0.5;
        let mut ctx = SpriteLightContext {
            keep_hue: false,
            grid: &grid,
            occlusion: None,
            dt: 0.016,
            random: &mut random,
        };
        update(&mut ctx);
    }

    /// One frame: `draw` records into the main pass; RGBA rows back.
    fn render(
        gpu: &Gpu,
        draw: impl FnOnce(&Gpu, &SpritePipelines, &SpriteSheetTexture, &mut wgpu::RenderPass<'_>),
    ) -> Vec<u8> {
        let pipelines = SpritePipelines::new(gpu, OFFSCREEN_FORMAT);
        let sheet = SpriteSheetTexture::new(gpu, &pipelines, "test sheet", &sheet_image());
        pipelines.prepare(gpu, camera().view_projection(1.0));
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
            draw(gpu, &pipelines, &sheet, &mut pass);
        }
        read_back(gpu, encoder, &out, W, H)
    }

    fn count(rgba: &[u8], test: impl Fn([u8; 4]) -> bool) -> usize {
        rgba.as_chunks::<4>().0.iter().filter(|p| test(**p)).count()
    }

    fn red(p: [u8; 4]) -> bool {
        p[0] > 200 && p[1] < 40 && p[2] < 40
    }

    fn blue(p: [u8; 4]) -> bool {
        p[2] > 200 && p[0] < 40 && p[1] < 40
    }

    fn lit_sprite(frame: i64) -> LitSprite {
        let mut sprite = LitSprite::new(
            SHEET,
            &LitSpriteOptions {
                units_per_pixel: 4.0,
                shadow: Some(LitSpriteShadow {
                    opacity: 0.5,
                    sun_level: None,
                }),
                ..LitSpriteOptions::default()
            },
        );
        sprite.set_frame(frame, 0);
        sprite
    }

    #[test]
    fn a_lit_sprite_draws_its_frame_cut_out_with_shadow_and_glow() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let draw = |sprite: &LitSprite| {
            render(&gpu, |gpu, pipelines, sheet, pass| {
                let mut list = SpriteDrawList::new();
                list.push_lit_sprite(sprite);
                list.upload(gpu);
                list.draw_opaque(pass, pipelines, sheet);
                list.draw_blended(pass, pipelines, sheet);
            })
        };
        let mut sprite = lit_sprite(0);
        relight(|ctx| sprite.update_lighting(eye(), ctx));
        let plain = draw(&sprite);
        let reds = count(&plain, red);
        // 24 × 24 world units of art at 100 units: about 34 pixels a side.
        assert!(reds > 600, "the red square shows: {reds}");
        assert_eq!(count(&plain, blue), 0);
        // The clear border is cut out: the background shows round it.
        assert!(count(&plain, |p| p[0] == CLEAR && p[1] == CLEAR) > 10_000);

        sprite.set_frame(1, 0);
        relight(|ctx| sprite.update_lighting(eye(), ctx));
        assert!(count(&draw(&sprite), blue) > 600, "the next frame is blue");

        // Outline: the art's edge pixels darken.
        sprite.set_frame(0, 0);
        sprite.outline = 1.0;
        relight(|ctx| sprite.update_lighting(eye(), ctx));
        let outlined = draw(&sprite);
        assert!(count(&outlined, red) < reds, "the edge darkens");
        assert!(count(&outlined, |p| p[0] < 30 && p[1] < 30 && p[2] < 30) > 50);
        sprite.outline = 0.0;

        // The planar shadow darkens the background below the sprite.
        sprite.shadow_direction = Some(Vector3::new(0.3, -1.0, 0.6));
        relight(|ctx| sprite.update_lighting(eye(), ctx));
        let shadowed = draw(&sprite);
        let dark = |p: [u8; 4]| p[0] < CLEAR - 30 && p[0] > 20 && p[0] == p[1] && p[1] == p[2];
        assert!(count(&shadowed, dark) > 100, "a shadow on the ground");
        sprite.shadow_direction = None;

        // A green glow round the silhouette.
        sprite.set_glow(|g| {
            g.color = [0.0, 1.0, 0.0];
            g.opacity = 1.0;
            g.size = 2.0;
            g.blur = 0.0;
        });
        relight(|ctx| sprite.update_lighting(eye(), ctx));
        let glowing = draw(&sprite);
        assert!(count(&glowing, |p| p[1] > 200 && p[0] < 60) > 100, "a glow shows");
        assert_eq!(count(&glowing, red), reds, "the sprite covers its glow");

        sprite.visible = false;
        relight(|ctx| sprite.update_lighting(eye(), ctx));
        assert_eq!(count(&draw(&sprite), red), 0, "hidden");
    }

    #[test]
    fn a_batch_and_a_scatter_draw_every_item() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut batch = LitSpriteBatch::new(
            SHEET,
            &LitSpriteBatchOptions {
                units_per_pixel: 2.0,
                ..LitSpriteBatchOptions::default()
            },
        );
        for (i, x) in [-30.0, 0.0, 30.0].into_iter().enumerate() {
            batch.add(&LitSpriteBatchEntry {
                position: Vector3::new(x, 0.0, 0.0),
                column: (i % 2) as i64,
                row: 0,
                flipped: i == 2,
                scale: None,
            });
        }
        relight(|ctx| batch.update(eye(), ctx));
        let drawn = render(&gpu, |gpu, pipelines, sheet, pass| {
            let mut list = SpriteDrawList::new();
            list.push_batch(&batch);
            list.upload(gpu);
            list.draw_opaque(pass, pipelines, sheet);
        });
        let (reds, blues) = (count(&drawn, red), count(&drawn, blue));
        assert!(
            reds > 2 * 120 && blues > 120,
            "two red sprites and a blue one: {reds} {blues}"
        );
        assert!(reds > blues * 3 / 2);

        let mut scatter = ScatterSprites::new(SHEET);
        let item = |x: f64, frame: u32, flat: bool| ScatterItem {
            position: Vector3::new(x, 0.0, 0.0),
            frame,
            units_per_pixel: 3.0,
            flat,
            angle: None,
            flip: false,
        };
        let mut light = |_| Some([1.0, 1.0, 1.0]);
        scatter.build(&[item(-20.0, 0, false), item(20.0, 1, false)], Some(&mut light));
        let drawn = render(&gpu, |gpu, pipelines, sheet, pass| {
            let cam = camera();
            scatter.prepare(gpu, pipelines, cam.view_projection(1.0), cam.view(), 1.0);
            scatter.draw(pass, pipelines, sheet);
        });
        assert!(
            count(&drawn, red) > 150 && count(&drawn, blue) > 150,
            "both items stand"
        );
    }
}
