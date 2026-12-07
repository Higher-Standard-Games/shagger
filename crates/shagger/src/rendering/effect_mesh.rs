//! The GPU half of what SHAG's mesh effects do with a Babylon `Mesh` and a
//! `ShaderMaterial` (low mist, smoke, light shafts, searchlights, glow
//! markers, pixel particles, stylised water, ground light, the painted
//! sky): a mesh of plain vertex attributes, one uniform block, a few
//! textures, and the material's blending, culling and depth writes.
//!
//! Not a port: SHAGGER's stand-in for Babylon's `ShaderMaterial` as those
//! modules use it. Each attribute is a buffer of its own (location `i` is
//! attribute `i`), the uniform block is group 0 binding 0 (seen by both
//! stages), and textures are group 1, each a texture at binding `2i` and its
//! sampler at `2i + 1`.

use wgpu::util::DeviceExt;

use super::gpu::Gpu;
use super::world_renderer::DEPTH_FORMAT;

/// The material's `alphaMode` while blending (Babylon's
/// `AlphaCullingState.setAlphaMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectBlend {
    /// Not blended.
    Opaque,
    /// `ALPHA_COMBINE`: colour by source alpha over the target; alpha one
    /// plus one.
    Combine,
    /// `ALPHA_ADD`: colour by source alpha added; alpha kept.
    Add,
    /// `ALPHA_ONEONE`: colour added; alpha kept.
    OneOne,
}

impl EffectBlend {
    fn state(self) -> Option<wgpu::BlendState> {
        use wgpu::{BlendComponent, BlendFactor as F, BlendOperation as Op};
        let c = |src, dst| BlendComponent {
            src_factor: src,
            dst_factor: dst,
            operation: Op::Add,
        };
        let (color, alpha) = match self {
            Self::Opaque => return None,
            Self::Combine => (c(F::SrcAlpha, F::OneMinusSrcAlpha), c(F::One, F::One)),
            Self::Add => (c(F::SrcAlpha, F::One), c(F::Zero, F::One)),
            Self::OneOne => (c(F::One, F::One), c(F::Zero, F::One)),
        };
        Some(wgpu::BlendState { color, alpha })
    }
}

/// A texture the material samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectTexture {
    /// A filterable 2D texture.
    D2,
    /// A filterable cube texture.
    Cube,
}

/// How to build an [`EffectPipeline`].
#[derive(Debug, Clone, Copy)]
pub struct EffectPipelineDesc<'a> {
    pub label: &'a str,
    pub wgsl: &'a str,
    pub vertex_entry: &'a str,
    pub fragment_entry: &'a str,
    /// One buffer per attribute, at locations 0, 1, ...
    pub attributes: &'a [wgpu::VertexFormat],
    pub blend: EffectBlend,
    /// `!disableDepthWrite`.
    pub depth_write: bool,
    /// `backFaceCulling`.
    pub cull: bool,
    pub textures: &'a [EffectTexture],
    /// `zOffset`: the polygon offset factor (slope scale; Babylon's
    /// `zOffsetUnits` is 0).
    pub depth_bias: f32,
    pub color_format: wgpu::TextureFormat,
}

/// A compiled material: its pipeline and bind group layouts.
pub struct EffectPipeline {
    pub uniform_layout: wgpu::BindGroupLayout,
    pub texture_layout: Option<wgpu::BindGroupLayout>,
    pipeline: wgpu::RenderPipeline,
}

impl std::fmt::Debug for EffectPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EffectPipeline").finish_non_exhaustive()
    }
}

impl EffectPipeline {
    #[must_use]
    pub fn new(gpu: &Gpu, desc: &EffectPipelineDesc<'_>) -> Self {
        let device = &gpu.device;
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(desc.label),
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
        let texture_layout = (!desc.textures.is_empty()).then(|| {
            let entries: Vec<wgpu::BindGroupLayoutEntry> = desc
                .textures
                .iter()
                .enumerate()
                .flat_map(|(i, kind)| {
                    let view_dimension = match kind {
                        EffectTexture::D2 => wgpu::TextureViewDimension::D2,
                        EffectTexture::Cube => wgpu::TextureViewDimension::Cube,
                    };
                    [
                        wgpu::BindGroupLayoutEntry {
                            binding: 2 * i as u32,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2 * i as u32 + 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ]
                })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(desc.label),
                entries: &entries,
            })
        });
        let mut layouts = vec![Some(&uniform_layout)];
        if let Some(t) = &texture_layout {
            layouts.push(Some(t));
        }
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(desc.label),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(desc.label),
            source: wgpu::ShaderSource::Wgsl(desc.wgsl.into()),
        });
        let attributes: Vec<[wgpu::VertexAttribute; 1]> = desc
            .attributes
            .iter()
            .enumerate()
            .map(|(i, format)| {
                [wgpu::VertexAttribute {
                    format: *format,
                    offset: 0,
                    shader_location: i as u32,
                }]
            })
            .collect();
        let buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = attributes
            .iter()
            .map(|attributes| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: attributes[0].format.size(),
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes,
                })
            })
            .collect();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(desc.label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(desc.vertex_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                // Babylon's left-handed scene: front faces wind clockwise.
                front_face: wgpu::FrontFace::Cw,
                cull_mode: desc.cull.then_some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(desc.depth_write),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 0,
                    slope_scale: desc.depth_bias,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(desc.fragment_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: desc.color_format,
                    blend: desc.blend.state(),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            uniform_layout,
            texture_layout,
            pipeline,
        }
    }

    /// The textures' bind group: one view and sampler per texture of the
    /// description, in order.
    ///
    /// # Panics
    /// When the pipeline samples no textures.
    #[must_use]
    pub fn texture_bind_group(&self, gpu: &Gpu, textures: &[(&wgpu::TextureView, &wgpu::Sampler)]) -> wgpu::BindGroup {
        let layout = self.texture_layout.as_ref().expect("the pipeline samples textures");
        let entries: Vec<wgpu::BindGroupEntry<'_>> = textures
            .iter()
            .enumerate()
            .flat_map(|(i, (view, sampler))| {
                [
                    wgpu::BindGroupEntry {
                        binding: 2 * i as u32,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2 * i as u32 + 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ]
            })
            .collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effect textures"),
            layout,
            entries: &entries,
        })
    }
}

/// A uniform block and its bind group.
pub struct EffectUniforms {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl std::fmt::Debug for EffectUniforms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EffectUniforms").finish_non_exhaustive()
    }
}

impl EffectUniforms {
    /// A block of `size` bytes for `pipeline`.
    #[must_use]
    pub fn new(gpu: &Gpu, pipeline: &EffectPipeline, size: usize) -> Self {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("effect uniforms"),
            size: size as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effect uniforms"),
            layout: &pipeline.uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self { buffer, bind_group }
    }

    /// Writes the block.
    pub fn write(&self, gpu: &Gpu, bytes: &[u8]) {
        gpu.queue.write_buffer(&self.buffer, 0, bytes);
    }
}

/// A mesh on the GPU: one buffer per attribute and the triangles.
pub struct EffectMesh {
    attributes: Vec<wgpu::Buffer>,
    sizes: Vec<usize>,
    indices: wgpu::Buffer,
    index_count: u32,
}

impl std::fmt::Debug for EffectMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EffectMesh")
            .field("index_count", &self.index_count)
            .finish_non_exhaustive()
    }
}

impl EffectMesh {
    /// Uploads the attributes (f32 each) and the triangles.
    #[must_use]
    pub fn new(gpu: &Gpu, label: &str, attributes: &[&[f32]], indices: &[u32]) -> Self {
        let device = &gpu.device;
        let buffers = attributes
            .iter()
            .map(|data| {
                // An empty buffer cannot be bound: keep one value.
                let data: &[f32] = if data.is_empty() { &[0.0] } else { data };
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(data),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                })
            })
            .collect();
        let index_data: &[u32] = if indices.is_empty() { &[0] } else { indices };
        Self {
            attributes: buffers,
            sizes: attributes.iter().map(|a| a.len()).collect(),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(index_data),
                usage: wgpu::BufferUsages::INDEX,
            }),
            index_count: indices.len() as u32,
        }
    }

    /// Rewrites attribute `i` in place; false (nothing written) when its
    /// length changed, so the caller makes a new mesh.
    pub fn write_attribute(&self, gpu: &Gpu, i: usize, data: &[f32]) -> bool {
        if self.sizes.get(i) != Some(&data.len()) {
            return false;
        }
        if !data.is_empty() {
            gpu.queue
                .write_buffer(&self.attributes[i], 0, bytemuck::cast_slice(data));
        }
        true
    }

    /// Draws the mesh with `pipeline`, its uniforms and textures.
    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &EffectPipeline,
        uniforms: &EffectUniforms,
        textures: Option<&wgpu::BindGroup>,
    ) {
        if self.index_count == 0 {
            return;
        }
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, &uniforms.bind_group, &[]);
        if let Some(textures) = textures {
            pass.set_bind_group(1, textures, &[]);
        }
        for (i, buffer) in self.attributes.iter().enumerate() {
            pass.set_vertex_buffer(i as u32, buffer.slice(..));
        }
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

/// A `RawTexture.CreateRGBATexture` without mipmaps: RGBA8 bytes, row 0
/// at v 0, clamped, sampled bilinear (or nearest).
pub struct RawRgbaTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub width: u32,
    pub height: u32,
}

impl std::fmt::Debug for RawRgbaTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawRgbaTexture")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl RawRgbaTexture {
    /// Uploads `bytes` (`width * height * 4`).
    #[must_use]
    pub fn new(gpu: &Gpu, label: &str, width: u32, height: u32, bytes: &[u8], linear: bool) -> Self {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let filter = if linear {
            wgpu::FilterMode::Linear
        } else {
            wgpu::FilterMode::Nearest
        };
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let raw = Self {
            texture,
            view,
            sampler,
            width,
            height,
        };
        raw.update(gpu, bytes);
        raw
    }

    /// `RawTexture.update`: rewrites every texel.
    pub fn update(&self, gpu: &Gpu, bytes: &[u8]) {
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * self.width),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }
}

/// The 4x4 ordered dither, the noise and the GLSL `mod` the effects'
/// shaders share, in WGSL (prepended to their shaders).
pub const EFFECT_COMMON_WGSL: &str = r"
fn glsl_mod2(x: vec2f, y: f32) -> vec2f {
    return x - y * floor(x / y);
}
fn bayer4(p: vec2f) -> f32 {
    let q = glsl_mod2(floor(p), 4.0);
    let i = i32(q.x + q.y * 4.0);
    var m = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    return (m[clamp(i, 0, 15)] + 0.5) / 16.0;
}
fn effect_hash(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}
fn effect_noise(p: vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(effect_hash(i), effect_hash(i + vec2f(1.0, 0.0)), f.x),
        mix(effect_hash(i + vec2f(0.0, 1.0)), effect_hash(i + vec2f(1.0, 1.0)), f.x),
        f.y,
    );
}
";

/// A plain depth target for the effects' GPU tests.
#[cfg(test)]
pub(crate) fn test_depth(gpu: &Gpu, width: u32, height: u32) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("test depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Parses and validates WGSL (the effects' shaders and snippets).
#[cfg(test)]
pub(crate) fn validate_wgsl(source: &str) {
    let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("validates");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_effect_shaders_validate() {
        let common = |s: &str| format!("{EFFECT_COMMON_WGSL}{s}");
        validate_wgsl(&common(crate::effects::low_mist::LOW_MIST_WGSL));
        validate_wgsl(&common(crate::effects::smoke_plumes::SMOKE_PLUMES_WGSL));
        validate_wgsl(crate::effects::light_shafts::LIGHT_SHAFTS_WGSL);
        validate_wgsl(crate::effects::searchlight::SEARCHLIGHT_WGSL);
        validate_wgsl(&common(crate::effects::glow_marker::GLOW_MARKER_WGSL));
    }
}
