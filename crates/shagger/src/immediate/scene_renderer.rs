//! Independently written indexed/depth path; Bevy reference record: scene.rs. Retained textures,
//! meshes and GPU skinning were added after reviewing Bevy's mesh/skinning pipelines
//! (crates/bevy_pbr/src/render/{mesh,skin}.rs) for the buffer layout discussion; the lit path's
//! shadow and mirror passes after reviewing bevy_pbr's light/shadow passes
//! (crates/bevy_pbr/src/render/light.rs) and its multisampled main pass setup
//! (crates/bevy_core_pipeline). No code copied.
use crate::immediate::resources::{Command, Filter, Sampling, TextureHandle, Wrap};
use crate::immediate::scene::{Instance, Lighting, SkinnedVertex3d, Vertex3d};
use crate::immediate::{draw::Frame, resources::Texture};
use std::collections::HashMap;

/// Samples per pixel of the main scene pass.
const SAMPLES: u32 = 4;
/// Side of the sun's square shadow map.
const SHADOW_SIZE: u32 = 2048;
/// The mirror view is rendered at half resolution in a linear HDR format.
const MIRROR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes of the view uniform (`View` in scene.wgsl) and of the lights uniform (`Lights`).
const VIEW_BYTES: u64 = 112;
const LIGHT_BYTES: u64 = 64 + 64 + 32 * Lighting::MAX_POINT_LIGHTS as u64;

fn clamp_viewport(v: [f32; 4], target: [u32; 2]) -> [f32; 4] {
    let (tw, th) = (target[0] as f32, target[1] as f32);
    let x0 = v[0].clamp(0.0, tw);
    let y0 = v[1].clamp(0.0, th);
    let x1 = (v[0] + v[2]).clamp(x0, tw);
    let y1 = (v[1] + v[3]).clamp(y0, th);
    [x0, y0, x1 - x0, y1 - y0]
}
fn scissor(v: [f32; 4], target: [u32; 2]) -> [u32; 4] {
    let x = (v[0].floor() as u32).min(target[0]);
    let y = (v[1].floor() as u32).min(target[1]);
    let w = ((v[0] + v[2]).ceil() as u32).min(target[0]) - x;
    let h = ((v[1] + v[3]).ceil() as u32).min(target[1]) - y;
    [x, y, w, h]
}
/// Index of the sampler for a sampling mode in `SceneRenderer::samplers`.
fn sampler_slot(sampling: Sampling) -> usize {
    usize::from(sampling.wrap == Wrap::Repeat) * 2 + usize::from(sampling.filter == Filter::Nearest)
}
/// The lights uniform, laid out as `Lights` in scene.wgsl.
fn light_data(lighting: &Lighting, shadow: Option<(glam::Mat4, f32, f32)>) -> Vec<f32> {
    let mut data = vec![0.0f32; (LIGHT_BYTES / 4) as usize];
    let count = lighting.points.len().min(Lighting::MAX_POINT_LIGHTS);
    data[0..3].copy_from_slice(&lighting.sky);
    data[3] = lighting.exposure.max(0.0);
    data[4..7].copy_from_slice(&lighting.ground);
    data[7] = count as f32;
    data[8..11].copy_from_slice(&lighting.sun.direction);
    data[12..15].copy_from_slice(&lighting.sun.color);
    if let Some((matrix, texel, softness)) = shadow {
        data[11] = texel;
        data[15] = softness;
        data[16..32].copy_from_slice(&matrix.to_cols_array());
    }
    for (i, light) in lighting.points.iter().take(count).enumerate() {
        let at = 32 + i * 8;
        data[at..at + 3].copy_from_slice(&light.position);
        data[at + 3] = light.range;
        data[at + 4..at + 7].copy_from_slice(&light.color);
    }
    data
}

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    skinned: bool,
}
struct GrowingBuffer {
    buffer: wgpu::Buffer,
    capacity: usize,
    usage: wgpu::BufferUsages,
    label: &'static str,
}
impl GrowingBuffer {
    fn new(device: &wgpu::Device, capacity: usize, usage: wgpu::BufferUsages, label: &'static str) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: capacity as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            capacity,
            usage,
            label,
        }
    }
    /// Writes `bytes`, reallocating first when they do not fit; true when reallocated.
    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> bool {
        let grown = bytes.len() > self.capacity;
        if grown {
            *self = Self::new(device, bytes.len().next_power_of_two(), self.usage, self.label);
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        grown
    }
}
/// One uploaded texture: its view and the sampler slot it was uploaded with.
struct GpuTexture {
    view: wgpu::TextureView,
    sampler: usize,
}
/// Static and skinned variants of one pipeline.
struct Pipelines {
    static_mesh: wgpu::RenderPipeline,
    skinned: wgpu::RenderPipeline,
}
impl Pipelines {
    fn pick(&self, skinned: bool) -> &wgpu::RenderPipeline {
        if skinned { &self.skinned } else { &self.static_mesh }
    }
}
/// Which view bind group a pass uses: each binds the textures that pass does not render into.
#[derive(Clone, Copy)]
enum PassKind {
    Main,
    Mirror,
    Shadow,
}

pub(crate) struct SceneRenderer {
    main: Pipelines,
    /// Translucent draws (tint alpha below 1), after every opaque one.
    blend: Pipelines,
    /// Inverted-hull ink outlines: front faces culled, vertices pushed out along their normals.
    outline: Pipelines,
    mirror: Pipelines,
    shadow: Pipelines,
    view_layout: wgpu::BindGroupLayout,
    material_layout: wgpu::BindGroupLayout,
    /// View uniforms of the main, mirror and shadow passes.
    uniforms: [wgpu::Buffer; 3],
    lights: wgpu::Buffer,
    palettes: GrowingBuffer,
    /// Main, mirror and shadow pass view bind groups (`rebuild_view_binds`).
    view_binds: Vec<wgpu::BindGroup>,
    vertices: GrowingBuffer,
    indices: GrowingBuffer,
    instances: GrowingBuffer,
    samplers: [wgpu::Sampler; 4],
    comparison: wgpu::Sampler,
    clamp_linear: wgpu::Sampler,
    white: wgpu::TextureView,
    flat_normal: wgpu::TextureView,
    dummy_depth: wgpu::TextureView,
    dummy_mirror: wgpu::TextureView,
    textures: HashMap<u32, GpuTexture>,
    /// Material bind groups by (albedo, normal map) handle; 0 is the default texture.
    materials: HashMap<(u32, u32), wgpu::BindGroup>,
    meshes: HashMap<u32, GpuMesh>,
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    format: wgpu::TextureFormat,
    target: [u32; 2],
    /// Created the first time a scene asks for shadows or a mirror.
    shadow_map: Option<wgpu::TextureView>,
    mirror_target: Option<(wgpu::TextureView, wgpu::TextureView, [u32; 2])>,
}
impl SceneRenderer {
    fn texture(
        device: &wgpu::Device,
        label: &str,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        samples: u32,
        usage: wgpu::TextureUsages,
    ) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0].max(1),
                    height: size[1].max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
            .create_view(&Default::default())
    }
    fn targets(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        size: [u32; 2],
    ) -> (wgpu::TextureView, wgpu::TextureView) {
        (
            Self::texture(
                device,
                "shagr-scene-msaa",
                size,
                format,
                SAMPLES,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
            Self::texture(
                device,
                "shagr-scene-depth",
                size,
                wgpu::TextureFormat::Depth32Float,
                SAMPLES,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        )
    }
    /// Uploads every mip level of `texture`, sRGB-decoded unless it is marked linear.
    fn upload(device: &wgpu::Device, queue: &wgpu::Queue, texture: &Texture) -> wgpu::TextureView {
        let levels = texture.mip_levels();
        let gpu = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shagr-texture"),
            size: wgpu::Extent3d {
                width: texture.width(),
                height: texture.height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if texture.is_linear() {
                wgpu::TextureFormat::Rgba8Unorm
            } else {
                wgpu::TextureFormat::Rgba8UnormSrgb
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, image) in levels.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &gpu,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                image.rgba(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(image.width() * 4),
                    rows_per_image: Some(image.height()),
                },
                wgpu::Extent3d {
                    width: image.width(),
                    height: image.height(),
                    depth_or_array_layers: 1,
                },
            );
        }
        gpu.create_view(&Default::default())
    }
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("scene.wgsl"));
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let color_texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shagr-scene-view-layout"),
            entries: &[
                entry(0, both, uniform),
                entry(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(2, fragment, uniform),
                entry(
                    3,
                    fragment,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    4,
                    fragment,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                ),
                entry(5, fragment, color_texture),
                entry(
                    6,
                    fragment,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        });
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shagr-material-layout"),
            entries: &[
                entry(0, fragment, color_texture),
                entry(
                    1,
                    fragment,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(2, fragment, color_texture),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shagr-scene-layout"),
            bind_group_layouts: &[Some(&view_layout), Some(&material_layout)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shagr-shadow-layout"),
            bind_group_layouts: &[Some(&view_layout)],
            immediate_size: 0,
        });
        let static_attributes =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4];
        let skinned_attributes = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4, 4 => Uint16x4, 12 => Float32x4
        ];
        let instance_attributes = wgpu::vertex_attr_array![
            5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x2, 11 => Uint32x2, 13 => Float32x4
        ];
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Instance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &instance_attributes,
        };
        let static_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3d>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &static_attributes,
        };
        let skinned_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkinnedVertex3d>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &skinned_attributes,
        };
        #[derive(Clone, Copy)]
        enum Kind {
            Main,
            /// Translucent draws: alpha blended over everything opaque, depth tested only.
            Blend,
            Outline,
            Mirror,
            Shadow,
        }
        let pipeline = |label: &str, skinned: bool, kind: Kind| {
            let entry = match (kind, skinned) {
                (Kind::Outline, false) => "vs_static_outline",
                (Kind::Outline, true) => "vs_skinned_outline",
                (_, false) => "vs_static",
                (_, true) => "vs_skinned",
            };
            let vertex = if skinned {
                skinned_layout.clone()
            } else {
                static_layout.clone()
            };
            let target = match kind {
                Kind::Mirror => Some(MIRROR_FORMAT),
                Kind::Shadow => None,
                _ => Some(format),
            };
            let targets = [target.map(|format| wgpu::ColorTargetState {
                format,
                blend: Some(if matches!(kind, Kind::Blend) {
                    wgpu::BlendState::ALPHA_BLENDING
                } else {
                    wgpu::BlendState::REPLACE
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(if matches!(kind, Kind::Shadow) {
                    &shadow_layout
                } else {
                    &layout
                }),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    buffers: &[Some(vertex), Some(instance_layout.clone())],
                },
                fragment: (!matches!(kind, Kind::Shadow)).then(|| wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if matches!(kind, Kind::Outline) {
                        "fs_outline"
                    } else {
                        "fs_main"
                    }),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                // The outline is an inverted hull: only its back faces draw, as a rim.
                primitive: wgpu::PrimitiveState {
                    cull_mode: matches!(kind, Kind::Outline).then_some(wgpu::Face::Front),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(!matches!(kind, Kind::Blend)),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    // The hull sits a little behind the surface it rims so it never fights it;
                    // shadow casters sit a little behind themselves so lit faces never self-shadow.
                    bias: match kind {
                        Kind::Outline => wgpu::DepthBiasState {
                            constant: 4,
                            slope_scale: 2.0,
                            clamp: 0.0,
                        },
                        Kind::Shadow => wgpu::DepthBiasState {
                            constant: 2,
                            slope_scale: 2.5,
                            clamp: 0.0,
                        },
                        _ => Default::default(),
                    },
                }),
                multisample: wgpu::MultisampleState {
                    count: if matches!(kind, Kind::Main | Kind::Blend | Kind::Outline) {
                        SAMPLES
                    } else {
                        1
                    },
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let pipelines = |name: &str, kind| Pipelines {
            static_mesh: pipeline(&format!("shagr-scene-{name}-static"), false, kind),
            skinned: pipeline(&format!("shagr-scene-{name}-skinned"), true, kind),
        };
        let uniforms = ["main", "mirror", "shadow"].map(|name| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("shagr-scene-view-{name}")),
                size: VIEW_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let lights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shagr-scene-lights"),
            size: LIGHT_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let palettes = GrowingBuffer::new(device, 64 * 64, wgpu::BufferUsages::STORAGE, "shagr-scene-palettes");
        let samplers = [
            (Wrap::Clamp, Filter::Linear),
            (Wrap::Clamp, Filter::Nearest),
            (Wrap::Repeat, Filter::Linear),
            (Wrap::Repeat, Filter::Nearest),
        ]
        .map(|(wrap, filter)| {
            let address = match wrap {
                Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
                Wrap::Repeat => wgpu::AddressMode::Repeat,
            };
            let texel = match filter {
                Filter::Linear => wgpu::FilterMode::Linear,
                Filter::Nearest => wgpu::FilterMode::Nearest,
            };
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("shagr-sampler"),
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: texel,
                min_filter: texel,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            })
        });
        let comparison = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shagr-shadow-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let clamp_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shagr-mirror-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let white = Self::upload(device, queue, &Texture::solid(1, 1, [255; 4]).expect("1x1"));
        let flat_normal = Self::upload(
            device,
            queue,
            &Texture::solid(1, 1, [128, 128, 255, 255]).expect("1x1").linear(),
        );
        let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
        let dummy_depth = Self::texture(
            device,
            "shagr-no-shadow",
            [1, 1],
            wgpu::TextureFormat::Depth32Float,
            1,
            sampled,
        );
        let dummy_mirror = Self::texture(device, "shagr-no-mirror", [1, 1], MIRROR_FORMAT, 1, sampled);
        let (color, depth) = Self::targets(device, format, [width, height]);
        let mut renderer = Self {
            main: pipelines("main", Kind::Main),
            blend: pipelines("blend", Kind::Blend),
            outline: pipelines("outline", Kind::Outline),
            mirror: pipelines("mirror", Kind::Mirror),
            shadow: pipelines("shadow", Kind::Shadow),
            view_binds: Vec::new(),
            view_layout,
            material_layout,
            uniforms,
            lights,
            palettes,
            vertices: GrowingBuffer::new(device, 1024, wgpu::BufferUsages::VERTEX, "shagr-scene-vertices"),
            indices: GrowingBuffer::new(device, 1024, wgpu::BufferUsages::INDEX, "shagr-scene-indices"),
            instances: GrowingBuffer::new(device, 1024, wgpu::BufferUsages::VERTEX, "shagr-scene-instances"),
            samplers,
            comparison,
            clamp_linear,
            white,
            flat_normal,
            dummy_depth,
            dummy_mirror,
            textures: HashMap::new(),
            materials: HashMap::new(),
            meshes: HashMap::new(),
            color,
            depth,
            format,
            target: [width, height],
            shadow_map: None,
            mirror_target: None,
        };
        renderer.rebuild_view_binds(device);
        renderer
    }
    /// The three passes' view bind groups: every pass binds the textures it does not draw into.
    fn rebuild_view_binds(&mut self, device: &wgpu::Device) {
        let shadow = self.shadow_map.as_ref().unwrap_or(&self.dummy_depth);
        let mirror = self
            .mirror_target
            .as_ref()
            .map(|(view, _, _)| view)
            .unwrap_or(&self.dummy_mirror);
        let bind = |kind: PassKind| {
            let (uniform, shadow, mirror) = match kind {
                PassKind::Main => (&self.uniforms[0], shadow, mirror),
                PassKind::Mirror => (&self.uniforms[1], shadow, &self.dummy_mirror),
                PassKind::Shadow => (&self.uniforms[2], &self.dummy_depth, &self.dummy_mirror),
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shagr-scene-view"),
                layout: &self.view_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.palettes.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.lights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(shadow),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.comparison),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(mirror),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.clamp_linear),
                    },
                ],
            })
        };
        self.view_binds = vec![bind(PassKind::Main), bind(PassKind::Mirror), bind(PassKind::Shadow)];
    }
    /// The material bind group for an albedo and normal map pair, built on first use. None when
    /// a named texture is not uploaded (released, or never created).
    fn material(
        &mut self,
        device: &wgpu::Device,
        albedo: Option<TextureHandle>,
        normal: Option<TextureHandle>,
    ) -> Option<&wgpu::BindGroup> {
        let key = (albedo.map_or(0, |h| h.0), normal.map_or(0, |h| h.0));
        if !self.materials.contains_key(&key) {
            let (albedo_view, sampler) = match albedo {
                Some(TextureHandle(id)) => {
                    let t = self.textures.get(&id)?;
                    (&t.view, t.sampler)
                }
                None => (&self.white, 0),
            };
            let normal_view = match normal {
                Some(TextureHandle(id)) => &self.textures.get(&id)?.view,
                None => &self.flat_normal,
            };
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shagr-material"),
                layout: &self.material_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(albedo_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.samplers[sampler]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(normal_view),
                    },
                ],
            });
            self.materials.insert(key, bind);
        }
        self.materials.get(&key)
    }
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        (self.color, self.depth) = Self::targets(device, self.format, [width, height]);
        self.target = [width, height];
    }
    /// The view and sampler a 2D overlay batch samples: an uploaded texture, or plain white.
    pub(crate) fn overlay_texture(
        &self,
        handle: Option<crate::immediate::resources::TextureHandle>,
    ) -> (&wgpu::TextureView, &wgpu::Sampler) {
        match handle.and_then(|h| self.textures.get(&h.0)) {
            Some(t) => (&t.view, &self.samplers[t.sampler]),
            None => (&self.white, &self.samplers[0]),
        }
    }
    /// Creates and releases retained resources; runs before every frame, even unpresented ones.
    pub fn apply(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, commands: Vec<Command>) {
        for command in commands {
            match command {
                Command::Texture {
                    handle,
                    texture,
                    sampling,
                } => {
                    let view = Self::upload(device, queue, &texture);
                    self.textures.insert(
                        handle.0,
                        GpuTexture {
                            view,
                            sampler: sampler_slot(sampling),
                        },
                    );
                }
                Command::Mesh { id, vertices, indices } => {
                    self.meshes
                        .insert(id, Self::mesh(device, bytemuck::cast_slice(&vertices), &indices, false));
                }
                Command::SkinnedMesh { id, vertices, indices } => {
                    self.meshes
                        .insert(id, Self::mesh(device, bytemuck::cast_slice(&vertices), &indices, true));
                }
                Command::ReleaseTexture(handle) => {
                    self.textures.remove(&handle.0);
                    self.materials
                        .retain(|(albedo, normal), _| *albedo != handle.0 && *normal != handle.0);
                }
                Command::ReleaseMesh(id) => {
                    self.meshes.remove(&id);
                }
            }
        }
    }
    fn mesh(device: &wgpu::Device, vertices: &[u8], indices: &[u32], skinned: bool) -> GpuMesh {
        use wgpu::util::DeviceExt;
        GpuMesh {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shagr-mesh-vertices"),
                contents: vertices,
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shagr-mesh-indices"),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            index_count: indices.len() as u32,
            skinned,
        }
    }
    /// The view uniform, laid out as `View` in scene.wgsl.
    fn view_data(
        matrix: glam::Mat4,
        logical: [f32; 2],
        target_size: [f32; 2],
        eye: glam::Vec3,
        lit: bool,
        mirror: [f32; 4],
    ) -> [f32; 28] {
        let mut data = [0.0f32; 28];
        data[..16].copy_from_slice(&matrix.to_cols_array());
        data[16..18].copy_from_slice(&logical);
        data[18..20].copy_from_slice(&target_size);
        data[20..23].copy_from_slice(&eye.to_array());
        data[23] = f32::from(u8::from(lit));
        data[24..28].copy_from_slice(&mirror);
        data
    }
    /// Draws the frame's immediate geometry and opaque retained calls with one pipeline set,
    /// then, in the main pass (`outlines`), the translucent calls blended over them in
    /// submission order; the shadow and mirror passes leave translucent draws out. Material
    /// bind groups are prepared beforehand by `prepare_materials`.
    fn draw_all<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        frame: &Frame,
        pipelines: &'a Pipelines,
        outlines: bool,
        shadow: bool,
    ) {
        self.draw_calls(pass, frame, pipelines, outlines, shadow, false);
        if outlines {
            self.draw_calls(pass, frame, &self.blend, false, false, true);
        }
    }
    fn draw_calls<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        frame: &Frame,
        pipelines: &'a Pipelines,
        outlines: bool,
        shadow: bool,
        translucent: bool,
    ) {
        pass.set_vertex_buffer(1, self.instances.buffer.slice(..));
        if !translucent && !frame.scene.indices().is_empty() {
            pass.set_pipeline(&pipelines.static_mesh);
            if !shadow {
                pass.set_bind_group(1, self.materials.get(&(0, 0)), &[]);
            }
            pass.set_vertex_buffer(0, self.vertices.buffer.slice(..));
            pass.set_index_buffer(self.indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..frame.scene.indices().len() as u32, 0, 0..1);
        }
        for (number, call) in frame.scene.calls.iter().enumerate() {
            // A mesh released this frame, or a texture never uploaded, skips the draw.
            let Some(mesh) = self.meshes.get(&call.mesh) else {
                continue;
            };
            if mesh.skinned != call.skinned
                || (shadow && !call.casts_shadow)
                || (call.instance.tint[3] < 1.0) != translucent
            {
                continue;
            }
            if !shadow {
                let key = (call.texture.map_or(0, |h| h.0), call.normal_map.map_or(0, |h| h.0));
                let Some(material) = self.materials.get(&key) else {
                    continue;
                };
                pass.set_bind_group(1, material, &[]);
            }
            pass.set_pipeline(pipelines.pick(call.skinned));
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            let instance = number as u32 + 1;
            pass.draw_indexed(0..mesh.index_count, 0, instance..instance + 1);
            if outlines && call.instance.outline != 0 {
                pass.set_pipeline(self.outline.pick(call.skinned));
                pass.draw_indexed(0..mesh.index_count, 0, instance..instance + 1);
            }
        }
    }
    fn prepare_materials(&mut self, device: &wgpu::Device, frame: &Frame) {
        let _ = self.material(device, None, None);
        for call in &frame.scene.calls {
            let _ = self.material(device, call.texture, call.normal_map);
        }
    }
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        frame: &Frame,
        viewport: [f32; 4],
    ) -> bool {
        let Some(camera) = frame.scene.camera else {
            return false;
        };
        // Applications choose the scene rectangle; keep the GPU viewport/scissor inside the target.
        let viewport = clamp_viewport(viewport, self.target);
        let immediate = !frame.scene.indices().is_empty();
        if (!immediate && frame.scene.calls.is_empty()) || viewport[2] < 1.0 || viewport[3] < 1.0 {
            return false;
        }
        let lighting = frame.scene.lighting.as_ref();
        let shadow = lighting.and_then(|l| {
            let volume = l.shadow?;
            Some((
                volume.matrix(l.sun.direction)?,
                volume.radius * 2.0 / SHADOW_SIZE as f32,
                volume.softness,
            ))
        });
        let mirror = lighting.and(frame.scene.mirror);
        // Lazily created targets; the view bind groups follow them.
        let mut rebind = false;
        if shadow.is_some() && self.shadow_map.is_none() {
            self.shadow_map = Some(Self::texture(
                device,
                "shagr-shadow-map",
                [SHADOW_SIZE; 2],
                wgpu::TextureFormat::Depth32Float,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ));
            rebind = true;
        }
        let half = [self.target[0].div_ceil(2), self.target[1].div_ceil(2)];
        if mirror.is_some() && self.mirror_target.as_ref().is_none_or(|t| t.2 != half) {
            self.mirror_target = Some((
                Self::texture(
                    device,
                    "shagr-mirror",
                    half,
                    MIRROR_FORMAT,
                    1,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
                Self::texture(
                    device,
                    "shagr-mirror-depth",
                    half,
                    wgpu::TextureFormat::Depth32Float,
                    1,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                ),
                half,
            ));
            rebind = true;
        }
        self.vertices
            .write(device, queue, bytemuck::cast_slice(frame.scene.vertices()));
        self.indices
            .write(device, queue, bytemuck::cast_slice(frame.scene.indices()));
        // Instance 0 is the identity for immediate geometry; one more per retained draw.
        let instances: Vec<Instance> = std::iter::once(Instance::IDENTITY)
            .chain(frame.scene.calls.iter().map(|c| c.instance))
            .collect();
        self.instances.write(device, queue, bytemuck::cast_slice(&instances));
        // A storage binding may not be empty: keep one identity matrix when nothing is skinned.
        let palettes: &[[f32; 16]] = if frame.scene.palettes.is_empty() {
            &[Instance::IDENTITY.model.concat().try_into().expect("16 floats")]
        } else {
            &frame.scene.palettes
        };
        if self.palettes.write(device, queue, bytemuck::cast_slice(palettes)) {
            rebind = true;
        }
        if rebind {
            self.rebuild_view_binds(device);
        }
        self.prepare_materials(device, frame);
        // Outline widths are measured in the application's logical viewport, so a line keeps
        // its share of the window whatever the window's pixel size.
        let logical = [frame.scene.viewport.w.max(1.0), frame.scene.viewport.h.max(1.0)];
        let target_size = [half[0] as f32 * 2.0, half[1] as f32 * 2.0];
        let lit = lighting.is_some();
        let main_mirror = [
            mirror.map_or(0.0, |m| m.height),
            0.0,
            0.0,
            f32::from(u8::from(mirror.is_some())),
        ];
        let main = Self::view_data(camera.matrix, logical, target_size, camera.eye, lit, main_mirror);
        queue.write_buffer(&self.uniforms[0], 0, bytemuck::cast_slice(&main));
        if let Some(lighting) = lighting {
            queue.write_buffer(&self.lights, 0, bytemuck::cast_slice(&light_data(lighting, shadow)));
        }
        if let Some((matrix, _, _)) = shadow {
            let data = Self::view_data(matrix, logical, target_size, camera.eye, lit, [0.0; 4]);
            queue.write_buffer(&self.uniforms[2], 0, bytemuck::cast_slice(&data));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shagr-shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.shadow_map.as_ref().expect("created above"),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.view_binds[2], &[]);
            self.draw_all(&mut pass, frame, &self.shadow, false, true);
        }
        if let Some(plane) = mirror {
            let eye = glam::Vec3::from_array(plane.reflect(camera.eye.to_array()));
            let data = Self::view_data(
                camera.matrix * plane.matrix(),
                logical,
                target_size,
                eye,
                lit,
                [plane.height, plane.clearance.max(0.0), 1.0, 0.0],
            );
            queue.write_buffer(&self.uniforms[1], 0, bytemuck::cast_slice(&data));
            let (color, depth, _) = self.mirror_target.as_ref().expect("created above");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shagr-mirror"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let v = [
                viewport[0] * 0.5,
                viewport[1] * 0.5,
                viewport[2] * 0.5,
                viewport[3] * 0.5,
            ];
            let v = clamp_viewport(v, half);
            if v[2] >= 1.0 && v[3] >= 1.0 {
                pass.set_viewport(v[0], v[1], v[2], v[3], 0.0, 1.0);
                pass.set_bind_group(0, &self.view_binds[1], &[]);
                self.draw_all(&mut pass, frame, &self.mirror, false, false);
            }
        }
        let c = frame.clear;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shagr-scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color,
                resolve_target: Some(view),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: c[0] as f64,
                        g: c[1] as f64,
                        b: c[2] as f64,
                        a: c[3] as f64,
                    }),
                    store: wgpu::StoreOp::Discard,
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
        pass.set_viewport(viewport[0], viewport[1], viewport[2], viewport[3], 0.0, 1.0);
        let [x, y, w, h] = scissor(viewport, self.target);
        pass.set_scissor_rect(x, y, w, h);
        pass.set_bind_group(0, &self.view_binds[0], &[]);
        self.draw_all(&mut pass, frame, &self.main, true, false);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scene_rectangles_stay_inside_the_render_target() {
        let target = [800, 600];
        assert_eq!(
            clamp_viewport([10.0, 20.0, 300.0, 200.0], target),
            [10.0, 20.0, 300.0, 200.0]
        );
        let v = clamp_viewport([-50.0, 500.5, 1000.0, 400.0], target);
        assert_eq!(v, [0.0, 500.5, 800.0, 99.5]);
        assert_eq!(scissor(v, target), [0, 500, 800, 100]);
        let outside = clamp_viewport([900.0, 700.0, 50.0, 50.0], target);
        assert_eq!([outside[2], outside[3]], [0.0, 0.0]);
        assert_eq!(scissor(outside, target), [800, 600, 0, 0]);
    }
    #[test]
    fn every_sampling_mode_has_its_own_sampler_slot() {
        let mut seen = std::collections::HashSet::new();
        for wrap in [Wrap::Clamp, Wrap::Repeat] {
            for filter in [Filter::Linear, Filter::Nearest] {
                assert!(seen.insert(sampler_slot(Sampling { wrap, filter })));
            }
        }
        assert_eq!(seen.len(), 4);
        assert!(seen.iter().all(|s| *s < 4));
    }
    // The browser build of wgpu does not carry naga; native validation covers both.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_scene_shader_parses_and_validates() {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(include_str!("scene.wgsl"))
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(include_str!("scene.wgsl"))));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }
    #[test]
    fn lights_pack_into_the_shader_layout() {
        use crate::immediate::scene::PointLight;
        let lighting = Lighting {
            points: (0..40)
                .map(|i| PointLight {
                    position: [i as f32, 10.0, 0.0],
                    color: [1.0, 2.0, 3.0],
                    range: 30.0,
                })
                .collect(),
            exposure: 1.5,
            ..Default::default()
        };
        let data = light_data(&lighting, None);
        assert_eq!(data.len() * 4, LIGHT_BYTES as usize);
        assert_eq!(data[3], 1.5, "exposure");
        assert_eq!(data[7], 32.0, "point lights are capped");
        assert_eq!(data[11], 0.0, "no shadow texel size without shadows");
        let last = 32 + 31 * 8;
        assert_eq!(&data[last..last + 4], &[31.0, 10.0, 0.0, 30.0]);
        assert_eq!(&data[last + 4..last + 7], &[1.0, 2.0, 3.0]);
        let shadowed = light_data(&lighting, Some((glam::Mat4::IDENTITY, 0.03, 2.0)));
        assert_eq!((shadowed[11], shadowed[15], shadowed[16]), (0.03, 2.0, 1.0));
    }
}
