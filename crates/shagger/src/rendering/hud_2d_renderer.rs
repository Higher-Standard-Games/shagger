//! Puts a [`Hud2d`] frame on the output after image processing: one
//! pipeline, the glyph atlas as an R8 texture, straight alpha blending.
//!
//! Renderers can share one atlas texture ([`Hud2dRenderer::sharing_atlas`])
//! and draw part of a frame ([`Hud2dRenderer::draw_range`]), so a program
//! that draws its batch in layers keeps one copy of the atlas on the GPU.
//! Only the atlas rows that changed are uploaded.

use wgpu::util::DeviceExt;

use super::gpu::Gpu;
use crate::ui::hud_2d::{Hud2d, HudBatch, HudImage, HudVertex};

pub struct Hud2dRenderer {
    pipeline: wgpu::RenderPipeline,
    /// Draws [`Hud2d::image`] batches: the image's colour times the
    /// vertex colour. Not SHAG's.
    image_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Each [`HudImage`]'s bind group, by its number.
    images: Vec<wgpu::BindGroup>,
    /// The frame's texture switches ([`Hud2d::batches`]).
    batches: Vec<HudBatch>,
    screen: wgpu::Buffer,
    atlas: wgpu::Texture,
    atlas_size: u32,
    /// What this renderer last uploaded into `atlas`
    /// ([`crate::ui::glyph_atlas::GlyphAtlas::sync_point`]); none before
    /// the first upload.
    atlas_synced: Option<(u64, u32)>,
    bind_group: wgpu::BindGroup,
    /// The frame's vertices, then its indices, in one buffer: one upload a
    /// frame instead of two (each upload stages through a buffer of its
    /// own).
    geometry: wgpu::Buffer,
    geometry_capacity: usize,
    /// Where the indices start in `geometry`, in bytes.
    index_offset: u64,
    index_count: u32,
    /// The screen size last uploaded.
    screen_size: [f32; 2],
}

fn buffer(gpu: &Gpu, usage: wgpu::BufferUsages, bytes: u64) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hud 2d"),
        size: bytes.max(16),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Hud2dRenderer {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat, atlas_size: u32) -> Self {
        let atlas = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hud 2d atlas"),
            size: wgpu::Extent3d {
                width: atlas_size,
                height: atlas_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        Self::with_atlas_texture(gpu, color_format, atlas, atlas_size)
    }

    /// A renderer drawing with `other`'s atlas texture instead of a copy of
    /// its own: for a second batch from the same [`Hud2d`] (a layer, the
    /// chrome over a page). Whichever renderer prepares after the atlas
    /// changed uploads the new rows. Not SHAG's.
    #[must_use]
    pub fn sharing_atlas(gpu: &Gpu, color_format: wgpu::TextureFormat, other: &Self) -> Self {
        let mut renderer = Self::with_atlas_texture(gpu, color_format, other.atlas.clone(), other.atlas_size);
        renderer.atlas_synced = other.atlas_synced;
        renderer
    }

    fn with_atlas_texture(gpu: &Gpu, color_format: wgpu::TextureFormat, atlas: wgpu::Texture, atlas_size: u32) -> Self {
        let device = &gpu.device;
        let screen = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hud 2d screen"),
            contents: bytemuck::cast_slice(&[1.0f32, 1.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let view = atlas.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hud 2d atlas"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hud 2d"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hud 2d"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: screen.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud 2d"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hud 2d"),
            source: wgpu::ShaderSource::Wgsl(include_str!("hud_2d.wgsl").into()),
        });
        let attributes = HudVertex::ATTRIBUTES;
        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HudVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        })];
        let make_pipeline = |fragment: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hud 2d"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make_pipeline("fs_main");
        let image_pipeline = make_pipeline("fs_image");
        Self {
            pipeline,
            image_pipeline,
            layout,
            sampler,
            images: Vec::new(),
            batches: Vec::new(),
            screen,
            atlas,
            atlas_size,
            atlas_synced: None,
            bind_group,
            geometry: buffer(gpu, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX, 0),
            geometry_capacity: 0,
            index_offset: 0,
            index_count: 0,
            screen_size: [1.0, 1.0],
        }
    }

    /// Uploads an RGBA8 image (`width` by `height`, rows top down, straight
    /// alpha, in the display's gamma as CSS colours are) for
    /// [`Hud2d::image`]. Not SHAG's.
    pub fn add_image(&mut self, gpu: &Gpu, width: u32, height: u32, rgba: &[u8]) -> Result<HudImage, &'static str> {
        let limit = gpu.device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > limit || height > limit {
            return Err("image size out of range");
        }
        if (width as usize) * (height as usize) * 4 != rgba.len() {
            return Err("image bytes are not width by height RGBA8");
        }
        let texture = gpu.device.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("hud 2d image"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            rgba,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.images
            .push(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hud 2d image"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.screen.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            }));
        Ok(HudImage(self.images.len() - 1))
    }

    /// Uploads the frame (and the atlas when it changed).
    pub fn prepare(&mut self, gpu: &Gpu, hud: &mut Hud2d) {
        if hud.target != self.screen_size {
            self.screen_size = hud.target;
            gpu.queue.write_buffer(
                &self.screen,
                0,
                bytemuck::cast_slice(&[hud.target[0], hud.target[1], 0.0f32, 0.0]),
            );
        }
        if hud.atlas.dirty && hud.atlas.size == self.atlas_size {
            // Only the rows that changed since this renderer's last upload:
            // a new glyph costs its shelf, not the whole atlas.
            let rows = hud.atlas.rows_since(self.atlas_synced);
            if !rows.is_empty() {
                let size = self.atlas_size;
                let from = (rows.start * size) as usize;
                let to = (rows.end * size) as usize;
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.atlas,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: rows.start,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &hud.atlas.pixels[from..to],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size),
                        rows_per_image: Some(rows.len() as u32),
                    },
                    wgpu::Extent3d {
                        width: size,
                        height: rows.len() as u32,
                        depth_or_array_layers: 1,
                    },
                );
            }
            self.atlas_synced = Some(hud.atlas.sync_point());
            hud.atlas.dirty = false;
        }
        // Vertices, then the indices at a 4-byte boundary, written straight
        // into the upload's staging memory (no copy of the frame here).
        let vertex_bytes: &[u8] = bytemuck::cast_slice(&hud.vertices);
        let index_bytes: &[u8] = bytemuck::cast_slice(&hud.indices);
        let index_offset = vertex_bytes.len().next_multiple_of(4);
        // `write_buffer` takes whole multiples of 4 bytes.
        let total = (index_offset + index_bytes.len()).next_multiple_of(4);
        // Grow to the next power of two; shrink when a frame needs under a
        // quarter, so one heavy frame does not keep its buffer forever.
        let wanted = total.next_power_of_two().max(1024);
        if total > self.geometry_capacity || wanted * 4 <= self.geometry_capacity {
            self.geometry_capacity = wanted;
            self.geometry = buffer(
                gpu,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
                self.geometry_capacity as u64,
            );
        }
        if !hud.indices.is_empty()
            && let Some(size) = wgpu::BufferSize::new(total as u64)
            && let Some(mut view) = gpu.queue.write_buffer_with(&self.geometry, 0, size)
        {
            view.slice(..vertex_bytes.len()).copy_from_slice(vertex_bytes);
            view.slice(vertex_bytes.len()..index_offset).fill(0);
            view.slice(index_offset..index_offset + index_bytes.len())
                .copy_from_slice(index_bytes);
            view.slice(index_offset + index_bytes.len()..).fill(0);
        }
        self.index_offset = index_offset as u64;
        self.index_count = hud.indices.len() as u32;
        self.batches.clear();
        self.batches.extend_from_slice(&hud.batches);
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, 0..self.index_count);
    }

    /// How many indices the prepared frame has. Not SHAG's.
    #[must_use]
    pub fn index_count(&self) -> u32 {
        self.index_count
    }

    /// Draws indices `range` of the prepared frame (the whole frame is
    /// `0..index_count()`), for a batch drawn in pieces with other things
    /// between them. Not SHAG's.
    pub fn draw_range(&self, pass: &mut wgpu::RenderPass<'_>, range: std::ops::Range<u32>) {
        let first = range.start.min(self.index_count);
        let last = range.end.min(self.index_count);
        if first >= last {
            return;
        }
        pass.set_vertex_buffer(0, self.geometry.slice(..self.index_offset));
        pass.set_index_buffer(self.geometry.slice(self.index_offset..), wgpu::IndexFormat::Uint32);
        // Runs between texture switches: the atlas until the first.
        let mut start = 0;
        let mut image = None;
        let mut bound: Option<Option<HudImage>> = None;
        for batch in self.batches.iter().chain(std::iter::once(&HudBatch {
            first_index: self.index_count,
            image: None,
        })) {
            let end = batch.first_index.min(last);
            let begin = start.max(first);
            if end > begin {
                let group = image.and_then(|HudImage(i)| self.images.get(i));
                if image.is_none() || group.is_some() {
                    if bound != Some(image) {
                        pass.set_pipeline(if image.is_some() {
                            &self.image_pipeline
                        } else {
                            &self.pipeline
                        });
                        pass.set_bind_group(0, group.unwrap_or(&self.bind_group), &[]);
                        bound = Some(image);
                    }
                    pass.draw_indexed(begin..end, 0, 0..1);
                }
            }
            start = start.max(end);
            image = batch.image;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_images_between_atlas_runs() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let format = crate::rendering::offscreen::OFFSCREEN_FORMAT;
        let mut renderer = Hud2dRenderer::new(&gpu, format, 1024);
        // Left half blue, right half half-transparent red.
        let image = renderer
            .add_image(&gpu, 2, 1, &[0, 0, 255, 255, 255, 0, 0, 128])
            .unwrap();
        assert!(renderer.add_image(&gpu, 2, 2, &[0; 4]).is_err());
        let mut hud = Hud2d::new();
        hud.begin(16.0, 4.0, 1.0);
        hud.rect(0.0, 0.0, 4.0, 4.0, [0.0, 1.0, 0.0, 1.0]);
        hud.image(image, 4.0, 0.0, 8.0, 4.0, [0.0; 2], [1.0; 2], [1.0; 4]);
        hud.rect(12.0, 0.0, 4.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
        renderer.prepare(&gpu, &mut hud);
        let rgba =
            crate::rendering::offscreen::render_encoded_to_rgba(&gpu, 16, 4, wgpu::Color::BLACK, |encoder, view| {
                let mut pass = crate::rendering::offscreen::begin_ui_pass(encoder, view);
                renderer.draw(&mut pass);
            });
        let px = |x: usize| [rgba[(16 + x) * 4], rgba[(16 + x) * 4 + 1], rgba[(16 + x) * 4 + 2]];
        assert_eq!(px(1), [0, 255, 0]);
        // Filtered between its two texels: blue at the left end, red at the
        // right.
        assert_eq!(px(4), [0, 0, 255]);
        let red = px(11);
        assert!(red[0].abs_diff(128) <= 2 && red[1] == 0 && red[2] == 0, "{red:?}");
        assert_eq!(px(14), [255, 255, 255]);
    }

    /// A glyph added after the first upload reaches a renderer sharing the
    /// atlas texture, through a partial upload, and a range draws only its
    /// own quads.
    #[test]
    fn shared_atlas_takes_new_rows_and_ranges_draw_parts() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let format = crate::rendering::offscreen::OFFSCREEN_FORMAT;
        let mut first = Hud2dRenderer::new(&gpu, format, 64);
        let mut hud = Hud2d::with_atlas(64);
        hud.begin(16.0, 4.0, 1.0);
        first.prepare(&gpu, &mut hud);
        let mut second = Hud2dRenderer::sharing_atlas(&gpu, format, &first);
        // A solid 8 by 8 "glyph" lands on a new shelf, below the white block.
        let glyph = hud.atlas.insert((0, 1, 8), 0, 0, 60, 8, &[255; 480]).unwrap();
        let glyph = hud.atlas.insert((0, 2, 8), 0, 0, 8, 8, &[255; 64]).unwrap_or(glyph);
        assert!(glyph.rect[1] > 0);
        let uv = [(glyph.rect[0] as f32 + 4.0) / 64.0, (glyph.rect[1] as f32 + 4.0) / 64.0];
        hud.begin(16.0, 4.0, 1.0);
        let quad = |hud: &mut Hud2d, x: f32, color: [f32; 4]| {
            let base = hud.vertices.len() as u32;
            for (px, py) in [(x, 0.0), (x + 4.0, 0.0), (x, 4.0), (x + 4.0, 4.0)] {
                hud.vertices.push(HudVertex::new([px, py], uv, color));
            }
            hud.indices
                .extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
        };
        quad(&mut hud, 0.0, [1.0, 0.0, 0.0, 1.0]);
        quad(&mut hud, 8.0, [0.0, 0.0, 1.0, 1.0]);
        second.prepare(&gpu, &mut hud);
        assert!(!hud.atlas.dirty);
        let rgba =
            crate::rendering::offscreen::render_encoded_to_rgba(&gpu, 16, 4, wgpu::Color::BLACK, |encoder, view| {
                let mut pass = crate::rendering::offscreen::begin_ui_pass(encoder, view);
                second.draw_range(&mut pass, 6..12);
            });
        let px = |x: usize| [rgba[(16 + x) * 4], rgba[(16 + x) * 4 + 1], rgba[(16 + x) * 4 + 2]];
        assert_eq!(px(1), [0, 0, 0], "outside the range");
        assert_eq!(px(9), [0, 0, 255], "the new rows reached the shared texture");
        assert_eq!(second.index_count(), 12);
    }

    #[test]
    fn vertices_pack_to_20_bytes() {
        assert_eq!(std::mem::size_of::<HudVertex>(), 20);
        let v = HudVertex::new([1.5, -2.0], [0.25, 1.0], [1.0, 0.5, 0.0, 2.0]);
        assert_eq!(v.position, [1.5, -2.0]);
        assert!((v.uv()[0] - 0.25).abs() < 1e-4 && v.uv()[1] == 1.0);
        assert_eq!(v.color(), [1.0, 0.5, 0.0, 2.0]);
    }
}
