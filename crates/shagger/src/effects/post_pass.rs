//! Building blocks the full-screen passes share (SHAGGER only; in SHAG each
//! is a Babylon `PostProcess`): targets, pipelines, bind group layout
//! entries and the one-triangle draw.

use crate::rendering::camera::Camera;
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HdrTarget;

/// What a pass in the chain reads: the scene (its depth and size), the
/// colour coming in (the scene's or the previous pass's) and the view.
#[derive(Clone, Copy)]
pub struct PassInput<'a> {
    pub hdr: &'a HdrTarget,
    pub source: &'a wgpu::TextureView,
    pub camera: &'a Camera,
}

impl<'a> PassInput<'a> {
    /// The scene's own colour as the source.
    #[must_use]
    pub fn scene(hdr: &'a HdrTarget, camera: &'a Camera) -> Self {
        Self {
            hdr,
            source: &hdr.color,
            camera,
        }
    }

    /// The same scene with another source (the previous pass's output).
    #[must_use]
    pub fn with_source(self, source: &'a wgpu::TextureView) -> Self {
        Self { source, ..self }
    }
}

/// A colour target of `size` the next pass can sample.
pub(crate) fn render_target(
    gpu: &Gpu,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    render_target_on(&gpu.device, label, size, format)
}

pub(crate) fn render_target_on(
    device: &wgpu::Device,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// A 1x1 texture of one value, bound where a pass reads nothing.
pub(crate) fn blank_texture(gpu: &Gpu, label: &str, format: wgpu::TextureFormat, texel: &[u8]) -> wgpu::TextureView {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        texture.as_image_copy(),
        texel,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texel.len() as u32),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) fn sampler_entry(binding: u32, filtering: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(if filtering {
            wgpu::SamplerBindingType::Filtering
        } else {
            wgpu::SamplerBindingType::NonFiltering
        }),
        count: None,
    }
}

/// A clamped sampler, bilinear or nearest.
pub(crate) fn clamp_sampler(gpu: &Gpu, label: &str, linear: bool) -> wgpu::Sampler {
    let filter = if linear {
        wgpu::FilterMode::Linear
    } else {
        wgpu::FilterMode::Nearest
    };
    gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        mag_filter: filter,
        min_filter: filter,
        ..wgpu::SamplerDescriptor::default()
    })
}

pub(crate) fn uniform_buffer(gpu: &Gpu, label: &str, size: usize) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A full-screen pipeline: `vs_main` draws one triangle, `entry` shades it
/// into one `format` target, no blending.
pub(crate) fn fullscreen_pipeline(
    gpu: &Gpu,
    label: &str,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let device = &gpu.device;
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// One full-screen triangle into `target`, cleared first.
pub(crate) fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

/// Bind group entries in binding order: buffers, views and samplers.
pub(crate) enum Bind<'a> {
    Buffer(&'a wgpu::Buffer),
    View(&'a wgpu::TextureView),
    Sampler(&'a wgpu::Sampler),
}

pub(crate) fn bind_group(
    gpu: &Gpu,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, Bind<'_>)],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, b)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match b {
                Bind::Buffer(buffer) => buffer.as_entire_binding(),
                Bind::View(view) => wgpu::BindingResource::TextureView(view),
                Bind::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
            },
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

#[cfg(test)]
pub(crate) mod test_frames {
    //! A cleared scene through a pass and image processing, for the passes' GPU tests.

    use super::*;
    use crate::babylon::post_processes::image_processing_post_process::{
        ImageProcessingConfiguration, ImageProcessingPostProcess,
    };
    use crate::rendering::offscreen::{output_texture, read_back};

    pub(crate) const SIZE: (u32, u32) = (64, 48);

    /// A scene of one colour with every pixel at depth `depth` (1: sky).
    pub(crate) fn scene(gpu: &Gpu, clear: wgpu::Color, depth: f32) -> (HdrTarget, wgpu::CommandEncoder) {
        let hdr = HdrTarget::new(gpu, SIZE.0, SIZE.1);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &hdr.color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &hdr.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(depth),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }));
        (hdr, encoder)
    }

    /// Image processes `painted` (or the scene) and returns the mean RGB, 0-255.
    pub(crate) fn finish(
        gpu: &Gpu,
        hdr: &HdrTarget,
        mut encoder: wgpu::CommandEncoder,
        painted: Option<&wgpu::TextureView>,
    ) -> [f64; 3] {
        let post = ImageProcessingPostProcess::new(gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let out = output_texture(gpu, SIZE.0, SIZE.1);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        hdr.resolve_through(
            gpu,
            &mut encoder,
            &post,
            &ImageProcessingConfiguration::default(),
            painted,
            &view,
        );
        let rgba = read_back(gpu, encoder, &out, SIZE.0, SIZE.1);
        let mut sum = [0.0; 3];
        for p in rgba.as_chunks::<4>().0 {
            for c in 0..3 {
                sum[c] += f64::from(p[c]);
            }
        }
        sum.map(|s| s / f64::from(SIZE.0 * SIZE.1))
    }

    pub(crate) fn grey(v: f64) -> wgpu::Color {
        wgpu::Color {
            r: v,
            g: v,
            b: v,
            a: 1.0,
        }
    }

    pub(crate) fn close(a: [f64; 3], b: [f64; 3], tolerance: f64) -> bool {
        (0..3).all(|c| (a[c] - b[c]).abs() <= tolerance)
    }

    /// Parses and validates a shader; the size of its `Uniforms` struct.
    pub(crate) fn validate(source: &str) -> usize {
        let module = wgpu::naga::front::wgsl::parse_str(source).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
        module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Uniforms"))
            .map(|(_, t)| t.inner.size(module.to_ctx()) as usize)
            .expect("Uniforms")
    }
}
