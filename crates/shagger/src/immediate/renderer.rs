//! Draws a [`Frame`]: its 3D scene, then its 2D overlay on top, into a
//! surface view a host hands over.
//!
//! Moved from SHAGR's `renderer` (Higher Standard Games, MIT, at 1778cc4).
//! The window, surface and device now belong to the host
//! ([`crate::host`]); what is left is the overlay pipeline and the frame
//! order. Its own note follows.
//!
//! Design references reviewed first: Bevy's bevy_render/src/renderer/mod.rs
//! (https://github.com/bevyengine/bevy), 2026-10-28: async adapter/device setup
//! and explicit feature/limit negotiation. This small renderer is independently written;
//! no Bevy implementation code is copied. See docs/research/012-foundation-evidence.md.

use super::scene_renderer::SceneRenderer;
use crate::host::canvas::{CanvasFit, CanvasLayout};
use crate::immediate::draw::{Frame, Rect, Vertex};
use crate::immediate::resources::Resources;
use crate::rendering::gpu::Gpu;

/// Draws frames for one surface format.
pub struct ImmediateRenderer {
    pipeline: wgpu::RenderPipeline,
    /// One texture and its sampler per overlay batch.
    overlay_layout: wgpu::BindGroupLayout,
    scene: SceneRenderer,
    buffer: wgpu::Buffer,
    capacity: usize,
    logical: [f32; 2],
    layout: CanvasLayout,
    size: [u32; 2],
}

impl ImmediateRenderer {
    /// A renderer drawing a logical canvas of `logical` units, laid out by
    /// `layout`, into views of `format`.
    #[must_use]
    pub fn new(gpu: &Gpu, format: wgpu::TextureFormat, logical: [f32; 2], layout: CanvasLayout) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::include_wgsl!("flat.wgsl"));
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x2,
            1 => Float32x2,
            2 => Float32x4,
            3 => Float32x4,
            4 => Float32x4,
            5 => Float32x4
        ];
        let overlay_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("immediate-overlay-texture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("immediate-overlay-layout"),
            bind_group_layouts: &[Some(&overlay_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("immediate-flat-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let capacity = 1024 * 1024;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("immediate-frame-vertices"),
            size: capacity as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scene = SceneRenderer::new(device, &gpu.queue, format, 1, 1);
        Self {
            pipeline,
            overlay_layout,
            scene,
            buffer,
            capacity,
            logical,
            layout,
            size: [1, 1],
        }
    }

    /// Where the logical canvas sits in a surface of `size` pixels.
    #[must_use]
    pub fn fit(&self, size: [u32; 2]) -> CanvasFit {
        #[expect(clippy::cast_precision_loss, reason = "surface sizes are small")]
        CanvasFit::new(self.layout, self.logical, [size[0] as f32, size[1] as f32])
    }

    /// The logical rectangle a surface of `size` pixels shows, for
    /// [`Frame::set_bounds`] before drawing.
    #[must_use]
    pub fn bounds(&self, size: [u32; 2]) -> Rect {
        let b = self.fit(size).bounds;
        Rect::new(b[0], b[1], b[2], b[3])
    }

    /// Creates and releases the retained resources `resources` has queued,
    /// even on frames that draw nothing.
    pub fn apply(&mut self, gpu: &Gpu, resources: &mut Resources) {
        self.scene.apply(&gpu.device, &gpu.queue, resources.take());
    }

    /// Applies `resources`, then draws `frame` into `view`, a surface of
    /// `size` pixels, and submits the work.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        view: &wgpu::TextureView,
        size: [u32; 2],
        frame: &Frame,
        resources: &mut Resources,
    ) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.record(gpu, &mut encoder, view, size, frame, resources);
        gpu.queue.submit(Some(encoder.finish()));
    }

    /// [`Self::render`] into an encoder of the caller's, which submits it.
    /// Resources and the overlay's vertices are written to the queue at
    /// once, so submit this encoder before recording another frame.
    pub fn record(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: [u32; 2],
        frame: &Frame,
        resources: &mut Resources,
    ) {
        let (device, queue) = (&gpu.device, &gpu.queue);
        self.apply(gpu, resources);
        if size[0] == 0 || size[1] == 0 {
            return;
        }
        if size != self.size {
            self.size = size;
            self.scene.resize(device, size[0], size[1]);
        }
        let bytes: &[u8] = bytemuck::cast_slice(&frame.vertices);
        if bytes.len() > self.capacity {
            self.capacity = bytes.len().next_power_of_two();
            // Contents are written below; no zero-filled staging allocation is needed.
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("immediate-grown-frame-vertices"),
                size: self.capacity as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        let fit = self.fit(size);
        let v = fit.fitted;
        let r = frame.scene.viewport;
        let world_view = [
            v[0] + r.x / self.logical[0] * v[2],
            v[1] + r.y / self.logical[1] * v[3],
            r.w / self.logical[0] * v[2],
            r.h / self.logical[1] * v[3],
        ];
        let has_scene = self.scene.render(device, queue, encoder, view, frame, world_view);
        {
            let c = frame.clear;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("immediate-frame"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: if has_scene {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color {
                                r: f64::from(c[0]),
                                g: f64::from(c[1]),
                                b: f64::from(c[2]),
                                a: f64::from(c[3]),
                            })
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            let drawn = fit.drawn;
            pass.set_viewport(drawn[0], drawn[1], drawn[2], drawn[3], 0.0, 1.0);
            if !frame.vertices.is_empty() {
                pass.set_pipeline(&self.pipeline);
                pass.set_vertex_buffer(0, self.buffer.slice(..));
                #[expect(clippy::cast_possible_truncation, reason = "vertex counts fit a draw call")]
                let total = frame.vertices.len() as u32;
                for (i, batch) in frame.batches.iter().enumerate() {
                    let end = frame.batches.get(i + 1).map_or(total, |next| next.start);
                    if end <= batch.start {
                        continue;
                    }
                    let (view, sampler) = self.scene.overlay_texture(batch.texture);
                    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("immediate-overlay-batch"),
                        layout: &self.overlay_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                        ],
                    });
                    pass.set_bind_group(0, &bind, &[]);
                    pass.draw(batch.start..end, 0..1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::immediate::scene::{Camera3d, Mesh3d, Transform3d};
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_encoded_to_rgba};

    #[test]
    fn the_scene_draws_under_the_overlay_inside_the_fitted_canvas() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        // A 2:1 canvas letterboxed into a square: bands above and below,
        // which the scene stays out of.
        let mut renderer = ImmediateRenderer::new(&gpu, OFFSCREEN_FORMAT, [64.0, 32.0], CanvasLayout::Letterbox);
        let mut resources = Resources::default();
        let mut frame = Frame::new([64.0, 32.0]);
        frame.set_bounds(renderer.bounds([64, 64]));
        frame.scene.viewport = Rect::new(0.0, 0.0, 64.0, 32.0);
        frame.scene.camera = Camera3d::perspective([0.0, 0.0, 3.0], [0.0; 3], 1.0, 2.0, [0.1, 10.0]);
        let mut wall = Mesh3d::default();
        wall.quad(
            [[-9.0, -9.0, 0.0], [9.0, -9.0, 0.0], [9.0, 9.0, 0.0], [-9.0, 9.0, 0.0]],
            [0.0, 1.0, 0.0, 1.0],
        );
        frame.scene.draw(&wall, Transform3d::default());
        frame.rect(Rect::new(0.0, 0.0, 16.0, 32.0), [1.0, 0.0, 0.0, 1.0]);
        let rgba = render_encoded_to_rgba(&gpu, 64, 64, wgpu::Color::BLUE, |encoder, view| {
            renderer.record(&gpu, encoder, view, [64, 64], &frame, &mut resources);
        });
        let at = |x: usize, y: usize| &rgba[(y * 64 + x) * 4..(y * 64 + x) * 4 + 3];
        let (overlay, scene, band) = (at(4, 32), at(48, 32), at(48, 4));
        assert!(overlay[0] > 200 && overlay[1] < 40, "overlay {overlay:?}");
        assert!(scene[1] > 60 && scene[0] < 40, "scene {scene:?}");
        // A frame with a scene clears the whole surface to its clear colour.
        assert!(band.iter().all(|c| *c < 40), "letterbox band {band:?}");
    }
}
