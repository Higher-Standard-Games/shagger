//! Optional static triangle depth prepass for forward rendering.
use super::world_renderer::DEPTH_FORMAT;
use wgpu::util::DeviceExt;

/// Seeds an existing single-sample colour and depth pass without writing colour.
/// Only submit triangles fully covered by permanent, opaque geometry from both
/// sides. Inset edges to allow for rasterization differences. Never include
/// openings, masked materials, moving objects or surfaces that may be hidden.
/// Assumes normal depth (clear to 1, nearer is smaller). A positive bias
/// leaves room for the real surface to pass its depth test.
pub struct StaticDepthBatch {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    count: u32,
}

impl StaticDepthBatch {
    /// Upload world-space triangles once. The camera uniform must start with
    /// the same column-major view-projection matrix as the shaded pass.
    /// Returns None for empty, oversized or non-finite geometry.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        camera: &wgpu::Buffer,
        triangles: &[[[f32; 3]; 3]],
    ) -> Option<Self> {
        let count = u32::try_from(triangles.len()).ok()?.checked_mul(3)?;
        if count == 0
            || std::mem::size_of_val(triangles) as u64 > device.limits().max_buffer_size
            || triangles.iter().flatten().flatten().any(|x| !x.is_finite())
        {
            return None;
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("static depth triangles"),
            contents: bytemuck::cast_slice(triangles),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let pipeline = pipeline(device, format, wgpu::ColorWrites::empty());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("static proxy camera"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });

        Some(Self {
            pipeline,
            group,
            buffer,
            count,
        })
    }

    /// Call before opaque shading. Subsequent draws must bind their own pipeline and inputs.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        pass.draw(0..self.count, 0..1);
    }
}

fn pipeline(device: &wgpu::Device, format: wgpu::TextureFormat, write_mask: wgpu::ColorWrites) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::include_wgsl!("static_depth.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("static proxy depth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
            })],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            // Put the proxy just behind the real face even at grazing angles.
            bias: if write_mask.is_empty() {
                wgpu::DepthBiasState {
                    constant: 64,
                    slope_scale: 1.,
                    clamp: 0.,
                }
            } else {
                Default::default()
            },
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[test]
fn depth_only_blocks_rear_geometry_inside_coverage() {
    use super::{
        gpu::Gpu,
        offscreen::{OFFSCREEN_FORMAT, render_to_rgba},
    };
    let Ok(gpu) = Gpu::headless() else {
        eprintln!("No GPU available, skipping depth check");
        return;
    };
    let d = &gpu.device;
    let camera = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: wgpu::BufferUsages::UNIFORM,
        contents: bytemuck::bytes_of(&glam::Mat4::IDENTITY),
    });
    let make = |tris: &[[[f32; 3]; 3]]| StaticDepthBatch::new(d, OFFSCREEN_FORMAT, &camera, tris);
    assert!(make(&[]).is_none());
    assert!(make(&[[[f32::NAN; 3]; 3]]).is_none());
    let proxy = make(&[[[-1., -1., 0.5], [1., -1., 0.5], [-1., 1., 0.5]]]).unwrap();
    let probe = pipeline(d, OFFSCREEN_FORMAT, wgpu::ColorWrites::ALL);
    let probe_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("depth probe camera"),
        layout: &probe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: camera.as_entire_binding(),
        }],
    });
    let render = |z: f32| {
        let vertices = [[-1., -1., z], [3., -1., z], [-1., 3., z]];
        let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: wgpu::BufferUsages::VERTEX,
            contents: bytemuck::cast_slice(&vertices),
        });
        render_to_rgba(&gpu, 8, 8, wgpu::Color::WHITE, |pass| {
            proxy.draw(pass);
            pass.set_pipeline(&probe);
            pass.set_bind_group(0, &probe_group, &[]);
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..3, 0..1);
        })
    };
    let rear = render(0.75);
    assert_eq!(&rear[224..228], &[255; 4]);
    assert_eq!(&rear[28..32], &[0; 4]);
    assert_eq!(render(0.5), vec![0; 256]);
}
