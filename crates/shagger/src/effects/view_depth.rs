//! Camera-space depth for the full-screen passes (SHAGGER only). Stands in
//! for the Babylon `DepthRenderer` (`storeCameraSpaceZ`) that SHAG's
//! diorama and ink passes render: here one pass turns the scene's depth
//! buffer into the same values, camera-space Z with 0 where nothing was
//! drawn. What drew without writing depth (blended surfaces) is left out,
//! as SHAG's render list leaves out alpha-blended meshes.

use bytemuck::{Pod, Zeroable};

use super::post_pass::{
    Bind, bind_group, fullscreen_pass, fullscreen_pipeline, render_target, uniform_buffer, uniform_entry,
};
use crate::rendering::camera::Camera;
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HdrTarget;

/// Full float, as SHAG asks for where it renders: edge tests (ink) take
/// second differences of it. Not filterable: sample it nearest.
pub const VIEW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Relative precision of [`VIEW_DEPTH_FORMAT`]'s values (SHAG's
/// `depthPrecision` for a float target).
pub const VIEW_DEPTH_PRECISION: f64 = 1e-6;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    planes: [f32; 4],
}

struct Resources {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    target: Option<((u32, u32), wgpu::TextureView)>,
}

/// The scene's camera-space depth, made on demand.
#[derive(Default)]
pub struct ViewDepth {
    resources: Option<Resources>,
}

impl ViewDepth {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The depth made by the last [`Self::update`], if any.
    #[must_use]
    pub fn map(&self) -> Option<&wgpu::TextureView> {
        self.resources.as_ref()?.target.as_ref().map(|(_, view)| view)
    }

    /// Frees the target; the pipeline stays.
    pub fn release(&mut self) {
        if let Some(r) = &mut self.resources {
            r.target = None;
        }
    }

    /// Writes `hdr`'s depth as camera-space Z ([`VIEW_DEPTH_FORMAT`],
    /// `hdr`'s size). `camera` is the view the scene was drawn from.
    pub fn update(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &HdrTarget,
        camera: &Camera,
    ) -> &wgpu::TextureView {
        let r = self.resources.get_or_insert_with(|| Resources::new(gpu));
        if r.target.as_ref().is_none_or(|(size, _)| *size != hdr.size) {
            r.target = Some((hdr.size, render_target(gpu, "view depth", hdr.size, VIEW_DEPTH_FORMAT)));
        }
        gpu.queue.write_buffer(
            &r.uniforms,
            0,
            bytemuck::bytes_of(&Uniforms {
                planes: [camera.near, camera.far, 0.0, 0.0],
            }),
        );
        let scene_depth = hdr.depth_texture.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..wgpu::TextureViewDescriptor::default()
        });
        let group = bind_group(
            gpu,
            "view depth",
            &r.layout,
            &[(0, Bind::Buffer(&r.uniforms)), (1, Bind::View(&scene_depth))],
        );
        let (_, target) = r.target.as_ref().expect("made above");
        fullscreen_pass(encoder, "view depth", target, &r.pipeline, &group);
        target
    }
}

impl Resources {
    fn new(gpu: &Gpu) -> Self {
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view depth"),
            entries: &[
                uniform_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shader = gpu.device.create_shader_module(wgpu::include_wgsl!("view_depth.wgsl"));
        Self {
            pipeline: fullscreen_pipeline(gpu, "view depth", &shader, &layout, "fs_main", VIEW_DEPTH_FORMAT),
            layout,
            uniforms: uniform_buffer(gpu, "view depth", std::mem::size_of::<Uniforms>()),
            target: None,
        }
    }
}
