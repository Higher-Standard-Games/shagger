//! Rendering into an image instead of a window: screenshots, the visual
//! parity harness (RUST.md 8.3) and machines without a display.
//!
//! The 2D part (the output format, [`render_encoded_to_rgba`],
//! [`begin_ui_pass`], [`output_texture`], [`read_back`]) is `shagger_2d`'s,
//! re-exported here at its old path.

use super::gpu::Gpu;
use super::hdr_target::HdrTarget;
use super::world_renderer::DEPTH_FORMAT;
use crate::babylon::post_processes::fxaa_post_process::FxaaPostProcess;
use crate::babylon::post_processes::image_processing_post_process::{
    ImageProcessingConfiguration, ImageProcessingPostProcess,
};

pub use shagger_2d::rendering::offscreen::{
    OFFSCREEN_FORMAT, begin_ui_pass, extent, output_texture, read_back, render_encoded_to_rgba,
};

/// Renders one frame of `width` × `height` and reads it back as RGBA8 rows.
/// `record` draws into a pass that has cleared colour to `clear` and depth to 1.
pub fn render_to_rgba(
    gpu: &Gpu,
    width: u32,
    height: u32,
    clear: wgpu::Color,
    record: impl FnOnce(&mut wgpu::RenderPass<'_>),
) -> Vec<u8> {
    let color = output_texture(gpu, width, height);
    let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen depth"),
        size: extent(width, height),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen"),
    });
    {
        let mut pass = begin_main_pass(&mut encoder, &color_view, &depth_view, clear);
        record(&mut pass);
    }
    read_back(gpu, encoder, &color, width, height)
}

/// Renders one frame as the window does: the scene into an HDR target
/// (`HDR_FORMAT` renderers), then image processing into RGBA8, read back.
pub fn render_hdr_to_rgba(
    gpu: &Gpu,
    width: u32,
    height: u32,
    clear: wgpu::Color,
    post: &ImageProcessingPostProcess,
    config: &ImageProcessingConfiguration,
    record: impl FnOnce(&mut wgpu::RenderPass<'_>),
) -> Vec<u8> {
    let hdr = HdrTarget::new(gpu, width, height);
    let color = output_texture(gpu, width, height);
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen"),
    });
    {
        let mut pass = begin_main_pass(&mut encoder, &hdr.color, &hdr.depth, clear);
        record(&mut pass);
    }
    hdr.resolve(gpu, &mut encoder, post, config, &color_view);
    read_back(gpu, encoder, &color, width, height)
}

/// [`render_hdr_to_rgba`] with a second pass after the scene: `overlay`
/// draws over the processed output with the depth cleared, as the
/// first-person weapon's camera does (see [`begin_overlay_pass`]).
#[allow(clippy::too_many_arguments)]
pub fn render_hdr_with_overlay_to_rgba(
    gpu: &Gpu,
    width: u32,
    height: u32,
    clear: wgpu::Color,
    post: &ImageProcessingPostProcess,
    config: &ImageProcessingConfiguration,
    record: impl FnOnce(&mut wgpu::RenderPass<'_>),
    overlay: impl FnOnce(&mut wgpu::RenderPass<'_>),
) -> Vec<u8> {
    let hdr = HdrTarget::new(gpu, width, height);
    let color = output_texture(gpu, width, height);
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen"),
    });
    {
        let mut pass = begin_main_pass(&mut encoder, &hdr.color, &hdr.depth, clear);
        record(&mut pass);
    }
    hdr.resolve(gpu, &mut encoder, post, config, &color_view);
    {
        let mut pass = begin_overlay_pass(&mut encoder, &color_view, &hdr.depth);
        overlay(&mut pass);
    }
    read_back(gpu, encoder, &color, width, height)
}

/// [`render_hdr_with_overlay_to_rgba`] with a last pass over the output
/// after image processing: the 2D layer.
#[allow(clippy::too_many_arguments)]
pub fn render_hdr_with_ui_to_rgba(
    gpu: &Gpu,
    width: u32,
    height: u32,
    clear: wgpu::Color,
    post: &ImageProcessingPostProcess,
    config: &ImageProcessingConfiguration,
    record: impl FnOnce(&mut wgpu::RenderPass<'_>),
    overlay: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ui: impl FnOnce(&mut wgpu::RenderPass<'_>),
) -> Vec<u8> {
    let hdr = HdrTarget::new(gpu, width, height);
    let color = output_texture(gpu, width, height);
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen"),
    });
    {
        let mut pass = begin_main_pass(&mut encoder, &hdr.color, &hdr.depth, clear);
        record(&mut pass);
    }
    hdr.resolve(gpu, &mut encoder, post, config, &color_view);
    {
        let mut pass = begin_overlay_pass(&mut encoder, &color_view, &hdr.depth);
        overlay(&mut pass);
    }
    {
        let mut pass = begin_ui_pass(&mut encoder, &color_view);
        ui(&mut pass);
    }
    read_back(gpu, encoder, &color, width, height)
}

/// [`render_hdr_with_ui_to_rgba`] with the main pass split in two:
/// `opaque`, then `between` on the encoder (copies of the scene for what
/// draws over it, such as water), then `rest` over the same colour and depth.
/// With `fxaa`, the image and the overlay are smoothed before the UI.
#[allow(clippy::too_many_arguments)]
pub fn render_hdr_scene_with_ui_to_rgba(
    gpu: &Gpu,
    width: u32,
    height: u32,
    clear: wgpu::Color,
    post: &ImageProcessingPostProcess,
    config: &ImageProcessingConfiguration,
    fxaa: bool,
    opaque: impl FnOnce(&mut wgpu::RenderPass<'_>),
    between: impl FnOnce(&mut wgpu::CommandEncoder, &HdrTarget),
    rest: impl FnOnce(&mut wgpu::RenderPass<'_>),
    overlay: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ui: impl FnOnce(&mut wgpu::RenderPass<'_>),
) -> Vec<u8> {
    let hdr = HdrTarget::new(gpu, width, height);
    let color = output_texture(gpu, width, height);
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen"),
    });
    {
        let mut pass = begin_main_pass(&mut encoder, &hdr.color, &hdr.depth, clear);
        opaque(&mut pass);
    }
    between(&mut encoder, &hdr);
    {
        let mut pass = begin_continue_pass(&mut encoder, &hdr.color, &hdr.depth);
        rest(&mut pass);
    }
    let mut smoothing = fxaa.then(|| FxaaPostProcess::new(gpu, OFFSCREEN_FORMAT));
    let image = match &mut smoothing {
        Some(fxaa) => fxaa.input(gpu, (width, height)),
        None => &color_view,
    };
    hdr.resolve(gpu, &mut encoder, post, config, image);
    {
        let mut pass = begin_overlay_pass(&mut encoder, image, &hdr.depth);
        overlay(&mut pass);
    }
    if let Some(fxaa) = &smoothing {
        fxaa.apply(&mut encoder, &color_view);
    }
    {
        let mut pass = begin_ui_pass(&mut encoder, &color_view);
        ui(&mut pass);
    }
    read_back(gpu, encoder, &color, width, height)
}

/// Begins the main pass: colour cleared to `clear`, depth to 1.
pub fn begin_main_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    clear: wgpu::Color,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("main"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear),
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
    })
}

/// Continues the main pass after a break: colour and depth kept.
pub fn begin_continue_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("main, continued"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Begins the first-person weapon's pass: colour kept, depth cleared to 1
/// (`setRenderingAutoClearDepthStencil(1, true, true, false)`). `color` is
/// the image-processed output, not the HDR target: Babylon's pipeline runs
/// on the world camera only, so the weapon camera draws after it, straight
/// to the canvas, and its materials (built for image processing as a post
/// process) write their linear colour there without tone mapping, gamma,
/// bloom or vignette. Models drawn here take the output's format.
pub fn begin_overlay_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("overlay"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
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
    })
}
