//! Rendering into an image instead of a window: screenshots, tests and
//! machines without a display. The 2D part; `shagger::rendering::offscreen`
//! adds the scene's passes (depth, HDR, image processing) on top.

use super::gpu::Gpu;

/// The colour format offscreen frames come out in. Like the browser canvas,
/// it holds the output bytes as they are.
pub const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Clears a frame to `clear`, lets `record` encode into its colour view
/// (egui paints this way, with its own passes), and reads it back.
pub fn render_encoded_to_rgba(
    gpu: &Gpu,
    width: u32,
    height: u32,
    clear: wgpu::Color,
    record: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::TextureView),
) -> Vec<u8> {
    let color = output_texture(gpu, width, height);
    let view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen encoded"),
    });
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("offscreen clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    record(&mut encoder, &view);
    read_back(gpu, encoder, &color, width, height)
}

/// A 2D texture's size.
#[must_use]
pub fn extent(width: u32, height: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

/// A `width` × `height` colour target in [`OFFSCREEN_FORMAT`] that
/// [`read_back`] can copy out.
#[must_use]
pub fn output_texture(gpu: &Gpu, width: u32, height: u32) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen colour"),
        size: extent(width, height),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Copies `color` out after the encoder's passes and returns its rows.
pub fn read_back(
    gpu: &Gpu,
    mut encoder: wgpu::CommandEncoder,
    color: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let device = &gpu.device;
    let row = (4 * width).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen readback"),
        size: u64::from(row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        color.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
        },
        extent(width, height),
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = slice.get_mapped_range().expect("the readback buffer was mapped above");
    let mut pixels = Vec::with_capacity((4 * width * height) as usize);
    for y in 0..height as usize {
        let start = y * row as usize;
        pixels.extend_from_slice(&data[start..start + 4 * width as usize]);
    }
    pixels
}

/// Begins a pass over the finished output, colour kept, no depth: the 2D
/// layer.
pub fn begin_ui_pass<'e>(encoder: &'e mut wgpu::CommandEncoder, color: &wgpu::TextureView) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ui"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}
