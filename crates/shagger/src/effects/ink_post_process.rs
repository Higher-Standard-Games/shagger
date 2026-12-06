//! Port of SHAG `src/engine/effects/InkPostProcess.ts`: ink outlines from
//! camera-space depth, in two styles:
//!
//! - **pixel**: hard lines a whole number of rendered pixels wide. In a frame
//!   drawn at low resolution they are one art pixel wide.
//! - **pencil**: smooth, anti-aliased strokes at the screen's resolution whose
//!   width breathes along the line, that wobble a little and carry a paper
//!   grain, drawn over whatever the frame below looks like (pixel art too).
//!
//! Edges are found on 1/z, which is linear across the screen for any flat
//! surface, so a plane gives no line at any angle or distance. The second
//! difference of 1/z, turned back into world units, measures how far the
//! surface leaves its plane at a pixel:
//!
//! - more than `step` world units is a depth step (a silhouette), drawn on
//!   the far side only, so the line sits just outside the nearer shape;
//! - smaller, but more than `crease` times the pixel's own size in the world,
//!   is a crease (a wall meeting the ground, a roof ridge).
//!
//! Both are in world units, so lines stay the same from a distant top view
//! as up close.
//!
//! Two passes: the first writes the edge mask into the colour's alpha, the
//! second draws the lines from it and puts the alpha back to 1. Off by
//! default: nothing runs until `enabled` is set.
//!
//! Marked meshes (characters, say) can take their own style and width: their
//! lines go into the mask negative, and a third style draws a hard pixel line
//! and a pencil stroke together.
//!
//! What changed:
//! - The TypeScript attaches two Babylon post-processes; here
//!   [`InkPostProcess::apply`] runs both over a [`PassInput`] and returns
//!   the inked colour, or `None` while it is off.
//! - `depth`, `extraDepth` and the marked meshes' depth (SHAG renders it
//!   from the `marked` filter) are arguments of `apply`: camera-space Z
//!   textures, 0 = empty ([`VIEW_DEPTH_FORMAT`]). The diorama pass's
//!   `depth_map` is the usual `depth`.
//! - The settings and the uniform numbers are
//!   `shagger_shared::effects::ink_post_process`, re-exported here.

use bytemuck::{Pod, Zeroable};

use super::post_pass::{
    Bind, PassInput, bind_group, blank_texture, clamp_sampler, fullscreen_pass, fullscreen_pipeline, render_target,
    sampler_entry, texture_entry, uniform_buffer, uniform_entry,
};
use super::view_depth::{VIEW_DEPTH_FORMAT, VIEW_DEPTH_PRECISION};
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HDR_FORMAT;
pub use shagger_shared::effects::ink_post_process::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    depth_texel: [f32; 4],
    edge: [f32; 4],
    pixel_angle: [f32; 4],
    texel: [f32; 4],
    line: [f32; 4],
    marked: [f32; 4],
    ink_color: [f32; 4],
}

fn v4(v: [f64; 4]) -> [f32; 4] {
    v.map(|x| x as f32)
}

/// The depths the mask reads; `None` binds nothing (no lines without `depth`).
#[derive(Clone, Copy, Default)]
pub struct InkDepths<'a> {
    /// Camera-space Z, 0 where nothing is drawn.
    pub depth: Option<&'a wgpu::TextureView>,
    /// More depth to merge (nearest wins), for meshes the first one leaves out.
    pub extra: Option<&'a wgpu::TextureView>,
    /// The marked meshes' depth: their lines take `marked_style` and `marked_width`.
    pub marked: Option<&'a wgpu::TextureView>,
}

struct Targets {
    size: (u32, u32),
    mask: wgpu::TextureView,
    lines: wgpu::TextureView,
}

struct Resources {
    layout: wgpu::BindGroupLayout,
    mask: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    linear: wgpu::Sampler,
    nearest: wgpu::Sampler,
    blank_depth: wgpu::TextureView,
    targets: Option<Targets>,
}

/// `InkPostProcess`.
pub struct InkPostProcess {
    pub enabled: bool,
    pub settings: InkSettings,
    /// Relative precision of the depth values, so their rounding draws no lines.
    pub depth_precision: f64,
    resources: Option<Resources>,
}

impl Default for InkPostProcess {
    fn default() -> Self {
        Self::new()
    }
}

impl InkPostProcess {
    #[must_use]
    pub fn new() -> Self {
        Self {
            enabled: false,
            settings: DEFAULT_INK,
            depth_precision: VIEW_DEPTH_PRECISION,
            resources: None,
        }
    }

    /// Inks `input` and returns the colour ([`HDR_FORMAT`], the scene's
    /// size), or `None` while it is off (its targets are freed).
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: PassInput<'_>,
        depths: InkDepths<'_>,
    ) -> Option<&wgpu::TextureView> {
        if !self.enabled {
            if let Some(r) = &mut self.resources {
                r.targets = None;
            }
            return None;
        }
        let size = input.hdr.size;
        let (w, h) = (f64::from(size.0.max(1)), f64::from(size.1.max(1)));
        let camera = input.camera;
        let mask = ink_mask_uniforms(
            &self.settings,
            &InkMaskFrame {
                width: w,
                height: h,
                fov: f64::from(camera.fov_y),
                far: f64::from(camera.far),
                depth: depths.depth.is_some(),
                extra_depth: depths.extra.is_some(),
                mark: depths.marked.is_some(),
                depth_precision: self.depth_precision,
            },
        );
        let lines = ink_line_uniforms(&self.settings, w, h, depths.marked.is_some());
        let uniforms = Uniforms {
            depth_texel: v4([mask.depth_texel[0], mask.depth_texel[1], mask.use_mark, 0.0]),
            edge: v4(mask.edge),
            pixel_angle: v4([mask.pixel_angle[0], mask.pixel_angle[1], 0.0, 0.0]),
            texel: v4([lines.texel_size[0], lines.texel_size[1], 0.0, 0.0]),
            line: v4(lines.line),
            marked: v4([lines.marked[0], lines.marked[1], lines.marked[2], 0.0]),
            ink_color: v4(lines.ink_color),
        };
        let r = self.resources.get_or_insert_with(|| Resources::new(gpu));
        if r.targets.as_ref().is_none_or(|t| t.size != size) {
            r.targets = Some(Targets {
                size,
                mask: render_target(gpu, "ink mask", size, HDR_FORMAT),
                lines: render_target(gpu, "ink lines", size, HDR_FORMAT),
            });
        }
        gpu.queue.write_buffer(&r.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let t = r.targets.as_ref().expect("made above");
        let blank = &r.blank_depth;
        let group = |source| {
            bind_group(
                gpu,
                "ink",
                &r.layout,
                &[
                    (0, Bind::Buffer(&r.uniforms)),
                    (1, Bind::View(source)),
                    (2, Bind::View(depths.depth.unwrap_or(blank))),
                    (3, Bind::View(depths.extra.unwrap_or(blank))),
                    (4, Bind::View(depths.marked.unwrap_or(blank))),
                    (5, Bind::Sampler(&r.linear)),
                    (6, Bind::Sampler(&r.nearest)),
                ],
            )
        };
        fullscreen_pass(encoder, "ink mask", &t.mask, &r.mask, &group(input.source));
        fullscreen_pass(encoder, "ink lines", &t.lines, &r.lines, &group(&t.mask));
        Some(&t.lines)
    }
}

impl Resources {
    fn new(gpu: &Gpu) -> Self {
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ink"),
            entries: &[
                uniform_entry(0),
                texture_entry(1, true),
                texture_entry(2, false),
                texture_entry(3, false),
                texture_entry(4, false),
                sampler_entry(5, true),
                sampler_entry(6, false),
            ],
        });
        let shader = gpu
            .device
            .create_shader_module(wgpu::include_wgsl!("ink_post_process.wgsl"));
        Self {
            mask: fullscreen_pipeline(gpu, "ink mask", &shader, &layout, "fs_mask", HDR_FORMAT),
            lines: fullscreen_pipeline(gpu, "ink lines", &shader, &layout, "fs_lines", HDR_FORMAT),
            layout,
            uniforms: uniform_buffer(gpu, "ink", std::mem::size_of::<Uniforms>()),
            // Bilinear: the pencil reads the mask between pixels
            linear: clamp_sampler(gpu, "ink", true),
            nearest: clamp_sampler(gpu, "ink depth", false),
            blank_depth: blank_texture(gpu, "ink blank depth", VIEW_DEPTH_FORMAT, &[0; 4]),
            targets: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::post_pass::test_frames::{close, finish, grey, scene, validate};
    use crate::effects::view_depth::ViewDepth;
    use crate::rendering::camera::Camera;

    #[test]
    fn the_shader_validates_and_its_uniforms_match() {
        assert_eq!(
            validate(include_str!("ink_post_process.wgsl")),
            std::mem::size_of::<Uniforms>()
        );
        validate(include_str!("view_depth.wgsl"));
    }

    fn run(gpu: &Gpu, pass: &mut InkPostProcess, depth: f32, with_depth: bool) -> [f64; 3] {
        let camera = Camera::default();
        let (hdr, mut encoder) = scene(gpu, grey(0.5), depth);
        let mut view_depth = ViewDepth::new();
        let depth_map = with_depth.then(|| view_depth.update(gpu, &mut encoder, &hdr, &camera));
        let painted = pass.apply(
            gpu,
            &mut encoder,
            PassInput::scene(&hdr, &camera),
            InkDepths {
                depth: depth_map,
                ..InkDepths::default()
            },
        );
        finish(gpu, &hdr, encoder, painted)
    }

    #[test]
    fn a_flat_wall_and_the_sky_draw_no_lines() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut pass = InkPostProcess::new();
        let plain = run(&gpu, &mut pass, 0.5, true);
        pass.enabled = true;
        for style in [0.0, 1.0, 2.0] {
            pass.settings.style = style;
            for (depth, with_depth) in [(0.5, true), (0.999, true), (1.0, true), (0.5, false)] {
                let inked = run(&gpu, &mut pass, depth, with_depth);
                assert!(
                    close(inked, plain, 1.0),
                    "style {style} depth {depth}: {inked:?} {plain:?}"
                );
            }
        }
    }
}
