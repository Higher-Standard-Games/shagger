//! Port of SHAG `src/engine/effects/KuwaharaPostProcess.ts`: the Kuwahara
//! filter as a full-screen pass. Each pixel takes the mean colour of
//! whichever of its four (r+1) x (r+1) quadrants varies least. Flat areas go
//! flat, edges stay sharp and lone stray pixels disappear, which turns a
//! noisy low-resolution render into clean, cartoon-like patches. Meant for a
//! frame drawn at low resolution, where one pixel is one art pixel; optional
//! colour levels posterise the result.
//!
//! Off by default: it runs only while `radius` is 1 or more, `levels` 2 or
//! more or `cell` 2 or more.
//!
//! What changed: the TypeScript attaches a Babylon post-process when the
//! settings turn it on (`update`); here [`KuwaharaPostProcess::apply`] runs
//! over a [`PassInput`] and returns its colour, or `None` while it is off.
//! The numbers are `shagger_shared::effects::kuwahara_post_process`.

use bytemuck::{Pod, Zeroable};

use super::post_pass::{
    Bind, PassInput, bind_group, clamp_sampler, fullscreen_pass, fullscreen_pipeline, render_target, sampler_entry,
    texture_entry, uniform_buffer, uniform_entry,
};
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HDR_FORMAT;
pub use shagger_shared::effects::kuwahara_post_process::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    texel: [f32; 4],
    params: [f32; 4],
}

struct Resources {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    nearest: wgpu::Sampler,
    target: Option<((u32, u32), wgpu::TextureView)>,
}

/// `KuwaharaPostProcess`.
pub struct KuwaharaPostProcess {
    /// Quadrant radius in pixels, 0 = no filter (1..3).
    pub radius: f64,
    /// Colour levels per channel after the filter, 0 = off.
    pub levels: f64,
    /// Pixelate here instead of drawing small: each cell of this many
    /// pixels takes its centre's colour (1 = off). For a frame drawn at full
    /// resolution that still wants pixel art, so later passes can draw finer.
    pub cell: f64,
    resources: Option<Resources>,
}

impl Default for KuwaharaPostProcess {
    fn default() -> Self {
        Self::new()
    }
}

impl KuwaharaPostProcess {
    #[must_use]
    pub fn new() -> Self {
        Self {
            radius: 0.0,
            levels: 0.0,
            cell: 1.0,
            resources: None,
        }
    }

    /// On while the settings ask for a filter, levels or cells.
    #[must_use]
    pub fn is_on(&self) -> bool {
        kuwahara_on(self.radius, self.levels, self.cell)
    }

    /// Runs the filter over `input` and returns its colour ([`HDR_FORMAT`],
    /// the scene's size), or `None` while it is off (its target is freed).
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: PassInput<'_>,
    ) -> Option<&wgpu::TextureView> {
        if !self.is_on() {
            if let Some(r) = &mut self.resources {
                r.target = None;
            }
            return None;
        }
        let size = input.hdr.size;
        let params = kuwahara_params(self.radius, self.levels, self.cell);
        let uniforms = Uniforms {
            texel: [1.0 / size.0.max(1) as f32, 1.0 / size.1.max(1) as f32, 0.0, 0.0],
            params: [params[0] as f32, params[1] as f32, params[2] as f32, 0.0],
        };
        let r = self.resources.get_or_insert_with(|| Resources::new(gpu));
        if r.target.as_ref().is_none_or(|(s, _)| *s != size) {
            r.target = Some((size, render_target(gpu, "kuwahara", size, HDR_FORMAT)));
        }
        gpu.queue.write_buffer(&r.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let group = bind_group(
            gpu,
            "kuwahara",
            &r.layout,
            &[
                (0, Bind::Buffer(&r.uniforms)),
                (1, Bind::View(input.source)),
                (2, Bind::Sampler(&r.nearest)),
            ],
        );
        let (_, target) = r.target.as_ref().expect("made above");
        fullscreen_pass(encoder, "kuwahara", target, &r.pipeline, &group);
        Some(target)
    }
}

impl Resources {
    fn new(gpu: &Gpu) -> Self {
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kuwahara"),
            entries: &[uniform_entry(0), texture_entry(1, true), sampler_entry(2, true)],
        });
        let shader = gpu
            .device
            .create_shader_module(wgpu::include_wgsl!("kuwahara_post_process.wgsl"));
        Self {
            pipeline: fullscreen_pipeline(gpu, "kuwahara", &shader, &layout, "fs_main", HDR_FORMAT),
            layout,
            uniforms: uniform_buffer(gpu, "kuwahara", std::mem::size_of::<Uniforms>()),
            nearest: clamp_sampler(gpu, "kuwahara", false),
            target: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::post_pass::test_frames::{close, finish, grey, scene, validate};
    use crate::rendering::camera::Camera;

    #[test]
    fn the_shader_validates_and_its_uniforms_match() {
        assert_eq!(
            validate(include_str!("kuwahara_post_process.wgsl")),
            std::mem::size_of::<Uniforms>()
        );
    }

    fn run(gpu: &Gpu, pass: &mut KuwaharaPostProcess, clear: wgpu::Color) -> [f64; 3] {
        let camera = Camera::default();
        let (hdr, mut encoder) = scene(gpu, clear, 1.0);
        let painted = pass.apply(gpu, &mut encoder, PassInput::scene(&hdr, &camera));
        finish(gpu, &hdr, encoder, painted)
    }

    #[test]
    fn flat_colour_stays_and_two_levels_posterise() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut pass = KuwaharaPostProcess::new();
        assert!(!pass.is_on());
        let flat = run(&gpu, &mut pass, grey(0.3));
        pass.radius = 2.0;
        pass.cell = 3.0;
        assert!(close(run(&gpu, &mut pass, grey(0.3)), flat, 1.0));
        // 0.3 is 0.58 in gamma 2.2: two levels round it up to white
        pass.levels = 2.0;
        let white = {
            let mut off = KuwaharaPostProcess::new();
            run(&gpu, &mut off, grey(1.0))
        };
        assert!(close(run(&gpu, &mut pass, grey(0.3)), white, 1.0));
    }
}
