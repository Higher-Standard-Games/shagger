//! The camera's last touches on a realistically lit scene (SHAGGER only;
//! SHAG has no counterpart): ambient occlusion where surfaces meet, temporal
//! anti-aliasing, the glow a lens gives to bright lights, a little sharpening
//! and dither, and a film-like response to light. Image processing encodes
//! what [`SceneFinish::finish`] returns.
//!
//! A frame goes:
//!
//!   [`SceneFinish::begin`], which gives the matrix to draw the frame with
//!   opaque surfaces into the [`HdrTarget`]
//!   [`SceneFinish::occlude`]
//!   transparent surfaces
//!   [`SceneFinish::finish`], then [`HdrTarget::resolve_through`]
//!
//! Every effect is off until its setting asks for it, and with all of them
//! off nothing is drawn and the frame is the scene's own.

use std::cell::{Cell, RefCell};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};

use super::post_pass::{
    blank_texture, clamp_sampler, render_target, sampler_entry, texture_entry, uniform_buffer, uniform_entry,
};
use crate::babylon::post_processes::image_processing_post_process::{
    ImageProcessingConfiguration, ImageProcessingPostProcess,
};
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::{HDR_FORMAT, HdrTarget};

/// Half size each time: the widest glow is about 1/16 of the picture.
const GLOW_SIZES: usize = 6;
/// Positions within a pixel before they repeat.
const JITTERS: u32 = 16;
const OCCLUSION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// What the finish does. The default is nothing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SceneFinishSettings {
    /// How much of the found occlusion to apply, 0 to 1.
    pub occlusion: f32,
    /// How far a surface can shade another, in the scene's units.
    pub occlusion_radius: f32,
    /// Directions and steps along each: 2 and 4 are fair, 3 and 6 fine.
    pub occlusion_quality: [u32; 2],
    /// Averages jittered frames.
    pub temporal: bool,
    /// The share of the light that scatters, about 0.03 to 0.1.
    pub glow: f32,
    /// 0 to 1.
    pub sharpness: f32,
    /// Steps of an 8 bit picture.
    pub dither: f32,
    /// A film-like response. What [`SceneFinish::finish`] returns is then
    /// linear display light, for image processing only to encode.
    pub film: Option<Film>,
}

/// How film sees the light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Film {
    pub exposure: f32,
    /// 1 is flat, as a camera records; about 1.3 looks finished.
    pub contrast: f32,
    pub saturation: f32,
    /// The share of it left in the dark, where eyes see little colour.
    pub dark_saturation: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    reproject: [[f32; 4]; 4],
    lens: [f32; 4],
    jitter: [f32; 4],
    occlusion: [f32; 4],
    finish: [f32; 4],
    grade: [f32; 4],
    temporal_weights: [[f32; 4]; 3],
}

// All passes share the frame uniform and sampler. Keep the finite set of
// source pairs (including both temporal histories) for the current HDR views.
struct Inputs {
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    groups: Vec<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
}

struct Targets {
    inputs: RefCell<Option<Inputs>>,
    size: (u32, u32),
    occlusion: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    glow: Vec<wgpu::TextureView>,
    output: std::cell::OnceCell<wgpu::TextureView>,
}

impl Targets {
    fn new(gpu: &Gpu, size: (u32, u32)) -> Self {
        let hdr = |label, size| render_target(gpu, label, size, HDR_FORMAT);
        let part = |by: u32| (size.0.div_ceil(by), size.1.div_ceil(by));
        Self {
            inputs: RefCell::default(),
            size,
            occlusion: render_target(gpu, "occlusion", part(2), OCCLUSION_FORMAT),
            history: [hdr("history a", size), hdr("history b", size)],
            glow: (1..=GLOW_SIZES).map(|i| hdr("glow", part(1 << i))).collect(),
            output: std::cell::OnceCell::new(),
        }
    }
}

struct Pipelines {
    occlusion: wgpu::RenderPipeline,
    occlude: wgpu::RenderPipeline,
    temporal: wgpu::RenderPipeline,
    first_shrink: wgpu::RenderPipeline,
    shrink: wgpu::RenderPipeline,
    grow: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
    rgba: wgpu::RenderPipeline,
    bgra: wgpu::RenderPipeline,
}

/// The passes and what they remember of the last frame.
pub struct SceneFinish {
    pub settings: SceneFinishSettings,
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    pipelines: Pipelines,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    blank: wgpu::TextureView,
    targets: Option<Targets>,
    last_view: Option<Mat4>,
    frames: u32,
    /// Which history holds the last frame.
    latest: Cell<usize>,
}

impl SceneFinish {
    #[must_use]
    pub fn new(gpu: &Gpu, settings: SceneFinishSettings) -> Self {
        let device = &gpu.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene finish"),
            entries: &[
                uniform_entry(0),
                texture_entry(1, true),
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    ..texture_entry(2, false)
                },
                texture_entry(3, true),
                sampler_entry(4, true),
            ],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("scene_finish.wgsl"));
        let multiply = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::Src,
            operation: wgpu::BlendOperation::Add,
        };
        let multiply = wgpu::BlendState {
            color: multiply,
            alpha: multiply,
        };
        let pipeline = |entry, format, blend| pipeline(device, &layout, &shader, entry, format, blend);
        let pipelines = Pipelines {
            occlusion: pipeline("occlusion_main", OCCLUSION_FORMAT, None),
            occlude: pipeline("occlude_main", HDR_FORMAT, Some(multiply)),
            temporal: pipeline("temporal_main", HDR_FORMAT, None),
            first_shrink: pipeline("first_shrink_main", HDR_FORMAT, None),
            shrink: pipeline("shrink_main", HDR_FORMAT, None),
            grow: pipeline("grow_main", HDR_FORMAT, Some(wgpu::BlendState::ALPHA_BLENDING)),
            finish: pipeline("finish_main", HDR_FORMAT, None),
            rgba: pipeline("display_main", wgpu::TextureFormat::Rgba8Unorm, None),
            bgra: pipeline("display_main", wgpu::TextureFormat::Bgra8Unorm, None),
        };
        Self {
            settings,
            device: device.clone(),
            layout,
            pipelines,
            uniform: uniform_buffer(gpu, "scene finish", size_of::<Frame>()),
            sampler: clamp_sampler(gpu, "scene finish", true),
            blank: blank_texture(gpu, "scene finish blank", wgpu::TextureFormat::Rgba8Unorm, &[0; 4]),
            targets: None,
            last_view: None,
            frames: 0,
            latest: Cell::new(0),
        }
    }

    /// Forgets the frames before: after a cut, or for one that repeats.
    pub fn reset(&mut self) {
        self.last_view = None;
        self.frames = 0;
    }

    /// Starts a frame of `size` seen with `projection * view`, and gives the
    /// matrix to draw it with. The projection is a Direct3D left-handed
    /// perspective, as [`Camera::projection`] makes.
    ///
    /// [`Camera::projection`]: crate::rendering::camera::Camera::projection
    #[must_use]
    pub fn begin(&mut self, gpu: &Gpu, size: (u32, u32), projection: Mat4, view: Mat4) -> Mat4 {
        let size = (size.0.max(1), size.1.max(1));
        let seen = projection * view;
        let settings = self.settings;
        if settings == SceneFinishSettings::default() {
            return seen;
        }
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(Targets::new(gpu, size));
            self.reset();
        }
        if !settings.temporal {
            self.reset();
        }
        let jitter = if settings.temporal {
            jitter(self.frames) * 2.0 / Vec2::new(size.0 as f32, size.1 as f32)
        } else {
            Vec2::ZERO
        };
        // All frames alike at first, then the newest a tenth of the picture.
        let fresh = if self.last_view.is_none() {
            1.0
        } else {
            (1.0 / (self.frames as f32 + 1.0)).max(0.1)
        };
        let last = self.last_view.replace(seen).unwrap_or(seen);
        let [directions, steps] = settings.occlusion_quality.map(|n| n.max(1) as f32);
        gpu.queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&Frame {
                reproject: (last * seen.inverse()).to_cols_array_2d(),
                lens: [
                    1.0 / projection.x_axis.x,
                    1.0 / projection.y_axis.y,
                    projection.z_axis.z,
                    projection.w_axis.z,
                ],
                jitter: [jitter.x, jitter.y, (self.frames % 1024) as f32, fresh],
                occlusion: [
                    settings.occlusion_radius.max(1e-3),
                    settings.occlusion,
                    directions,
                    steps,
                ],
                finish: [settings.glow, settings.sharpness, settings.dither, 0.0],
                grade: settings
                    .film
                    .map_or([0.0; 4], |f| [f.exposure, f.contrast, f.saturation, f.dark_saturation]),
                temporal_weights: if settings.temporal {
                    temporal_weights(jitter * Vec2::new(0.5, -0.5) * Vec2::new(size.0 as f32, size.1 as f32))
                } else {
                    [[0.0; 4]; 3]
                },
            }),
        );
        self.frames = self.frames.wrapping_add(1);
        Mat4::from_translation(Vec3::new(jitter.x, jitter.y, 0.0)) * projection * view
    }

    /// The targets, for a scene of the size [`Self::begin`] was told.
    fn targets_of(&self, hdr: &HdrTarget) -> Option<&Targets> {
        let on = self.settings != SceneFinishSettings::default();
        self.targets.as_ref().filter(|t| on && t.size == hdr.size)
    }

    /// Shades the corners of the opaque scene so far.
    pub fn occlude(&self, encoder: &mut wgpu::CommandEncoder, hdr: &HdrTarget) {
        let Some(targets) = self.targets_of(hdr).filter(|_| self.settings.occlusion > 0.0) else {
            return;
        };
        let mut pass = Pass::new(self, targets, hdr);
        pass.draw(
            encoder,
            &self.pipelines.occlusion,
            &self.blank,
            &self.blank,
            &targets.occlusion,
            false,
        );
        pass.draw(
            encoder,
            &self.pipelines.occlude,
            &self.blank,
            &targets.occlusion,
            &hdr.color,
            true,
        );
    }

    /// The whole scene finished, for image processing to read. Once a frame.
    #[must_use]
    pub fn finish<'a>(&'a self, encoder: &mut wgpu::CommandEncoder, hdr: &'a HdrTarget) -> &'a wgpu::TextureView {
        self.finish_into(encoder, hdr, None)
    }

    /// Finish and apply default image processing. For film going straight
    /// to an 8-bit display, encode in the last pass instead of writing and
    /// reading a full-size intermediate HDR target.
    pub fn display(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &HdrTarget,
        post: &ImageProcessingPostProcess,
        output: &wgpu::TextureView,
    ) {
        let pipeline = match post.output_format {
            wgpu::TextureFormat::Rgba8Unorm => Some(&self.pipelines.rgba),
            wgpu::TextureFormat::Bgra8Unorm => Some(&self.pipelines.bgra),
            _ => None,
        };
        if let Some(pipeline) = pipeline
            && post.from_linear_space()
            && self.settings.film.is_some()
            && self.targets_of(hdr).is_some()
        {
            self.finish_into(encoder, hdr, Some((pipeline, output)));
        } else {
            let scene = self.finish(encoder, hdr);
            hdr.resolve_through(
                gpu,
                encoder,
                post,
                &ImageProcessingConfiguration::default(),
                Some(scene),
                output,
            );
        }
    }

    fn finish_into<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &'a HdrTarget,
        display: Option<(&wgpu::RenderPipeline, &'a wgpu::TextureView)>,
    ) -> &'a wgpu::TextureView {
        let settings = self.settings;
        let Some(targets) = self.targets_of(hdr) else {
            return &hdr.color;
        };
        let mut pass = Pass::new(self, targets, hdr);
        let mut scene = &hdr.color;
        if settings.temporal {
            let old = self.latest.get();
            let new = 1 - old;
            pass.draw(
                encoder,
                &self.pipelines.temporal,
                scene,
                &targets.history[old],
                &targets.history[new],
                false,
            );
            self.latest.set(new);
            scene = &targets.history[new];
        }
        if settings.glow > 0.0 {
            let mut from = scene;
            for (i, to) in targets.glow.iter().enumerate() {
                let pipeline = if i == 0 {
                    &self.pipelines.first_shrink
                } else {
                    &self.pipelines.shrink
                };
                pass.draw(encoder, pipeline, from, &self.blank, to, false);
                from = to;
            }
            for pair in targets.glow.windows(2).rev() {
                pass.draw(encoder, &self.pipelines.grow, &pair[1], &self.blank, &pair[0], true);
            }
        }
        if settings.glow > 0.0 || settings.sharpness > 0.0 || settings.dither > 0.0 || settings.film.is_some() {
            let glow = if settings.glow > 0.0 {
                &targets.glow[0]
            } else {
                &self.blank
            };
            let (pipeline, output) = display.unwrap_or_else(|| {
                let view = targets.output.get_or_init(|| {
                    super::post_pass::render_target_on(&self.device, "finished scene", targets.size, HDR_FORMAT)
                });
                (&self.pipelines.finish, view)
            });
            pass.draw(encoder, pipeline, scene, glow, output, false);
            scene = output;
        }
        scene
    }
}

/// One frame's passes.
struct Pass<'a> {
    finish: &'a SceneFinish,
    inputs: std::cell::RefMut<'a, Inputs>,
}

impl<'a> Pass<'a> {
    fn new(finish: &'a SceneFinish, targets: &'a Targets, hdr: &HdrTarget) -> Self {
        let inputs = std::cell::RefMut::map(targets.inputs.borrow_mut(), |slot| {
            if slot
                .as_ref()
                .is_some_and(|i| i.color != hdr.color || i.depth != hdr.depth)
            {
                *slot = None;
            }
            slot.get_or_insert_with(|| Inputs {
                color: hdr.color.clone(),
                depth: hdr.depth.clone(),
                groups: Vec::new(),
            })
        });
        Self { finish, inputs }
    }

    /// `pipeline` over all of `target`, or over what is there with `keep`.
    fn draw(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        source: &wgpu::TextureView,
        other: &wgpu::TextureView,
        target: &wgpu::TextureView,
        keep: bool,
    ) {
        let cached = self
            .inputs
            .groups
            .iter()
            .position(|(a, b, _)| a == source && b == other);
        let index = cached.unwrap_or_else(|| {
            let texture = |binding, view| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            };
            let bindings = self.finish.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene finish"),
                layout: &self.finish.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.finish.uniform.as_entire_binding(),
                    },
                    texture(1, source),
                    texture(2, &self.inputs.depth),
                    texture(3, other),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.finish.sampler),
                    },
                ],
            });
            self.inputs.groups.push((source.clone(), other.clone(), bindings));
            self.inputs.groups.len() - 1
        });
        let bindings = &self.inputs.groups[index].2;
        let load = if keep {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene finish"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bindings, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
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
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

// The temporal reconstruction kernel depends only on the pixel shift.
// The fourth lane of each row pads the uniform to a vec4.
fn temporal_weights(shift: Vec2) -> [[f32; 4]; 3] {
    let mut rows = [[0.0; 4]; 3];
    for (y, row) in rows.iter_mut().enumerate() {
        for (x, weight) in row[..3].iter_mut().enumerate() {
            let off = Vec2::new(x as f32 - 1.0, y as f32 - 1.0) - shift;
            *weight = (-2.29 * off.length_squared()).exp();
        }
    }
    rows
}

/// Where in the pixel frame `n` is drawn, -0.5 to 0.5: Halton's (2, 3).
fn jitter(n: u32) -> Vec2 {
    let halton = |base: u32| {
        let (mut index, mut share, mut sum) = (n % JITTERS + 1, 1.0, 0.0);
        while index > 0 {
            share /= base as f32;
            sum += share * (index % base) as f32;
            index /= base;
        }
        sum - 0.5
    };
    Vec2::new(halton(2), halton(3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::camera::Camera;

    #[test]
    fn occlusion_resolve_keeps_the_clamped_depth_weighted_footprint() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_encoded_to_rgba};
        let Ok(gpu) = Gpu::headless() else { return };
        let mut finish = SceneFinish::new(
            &gpu,
            SceneFinishSettings {
                occlusion: 1.,
                ..Default::default()
            },
        );
        let hdr = HdrTarget::new(&gpu, 13, 9);
        // Zero-initialized depth projects to one. The second channel puts
        // some taps on a different surface, including at the clamped edges.
        let camera = Camera {
            near: 1.,
            far: 2.,
            ..Default::default()
        };
        let _ = finish.begin(&gpu, hdr.size, camera.projection(1.), Mat4::IDENTITY);
        let targets = finish.targets_of(&hdr).unwrap();
        let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("occlusion fixture"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("scene_finish.wgsl"),
                    "
                @fragment fn fixture(@builtin(position) p: vec4f) -> @location(0) vec4f {
                    let i = u32(p.y) * 7u + u32(p.x);
                    return vec4f(f32(i % 8u) / 8.0, select(1.0, 2.0, i % 3u == 0u), 0.0, 0.0);
                }"
                )
                .into(),
            ),
        });
        let fill = pipeline(&gpu.device, &finish.layout, &shader, "fixture", OCCLUSION_FORMAT, None);
        let resolve = pipeline(
            &gpu.device,
            &finish.layout,
            &shader,
            "occlude_main",
            OFFSCREEN_FORMAT,
            None,
        );
        let pixels = render_encoded_to_rgba(&gpu, 13, 9, wgpu::Color::BLACK, |encoder, out| {
            let mut pass = Pass::new(&finish, targets, &hdr);
            pass.draw(encoder, &fill, &finish.blank, &finish.blank, &targets.occlusion, false);
            pass.draw(encoder, &resolve, &finish.blank, &targets.occlusion, out, false);
        });
        for (index, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let x = (index as i32 % 13 + 1) / 2 - 2;
            let y = (index as i32 / 13 + 1) / 2 - 2;
            let mut sum = 0_f32;
            let mut weight = 1e-4;
            for row in y..y + 4 {
                for col in x..x + 4 {
                    let i = row.clamp(0, 4) * 7 + col.clamp(0, 6);
                    let w = if i % 3 == 0 { 1e-4 } else { 1.0001 };
                    sum += (i % 8) as f32 / 8. * w;
                    weight += w;
                }
            }
            let raw = sum / weight;
            let bounced = ((raw * 0.42 - 0.62) * raw + 1.2) * raw;
            let expected = (raw.max(bounced) * 255.).round() as u8;
            assert!(
                pixel[0].abs_diff(expected) <= 1,
                "pixel {index}: {pixel:?} vs {expected}"
            );
        }
    }

    #[test]
    fn direct_display_matches_the_intermediate_film_target() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, render_encoded_to_rgba};
        let Ok(gpu) = Gpu::headless() else { return };
        let settings = SceneFinishSettings {
            temporal: true,
            sharpness: 0.5,
            glow: 0.05,
            dither: 1.,
            film: Some(Film {
                exposure: 1.9,
                contrast: 1.28,
                saturation: 1.12,
                dark_saturation: 0.6,
            }),
            ..Default::default()
        };
        let post = ImageProcessingPostProcess::new(&gpu, OFFSCREEN_FORMAT);
        let hdr = HdrTarget::new(&gpu, 127, 65);
        let mut direct = SceneFinish::new(&gpu, settings);
        let mut reference = SceneFinish::new(&gpu, settings);
        for r in [0.003, 0.18, 1.0, 5.0] {
            let draw = |finish: &mut SceneFinish, fused| {
                let _ = finish.begin(&gpu, hdr.size, Camera::default().projection(1.95), Mat4::IDENTITY);
                render_encoded_to_rgba(&gpu, hdr.size.0, hdr.size.1, wgpu::Color::BLACK, |encoder, output| {
                    let clear = wgpu::Color {
                        r,
                        g: 0.17,
                        b: 0.8,
                        a: 1.,
                    };
                    drop(begin_main_pass(encoder, &hdr.color, &hdr.depth, clear));
                    if fused {
                        finish.display(&gpu, encoder, &hdr, &post, output);
                    } else {
                        let scene = finish.finish(encoder, &hdr);
                        hdr.resolve_through(
                            &gpu,
                            encoder,
                            &post,
                            &ImageProcessingConfiguration::default(),
                            Some(scene),
                            output,
                        );
                    }
                })
            };
            let a = draw(&mut direct, true);
            let b = draw(&mut reference, false);
            assert!(direct.targets.as_ref().unwrap().output.get().is_none());
            assert!(reference.targets.as_ref().unwrap().output.get().is_some());
            let max = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
            assert!(max <= 1, "largest channel difference {max}");
        }
    }

    #[test]
    fn finish_reuses_both_history_bindings_and_replaces_the_hdr_views() {
        let Ok(gpu) = Gpu::headless() else { return };
        let settings = SceneFinishSettings {
            temporal: true,
            glow: 0.1,
            occlusion: 0.5,
            ..Default::default()
        };
        let mut finish = SceneFinish::new(&gpu, settings);
        let record = |finish: &mut SceneFinish, hdr: &HdrTarget| {
            let _ = finish.begin(&gpu, hdr.size, Camera::default().projection(1.0), Mat4::IDENTITY);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            finish.occlude(&mut encoder, hdr);
            let _ = finish.finish(&mut encoder, hdr);
            gpu.queue.submit([encoder.finish()]);
            let inputs = finish.targets.as_ref().unwrap().inputs.borrow();
            let inputs = inputs.as_ref().unwrap();
            assert_eq!(inputs.color, hdr.color);
            assert_eq!(inputs.depth, hdr.depth);
            inputs.groups.iter().map(|(_, _, b)| b.clone()).collect::<Vec<_>>()
        };
        let hdr = HdrTarget::new(&gpu, 64, 64);
        let first = record(&mut finish, &hdr);
        let both = record(&mut finish, &hdr);
        assert!(both.len() > first.len());
        assert_eq!(record(&mut finish, &hdr), both);
        for size in [64, 96] {
            let new = HdrTarget::new(&gpu, size, size);
            let changed = record(&mut finish, &new);
            assert_eq!(first.len(), changed.len());
            assert!(changed.iter().all(|b| !both.contains(b)));
        }
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    #[test]
    fn temporal_kernel_tracks_subpixel_shift() {
        let centre = temporal_weights(Vec2::ZERO);
        assert_eq!(centre[1][1], 1.0);
        assert_eq!(centre[0][1], centre[1][2]);
        let shifted = temporal_weights(Vec2::new(0.375, -0.125));
        assert!(shifted[1][2] > shifted[1][0]);
        assert!(shifted[0][1] > shifted[2][1]);
        assert_eq!(shifted[0][3], 0.0);
    }

    #[test]
    fn jitter_stays_in_the_pixel_and_averages_to_its_centre() {
        let all: Vec<Vec2> = (0..JITTERS).map(jitter).collect();
        assert!(all.iter().all(|j| j.abs().max_element() < 0.5));
        let mean = all.iter().sum::<Vec2>() / JITTERS as f32;
        assert!(mean.length() < 0.05, "{mean}");
    }

    #[test]
    fn the_shader_reads_depth_back_as_the_projection_wrote_it() {
        let p = Camera {
            near: 0.05,
            far: 120.0,
            ..Camera::default()
        }
        .projection(1.6);
        for z in [0.1_f32, 3.0, 80.0] {
            let clip = p * glam::Vec4::new(0.3, -0.2, z, 1.0);
            let back = p.w_axis.z / (clip.z / clip.w - p.z_axis.z);
            assert!((back - z).abs() < z * 1e-3, "{back} for {z}");
        }
    }
}
