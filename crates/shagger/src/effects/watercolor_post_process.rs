//! Port of SHAG `src/engine/effects/WatercolorPostProcess.ts`: repaints the
//! frame as a watercolour on paper.
//!
//! Four passes over the HDR scene, ahead of image processing:
//!
//!   scene ─▶ density ─▶ blur H ─▶ blur V ─▶ composite
//!
//! The chain works in pigment density (optical density, Beer-Lambert) rather
//! than RGB: a colour c on paper p is the density d = -ln(c / p), and the final
//! pixel is p * exp(-d). Densities add like layered glazes, edges and
//! granulation scale density, and anything with no pigment is bare paper.
//!
//!  - density: colour to density, read through a slow noise displacement (hand
//!    tremor). Optionally laid down in one pigment (a monochrome study), rolled
//!    off toward a darkest wash, thinned with distance, and the sky painted
//!    lighter.
//!  - blur: a separable Gaussian of the density.
//!  - composite: brush dabs (off by default), the wet edge (pigment pooled in a
//!    thin line where a wash dried), edge darkening and paper gaps from the
//!    difference of Gaussians, colour bleeding across depth edges, granulation
//!    into the paper's valleys, a wobbling ink outline from depth, and the
//!    paper with its relief.
//!
//! Every noise and the paper are looked up at the pixel plus an offset that
//! follows the camera's yaw and pitch, so they stay on the "sheet" while the
//! view turns instead of sliding over the world (the shower-door effect).
//!
//! The scene colour arrives linear (image processing runs later). The
//! density pass reads it in display space, as the eye judges paint, and the
//! composite writes linear again for image processing to finish.
//!
//! What changed:
//! - The TypeScript attaches Babylon post-processes to the camera, ahead of
//!   DefaultRenderingPipeline. Here [`WatercolorPostProcess::apply`] runs the
//!   passes over an [`HdrTarget`] and returns the painted colour; the frame
//!   hands that to image processing instead of the target's own colour
//!   ([`HdrTarget::resolve_through`]).
//! - Depth: the TypeScript renders its own `DepthRenderer` (linear view
//!   depth, alpha-blended meshes left out). Here a first pass turns the
//!   scene's depth buffer into the same linear depth; what drew without
//!   writing depth (blended surfaces) is left out there too.
//! - The settings, the pigment's absorbance and the view angles are
//!   `shagger_shared::effects::watercolor_post_process`, re-exported here.

use bytemuck::{Pod, Zeroable};

use crate::rendering::camera::Camera;
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::{HDR_FORMAT, HdrTarget};
use crate::rendering::world_renderer::{Rgba8Image, upload_texture};
use shagger_shared::effects::watercolor_paper::{PAPER_SIZE, paper_rgba};
pub use shagger_shared::effects::watercolor_post_process::*;

/// Babylon's DepthRenderer target: half floats.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// The shader's `Uniforms`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Uniforms {
    texel: [f32; 2],
    screen: [f32; 2],
    paper_offset: [f32; 2],
    direction: [f32; 2],
    paper_color: [f32; 4],
    ink_color: [f32; 4],
    paint: [f32; 4],
    wash: [f32; 4],
    pigment_abs: [f32; 4],
    paper: [f32; 4],
    edges: [f32; 4],
    outline: [f32; 4],
    dabs: [f32; 4],
    depth: [f32; 4],
}

fn v4(v: [f64; 4]) -> [f32; 4] {
    v.map(|x| x as f32)
}

fn rgb4(c: &Rgb, w: f64) -> [f32; 4] {
    v4([c[0], c[1], c[2], w])
}

impl Uniforms {
    /// `density.onApply` and `composite.onApply`: every uniform of the two.
    fn new(
        s: &WatercolorSettings,
        texture_space: bool,
        size: (u32, u32),
        offset: [f64; 2],
        near_far: (f32, f32),
    ) -> Self {
        let (w, h) = (f64::from(size.0.max(1)), f64::from(size.1.max(1)));
        let screen = if texture_space { 0.0 } else { 1.0 };
        let abs = pigment_absorbance(&s.pigment_color, &s.paper_color);
        let paper_scale = PAPER_SIZE as f64 * s.paper_zoom.max(0.1);
        // texture2D(paperSampler, px / paper.x, 1.5): the level of detail the
        // GPU picks there (paper texels per pixel), plus the bias.
        let paper_level = ((PAPER_SIZE as f64 / paper_scale).log2() + 1.5).max(0.0);
        Self {
            texel: [(1.0 / w) as f32, (1.0 / h) as f32],
            screen: [w as f32, h as f32],
            paper_offset: [offset[0] as f32, offset[1] as f32],
            direction: [0.0; 2],
            paper_color: rgb4(&s.paper_color, s.blur.clamp(0.0, 12.0)),
            ink_color: rgb4(&s.ink_color, 0.0),
            paint: v4([
                s.wobble * screen,
                s.wobble_scale.max(1.0),
                s.strength,
                s.darkest.max(0.05),
            ]),
            wash: v4([s.pigment, s.distance_fade, s.sky_wash, 0.0]),
            pigment_abs: rgb4(&abs, 0.0),
            paper: v4([paper_scale, s.relief * screen, s.grain * screen, paper_level]),
            edges: v4([s.edge_darken, s.gaps, s.bleed, s.wet_edge]),
            outline: v4([
                s.outline,
                s.outline_width,
                s.outline_wobble,
                s.outline_threshold.max(1e-3),
            ]),
            dabs: v4([s.dabs * screen, s.dab_length.max(1.0), s.dab_width.max(1.0), 0.0]),
            depth: [near_far.0, near_far.1, 0.0, 0.0],
        }
    }
}

/// The targets of one size.
struct Targets {
    size: (u32, u32),
    depth: wgpu::TextureView,
    density: wgpu::TextureView,
    blur_h: wgpu::TextureView,
    blur_v: wgpu::TextureView,
    output: wgpu::TextureView,
}

impl Targets {
    fn new(gpu: &Gpu, size: (u32, u32)) -> Self {
        let make = |label, format| {
            gpu.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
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
        };
        Self {
            size,
            depth: make("watercolor depth", DEPTH_FORMAT),
            density: make("watercolor density", HDR_FORMAT),
            blur_h: make("watercolor blur h", HDR_FORMAT),
            blur_v: make("watercolor blur v", HDR_FORMAT),
            output: make("watercolor", HDR_FORMAT),
        }
    }
}

/// The GPU side, made when the pass is first used.
struct Resources {
    layout: wgpu::BindGroupLayout,
    depth_layout: wgpu::BindGroupLayout,
    depth: wgpu::RenderPipeline,
    density: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    /// Density and composite, blur H, blur V.
    uniforms: [wgpu::Buffer; 3],
    clamp_sampler: wgpu::Sampler,
    paper_sampler: wgpu::Sampler,
    paper: wgpu::TextureView,
    /// Bound where a pass reads nothing.
    blank: wgpu::TextureView,
    targets: Option<Targets>,
}

/// `WatercolorPostProcess`.
pub struct WatercolorPostProcess {
    pub settings: WatercolorSettings,
    /// The world's paint is baked into its textures (painted lightmaps):
    /// leave out everything anchored to the screen (tremor, granulation,
    /// paper relief, dabs), so nothing slides over the world; edges and the
    /// outline stay.
    pub texture_space: bool,
    enabled: bool,
    view: ViewAngles,
    resources: Option<Resources>,
}

impl Default for WatercolorPostProcess {
    fn default() -> Self {
        Self::new()
    }
}

impl WatercolorPostProcess {
    #[must_use]
    pub fn new() -> Self {
        Self {
            settings: DEFAULT_WATERCOLOR,
            texture_space: false,
            enabled: false,
            view: ViewAngles::default(),
            resources: None,
        }
    }

    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// `setEnabled`. Turning it off frees the targets; the pipelines and the
    /// paper stay for the next time.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled && let Some(r) = &mut self.resources {
            r.targets = None;
        }
    }

    /// `set`: change settings; they apply on the next frame.
    pub fn set(&mut self, settings: WatercolorSettings) {
        self.settings = settings;
    }

    /// Paints `hdr` and returns the painted colour (linear, [`HDR_FORMAT`],
    /// the target's size), or `None` when the pass is off. `camera` is the
    /// view the scene was drawn from. `hdr`'s depth must be the scene's
    /// (its texture is bound for reading).
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &HdrTarget,
        camera: &Camera,
    ) -> Option<&wgpu::TextureView> {
        if !self.enabled {
            return None;
        }
        let forward = camera.forward();
        self.view
            .update([f64::from(forward.x), f64::from(forward.y), f64::from(forward.z)]);
        let offset = self.view.paper_offset(f64::from(hdr.size.1), f64::from(camera.fov_y));
        let uniforms = Uniforms::new(
            &self.settings,
            self.texture_space,
            hdr.size,
            offset,
            (camera.near, camera.far),
        );
        let r = self.resources.get_or_insert_with(|| Resources::new(gpu));
        if r.targets.as_ref().is_none_or(|t| t.size != hdr.size) {
            r.targets = Some(Targets::new(gpu, hdr.size));
        }
        let mut blur_h = uniforms;
        blur_h.direction = [uniforms.texel[0], 0.0];
        let mut blur_v = uniforms;
        blur_v.direction = [0.0, uniforms.texel[1]];
        for (buffer, value) in r.uniforms.iter().zip([uniforms, blur_h, blur_v]) {
            gpu.queue.write_buffer(buffer, 0, bytemuck::bytes_of(&value));
        }
        r.encode(gpu, encoder, hdr);
        r.targets.as_ref().map(|t| &t.output)
    }
}

fn fullscreen_pass(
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

impl Resources {
    fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("watercolor"),
            entries: &[
                uniform(0),
                texture(1),
                texture(2),
                texture(3),
                texture(4),
                sampler(5),
                sampler(6),
            ],
        });
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("watercolor depth"),
            entries: &[
                uniform(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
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
        let shader = device.create_shader_module(wgpu::include_wgsl!("watercolor_post_process.wgsl"));
        let pipeline = |label, layout: &wgpu::BindGroupLayout, entry, format| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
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
        };
        let uniforms = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("watercolor"),
                size: std::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("watercolor"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        // createPaperTexture: repeating, trilinear, with mipmaps.
        let paper_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("watercolor paper"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        let paper = upload_texture(
            gpu,
            "watercolor paper",
            &Rgba8Image {
                width: PAPER_SIZE as u32,
                height: PAPER_SIZE as u32,
                pixels: paper_rgba(),
            },
        )
        .create_view(&wgpu::TextureViewDescriptor::default());
        let blank = upload_texture(gpu, "watercolor blank", &Rgba8Image::solid([0, 0, 0, 255]))
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            depth: pipeline("watercolor depth", &depth_layout, "fs_depth", DEPTH_FORMAT),
            density: pipeline("watercolor density", &layout, "fs_density", HDR_FORMAT),
            blur: pipeline("watercolor blur", &layout, "fs_blur", HDR_FORMAT),
            composite: pipeline("watercolor composite", &layout, "fs_composite", HDR_FORMAT),
            layout,
            depth_layout,
            uniforms,
            clamp_sampler,
            paper_sampler,
            paper,
            blank,
            targets: None,
        }
    }

    fn bind(
        &self,
        gpu: &Gpu,
        uniforms: &wgpu::Buffer,
        source: &wgpu::TextureView,
        density: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let view = wgpu::BindingResource::TextureView;
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("watercolor"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: view(source),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: view(density),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: view(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: view(&self.paper),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.paper_sampler),
                },
            ],
        })
    }

    fn encode(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, hdr: &HdrTarget) {
        let Some(t) = &self.targets else { return };
        let scene_depth = hdr.depth_texture.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..wgpu::TextureViewDescriptor::default()
        });
        let depth_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("watercolor depth"),
            layout: &self.depth_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&scene_depth),
                },
            ],
        });
        fullscreen_pass(encoder, "watercolor depth", &t.depth, &self.depth, &depth_group);
        let density = self.bind(gpu, &self.uniforms[0], &hdr.color, &self.blank, &t.depth);
        fullscreen_pass(encoder, "watercolor density", &t.density, &self.density, &density);
        let blur_h = self.bind(gpu, &self.uniforms[1], &t.density, &self.blank, &self.blank);
        fullscreen_pass(encoder, "watercolor blur h", &t.blur_h, &self.blur, &blur_h);
        let blur_v = self.bind(gpu, &self.uniforms[2], &t.blur_h, &self.blank, &self.blank);
        fullscreen_pass(encoder, "watercolor blur v", &t.blur_v, &self.blur, &blur_v);
        let composite = self.bind(gpu, &self.uniforms[0], &t.blur_v, &t.density, &t.depth);
        fullscreen_pass(encoder, "watercolor composite", &t.output, &self.composite, &composite);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babylon::post_processes::image_processing_post_process::{
        ImageProcessingConfiguration, ImageProcessingPostProcess,
    };
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};

    /// One frame cleared to `clear` (depth 1: all sky), through the pass
    /// when `paint`, image processed; the mean RGB.
    fn frame(gpu: &Gpu, pass: &mut WatercolorPostProcess, clear: wgpu::Color) -> [f64; 3] {
        let (w, h) = (96, 64);
        let hdr = HdrTarget::new(gpu, w, h);
        let post = ImageProcessingPostProcess::new(gpu, OFFSCREEN_FORMAT);
        let out = output_texture(gpu, w, h);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        drop(begin_main_pass(&mut encoder, &hdr.color, &hdr.depth, clear));
        let painted = pass.apply(gpu, &mut encoder, &hdr, &Camera::default());
        hdr.resolve_through(
            gpu,
            &mut encoder,
            &post,
            &ImageProcessingConfiguration::default(),
            painted,
            &view,
        );
        let rgba = read_back(gpu, encoder, &out, w, h);
        let mut sum = [0.0; 3];
        for p in rgba.as_chunks::<4>().0 {
            for c in 0..3 {
                sum[c] += f64::from(p[c]);
            }
        }
        sum.map(|s| s / f64::from(w * h))
    }

    #[test]
    fn white_is_bare_paper_and_black_is_a_wash() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut pass = WatercolorPostProcess::new();
        let white = wgpu::Color::WHITE;
        assert_eq!(
            frame(&gpu, &mut pass, white).map(f64::round),
            [255.0; 3],
            "off: the scene as it is"
        );
        pass.set_enabled(true);
        let paper = frame(&gpu, &mut pass, white);
        let expected = DEFAULT_WATERCOLOR.paper_color.map(|c| c * 255.0);
        for c in 0..3 {
            assert!(
                (paper[c] - expected[c]).abs() < 3.0,
                "white paints bare paper: {paper:?} {expected:?}"
            );
        }
        // Black sky: the darkest wash, thinned by the sky wash.
        let black = frame(&gpu, &mut pass, wgpu::Color::BLACK);
        let g = 1.2 * (1.0 - (-(1e-3_f64.ln() * -0.8) / 1.2).exp()) * 0.6;
        for c in 0..3 {
            let want = expected[c] * (-g).exp();
            assert!((black[c] - want).abs() < 6.0, "black: {black:?}, about {want}");
        }
        pass.set_enabled(false);
        assert_eq!(frame(&gpu, &mut pass, white).map(f64::round), [255.0; 3]);
    }

    #[test]
    fn the_shader_validates_and_its_uniforms_match() {
        let module = wgpu::naga::front::wgsl::parse_str(include_str!("watercolor_post_process.wgsl")).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
        let size = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Uniforms"))
            .map(|(_, t)| t.inner.size(module.to_ctx()))
            .expect("Uniforms");
        assert_eq!(size as usize, std::mem::size_of::<Uniforms>());
    }

    #[test]
    fn texture_space_leaves_out_the_screen_anchored_terms() {
        let s = DEFAULT_WATERCOLOR;
        let screen = Uniforms::new(&s, false, (800, 600), [0.0, 0.0], (1.0, 100.0));
        let texture = Uniforms::new(&s, true, (800, 600), [0.0, 0.0], (1.0, 100.0));
        assert_eq!(screen.paint[0], 1.5);
        assert_eq!(texture.paint[0], 0.0);
        assert_eq!(texture.paper[1], 0.0);
        assert_eq!(texture.paper[2], 0.0);
        assert_eq!(texture.outline, screen.outline);
        // 1.8 screen pixels per paper texel: level log2(1 / 1.8) + 1.5
        assert!((screen.paper[3] - ((1.0f64 / 1.8).log2() + 1.5) as f32).abs() < 1e-6);
        assert_eq!(screen.paper_color[3], 4.0);
    }
}
