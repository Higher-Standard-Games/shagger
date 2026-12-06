//! Port of SHAG `src/engine/rendering/PixelLayer.ts`: draws chosen models
//! (map models, props) at a fraction of the screen resolution and
//! composites them back as big square pixels, with a dark outline round each
//! silhouette and optional colour levels, so 3D models in the map read as
//! pixel art next to the pixel-textured world.
//!
//! Each frame:
//!  1. The game draws the layer's models into [`PixelLayer::target`] (screen
//!     size / `pixel_size`, cleared by [`PixelLayer::begin`]) with the main
//!     camera, and leaves them out of the main view.
//!  2. [`PixelLayer::apply`], first in the post chain, stores their
//!     camera-space Z and replaces each screen pixel with its layer cell
//!     where that cell is covered and nearer than the scene's depth at the
//!     pixel (so the world and other models in front still hide it, at full
//!     resolution). An uncovered cell next to a covered one becomes outline.
//!
//! [`PixelLayer::depth_map`] exposes the layer's depth so later passes
//! (the diorama's mist and depth of field, the ink) can treat the models as
//! present. The composite needs the scene's depth (camera-space Z, 0 where
//! nothing is drawn) without the layer: pass one in, or the layer makes its
//! own from the scene's depth buffer.
//!
//! Off by default: nothing is made until `pixel_size` is set to 2 or more.
//!
//! What changed: SHAG hides the layer's meshes from every view but its own
//! targets (and the ones that opt in with `includeIn`). SHAGGER's renderers
//! draw what they are given, so `add`, `remove` and `includeIn` are the
//! game's: draw the models into the layer's target instead of the scene.
//! The numbers are `shagger_shared::rendering::pixel_layer`.

use bytemuck::{Pod, Zeroable};

use crate::effects::post_pass::{
    Bind, PassInput, bind_group, clamp_sampler, fullscreen_pass, fullscreen_pipeline, render_target, sampler_entry,
    texture_entry, uniform_buffer, uniform_entry,
};
use crate::effects::view_depth::ViewDepth;
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::{HDR_FORMAT, HdrTarget};
pub use shagger_shared::rendering::pixel_layer::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    layer_size: [f32; 4],
    params: [f32; 4],
    outline_color: [f32; 4],
    edges: [f32; 4],
    texel: [f32; 4],
}

struct Resources {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    nearest: wgpu::Sampler,
    output: Option<((u32, u32), wgpu::TextureView)>,
}

struct Layer {
    pixel_size: u32,
    screen: (u32, u32),
    target: HdrTarget,
}

/// `PixelLayer`.
pub struct PixelLayer {
    pub settings: PixelLayerSettings,
    layer: Option<Layer>,
    depth: ViewDepth,
    own_scene_depth: ViewDepth,
    resources: Option<Resources>,
}

impl Default for PixelLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl PixelLayer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            settings: DEFAULT_PIXEL_LAYER,
            layer: None,
            depth: ViewDepth::new(),
            own_scene_depth: ViewDepth::new(),
            resources: None,
        }
    }

    /// `active`: built (`pixel_size` 2 or more at the last [`Self::update`]).
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.layer.is_some()
    }

    /// `update`: applies `settings` for a render of `screen` pixels: builds,
    /// resizes or tears down the layer. Call it once a frame, before drawing
    /// into [`Self::target`].
    pub fn update(&mut self, gpu: &Gpu, screen: (u32, u32)) {
        let Some(size) = layer_pixel_size(&self.settings) else {
            self.teardown();
            return;
        };
        if self
            .layer
            .as_ref()
            .is_some_and(|l| l.pixel_size == size && l.screen == screen)
        {
            return;
        }
        let (w, h) = layer_cells(f64::from(screen.0), f64::from(screen.1), size);
        self.layer = Some(Layer {
            pixel_size: size,
            screen,
            target: HdrTarget::new(gpu, w as u32, h as u32),
        });
    }

    /// The layer's colour and depth (cells), where the game draws the
    /// layer's models with the main camera; `None` while off.
    #[must_use]
    pub fn target(&self) -> Option<&HdrTarget> {
        self.layer.as_ref().map(|l| &l.target)
    }

    /// A pass over [`Self::target`] cleared to transparent black and far
    /// depth (SHAG's `clearColor` (0, 0, 0, 0)), for drawing the models;
    /// `None` while off.
    pub fn begin<'e>(&self, encoder: &'e mut wgpu::CommandEncoder) -> Option<wgpu::RenderPass<'e>> {
        let target = self.target()?;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pixel layer"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &target.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// `depthMap`: the layer's depth (camera-space Z, 0 where empty, cells),
    /// made by the last [`Self::apply`], for passes that should see the models.
    #[must_use]
    pub fn depth_map(&self) -> Option<&wgpu::TextureView> {
        self.layer.as_ref()?;
        self.depth.map()
    }

    /// The composite's numbers this frame (see `pixel_layer_uniforms`), or
    /// `None` while off.
    #[must_use]
    pub fn uniforms(&self, fov: f64, scene_depth: bool) -> Option<PixelLayerUniforms> {
        let size = self.layer.as_ref()?.target.size;
        Some(pixel_layer_uniforms(
            &self.settings,
            (f64::from(size.0), f64::from(size.1)),
            Some(fov),
            scene_depth,
        ))
    }

    /// The composite, first in the chain: the layer over `input`. `scene_depth`
    /// is the scene's camera-space depth without the layer, or `None` for the
    /// layer to make it from `input`'s depth buffer. Returns the colour, or
    /// `None` while off.
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: PassInput<'_>,
        scene_depth: Option<&wgpu::TextureView>,
    ) -> Option<&wgpu::TextureView> {
        let layer = self.layer.as_ref()?;
        let camera = input.camera;
        let layer_depth = self.depth.update(gpu, encoder, &layer.target, camera);
        let scene_depth = match scene_depth {
            Some(view) => view,
            None => self.own_scene_depth.update(gpu, encoder, input.hdr, camera),
        };
        let size = layer.target.size;
        let screen = input.hdr.size;
        let u = pixel_layer_uniforms(
            &self.settings,
            (f64::from(size.0), f64::from(size.1)),
            Some(f64::from(camera.fov_y)),
            true,
        );
        let f = |v: [f64; 4]| v.map(|x| x as f32);
        let c = u.outline_color;
        let uniforms = Uniforms {
            layer_size: f(u.layer_size),
            params: f(u.params),
            outline_color: f([c[0], c[1], c[2], u.clean]),
            edges: f(u.edges),
            texel: [1.0 / screen.0.max(1) as f32, 1.0 / screen.1.max(1) as f32, 0.0, 0.0],
        };
        let r = self.resources.get_or_insert_with(|| Resources::new(gpu));
        if r.output.as_ref().is_none_or(|(s, _)| *s != screen) {
            r.output = Some((screen, render_target(gpu, "pixel layer composite", screen, HDR_FORMAT)));
        }
        gpu.queue.write_buffer(&r.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let group = bind_group(
            gpu,
            "pixel layer composite",
            &r.layout,
            &[
                (0, Bind::Buffer(&r.uniforms)),
                (1, Bind::View(input.source)),
                (2, Bind::View(&layer.target.color)),
                (3, Bind::View(layer_depth)),
                (4, Bind::View(scene_depth)),
                (5, Bind::Sampler(&r.nearest)),
            ],
        );
        let (_, output) = r.output.as_ref().expect("made above");
        fullscreen_pass(encoder, "pixel layer composite", output, &r.pipeline, &group);
        Some(output)
    }

    fn teardown(&mut self) {
        self.layer = None;
        self.depth.release();
        self.own_scene_depth.release();
        if let Some(r) = &mut self.resources {
            r.output = None;
        }
    }

    /// `dispose`.
    pub fn dispose(&mut self) {
        self.teardown();
    }
}

impl Resources {
    fn new(gpu: &Gpu) -> Self {
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixel layer composite"),
            entries: &[
                uniform_entry(0),
                texture_entry(1, false),
                texture_entry(2, false),
                texture_entry(3, false),
                texture_entry(4, false),
                sampler_entry(5, false),
            ],
        });
        let shader = gpu.device.create_shader_module(wgpu::include_wgsl!("pixel_layer.wgsl"));
        Self {
            pipeline: fullscreen_pipeline(gpu, "pixel layer composite", &shader, &layout, "fs_main", HDR_FORMAT),
            layout,
            uniforms: uniform_buffer(gpu, "pixel layer composite", std::mem::size_of::<Uniforms>()),
            nearest: clamp_sampler(gpu, "pixel layer composite", false),
            output: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::post_pass::test_frames::{SIZE, close, finish, grey, scene, validate};
    use crate::rendering::camera::Camera;

    #[test]
    fn the_shader_validates_and_its_uniforms_match() {
        assert_eq!(
            validate(include_str!("pixel_layer.wgsl")),
            std::mem::size_of::<Uniforms>()
        );
    }

    /// Fills the layer with one colour at one depth (or clears it empty).
    fn fill(layer: &PixelLayer, encoder: &mut wgpu::CommandEncoder, colour: Option<wgpu::Color>, depth: f32) {
        let target = layer.target().expect("on");
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test layer"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(colour.unwrap_or(wgpu::Color::TRANSPARENT)),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &target.depth,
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
    }

    #[test]
    fn covered_cells_in_front_replace_the_scene_and_behind_it_do_not() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let camera = Camera::default();
        let mut layer = PixelLayer::new();
        layer.update(&gpu, SIZE);
        assert!(
            !layer.is_active()
                && layer
                    .begin(&mut gpu.device.create_command_encoder(&Default::default()))
                    .is_none()
        );
        layer.settings.pixel_size = 4.0;
        layer.update(&gpu, SIZE);
        assert_eq!(layer.target().expect("on").size, (16, 12));

        let run = |layer: &mut PixelLayer, colour, depth| {
            let (hdr, mut encoder) = scene(&gpu, grey(0.3), 0.5);
            fill(layer, &mut encoder, colour, depth);
            let painted = layer.apply(&gpu, &mut encoder, PassInput::scene(&hdr, &camera), None);
            assert!(painted.is_some());
            finish(&gpu, &hdr, encoder, painted)
        };
        let base = {
            let (hdr, encoder) = scene(&gpu, grey(0.3), 0.5);
            finish(&gpu, &hdr, encoder, None)
        };
        let white = {
            let (hdr, encoder) = scene(&gpu, grey(1.0), 0.5);
            finish(&gpu, &hdr, encoder, None)
        };
        // Empty: the scene as it was
        assert!(close(run(&mut layer, None, 1.0), base, 1.0));
        // Covered and nearer than the scene: the layer
        assert!(close(run(&mut layer, Some(grey(1.0)), 0.2), white, 1.0));
        assert!(layer.depth_map().is_some());
        // Covered but behind the scene: hidden
        assert!(close(run(&mut layer, Some(grey(1.0)), 0.9), base, 1.0));

        layer.settings.pixel_size = 0.0;
        layer.update(&gpu, SIZE);
        assert!(!layer.is_active() && layer.depth_map().is_none());
    }
}
