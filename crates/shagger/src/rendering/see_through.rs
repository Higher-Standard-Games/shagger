//! Port of SHAG `src/engine/rendering/SeeThrough.ts`: a soft circle round a
//! target (the player) where whatever stands between the camera and the
//! target is cut away, so a third-person or isometric view never loses the
//! target behind a wall or a roof. In the cut, the hidden geometry is drawn
//! back as ink lines over the scene, so the walls and roofs still read as
//! shapes.
//!
//! Two parts:
//! - the cut in the world's shader (`world.wgsl`, SHAG's `SeeThroughPlugin`)
//!   discards, with an ordered dither that softens the circle's rim, every
//!   fragment inside the circle that is nearer the camera than the target
//!   and higher than the target's feet by `lift` (so the ground the target
//!   stands on stays);
//! - a ghost pass of the same cut fragments, from which an ink pass draws
//!   outlines (silhouettes and creases) and a faint wash inside the cut.
//!
//! Off by default. `target` is the point to keep in view (Babylon axes),
//! for example the player's feet.
//!
//! What changed:
//! - SHAG adds a material plugin to the given meshes' materials (and copies
//!   of their ShaderMaterials' shaders). SHAGGER's world draws with one
//!   shader, so the cut is in it, for every world surface:
//!   [`WorldRenderer::set_see_through`] with [`SeeThrough::cut_uniforms`].
//!   Models are not cut.
//! - The per-frame observer is [`SeeThrough::before_render`], with the view
//!   in a [`SeeView`]; the ghost and ink passes are
//!   [`SeeThrough::apply`], given a closure that draws the world's geometry
//!   ([`WorldRenderer::draw_geometry`]); it returns the inked colour.
//! - `cutDepth` is not needed: the passes that read depth read the scene's
//!   depth buffer, which the cut fragments never wrote.
//! - `cap` (painting the insides the cut lays bare) is not drawn yet: the
//!   world would need its back faces drawn while the cut is on.
//! - The settings, the blocker boxes and the ink's numbers are
//!   `shagger_shared::rendering::see_through`, re-exported here.

use bytemuck::{Pod, Zeroable};

use crate::babylon::maths::math_vector::{Matrix, Vector3, project};
use crate::effects::post_pass::{
    Bind, PassInput, bind_group, clamp_sampler, fullscreen_pass, render_target, sampler_entry, texture_entry,
    uniform_buffer, uniform_entry,
};
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HDR_FORMAT;
use crate::rendering::world_geometry::WorldVertex;
use crate::rendering::world_renderer::DEPTH_FORMAT;
#[cfg(doc)]
use crate::rendering::world_renderer::WorldRenderer;
use shagger_shared::js::{js_hypot, js_max};
pub use shagger_shared::rendering::see_through::*;

/// Rows of [`SeeCutUniforms`] in the world's globals.
pub const SEE_CUT_ROWS: usize = 4 + BLOCKER_SLOTS * 2;

/// The ghost's target: distance from the eye and rim, full float.
const GHOST_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

/// The view a frame is drawn from, as the cut needs it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeeView {
    /// `camera.globalPosition`.
    pub eye: Vector3,
    /// `scene.getTransformMatrix()`: view times projection in Babylon's
    /// order, which is glam's `view_projection(aspect).to_cols_array()`.
    pub transform: Matrix,
    /// The render size in pixels.
    pub width: f64,
    pub height: f64,
    /// The engine's `isNDCHalfZRange` (true for SHAGGER's 0..1 depth).
    pub half_z: bool,
}

/// `CutState`: the cut, shared by the world's shader, the ghost and the ink.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutState {
    /// Target x, y, z (Babylon axes) and its distance from the camera.
    pub target: [f64; 4],
    /// Circle centre on screen (pixels, origin bottom left) and radius (pixels).
    pub circle: [f64; 3],
    /// Render height in pixels.
    pub height: f64,
    /// x lift above the target's feet, y margin nearer than the target, z rim softness (0..1).
    pub params: [f64; 3],
    /// Colour of the cut's section (rgb) and 1 to paint it, 0 not to.
    pub cap: [f64; 4],
    /// x 1 to cut only inside the blocker boxes, y share of their fragments kept.
    pub mode: [f64; 4],
    /// Blocker boxes: min xyz with w its fade, then max xyz.
    pub boxes: [[f64; 4]; BLOCKER_SLOTS * 2],
    pub on: bool,
}

impl Default for CutState {
    fn default() -> Self {
        Self {
            target: [0.0; 4],
            circle: [0.0; 3],
            height: 1.0,
            params: [0.0; 3],
            cap: [0.0; 4],
            mode: [0.0; 4],
            boxes: [[0.0; 4]; BLOCKER_SLOTS * 2],
            on: false,
        }
    }
}

/// The cut as `world.wgsl`'s `SeeCut` takes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeeCutUniforms {
    pub state: CutState,
}

fn f4(v: [f64; 4]) -> [f32; 4] {
    v.map(|x| x as f32)
}

impl SeeCutUniforms {
    /// target; circle with the height; params with 1 (on); mode; the boxes.
    #[must_use]
    pub fn rows(&self) -> [[f32; 4]; SEE_CUT_ROWS] {
        let s = &self.state;
        let mut rows = [[0.0; 4]; SEE_CUT_ROWS];
        rows[0] = f4(s.target);
        rows[1] = f4([s.circle[0], s.circle[1], s.circle[2], s.height]);
        rows[2] = f4([s.params[0], s.params[1], s.params[2], if s.on { 1.0 } else { 0.0 }]);
        rows[3] = f4(s.mode);
        for (row, b) in rows[4..].iter_mut().zip(&s.boxes) {
            *row = f4(*b);
        }
        rows
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GhostUniforms {
    view_proj: [f32; 16],
    eye: [f32; 4],
    target: [f32; 4],
    circle: [f32; 4],
    params: [f32; 4],
    mode: [f32; 4],
    scale: [f32; 4],
    boxes: [[f32; 4]; BLOCKER_SLOTS * 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkUniforms {
    texel: [f32; 4],
    ink: [f32; 4],
    ink_color: [f32; 4],
    screen_texel: [f32; 4],
}

struct Targets {
    screen: (u32, u32),
    ghost_size: (u32, u32),
    ghost: wgpu::TextureView,
    ghost_depth: wgpu::TextureView,
    output: wgpu::TextureView,
}

struct Resources {
    layout: wgpu::BindGroupLayout,
    ghost: wgpu::RenderPipeline,
    ink: wgpu::RenderPipeline,
    ghost_uniforms: wgpu::Buffer,
    ink_uniforms: wgpu::Buffer,
    linear: wgpu::Sampler,
    nearest: wgpu::Sampler,
    targets: Option<Targets>,
}

/// `SeeThrough`.
pub struct SeeThrough {
    pub settings: SeeThroughSettings,
    /// Boxes (Babylon axes) of what blocks the view of the target, each with
    /// a fade 0..1; while set, only fragments inside them are made
    /// see-through (at most [`BLOCKER_SLOTS`]; an empty list cuts nothing).
    /// `None` cuts whatever is between.
    pub blockers: Option<Vec<SeeThroughBlocker>>,
    /// The point to keep in view (Babylon axes), e.g. the player's feet; `None` cuts nothing.
    pub target: Option<Vector3>,
    state: CutState,
    resources: Option<Resources>,
}

impl Default for SeeThrough {
    fn default() -> Self {
        Self::new()
    }
}

impl SeeThrough {
    #[must_use]
    pub fn new() -> Self {
        Self {
            settings: DEFAULT_SEE_THROUGH,
            blockers: None,
            target: None,
            state: CutState::default(),
            resources: None,
        }
    }

    /// `enabled`.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.state.on
    }

    /// `enabled = value`. Off frees the ghost's targets.
    pub fn set_enabled(&mut self, value: bool) {
        self.state.on = value;
        if !value && let Some(r) = &mut self.resources {
            r.targets = None;
        }
    }

    /// The cut as it stands (after the last [`Self::before_render`]).
    #[must_use]
    pub fn state(&self) -> &CutState {
        &self.state
    }

    /// The cut for the world's shader, or `None` while off.
    #[must_use]
    pub fn cut_uniforms(&self) -> Option<SeeCutUniforms> {
        self.state.on.then_some(SeeCutUniforms { state: self.state })
    }

    /// The observer SHAG runs before each frame: place the circle round the
    /// target as `view` sees it. Call it once a frame, before the world's
    /// `prepare`, while the see-through is on.
    pub fn before_render(&mut self, view: &SeeView) {
        if !self.state.on {
            return;
        }
        let Some(target) = self.target else {
            self.state.circle = [-1e6, -1e6, 1.0];
            return;
        };
        let s = self.settings;
        let (width, height) = (view.width, view.height);
        // The circle sits round the target's middle, a little above the feet
        let middle = target.add(Vector3::new(0.0, s.lift * 2.0, 0.0));
        let projected = project(middle, &view.transform, [0.0, 0.0, width, height], view.half_z);
        self.state.target = [target.x, target.y, target.z, Vector3::distance(view.eye, target)];
        self.state.circle = [projected.x, height - projected.y, s.radius * height];
        self.state.height = height;
        self.state.params = [s.lift, s.margin, s.softness];
        // Blockers are made see-through, not cut open: no section then
        let blockers = self.blockers.is_some();
        let c = s.cap_color;
        self.state.cap = [c[0], c[1], c[2], if s.cap && !blockers { 1.0 } else { 0.0 }];
        self.state.mode = [if blockers { 1.0 } else { 0.0 }, s.keep, 0.0, 0.0];
        self.state.boxes = blocker_boxes(self.blockers.as_deref());
    }

    /// `cuts`: whether a world point is cut away this frame, by the same test
    /// as the shaders (without the rim's dither), so a click can go through
    /// what the player cannot see to the ground behind it.
    #[must_use]
    pub fn cuts(&self, world: Vector3, view: &SeeView) -> bool {
        let Some(target) = self.target.filter(|_| self.state.on) else {
            return false;
        };
        let (width, height) = (view.width, view.height);
        let p = project(world, &view.transform, [0.0, 0.0, width, height], view.half_z);
        let c = self.state.circle;
        let r = js_hypot(&[p.x - c[0], height - p.y - c[1]]) / js_max(c[2], 1.0);
        let s = &self.settings;
        if r >= 1.0 || world.y < target.y + s.lift {
            return false;
        }
        if Vector3::distance(world, view.eye) > self.state.target[3] - s.margin {
            return false;
        }
        // A blocker made see-through counts as cut once it is mostly faded in
        self.blockers.is_none() || blocked_at(self.blockers.as_deref(), [world.x, world.y, world.z]) > 0.5
    }

    /// The ghost and ink passes: `draw` draws the surfaces that can be cut
    /// into the ghost target, with its pipeline bound (vertex buffer 0 laid
    /// out as [`WorldVertex`]; usually
    /// `|pass| world.draw_geometry(pass, &visible)`, see
    /// [`WorldRenderer::draw_geometry`]), and the ink is drawn over `input`
    /// from it. Returns the inked colour, or `None` while off, without a
    /// target or with `outlines` off (the ink would change nothing).
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        input: PassInput<'_>,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) -> Option<&wgpu::TextureView> {
        if !self.state.on || self.target.is_none() || !self.settings.outlines {
            return None;
        }
        let screen = input.hdr.size;
        let (gw, gh) = ghost_size(f64::from(screen.0), f64::from(screen.1), self.settings.depth_scale);
        let ghost_size = (gw as u32, gh as u32);
        let s = &self.state;
        let camera = input.camera;
        let eye = camera.position;
        let aspect = screen.0 as f32 / screen.1.max(1) as f32;
        let mut boxes = [[0.0f32; 4]; BLOCKER_SLOTS * 2];
        for (b, v) in boxes.iter_mut().zip(&s.boxes) {
            *b = f4(*v);
        }
        let ghost_uniforms = GhostUniforms {
            view_proj: camera.view_projection(aspect).to_cols_array(),
            eye: [eye.x, eye.y, eye.z, gh as f32],
            target: f4(s.target),
            circle: f4([s.circle[0], s.circle[1], s.circle[2], 0.0]),
            params: f4([s.params[0], s.params[1], s.params[2], 0.0]),
            mode: f4(s.mode),
            scale: f4([f64::from(screen.0) / gw, f64::from(screen.1) / gh, 0.0, 0.0]),
            boxes,
        };
        let ink = see_ink_uniforms(&self.settings, (gw, gh), true);
        let ink_uniforms = InkUniforms {
            texel: f4([ink.texel[0], ink.texel[1], 0.0, 0.0]),
            ink: f4(ink.ink),
            ink_color: f4([ink.ink_color[0], ink.ink_color[1], ink.ink_color[2], 0.0]),
            screen_texel: f4([
                1.0 / f64::from(screen.0.max(1)),
                1.0 / f64::from(screen.1.max(1)),
                0.0,
                0.0,
            ]),
        };
        let r = self.resources.get_or_insert_with(|| Resources::new(gpu));
        if r.targets
            .as_ref()
            .is_none_or(|t| t.screen != screen || t.ghost_size != ghost_size)
        {
            r.targets = Some(Targets {
                screen,
                ghost_size,
                ghost: render_target(gpu, "see-through ghost", ghost_size, GHOST_FORMAT),
                ghost_depth: depth_target(gpu, ghost_size),
                output: render_target(gpu, "see-through ink", screen, HDR_FORMAT),
            });
        }
        gpu.queue
            .write_buffer(&r.ghost_uniforms, 0, bytemuck::bytes_of(&ghost_uniforms));
        gpu.queue
            .write_buffer(&r.ink_uniforms, 0, bytemuck::bytes_of(&ink_uniforms));
        let t = r.targets.as_ref().expect("made above");
        let group = |source: &wgpu::TextureView, ghost: &wgpu::TextureView| {
            bind_group(
                gpu,
                "see-through",
                &r.layout,
                &[
                    (0, Bind::Buffer(&r.ghost_uniforms)),
                    (1, Bind::Buffer(&r.ink_uniforms)),
                    (2, Bind::View(source)),
                    (3, Bind::View(ghost)),
                    (4, Bind::Sampler(&r.linear)),
                    (5, Bind::Sampler(&r.nearest)),
                ],
            )
        };
        {
            // The ghost reads no textures: bind the source twice (any view will do)
            let ghost_group = group(input.source, input.source);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("see-through ghost"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.ghost,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.ghost_depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&r.ghost);
            pass.set_bind_group(0, &ghost_group, &[]);
            draw(&mut pass);
        }
        let ink_group = group(input.source, &t.ghost);
        fullscreen_pass(encoder, "see-through ink", &t.output, &r.ink, &ink_group);
        Some(&t.output)
    }
}

fn depth_target(gpu: &Gpu, size: (u32, u32)) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("see-through ghost depth"),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

impl Resources {
    fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let mut ghost_uniform = uniform_entry(0);
        ghost_uniform.visibility = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("see-through"),
            entries: &[
                ghost_uniform,
                uniform_entry(1),
                texture_entry(2, true),
                texture_entry(3, false),
                sampler_entry(4, true),
                sampler_entry(5, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("see_through.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("see-through"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline =
            |label, vertex: &str, buffers: &[Option<wgpu::VertexBufferLayout<'_>>], fragment: &str, format, depth| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers,
                    },
                    // ghostMaterial.backFaceCulling = false
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: depth,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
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
        let world_vertex = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<WorldVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3],
        };
        let ghost = pipeline(
            "see-through ghost",
            "vs_ghost",
            &[Some(world_vertex)],
            "fs_ghost",
            GHOST_FORMAT,
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
        );
        let ink = pipeline("see-through ink", "vs_main", &[], "fs_ink", HDR_FORMAT, None);
        Self {
            layout,
            ghost,
            ink,
            ghost_uniforms: uniform_buffer(gpu, "see-through ghost", std::mem::size_of::<GhostUniforms>()),
            ink_uniforms: uniform_buffer(gpu, "see-through ink", std::mem::size_of::<InkUniforms>()),
            linear: clamp_sampler(gpu, "see-through", true),
            nearest: clamp_sampler(gpu, "see-through ghost", false),
            targets: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::post_pass::test_frames::scene;
    use crate::rendering::camera::Camera;

    fn struct_size(module: &wgpu::naga::Module, name: &str) -> usize {
        module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .map(|(_, t)| t.inner.size(module.to_ctx()) as usize)
            .expect(name)
    }

    #[test]
    fn the_shader_validates_and_its_uniforms_match() {
        let module = wgpu::naga::front::wgsl::parse_str(include_str!("see_through.wgsl")).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
        assert_eq!(struct_size(&module, "Ghost"), std::mem::size_of::<GhostUniforms>());
        assert_eq!(struct_size(&module, "Ink"), std::mem::size_of::<InkUniforms>());
    }

    #[test]
    fn the_cut_rows_are_the_world_shaders() {
        let mut see = SeeThrough::new();
        assert!(see.cut_uniforms().is_none());
        see.set_enabled(true);
        see.target = Some(Vector3::new(0.0, 0.0, 0.0));
        see.settings.lift = 0.0;
        see.before_render(&SeeView {
            eye: Vector3::new(0.0, 300.0, -300.0),
            transform: crate::babylon::maths::math_vector::from_values([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
            width: 640.0,
            height: 360.0,
            half_z: true,
        });
        let rows = see.cut_uniforms().expect("on").rows();
        // The circle's centre is the target's middle on screen; the radius a share of the height
        assert_eq!(rows[1], [320.0, 180.0, (0.26 * 360.0) as f32, 360.0]);
        assert_eq!(rows[2][3], 1.0);
        // No blockers: every box empty (min above max)
        assert_eq!(rows[4], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(rows[5], [0.0; 4]);
    }

    #[test]
    fn the_pipelines_build_and_without_a_target_nothing_is_drawn() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        drop(Resources::new(&gpu));
        let camera = Camera::default();
        let (hdr, mut encoder) = scene(&gpu, wgpu::Color::BLACK, 1.0);
        let mut see = SeeThrough::new();
        see.set_enabled(true);
        assert!(
            see.apply(&gpu, &mut encoder, PassInput::scene(&hdr, &camera), |_| {})
                .is_none()
        );
        see.target = Some(Vector3::new(0.0, 0.0, 0.0));
        see.settings.outlines = false;
        assert!(
            see.apply(&gpu, &mut encoder, PassInput::scene(&hdr, &camera), |_| {})
                .is_none()
        );
        see.settings.outlines = true;
        assert!(
            see.apply(&gpu, &mut encoder, PassInput::scene(&hdr, &camera), |_| {})
                .is_some()
        );
        gpu.queue.submit([encoder.finish()]);
    }
}
