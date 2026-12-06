//! Port of SHAG `src/engine/lighting/ReflectionVolumes.ts`: boxes in a map
//! whose surfaces reflect a cubemap of the static world (the shading is
//! `BspReflectionPlugin`, in `world.wgsl`).
//!
//! Each volume captures one cubemap from a point inside it (by default its
//! middle, lifted `probe_height` above it, so a floor volume captures from
//! standing height). A capture is a 256-pixel cube with mipmaps, so a
//! blurred reflection costs nothing extra. Volumes are data: a game reads
//! them from its map's entities and hands them over.
//!
//! What changed:
//! - SHAG captures from a scene observer once every mesh and texture is
//!   ready, and again 120 frames later for streamed textures. SHAGGER's
//!   world is ready when it is built, so [`ReflectionVolumes::build`] makes
//!   the cubes and the game calls [`ReflectionVolumes::capture`] with the
//!   world (and sky) once; [`ReflectionVolumes::recapture`] marks them for
//!   the next `capture` (`capture` does nothing while none is pending).
//! - SHAG's `include` test is the batch mask `capture` takes (as
//!   `WorldRenderer::draw_visible` takes it); the capture sees every batch
//!   the mask keeps, whatever the camera's visibility.
//! - SHAG attaches its plugin to the materials `build` is given. Here the
//!   game hands the world [`ReflectionVolumes::receiver`] each frame
//!   (`WorldRenderer::set_reflections`); `capture` binds the cubes
//!   (`WorldRenderer::set_reflection_cubes`).
//! - The cubes hold linear light (`HDR_FORMAT`) in wgpu's cube layout, so
//!   they need no flip.

use glam::{Mat4, Vec3};

use crate::loader::bsp::bsp_reflection_plugin::{
    MAX_REFLECTION_VOLUMES, ReflectionGlobals, ReflectionReceiver, ReflectionVolume, reflection_uniforms,
};
use crate::rendering::gpu::Gpu;
use crate::rendering::hdr_target::HDR_FORMAT;
use crate::rendering::sky_renderer::SkyRenderer;
use crate::rendering::world_renderer::{DEPTH_FORMAT, WorldRenderer};
pub use shagger_shared::lighting::reflection_volumes::*;

/// Mip levels of a [`PROBE_SIZE`] cube, down to one texel.
pub const PROBE_MIPS: u32 = PROBE_SIZE.ilog2() + 1;

/// The cube faces in layer order, each looking along its axis with the up
/// that puts its texels where a cube lookup finds them.
const FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::NEG_Z),
    (Vec3::NEG_Y, Vec3::Z),
    (Vec3::Z, Vec3::Y),
    (Vec3::NEG_Z, Vec3::Y),
];

const MIP_WGSL: &str = r"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;

struct VertexOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    var out: VertexOut;
    out.clip = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

// One bilinear tap in the middle of each 2x2 block: their mean.
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    return textureSampleLevel(source, source_sampler, in.uv, 0.0);
}
";

/// `ReflectionVolumes`.
pub struct ReflectionVolumes {
    /// The live volumes (at most [`MAX_REFLECTION_VOLUMES`]).
    pub volumes: Vec<ReflectionVolume>,
    pub globals: ReflectionGlobals,
    cubes: Vec<wgpu::Texture>,
    views: Vec<wgpu::TextureView>,
    pending: bool,
}

impl Default for ReflectionVolumes {
    fn default() -> Self {
        Self::new()
    }
}

impl ReflectionVolumes {
    #[must_use]
    pub fn new() -> Self {
        Self {
            volumes: Vec::new(),
            globals: ReflectionGlobals::default(),
            cubes: Vec::new(),
            views: Vec::new(),
            pending: false,
        }
    }

    /// Makes a cube for each volume (up to four), to be taken by the next
    /// [`capture`](Self::capture). Returns how many volumes are live.
    pub fn build(&mut self, gpu: &Gpu, specs: &[ReflectionVolumeSpec]) -> usize {
        self.dispose();
        for spec in specs.iter().take(MAX_REFLECTION_VOLUMES) {
            let cube = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("reflection volume"),
                size: wgpu::Extent3d {
                    width: PROBE_SIZE,
                    height: PROBE_SIZE,
                    depth_or_array_layers: 6,
                },
                mip_level_count: PROBE_MIPS,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                // Copied from to read a capture back
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            self.views.push(cube.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            }));
            self.cubes.push(cube);
            self.volumes.push(volume_from_spec(spec));
        }
        self.pending = !self.volumes.is_empty();
        self.volumes.len()
    }

    /// Take every capture again (after the world changed), at the next
    /// [`capture`](Self::capture).
    pub fn recapture(&mut self) {
        self.pending = !self.volumes.is_empty();
    }

    /// Whether a capture is waiting.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.pending
    }

    /// Renders every pending capture now: the batches `mask` keeps (and the
    /// sky) from each volume's probe, with a 90° view from `near` to `far`,
    /// then the mipmaps, and binds the cubes to `world`. The world's camera
    /// is left at the last face: `prepare` it again before the frame draws.
    /// Returns whether anything was captured.
    pub fn capture(
        &mut self,
        gpu: &Gpu,
        world: &mut WorldRenderer,
        sky: Option<&SkyRenderer>,
        mask: &[bool],
        near: f32,
        far: f32,
    ) -> bool {
        if !self.pending {
            return false;
        }
        self.pending = false;
        // While capturing, the surfaces reflect nothing and bind blank cubes
        self.globals.capturing = true;
        world.set_reflections(Some(&self.receiver()));
        world.set_reflection_cubes(gpu, None);
        let projection = glam::camera::lh::proj::directx::perspective(std::f32::consts::FRAC_PI_2, 1.0, near, far);
        let depth = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("reflection volume depth"),
                size: wgpu::Extent3d {
                    width: PROBE_SIZE,
                    height: PROBE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        #[allow(clippy::cast_possible_truncation)]
        for (volume, cube) in self.volumes.iter().zip(&self.cubes) {
            let eye = Vec3::new(volume.probe[0] as f32, volume.probe[1] as f32, volume.probe[2] as f32);
            for (layer, (forward, up)) in FACES.iter().enumerate() {
                let view = glam::camera::lh::view::look_to_mat4(eye, *forward, *up);
                world.prepare(gpu, projection * view, eye);
                if let Some(sky) = sky {
                    sky.prepare_view(gpu, view, projection, eye);
                }
                let target = layer_view(cube, layer as u32, 0);
                let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("reflection volume"),
                });
                {
                    let mut pass =
                        crate::rendering::offscreen::begin_main_pass(&mut encoder, &target, &depth, wgpu::Color::BLACK);
                    if let Some(sky) = sky {
                        sky.draw(&mut pass);
                    }
                    world.draw_visible(&mut pass, mask);
                }
                // One face at a time: each needs its own camera in the globals
                gpu.queue.submit([encoder.finish()]);
            }
        }
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("reflection volume mips"),
        });
        generate_cube_mips(gpu, &mut encoder, &self.cubes);
        gpu.queue.submit([encoder.finish()]);
        self.globals.capturing = false;
        world.set_reflection_cubes(gpu, Some(&self.views));
        world.set_reflections(Some(&self.receiver()));
        true
    }

    /// Follow the camera; call once a frame.
    pub fn update(&mut self, eye: Vec3) {
        self.globals.eye = [f64::from(eye.x), f64::from(eye.y), f64::from(eye.z)];
    }

    /// What the world takes this frame (`WorldRenderer::set_reflections`):
    /// `hardBindForSubMesh`.
    #[must_use]
    pub fn receiver(&self) -> ReflectionReceiver {
        ReflectionReceiver {
            uniforms: reflection_uniforms(&self.volumes, &self.globals, false),
        }
    }

    /// The volumes' cubes, in volume order.
    #[must_use]
    pub fn cube_views(&self) -> &[wgpu::TextureView] {
        &self.views
    }

    /// The cube of volume `index`, for reading back.
    #[must_use]
    pub fn cube(&self, index: usize) -> Option<&wgpu::Texture> {
        self.cubes.get(index)
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.volumes.len()
    }

    /// Drops the volumes and their cubes. Unbind them from the world first
    /// (`set_reflections(None)` and `set_reflection_cubes(gpu, None)`).
    pub fn dispose(&mut self) {
        self.volumes.clear();
        for cube in self.cubes.drain(..) {
            cube.destroy();
        }
        self.views.clear();
        self.pending = false;
        self.globals.capturing = false;
    }
}

/// One face of one mip level of a cube, as a 2D view.
fn layer_view(cube: &wgpu::Texture, layer: u32, level: u32) -> wgpu::TextureView {
    cube.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: layer,
        array_layer_count: Some(1),
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

/// Fills every cube's mip levels from its first, each face from the level
/// above (a 2x2 box filter), as Babylon's `generateMipMaps` does.
fn generate_cube_mips(gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, cubes: &[wgpu::Texture]) {
    if cubes.is_empty() {
        return;
    }
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("reflection volume mips"),
        source: wgpu::ShaderSource::Wgsl(MIP_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("reflection volume mips"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("reflection volume mips"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("reflection volume mips"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("reflection volume mips"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    for cube in cubes {
        for level in 1..cube.mip_level_count() {
            for layer in 0..6 {
                let source = layer_view(cube, layer, level - 1);
                let target = layer_view(cube, layer, level);
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("reflection volume mips"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("reflection volume mips"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

/// The world-to-face matrices [`ReflectionVolumes::capture`] uses for a
/// probe at `eye` (projection times view), in layer order.
#[must_use]
pub fn face_matrices(eye: Vec3, near: f32, far: f32) -> [Mat4; 6] {
    let projection = glam::camera::lh::proj::directx::perspective(std::f32::consts::FRAC_PI_2, 1.0, near, far);
    FACES.map(|(forward, up)| projection * glam::camera::lh::view::look_to_mat4(eye, forward, up))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mip_shader_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(MIP_WGSL).expect("parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validates");
    }

    #[test]
    fn a_probe_cube_mips_down_to_one_texel() {
        assert_eq!(PROBE_MIPS, 9);
    }

    #[test]
    fn each_face_looks_along_its_axis() {
        let eye = Vec3::new(10.0, 20.0, 30.0);
        let faces = face_matrices(eye, 1.0, 1000.0);
        for (m, (forward, _)) in faces.iter().zip(FACES) {
            let p = m.project_point3(eye + forward * 100.0);
            assert!(p.x.abs() < 1e-4 && p.y.abs() < 1e-4, "{p}");
            assert!(p.z > 0.0 && p.z < 1.0);
        }
    }

    /// An IEEE half to f32 (normal numbers and zero are all the test needs).
    fn half(bits: u16) -> f32 {
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        if exponent == 0 {
            return 0.0;
        }
        let value = (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15);
        if bits & 0x8000 == 0 { value } else { -value }
    }

    #[test]
    fn the_mips_average_each_face_down_to_one_texel() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut volumes = ReflectionVolumes::new();
        let spec = ReflectionVolumeSpec {
            max: [64.0; 3],
            ..ReflectionVolumeSpec::default()
        };
        assert_eq!(volumes.build(&gpu, &[spec; 6]), MAX_REFLECTION_VOLUMES);
        assert!(volumes.is_pending());
        assert_eq!(volumes.volumes[0].probe, [32.0, 80.0, 32.0]);
        let cube = volumes.cube(0).expect("cube");
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        // Each face its own grey
        for layer in 0..6u32 {
            let target = layer_view(cube, layer, 0);
            let grey = f64::from(layer + 1) / 8.0;
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: grey,
                            g: grey,
                            b: grey,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        generate_cube_mips(&gpu, &mut encoder, &volumes.cubes[..1]);
        let row = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * 6,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: cube,
                mip_level: PROBE_MIPS - 1,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 6,
            },
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let data = slice.get_mapped_range().expect("mapped");
        for layer in 0..6usize {
            let at = layer * row as usize;
            let red = half(u16::from_le_bytes([data[at], data[at + 1]]));
            #[allow(clippy::cast_precision_loss)]
            let want = (layer + 1) as f32 / 8.0;
            assert!((red - want).abs() < 1e-3, "face {layer}: {red} {want}");
        }
        drop(data);
        volumes.dispose();
        assert_eq!(volumes.count(), 0);
        assert!(!volumes.is_pending());
    }
}
