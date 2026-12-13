//! Draws [`WorldGeometry`] with wgpu: one vertex and index buffer for the map,
//! the lightmap pages as one array texture (and the deluxe pages as another),
//! and per batch its material passes, each with its base image and the
//! blend, alpha test, cull and depth state its shader gives
//! ([`super::world_materials`]). Opaque passes draw first, then blended ones
//! in batch and pass order (Babylon's transparent queue, unsorted).
//!
//! A pass whose primary stage animates (`tcMod`, `rgbGen`/`alphaGen` waves,
//! `animMap`) is stepped by [`WorldRenderer::animate`] as SHAG's
//! `ShaderAnimationSystem` steps it ([`q3_stage_evaluation`]), its UVs moved
//! by Babylon's texture matrix. `rgbGen const`, `alphaGen const` and
//! distance ramps (`Q3StageColorPlugin`, `Q3DistanceRampPlugin`) apply to
//! every pass.
//!
//! A lightmapped pass finds its companion images as `loadTextures` does:
//! a normal map (read through [`build_bsp_tangents`](crate::loader::bsp::mesh::tangents::build_bsp_tangents)'s
//! frame) and a gloss map, which with deluxe pages adds Qfusion's baked
//! gloss; an opaque pass with both draws as SHAG's generated PBR material.
//! A glow image adds as the emissive, or, with an animated glow stage,
//! draws as an additive shine pass after it (`registerGlowAnimation`).
//!
//! A pass whose stage names an authored cubemap (`surroundmap` or
//! `cubemap`) draws it as `Q3EnvironmentPlugin` does: unlit, its colour the
//! cube sampled along the view ray (surround) or its reflection (cubemap).
//!
//! A `tcGen environment` pass draws its image as Babylon's spherical
//! reflection map as well (`reflectionTexture` in `SPHERICAL_MODE`, no
//! diffuse image). `loadTextures`' other materials draw as it builds them:
//! the glow overlay ShaderMaterial for a base × lightmap + glow shader, the
//! filter blend ShaderMaterial for a multiply pass (both writing display
//! colour, as ShaderMaterials do), and the vertex lighting plugin, which
//! adds game lights to a vertex-lit material surface.
//!
//! Not yet drawn as SHAG draws them: `$cubemap` reflections (a reflection
//! pass is left out), and the sky.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use super::dynamic_lights::{DynamicLight, DynamicLightBlock};
use super::gpu::Gpu;
use super::texture_sampling::ImageSampling;
use super::world_fog_controller::FogUniforms;
use super::world_geometry::{Mover, WorldGeometry, WorldVertex};
use super::world_materials::{
    Blend, GLOSS_SUFFIXES, MissingImage, NORMAL_SUFFIXES, PassState, add_texture_prefixes, build_diffuse_candidates,
    emissive_as_illumination, gloss_exponent, gloss_intensity, missing_image, optional_texture_candidates,
    pbr_micro_surface, should_use_generated_pbr, uses_filter_blend_material, uses_vertex_lighting_plugin,
};
use crate::babylon::materials::texture::get_texture_matrix;
use crate::effects::wash_tones_plugin::WashTonesSettings;
use crate::lighting::caster_shadow_map::CASTER_SHADOW_FORMAT;
use crate::lighting::lightmap_mixer::{LIGHTMAP_MIX_ROWS, LightmapMixReceiver};
use crate::loader::bsp::bsp_caster_shadow_plugin::{CASTER_SHADOW_ROWS, CasterShadowReceiver};
use crate::loader::bsp::bsp_lighting_profile::{
    BspLightingProfile, bsp_lighting_profile, lightmap_intensity_for, scale_bsp_lighting,
};
use crate::loader::bsp::bsp_loader::BspFile;
use crate::loader::bsp::bsp_reflection_plugin::{MAX_REFLECTION_VOLUMES, REFLECTION_ROWS, ReflectionReceiver};
use crate::loader::bsp::mesh::lightmaps::bsp_lightmap_array_rgba;
use crate::loader::shader::q3_shader_types::TcGenMode;
use crate::loader::shader::q3_shader_types::{
    AlphaGenType, BlendFactor, DistanceRamp, Q3ShaderStage, RgbGen, RgbGenType, TcMod, WaveFunc,
};
use crate::loader::shader::q3_stage_evaluation::{TcState, create_tc_state, evaluate_wave_func, step_tc_mods_into};
use crate::loader::texture::skybox_loader::SkyboxFaces;
use crate::loader::texture::texture_extensions::strip_texture_extension;
use crate::rendering::see_through::{SEE_CUT_ROWS, SeeCutUniforms};
use crate::rendering::sky_renderer::upload_cube;

/// The depth buffer format.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    lighting: [f32; 4],
    ambient: [f32; 4],
    /// The camera position (distance ramps).
    eye: [f32; 4],
    /// World fog (`AtmosphericFogPlugin`).
    fog: FogUniforms,
    dynamic: DynamicLightBlock,
    /// The camera's view (soft particles' camera-space Z).
    view: [[f32; 4]; 4],
    /// Soft particles (`Q3SoftParticlePlugin`): near, far, the fade rate,
    /// 1 when the scene depth is bound.
    soft: [f32; 4],
    /// The watercolour's flat tones (`WashTonesPlugin`): `washTones`,
    /// `washShape`, and 1 / blotch, 1 when on, 1 when the lightmapped
    /// surfaces keep their light (their lightmaps are painted).
    wash: [[f32; 4]; 3],
    /// The see-through's cut (`SeeThroughPlugin`): see
    /// [`SeeCutUniforms`](super::see_through::SeeCutUniforms).
    see: [[f32; 4]; SEE_CUT_ROWS],
    /// The caster shadows (`BspCasterShadowPlugin`): see
    /// [`CasterShadowReceiver`](crate::loader::bsp::bsp_caster_shadow_plugin::CasterShadowReceiver).
    caster: [[f32; 4]; CASTER_SHADOW_ROWS],
    /// The reflection volumes (`BspReflectionPlugin`): see
    /// [`ReflectionReceiver`](crate::loader::bsp::bsp_reflection_plugin::ReflectionReceiver).
    reflect: [[f32; 4]; REFLECTION_ROWS],
    /// The lightmap mix (`LightmapMixPlugin`): see
    /// [`LightmapMixReceiver`](crate::lighting::lightmap_mixer::LightmapMixReceiver).
    mix: [[f32; 4]; LIGHTMAP_MIX_ROWS],
}

/// `Q3_SOFT_FADE_RATE`: a soft particle fades in over 50 units of depth.
pub const Q3_SOFT_FADE_RATE: f32 = 0.02;

/// One pass's material uniform.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    /// x: alpha cutoff (negative: no test), y: 1 to take alpha from the
    /// image, z: lighting (0 baked, 1 full bright, 2 vertex colour, 3 the
    /// vertex lighting plugin, 4 glow overlay, 5 baked with the vertex
    /// colour), w: 1 to multiply alpha by the vertex alpha.
    params: [f32; 4],
    /// The texture matrix: U row (xy) and V row (zw).
    uv_rows: [f32; 4],
    /// The texture matrix origin (xy).
    uv_origin: [f32; 4],
    /// Colour and alpha multipliers (`rgbGen`/`alphaGen` const and waves).
    color: [f32; 4],
    /// Distance ramps (from, to, near, far); from = to = 1 when absent.
    ramp_rgb: [f32; 4],
    ramp_alpha: [f32; 4],
    /// Companion surfaces (`tuneCompanionSurfaceMaterial`): x 1 with a
    /// normal map, y 1 with a gloss map, z 1 for the generated PBR material.
    surface: [f32; 4],
    /// x: baked gloss strength (`glossIntensity`), y: gloss exponent,
    /// z: PBR roughness (`1 - microSurface`), w: PBR reflectivity colour.
    gloss: [f32; 4],
    /// x: how world fog meets the pass (`fogPassKind`: 0 mix, 1 additive,
    /// 2 filter).
    fog: [f32; 4],
    /// x: 1 for a soft particle, y: 1 to fade its colour (an additive
    /// `GL_ONE` source) rather than its alpha.
    soft: [f32; 4],
    /// `Q3EnvironmentPlugin`: x 0 without a cube, 1 to sample its
    /// reflection (`cubemap`), 2 to sample along the view ray
    /// (`surroundmap`); y 1 to turn the normal to the side seen
    /// (`TWOSIDEDLIGHTING`).
    environment: [f32; 4],
    /// The world matrix of a mover's batch (`Mover::transform`); the
    /// identity for the rest of the world.
    model: [[f32; 4]; 4],
}

impl MaterialUniform {
    fn set_tc_state(&mut self, state: &TcState) {
        let m = get_texture_matrix(
            state.u_offset,
            state.v_offset,
            state.u_scale,
            state.v_scale,
            state.rotation,
        );
        self.uv_rows = [
            m.u_row[0] as f32,
            m.u_row[1] as f32,
            m.v_row[0] as f32,
            m.v_row[1] as f32,
        ];
        self.uv_origin = [m.origin[0] as f32, m.origin[1] as f32, 0.0, 0.0];
    }
}

/// Where the material uniforms live: a few shared buffers of
/// [`SLAB_SLOTS`] slots each instead of a buffer a pass, with a copy kept
/// here, so a frame's changed uniforms (the animated passes, the movers)
/// reach the GPU in one write a buffer, not one a pass.
struct UniformSlab {
    chunks: Vec<SlabChunk>,
    used: usize,
}

struct SlabChunk {
    buffer: wgpu::Buffer,
    bytes: Vec<u8>,
    /// The byte range written since the last flush.
    dirty: Option<std::ops::Range<usize>>,
}

/// Slots a slab buffer holds.
const SLAB_SLOTS: usize = 64;
/// A slot's size: one uniform, at the offset alignment every adapter takes.
const SLAB_STRIDE: usize = 256;
const _: () = assert!(std::mem::size_of::<MaterialUniform>() <= SLAB_STRIDE);

/// A pass's place in the slab: its buffer and the slot's byte offset.
#[derive(Debug, Clone, Copy)]
struct SlabSlot {
    chunk: usize,
    offset: usize,
}

impl UniformSlab {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            used: 0,
        }
    }

    fn alloc(&mut self, device: &wgpu::Device) -> SlabSlot {
        let (chunk, index) = (self.used / SLAB_SLOTS, self.used % SLAB_SLOTS);
        if chunk == self.chunks.len() {
            self.chunks.push(SlabChunk {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("world materials"),
                    size: (SLAB_SLOTS * SLAB_STRIDE) as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                bytes: vec![0; SLAB_SLOTS * SLAB_STRIDE],
                dirty: None,
            });
        }
        self.used += 1;
        SlabSlot {
            chunk,
            offset: index * SLAB_STRIDE,
        }
    }

    /// The binding a pass's bind group takes for `slot`.
    fn binding(&self, slot: SlabSlot) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.chunks[slot.chunk].buffer,
            offset: slot.offset as u64,
            size: wgpu::BufferSize::new(std::mem::size_of::<MaterialUniform>() as u64),
        })
    }

    /// Writes `uniform` into its slot, for the next [`Self::flush`].
    fn write(&mut self, slot: SlabSlot, uniform: &MaterialUniform) {
        let chunk = &mut self.chunks[slot.chunk];
        let bytes = bytemuck::bytes_of(uniform);
        let range = slot.offset..slot.offset + bytes.len();
        chunk.bytes[range.clone()].copy_from_slice(bytes);
        chunk.dirty = Some(match chunk.dirty.take() {
            Some(d) => d.start.min(range.start)..d.end.max(range.end),
            None => range,
        });
    }

    /// Uploads what changed: one write for each buffer touched.
    fn flush(&mut self, gpu: &Gpu) {
        for chunk in &mut self.chunks {
            if let Some(range) = chunk.dirty.take() {
                gpu.queue
                    .write_buffer(&chunk.buffer, range.start as u64, &chunk.bytes[range]);
            }
        }
    }
}

/// `fogPassKind`: how a pass's blend meets world fog (0 mix, 1 additive,
/// 2 filter).
fn fog_pass_kind(blend: Blend) -> f32 {
    match blend {
        Blend::Opaque | Blend::Combine => 0.0,
        Blend::OneOne | Blend::Add => 1.0,
        Blend::Multiply => 2.0,
    }
}

fn ramp(ramp: Option<DistanceRamp>) -> [f32; 4] {
    ramp.map_or([1.0, 1.0, 0.0, 1.0], |r| {
        [r.from as f32, r.to as f32, r.near as f32, r.far as f32]
    })
}

/// What `ShaderAnimationSystem.registerMaterial` steps for a pass.
struct PassAnimation {
    pass: usize,
    tc_mods: Vec<TcMod>,
    tc_state: TcState,
    rgb_wave: Option<WaveFunc>,
    alpha_wave: Option<WaveFunc>,
    /// `animMap`: the frames' bind groups and their rate.
    frames: Vec<usize>,
    frequency: f64,
    /// The colour the waves scale (`baseColor`, with any `rgbGen const`).
    base_color: [f32; 4],
}

/// A decoded RGBA8 image.
#[derive(Debug, Clone)]
pub struct Rgba8Image {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Rgba8Image {
    /// One white pixel: what a surface whose texture is missing draws with.
    #[must_use]
    pub fn white() -> Self {
        Self::solid([255, 255, 255, 255])
    }

    /// One pixel of a colour.
    #[must_use]
    pub fn solid(rgba: [u8; 4]) -> Self {
        Self {
            width: 1,
            height: 1,
            pixels: rgba.to_vec(),
        }
    }

    /// `createRadialGradientTexture`: white at the centre fading to clear
    /// at the edge, for additive halos with no image.
    #[must_use]
    pub fn radial_gradient() -> Self {
        const SIZE: u32 = 64;
        let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        let half = SIZE as f32 / 2.0;
        for y in 0..SIZE {
            for x in 0..SIZE {
                let d = ((x as f32 + 0.5 - half).hypot(y as f32 + 0.5 - half) / half).min(1.0);
                let v = ((1.0 - d) * 255.0) as u8;
                pixels.extend_from_slice(&[v, v, v, v]);
            }
        }
        Self {
            width: SIZE,
            height: SIZE,
            pixels,
        }
    }
}

/// The fixed-function state a pipeline is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    two_sided: bool,
    blend: Blend,
    depth_write: bool,
    /// Babylon's `zOffset` (`glPolygonOffset(zOffset, 0)`): -2 for a
    /// `polygonOffset` decal, -1 for a shine overlay, -4 for a filter blend.
    z_offset: i8,
}

/// One draw a material pass makes: the surface itself, then any shine
/// overlay.
struct Layer<'a> {
    base_view: String,
    frame_views: Vec<String>,
    /// The stage the animation system steps, if any.
    stage: Option<&'a Q3ShaderStage>,
    params: [f32; 4],
    rgb_gen: Option<RgbGen>,
    alpha: f32,
    ramps: ([f32; 4], [f32; 4]),
    surface: [f32; 4],
    gloss: [f32; 4],
    /// The authored cube it draws and how (`MaterialUniform::environment`).
    environment: Option<(String, f32)>,
    key: PipelineKey,
}

struct DrawPass {
    pipeline: usize,
    bind_group: usize,
    uniform: MaterialUniform,
    slot: SlabSlot,
    first_index: u32,
    index_count: u32,
    /// The batch it draws (an index into `WorldGeometry::batches`).
    batch: usize,
}

pub struct WorldRenderer {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    /// Group 0's parts, to bind other lightmap layers (`set_lightmap_layers`).
    globals_layout: wgpu::BindGroupLayout,
    lightmap: wgpu::Texture,
    lightmap_direction: wgpu::Texture,
    lightmap_sampler: wgpu::Sampler,
    /// Layers bound in place of `lightmap` (painted ones), when any.
    lightmap_override: Option<wgpu::Texture>,
    /// The lightmap mix's sets of every page and their direction pages
    /// (`set_lightmap_mix_layers`; one blank layer each without a mix).
    mix_layers: wgpu::Texture,
    mix_directions: wgpu::Texture,
    /// The mix, from the next `prepare` (`set_lightmap_mix`).
    mix: [[f32; 4]; LIGHTMAP_MIX_ROWS],
    /// The lightmap pages: size, count, whether raw (FBSP), whether deluxe.
    pages: LightmapPages,
    texture_bind_groups: Vec<wgpu::BindGroup>,
    /// `texture_bind_groups` with the images sampled nearest.
    nearest_bind_groups: Vec<wgpu::BindGroup>,
    /// Which of the two draws.
    image_sampling: ImageSampling,
    texture_count: usize,
    missing: Vec<String>,
    passes: Vec<DrawPass>,
    /// The opaque passes lead `passes`; this many of them.
    opaque_count: usize,
    /// Where the additive passes start, after the other blended ones.
    additive_start: usize,
    animations: Vec<PassAnimation>,
    /// `ShaderAnimationSystem.totalTime`.
    total_time: f64,
    /// `Math.random` for `noise` waves (xorshift).
    noise_seed: u64,
    pipelines: Vec<wgpu::RenderPipeline>,
    lighting: [f32; 4],
    ambient: [f32; 4],
    dynamic: DynamicLightBlock,
    /// World fog, from the next `prepare`.
    fog: FogUniforms,
    /// The flat tones, from the next `prepare` (`set_wash_tones`).
    wash: [[f32; 4]; 3],
    /// The see-through's cut, from the next `prepare` (`set_see_through`).
    see: [[f32; 4]; SEE_CUT_ROWS],
    /// The caster shadows, from the next `prepare` (`set_caster_shadow`).
    caster: [[f32; 4]; CASTER_SHADOW_ROWS],
    /// The reflection volumes, from the next `prepare` (`set_reflections`).
    reflect: [[f32; 4]; REFLECTION_ROWS],
    /// Group 3: the caster shadow map (a blank texel without one) and the
    /// reflection volumes' cubes (blank cubes without them).
    caster_layout: wgpu::BindGroupLayout,
    caster_bind_group: wgpu::BindGroup,
    caster_view: wgpu::TextureView,
    reflect_views: [wgpu::TextureView; MAX_REFLECTION_VOLUMES],
    blank_cube: wgpu::TextureView,
    /// Batches another renderer draws (`set_hidden_batches`).
    hidden: Vec<bool>,
    /// Each batch's `func_explosive` brush model, if any.
    brush_models: Vec<Option<usize>>,
    /// Batches whose brush model is disabled (`set_disabled_brush_models`).
    disabled: Vec<bool>,
    /// The brush models that move, and each batch's, if any.
    movers: Vec<Mover>,
    batch_movers: Vec<Option<usize>>,
    /// Seconds the rotators have turned (`move_movers`).
    mover_time: f64,
    /// Each mover's matrix this frame, kept between frames for its storage.
    mover_transforms: Vec<[[f32; 4]; 4]>,
    /// The scene depth soft particles read: its layout, a copy of the main
    /// depth taken between the opaque and blended passes, its size, and
    /// whether this frame reads it.
    soft_layout: wgpu::BindGroupLayout,
    soft_depth: Option<(wgpu::Texture, (u32, u32))>,
    soft_bind_group: wgpu::BindGroup,
    soft_view: [[f32; 4]; 4],
    soft_params: [f32; 4],
    /// Whether something besides soft particles reads the scene depth this
    /// frame (the fog volumes): it is copied without fading soft surfaces.
    depth_reader: bool,
    /// Which batches hold a soft particle pass.
    soft_batches: Vec<bool>,
    /// Every pass's material uniform.
    slab: UniformSlab,
}

fn resize_rgba(source: &Rgba8Image, width: u32, height: u32) -> Rgba8Image {
    let pixels =
        image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(source.width, source.height, source.pixels.as_slice())
            .expect("the pixel count matches the size");
    let scaled = image::imageops::resize(&pixels, width, height, image::imageops::FilterType::Triangle);
    Rgba8Image {
        width,
        height,
        pixels: scaled.into_raw(),
    }
}

pub(crate) fn mip_chain(image: &Rgba8Image) -> Vec<Rgba8Image> {
    mip_chain_owned(image.clone())
}

fn mip_chain_owned(base: Rgba8Image) -> Vec<Rgba8Image> {
    let mut levels = vec![base];
    while let Some(current) = levels.last() {
        if current.width <= 1 && current.height <= 1 {
            break;
        }
        let (w, h) = ((current.width / 2).max(1), (current.height / 2).max(1));
        levels.push(resize_rgba(current, w, h));
    }
    levels
}

/// `image` as the device can take it: larger than its biggest texture,
/// scaled down to fit (Babylon would fail that one texture); empty or cut
/// short, one white texel.
fn fit_to_device(max: u32, image: &Rgba8Image) -> Option<Rgba8Image> {
    let whole =
        image.width > 0 && image.height > 0 && image.pixels.len() == image.width as usize * image.height as usize * 4;
    if !whole {
        return Some(Rgba8Image {
            width: 1,
            height: 1,
            pixels: vec![255; 4],
        });
    }
    let max = max.max(1);
    if image.width <= max && image.height <= max {
        return None;
    }
    let scale = f64::from(max) / f64::from(image.width.max(image.height));
    let (w, h) = (
        ((f64::from(image.width) * scale) as u32).clamp(1, max),
        ((f64::from(image.height) * scale) as u32).clamp(1, max),
    );
    Some(resize_rgba(image, w, h))
}

/// A freshly decoded model image can become level zero without copying its pixels.
pub(super) fn owned_texture_levels(image: Rgba8Image, max_dimension: u32) -> Vec<Rgba8Image> {
    let base = fit_to_device(max_dimension, &image).unwrap_or(image);
    mip_chain_owned(base)
}

/// The mip chain [`upload_texture`] builds for `image` on a device whose
/// largest 2D texture is `max_dimension`. All CPU work, so a loader thread
/// can do it ahead of the upload.
#[must_use]
pub fn texture_levels(image: &Rgba8Image, max_dimension: u32) -> Vec<Rgba8Image> {
    mip_chain_owned(fit_to_device(max_dimension, image).unwrap_or_else(|| image.clone()))
}

pub fn upload_texture(gpu: &Gpu, label: &str, image: &Rgba8Image) -> wgpu::Texture {
    let levels = texture_levels(image, gpu.device.limits().max_texture_dimension_2d);
    upload_levels(gpu, label, &levels)
}

/// Uploads a chain from [`texture_levels`] (the GPU half of [`upload_texture`]).
pub(crate) fn upload_levels(gpu: &Gpu, label: &str, levels: &[Rgba8Image]) -> wgpu::Texture {
    let image = &levels[0];
    if let Some(texture) = super::texture_compression::upload_bc7(gpu, label, levels) {
        return texture;
    }
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // Babylon samples and writes these bytes as they are (no sRGB decode).
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, data) in levels.iter().enumerate() {
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data.pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * data.width),
                rows_per_image: Some(data.height),
            },
            wgpu::Extent3d {
                width: data.width,
                height: data.height,
                depth_or_array_layers: 1,
            },
        );
    }
    texture
}

fn upload_layers(gpu: &Gpu, label: &str, size: u32, layers: u32, rgba: &[u8]) -> wgpu::Texture {
    gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        rgba,
    )
}

/// The lightmap mix's arrays (`WorldRenderer::set_lightmap_mix_layers`):
/// RGBA layers `size` × `size` each.
#[derive(Debug, Clone, Copy)]
pub struct LightmapMixLayers<'a> {
    pub size: u32,
    /// Every set of every page: set `s` of page `p` at layer `s * pages + p`.
    pub layers: &'a [u8],
    /// The sets' direction pages alike, when deluxe.
    pub directions: Option<&'a [u8]>,
}

/// A map's lightmap pages (`WorldRenderer::lightmap_pages`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightmapPages {
    /// Texels across a page.
    pub size: u32,
    /// Pages (layers of the lightmap array).
    pub count: u32,
    /// FBSP pages: raw bytes (SHAG's layered surfaces); IBSP pages go
    /// through the IBSP curve.
    pub raw: bool,
    /// With deluxe (direction) pages.
    pub deluxe: bool,
    /// The light a byte of 255 gives: the map's lightmap intensity
    /// (`lightmapIntensityFor`, with `r_lightmapscale`).
    pub gain: f64,
}

fn globals_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
    [lightmap, direction, mix, mix_directions]: [&wgpu::Texture; 4],
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("world globals"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&array_view(lightmap)),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&array_view(direction)),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&array_view(mix)),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&array_view(mix_directions)),
            },
        ],
    })
}

fn array_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// `r_anisotropy` (Babylon's `anisotropicFilteringLevel`, 4 by default) as
/// a sampler's anisotropy clamp. wgpu takes only powers of two, so a level
/// between them rounds down.
#[must_use]
pub fn sampler_anisotropy(level: f64) -> u16 {
    let level = if level.is_finite() {
        level.clamp(1.0, 16.0) as u16
    } else {
        4
    };
    1 << (15 - level.leading_zeros())
}

impl WorldRenderer {
    /// Uploads the map. The textures are filtered at `r_anisotropy` as it
    /// stands now; a change takes effect with the next map. `textures` loads an image by base path (as
    /// `resolveAndLoadTexture` does, extensions its own business); each
    /// pass's candidates are tried in order. `color_format` is the target's
    /// format.
    pub fn new(
        gpu: &Gpu,
        bsp: &BspFile,
        geometry: &WorldGeometry,
        mut textures: impl FnMut(&str) -> Option<Rgba8Image>,
        environments: &HashMap<String, SkyboxFaces>,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let device = &gpu.device;
        // SHAG's MapLoader: the lightmap gain for the map's format with
        // `r_lightmapscale` on top (IBSP 3, FBSP the authored gain), and an
        // FBSP map's baked-lighting profile scaled to it
        let authored = bsp_lighting_profile(bsp);
        let intensity = lightmap_intensity_for(
            bsp.common.header.is_fbsp,
            Some(crate::core::cvar::with_cvars(|c| {
                crate::rendering::render_vars::render_var(c, "r_lightmapscale")
            })),
            Some(authored.gain),
        );
        let profile = if bsp.common.header.is_fbsp {
            scale_bsp_lighting(authored, intensity)
        } else {
            BspLightingProfile {
                gain: intensity,
                ..authored
            }
        };

        // Lightmap pages as layers; deluxe pages, when present, as a second array.
        let size = bsp.lightmap_size;
        let stride = geometry.lightmap_stride;
        let raw = bsp.common.header.is_fbsp;
        let pages: Vec<&[u8]> = bsp.lightmaps.iter().step_by(stride).map(Vec::as_slice).collect();
        let white_page = vec![255u8; (size * size * 3) as usize];
        let pages = if pages.is_empty() {
            vec![white_page.as_slice()]
        } else {
            pages
        };
        let lightmap = upload_layers(
            gpu,
            "lightmap_layers",
            size,
            pages.len() as u32,
            &bsp_lightmap_array_rgba(&pages, size as usize, raw, false),
        );
        let directions: Vec<&[u8]> = if stride == 2 {
            bsp.lightmaps.iter().skip(1).step_by(2).map(Vec::as_slice).collect()
        } else {
            vec![white_page.as_slice()]
        };
        let direction = upload_layers(
            gpu,
            "lightmap_direction_layers",
            size,
            directions.len() as u32,
            &bsp_lightmap_array_rgba(&directions, size as usize, true, true),
        );

        let lightmap_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lightmap"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // TextureSampling's NEAREST_TEXELS: mag, min and mip nearest.
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("base nearest"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let base_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("base"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: sampler_anisotropy(crate::core::cvar::with_cvars(|c| {
                crate::rendering::render_vars::render_var(c, "r_anisotropy")
            })),
            ..Default::default()
        });

        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world globals"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(1, wgpu::TextureViewDimension::D2Array),
                texture_entry(2, wgpu::TextureViewDimension::D2Array),
                sampler_entry(3),
                texture_entry(4, wgpu::TextureViewDimension::D2Array),
                texture_entry(5, wgpu::TextureViewDimension::D2Array),
            ],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world base texture"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                sampler_entry(1),
                texture_entry(3, wgpu::TextureViewDimension::D2),
                texture_entry(4, wgpu::TextureViewDimension::D2),
                texture_entry(5, wgpu::TextureViewDimension::D2),
                texture_entry(6, wgpu::TextureViewDimension::Cube),
                sampler_entry(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let soft_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world soft depth"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let soft_bind_group = soft_depth_bind_group(gpu, &soft_layout, &soft_depth_texture(gpu, (1, 1)));
        let caster_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world caster shadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                reflect_cube_entry(2),
                reflect_cube_entry(3),
                reflect_cube_entry(4),
                reflect_cube_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let caster_view = blank_caster_shadow(gpu);
        let blank_cube = blank_reflect_cube(gpu);
        let reflect_views: [wgpu::TextureView; MAX_REFLECTION_VOLUMES] = std::array::from_fn(|_| blank_cube.clone());
        let caster_bind_group = caster_shadow_bind_group(gpu, &caster_layout, &caster_view, &reflect_views);

        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blank_layer = [255u8; 4];
        let mix_layers = upload_layers(gpu, "lightmap_mix_layers (none)", 1, 1, &blank_layer);
        let mix_directions = upload_layers(gpu, "lightmap_mix_directions (none)", 1, 1, &blank_layer);
        let globals_bind_group = globals_bind_group(
            gpu,
            &globals_layout,
            &globals_buffer,
            [&lightmap, &direction, &mix_layers, &mix_directions],
            &lightmap_sampler,
        );

        // Images by candidate list, shared between passes; a bind group per
        // pass. Surfaces without companions read a flat normal and no gloss.
        let mut views: HashMap<String, wgpu::TextureView> = HashMap::new();
        let mut found: HashMap<String, String> = HashMap::new();
        let mut by_candidate: HashMap<String, Option<wgpu::TextureView>> = HashMap::new();
        let mut uploaded = 0usize;
        const FLAT_NORMAL: &str = "@flat_normal";
        const NO_GLOSS: &str = "@no_gloss";
        const WHITE: &str = "@white";
        for (key, rgba) in [
            (FLAT_NORMAL, [128, 128, 255, 255]),
            (NO_GLOSS, [0, 0, 0, 255]),
            (WHITE, [255, 255, 255, 255]),
        ] {
            let view =
                upload_texture(gpu, key, &Rgba8Image::solid(rgba)).create_view(&wgpu::TextureViewDescriptor::default());
            views.insert(key.to_owned(), view);
        }
        // Authored cubes (`loadEnvironmentCubemap`'s RawCubeTexture:
        // bilinear, no mip maps), and a black one for passes without.
        const NO_ENVIRONMENT: &str = "@no_environment";
        let environment_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("environment"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut cubes: HashMap<String, wgpu::TextureView> = HashMap::new();
        let black = vec![0u8, 0, 0, 255];
        let black_cube = SkyboxFaces {
            size: 1,
            faces: std::array::from_fn(|_| black.clone()),
            loaded_faces: Vec::new(),
        };
        cubes.insert(NO_ENVIRONMENT.to_owned(), upload_cube(gpu, &black_cube, NO_ENVIRONMENT));
        for (name, faces) in environments {
            cubes.insert(name.clone(), upload_cube(gpu, faces, name));
        }
        let mut texture_bind_groups = Vec::new();
        // The same with the images sampled nearest (`set_image_sampling`).
        let mut nearest_bind_groups = Vec::new();
        let mut slab = UniformSlab::new();
        let mut keys: Vec<PipelineKey> = Vec::new();
        let mut missing = Vec::new();
        let mut opaque = Vec::new();
        let mut blended = Vec::new();
        let soft_batches: Vec<bool> = geometry
            .batches
            .iter()
            .map(|b| {
                b.passes
                    .iter()
                    .any(|p| p.soft_particle == Some(true) && p.is_transparent)
            })
            .collect();
        for (batch_index, batch) in geometry.batches.iter().enumerate() {
            for props in &batch.passes {
                // Only the reflection captured at load draws here.
                if props.generated_cubemap == Some(true) {
                    continue;
                }
                let state = PassState::of(props);
                // An environment material (`Q3EnvironmentPlugin`) whose cube
                // loaded reads no image of its own; otherwise it draws as a
                // plain material, as `loadTextures` falls through.
                let environment = props
                    .environment_map
                    .as_ref()
                    .filter(|m| cubes.contains_key(m.as_str()))
                    .map(|m| {
                        let surround = props.tc_gen.is_some_and(|g| g.mode == TcGenMode::Surround);
                        (m.clone(), if surround { 2.0 } else { 1.0 })
                    });
                let candidates = build_diffuse_candidates(&batch.texture_name, props);
                let fallback = missing_image(props);
                // The view's key and the base path of the image found (none for a fallback).
                let mut view_for =
                    |candidates: &[String], fallback: Option<MissingImage>| -> Option<(String, Option<String>)> {
                        let key = format!("{}|{fallback:?}", candidates.join("|").to_lowercase());
                        if !views.contains_key(&key) {
                            // Candidate lists differ between passes and
                            // companions, but often end at the same file: decode
                            // and upload each file once.
                            let hit = candidates.iter().find_map(|c| {
                                by_candidate
                                    .entry(c.clone())
                                    .or_insert_with(|| {
                                        textures(c).map(|image| {
                                            uploaded += 1;
                                            upload_texture(gpu, c, &image)
                                                .create_view(&wgpu::TextureViewDescriptor::default())
                                        })
                                    })
                                    .clone()
                                    .map(|view| (c, view))
                            });
                            if let Some((candidate, view)) = hit {
                                found.insert(key.clone(), strip_texture_extension(candidate).to_owned());
                                views.insert(key.clone(), view);
                                return Some((key.clone(), found.get(&key).cloned()));
                            }
                            let image = match fallback? {
                                MissingImage::RadialGradient => Rgba8Image::radial_gradient(),
                                MissingImage::Black => Rgba8Image::solid([0, 0, 0, 255]),
                                MissingImage::White => Rgba8Image::white(),
                                MissingImage::Untextured => {
                                    missing.push(batch.texture_name.clone());
                                    Rgba8Image::white()
                                }
                            };
                            uploaded += 1;
                            let view = upload_texture(gpu, &batch.texture_name, &image)
                                .create_view(&wgpu::TextureViewDescriptor::default());
                            views.insert(key.clone(), view);
                        }
                        let path = found.get(&key).cloned();
                        Some((key, path))
                    };
                let (base_view, base_path) = if environment.is_some() {
                    (WHITE.to_owned(), None)
                } else {
                    view_for(&candidates, Some(fallback)).expect("a fallback always gives an image")
                };
                // Companion images (`loadOptionalTexture`): the normal and
                // gloss maps of a lit surface, beside its found base image.
                let stage = props.primary_stage.as_ref();
                // animMap frames (missing ones left out, as SHAG filters them).
                let frame_views: Vec<String> = stage
                    .filter(|_| props.needs_animation)
                    .and_then(|s| s.anim_map.as_ref())
                    .map(|a| {
                        a.frames
                            .iter()
                            .filter_map(|f| view_for(&add_texture_prefixes(f), None).map(|(key, _)| key))
                            .collect()
                    })
                    .unwrap_or_default();

                // `loadTextures`' own ShaderMaterials, taken before the
                // StandardMaterial: the glow overlay (base × lightmap + glow,
                // when its glow image is found) and the filter blend.
                let overlay = batch
                    .glow_overlay
                    .as_ref()
                    .filter(|_| environment.is_none() && batch.passes.len() == 1)
                    .and_then(|o| {
                        view_for(&add_texture_prefixes(&o.glow_map), None)
                            .and_then(|(key, path)| path.map(|_| (key, o.alpha_blend)))
                    });
                let filter = overlay.is_none() && environment.is_none() && uses_filter_blend_material(props);
                let lighting = if overlay.is_some() {
                    4.0
                } else if filter {
                    1.0
                } else if state.unlit {
                    // Q3StageColorPlugin's vertex variant, for additive vertex-coloured stages.
                    if props.uses_vertex_rgb == Some(true) { 2.0 } else { 1.0 }
                } else if uses_vertex_lighting_plugin(props) {
                    3.0
                } else if props.uses_vertex_rgb == Some(true) && props.use_lightmap && !props.is_fullbright {
                    // applyLightmaps lights it too: the StandardMaterial's
                    // vertex colour tints its base, and the baked lighting
                    // multiplies that (a lightmapped face; others keep the
                    // vertex colour alone).
                    5.0
                } else if props.uses_vertex_rgb == Some(true) {
                    2.0
                } else if props.use_lightmap {
                    0.0
                } else {
                    1.0
                };
                // Only the baked lighting path reads them.
                let base_path = base_path.unwrap_or_default();
                let mut companion = |explicit: Option<&str>, blank: bool, suffixes: &[&str]| {
                    // The baked path and the vertex lighting plugin light them.
                    if lighting != 0.0 && lighting != 3.0 && lighting != 5.0 {
                        return None;
                    }
                    let candidates = optional_texture_candidates(explicit, blank, &base_path, suffixes);
                    if candidates.is_empty() {
                        return None;
                    }
                    view_for(&candidates, None).and_then(|(key, path)| path.map(|_| key))
                };
                let normal_view = companion(
                    props.normal_texture.as_deref(),
                    props.normal_texture_explicitly_blank,
                    &NORMAL_SUFFIXES,
                );
                let gloss_view = companion(
                    props.gloss_texture.as_deref(),
                    props.gloss_texture_explicitly_blank,
                    &GLOSS_SUFFIXES,
                );
                let pbr = should_use_generated_pbr(props, normal_view.is_some(), gloss_view.is_some());
                let exponent = gloss_exponent(props);
                let surface = [
                    f32::from(u8::from(normal_view.is_some())),
                    f32::from(u8::from(gloss_view.is_some())),
                    f32::from(u8::from(pbr)),
                    0.0,
                ];
                let gloss = [
                    gloss_intensity(props) as f32,
                    exponent as f32,
                    (1.0 - pbr_micro_surface(exponent).clamp(0.0, 1.0)) as f32,
                    gloss_intensity(props) as f32,
                ];
                let normal_view = normal_view.unwrap_or_else(|| FLAT_NORMAL.to_owned());
                let gloss_view = gloss_view.unwrap_or_else(|| NO_GLOSS.to_owned());
                // The glow image (`loadOptionalTexture` with no suffixes):
                // the emissive of a lit or fullbright surface, or, with a glow
                // stage, the image of its additive shine overlay.
                let glow_view = if let Some((key, _)) = &overlay {
                    Some(key.clone())
                } else if filter {
                    None
                } else if lighting == 0.0 || lighting == 5.0 || props.is_fullbright {
                    let candidates = optional_texture_candidates(
                        props.glow_texture.as_deref(),
                        props.glow_texture_explicitly_blank,
                        "",
                        &[],
                    );
                    view_for(&candidates, None).and_then(|(key, path)| path.map(|_| key))
                } else {
                    None
                };
                let shine_stage = props
                    .glow_stage
                    .as_ref()
                    .filter(|_| glow_view.is_some() && overlay.is_none());
                let shine_frames: Vec<String> = shine_stage
                    .and_then(|s| s.anim_map.as_ref())
                    .map(|a| {
                        a.frames
                            .iter()
                            .filter_map(|f| view_for(&add_texture_prefixes(f), None).map(|(key, _)| key))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut surface = surface;
                surface[3] = f32::from(u8::from(glow_view.is_some() && shine_stage.is_none()));
                let glow_view = glow_view.unwrap_or_else(|| NO_GLOSS.to_owned());

                let alpha_const = stage
                    .and_then(|s| s.alpha_gen)
                    .filter(|g| g.kind == AlphaGenType::Const)
                    .map_or(1.0, |g| g.value.unwrap_or(1.0) as f32);
                // `tcGen environment`: the StandardMaterial's base image
                // moves to its spherical reflection.
                let sphere = environment.is_none()
                    && overlay.is_none()
                    && !filter
                    && !pbr
                    && props.tc_gen.is_some_and(|g| g.mode == TcGenMode::Environment);
                let environment = if sphere {
                    Some((NO_ENVIRONMENT.to_owned(), 3.0))
                } else {
                    environment
                };
                let layer = if let Some((_, alpha_blend)) = overlay {
                    // GlowOverlayShaderMaterial: static UVs, opaque, no tint.
                    Layer {
                        base_view,
                        frame_views: Vec::new(),
                        stage: None,
                        params: [-1.0, 0.0, lighting, 0.0],
                        rgb_gen: None,
                        alpha: 1.0,
                        ramps: (ramp(None), ramp(None)),
                        surface: [0.0, 0.0, 0.0, 1.0],
                        gloss: [f32::from(u8::from(alpha_blend)), 0.0, 0.0, 0.0],
                        environment: None,
                        key: PipelineKey {
                            two_sided: batch.two_sided,
                            blend: Blend::Opaque,
                            depth_write: true,
                            z_offset: 0,
                        },
                    }
                } else if filter {
                    // FilterBlendShaderMaterial: the image alone, multiplied in.
                    Layer {
                        base_view,
                        frame_views: Vec::new(),
                        stage: None,
                        params: [-1.0, 0.0, lighting, 0.0],
                        rgb_gen: None,
                        alpha: 1.0,
                        ramps: (ramp(None), ramp(None)),
                        surface: [0.0; 4],
                        gloss: [0.0; 4],
                        environment: None,
                        key: PipelineKey {
                            two_sided: true,
                            blend: Blend::Multiply,
                            depth_write: false,
                            z_offset: -4,
                        },
                    }
                } else {
                    Layer {
                        base_view,
                        frame_views,
                        stage: stage.filter(|_| props.needs_animation),
                        params: [
                            state.alpha_cutoff.unwrap_or(-1.0),
                            if state.texture_alpha { 1.0 } else { 0.0 },
                            lighting,
                            if props.uses_vertex_alpha == Some(true) {
                                1.0
                            } else {
                                0.0
                            },
                        ],
                        rgb_gen: props.rgb_gen,
                        alpha: alpha_const,
                        ramps: (
                            ramp(stage.and_then(|s| s.rgb_gen).and_then(|g| g.distance_ramp)),
                            ramp(stage.and_then(|s| s.alpha_gen).and_then(|g| g.distance_ramp)),
                        ),
                        surface,
                        gloss,
                        environment: environment.clone(),
                        key: PipelineKey {
                            two_sided: batch.two_sided,
                            blend: state.blend,
                            depth_write: state.depth_write,
                            z_offset: if state.polygon_offset { -2 } else { 0 },
                        },
                    }
                };
                // ShaderMaterials write display colour (no image processing).
                let raw_output = overlay.is_some() || filter;
                let mut layers = vec![layer];
                // registerGlowAnimation's shine: the glow image unlit and
                // added (ALPHA_ONEONE) over the surface, without depth
                // writes, stepped by the glow stage.
                if let Some(glow_stage) = shine_stage {
                    layers.push(Layer {
                        base_view: glow_view.clone(),
                        frame_views: shine_frames,
                        stage: Some(glow_stage),
                        params: [-1.0, 0.0, 1.0, 0.0],
                        rgb_gen: glow_stage.rgb_gen,
                        alpha: 1.0,
                        ramps: (ramp(None), ramp(None)),
                        surface: [0.0; 4],
                        gloss: [0.0; 4],
                        environment: None,
                        key: PipelineKey {
                            two_sided: batch.two_sided,
                            blend: Blend::OneOne,
                            depth_write: false,
                            // `shine.zOffset = -1`.
                            z_offset: -1,
                        },
                    });
                }
                for layer in layers {
                    let rgb_const = layer
                        .rgb_gen
                        .filter(|g| g.kind == RgbGenType::Const)
                        .and_then(|g| g.color)
                        .map_or([1.0; 3], |c| c.map(|v| v as f32));
                    let base_color = [rgb_const[0], rgb_const[1], rgb_const[2], layer.alpha];
                    let mut uniform = MaterialUniform {
                        params: layer.params,
                        uv_rows: [1.0, 0.0, 0.0, 1.0],
                        uv_origin: [0.0; 4],
                        color: base_color,
                        ramp_rgb: layer.ramps.0,
                        ramp_alpha: layer.ramps.1,
                        surface: layer.surface,
                        gloss: layer.gloss,
                        fog: [
                            fog_pass_kind(layer.key.blend),
                            f32::from(u8::from(raw_output && layer.key.z_offset != -1)),
                            0.0,
                            0.0,
                        ],
                        // `configureQ3SoftParticle`: transparent soft passes.
                        soft: if props.soft_particle == Some(true) && props.is_transparent {
                            let fade_rgb = props.blend_func.is_some_and(|b| b[0] == BlendFactor::One);
                            [1.0, f32::from(u8::from(fade_rgb)), 0.0, 0.0]
                        } else {
                            [0.0; 4]
                        },
                        environment: [
                            layer.environment.as_ref().map_or(0.0, |(_, mode)| *mode),
                            f32::from(u8::from(props.two_sided_lighting)),
                            f32::from(u8::from(emissive_as_illumination(props))),
                            0.0,
                        ],
                        model: batch
                            .mover
                            .and_then(|m| geometry.movers.get(m))
                            .map_or(Mat4::IDENTITY, |m| m.transform(0.0, None, None))
                            .to_cols_array_2d(),
                    };
                    let cube = layer
                        .environment
                        .as_ref()
                        .map_or(NO_ENVIRONMENT, |(name, _)| name.as_str());
                    let slot = slab.alloc(device);
                    let mut bind_group_for = |key: &str| {
                        let make = |sampler: &wgpu::Sampler| {
                            device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some(&batch.texture_name),
                                layout: &texture_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&views[key]),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(sampler),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: slab.binding(slot),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: wgpu::BindingResource::TextureView(&views[&normal_view]),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: wgpu::BindingResource::TextureView(&views[&gloss_view]),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: wgpu::BindingResource::TextureView(&views[&glow_view]),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 6,
                                        resource: wgpu::BindingResource::TextureView(&cubes[cube]),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 7,
                                        resource: wgpu::BindingResource::Sampler(&environment_sampler),
                                    },
                                ],
                            })
                        };
                        texture_bind_groups.push(make(&base_sampler));
                        nearest_bind_groups.push(make(&nearest_sampler));
                        texture_bind_groups.len() - 1
                    };
                    let bind_group = bind_group_for(&layer.base_view);
                    let frames: Vec<usize> = layer.frame_views.iter().map(|k| bind_group_for(k)).collect();
                    let animation = layer.stage.map(|stage| {
                        let tc_mods = stage.tc_mod.clone().unwrap_or_default();
                        let tc_state = create_tc_state(&tc_mods);
                        uniform.set_tc_state(&tc_state);
                        PassAnimation {
                            pass: 0,
                            tc_mods,
                            tc_state,
                            rgb_wave: stage
                                .rgb_gen
                                .filter(|g| g.kind == RgbGenType::Wave)
                                .and_then(|g| g.wave),
                            alpha_wave: stage
                                .alpha_gen
                                .filter(|g| g.kind == AlphaGenType::Wave)
                                .and_then(|g| g.wave),
                            frames,
                            frequency: stage.anim_map.as_ref().map_or(0.0, |a| a.frequency),
                            base_color,
                        }
                    });
                    slab.write(slot, &uniform);
                    let key = layer.key;
                    let pipeline = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
                        keys.push(key);
                        keys.len() - 1
                    });
                    let pass = DrawPass {
                        pipeline,
                        bind_group,
                        uniform,
                        slot,
                        first_index: batch.first_index,
                        index_count: batch.index_count,
                        batch: batch_index,
                    };
                    if layer.key.blend != Blend::Opaque {
                        let additive = matches!(layer.key.blend, Blend::OneOne | Blend::Add);
                        blended.push((pass, animation, additive));
                    } else {
                        opaque.push((pass, animation));
                    }
                }
            }
        }
        let texture_count = uploaded;
        let opaque_count = opaque.len();
        // `BspMeshBuilder`'s alpha indices: blended surfaces 0-999, additive
        // ones from 1000, so the additive draw last.
        blended.sort_by_key(|(_, _, additive)| *additive);
        let additive_start = opaque_count + blended.iter().filter(|(_, _, additive)| !additive).count();
        let mut passes = Vec::new();
        let mut animations = Vec::new();
        for (pass, animation) in opaque
            .into_iter()
            .chain(blended.into_iter().map(|(pass, animation, _)| (pass, animation)))
        {
            if let Some(mut animation) = animation {
                animation.pass = passes.len();
                animations.push(animation);
            }
            passes.push(pass);
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world.wgsl"),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("fog.wgsl"), include_str!("world.wgsl")).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world"),
            bind_group_layouts: &[
                Some(&globals_layout),
                Some(&texture_layout),
                Some(&soft_layout),
                Some(&caster_layout),
            ],
            immediate_size: 0,
        });
        let pipeline = |key: &PipelineKey| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("world"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<WorldVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x2, 4 => Float32x4, 5 => Float32,
                            6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // The Q3-to-Babylon swap mirrors the map and the builders
                    // reverse the winding, so a face seen from its front is
                    // counter-clockwise on screen (checked on washoi_dm2:
                    // the other way culls the walls you look at).
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: if key.two_sided { None } else { Some(wgpu::Face::Back) },
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(key.depth_write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    // Babylon's zOffset -2: glPolygonOffset(-2, 0).
                    bias: if key.z_offset != 0 {
                        wgpu::DepthBiasState {
                            constant: 0,
                            slope_scale: f32::from(key.z_offset),
                            clamp: 0.0,
                        }
                    } else {
                        wgpu::DepthBiasState::default()
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: key.blend.state(),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipelines = keys.iter().map(pipeline).collect();

        slab.flush(gpu);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("world vertices"),
            contents: bytemuck::cast_slice(&geometry.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("world indices"),
            contents: bytemuck::cast_slice(&geometry.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vertex_buffer,
            index_buffer,
            globals_buffer,
            globals_bind_group,
            globals_layout,
            lightmap,
            lightmap_direction: direction,
            lightmap_sampler,
            lightmap_override: None,
            mix_layers,
            mix_directions,
            mix: [[0.0; 4]; LIGHTMAP_MIX_ROWS],
            pages: LightmapPages {
                size,
                count: pages.len() as u32,
                raw,
                deluxe: stride == 2,
                gain: profile.gain,
            },
            texture_bind_groups,
            nearest_bind_groups,
            image_sampling: ImageSampling::Default,
            texture_count,
            missing,
            passes,
            opaque_count,
            additive_start,
            animations,
            total_time: 0.0,
            noise_seed: 0x9e37_79b9_7f4a_7c15,
            pipelines,
            lighting: [profile.gain as f32, if stride == 2 { 1.0 } else { 0.0 }, 0.0, 0.0],
            ambient: [
                profile.ambient[0] as f32,
                profile.ambient[1] as f32,
                profile.ambient[2] as f32,
                0.0,
            ],
            dynamic: DynamicLightBlock::default(),
            fog: FogUniforms::default(),
            wash: [[0.0; 4]; 3],
            see: [[0.0; 4]; SEE_CUT_ROWS],
            caster: [[0.0; 4]; CASTER_SHADOW_ROWS],
            reflect: [[0.0; 4]; REFLECTION_ROWS],
            caster_bind_group,
            caster_layout,
            caster_view,
            reflect_views,
            blank_cube,
            hidden: Vec::new(),
            brush_models: geometry.batches.iter().map(|b| b.brush_model).collect(),
            disabled: vec![false; geometry.batches.len()],
            movers: geometry.movers.clone(),
            batch_movers: geometry.batches.iter().map(|b| b.mover).collect(),
            mover_time: 0.0,
            mover_transforms: Vec::with_capacity(geometry.movers.len()),
            soft_batches,
            soft_layout,
            soft_depth: None,
            soft_bind_group,
            soft_view: Mat4::IDENTITY.to_cols_array_2d(),
            soft_params: [1.0, 1.0, Q3_SOFT_FADE_RATE, 0.0],
            depth_reader: false,
            slab,
        }
    }

    /// Whether a soft particle is among the batches `visible` keeps (empty:
    /// all).
    #[must_use]
    pub fn has_visible_soft_particles(&self, visible: &[bool]) -> bool {
        self.soft_batches
            .iter()
            .enumerate()
            .any(|(i, &soft)| soft && visible.get(i).copied().unwrap_or(true) && !self.is_hidden(i))
    }

    /// The next frame's soft particle state (`Q3SoftParticleDepth.prepare`):
    /// the camera's view, near and far, and whether the scene depth is read
    /// (`r_softhalos` on and a soft particle in view). Makes the depth copy
    /// at `size` when it is.
    pub fn set_soft_particles(&mut self, gpu: &Gpu, view: Mat4, near: f32, far: f32, size: (u32, u32), enabled: bool) {
        self.soft_view = view.to_cols_array_2d();
        self.soft_params = [near, far, Q3_SOFT_FADE_RATE, f32::from(u8::from(enabled))];
        if (enabled || self.depth_reader) && self.soft_depth.as_ref().is_none_or(|(_, s)| *s != size) {
            let texture = soft_depth_texture(gpu, size);
            self.soft_bind_group = soft_depth_bind_group(gpu, &self.soft_layout, &texture);
            self.soft_depth = Some((texture, size));
        }
    }

    /// Whether the next frame's scene depth is read by something besides
    /// soft particles (the fog volumes). Call before
    /// [`Self::set_soft_particles`], which makes the copy.
    pub fn set_scene_depth_reader(&mut self, reading: bool) {
        self.depth_reader = reading;
    }

    /// Whether this frame's scene depth is copied (soft particles or another
    /// reader), so [`Self::scene_depth`] holds it after the opaque pass.
    #[must_use]
    pub fn scene_depth_copied(&self) -> bool {
        self.soft_depth.is_some() && (self.soft_params[3] > 0.5 || self.depth_reader)
    }

    /// The scene depth copy's layout: one `texture_depth_2d` at binding 0.
    #[must_use]
    pub fn scene_depth_layout(&self) -> &wgpu::BindGroupLayout {
        &self.soft_layout
    }

    /// The scene depth copied after the opaque pass, as
    /// [`Self::scene_depth_layout`] binds it.
    #[must_use]
    pub fn scene_depth(&self) -> &wgpu::BindGroup {
        &self.soft_bind_group
    }

    /// Copies the main depth for soft particles after the opaque pass, when
    /// this frame reads it.
    pub fn capture_soft_depth(&self, encoder: &mut wgpu::CommandEncoder, depth: &wgpu::Texture) {
        let Some((copy, (width, height))) = self
            .soft_depth
            .as_ref()
            .filter(|_| self.soft_params[3] > 0.5 || self.depth_reader)
        else {
            return;
        };
        let extent = wgpu::Extent3d {
            width: (*width).max(1),
            height: (*height).max(1),
            depth_or_array_layers: 1,
        };
        if depth.size() != extent {
            return;
        }
        encoder.copy_texture_to_texture(depth.as_image_copy(), copy.as_image_copy(), extent);
    }

    /// The dynamic lights the next `prepare` hands the lightmapped surfaces
    /// (`diffuseBase` in BspBakedLightingPlugin).
    pub fn set_dynamic_lights(&mut self, lights: &[DynamicLight]) {
        self.dynamic = DynamicLightBlock::pack(lights);
    }

    /// How many base images were uploaded.
    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.texture_count
    }

    /// The textures with a pass that found no image and drew white.
    #[must_use]
    pub fn missing_images(&self) -> &[String] {
        &self.missing
    }

    /// How many material passes are drawn.
    #[must_use]
    pub fn pass_count(&self) -> usize {
        self.passes.len()
    }

    /// How many passes animate.
    #[must_use]
    pub fn animated_pass_count(&self) -> usize {
        self.animations.len()
    }

    /// Advances shader animation by `delta_seconds`, as
    /// `ShaderAnimationSystem.update` does each frame: tcMods stepped,
    /// waves sampled at the total time, `animMap` frames chosen.
    pub fn animate(&mut self, gpu: &Gpu, delta_seconds: f64) {
        self.total_time += delta_seconds;
        let total = self.total_time;
        let seed = &mut self.noise_seed;
        let mut rng = move || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for animation in &mut self.animations {
            let pass = &mut self.passes[animation.pass];
            if !animation.frames.is_empty() {
                let index = ((total * animation.frequency).floor() as usize) % animation.frames.len();
                pass.bind_group = animation.frames[index];
            }
            if !animation.tc_mods.is_empty() {
                step_tc_mods_into(
                    &mut animation.tc_state,
                    &animation.tc_mods,
                    delta_seconds,
                    total,
                    &mut rng,
                );
                pass.uniform.set_tc_state(&animation.tc_state);
            }
            let mut color = animation.base_color;
            if let Some(wave) = &animation.rgb_wave {
                let value = evaluate_wave_func(wave, total, &mut rng).clamp(0.0, 1.0) as f32;
                for c in &mut color[..3] {
                    *c *= value;
                }
            }
            if let Some(wave) = &animation.alpha_wave {
                color[3] = evaluate_wave_func(wave, total, &mut rng).clamp(0.0, 1.0) as f32;
            }
            pass.uniform.color = color;
            self.slab.write(pass.slot, &pass.uniform);
        }
        self.slab.flush(gpu);
    }

    /// Moves the movers' batches by `delta_seconds`: the rotators turn
    /// (`handleFuncRotating`'s `mesh.rotate` each frame), each lift stands
    /// where `travel(model_index)`, the lift system's travel for its model,
    /// puts it, or at rest without one (`handleLift`), and each button is
    /// pressed in by `press(model_index)` (`handleButton`).
    pub fn move_movers(
        &mut self,
        gpu: &Gpu,
        delta_seconds: f64,
        travel: impl Fn(usize) -> Option<f64>,
        press: impl Fn(usize) -> Option<[f64; 3]>,
    ) {
        if self.movers.is_empty() {
            return;
        }
        self.mover_time += delta_seconds;
        let time = self.mover_time;
        self.mover_transforms.clear();
        self.mover_transforms.extend(self.movers.iter().map(|m| {
            m.transform(time, travel(m.model_index), press(m.model_index))
                .to_cols_array_2d()
        }));
        for pass in &mut self.passes {
            let Some(mover) = self.batch_movers.get(pass.batch).copied().flatten() else {
                continue;
            };
            // A lift at rest or a button not pressed keeps its matrix: no
            // upload for it.
            let model = self.mover_transforms[mover];
            if pass.uniform.model == model {
                continue;
            }
            pass.uniform.model = model;
            self.slab.write(pass.slot, &pass.uniform);
        }
        self.slab.flush(gpu);
    }

    /// The brush models that move ([`Self::move_movers`]).
    #[must_use]
    pub fn movers(&self) -> &[Mover] {
        &self.movers
    }

    /// Batches drawn by something else (the water), by batch index.
    pub fn set_hidden_batches(&mut self, hidden: &[bool]) {
        self.hidden = hidden.to_vec();
    }

    /// The `func_explosive` brush models that are gone
    /// (`BrushModelState.isEnabled` false): their batches are not drawn,
    /// as `handleExplosive` disables their mesh.
    pub fn set_disabled_brush_models(&mut self, disabled: &[usize]) {
        for (flag, model) in self.disabled.iter_mut().zip(&self.brush_models) {
            *flag = model.is_some_and(|m| disabled.contains(&m));
        }
    }

    fn is_hidden(&self, batch: usize) -> bool {
        self.hidden.get(batch).copied().unwrap_or(false) || self.disabled.get(batch).copied().unwrap_or(false)
    }

    /// The world's vertices ([`WorldVertex`]), for what draws its batches
    /// with another material.
    #[must_use]
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buffer
    }

    /// The world's `u32` indices.
    #[must_use]
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buffer
    }

    /// How the surfaces' image textures sample (see
    /// [`texture_sampling`](super::texture_sampling)); lightmaps keep their
    /// filtering.
    pub fn set_image_sampling(&mut self, sampling: ImageSampling) {
        self.image_sampling = sampling;
    }

    #[must_use]
    pub fn image_sampling(&self) -> ImageSampling {
        self.image_sampling
    }

    /// Binds `layers` (RGBA, `size` × `size` each, layer after layer, as
    /// many as the map's pages) in place of the map's lightmap pages, or the
    /// map's own again with `None`: PaintedLightmaps' swap. A size other than
    /// the pages' is fine; lightmap UVs are fractions of a page.
    pub fn set_lightmap_layers(&mut self, gpu: &Gpu, layers: Option<(u32, &[u8])>) {
        self.lightmap_override = layers.map(|(size, rgba)| {
            let count = (rgba.len() / (size as usize * size as usize * 4)) as u32;
            upload_layers(gpu, "lightmap_layers (painted)", size, count, rgba)
        });
        self.rebind_globals(gpu);
    }

    fn rebind_globals(&mut self, gpu: &Gpu) {
        let lightmap = self.lightmap_override.as_ref().unwrap_or(&self.lightmap);
        self.globals_bind_group = globals_bind_group(
            gpu,
            &self.globals_layout,
            &self.globals_buffer,
            [
                lightmap,
                &self.lightmap_direction,
                &self.mix_layers,
                &self.mix_directions,
            ],
            &self.lightmap_sampler,
        );
    }

    /// The map's lightmap pages, as the lightmap mixer needs them.
    #[must_use]
    pub fn lightmap_pages(&self) -> LightmapPages {
        self.pages
    }

    /// Binds the lightmap mix's arrays, or blank ones with `None`. Turn the
    /// mix on with [`Self::set_lightmap_mix`].
    pub fn set_lightmap_mix_layers(&mut self, gpu: &Gpu, arrays: Option<LightmapMixLayers<'_>>) {
        let blank = [255u8; 4];
        let layer_count = |size: u32, rgba: &[u8]| (rgba.len() / (size as usize * size as usize * 4)) as u32;
        match arrays {
            Some(LightmapMixLayers {
                size,
                layers,
                directions,
            }) => {
                self.mix_layers = upload_layers(gpu, "lightmap_mix_layers", size, layer_count(size, layers), layers);
                self.mix_directions = match directions {
                    Some(d) => upload_layers(gpu, "lightmap_mix_directions", size, layer_count(size, d), d),
                    None => upload_layers(gpu, "lightmap_mix_directions (none)", 1, 1, &blank),
                };
            }
            None => {
                self.mix_layers = upload_layers(gpu, "lightmap_mix_layers (none)", 1, 1, &blank);
                self.mix_directions = upload_layers(gpu, "lightmap_mix_directions (none)", 1, 1, &blank);
                self.mix = [[0.0; 4]; LIGHTMAP_MIX_ROWS];
            }
        }
        self.rebind_globals(gpu);
    }

    /// `LightmapMixPlugin` (and `LayeredLightmapMixPlugin`) on the
    /// lightmapped surfaces: their light is the mix from the next
    /// [`prepare`](Self::prepare), or the single bake again (`None`).
    pub fn set_lightmap_mix(&mut self, receiver: Option<&LightmapMixReceiver>) {
        self.mix = receiver.map_or([[0.0; 4]; LIGHTMAP_MIX_ROWS], LightmapMixReceiver::rows);
    }

    /// The light a byte of 255 in a lightmap page gives (the map's gain).
    #[must_use]
    pub fn lightmap_level(&self) -> f32 {
        self.lighting[0]
    }

    /// `setWashTones` and `setWashTonesSettings`: the watercolour's flat
    /// tones on the world's StandardMaterial surfaces from the next
    /// `prepare`, or off with `None`. `lightmaps_painted` leaves the
    /// lightmapped surfaces their own light (`excludeFromWashTones`: their
    /// lightmaps carry the tones already, painted).
    pub fn set_wash_tones(&mut self, tones: Option<&WashTonesSettings>, lightmaps_painted: bool) {
        self.wash = match tones {
            None => [[0.0; 4]; 3],
            Some(t) => {
                let (tones, shape, scale) = t.uniforms();
                [
                    tones.map(|v| v as f32),
                    shape.map(|v| v as f32),
                    [scale as f32, 1.0, if lightmaps_painted { 1.0 } else { 0.0 }, 0.0],
                ]
            }
        };
    }

    /// `SeeThroughPlugin` on the world's materials: cut the see-through's
    /// circle out of every surface from the next [`prepare`](Self::prepare),
    /// or nothing (`None`).
    pub fn set_see_through(&mut self, cut: Option<&SeeCutUniforms>) {
        self.see = cut.map_or([[0.0; 4]; SEE_CUT_ROWS], SeeCutUniforms::rows);
    }

    /// `BspCasterShadowPlugin` on the lightmapped surfaces: darken them by
    /// the caster shadow map's shadows (and clouds and relief) from the next
    /// [`prepare`](Self::prepare), or not at all (`None`). Bind the map once
    /// with [`Self::set_caster_shadow_map`].
    pub fn set_caster_shadow(&mut self, receiver: Option<&CasterShadowReceiver>) {
        self.caster = receiver.map_or([[0.0; 4]; CASTER_SHADOW_ROWS], CasterShadowReceiver::rows);
    }

    /// Binds a caster shadow map's view (`CasterShadowMap::view`), or a blank one.
    pub fn set_caster_shadow_map(&mut self, gpu: &Gpu, view: Option<&wgpu::TextureView>) {
        self.caster_view = view.cloned().unwrap_or_else(|| blank_caster_shadow(gpu));
        self.caster_bind_group =
            caster_shadow_bind_group(gpu, &self.caster_layout, &self.caster_view, &self.reflect_views);
    }

    /// `BspReflectionPlugin` on the lightmapped surfaces: the reflection
    /// volumes from the next [`prepare`](Self::prepare), or none (`None`).
    /// Bind their cubes with [`Self::set_reflection_cubes`].
    pub fn set_reflections(&mut self, receiver: Option<&ReflectionReceiver>) {
        self.reflect = receiver.map_or([[0.0; 4]; REFLECTION_ROWS], ReflectionReceiver::rows);
    }

    /// Binds the reflection volumes' cubes (`ReflectionVolumes::cube_views`,
    /// in volume order, up to four), or blank ones (`None`, as while a cube
    /// is captured: a texture cannot be read while it is drawn into).
    pub fn set_reflection_cubes(&mut self, gpu: &Gpu, cubes: Option<&[wgpu::TextureView]>) {
        let cubes = cubes.unwrap_or(&[]);
        self.reflect_views = std::array::from_fn(|i| cubes.get(i).unwrap_or(&self.blank_cube).clone());
        self.caster_bind_group =
            caster_shadow_bind_group(gpu, &self.caster_layout, &self.caster_view, &self.reflect_views);
    }

    /// Records every surface's triangles of the batches `visible` keeps
    /// with whatever pipeline and groups the caller bound (group 0 and up),
    /// the world's vertex and index buffers set: for passes that draw the
    /// world with their own material (the see-through's ghost).
    pub fn draw_geometry(&self, pass: &mut wgpu::RenderPass<'_>, visible: &[bool]) {
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        for pass_ in &self.passes[..self.opaque_count] {
            if !visible.get(pass_.batch).copied().unwrap_or(true) || self.is_hidden(pass_.batch) {
                continue;
            }
            pass.draw_indexed(pass_.first_index..pass_.first_index + pass_.index_count, 0, 0..1);
        }
    }

    /// The world fog to draw, from the next [`prepare`](Self::prepare).
    pub fn set_fog(&mut self, fog: FogUniforms) {
        self.fog = fog;
    }

    /// Writes this frame's camera.
    pub fn prepare(&self, gpu: &Gpu, view_proj: Mat4, eye: Vec3) {
        let globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            lighting: self.lighting,
            ambient: self.ambient,
            eye: [eye.x, eye.y, eye.z, 0.0],
            fog: self.fog,
            dynamic: self.dynamic,
            view: self.soft_view,
            soft: self.soft_params,
            wash: self.wash,
            see: self.see,
            caster: self.caster,
            reflect: self.reflect,
            mix: self.mix,
        };
        gpu.queue
            .write_buffer(&self.globals_buffer, 0, bytemuck::bytes_of(&globals));
    }

    /// Records the whole world into an open pass (colour and depth already
    /// bound).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_visible(pass, &[]);
    }

    /// Records the batches `visible` keeps (by batch index; a batch past its
    /// end is drawn), as [`WorldCulling`](super::world_culling::WorldCulling)
    /// gives them.
    pub fn draw_visible(&self, pass: &mut wgpu::RenderPass<'_>, visible: &[bool]) {
        self.draw_passes(pass, visible, 0..self.passes.len());
    }

    /// Records the opaque passes of the batches `visible` keeps.
    pub fn draw_visible_opaque(&self, pass: &mut wgpu::RenderPass<'_>, visible: &[bool]) {
        self.draw_passes(pass, visible, 0..self.opaque_count);
    }

    /// Records the blended passes of the batches `visible` keeps, which
    /// draw after every opaque surface (the world's and the models').
    pub fn draw_visible_blended(&self, pass: &mut wgpu::RenderPass<'_>, visible: &[bool]) {
        self.draw_passes(pass, visible, self.opaque_count..self.passes.len());
    }

    /// The blended passes that are not additive (alpha indices 0-999).
    pub fn draw_visible_alpha_blended(&self, pass: &mut wgpu::RenderPass<'_>, visible: &[bool]) {
        self.draw_passes(pass, visible, self.opaque_count..self.additive_start);
    }

    /// The additive passes (alpha indices from 1000), which draw over
    /// whatever sits between them and the other blended ones (map
    /// particles, `PARTICLE_ALPHA_INDEX`).
    pub fn draw_visible_additive(&self, pass: &mut wgpu::RenderPass<'_>, visible: &[bool]) {
        self.draw_passes(pass, visible, self.additive_start..self.passes.len());
    }

    fn draw_passes(&self, pass: &mut wgpu::RenderPass<'_>, visible: &[bool], range: std::ops::Range<usize>) {
        pass.set_bind_group(0, &self.globals_bind_group, &[]);
        pass.set_bind_group(2, &self.soft_bind_group, &[]);
        pass.set_bind_group(3, &self.caster_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        let mut current = None;
        for pass_ in &self.passes[range] {
            if !visible.get(pass_.batch).copied().unwrap_or(true) || self.is_hidden(pass_.batch) {
                continue;
            }
            if current != Some(pass_.pipeline) {
                pass.set_pipeline(&self.pipelines[pass_.pipeline]);
                current = Some(pass_.pipeline);
            }
            let groups = match self.image_sampling {
                ImageSampling::Default => &self.texture_bind_groups,
                ImageSampling::NearestTexels => &self.nearest_bind_groups,
            };
            pass.set_bind_group(1, &groups[pass_.bind_group], &[]);
            pass.draw_indexed(pass_.first_index..pass_.first_index + pass_.index_count, 0, 0..1);
        }
    }
}

/// A 1x1 caster shadow map with nothing in it (depth 1).
fn blank_caster_shadow(gpu: &Gpu) -> wgpu::TextureView {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("world caster shadow blank"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: CASTER_SHADOW_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        texture.as_image_copy(),
        &1.0f32.to_le_bytes(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn reflect_cube_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::Cube,
            multisampled: false,
        },
        count: None,
    }
}

/// A 1x1 cube of SHAG's placeholder grey (40 of 255, in linear light).
fn blank_reflect_cube(gpu: &Gpu) -> wgpu::TextureView {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("world reflection blank"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let grey = [40u8, 40, 40, 255].repeat(6);
    gpu.queue.write_texture(
        texture.as_image_copy(),
        &grey,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 6,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    })
}

fn caster_shadow_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    cubes: &[wgpu::TextureView; MAX_REFLECTION_VOLUMES],
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("world caster shadow"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&cubes[0]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&cubes[1]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&cubes[2]),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&cubes[3]),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(&gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("world reflection"),
                    mag_filter: wgpu::FilterMode::Linear,
                    min_filter: wgpu::FilterMode::Linear,
                    mipmap_filter: wgpu::MipmapFilterMode::Linear,
                    ..wgpu::SamplerDescriptor::default()
                })),
            },
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("world caster shadow"),
                    ..wgpu::SamplerDescriptor::default()
                })),
            },
        ],
    })
}

fn soft_depth_texture(gpu: &Gpu, (width, height): (u32, u32)) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("world soft depth"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn soft_depth_bind_group(gpu: &Gpu, layout: &wgpu::BindGroupLayout, texture: &wgpu::Texture) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("world soft depth"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&texture.create_view(&wgpu::TextureViewDescriptor::default())),
        }],
    })
}

pub(crate) fn texture_entry(binding: u32, dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dimension,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::{Globals, WashTonesSettings, sampler_anisotropy};

    #[test]
    fn owned_mips_reuse_pixels_and_match_borrowed_levels() {
        use super::{Rgba8Image, owned_texture_levels, texture_levels};
        let base = Rgba8Image {
            width: 7,
            height: 3,
            pixels: (0..84).collect(),
        };
        let ptr = base.pixels.as_ptr();
        let borrowed = texture_levels(&base, 8);
        let clipped = owned_texture_levels(base.clone(), 4);
        assert_eq!((clipped[0].width, clipped[0].height), (4, 1));
        let owned = owned_texture_levels(base, 8);
        assert_eq!(owned[0].pixels.as_ptr(), ptr);
        assert_eq!(owned.len(), 3);
        assert_eq!(owned.len(), borrowed.len());
        for (a, b) in owned.iter().zip(borrowed) {
            assert_eq!((a.width, a.height, &a.pixels), (b.width, b.height, &b.pixels));
        }
        let invalid = Rgba8Image {
            width: 2,
            height: 2,
            pixels: vec![0; 3],
        };
        assert_eq!(owned_texture_levels(invalid, 8)[0].pixels, [255; 4]);
    }

    #[test]
    fn anisotropy_follows_r_anisotropy() {
        assert_eq!(sampler_anisotropy(4.0), 4);
        assert_eq!(sampler_anisotropy(1.0), 1);
        assert_eq!(sampler_anisotropy(16.0), 16);
        assert_eq!(sampler_anisotropy(6.0), 4);
        assert_eq!(sampler_anisotropy(40.0), 16);
        assert_eq!(sampler_anisotropy(0.0), 1);
        assert_eq!(sampler_anisotropy(f64::NAN), 4);
    }

    #[test]
    fn the_world_shader_validates_and_its_globals_match() {
        let source = concat!(include_str!("fog.wgsl"), include_str!("world.wgsl"));
        let module = wgpu::naga::front::wgsl::parse_str(source).expect("world.wgsl parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("world.wgsl validates");
        let globals = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Globals"))
            .map(|(_, t)| t.inner.size(module.to_ctx()))
            .expect("Globals");
        assert_eq!(globals as usize, std::mem::size_of::<Globals>());
    }

    #[test]
    fn wash_tones_pack_as_the_plugin_binds_them() {
        let (tones, shape, scale) = WashTonesSettings::default().uniforms();
        assert_eq!(tones, [0.38, 0.6, 0.95, 1.5]);
        assert_eq!(shape, [0.3, 0.62, 0.03, 0.35]);
        assert_eq!(scale, 1.0 / 64.0);
    }
}
