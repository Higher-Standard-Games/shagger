//! Draws glTF models ([`GltfModel`]) with wgpu, lit as Babylon's
//! `PBRMaterial` lights them with the scene's hemispheric and directional
//! lights and no environment texture (`model.wgsl`).
//!
//! A model is uploaded once ([`ModelRenderer::upload`]): a vertex and index
//! buffer per primitive, a base texture and uniform per material, each
//! material drawn the way [`ModelMaterialMode`] says. A frame lists draws
//! (a primitive and its world matrix), opaque ones first and then the
//! blended ones back to front by their bounding centres, as Babylon's
//! transparent queue sorts them; a tie keeps Babylon's mesh creation order
//! (V8's sort is stable), which decides how a weapon's glass and glow
//! layers, sharing one centre, stack.
//! Blended draws do not write depth: Babylon's `setAlphaMode` turns the
//! depth mask off for any blending mode.
//! A mirroring world matrix flips which winding faces front, as Babylon
//! flips the side orientation when the world matrix's determinant is
//! negative.
//!
//! A rigged primitive ([`ModelPrimitive::skin`]) is skinned on the GPU from
//! the frame's joint palette ([`ModelDraw::skin`]), a draw may replace its
//! albedo colour ([`ModelDraw::tint`], a player's team colour) and may carry
//! Babylon's outline ([`ModelDraw::outline`]): drawn just before the mesh
//! without depth write and pulled forward by the renderer's z offset, then
//! again after it into depth only, as `OutlineRenderer` does.
//!
//! Two opt-in additions are not SHAG's: skin shading for materials uploaded
//! as [`ModelMaterialMode::Skin`] (or eyes as [`ModelMaterialMode::Eye`]) (scatter, transmission, two specular lobes
//! and a tiled micro-normal) and a soft shadow map for one directional
//! light ([`ModelRenderer::set_shadow`]). Without them every draw is as
//! before.
//!
//! Not yet drawn as SHAG draws them: normal and metallic-roughness maps,
//! specular light, the clustered dynamic lights.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use super::dynamic_lights::{DynamicLight, DynamicLightBlock};
use super::frustum::Frustum;
use super::gpu::Gpu;
use super::morph_compute::MorphInstance;
use super::player_outline_smoothing::smooth_player_outline_normals;
use super::world_renderer::{
    DEPTH_FORMAT, Rgba8Image, owned_texture_levels, sampler_entry, texture_entry, upload_levels, upload_texture,
};
use crate::babylon::materials::STANDARD_WGSL;
use crate::rendering::world_fog_controller::FogUniforms;

/// The world fog evaluation every fogged shader starts with.
const FOG_WGSL: &str = include_str!("fog.wgsl");
use super::environment::EnvironmentLighting;
use super::reflection_probe::SpecularProbe;
use crate::babylon::materials::standard_material::StandardAlphaMode;
use crate::babylon::materials::standard_material::StandardMaterialParams;
use crate::babylon::materials::texture::TextureMatrix;
use crate::loader::model::gltf_model::{
    AlphaMode, ExtendedSkinStreams, GltfModel, ModelMaterial, ModelPrimitive, PrimitiveSkin,
};

/// The UV1 streams, the atlas, the range, and the views of a blend.
type LightmapUpload<'a> = (
    &'a [Option<Vec<[f32; 2]>>],
    &'a wgpu::TextureView,
    f32,
    Option<[wgpu::TextureView; 2]>,
);

/// The groups of lightmap texels a renderer blends
/// ([`ModelRenderer::set_lightmap_blend`]), the unblended group 0 included.
pub const LIGHTMAP_GROUPS: usize = 32;

/// A second state of a static lightmap, such as with a door shut, for
/// [`ModelRenderer::upload_lightmapped_blend`].
#[derive(Debug, Clone, Copy)]
pub struct LightmapBlend<'a> {
    /// The other atlas: the size, encoding and range of the first.
    pub other: &'a Rgba8Image,
    /// The groups of each texel of the atlas, from [`Self::texel`]. Group 0
    /// always shows the first atlas.
    pub groups: &'a [u32],
}

impl LightmapBlend<'_> {
    /// A texel that up to three groups change: the groups, below
    /// [`LIGHTMAP_GROUPS`], and how much of the change is the first's and the
    /// second's, of 255. The rest is the third's. Weights that fade from one
    /// texel to the next keep groups from having edges.
    pub const fn texel(groups: [u8; 3], weights: [u8; 2]) -> u32 {
        let [a, b, c] = groups;
        assert!(a < 32 && b < 32 && c < 32, "no such lightmap group");
        a as u32 | (b as u32) << 5 | (c as u32) << 10 | (weights[0] as u32) << 15 | (weights[1] as u32) << 23
    }
}
use crate::loader::texture::decode_image;

/// How a material draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelMaterialMode {
    /// Lit; opaque unless its glTF alpha mode blends.
    Lit,
    /// Lit with `backFaceCulling` off (a view model's gun layers).
    LitTwoSided,
    /// Babylon's `drawAsAddedLight`: unlit, added over what is behind it
    /// (`ALPHA_ADD`), both sides.
    AddedLight,
    /// Lit, alpha blended at this alpha, both sides (a `_glass` layer).
    Glass(f32),
    /// A Babylon `StandardMaterial` (`standard.wgsl`), with the material's
    /// base colour image as its one texture.
    Standard(StandardMaterialParams),
    /// Lit as human skin ([`SkinShading`]): opaque unless its glTF alpha
    /// mode blends.
    Skin(SkinShading),
    /// Lit as an eye ([`EyeShading`]): opaque, with texels below half
    /// alpha (a cornea shell) cut away.
    Eye(EyeShading),
    /// Lit as a drawing ([`ToonShading`]): opaque unless its glTF alpha
    /// mode blends.
    Toon(ToonShading),
}

/// An opt-in shadow map for one directional light ([`ModelRenderer::set_shadow`]):
/// the frame's opaque lit draws, seen from the light through an orthographic
/// box round `center`, darken that light on every lit material inside it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelShadow {
    /// The light, by its index in [`ModelRenderer::set_lights`]; it must
    /// be directional.
    pub light: usize,
    /// The middle of the shadowed region.
    pub center: Vec3,
    /// Half the shadowed region's width, and how far casters may stand
    /// toward the light.
    pub radius: f32,
    /// Texels along each side of the map.
    pub resolution: u32,
    /// How far the filter reaches, in texels: soft edges grow with it.
    pub softness: f32,
    /// Opt-in contact-hardening penumbrae: the light's angular radius
    /// (radians). Each pixel's filter widens with its distance past the
    /// nearest casters (a blocker search, as in percentage-closer soft
    /// shadows) and its disc turns per pixel; 0 keeps the fixed filter.
    pub light_angle: f32,
}

impl Default for ModelShadow {
    fn default() -> Self {
        Self {
            light: 0,
            center: Vec3::ZERO,
            radius: 2.0,
            resolution: 2048,
            softness: 1.5,
            light_angle: 0.0,
        }
    }
}

/// The light's view and projection for `shadow` travelling along
/// `direction`, its centre snapped to whole texels so the map holds still
/// as the region moves.
fn shadow_view_projection(shadow: &ModelShadow, direction: Vec3) -> Mat4 {
    let d = direction.normalize_or_zero();
    let d = if d == Vec3::ZERO { Vec3::NEG_Y } else { d };
    let up = if d.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let radius = shadow.radius.max(1e-3);
    let view = glam::camera::lh::view::look_to_mat4(Vec3::ZERO, d, up);
    let texel = 2.0 * radius / shadow.resolution.max(1) as f32;
    let mut center = view.transform_point3(shadow.center);
    center.x = (center.x / texel).round() * texel;
    center.y = (center.y / texel).round() * texel;
    let projection = glam::camera::lh::proj::directx::orthographic(
        center.x - radius,
        center.x + radius,
        center.y - radius,
        center.y + radius,
        center.z - 2.0 * radius,
        center.z + 2.0 * radius,
    );
    projection * view
}

/// Opt-in skin shading for a lit material: light that scatters under the
/// surface, light through thin edges, two specular lobes and a tiled
/// micro-normal (the renderer's [`ModelRenderer::set_skin_detail`]).
///
/// Diffuse light is taken per colour channel with its own normal, the
/// mapped normal blended toward the smooth vertex normal by `scatter` (red
/// light travels furthest under skin, so it sees the softest surface), and
/// wrapped past the terminator by `wrap`. This is the blurred-normals
/// approximation of subsurface scattering (Penner and Borshukov,
/// "Pre-Integrated Skin Shading", GPU Pro 2), with no screen-space pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinShading {
    /// Per channel, 0 to 1: how far the diffuse normal leaves the mapped
    /// surface for the smooth one.
    pub scatter: Vec3,
    /// Per channel: how far diffuse light wraps past the terminator
    /// (0 Lambert).
    pub wrap: Vec3,
    /// Light seen through the edges of thin parts (ears, fingers, nostrils)
    /// when lit from behind: its colour times strength; zero is none.
    pub transmission: Vec3,
    /// Specular reflectance at normal incidence (skin: 0.028).
    pub reflectance: f32,
    /// Each specular lobe's roughness as a multiple of the material's.
    pub lobe_roughness: [f32; 2],
    /// The second lobe's share of the specular.
    pub lobe_mix: f32,
    /// How often the micro-normal repeats across one unit of UV.
    pub detail_tiling: f32,
    /// How strongly the micro-normal tilts the surface; zero is off.
    pub detail_strength: f32,
    /// The base colour is painted dark in the creases, so the material's
    /// packed occlusion leaves the diffuse light alone. Instead it takes
    /// away the highlights of every light, lamps included: otherwise a lamp
    /// draws a white line in the fold of a closed eyelid.
    pub painted_creases: bool,
}

impl Default for SkinShading {
    fn default() -> Self {
        Self {
            scatter: Vec3::new(0.85, 0.4, 0.25),
            wrap: Vec3::new(0.32, 0.12, 0.08),
            transmission: Vec3::new(0.5, 0.12, 0.06),
            reflectance: 0.028,
            lobe_roughness: [0.75, 1.3],
            lobe_mix: 0.15,
            detail_tiling: 48.0,
            detail_strength: 0.5,
            painted_creases: false,
        }
    }
}

/// Opt-in eye shading for a lit eyeball whose base colour image holds
/// round irises at known places: the iris sits behind a clear, refracting
/// cornea (it shifts against the eyeball as the view turns), the cornea is
/// glassy and the sclera wet, a dark limbal ring closes the iris, and the
/// eyeball darkens away from the iris where the lids and socket shade it.
/// Texels below half alpha are cut away, so an MPFB cornea shell mapped to
/// a transparent corner draws nothing and the eyeball stays opaque (and
/// hidden behind the hair and lashes that blend over it).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeShading {
    /// Each iris in the base colour image: its centre's UV and its radius
    /// in UV.
    pub irises: [[f32; 3]; 2],
    /// How far the iris sits behind the cornea, in model units.
    pub iris_depth: f32,
    /// The cornea's index of refraction (1.376).
    pub cornea_ior: f32,
    /// Roughness over the iris (the cornea).
    pub cornea_roughness: f32,
    /// Roughness over the sclera.
    pub sclera_roughness: f32,
    /// 0 to 1: how dark the eyeball turns away from the iris.
    pub socket_shadow: f32,
    /// 0 to 1: how dark the ring round the iris is.
    pub limbal_ring: f32,
    /// 0 to 1: how dark the upper lid leaves the top of the eyeball.
    pub lid_shadow: f32,
    /// The eye light's strength: a soft source just above the viewer that
    /// puts a catchlight in the cornea (0 none).
    pub catchlight: f32,
    /// How much faster the cornea's normal turns than the eyeball's, per
    /// model unit away from the iris centre: one over the cornea's radius
    /// less one over the eyeball's (about 45 per metre).
    pub cornea_bulge: f32,
}

impl Default for EyeShading {
    fn default() -> Self {
        Self {
            irises: [[0.5, 0.5, 0.1]; 2],
            iris_depth: 0.0018,
            cornea_ior: 1.376,
            cornea_roughness: 0.04,
            sclera_roughness: 0.16,
            socket_shadow: 0.45,
            limbal_ring: 0.35,
            lid_shadow: 0.5,
            catchlight: 0.9,
            cornea_bulge: 45.0,
        }
    }
}

impl EyeShading {
    fn uniform(&self) -> [[f32; 4]; 4] {
        let [a, b] = self.irises;
        [
            [2.0, self.iris_depth, self.cornea_ior, self.catchlight],
            [a[0], a[1], a[2], self.cornea_roughness],
            [b[0], b[1], b[2], self.sclera_roughness],
            [self.socket_shadow, self.limbal_ring, self.lid_shadow, self.cornea_bulge],
        ]
    }
}

/// Opt-in cartoon shading for a lit material: one lit tone and one shaded
/// with a hard edge between, one shine and a rim of light.
///
/// How bright and what colour comes from the scene (hemispheric and
/// directional lights, dynamic lights, the environment or a lightmap), but
/// evened out so that it has no side. Where the shade falls comes from a key
/// that stands by the viewer, so a face is never lost to a lamp behind it.
/// Metallic reflections, the specular probe and `ModelDraw::reflection` are
/// left out; the planar mirror, emissive light, fog and outlines work as on
/// any lit material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToonShading {
    /// Where the key stands seen from the surface, a unit ball's front half:
    /// to the viewer's right and up, the rest toward the viewer.
    pub key: [f32; 2],
    /// The cosine to the key at which light turns to shade: 0 for half a
    /// ball, lower for less shade.
    pub terminator: f32,
    /// Half the width of the edge between them, in the same cosine.
    pub edge: f32,
    /// What the shade leaves of the light, per channel.
    pub shade: Vec3,
    /// 0 to 1: how much of the environment's own direction is evened out.
    pub evenness: f32,
    /// 0 to 1: how much of the scene's shadow map falls on it, as shade.
    pub received: f32,
    /// The rim's colour times strength; zero is none.
    pub rim: Vec3,
    /// How far in from the silhouette the rim reaches, 0 to 1.
    pub rim_width: f32,
    /// The shine's strength; 0 is none.
    pub shine: f32,
    /// The cosine at which the shine starts: nearer 1 is smaller.
    pub shine_size: f32,
    /// Whether it lies on another surface: texels below half alpha are cut
    /// away, and it is drawn a few pixels' slope nearer the viewer, before
    /// the depth an outline under it leaves.
    pub decal: bool,
}

impl Default for ToonShading {
    fn default() -> Self {
        Self {
            key: [-0.45, 0.6],
            terminator: 0.12,
            edge: 0.03,
            shade: Vec3::new(0.46, 0.44, 0.58),
            evenness: 0.75,
            received: 0.0,
            rim: Vec3::splat(0.6),
            rim_width: 0.32,
            shine: 0.0,
            shine_size: 0.97,
            decal: false,
        }
    }
}

impl ToonShading {
    fn uniform(&self) -> [[f32; 4]; 4] {
        // The key stays on the front half.
        let [x, y] = self.key;
        let out = x.hypot(y).max(1.0);
        [
            [
                if self.decal { 4.0 } else { 3.0 },
                self.terminator,
                self.edge,
                self.received,
            ],
            [self.shade.x, self.shade.y, self.shade.z, self.evenness],
            [self.rim.x, self.rim.y, self.rim.z, self.rim_width],
            [x / out, y / out, self.shine, self.shine_size],
        ]
    }
}

impl SkinShading {
    fn uniform(&self) -> [[f32; 4]; 4] {
        [
            [
                if self.painted_creases { 1.25 } else { 1.0 },
                self.detail_tiling,
                self.detail_strength,
                self.lobe_mix,
            ],
            [self.scatter.x, self.scatter.y, self.scatter.z, self.lobe_roughness[0]],
            [self.wrap.x, self.wrap.y, self.wrap.z, self.lobe_roughness[1]],
            [
                self.transmission.x,
                self.transmission.y,
                self.transmission.z,
                self.reflectance,
            ],
        ]
    }
}

/// Diagnostic output for PBR model materials.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ModelMaterialInspection {
    #[default]
    Shaded,
    BaseColor,
    GeometricNormal,
    MappedNormal,
    Roughness,
    Irradiance,
    NeutralNormal,
    Direct,
    DirectNeutralNormal,
}

/// A light as Babylon hands it to the shader.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelLight {
    Hemispheric {
        /// Up, as set; normalized when used.
        direction: Vec3,
        diffuse: Vec3,
        /// What `StandardMaterial` takes for highlights; PBR models do not
        /// use it yet.
        specular: Vec3,
        ground: Vec3,
        intensity: f32,
    },
    Directional {
        /// The way the light travels.
        direction: Vec3,
        diffuse: Vec3,
        specular: Vec3,
        intensity: f32,
    },
}

/// Geometry a program builds itself rather than loads: one primitive with a
/// colour per vertex, for [`ModelRenderer::upload_mesh`]. Not SHAG's (SHAG
/// builds such meshes with Babylon's `VertexData`); an opt-in for games
/// that make their own geometry, such as Brutal Beer Hockey.
///
/// `normals`, `uvs` and `colors` are each empty or one per position; empty
/// normals face up, empty UVs are zero and empty colours white. Colours are
/// linear RGBA and multiply the material's albedo and alpha.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    /// Four joints and weights per vertex, or empty for a static mesh. A
    /// skinned mesh is posed by its draw's palette ([`ModelDraw::skin`]:
    /// joint global times inverse bind, as for loaded models) and takes no
    /// vertex colours.
    pub joints: Vec<[u32; 4]>,
    pub weights: Vec<[f32; 4]>,
}

impl MeshData {
    fn check(&self) -> Result<(), &'static str> {
        let n = self.positions.len();
        if [self.normals.len(), self.uvs.len(), self.colors.len()]
            .iter()
            .any(|&len| len != 0 && len != n)
            || self.joints.len() != self.weights.len()
            || (!self.joints.is_empty() && self.joints.len() != n)
        {
            return Err("mesh streams differ in length");
        }
        if self.weights.iter().flatten().any(|w| !w.is_finite() || *w < 0.0) {
            return Err("mesh skin weights must be finite and not negative");
        }
        if !self.indices.len().is_multiple_of(3) || self.indices.iter().any(|&i| i as usize >= n) {
            return Err("mesh indices are not triangles of its vertices");
        }
        Ok(())
    }

    fn vertices(&self) -> Vec<ModelVertex> {
        self.positions
            .iter()
            .enumerate()
            .map(|(i, &position)| ModelVertex {
                position,
                normal: self.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                uv: self.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                lightmap_uv: [-1.0, -1.0],
            })
            .collect()
    }

    fn colors(&self) -> Vec<[f32; 4]> {
        if self.colors.is_empty() {
            vec![[1.0; 4]; self.positions.len()]
        } else {
            self.colors.clone()
        }
    }
}

/// A texture made for built meshes ([`ModelRenderer::add_texture`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelTexture(usize);

/// The textures a built mesh's material reads ([`ModelRenderer::upload_mesh`]);
/// each replaces the material's image of that kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshTextures {
    /// Base colour, in display gamma as glTF stores it.
    pub base: Option<ModelTexture>,
    /// A tangent-space normal map.
    pub normal: Option<ModelTexture>,
    /// glTF's metallic (blue) and roughness (green) map, with occlusion in
    /// red when the renderer reads packed occlusion.
    pub metallic_roughness: Option<ModelTexture>,
}

/// A buffer of at least `bytes`, kept when big enough: a mesh rewritten each
/// frame grows to its largest frame and then reuses its buffers.
/// Returns whether commands referencing the previous buffer need recording again.
fn fit_buffer(gpu: &Gpu, buffer: &mut wgpu::Buffer, label: &str, usage: wgpu::BufferUsages, bytes: &[u8]) -> bool {
    let grew = bytes.len() as u64 > buffer.size();
    if grew {
        let size = (bytes.len() as u64).next_power_of_two().max(256);
        *buffer = create_buffer(gpu, label, size, usage | wgpu::BufferUsages::COPY_DST);
    }
    if !bytes.is_empty() {
        gpu.queue.write_buffer(buffer, 0, bytes);
    }
    grew
}

/// An uploaded model (the default is the first, for tests).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ModelHandle(usize);

/// Babylon's mesh outline (`renderOutline`, `outlineColor`, `outlineWidth`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outline {
    pub color: Vec3,
    /// How far the outline stands off the mesh, in the mesh's bind space.
    pub width: f32,
}

/// One primitive drawn this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelDraw {
    pub model: ModelHandle,
    pub primitive: usize,
    pub world: Mat4,
    /// Replaces the material's albedo colour.
    pub tint: Option<Vec3>,
    /// Replaces a standard material's emissive colour (a pulse), or is
    /// added to a lit material's light (a powerup glow).
    pub emissive: Option<Vec3>,
    /// Replaces the material's alpha (a fade); the material must already
    /// blend (a lit model uploaded as glass).
    pub alpha: Option<f32>,
    /// The material UV transform (its offsets, scales and rotation, as
    /// `getTextureMatrix` makes them).
    pub texture_matrix: Option<TextureMatrix>,
    /// A standard material's texture `level`.
    pub texture_level: Option<f32>,
    /// The primitive's first joint in the frame's palette (a rigged
    /// primitive must have one; it is not drawn without).
    pub skin: Option<u32>,
    /// A skinned draw's cloth offsets ([`ModelRenderer::set_cloth_buffers`]):
    /// its first entry in the offsets buffer and its first vertex's entry in
    /// the bindings buffer.
    pub cloth: Option<ClothDraw>,
    pub outline: Option<Outline>,
    /// A lit material's reflection fill (the blade's `BladeEnvironment`).
    pub reflection: Option<ReflectionFill>,
    /// Prefer a local reflection within its box. The first containing volume
    /// wins, falling back to the fill or scene probe everywhere else.
    pub local_reflections: bool,
    /// Left out when its box is outside the view (Babylon's frustum
    /// culling of an active mesh). False for a draw its joints carry away
    /// from `world` (a ragdoll's bones), whose box says nothing.
    pub cull: bool,
    /// A light that reaches only this draw (Babylon's `includedOnlyMeshes`).
    pub key_light: Option<KeyLight>,
    /// Rippling light on the model's two pole discs (lit materials only).
    pub pole_ripple: Option<PoleRipple>,
    /// How strongly a lit surface shows the planar mirror's view
    /// ([`ModelRenderer::set_mirror_texture`]), 0 to 1; 0 (none) by
    /// default. Not SHAG's: an opt-in for an ice sheet.
    pub mirror: f32,
    /// Fade the mirror on steep faces of a horizontal slab, such as a table rim.
    pub horizontal_mirror: bool,
    /// The outline's width is in target pixels
    /// ([`ModelRenderer::set_target_size`]) rather than bind-space units,
    /// so it stays one weight at any distance. Not SHAG's; off by default.
    pub outline_in_pixels: bool,
    /// Draws with this material of the model instead of the primitive's
    /// own (one added with [`ModelRenderer::add_material`], such as a
    /// player's kit on a shared body); an index out of range keeps the
    /// primitive's. Not SHAG's; `None` by default.
    pub material: Option<usize>,
}

/// wash-fps `client/bomb/EmpCorePlugin.ts`: a disc of light on each pole of
/// a model (its own Â±Z), found by each fragment's position in model space,
/// so it stays on the disc whatever the texture atlas. The base texture is
/// sampled again at a rippling offset, tinted and added before fog: the
/// picture wobbles in place and bright rings run outward from the centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoleRipple {
    /// The disc's radius about the Z axis, in model units.
    pub radius: f32,
    /// Fragments nearer the equator than this, in model units, are on
    /// neither disc.
    pub pole_z: f32,
    /// How bright the disc shines over the lit surface; 0 is off.
    pub strength: f32,
    /// Seconds: drives the wobble, the rings and the flicker.
    pub time: f32,
    /// Multiplied into the texture it samples.
    pub tint: Vec3,
    /// How far the picture wobbles, in texture coordinates.
    pub warp: f32,
    /// Rings across the disc, in radians per model unit.
    pub ring_frequency: f32,
    /// How fast the rings run outward, in radians per second.
    pub ring_speed: f32,
}

/// A `HemisphericLight` of a draw's own: white from `direction` (up, as
/// set), black from the opposite side, at `intensity`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyLight {
    pub direction: Vec3,
    pub intensity: f32,
}

/// SHAG `BladeEnvironment`: a small grey cube, brighter toward the sky, as
/// a PBR material's `reflectionTexture`, so a metal surface has something to
/// reflect besides the lights. Lit materials only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReflectionFill {
    /// `reflectionColor`.
    pub color: Vec3,
    /// `environmentIntensity`.
    pub intensity: f32,
}

/// Where a skinned draw finds its cloth offsets. Each vertex `v` of the
/// primitive reads binding `bindings + v`: two offset indices (relative to
/// `offsets`) and their two weights' bits. The two weighted offsets, in
/// the skin's output space, are added to the skinned position. An
/// offset's `w` may carry a turn, so that the vertex's normal follows a
/// fold: 0 for none, else the exact integer `x + 256 y + 65536 z` of a
/// rotation vector (the sine of the angle along the axis, in the skin's
/// output space) quantised as `128 + round(127 v)` a component
/// ([`encode_cloth_turn`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClothDraw {
    pub offsets: u32,
    pub bindings: u32,
}

/// Packs a rotation vector (sine of the angle along the axis, length at
/// most 1) into a cloth offset's `w`, as the model shader reads it.
#[must_use]
pub fn encode_cloth_turn(turn: [f32; 3]) -> f32 {
    let q = turn.map(|v| (128. + (v.clamp(-1., 1.) * 127.).round()) as u32);
    (q[0] + 256 * q[1] + 65536 * q[2]) as f32
}

impl ModelDraw {
    /// A plain draw: no tint, skin or outline.
    #[must_use]
    pub fn new(model: ModelHandle, primitive: usize, world: Mat4) -> Self {
        Self {
            model,
            primitive,
            world,
            tint: None,
            emissive: None,
            alpha: None,
            texture_matrix: None,
            texture_level: None,
            skin: None,
            cloth: None,
            outline: None,
            reflection: None,
            local_reflections: false,
            cull: true,
            key_light: None,
            pole_ripple: None,
            mirror: 0.0,
            horizontal_mirror: false,
            outline_in_pixels: false,
            material: None,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct ModelVertex {
    pub(super) position: [f32; 3],
    pub(super) normal: [f32; 3],
    pub(super) uv: [f32; 2],
    /// Negative coordinates mean this primitive has no lightmap.
    pub(super) lightmap_uv: [f32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SkinVertex {
    joints: [u32; 4],
    weights: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DrawUniform {
    world: [f32; 16],
    tint: [f32; 4],
    outline: [f32; 4],
    skin: [u32; 4],
    emissive: [f32; 4],
    uv_rows: [f32; 4],
    uv_origin: [f32; 4],
    reflection: [f32; 4],
    /// xyz: the key light's direction (normalized), w: its intensity (0 none).
    key_light: [f32; 4],
    /// The pole ripple: radius, pole z, strength (0 none), time.
    ripple_shape: [f32; 4],
    /// rgb: the ripple's tint, w: its warp.
    ripple_tint: [f32; 4],
    /// x: ring frequency, y: ring speed.
    ripple_rings: [f32; 4],
    /// x: the planar mirror's strength, y: 1 for an outline in pixels.
    mirror: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LightUniform {
    kind: [f32; 4],
    direction: [f32; 4],
    diffuse: [f32; 4],
    ground: [f32; 4],
    specular: [f32; 4],
}

const MAX_LIGHTS: usize = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    image: [f32; 4],
    lights: [LightUniform; MAX_LIGHTS],
    fog: FogUniforms,
    dynamic: DynamicLightBlock,
    probe_position: [f32; 4],
    probe_min: [f32; 4],
    probe_max: [f32; 4],
    /// The shadowed light's view and projection.
    shadow_view_proj: [[f32; 4]; 4],
    /// x: the shadowed light's index plus one (0 none), y: one texel in
    /// map coordinates, z: the receiver's normal offset in world units,
    /// w: the filter's reach in texels.
    shadow: [f32; 4],
    /// x, y: one target pixel's share of the target (0 unset); z: 1 when a
    /// mirror view is bound.
    screen: [f32; 4],
    /// Oriented world plane (normal, offset). Zero disables clipping.
    clip: [f32; 4],
    /// The opt-in environment ([`ModelRenderer::set_environment`]): x 1
    /// with its irradiance, y its diffuse intensity, z its light through
    /// skin.
    environment: [f32; 4],
    /// The environment's irradiance over pi, nine spherical-harmonic
    /// coefficients (rgb).
    irradiance: [[f32; 4]; 9],
    /// Contact-hardening shadows: x the light's angular radius's tangent
    /// (0 off), y the map's depth range in world units, z one texel in
    /// world units.
    shadow_soft: [f32; 4],
    /// How far each lightmap group is toward the other atlas.
    lightmap_blend: [[f32; 4]; LIGHTMAP_GROUPS / 4],
    local_boxes: [[[f32; 4]; 3]; 5],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    base_color: [f32; 4],
    params: [f32; 4],
    /// x: 1 with a normal map, y: 1 with two-sided lighting, z: lightmap
    /// range (0 off), w: the occlusion strength in the metallic-roughness
    /// map's red channel (0 none).
    maps: [f32; 4],
    /// rgb: `emissiveColor` (glTF's factor times its strength), w: 1 with
    /// an emissive texture.
    emissive: [f32; 4],
    /// [`SkinShading::uniform`]; all zero for any other material.
    skin: [[f32; 4]; 4],
    /// Present base colour and metallic-roughness textures, then padding.
    textures: [u32; 4],
}

/// Dynamic uniform offsets must be 256-byte aligned.
const DRAW_STRIDE: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    instanced: bool,
    blend: BlendKind,
    cull: Cull,
    depth_write: bool,
    /// `depthFunction = ALWAYS`: drawn over whatever is there.
    depth_always: bool,
    /// Laid on another surface ([`ToonShading::decal`]).
    decal: bool,
    /// Drawn with `standard.wgsl`.
    standard: bool,
    /// Ordinary lit materials, including glass, cannot shade skin, eyes or cartoons.
    plain_pbr: bool,
    /// Lit surface with no normal, metallic-roughness or emissive texture.
    simple_surface: bool,
    /// Lit standard material with only diffuse texture alpha (e.g. leaf cards).
    diffuse_alpha: bool,
    /// Clockwise faces front: the world matrix mirrors.
    mirrored: bool,
    skinned: bool,
    extended_skin: bool,
    /// Skinned about per-vertex centres of rotation (colour pass only).
    rotation_centers: bool,
    /// Takes the primitive's vertex colours ([`ModelRenderer::upload_mesh`];
    /// unskinned lit colour pass only).
    colored: bool,
    pass: PassKind,
}

impl PipelineKey {
    /// Whether its depth can be known ahead of its colour: nothing discards
    /// (as eyes do, which are skinned) or draws over what is nearer.
    fn has_depth_pass(&self) -> bool {
        self.pass == PassKind::Color
            && self.blend == BlendKind::Opaque
            && self.depth_write
            && !self.depth_always
            && !self.decal
            && !self.standard
            && !self.skinned
    }
}

/// The pipelines one draw of `material` takes, in draw order: an opaque
/// outlined mesh draws its outline colour, itself, then the outline into
/// depth; a blended mesh with separate culling draws its back faces first.
fn pipeline_keys(
    material: &GpuMaterial,
    mirrored: bool,
    skinned: bool,
    extended_skin: bool,
    outlined: bool,
    rotation_centers: bool,
    colored: bool,
) -> impl Iterator<Item = PipelineKey> + use<> {
    let key = PipelineKey {
        instanced: false,
        blend: material.blend,
        cull: if material.two_sided { Cull::None } else { Cull::Back },
        depth_write: material.depth_write,
        depth_always: material.depth_always,
        decal: material.decal,
        standard: material.standard,
        plain_pbr: material.plain_pbr,
        simple_surface: material.simple_surface,
        diffuse_alpha: material.diffuse_alpha,
        mirrored,
        skinned,
        extended_skin,
        rotation_centers: rotation_centers && skinned && extended_skin && !material.standard,
        colored: colored && !skinned && !material.standard,
        pass: PassKind::Color,
    };
    // At most three passes a draw: a fixed array, no allocation per draw.
    let (keys, count) = if material.blend == BlendKind::Opaque {
        if outlined {
            (
                [
                    PipelineKey {
                        pass: PassKind::Outline,
                        rotation_centers: false,
                        colored: false,
                        ..key
                    },
                    key,
                    PipelineKey {
                        pass: PassKind::OutlineDepth,
                        rotation_centers: false,
                        colored: false,
                        ..key
                    },
                ],
                3,
            )
        } else {
            ([key; 3], 1)
        }
    } else if material.separate_culling {
        (
            [
                PipelineKey {
                    cull: Cull::Front,
                    ..key
                },
                PipelineKey {
                    cull: Cull::Back,
                    ..key
                },
                key,
            ],
            2,
        )
    } else {
        ([key; 3], 1)
    };
    keys.into_iter().take(count)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Cull {
    None,
    Back,
    Front,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PassKind {
    Color,
    /// The outline's colour, before the mesh, no depth write.
    Outline,
    /// The outline into depth only, after the mesh.
    OutlineDepth,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BlendKind {
    Opaque,
    Alpha,
    Add,
    /// `ALPHA_ONEONE`.
    OneOne,
}

struct GpuPrimitive {
    vertex: wgpu::Buffer,
    /// A rigged primitive's vertices with the outline's smoothed normals
    /// (`PlayerOutlineSmoothing`), when they differ from its own.
    outline_vertex: Option<wgpu::Buffer>,
    skin: Option<wgpu::Buffer>,
    secondary_skin: Option<wgpu::Buffer>,
    /// Centre-of-rotation skinning's per-vertex centres
    /// ([`ModelRenderer::set_rotation_centers`]).
    rotation_centers: Option<wgpu::Buffer>,
    /// A mesh's vertex colours ([`ModelRenderer::upload_mesh`]), bound in
    /// the skin's slot: such a mesh is never skinned.
    colors: Option<wgpu::Buffer>,
    index: wgpu::Buffer,
    count: u32,
    material: usize,
    bounds_center: Vec3,
    /// The vertices' box, for culling.
    bounds_min: Vec3,
    bounds_max: Vec3,
    creation_order: usize,
}

// A bundle owns bindings and draw ranges, never a snapshot of uniform contents.
// Partition by draw slot so a visibility change need not evict distant groups.
const BUNDLE_SLOTS: usize = 32;
// Recording a new pair of depth and colour bundles belongs to preparation.
// Spread cold starts and large visibility changes over successive frames.
const NEW_GROUPS_PER_FRAME: usize = 3;

// Visibility changes locally as the camera moves. Keep recent layouts per
// group, most recent first, so a change elsewhere cannot evict this one.
#[derive(Default)]
struct OpaqueGroups {
    slots: Vec<[Group; 3]>,
    scratch: Vec<Command>,
}

#[derive(PartialEq)]
struct Command {
    run: std::ops::Range<usize>,
    pipeline: PipelineKey,
    model: ModelHandle,
    primitive: usize,
    material: usize,
    // Two actors can draw the same primitive with different morph streams.
    morph: Option<wgpu::Buffer>,
}

#[derive(Default)]
struct Group {
    commands: Vec<Command>,
    bundle: Option<wgpu::RenderBundle>,
    depth_bundle: Option<wgpu::RenderBundle>,
    stable: u8,
}

enum Encoder<'p, 'a, 'e> {
    Pass(&'p mut wgpu::RenderPass<'e>),
    Bundle(&'p mut wgpu::RenderBundleEncoder<'a>),
}

/// What a pass has bound, so a run of draws sets each once.
#[derive(Default)]
struct Bound {
    /// Depth alone, for [`ModelRenderer::draw_opaque_depth`].
    depth: bool,
    pipeline: Option<PipelineKey>,
    /// Model and material index.
    material: Option<(usize, usize)>,
    /// Model and primitive index, and whether the outline's vertices.
    buffers: Option<(usize, usize, bool, Option<usize>)>,
}

/// The box of `positions` (empty: a point at the origin).
pub(super) fn position_bounds(positions: &[[f32; 3]]) -> (Vec3, Vec3) {
    let (min, max) = positions
        .iter()
        .fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), v| {
            (lo.min(Vec3::from(*v)), hi.max(Vec3::from(*v)))
        });
    if min.x <= max.x {
        (min, max)
    } else {
        (Vec3::ZERO, Vec3::ZERO)
    }
}

/// How much a rigged primitive's box grows for its poses: its joints move
/// the vertices away from the bind pose the box was taken in (a crouch, a
/// swing), so its largest half-extent, every way, and a quarter more.
const SKINNED_BOUNDS_GROWTH: f32 = 1.25;

/// Whether a draw can be seen through `frustum`: its primitive's box, grown
/// by its outline (and its poses when rigged), carried into the world.
fn draw_visible(frustum: &Frustum, draw: &ModelDraw, (min, max): (Vec3, Vec3), skinned: bool) -> bool {
    if !draw.cull {
        return true;
    }
    let center = (min + max) * 0.5;
    let mut half = (max - min) * 0.5;
    if skinned {
        half = Vec3::splat(half.max_element() * SKINNED_BOUNDS_GROWTH);
    }
    if !draw.outline_in_pixels {
        half += Vec3::splat(draw.outline.map_or(0.0, |o| o.width.max(0.0)));
    }
    let (world_center, world_half) = world_box(draw.world, center, half);
    if !world_center.is_finite() || !world_half.is_finite() {
        return true;
    }
    frustum.intersects_box(world_center - world_half, world_center + world_half)
}

/// The world box (centre and half size) of a transformed box: the centre
/// moved, each axis' half the sum of the absolute matrix entries' reach.
fn world_box(m: Mat4, center: Vec3, half: Vec3) -> (Vec3, Vec3) {
    let world_half = Vec3::new(
        m.x_axis.x.abs() * half.x + m.y_axis.x.abs() * half.y + m.z_axis.x.abs() * half.z,
        m.x_axis.y.abs() * half.x + m.y_axis.y.abs() * half.y + m.z_axis.y.abs() * half.z,
        m.x_axis.z.abs() * half.x + m.y_axis.z.abs() * half.y + m.z_axis.z.abs() * half.z,
    );
    (m.transform_point3(center), world_half)
}

/// The dynamic lights whose range touches a draw's box, one bit each. The
/// shader skips the others, which would add nothing. A draw whose vertices
/// can leave its box (skinned, morphed, rippled) keeps every light.
fn reaching_lights(block: &DynamicLightBlock, draw: &ModelDraw, (min, max): (Vec3, Vec3), moves: bool) -> u32 {
    let count = block.count[0];
    let all = (1 << count) - 1;
    if count == 0 || moves || draw.pole_ripple.is_some() {
        return all;
    }
    let (center, half) = world_box(draw.world, (min + max) * 0.5, (max - min) * 0.5);
    if !center.is_finite() || !half.is_finite() {
        return all;
    }
    (0..count).fold(0, |mask, i| {
        let [x, y, z, range] = block.lights[3 * i as usize];
        let outside = ((Vec3::new(x, y, z) - center).abs() - half).max(Vec3::ZERO);
        // A little over the range, for rounding on either side.
        let reach = range * 1.001 + 1e-3;
        mask | (u32::from(outside.length_squared() <= reach * reach) << i)
    })
}

struct GpuMaterial {
    bind_group: wgpu::BindGroup,
    blend: BlendKind,
    two_sided: bool,
    standard: bool,
    plain_pbr: bool,
    simple_surface: bool,
    /// An alpha override of zero guarantees this draw cannot contribute.
    skip_faded: bool,
    diffuse_alpha: bool,
    depth_write: bool,
    depth_always: bool,
    /// Laid on another surface ([`ToonShading::decal`]).
    decal: bool,
    /// Back faces, then front faces (`separateCullingPass`).
    separate_culling: bool,
    /// Drawn into the shadow map when opaque: an eye's cut-away cornea
    /// shell would shade its own iris.
    casts_shadow: bool,
}

struct GpuModel {
    primitives: Vec<GpuPrimitive>,
    materials: Vec<GpuMaterial>,
    /// How many of `materials` came with the model; the rest were added
    /// ([`ModelRenderer::add_material`]) for draws to choose.
    own_materials: usize,
}

impl GpuModel {
    /// The material `draw` takes: its own override when there is one.
    fn material_index(&self, draw: &ModelDraw, primitive: &GpuPrimitive) -> usize {
        draw.material
            .filter(|&m| m < self.materials.len())
            .unwrap_or(primitive.material)
    }
}

#[derive(Clone)]
struct FrameMorph {
    vertex: wgpu::Buffer,
    outline: Option<wgpu::Buffer>,
    bounds: (Vec3, Vec3),
}

impl FrameMorph {
    fn stream(&self, outline: bool) -> &wgpu::Buffer {
        if outline {
            self.outline.as_ref().unwrap_or(&self.vertex)
        } else {
            &self.vertex
        }
    }
}

// Keep the full ModelDraw in the input slice until its final slot is known.
struct PendingBlend {
    source: usize,
    key: PipelineKey,
    distance: f32,
    creation_order: usize,
}

/// A model's images decoded and cut into device-sized mip chains: the CPU
/// half of uploading it, which for large textures takes seconds. Build it on
/// a loader thread and hand it to [`ModelRenderer::add_images`] before the
/// upload, which then only copies the chains to the GPU.
pub struct ModelImages {
    max_dimension: u32,
    /// Encoded bytes (the renderer's image key), name, and the chain; `None`
    /// when the bytes do not decode, as `upload` would find.
    chains: Vec<(Vec<u8>, String, Option<Vec<Rgba8Image>>)>,
}

impl ModelImages {
    /// Decodes every image a material of `model` names, once per distinct
    /// encoding, for a device whose largest 2D texture is `max_dimension`.
    #[must_use]
    pub fn decode(model: &GltfModel, max_dimension: u32) -> Self {
        let mut seen = std::collections::HashSet::new();
        let mut unique = Vec::new();
        for m in &model.materials {
            let maps = [
                m.base_color_image,
                m.normal_image,
                m.metallic_roughness_image,
                m.emissive_image,
            ];
            for img in maps.into_iter().flatten().filter_map(|i| model.images.get(i)) {
                if seen.insert(img.bytes.as_slice()) {
                    unique.push(img);
                }
            }
        }
        // One thread per image: decoding and mip chains dominate, and a
        // model has a handful of large textures at most.
        let chains = std::thread::scope(|scope| {
            let jobs: Vec<_> = unique
                .iter()
                .map(|img| {
                    scope.spawn(move || {
                        decode_image(&img.name, &img.bytes).map(|decoded| {
                            let image = Rgba8Image {
                                width: decoded.width,
                                height: decoded.height,
                                pixels: decoded.pixels,
                            };
                            owned_texture_levels(image, max_dimension)
                        })
                    })
                })
                .collect();
            unique
                .iter()
                .zip(jobs)
                .map(|(img, job)| (img.bytes.clone(), img.name.clone(), job.join().unwrap_or(None)))
                .collect()
        });
        Self { max_dimension, chains }
    }
}

static NEXT_RENDERER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A resident second set of room probes for a different area of a level.
/// Switching sets reuses GPU textures and the same five shader bindings.
#[derive(Default)]
pub struct LocalProbeSet([Option<(wgpu::TextureView, [[f32; 4]; 3])>; 5]);

pub struct ModelRenderer {
    identity: u64,
    gpu_serial: u64,
    color_format: wgpu::TextureFormat,
    shader: wgpu::ShaderModule,
    standard_shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    material_layout: wgpu::BindGroupLayout,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    /// The same, for [`ModelRenderer::draw_opaque_depth`].
    depth_pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    globals_buffer: wgpu::Buffer,
    globals_layout: wgpu::BindGroupLayout,
    globals_bind_group: wgpu::BindGroup,
    probe_sampler: wgpu::Sampler,
    /// The bound specular probe (the black one without).
    probe_view: wgpu::TextureView,
    local_probes: [Option<(wgpu::TextureView, [[f32; 4]; 3])>; 5],
    black_probe: wgpu::TextureView,
    /// The opt-in shadow map ([`Self::set_shadow`]), its depth texture (a
    /// 1x1 stand-in when off) and comparison sampler.
    shadow: Option<ModelShadow>,
    shadow_map: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    /// The opt-in mirror view ([`Self::set_mirror_texture`]) and the 1x1
    /// stand-in bound without one (and always for the second view, which
    /// may be drawing the mirror).
    mirror_view: Option<wgpu::TextureView>,
    mirror_stand_in: wgpu::TextureView,
    /// One target pixel's share of the target ([`Self::set_target_size`]).
    target_share: [f32; 2],
    /// Front faces wind counter-clockwise on screen ([`Self::set_right_handed`]).
    right_handed: bool,
    shadow_layout: wgpu::PipelineLayout,
    shadow_globals: wgpu::Buffer,
    shadow_bind_group: wgpu::BindGroup,
    shadow_casters: Vec<usize>,
    /// Depth-only pipelines by (skinned, extended skin, rotation centres).
    shadow_pipelines: HashMap<(bool, bool, bool), wgpu::RenderPipeline>,
    probe_intensity: f32,
    probe_box: Option<[Vec3; 3]>,
    material_filtering: bool,
    skip_unused_shading: bool,
    material_inspection: ModelMaterialInspection,
    probe_max_lod: f32,
    /// The environment's irradiance and its x..z (see `Globals`).
    environment: [f32; 4],
    irradiance: [[f32; 4]; 9],
    /// The last `prepare`'s globals, and a second set for another view of
    /// the same frame (the water's actor reflection).
    globals: Globals,
    view_buffer: wgpu::Buffer,
    view_bind_group: wgpu::BindGroup,
    draw_layout: wgpu::BindGroupLayout,
    draw_buffer: wgpu::Buffer,
    draw_capacity: usize,
    instancing: bool,
    // True when this frame slot can share the previous slot's draw call.
    continues_instance: Vec<bool>,
    joint_buffer: wgpu::Buffer,
    joint_capacity: usize,
    cloth: ClothBuffers,
    draw_bind_group: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    white: wgpu::TextureView,
    /// A normal map that leaves the normal as it is.
    flat_normal: wgpu::TextureView,
    /// Bound where a lightmap has no second atlas: every texel in group 0.
    no_groups: wgpu::TextureView,
    lightmap_blend: [[f32; 4]; LIGHTMAP_GROUPS / 4],
    /// The tiled micro-normal skin materials uploaded from now on use.
    skin_detail: Option<wgpu::TextureView>,
    /// Rigged models uploaded from now on get the outline's smoothed normals
    /// ([`Self::set_outline_normals`]).
    outline_normals: bool,
    models: Vec<GpuModel>,
    /// Decoded and uploaded images by their encoded bytes: the same weapon or
    /// player model uploads more than once (several bots, a pickup and the
    /// hand weapon), and its images are decoded and stored once. Models are
    /// never removed, so this holds nothing the models do not.
    images: HashMap<Vec<u8>, Option<wgpu::TextureView>>,
    // The same encoded image can also be used for colour, which needs all four channels.
    bc5_normals: HashMap<Vec<u8>, wgpu::TextureView>,
    /// Textures made for built meshes ([`Self::add_texture`]).
    textures: Vec<wgpu::TextureView>,
    lights: Vec<ModelLight>,
    dynamic: DynamicLightBlock,
    /// World fog, from the next `prepare`.
    fog: FogUniforms,
    /// This frame's draws, in drawing order, with their pipeline.
    frame: Vec<(ModelDraw, PipelineKey)>,
    /// Only populated by the opt-in morph preparation path, in sorted order.
    frame_morphs: Vec<Option<FrameMorph>>,
    /// Whether each of `frame` is in the main view (the second view draws
    /// them all).
    frame_visible: Vec<bool>,
    /// The dynamic lights that reach each draw of `frame`, one bit each.
    frame_lights: Vec<u32>,
    opaque_groups: Option<OpaqueGroups>,
    /// Opaque colour slots in frame order, before the caller's per-pass filter.
    second_visible: Vec<usize>,
    second_blended: Vec<PendingBlend>,
    second_prepared: bool,
    /// Opaque commands form the prefix of frame, including outline passes.
    opaque_count: usize,
    blended_scratch: Vec<PendingBlend>,
    upload_scratch: Vec<u8>,
    /// [`Self::update_vertices`]' vertices, kept for their storage.
    vertex_scratch: Vec<ModelVertex>,
    /// Diffuse BRDF: false Lambert, true Burley.
    burley: bool,
    /// Whether materials uploaded from now on draw a packed occlusion map.
    packed_occlusion: bool,
}

fn create_buffer(gpu: &Gpu, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn vertex_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Cloth bindings and offsets ([`ModelRenderer::set_cloth_buffers`]).
#[derive(Debug, Clone)]
struct ClothBuffers {
    bindings: wgpu::Buffer,
    offsets: wgpu::Buffer,
}

impl ClothBuffers {
    /// Stand-ins until a game supplies its own: no draw reads them.
    fn empty(gpu: &Gpu) -> Self {
        Self {
            bindings: create_buffer(gpu, "model cloth bindings", 16, wgpu::BufferUsages::STORAGE),
            offsets: create_buffer(gpu, "model cloth offsets", 16, wgpu::BufferUsages::STORAGE),
        }
    }
}

fn create_draw_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    draws: &wgpu::Buffer,
    joints: &wgpu::Buffer,
    cloth: &ClothBuffers,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("model draws"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: draws,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniform>() as u64),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: joints.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: cloth.bindings.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: cloth.offsets.as_entire_binding(),
            },
        ],
    })
}

fn uniform_entry(binding: u32, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

/// What a globals bind group samples besides its uniform: the specular
/// probe and its sampler, the shadow map and its comparison sampler.
struct GlobalsViews<'a> {
    probe: &'a wgpu::TextureView,
    local: [&'a wgpu::TextureView; 5],
    sampler: &'a wgpu::Sampler,
    shadow: &'a wgpu::TextureView,
    shadow_sampler: &'a wgpu::Sampler,
    mirror: &'a wgpu::TextureView,
}

fn model_globals_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
    views: &GlobalsViews<'_>,
) -> wgpu::BindGroup {
    let GlobalsViews {
        probe,
        local,
        sampler,
        shadow,
        shadow_sampler,
        mirror,
    } = *views;
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("model globals"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(probe),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(shadow),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(mirror),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(local[0]),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(local[1]),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(local[2]),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(local[3]),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(local[4]),
            },
        ],
    })
}

/// The 1x1 black stand-in for the mirror view, in the renderer's format.
fn mirror_stand_in(gpu: &Gpu, format: wgpu::TextureFormat) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("model mirror stand-in"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// The view and projection a planar mirror's view is drawn with
/// ([`ModelRenderer::set_mirror_view`]): the world reflected in the
/// horizontal plane at `height`, then flipped left to right in clip space so
/// faces keep their winding and the models' own pipelines draw it (as the
/// water's actor reflection does). The model shader undoes the flip when it
/// reads the view back.
#[must_use]
pub fn mirror_view_projection(view_proj: Mat4, height: f32) -> Mat4 {
    MirrorPlane::horizontal(height).view_projection(view_proj)
}

/// An oriented world-space mirror. Its normal points toward the side to keep.
#[derive(Clone, Copy, Debug)]
pub struct MirrorPlane {
    normal: Vec3,
    offset: f32,
}

impl MirrorPlane {
    /// Returns None for an unusable normal or a non-finite plane.
    #[must_use]
    pub fn new(point: Vec3, normal: Vec3) -> Option<Self> {
        let normal = normal.try_normalize()?;
        let offset = -normal.dot(point);
        offset.is_finite().then_some(Self { normal, offset })
    }

    fn horizontal(height: f32) -> Self {
        Self {
            normal: Vec3::Y,
            offset: -height,
        }
    }

    /// Reflect a world-space position, including the camera eye.
    #[must_use]
    pub fn reflect_point(self, point: Vec3) -> Vec3 {
        point - 2.0 * (self.normal.dot(point) + self.offset) * self.normal
    }

    /// The reflected camera with a clip-space X flip to preserve winding.
    /// The mirror sampler in the model shader undoes this flip.
    #[must_use]
    pub fn view_projection(self, view_proj: Mat4) -> Mat4 {
        let n = self.normal;
        let reflect = Mat4::from_cols(
            (Vec3::X - 2.0 * n.x * n).extend(0.0),
            (Vec3::Y - 2.0 * n.y * n).extend(0.0),
            (Vec3::Z - 2.0 * n.z * n).extend(0.0),
            self.reflect_point(Vec3::ZERO).extend(1.0),
        );
        Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)) * view_proj * reflect
    }
}

/// A depth texture for the shadow map (or the 1x1 stand-in).
fn shadow_texture(gpu: &Gpu, label: &str, size: u32) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// The shadow map's depth format.
const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

impl ModelRenderer {
    #[must_use]
    pub fn new(gpu: &Gpu, color_format: wgpu::TextureFormat) -> Self {
        Self::with_material_filtering(gpu, color_format, 1)
    }

    /// Opt in to anisotropy and normal-variance filtering for PBR materials.
    pub fn with_material_filtering(gpu: &Gpu, color_format: wgpu::TextureFormat, anisotropy: u16) -> Self {
        Self::with_shading_options(gpu, color_format, anisotropy, false)
    }

    /// As with material filtering, optionally specialize lit surfaces and glass
    /// and skip unused textures, inactive ripples and unreachable lights. Fixed
    /// at creation so existing pipeline caches need no invalidation.
    pub fn with_shading_options(
        gpu: &Gpu,
        color_format: wgpu::TextureFormat,
        anisotropy: u16,
        skip_unused_shading: bool,
    ) -> Self {
        let anisotropy = super::world_renderer::sampler_anisotropy(f64::from(anisotropy));
        let device = &gpu.device;
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model globals"),
            entries: &[
                uniform_entry(0, false),
                texture_entry(1, wgpu::TextureViewDimension::Cube),
                texture_entry(6, wgpu::TextureViewDimension::Cube),
                texture_entry(7, wgpu::TextureViewDimension::Cube),
                texture_entry(8, wgpu::TextureViewDimension::Cube),
                texture_entry(9, wgpu::TextureViewDimension::Cube),
                texture_entry(10, wgpu::TextureViewDimension::Cube),
                sampler_entry(2),
                // The shadow map and its comparison sampler.
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                // The opt-in mirror view, read texel by texel.
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model draw"),
            entries: &[
                uniform_entry(0, true),
                vertex_storage_entry(1),
                vertex_storage_entry(2),
                vertex_storage_entry(3),
            ],
        });
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model material"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                sampler_entry(1),
                uniform_entry(2, false),
                // A PBR material's normal map and its metallic (B) and
                // roughness (G) map; flat and white without.
                texture_entry(3, wgpu::TextureViewDimension::D2),
                texture_entry(4, wgpu::TextureViewDimension::D2),
                // A PBR material's emissive map; white without.
                texture_entry(5, wgpu::TextureViewDimension::D2),
                texture_entry(6, wgpu::TextureViewDimension::D2),
                // A skin material's tiled micro-normal; flat without.
                texture_entry(7, wgpu::TextureViewDimension::D2),
                // A blended lightmap's other atlas and its texels' groups;
                // white and black without.
                texture_entry(8, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    ..texture_entry(9, wgpu::TextureViewDimension::D2)
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("model"),
            bind_group_layouts: &[Some(&globals_layout), Some(&draw_layout), Some(&material_layout)],
            immediate_size: 0,
        });
        // The shadow pass runs the same vertex stages with no material.
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("model shadow"),
            bind_group_layouts: &[Some(&globals_layout), Some(&draw_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("model.wgsl"),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("fog.wgsl"), include_str!("model.wgsl")).into()),
        });
        let standard_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("standard.wgsl"),
            source: wgpu::ShaderSource::Wgsl(format!("{FOG_WGSL}{STANDARD_WGSL}").into()),
        });
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("model globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let black_probe = SpecularProbe::black().upload(gpu).expect("valid fallback probe");
        let probe_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("specular probe"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("model shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_map = shadow_texture(gpu, "model shadow off", 1);
        // The shadow pass's own globals, which cannot sample the map it draws.
        let shadow_stand_in = shadow_texture(gpu, "model shadow stand-in", 1);
        let mirror_stand_in = mirror_stand_in(gpu, color_format);
        let globals_views = GlobalsViews {
            probe: &black_probe,
            local: [&black_probe; 5],
            sampler: &probe_sampler,
            shadow: &shadow_map,
            shadow_sampler: &shadow_sampler,
            mirror: &mirror_stand_in,
        };
        let globals_bind_group = model_globals_bind_group(gpu, &globals_layout, &globals_buffer, &globals_views);
        let view_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("model view globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_bind_group = model_globals_bind_group(gpu, &globals_layout, &view_buffer, &globals_views);
        let shadow_globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("model shadow globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_bind_group = model_globals_bind_group(
            gpu,
            &globals_layout,
            &shadow_globals,
            &GlobalsViews {
                shadow: &shadow_stand_in,
                ..globals_views
            },
        );
        let draw_capacity = 64;
        let draw_buffer = create_buffer(
            gpu,
            "model draws",
            DRAW_STRIDE * draw_capacity as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let joint_capacity = 128;
        let joint_buffer = create_buffer(
            gpu,
            "model joints",
            64 * joint_capacity as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let cloth = ClothBuffers::empty(gpu);
        let draw_bind_group = create_draw_bind_group(gpu, &draw_layout, &draw_buffer, &joint_buffer, &cloth);
        // glTF samplers on Washoi's models all repeat with trilinear filtering.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("model base"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: anisotropy,
            ..Default::default()
        });
        let white = upload_texture(gpu, "model white", &Rgba8Image::white())
            .create_view(&wgpu::TextureViewDescriptor::default());
        let no_groups = device
            .create_texture_with_data(
                &gpu.queue,
                &wgpu::TextureDescriptor {
                    label: Some("model lightmap groups"),
                    size: wgpu::Extent3d::default(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Uint,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &[0; 4],
            )
            .create_view(&wgpu::TextureViewDescriptor::default());
        let flat_normal = upload_texture(gpu, "model flat normal", &Rgba8Image::solid([128, 128, 255, 255]))
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            mirror_view: None,
            mirror_stand_in,
            target_share: [0.0; 2],
            right_handed: false,
            identity: NEXT_RENDERER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            gpu_serial: gpu.serial(),
            color_format,
            shader,
            standard_shader,
            layout,
            material_layout,
            pipelines: HashMap::new(),
            depth_pipelines: HashMap::new(),
            globals_buffer,
            globals_layout,
            globals_bind_group,
            probe_sampler,
            probe_view: black_probe.clone(),
            local_probes: std::array::from_fn(|_| None),
            black_probe,
            shadow: None,
            shadow_map,
            shadow_sampler,
            shadow_layout,
            shadow_globals,
            shadow_bind_group,
            shadow_casters: Vec::new(),
            shadow_pipelines: HashMap::new(),
            probe_intensity: 0.0,
            probe_box: None,
            material_filtering: anisotropy > 1,
            skip_unused_shading,
            material_inspection: ModelMaterialInspection::Shaded,
            probe_max_lod: 0.0,
            environment: [0.0; 4],
            irradiance: [[0.0; 4]; 9],
            globals: Globals::zeroed(),
            view_buffer,
            view_bind_group,
            draw_layout,
            draw_buffer,
            draw_capacity,
            instancing: false,
            continues_instance: Vec::new(),
            joint_buffer,
            joint_capacity,
            cloth,
            draw_bind_group,
            sampler,
            white,
            flat_normal,
            no_groups,
            lightmap_blend: [[0.0; 4]; LIGHTMAP_GROUPS / 4],
            skin_detail: None,
            models: Vec::new(),
            outline_normals: true,
            images: HashMap::new(),
            bc5_normals: HashMap::new(),
            textures: Vec::new(),
            lights: Vec::new(),
            dynamic: DynamicLightBlock::default(),
            fog: FogUniforms::default(),
            frame: Vec::new(),
            frame_morphs: Vec::new(),
            frame_visible: Vec::new(),
            frame_lights: Vec::new(),
            opaque_groups: None,
            second_visible: Vec::new(),
            second_blended: Vec::new(),
            second_prepared: false,
            opaque_count: 0,
            blended_scratch: Vec::new(),
            upload_scratch: Vec::new(),
            vertex_scratch: Vec::new(),
            burley: false,
            packed_occlusion: false,
        }
    }

    /// The scene lights that reach the models (at most four are used).
    /// The cluster's dynamic point lights for the next `prepare`.
    pub fn set_dynamic_lights(&mut self, lights: &[DynamicLight]) {
        self.dynamic = DynamicLightBlock::pack(lights);
    }

    /// Whether rigged models (and morph models) uploaded from now on get normals smoothed for
    /// [`ModelDraw::outline`] (on by default). Working them out takes longer
    /// than the rest of a dense body's upload, so a game that draws no
    /// outlines can leave them out; an outline drawn anyway uses the lit
    /// normals and may tear along hard edges.
    pub fn set_outline_normals(&mut self, on: bool) {
        self.outline_normals = on;
    }

    pub(super) fn outline_normals(&self) -> bool {
        self.outline_normals
    }

    /// The world fog the models draw in, from the next `prepare`.
    pub fn set_fog(&mut self, fog: FogUniforms) {
        self.fog = fog;
    }

    pub fn set_lights(&mut self, lights: Vec<ModelLight>) {
        self.lights = lights;
    }

    /// Chooses the directional lights' diffuse BRDF: Burley's, or Lambert's.
    /// Skins one eight-influence primitive about per-vertex centres of
    /// rotation (see [`super::skin_rotation_centers`]) instead of linear
    /// blending, from the next frame. `centers` are in the primitive's bind
    /// space, one per vertex.
    pub fn set_rotation_centers(
        &mut self,
        gpu: &Gpu,
        model: ModelHandle,
        primitive: usize,
        centers: &[[f32; 3]],
    ) -> Result<(), &'static str> {
        let p = self
            .models
            .get_mut(model.0)
            .and_then(|m| m.primitives.get_mut(primitive))
            .ok_or("no such model primitive")?;
        if p.secondary_skin.is_none() {
            return Err("rotation centres need an eight-influence skin");
        }
        if centers.len() as u64 * 12 != p.vertex.size() / std::mem::size_of::<ModelVertex>() as u64 * 12
            || centers.iter().flatten().any(|c| !c.is_finite())
        {
            return Err("one finite rotation centre per vertex");
        }
        p.rotation_centers = Some(gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("model rotation centres"),
            contents: bytemuck::cast_slice(centers),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.invalidate_bundles();
        Ok(())
    }

    /// Binds a game's cloth buffers, read by draws that carry a
    /// [`ClothDraw`]: `bindings` holds one `[u32; 4]` per bound vertex (two
    /// offset indices, then two `f32` weights as bits), `offsets` one
    /// `[f32; 4]` per offset (xyz in the skin's output space). Both need
    /// `STORAGE` usage; a game may write them from a compute pass. Takes
    /// effect from the next frame's draws.
    pub fn set_cloth_buffers(&mut self, gpu: &Gpu, bindings: &wgpu::Buffer, offsets: &wgpu::Buffer) {
        if self.cloth.bindings == *bindings && self.cloth.offsets == *offsets {
            return;
        }
        self.cloth = ClothBuffers {
            bindings: bindings.clone(),
            offsets: offsets.clone(),
        };
        self.invalidate_bundles();
        self.draw_bind_group = create_draw_bind_group(
            gpu,
            &self.draw_layout,
            &self.draw_buffer,
            &self.joint_buffer,
            &self.cloth,
        );
    }

    /// Opt in (for models uploaded after this call) to glTF's
    /// `occlusionTexture` where it is packed in the metallic-roughness
    /// map's red channel: it darkens hemispheric light and reflections.
    pub fn set_packed_occlusion(&mut self, on: bool) {
        self.packed_occlusion = on;
    }

    /// The tiled tangent-space micro-normal (pores and fine lines) that
    /// skin materials ([`ModelMaterialMode::Skin`]) uploaded after this
    /// call sample; a flat one before it.
    pub fn set_skin_detail(&mut self, gpu: &Gpu, image: &Rgba8Image) {
        self.skin_detail =
            Some(upload_texture(gpu, "skin detail", image).create_view(&wgpu::TextureViewDescriptor::default()));
    }

    pub fn set_burley_diffuse(&mut self, burley: bool) {
        self.burley = burley;
    }

    pub fn set_material_inspection(&mut self, mode: ModelMaterialInspection) {
        self.material_inspection = mode;
    }

    /// Sets an optional prefiltered specular environment for this renderer.
    /// Call before prepare, when the environment changes, not every frame.
    /// `None` restores the original model lighting behavior. Explicit per-draw
    /// legacy reflection fills take precedence. Diffuse and BSP are unchanged.
    pub fn set_specular_probe(&mut self, gpu: &Gpu, probe: Option<&SpecularProbe>) -> Result<(), &'static str> {
        let uploaded = probe.map(|p| p.upload(gpu)).transpose()?;
        self.probe_view = uploaded.unwrap_or_else(|| self.black_probe.clone());
        self.rebind_globals(gpu);
        self.probe_intensity = probe.map_or(0.0, |p| p.intensity);
        self.probe_max_lod = probe.map_or(0.0, |p| (p.levels.len() - 1) as f32);
        self.probe_box = None;
        Ok(())
    }

    /// Sets optional image-based lighting ([`EnvironmentLighting`]): its
    /// specular probe as [`Self::set_specular_probe`] would, and its
    /// diffuse irradiance on every lit material (skin per channel, with
    /// its wrap, and through thin skin from behind). `None` restores the
    /// original lighting. Call when the environment changes, not every
    /// frame.
    pub fn set_environment(
        &mut self,
        gpu: &Gpu,
        environment: Option<&EnvironmentLighting>,
    ) -> Result<(), &'static str> {
        self.set_specular_probe(gpu, environment.map(|e| &e.probe))?;
        match environment {
            Some(e) => {
                if !e.diffuse_intensity.is_finite()
                    || !e.transmission.is_finite()
                    || e.irradiance.iter().flatten().any(|c| !c.is_finite())
                {
                    return Err("invalid environment irradiance");
                }
                self.environment = [1.0, e.diffuse_intensity.max(0.0), e.transmission.max(0.0), 0.0];
                self.irradiance = e.irradiance.map(|c| [c[0], c[1], c[2], 0.0]);
            }
            None => {
                self.environment = [0.0; 4];
                self.irradiance = [[0.0; 4]; 9];
            }
        }
        Ok(())
    }

    /// Remakes the main and second view's globals bind groups after their
    /// probe or shadow map changed.
    fn rebind_globals(&mut self, gpu: &Gpu) {
        self.invalidate_bundles();
        let views = GlobalsViews {
            probe: &self.probe_view,
            local: self
                .local_probes
                .each_ref()
                .map(|p| p.as_ref().map_or(&self.black_probe, |entry| &entry.0)),
            sampler: &self.probe_sampler,
            shadow: &self.shadow_map,
            shadow_sampler: &self.shadow_sampler,
            mirror: self.mirror_view.as_ref().unwrap_or(&self.mirror_stand_in),
        };
        self.globals_bind_group = model_globals_bind_group(gpu, &self.globals_layout, &self.globals_buffer, &views);
        let views = GlobalsViews {
            mirror: &self.mirror_stand_in,
            ..views
        };
        self.view_bind_group = model_globals_bind_group(gpu, &self.globals_layout, &self.view_buffer, &views);
    }

    /// Turns the shadow map on (or off with `None`) from the next
    /// [`Self::prepare`]: it draws the frame's opaque lit draws from the
    /// light before the frame and darkens that light's share on every lit
    /// material. Without it, nothing changes.
    pub fn set_shadow(&mut self, gpu: &Gpu, shadow: Option<ModelShadow>) {
        let size = |s: Option<&ModelShadow>| {
            s.map_or(1, |s| {
                s.resolution.clamp(16, gpu.device.limits().max_texture_dimension_2d)
            })
        };
        if size(shadow.as_ref()) != size(self.shadow.as_ref()) || shadow.is_some() != self.shadow.is_some() {
            self.shadow_map = shadow_texture(gpu, "model shadow", size(shadow.as_ref()));
            self.rebind_globals(gpu);
        }
        self.shadow = shadow.map(|s| ModelShadow {
            resolution: size(Some(&s)),
            ..s
        });
    }

    fn shadow_pipeline(&mut self, gpu: &Gpu, skinned: bool, extended: bool, centers: bool) {
        if self.shadow_pipelines.contains_key(&(skinned, extended, centers)) {
            return;
        }
        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ModelVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 5 => Float32x2],
        };
        let skin_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![3 => Uint32x4, 4 => Float32x4],
        };
        let secondary_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![6 => Uint32x4, 7 => Float32x4],
        };
        let centers_layout = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![8 => Float32x3],
        };
        let buffers = [
            Some(mesh_layout),
            Some(skin_layout),
            Some(secondary_layout),
            Some(centers_layout),
        ];
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("model shadow"),
            layout: Some(&self.shadow_layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some(match (skinned, extended) {
                    (true, true) if centers => "vs_skinned_centers",
                    (true, true) => "vs_skinned_extended",
                    (true, false) => "vs_skinned",
                    (false, _) => "vs_main",
                }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers[..if centers {
                    4
                } else if extended {
                    3
                } else if skinned {
                    2
                } else {
                    1
                }],
            },
            // Both faces cast: thin and double-sided pieces (an ear, a
            // shirt) block light whichever way they face.
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        self.shadow_pipelines.insert((skinned, extended, centers), pipeline);
    }

    /// Draws this frame's opaque lit draws into the shadow map and submits
    /// it, after `prepare` has written their uniforms.
    fn render_shadow(&mut self, gpu: &Gpu) {
        self.shadow_casters.clear();
        let mut previous = None;
        for i in 0..self.opaque_count {
            let (draw, key) = &self.frame[i];
            if key.pass != PassKind::Color || key.standard {
                continue;
            }
            let model = &self.models[draw.model.0];
            let material = model.material_index(draw, &model.primitives[draw.primitive]);
            if !model.materials.get(material).is_some_and(|m| m.casts_shadow) {
                continue;
            }
            self.shadow_casters.push(i);
            let variant = (key.skinned, key.extended_skin, key.rotation_centers);
            if previous != Some(variant) {
                self.shadow_pipeline(gpu, variant.0, variant.1, variant.2);
                previous = Some(variant);
            }
        }
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("model shadow"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("model shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.shadow_bind_group, &[]);
            let mut pipeline = None;
            let mut buffers = None;
            for &i in &self.shadow_casters {
                let (draw, key) = &self.frame[i];
                let primitive = &self.models[draw.model.0].primitives[draw.primitive];
                let variant = (key.skinned, key.extended_skin, key.rotation_centers);
                if pipeline != Some(variant) {
                    pass.set_pipeline(&self.shadow_pipelines[&variant]);
                    pipeline = Some(variant);
                }
                pass.set_bind_group(1, &self.draw_bind_group, &[(i as u64 * DRAW_STRIDE) as u32]);
                let morph = self.frame_morphs.get(i).and_then(Option::as_ref);
                // Morph vertices belong to a frame slot even when the primitive repeats.
                let mesh = (draw.model.0, draw.primitive, morph.map(|_| i));
                if buffers != Some(mesh) {
                    pass.set_vertex_buffer(0, morph.map_or(&primitive.vertex, |m| &m.vertex).slice(..));
                    if let Some(skin) = &primitive.skin {
                        pass.set_vertex_buffer(1, skin.slice(..));
                    }
                    if let Some(skin) = &primitive.secondary_skin {
                        pass.set_vertex_buffer(2, skin.slice(..));
                    }
                    if let (true, Some(centers)) = (key.rotation_centers, &primitive.rotation_centers) {
                        pass.set_vertex_buffer(3, centers.slice(..));
                    }
                    pass.set_index_buffer(primitive.index.slice(..), wgpu::IndexFormat::Uint32);
                    buffers = Some(mesh);
                }
                pass.draw_indexed(0..primitive.count, 0, 0..1);
            }
        }
        gpu.queue.submit([encoder.finish()]);
    }

    pub fn exchange_local_probes(&mut self, gpu: &Gpu, other: &mut LocalProbeSet) {
        std::mem::swap(&mut self.local_probes, &mut other.0);
        self.rebind_globals(gpu);
    }

    /// Install a bounded, box-projected reflection probe. Slots 0 through 4 are
    /// shared by the main and reflected views. Only opted-in draws sample them.
    pub fn set_local_specular_probe(
        &mut self,
        gpu: &Gpu,
        slot: usize,
        probe: &SpecularProbe,
        position: Vec3,
        min: Vec3,
        max: Vec3,
    ) -> Result<(), &'static str> {
        let entry = self.local_probes.get_mut(slot).ok_or("invalid local probe slot")?;
        if !position.is_finite()
            || !min.is_finite()
            || !max.is_finite()
            || !position.cmpgt(min).all()
            || !position.cmplt(max).all()
        {
            return Err("invalid local probe box");
        }
        let view = probe.upload(gpu)?;
        *entry = Some((
            view,
            [
                position.extend(probe.intensity).into(),
                min.extend((probe.levels.len() - 1) as f32).into(),
                max.extend(0.).into(),
            ],
        ));
        self.rebind_globals(gpu);
        Ok(())
    }

    /// Bind one box-projected cubemap. Points outside the box use its original direction.
    pub fn set_box_specular_probe(
        &mut self,
        gpu: &Gpu,
        probe: &SpecularProbe,
        position: Vec3,
        min: Vec3,
        max: Vec3,
    ) -> Result<(), &'static str> {
        if !position.is_finite()
            || !min.is_finite()
            || !max.is_finite()
            || !position.cmpgt(min).all()
            || !position.cmplt(max).all()
        {
            return Err("invalid specular probe box");
        }
        self.set_specular_probe(gpu, Some(probe))?;
        self.probe_box = Some([position, min, max]);
        Ok(())
    }

    /// Uploads chains from [`ModelImages::decode`]; a later upload of a model
    /// with the same image bytes reuses them instead of decoding. Chains cut
    /// for a larger texture limit than this device's are left out (decoded
    /// again at upload), as are images this renderer already holds.
    pub fn add_images(&mut self, gpu: &Gpu, images: ModelImages) {
        let max = gpu.device.limits().max_texture_dimension_2d;
        if images.max_dimension > max {
            return;
        }
        for (bytes, name, chain) in images.chains {
            if self.images.contains_key(&bytes) {
                continue;
            }
            let view = chain
                .map(|levels| upload_levels(gpu, &name, &levels).create_view(&wgpu::TextureViewDescriptor::default()));
            self.images.insert(bytes, view);
        }
    }

    /// Seed the image cache before uploading a model. Supply the original encoded
    /// image as the cache key and tightly packed 16-byte blocks, largest mip
    /// first through 1x1 (round each mip up to whole blocks). BC7 is RGBA
    /// in the same colour space as ordinary uploads. BC5 is for tangent-space
    /// normals only, with positive Z reconstructed after filtering.
    ///
    /// Returns false for unsupported devices, invalid layouts and existing
    /// entries. The caller verifies the blocks correspond to the source image.
    /// No compression shaders run and missing entries use ordinary uploads.
    pub fn add_block_image(
        &mut self,
        gpu: &Gpu,
        encoded: &[u8],
        size: [u32; 2],
        format: wgpu::TextureFormat,
        blocks: &[u8],
    ) -> bool {
        let normal = match format {
            wgpu::TextureFormat::Bc5RgUnorm => true,
            wgpu::TextureFormat::Bc7RgbaUnorm => false,
            _ => return false,
        };
        let limit = gpu.device.limits().max_texture_dimension_2d;
        if self.gpu_serial != gpu.serial()
            || !gpu.device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            || encoded.is_empty()
            || size.iter().any(|&n| n == 0 || n > limit || n % 4 != 0)
            || if normal {
                self.bc5_normals.contains_key(encoded)
            } else {
                self.images.contains_key(encoded)
            }
        {
            return false;
        }
        let [width, height] = size;
        let mip_level_count = width.max(height).ilog2() + 1;
        let bytes: u64 = (0..mip_level_count)
            .map(|m| {
                let blocks = |n: u32| u64::from((n >> m).max(1).div_ceil(4));
                blocks(width) * blocks(height) * 16
            })
            .sum();
        if bytes != blocks.len() as u64 {
            return false;
        }
        let texture = gpu.device.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("precompressed model image"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            blocks,
        );
        let view = texture.create_view(&Default::default());
        if normal {
            self.bc5_normals.insert(encoded.to_vec(), view);
        } else {
            self.images.insert(encoded.to_vec(), Some(view));
        }
        true
    }

    /// Uploads a model; `mode` says how each of its materials draws.
    pub fn upload(
        &mut self,
        gpu: &Gpu,
        model: &GltfModel,
        mode: impl Fn(&ModelMaterial) -> ModelMaterialMode,
    ) -> ModelHandle {
        self.upload_inner(gpu, model, mode, None, None, HashMap::new())
    }

    /// Upload an opt-in rigged model with a second skin stream. Models
    /// without one retain their ordinary four-influence buffers and pipeline.
    pub fn upload_extended_skin(
        &mut self,
        gpu: &Gpu,
        model: &GltfModel,
        mode: impl Fn(&ModelMaterial) -> ModelMaterialMode,
        streams: &ExtendedSkinStreams,
    ) -> Result<ModelHandle, &'static str> {
        if streams.len() != model.primitives.len()
            || streams.iter().zip(&model.primitives).any(|(extra, p)| {
                extra.as_ref().is_some_and(|extra| {
                    let Some(primary) = &p.skin else { return true };
                    let Some(binding) = model.skeleton.skins.get(primary.skin) else {
                        return true;
                    };
                    let n = p.positions.len();
                    primary.skin != extra.skin
                        || [
                            primary.joints.len(),
                            primary.weights.len(),
                            extra.joints.len(),
                            extra.weights.len(),
                        ]
                        .iter()
                        .any(|&len| len != n)
                        || primary
                            .joints
                            .iter()
                            .chain(&extra.joints)
                            .flatten()
                            .any(|&j| j as usize >= binding.joints.len())
                        || primary
                            .weights
                            .iter()
                            .chain(&extra.weights)
                            .flatten()
                            .any(|&w| !w.is_finite() || w < 0.0)
                        || primary
                            .weights
                            .iter()
                            .zip(&extra.weights)
                            .any(|(a, b)| (a.iter().chain(b).sum::<f32>() - 1.0).abs() > 0.0001)
                })
            })
        {
            return Err("invalid extended skin stream");
        }
        Ok(self.upload_inner(gpu, model, mode, None, Some(streams), HashMap::new()))
    }

    /// Opt-in static diffuse irradiance. UV1 streams correspond to the model's
    /// primitives; absent streams retain ordinary lighting. Atlas RGB contains
    /// `(irradiance / range)^(1/2.2)` in UNORM bytes. The bake includes direct
    /// and indirect diffuse light, WITHOUT receiver albedo. Runtime specular
    /// and emissive still apply. Static meshes only; do not stream their vertices.
    pub fn upload_lightmapped(
        &mut self,
        gpu: &Gpu,
        model: &GltfModel,
        mode: impl Fn(&ModelMaterial) -> ModelMaterialMode,
        uvs: &[Option<Vec<[f32; 2]>>],
        atlas: &Rgba8Image,
        range: f32,
    ) -> Result<ModelHandle, &'static str> {
        self.upload_lightmapped_states(gpu, model, mode, uvs, atlas, range, None)
    }

    /// [`Self::upload_lightmapped`] with a second atlas. Each group of texels
    /// blends from `atlas` to `blend.other` on its own, in linear light, by
    /// [`Self::set_lightmap_blend`]: the light through a door as it shuts.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_lightmapped_blend(
        &mut self,
        gpu: &Gpu,
        model: &GltfModel,
        mode: impl Fn(&ModelMaterial) -> ModelMaterialMode,
        uvs: &[Option<Vec<[f32; 2]>>],
        atlas: &Rgba8Image,
        range: f32,
        blend: LightmapBlend<'_>,
    ) -> Result<ModelHandle, &'static str> {
        self.upload_lightmapped_states(gpu, model, mode, uvs, atlas, range, Some(blend))
    }

    /// How far each group of blended lightmap texels is toward the other
    /// atlas, 0 to 1, from group 0 on (which stays at the first atlas, as do
    /// groups left out). Takes effect from the next [`Self::prepare`].
    pub fn set_lightmap_blend(&mut self, shares: &[f32]) {
        self.lightmap_blend = [[0.0; 4]; LIGHTMAP_GROUPS / 4];
        for (group, share) in shares.iter().enumerate().take(LIGHTMAP_GROUPS).skip(1) {
            let share = if share.is_finite() { share.clamp(0.0, 1.0) } else { 0.0 };
            self.lightmap_blend[group / 4][group % 4] = share;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_lightmapped_states(
        &mut self,
        gpu: &Gpu,
        model: &GltfModel,
        mode: impl Fn(&ModelMaterial) -> ModelMaterialMode,
        uvs: &[Option<Vec<[f32; 2]>>],
        atlas: &Rgba8Image,
        range: f32,
        blend: Option<LightmapBlend<'_>>,
    ) -> Result<ModelHandle, &'static str> {
        if !range.is_finite()
            || range <= 0.0
            || atlas.width == 0
            || atlas.height == 0
            || atlas.width > gpu.device.limits().max_texture_dimension_2d
            || atlas.height > gpu.device.limits().max_texture_dimension_2d
            || (atlas.width as usize)
                .checked_mul(atlas.height as usize)
                .and_then(|n| n.checked_mul(4))
                != Some(atlas.pixels.len())
            || uvs.len() != model.primitives.len()
            || uvs.iter().zip(&model.primitives).any(|(uv, p)| {
                uv.as_ref().is_some_and(|v| {
                    v.len() != p.positions.len()
                        || p.skin.is_some()
                        || v.iter().flatten().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
                })
            })
        {
            return Err("invalid static lightmap atlas or UV stream");
        }
        if blend.is_some_and(|blend| {
            (blend.other.width, blend.other.height) != (atlas.width, atlas.height)
                || blend.other.pixels.len() != atlas.pixels.len()
                || blend.groups.len() != atlas.pixels.len() / 4
        }) {
            return Err("invalid second lightmap atlas or groups");
        }
        // Preserve the encoded radiance; neither BC7 nor ordinary color mip
        // generation is appropriate for this UV-island atlas. A future
        // atlas-specific mip generator can filter in linear light.
        let texture = |label, format, pixels: &[u8]| {
            let texture = gpu.device.create_texture_with_data(
                &gpu.queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: atlas.width,
                        height: atlas.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                pixels,
            );
            texture.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let rgba = wgpu::TextureFormat::Rgba8Unorm;
        let view = texture("static lightmap", rgba, &atlas.pixels);
        let blended = blend.map(|blend| {
            [
                texture("other static lightmap", rgba, &blend.other.pixels),
                texture(
                    "lightmap groups",
                    wgpu::TextureFormat::R32Uint,
                    bytemuck::cast_slice(blend.groups),
                ),
            ]
        });
        let lightmap = Some((uvs, &view, range, blended));
        Ok(self.upload_inner(gpu, model, mode, lightmap, None, HashMap::new()))
    }

    /// The BC5 texture that stands in for a material's normal map, if any.
    fn bc5_normal(&self, model: &GltfModel, material: &ModelMaterial) -> Option<&wgpu::TextureView> {
        if self.bc5_normals.is_empty() {
            return None;
        }
        self.bc5_normals.get(&model.images.get(material.normal_image?)?.bytes)
    }

    /// Decodes and uploads those of `wanted` that no model brought yet. The
    /// decoding and the mip chains are CPU work, so they run a few at a time
    /// on threads of their own (one at a time in the browser, which has
    /// none); no more, as a 4K image and its chain take 85 MB until uploaded.
    fn upload_images(&mut self, gpu: &Gpu, model: &GltfModel, wanted: &[usize]) {
        let limit = gpu.device.limits().max_texture_dimension_2d;
        let prepare = |image: usize| {
            let img = &model.images[image];
            let decoded = decode_image(&img.name, &img.bytes)?;
            let base = Rgba8Image {
                width: decoded.width,
                height: decoded.height,
                pixels: decoded.pixels,
            };
            Some(owned_texture_levels(base, limit))
        };
        let mut missing: Vec<usize> = Vec::new();
        for &image in wanted {
            let bytes = &model.images[image].bytes;
            if !self.images.contains_key(bytes) && !missing.iter().any(|&other| model.images[other].bytes == *bytes) {
                missing.push(image);
            }
        }
        let threads = if cfg!(target_arch = "wasm32") {
            1
        } else {
            std::thread::available_parallelism().map_or(1, usize::from).clamp(1, 4)
        };
        for some in missing.chunks(threads) {
            let prepared: Vec<_> = if some.len() == 1 {
                vec![prepare(some[0])]
            } else {
                std::thread::scope(|scope| {
                    let running: Vec<_> = some.iter().map(|&image| scope.spawn(move || prepare(image))).collect();
                    running
                        .into_iter()
                        .map(|thread| thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
                        .collect()
                })
            };
            for (&image, levels) in some.iter().zip(prepared) {
                let img = &model.images[image];
                let view = levels.map(|levels| {
                    upload_levels(gpu, &img.name, &levels).create_view(&wgpu::TextureViewDescriptor::default())
                });
                self.images.insert(img.bytes.clone(), view);
            }
        }
    }

    fn upload_inner(
        &mut self,
        gpu: &Gpu,
        model: &GltfModel,
        mode: impl Fn(&ModelMaterial) -> ModelMaterialMode,
        lightmap: Option<LightmapUpload<'_>>,
        extended: Option<&ExtendedSkinStreams>,
        // Views for image indices that are already textures (built meshes').
        preset: HashMap<usize, wgpu::TextureView>,
    ) -> ModelHandle {
        let device = &gpu.device;
        let mut views = preset;
        let mut materials = Vec::new();
        let fallback = ModelMaterial::default();
        let count = model.materials.len().max(1);
        // The images each material samples: all of them first, so the ones
        // not uploaded yet can decode side by side.
        let mut wanted = Vec::new();
        for i in 0..count {
            let m = model.materials.get(i).unwrap_or(&fallback);
            let lit = !matches!(mode(m), ModelMaterialMode::Standard(_));
            let maps = [
                Some(m.base_color_image),
                (lit && self.bc5_normal(model, m).is_none()).then_some(m.normal_image),
                lit.then_some(m.metallic_roughness_image),
                lit.then_some(m.emissive_image),
            ];
            for image in maps.into_iter().flatten().flatten() {
                if !views.contains_key(&image) && !wanted.contains(&image) && image < model.images.len() {
                    wanted.push(image);
                }
            }
        }
        self.upload_images(gpu, model, &wanted);
        for image in wanted {
            if let Some(Some(view)) = self.images.get(&model.images[image].bytes) {
                views.insert(image, view.clone());
            }
        }
        for i in 0..count {
            let m = model.materials.get(i).unwrap_or(&fallback);
            let mode = mode(m);
            let lit = !matches!(mode, ModelMaterialMode::Standard(_));
            let bc5 = self.bc5_normal(model, m).filter(|_| lit);
            let view = m.base_color_image.and_then(|i| views.get(&i)).unwrap_or(&self.white);
            let normal_view = bc5.or_else(|| m.normal_image.filter(|_| lit).and_then(|i| views.get(&i)));
            let mr_view = m
                .metallic_roughness_image
                .filter(|_| lit)
                .and_then(|i| views.get(&i))
                .unwrap_or(&self.white);
            let emissive_view = m.emissive_image.filter(|_| lit).and_then(|i| views.get(&i));
            if let ModelMaterialMode::Standard(params) = mode {
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("standard material"),
                    contents: bytemuck::bytes_of(&params.uniform()),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                materials.push(GpuMaterial {
                    bind_group: self.material_bind_group(
                        gpu,
                        [
                            view,
                            &self.flat_normal,
                            &self.white,
                            &self.white,
                            &self.white,
                            &self.flat_normal,
                            &self.white,
                            &self.no_groups,
                        ],
                        &buffer,
                    ),
                    blend: match (params.blends(), params.alpha_mode) {
                        (false, _) => BlendKind::Opaque,
                        (true, StandardAlphaMode::Combine) => BlendKind::Alpha,
                        (true, StandardAlphaMode::Add) => BlendKind::Add,
                        (true, StandardAlphaMode::OneOne) => BlendKind::OneOne,
                    },
                    two_sided: !params.back_face_culling,
                    standard: true,
                    plain_pbr: false,
                    simple_surface: false,
                    skip_faded: self.skip_unused_shading
                        && params.blends()
                        && params.alpha_mode != StandardAlphaMode::OneOne
                        && params.opacity_fresnel.is_none(),
                    diffuse_alpha: self.skip_unused_shading
                        && params.blends()
                        && params.alpha_mode != StandardAlphaMode::OneOne
                        && params.texture.diffuse
                        && params.texture.alpha_from_diffuse
                        && !params.texture.opacity_rgb
                        && !params.texture.emissive
                        && !params.disable_lighting
                        && !params.emissive_as_illumination
                        && params.emissive_fresnel.is_none()
                        && params.opacity_fresnel.is_none(),
                    // Babylon's transparent pass sets the alpha mode, which
                    // turns depth writes off (`setAlphaMode`).
                    depth_write: !params.disable_depth_write && !params.blends(),
                    depth_always: params.depth_always,
                    decal: false,
                    separate_culling: params.separate_culling_pass && !params.back_face_culling,
                    casts_shadow: false,
                });
                continue;
            }
            let (blend, two_sided, alpha, unlit) = match mode {
                ModelMaterialMode::Lit => (
                    if m.alpha_mode == AlphaMode::Blend {
                        BlendKind::Alpha
                    } else {
                        BlendKind::Opaque
                    },
                    m.double_sided,
                    1.0,
                    0.0,
                ),
                ModelMaterialMode::LitTwoSided => (
                    if m.alpha_mode == AlphaMode::Blend {
                        BlendKind::Alpha
                    } else {
                        BlendKind::Opaque
                    },
                    true,
                    1.0,
                    0.0,
                ),
                ModelMaterialMode::AddedLight => (BlendKind::Add, true, 1.0, 1.0),
                ModelMaterialMode::Glass(alpha) => (BlendKind::Alpha, true, alpha, 0.0),
                ModelMaterialMode::Eye(_) => (BlendKind::Opaque, m.double_sided, 1.0, 0.0),
                ModelMaterialMode::Skin(_) | ModelMaterialMode::Toon(_) => (
                    if m.alpha_mode == AlphaMode::Blend {
                        BlendKind::Alpha
                    } else {
                        BlendKind::Opaque
                    },
                    m.double_sided,
                    1.0,
                    0.0,
                ),
                ModelMaterialMode::Standard(_) => unreachable!("handled above"),
            };
            let skin = match mode {
                ModelMaterialMode::Skin(shading) => Some(shading),
                _ => None,
            };
            let shading = match mode {
                ModelMaterialMode::Skin(shading) => Some(shading.uniform()),
                ModelMaterialMode::Eye(eye) => Some(eye.uniform()),
                ModelMaterialMode::Toon(toon) => Some(toon.uniform()),
                _ => None,
            };
            let uniform = MaterialUniform {
                base_color: m.base_color,
                params: [m.metallic, m.roughness, unlit, alpha],
                // The glTF loader turns twoSidedLighting on for a double-sided
                // material only: a back face of any other keeps its normal.
                maps: [
                    if bc5.is_some() {
                        2.0
                    } else {
                        f32::from(u8::from(normal_view.is_some()))
                    },
                    f32::from(u8::from(m.double_sided)),
                    lightmap
                        .as_ref()
                        .filter(|_| blend == BlendKind::Opaque && unlit == 0.0)
                        .map_or(0.0, |(_, _, range, _)| *range),
                    // Packed occlusion: the same image as metallic-roughness.
                    if self.packed_occlusion
                        && m.occlusion_image.is_some()
                        && m.occlusion_image == m.metallic_roughness_image
                        && views.contains_key(&m.occlusion_image.unwrap_or(usize::MAX))
                    {
                        m.occlusion_strength.clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                ],
                emissive: [
                    m.emissive[0],
                    m.emissive[1],
                    m.emissive[2],
                    f32::from(u8::from(emissive_view.is_some())),
                ],
                skin: shading.unwrap_or([[0.0; 4]; 4]),
                textures: [u32::from(view != &self.white), u32::from(mr_view != &self.white), 0, 0],
            };
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model material"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let blended = lightmap.as_ref().and_then(|(.., blended)| blended.as_ref());
            let plain_pbr = self.skip_unused_shading
                && matches!(
                    mode,
                    ModelMaterialMode::Lit | ModelMaterialMode::LitTwoSided | ModelMaterialMode::Glass(_)
                );
            materials.push(GpuMaterial {
                bind_group: self.material_bind_group(
                    gpu,
                    [
                        view,
                        normal_view.unwrap_or(&self.flat_normal),
                        mr_view,
                        emissive_view.unwrap_or(&self.white),
                        lightmap.as_ref().map_or(&self.white, |(_, view, ..)| view),
                        skin.and(self.skin_detail.as_ref()).unwrap_or(&self.flat_normal),
                        blended.map_or(&self.white, |[other, _]| other),
                        blended.map_or(&self.no_groups, |[_, groups]| groups),
                    ],
                    &buffer,
                ),
                blend,
                two_sided,
                standard: false,
                diffuse_alpha: false,
                plain_pbr,
                simple_surface: plain_pbr && normal_view.is_none() && mr_view == &self.white && emissive_view.is_none(),
                skip_faded: self.skip_unused_shading && matches!(blend, BlendKind::Alpha | BlendKind::Add),
                depth_write: blend == BlendKind::Opaque,
                depth_always: false,
                decal: matches!(mode, ModelMaterialMode::Toon(toon) if toon.decal),
                separate_culling: false,
                casts_shadow: !matches!(mode, ModelMaterialMode::Eye(_)),
            });
        }
        let primitives = model
            .primitives
            .iter()
            .enumerate()
            .map(|(primitive_index, p)| {
                let vertices: Vec<ModelVertex> = p
                    .positions
                    .iter()
                    .enumerate()
                    .map(|(i, &position)| ModelVertex {
                        position,
                        normal: p.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                        uv: p.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                        lightmap_uv: lightmap
                            .as_ref()
                            .and_then(|(uvs, ..)| uvs[primitive_index].as_ref())
                            .map_or([-1.0, -1.0], |uvs| uvs[i]),
                    })
                    .collect();
                // The outline's own normals: a hard edge's split vertices
                // averaged, so the outline does not tear along it.
                let outline_vertex = p
                    .skin
                    .as_ref()
                    .filter(|_| self.outline_normals)
                    .and_then(|skin| {
                        if let Some(extra) = extended.and_then(|s| s[primitive_index].as_ref()) {
                            let joints: Vec<[u32; 8]> = skin
                                .joints
                                .iter()
                                .zip(&extra.joints)
                                .map(|(a, b)| std::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] }))
                                .collect();
                            let weights: Vec<[f32; 8]> = skin
                                .weights
                                .iter()
                                .zip(&extra.weights)
                                .map(|(a, b)| std::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] }))
                                .collect();
                            super::player_outline_smoothing::smooth_outline_normals(
                                &p.positions,
                                &p.normals,
                                &joints,
                                &weights,
                            )
                        } else {
                            smooth_player_outline_normals(&p.positions, &p.normals, &skin.joints, &skin.weights)
                        }
                    })
                    .map(|normals| {
                        let smoothed: Vec<ModelVertex> = vertices
                            .iter()
                            .zip(normals)
                            .map(|(v, normal)| ModelVertex { normal, ..*v })
                            .collect();
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("model outline vertices"),
                            contents: bytemuck::cast_slice(&smoothed),
                            usage: wgpu::BufferUsages::VERTEX,
                        })
                    });
                GpuPrimitive {
                    vertex: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("model vertices"),
                        contents: bytemuck::cast_slice(&vertices),
                        // Effects (trails) rewrite theirs each frame.
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    }),
                    outline_vertex,
                    skin: skin_vertices(p).map(|skin| {
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("model skin"),
                            contents: bytemuck::cast_slice(&skin),
                            usage: wgpu::BufferUsages::VERTEX,
                        })
                    }),
                    secondary_skin: extended.and_then(|s| s[primitive_index].as_ref()).map(|skin| {
                        let vertices: Vec<SkinVertex> = skin
                            .joints
                            .iter()
                            .zip(&skin.weights)
                            .map(|(&joints, &weights)| SkinVertex { joints, weights })
                            .collect();
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("model secondary skin"),
                            contents: bytemuck::cast_slice(&vertices),
                            usage: wgpu::BufferUsages::VERTEX,
                        })
                    }),
                    rotation_centers: None,
                    colors: None,
                    index: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("model indices"),
                        contents: bytemuck::cast_slice(&p.indices),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
                    count: p.indices.len() as u32,
                    material: p.material.unwrap_or(0).min(count - 1),
                    bounds_center: p.bounds_center,
                    bounds_min: position_bounds(&p.positions).0,
                    bounds_max: position_bounds(&p.positions).1,
                    creation_order: p.creation_order,
                }
            })
            .collect();
        let own_materials = materials.len();
        self.models.push(GpuModel {
            primitives,
            materials,
            own_materials,
        });
        ModelHandle(self.models.len() - 1)
    }

    /// Uploads an RGBA8 image (display gamma, as glTF stores base colour)
    /// with its mip chain, for built meshes ([`MeshTextures`]). Not SHAG's.
    pub fn add_texture(&mut self, gpu: &Gpu, image: &Rgba8Image) -> Result<ModelTexture, &'static str> {
        let limit = gpu.device.limits().max_texture_dimension_2d;
        if image.width == 0
            || image.height == 0
            || (image.width as usize) * (image.height as usize) * 4 != image.pixels.len()
        {
            return Err("texture is not width by height RGBA8");
        }
        let levels = super::world_renderer::texture_levels(image, limit);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("model built texture"),
            size: wgpu::Extent3d {
                width: levels[0].width,
                height: levels[0].height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (mip_level, level) in levels.iter().enumerate() {
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &level.pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(level.width * 4),
                    rows_per_image: Some(level.height),
                },
                wgpu::Extent3d {
                    width: level.width,
                    height: level.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.textures
            .push(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        Ok(ModelTexture(self.textures.len() - 1))
    }

    /// Uploads a mesh the program built ([`MeshData`]) with one material
    /// reading `textures` ([`Self::add_texture`]), drawn as `mode` says. The mesh is
    /// primitive 0 of the returned model; [`Self::rewrite_mesh`] replaces
    /// its geometry, of any size, every frame if need be. Vertex colours
    /// take effect on lit unskinned materials; a standard material ignores
    /// them.
    pub fn upload_mesh(
        &mut self,
        gpu: &Gpu,
        mesh: &MeshData,
        material: &ModelMaterial,
        textures: MeshTextures,
        mode: ModelMaterialMode,
    ) -> Result<ModelHandle, &'static str> {
        mesh.check()?;
        let (material, preset) = self.textured_material(material, textures);
        let material = &material;
        let (min, max) = position_bounds(&mesh.positions);
        let vertices = mesh.vertices();
        let model = GltfModel {
            primitives: vec![ModelPrimitive {
                name: "mesh".into(),
                node: 0,
                node_scale: Vec3::ONE,
                node_matrix: Mat4::IDENTITY,
                positions: mesh.positions.clone(),
                normals: vertices.iter().map(|v| v.normal).collect(),
                uvs: vertices.iter().map(|v| v.uv).collect(),
                indices: mesh.indices.clone(),
                material: Some(0),
                bounds_center: (min + max) * 0.5,
                creation_order: 0,
                skin: (!mesh.joints.is_empty()).then(|| PrimitiveSkin {
                    skin: 0,
                    joints: mesh.joints.clone(),
                    weights: mesh.weights.clone(),
                }),
            }],
            materials: vec![material.clone()],
            images: Vec::new(),
            attachment_points: Default::default(),
            skeleton: Default::default(),
        };
        let handle = self.upload_inner(gpu, &model, |_| mode, None, None, preset);
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
        let colors = mesh.colors();
        let p = &mut self.models[handle.0].primitives[0];
        if p.skin.is_none() {
            let mut buffer = create_buffer(gpu, "mesh colours", 256, usage);
            fit_buffer(gpu, &mut buffer, "mesh colours", usage, bytemuck::cast_slice(&colors));
            p.colors = Some(buffer);
        }
        let index_usage = wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST;
        let mut index = create_buffer(gpu, "mesh indices", 256, index_usage);
        fit_buffer(
            gpu,
            &mut index,
            "mesh indices",
            index_usage,
            bytemuck::cast_slice(&mesh.indices),
        );
        p.index = index;
        Ok(handle)
    }

    /// `material` reading `textures` as image slots, and those slots' views.
    fn textured_material(
        &self,
        material: &ModelMaterial,
        textures: MeshTextures,
    ) -> (ModelMaterial, HashMap<usize, wgpu::TextureView>) {
        let mut preset = HashMap::new();
        let mut slot = |texture: Option<ModelTexture>| {
            let view = self.textures.get(texture?.0)?.clone();
            let index = preset.len();
            preset.insert(index, view);
            Some(index)
        };
        let material = ModelMaterial {
            base_color_image: slot(textures.base),
            normal_image: slot(textures.normal),
            metallic_roughness_image: slot(textures.metallic_roughness),
            emissive_image: None,
            occlusion_image: None,
            ..material.clone()
        };
        (material, preset)
    }

    /// Adds a material to `model` reading `textures`, drawn as `mode` says,
    /// and returns its index for [`ModelDraw::material`]: many draws of one
    /// mesh can each wear their own (a team's kits on one body). Not SHAG's.
    pub fn add_material(
        &mut self,
        gpu: &Gpu,
        model: ModelHandle,
        material: &ModelMaterial,
        textures: MeshTextures,
        mode: ModelMaterialMode,
    ) -> Result<usize, &'static str> {
        if model.0 >= self.models.len() {
            return Err("no such model");
        }
        let (material, preset) = self.textured_material(material, textures);
        let carrier = GltfModel {
            primitives: Vec::new(),
            materials: vec![material],
            images: Vec::new(),
            attachment_points: Default::default(),
            skeleton: Default::default(),
        };
        let handle = self.upload_inner(gpu, &carrier, |_| mode, None, None, preset);
        let mut carrier = self.models.pop().expect("the carrier just uploaded");
        debug_assert_eq!(handle.0, self.models.len());
        let materials = &mut self.models[model.0].materials;
        materials.push(carrier.materials.swap_remove(0));
        Ok(materials.len() - 1)
    }

    /// Replaces the geometry of a mesh from [`Self::upload_mesh`]: any
    /// vertex and index count, its buffers growing as needed and kept. A
    /// skinned mesh's geometry is fixed: upload another instead.
    pub fn rewrite_mesh(&mut self, gpu: &Gpu, model: ModelHandle, mesh: &MeshData) -> Result<(), &'static str> {
        mesh.check()?;
        let p = self
            .models
            .get_mut(model.0)
            .and_then(|m| m.primitives.get_mut(0))
            .filter(|p| p.colors.is_some())
            .ok_or("not an unskinned mesh from upload_mesh")?;
        if !mesh.joints.is_empty() {
            return Err("a rewritten mesh takes no skin");
        }
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
        let mut changed = fit_buffer(
            gpu,
            &mut p.vertex,
            "model vertices",
            usage,
            bytemuck::cast_slice(&mesh.vertices()),
        );
        if let Some(colors) = &mut p.colors {
            changed |= fit_buffer(gpu, colors, "mesh colours", usage, bytemuck::cast_slice(&mesh.colors()));
        }
        let index_usage = wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST;
        changed |= fit_buffer(
            gpu,
            &mut p.index,
            "mesh indices",
            index_usage,
            bytemuck::cast_slice(&mesh.indices),
        );
        changed |= p.count != mesh.indices.len() as u32;
        p.count = mesh.indices.len() as u32;
        let (min, max) = position_bounds(&mesh.positions);
        p.bounds_center = (min + max) * 0.5;
        p.bounds_min = min;
        p.bounds_max = max;
        if changed {
            for group in self
                .opaque_groups
                .iter_mut()
                .flat_map(|groups| groups.slots.iter_mut().flatten())
            {
                if group.commands.iter().any(|cmd| cmd.model == model) {
                    group.bundle = None;
                    group.depth_bundle = None;
                    group.stable = 0;
                }
            }
        }
        Ok(())
    }

    /// Rewrites one primitive's vertices (an effect's geometry that moves
    /// each frame), keeping its count, and recentres its bounds, which
    /// order it among the transparent draws (`refreshBoundingInfo`).
    pub fn update_vertices(
        &mut self,
        gpu: &Gpu,
        model: ModelHandle,
        primitive: usize,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
    ) {
        self.update_vertices_with_lightmap(gpu, model, primitive, positions, normals, uvs, &[]);
    }

    /// Like `update_vertices`, retaining the second UV set for a baked mesh.
    #[allow(clippy::too_many_arguments)]
    pub fn update_vertices_with_lightmap(
        &mut self,
        gpu: &Gpu,
        model: ModelHandle,
        primitive: usize,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        lightmap_uvs: &[[f32; 2]],
    ) {
        let Some(p) = self
            .models
            .get_mut(model.0)
            .and_then(|m| m.primitives.get_mut(primitive))
        else {
            return;
        };
        // The trails stream every frame: one buffer reused for them all.
        let vertices = &mut self.vertex_scratch;
        vertices.clear();
        vertices.extend(positions.iter().enumerate().map(|(i, &position)| ModelVertex {
            position,
            normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
            uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            lightmap_uv: lightmap_uvs.get(i).copied().unwrap_or([-1.0, -1.0]),
        }));
        let bytes: &[u8] = bytemuck::cast_slice(vertices);
        if bytes.len() as u64 <= p.vertex.size() {
            gpu.queue.write_buffer(&p.vertex, 0, bytes);
        }
        let (min, max) = position_bounds(positions);
        p.bounds_center = (min + max) * 0.5;
        p.bounds_min = min;
        p.bounds_max = max;
    }

    /// The base colour, normal, metallic-roughness and emissive textures
    /// and the material's uniform.
    fn material_bind_group(&self, gpu: &Gpu, views: [&wgpu::TextureView; 8], buffer: &wgpu::Buffer) -> wgpu::BindGroup {
        let [
            view,
            normal,
            metallic_roughness,
            emissive,
            lightmap,
            skin_detail,
            other,
            groups,
        ] = views;
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model material"),
            layout: &self.material_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(normal),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(metallic_roughness),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(emissive),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(lightmap),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(skin_detail),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(other),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(groups),
                },
            ],
        })
    }

    fn pipeline(&mut self, gpu: &Gpu, key: PipelineKey) {
        if self.pipelines.contains_key(&key) {
            return;
        }
        let blend = match key.blend {
            BlendKind::Opaque => None,
            BlendKind::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
            // ALPHA_ADD: source times its alpha, plus what is there.
            BlendKind::Add => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            BlendKind::OneOne => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        };
        let outline = key.pass != PassKind::Color;
        // `fogPassKind`: additive blends fade into the fog.
        let fog_kind = match key.blend {
            BlendKind::Opaque | BlendKind::Alpha => 0.0,
            BlendKind::Add | BlendKind::OneOne => 1.0,
        };
        // Where the blend scales the source by its alpha, a clear texel adds
        // nothing. Pass only the overrides declared by the selected shader.
        let scaled = matches!(key.blend, BlendKind::Alpha | BlendKind::Add);
        let fog = ("FOG_KIND", fog_kind);
        let skip = ("SKIP_UNUSED_SHADING", f64::from(self.skip_unused_shading));
        let constants: &[(&str, f64)] = if key.standard {
            &[
                fog,
                skip,
                ("SKIP_CLEAR", f64::from(scaled && self.skip_unused_shading)),
                ("DIFFUSE_ALPHA", f64::from(key.diffuse_alpha)),
            ]
        } else {
            &[
                fog,
                skip,
                ("PLAIN_PBR", f64::from(key.plain_pbr)),
                ("SIMPLE_SURFACE", f64::from(key.simple_surface)),
            ]
        };
        let vertex_entry = match (outline, key.skinned, key.extended_skin) {
            (false, false, _) if key.instanced => "vs_instanced",
            (false, false, _) if key.colored => "vs_colored",
            (false, true, true) if key.rotation_centers => "vs_skinned_centers",
            (false, true, true) => "vs_skinned_extended",
            (true, true, true) => "vs_outline_skinned_extended",
            (false, false, _) => "vs_main",
            (false, true, false) => "vs_skinned",
            (true, false, _) => "vs_outline",
            (true, true, false) => "vs_outline_skinned",
        };
        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ModelVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 5 => Float32x2],
        };
        let skin_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![3 => Uint32x4, 4 => Float32x4],
        };
        let secondary_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![6 => Uint32x4, 7 => Float32x4],
        };
        let centers_layout = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![8 => Float32x3],
        };
        let color_layout = wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![9 => Float32x4],
        };
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: DRAW_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 6 => Float32x4, 7 => Float32x4],
        };
        let buffers = if key.instanced {
            [Some(mesh_layout), Some(instance_layout), None, None]
        } else if key.colored {
            [Some(mesh_layout), Some(color_layout), None, None]
        } else {
            [
                Some(mesh_layout),
                Some(skin_layout),
                Some(secondary_layout),
                Some(centers_layout),
            ]
        };
        let make = |depth: bool| {
            gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("model"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: if key.standard {
                        &self.standard_shader
                    } else {
                        &self.shader
                    },
                    entry_point: Some(vertex_entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &buffers[..if key.rotation_centers {
                        4
                    } else if key.extended_skin {
                        3
                    } else if key.skinned || key.colored || key.instanced {
                        2
                    } else {
                        1
                    }],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // glTF's counter-clockwise front, seen through Babylon's
                    // left-handed view without the loader's mirroring root,
                    // turns clockwise on screen.
                    front_face: if key.mirrored {
                        wgpu::FrontFace::Ccw
                    } else {
                        wgpu::FrontFace::Cw
                    },
                    cull_mode: match key.cull {
                        Cull::None => None,
                        Cull::Back => Some(wgpu::Face::Back),
                        Cull::Front => Some(wgpu::Face::Front),
                    },
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(match key.pass {
                        PassKind::Color => key.depth_write,
                        PassKind::Outline => false,
                        PassKind::OutlineDepth => true,
                    }),
                    depth_compare: Some(if key.depth_always {
                        wgpu::CompareFunction::Always
                    } else {
                        wgpu::CompareFunction::LessEqual
                    }),
                    stencil: wgpu::StencilState::default(),
                    // OutlineRenderer's zOffset 1 and zOffsetUnits 4, negated.
                    bias: if outline {
                        wgpu::DepthBiasState {
                            constant: -4,
                            slope_scale: -1.0,
                            clamp: 0.0,
                        }
                    } else if key.decal {
                        // Past the depth of an outline a few pixels wide.
                        wgpu::DepthBiasState {
                            constant: -16,
                            slope_scale: -6.0,
                            clamp: 0.0,
                        }
                    } else {
                        wgpu::DepthBiasState::default()
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: if key.standard {
                        &self.standard_shader
                    } else {
                        &self.shader
                    },
                    entry_point: Some(if depth {
                        "fs_depth"
                    } else if outline {
                        "fs_outline"
                    } else {
                        "fs_main"
                    }),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: if depth { &[] } else { constants },
                        ..Default::default()
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.color_format,
                        blend,
                        write_mask: if depth || key.pass == PassKind::OutlineDepth {
                            wgpu::ColorWrites::empty()
                        } else {
                            wgpu::ColorWrites::ALL
                        },
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make(false);
        if key.has_depth_pass() {
            self.depth_pipelines.insert(key, make(true));
        }
        self.pipelines.insert(key, pipeline);
    }

    /// Writes this frame's camera, lights, draws and joint palette (the
    /// joint matrices skinned draws index, each already in model space:
    /// joint global times inverse bind).
    /// Builds every pipeline the uploaded models can take (21.10's
    /// precompile at load), mirrored or not, outlined or not, so the first
    /// frame that shows a model does not stall on a pipeline. Returns how
    /// many pipelines exist.
    pub fn precompile(&mut self, gpu: &Gpu) -> usize {
        let mut keys = Vec::new();
        for model in &self.models {
            for primitive in &model.primitives {
                // Its own material, and any a draw may choose instead.
                let added = model.own_materials..model.materials.len();
                for material in std::iter::once(primitive.material).chain(added) {
                    let material = &model.materials[material];
                    let skinned = primitive.skin.is_some();
                    // StandardMaterial meshes (the procedural pickups) take no
                    // outline, and their shader has no outline entry points.
                    let outlines: &[bool] = if material.standard { &[false] } else { &[false, true] };
                    for mirrored in [false, true] {
                        for &outlined in outlines {
                            keys.extend(pipeline_keys(
                                material,
                                mirrored,
                                skinned,
                                primitive.secondary_skin.is_some(),
                                outlined,
                                primitive.rotation_centers.is_some(),
                                primitive.colors.is_some(),
                            ));
                        }
                    }
                }
            }
        }
        for key in keys {
            self.pipeline(gpu, key);
        }
        self.pipelines.len()
    }

    pub(super) fn identity(&self) -> u64 {
        self.identity
    }

    pub(super) fn gpu_serial(&self) -> u64 {
        self.gpu_serial
    }

    pub fn prepare(&mut self, gpu: &Gpu, view_proj: Mat4, eye: Vec3, draws: &[ModelDraw], joints: &[Mat4]) {
        self.prepare_inner(gpu, view_proj, eye, draws, joints, None);
    }

    /// The optional morph instances parallel the source draws, before
    /// sorting. Compute updates must have been submitted before this call.
    /// Regular draws can be mixed with morph draws in the same frame.
    pub fn prepare_with_morphs(
        &mut self,
        gpu: &Gpu,
        view_proj: Mat4,
        eye: Vec3,
        draws: &[ModelDraw],
        joints: &[Mat4],
        morphs: &[Option<&MorphInstance>],
    ) -> Result<(), &'static str> {
        if self.gpu_serial != gpu.serial()
            || morphs.len() != draws.len()
            || morphs.iter().zip(draws).any(|(m, d)| {
                m.is_some_and(|m| {
                    !m.ready
                        || m.serial != gpu.serial()
                        || m.renderer_id != self.identity
                        || m.model != d.model
                        || m.primitive != d.primitive
                })
            })
        {
            return Err("invalid morph draw instances");
        }
        self.prepare_inner(gpu, view_proj, eye, draws, joints, Some(morphs));
        Ok(())
    }

    fn prepare_inner(
        &mut self,
        gpu: &Gpu,
        view_proj: Mat4,
        eye: Vec3,
        draws: &[ModelDraw],
        joints: &[Mat4],
        morphs: Option<&[Option<&MorphInstance>]>,
    ) {
        let mut lights = [LightUniform::zeroed(); MAX_LIGHTS];
        for (slot, light) in lights.iter_mut().zip(&self.lights) {
            *slot = match *light {
                ModelLight::Hemispheric {
                    direction,
                    diffuse,
                    specular,
                    ground,
                    intensity,
                } => {
                    let d = direction.normalize_or_zero();
                    LightUniform {
                        kind: [1.0, 0.0, 0.0, 0.0],
                        direction: [d.x, d.y, d.z, 0.0],
                        diffuse: (diffuse * intensity).extend(1.0).into(),
                        ground: (ground * intensity).extend(1.0).into(),
                        specular: (specular * intensity).extend(1.0).into(),
                    }
                }
                ModelLight::Directional {
                    direction,
                    diffuse,
                    specular,
                    intensity,
                } => LightUniform {
                    kind: [2.0, 0.0, 0.0, 0.0],
                    direction: [direction.x, direction.y, direction.z, 1.0],
                    diffuse: (diffuse * intensity).extend(1.0).into(),
                    ground: [0.0; 4],
                    specular: (specular * intensity).extend(1.0).into(),
                },
            };
        }
        let globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            eye: [eye.x, eye.y, eye.z, if self.material_filtering { 1.0 } else { 0.0 }],
            image: [
                self.probe_intensity,
                self.probe_max_lod,
                if self.burley { 1.0 } else { 0.0 },
                self.material_inspection as u8 as f32,
            ],
            lights,
            fog: self.fog,
            dynamic: self.dynamic,
            probe_position: self
                .probe_box
                .map_or([0.0; 4], |[position, _, _]| position.extend(1.0).into()),
            probe_min: self.probe_box.map_or([0.0; 4], |[_, min, _]| min.extend(0.0).into()),
            probe_max: self.probe_box.map_or([0.0; 4], |[_, _, max]| max.extend(0.0).into()),
            shadow_view_proj: [[0.0; 4]; 4],
            shadow: [0.0; 4],
            screen: [
                self.target_share[0],
                self.target_share[1],
                f32::from(u8::from(self.mirror_view.is_some())),
                0.0,
            ],
            clip: [0.0; 4],
            environment: self.environment,
            irradiance: self.irradiance,
            shadow_soft: [0.0; 4],
            lightmap_blend: self.lightmap_blend,
            local_boxes: self
                .local_probes
                .each_ref()
                .map(|p| p.as_ref().map_or([[0.; 4]; 3], |entry| entry.1)),
        };
        // The shadow, when its light is a directional one.
        let shadow = self.shadow.and_then(|shadow| match self.lights.get(shadow.light) {
            Some(ModelLight::Directional { direction, .. }) if shadow.light < MAX_LIGHTS => {
                Some((shadow, shadow_view_projection(&shadow, *direction)))
            }
            _ => None,
        });
        let globals = match shadow {
            Some((shadow, light_view_proj)) => {
                let texel = 2.0 * shadow.radius / shadow.resolution as f32;
                Globals {
                    shadow_view_proj: light_view_proj.to_cols_array_2d(),
                    shadow: [
                        (shadow.light + 1) as f32,
                        1.0 / shadow.resolution as f32,
                        texel * 1.5,
                        shadow.softness.max(0.0),
                    ],
                    shadow_soft: [
                        shadow.light_angle.clamp(0.0, 0.5).tan(),
                        4.0 * shadow.radius.max(1e-3),
                        texel,
                        0.0,
                    ],
                    ..globals
                }
            }
            None => globals,
        };
        gpu.queue
            .write_buffer(&self.globals_buffer, 0, bytemuck::bytes_of(&globals));
        if let Some((_, light_view_proj)) = shadow {
            let light = Globals {
                view_proj: light_view_proj.to_cols_array_2d(),
                ..globals
            };
            gpu.queue
                .write_buffer(&self.shadow_globals, 0, bytemuck::bytes_of(&light));
        }
        self.globals = globals;

        // Opaque first, then blended back to front.
        self.frame.clear();
        self.second_prepared = false;
        self.second_visible.clear();
        self.second_blended.clear();
        self.frame_morphs.clear();
        self.blended_scratch.clear();
        let mut append = |source: usize, key| {
            self.frame.push((draws[source], key));
            if let Some(morphs) = morphs {
                self.frame_morphs.push(morphs[source].map(|m| FrameMorph {
                    vertex: m.vertex.clone(),
                    outline: m.outline.clone(),
                    bounds: m.bounds,
                }));
            }
        };
        let frustum = Frustum::from_view_projection(view_proj);
        for (source_index, draw) in draws.iter().enumerate() {
            let Some(model) = self.models.get(draw.model.0) else {
                continue;
            };
            let Some(primitive) = model.primitives.get(draw.primitive) else {
                continue;
            };
            let skinned = primitive.skin.is_some();
            if skinned && draw.skin.is_none() {
                continue;
            }
            let material = &model.materials[model.material_index(draw, primitive)];
            // A right-handed view turns every front face the other way.
            let mirrored = (draw.world.determinant() < 0.0) != self.right_handed;
            let outlined = draw.outline.is_some_and(|o| o.width > 0.0);
            let keys = pipeline_keys(
                material,
                mirrored,
                skinned,
                primitive.secondary_skin.is_some(),
                outlined,
                primitive.rotation_centers.is_some(),
                primitive.colors.is_some(),
            );
            if material.blend == BlendKind::Opaque {
                for key in keys {
                    append(source_index, key);
                }
            } else {
                let center = morphs
                    .and_then(|m| m[source_index])
                    .map_or(primitive.bounds_center, |m| (m.bounds.0 + m.bounds.1) * 0.5);
                let distance = draw.world.transform_point3(center).distance(eye);
                self.blended_scratch.extend(keys.map(|key| PendingBlend {
                    source: source_index,
                    key,
                    distance,
                    creation_order: primitive.creation_order,
                }));
            }
        }
        // Stable ties retain input order, including back/front culling pairs.
        self.blended_scratch.sort_by(|a, b| {
            b.distance
                .total_cmp(&a.distance)
                .then(a.creation_order.cmp(&b.creation_order))
        });
        for draw in &self.blended_scratch {
            append(draw.source, draw.key);
        }
        self.opaque_count = self.frame.len() - self.blended_scratch.len();
        self.continues_instance.clear();
        if self.instancing {
            self.continues_instance.resize(self.frame.len(), false);
            // Only world may differ: the first slot supplies every other
            // uniform, including the fragment stage's per-draw parameters.
            for i in 1..self.opaque_count {
                let (draw, key) = self.frame[i];
                let (prev, prev_key) = self.frame[i - 1];
                if key.pass == PassKind::Color
                    && !key.skinned
                    && !key.standard
                    && !key.colored
                    && draw.outline.is_none()
                    && (PipelineKey {
                        instanced: false,
                        ..prev_key
                    }) == key
                    && (ModelDraw {
                        world: draw.world,
                        ..prev
                    }) == draw
                    && !self.frame_morphs.get(i).is_some_and(Option::is_some)
                    && !self.frame_morphs.get(i - 1).is_some_and(Option::is_some)
                {
                    self.continues_instance[i] = true;
                    self.frame[i - 1].1.instanced = true;
                    self.frame[i].1.instanced = true;
                }
            }
        }
        self.frame_visible.clear();
        self.frame_lights.clear();
        let mut previous_pipeline = None;
        for i in 0..self.frame.len() {
            let (draw, key) = self.frame[i];
            if previous_pipeline != Some(key) {
                self.pipeline(gpu, key);
                previous_pipeline = Some(key);
            }
            let primitive = &self.models[draw.model.0].primitives[draw.primitive];
            let morph = self.frame_morphs.get(i).and_then(Option::as_ref);
            let bounds = morph.map_or((primitive.bounds_min, primitive.bounds_max), |m| m.bounds);
            // An arbitrary skeletal pose can move morphed vertices beyond
            // this bind-space interval. Do not incorrectly cull such draws.
            self.frame_visible.push(
                (morph.is_some() && primitive.skin.is_some())
                    || draw_visible(&frustum, &draw, bounds, primitive.skin.is_some()),
            );
            let moves = morph.is_some() || primitive.skin.is_some();
            self.frame_lights
                .push(reaching_lights(&self.globals.dynamic, &draw, bounds, moves));
        }
        // Instances share one slot's uniforms: give a run all of its lights.
        let mut start = 0;
        while start < self.continues_instance.len() {
            let run = self.continues_instance[start + 1..].iter().take_while(|&&c| c).count() + 1;
            let lights = &mut self.frame_lights[start..start + run];
            let shared = lights.iter().fold(0, |all, &l| all | l);
            lights.fill(shared);
            start += run;
        }
        let mut rebind = false;
        let mut usage = wgpu::BufferUsages::UNIFORM;
        if self.instancing {
            usage |= wgpu::BufferUsages::VERTEX;
        }
        if self.frame.len() > self.draw_capacity || !self.draw_buffer.usage().contains(usage) {
            self.draw_capacity = self.draw_capacity.max(self.frame.len().next_power_of_two());
            self.draw_buffer = create_buffer(gpu, "model draws", DRAW_STRIDE * self.draw_capacity as u64, usage);
            rebind = true;
        }
        if joints.len() > self.joint_capacity {
            self.joint_capacity = joints.len().next_power_of_two();
            self.joint_buffer = create_buffer(
                gpu,
                "model joints",
                64 * self.joint_capacity as u64,
                wgpu::BufferUsages::STORAGE,
            );
            rebind = true;
        }
        if rebind {
            self.invalidate_bundles();
            self.draw_bind_group = create_draw_bind_group(
                gpu,
                &self.draw_layout,
                &self.draw_buffer,
                &self.joint_buffer,
                &self.cloth,
            );
        }
        let mut bytes = std::mem::take(&mut self.upload_scratch);
        // Each live slot is overwritten below. Padding stays zero across frames.
        bytes.resize(DRAW_STRIDE as usize * self.frame.len(), 0);
        let size = std::mem::size_of::<DrawUniform>();
        for (i, (draw, _)) in self.frame.iter().enumerate() {
            let at = i * DRAW_STRIDE as usize;
            let uv = draw.texture_matrix.unwrap_or(TextureMatrix::IDENTITY);
            let outline = draw.outline.unwrap_or(Outline {
                color: Vec3::ZERO,
                width: 0.0,
            });
            let uniform = DrawUniform {
                world: draw.world.to_cols_array(),
                tint: draw.tint.map_or([0.0; 4], |t| t.extend(1.0).into()),
                outline: outline.color.extend(outline.width).into(),
                skin: [
                    draw.skin.unwrap_or(0),
                    self.frame_lights[i],
                    draw.cloth.map_or(0, |c| c.offsets + 1),
                    draw.cloth.map_or(0, |c| c.bindings),
                ],
                emissive: draw.emissive.map_or([0.0; 4], |e| e.extend(1.0).into()),
                uv_rows: [
                    uv.u_row[0] as f32,
                    uv.u_row[1] as f32,
                    uv.v_row[0] as f32,
                    uv.v_row[1] as f32,
                ],
                uv_origin: [
                    uv.origin[0] as f32,
                    uv.origin[1] as f32,
                    draw.texture_level.unwrap_or(1.0),
                    // The alpha override plus one; 0 keeps the material's.
                    draw.alpha.map_or(0.0, |a| a.clamp(0.0, 1.0) + 1.0),
                ],
                reflection: draw
                    .reflection
                    .map_or([0.0; 4], |r| r.color.extend(r.intensity.max(0.0)).into()),
                key_light: draw.key_light.map_or([0.0; 4], |k| {
                    k.direction.normalize_or_zero().extend(k.intensity.max(0.0)).into()
                }),
                ripple_shape: draw
                    .pole_ripple
                    .map_or([0.0; 4], |r| [r.radius, r.pole_z, r.strength.max(0.0), r.time]),
                ripple_tint: draw.pole_ripple.map_or([0.0; 4], |r| r.tint.extend(r.warp).into()),
                ripple_rings: draw
                    .pole_ripple
                    .map_or([0.0; 4], |r| [r.ring_frequency, r.ring_speed, 0.0, 0.0]),
                mirror: [
                    draw.mirror.max(0.0),
                    f32::from(u8::from(draw.outline_in_pixels)),
                    f32::from(u8::from(draw.local_reflections)),
                    f32::from(u8::from(draw.horizontal_mirror)),
                ],
            };
            bytes[at..at + size].copy_from_slice(bytemuck::bytes_of(&uniform));
        }
        if !bytes.is_empty() {
            gpu.queue.write_buffer(&self.draw_buffer, 0, &bytes);
        }
        self.upload_scratch = bytes;
        if !joints.is_empty() {
            // `Mat4` is 16 column-major `f32`s: the palette uploads as it is.
            gpu.queue
                .write_buffer(&self.joint_buffer, 0, bytemuck::cast_slice(joints));
        }
        if let Some(mut groups) = self.opaque_groups.take() {
            self.prepare_groups(gpu, &mut groups);
            self.opaque_groups = Some(groups);
        }
        if shadow.is_some() {
            self.render_shadow(gpu);
        }
    }

    /// Reuse recorded commands for stable groups of main opaque draws.
    /// Off by default. Enable before preparing a frame. Bundles clear the
    /// pass's bindings, so subsequent drawing must set its own state.
    pub fn set_opaque_bundles(&mut self, enabled: bool) {
        if enabled {
            self.opaque_groups.get_or_insert_default();
        } else {
            self.opaque_groups = None;
        }
    }

    fn invalidate_bundles(&mut self) {
        if let Some(groups) = &mut self.opaque_groups {
            groups.slots.clear();
        }
    }

    /// Main opaque indexed calls currently recorded in reusable bundles.
    #[must_use]
    pub fn bundled_draw_count(&self) -> usize {
        self.opaque_groups
            .iter()
            .flat_map(|g| &g.slots)
            .map(|slot| &slot[0])
            .filter(|g| g.bundle.is_some())
            .map(|g| g.commands.len())
            .sum()
    }

    fn prepare_groups(&self, gpu: &Gpu, groups: &mut OpaqueGroups) {
        groups
            .slots
            .resize_with(self.opaque_count.div_ceil(BUNDLE_SLOTS), Default::default);
        let mut runs = self.main_runs(true).peekable();
        let commands = &mut groups.scratch;
        let mut budget = NEW_GROUPS_PER_FRAME;
        for (slot, recent) in groups.slots.iter_mut().enumerate() {
            while let Some(run) = runs.next_if(|r| r.start / BUNDLE_SLOTS == slot) {
                let i = run.start;
                let (d, pipeline) = &self.frame[i];
                let model = &self.models[d.model.0];
                let primitive = &model.primitives[d.primitive];
                // Skin palettes and vertex contents update in place. Buffer
                // replacements and index count changes invalidate the group.
                let outline = pipeline.pass != PassKind::Color && primitive.outline_vertex.is_some();
                let morph = self
                    .frame_morphs
                    .get(i)
                    .and_then(Option::as_ref)
                    .map(|m| m.stream(outline).clone());
                commands.push(Command {
                    run,
                    pipeline: *pipeline,
                    model: d.model,
                    primitive: d.primitive,
                    material: model.material_index(d, primitive),
                    morph,
                });
            }
            // Compare the entire sequence, including absolute uniform offsets.
            // On a miss recycle the least recent command allocation.
            let hit = recent.iter().position(|g| g.commands == *commands);
            let index = hit.unwrap_or(recent.len() - 1);
            recent[..=index].rotate_right(1);
            let group = &mut recent[0];
            if hit.is_none() {
                std::mem::swap(commands, &mut group.commands);
                group.bundle = None;
                group.depth_bundle = None;
                group.stable = 0;
            }
            commands.clear();
            if group.commands.len() < 4 || group.bundle.is_some() {
                continue;
            }
            group.stable = group.stable.saturating_add(1);
            if group.stable < 3 || budget == 0 {
                continue;
            }
            budget -= 1;
            group.bundle = Some(self.record_bundle(gpu, &group.commands, false));
            if group.commands.iter().any(|cmd| cmd.pipeline.has_depth_pass()) {
                group.depth_bundle = Some(self.record_bundle(gpu, &group.commands, true));
            }
        }
    }

    fn record_bundle(&self, gpu: &Gpu, commands: &[Command], depth: bool) -> wgpu::RenderBundle {
        let mut encoder = gpu
            .device
            .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: Some(if depth { "opaque depth" } else { "opaque models" }),
                color_formats: &[Some(self.color_format)],
                depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                    format: DEPTH_FORMAT,
                    depth_read_only: false,
                    stencil_read_only: true,
                }),
                sample_count: 1,
                multiview: None,
            });
        encoder.set_bind_group(0, &self.globals_bind_group, &[]);
        let mut bound = Bound {
            depth,
            ..Bound::default()
        };
        for cmd in commands {
            if !depth || cmd.pipeline.has_depth_pass() {
                self.record(Encoder::Bundle(&mut encoder), &mut bound, cmd.run.clone());
            }
        }
        encoder.finish(&Default::default())
    }

    /// Records this frame's opaque draws.
    pub fn draw_opaque(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(groups) = self.opaque_groups.as_ref().filter(|g| !g.slots.is_empty()) else {
            return self.draw_range(pass, true);
        };
        self.draw_groups(pass, &groups.slots, false);
    }

    // Both passes use the same visible runs. Changes invalidate the two
    // bundles together, and dynamic groups keep the original draw order.
    fn draw_groups(&self, pass: &mut wgpu::RenderPass<'_>, groups: &[[Group; 3]], depth: bool) {
        let mut bound = None;
        for batch in groups.chunk_by(|a, b| a[0].bundle.is_some() == b[0].bundle.is_some()) {
            if batch[0][0].bundle.is_some() {
                pass.execute_bundles(batch.iter().filter_map(|[group, ..]| {
                    if depth {
                        group.depth_bundle.as_ref()
                    } else {
                        group.bundle.as_ref()
                    }
                }));
                bound = None;
            } else {
                for cmd in batch.iter().flat_map(|[group, ..]| &group.commands) {
                    if depth && !cmd.pipeline.has_depth_pass() {
                        continue;
                    }
                    let state = bound.get_or_insert_with(|| {
                        pass.set_bind_group(0, &self.globals_bind_group, &[]);
                        Bound {
                            depth,
                            ..Bound::default()
                        }
                    });
                    self.record(Encoder::Pass(pass), state, cmd.run.clone());
                }
            }
        }
    }

    /// Records the depth of this frame's opaque unskinned draws, so that
    /// `draw_opaque`, called next in the same pass, shades only what stays
    /// visible. Worth it where shading costs more than the triangles.
    pub fn draw_opaque_depth(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(groups) = self.opaque_groups.as_ref().filter(|g| !g.slots.is_empty()) {
            return self.draw_groups(pass, &groups.slots, true);
        }
        pass.set_bind_group(0, &self.globals_bind_group, &[]);
        let mut bound = Bound {
            depth: true,
            ..Bound::default()
        };
        for run in self.main_runs(true) {
            if self.frame[run.start].1.has_depth_pass() {
                self.record(Encoder::Pass(pass), &mut bound, run);
            }
        }
    }

    /// Records this frame's blended draws.
    pub fn draw_blended(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_range(pass, false);
    }

    /// Like [`Self::draw_blended`], but allow the main view to omit hidden
    /// triangles without splitting a primitive into separately sorted draws.
    /// For each visible draw, append the retained index ranges in source
    /// order to the empty scratch vector. The second argument is the full
    /// index count. No ranges skips the draw. Other views are unaffected.
    pub fn draw_blended_ranges(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mut select: impl FnMut(&ModelDraw, u32, &mut Vec<std::ops::Range<u32>>),
    ) {
        pass.set_bind_group(0, &self.globals_bind_group, &[]);
        let mut bound = Bound::default();
        let mut ranges = Vec::new();
        for run in self.main_runs(false) {
            let draw = &self.frame[run.start].0;
            let count = self.models[draw.model.0].primitives[draw.primitive].count;
            ranges.clear();
            select(draw, count, &mut ranges);
            if !ranges.is_empty() {
                self.record_ranges(Encoder::Pass(pass), &mut bound, run, Some(&ranges));
            }
        }
    }

    /// Enable adjacent opaque lit mesh instancing from the next prepare.
    /// Off by default. Visibility, per-view filters and draw order are preserved.
    pub fn set_opaque_instancing(&mut self, enabled: bool) {
        self.instancing = enabled;
    }

    /// Main-view opaque draw calls after visibility and instancing, excluding shadows.
    #[must_use]
    pub fn opaque_draw_count(&self) -> usize {
        self.main_runs(true).count()
    }

    /// Sets the second view [`Self::draw_opaque_view`] draws from: this
    /// frame's lights and fog seen through `view_proj` from `eye`, and the
    /// draws inside its frustum (as the main view culls its own). Call
    /// after [`Self::prepare`].
    pub fn set_second_view(&mut self, gpu: &Gpu, view_proj: Mat4, eye: Vec3) {
        self.prepare_second_view(gpu, view_proj, eye, None);
    }

    fn prepare_second_view(&mut self, gpu: &Gpu, view_proj: Mat4, eye: Vec3, mirror: Option<MirrorPlane>) {
        let frustum = Frustum::from_view_projection(view_proj);
        self.second_visible.clear();
        self.second_blended.clear();
        self.second_prepared = true;
        for (i, (draw, key)) in self.frame.iter().enumerate() {
            if key.pass != PassKind::Color {
                continue;
            }
            let primitive = &self.models[draw.model.0].primitives[draw.primitive];
            let morph = self.frame_morphs.get(i).and_then(Option::as_ref);
            let bounds = morph.map_or((primitive.bounds_min, primitive.bounds_max), |m| m.bounds);
            if (morph.is_some() && primitive.skin.is_some())
                || draw_visible(&frustum, draw, bounds, primitive.skin.is_some())
            {
                if i < self.opaque_count {
                    self.second_visible.push(i);
                } else {
                    let center = morph.map_or(primitive.bounds_center, |_| (bounds.0 + bounds.1) * 0.5);
                    self.second_blended.push(PendingBlend {
                        source: i,
                        key: *key,
                        distance: draw.world.transform_point3(center).distance(eye),
                        creation_order: primitive.creation_order,
                    });
                }
            }
        }
        self.second_blended.sort_by(|a, b| {
            b.distance
                .total_cmp(&a.distance)
                .then(a.creation_order.cmp(&b.creation_order))
        });
        let mut globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            eye: [eye.x, eye.y, eye.z, self.globals.eye[3]],
            ..self.globals
        };
        if let Some(plane) = mirror {
            globals.screen[2] = 0.0;
            globals.clip = plane.normal.extend(plane.offset).to_array();
        }
        gpu.queue
            .write_buffer(&self.view_buffer, 0, bytemuck::bytes_of(&globals));
    }

    /// Draws for a right-handed view (glTF's and glam's own convention,
    /// where a front face winds counter-clockwise on screen) instead of
    /// Babylon's left-handed one; from the next [`Self::prepare`]. Not
    /// SHAG's; off by default.
    pub fn set_right_handed(&mut self, on: bool) {
        self.right_handed = on;
    }

    /// The size of the target the frame draws into, for outlines in pixels
    /// ([`ModelDraw::outline_in_pixels`]) and the mirror view. Not SHAG's;
    /// until set, neither applies.
    pub fn set_target_size(&mut self, size: [u32; 2]) {
        self.target_share = size.map(|n| if n == 0 { 0.0 } else { 1.0 / n as f32 });
    }

    /// Binds a planar mirror's view (drawn with [`Self::set_mirror_view`]
    /// and [`Self::draw_opaque_view`] into a texture of this renderer's
    /// format) for draws with a [`ModelDraw::mirror`] strength to show; `None`
    /// unbinds it. Takes effect from the next [`Self::prepare`], with
    /// [`Self::set_target_size`] set. Not SHAG's: an opt-in for an ice sheet.
    pub fn set_mirror_texture(&mut self, gpu: &Gpu, view: Option<&wgpu::TextureView>) {
        if self.mirror_view.as_ref() == view {
            return;
        }
        self.mirror_view = view.cloned();
        self.rebind_globals(gpu);
    }

    /// Sets the second view to a planar mirror's: this frame's camera
    /// `view_proj` reflected in the horizontal plane at `height`
    /// ([`mirror_view_projection`]), from the reflected `eye`, dropping what
    /// lies below the plane. Call after [`Self::prepare`], then record with
    /// [`Self::draw_opaque_view`].
    pub fn set_mirror_view(&mut self, gpu: &Gpu, view_proj: Mat4, eye: Vec3, height: f32) {
        self.set_mirror_plane_view(gpu, view_proj, eye, MirrorPlane::horizontal(height));
    }

    /// Sets the second view for a mirror of any orientation. Point the plane
    /// normal into the room. Geometry behind the plane is clipped, and the
    /// reflected view does not sample itself. Call after [`Self::prepare`]
    /// and record with [`Self::draw_opaque_view`].
    pub fn set_mirror_plane_view(&mut self, gpu: &Gpu, view_proj: Mat4, eye: Vec3, plane: MirrorPlane) {
        self.prepare_second_view(
            gpu,
            plane.view_projection(view_proj),
            plane.reflect_point(eye),
            Some(plane),
        );
    }

    /// Record selected transparent colour draws after the second view's
    /// opaque pass. Depth order and visibility use the second camera.
    pub fn draw_blended_view(&self, pass: &mut wgpu::RenderPass<'_>, keep: &dyn Fn(&ModelDraw) -> bool) {
        pass.set_bind_group(0, &self.view_bind_group, &[]);
        let mut bound = Bound::default();
        for item in &self.second_blended {
            let i = item.source;
            if keep(&self.frame[i].0) {
                self.record(Encoder::Pass(pass), &mut bound, i..i + 1);
            }
        }
    }

    /// Records the opaque draws `keep` accepts through the second view,
    /// without outlines, into a pass of this renderer's colour and depth
    /// formats. `view_proj` must not mirror: front faces stay front.
    pub fn draw_opaque_view(&self, pass: &mut wgpu::RenderPass<'_>, keep: &dyn Fn(&ModelDraw) -> bool) {
        pass.set_bind_group(0, &self.view_bind_group, &[]);
        let mut bound = Bound::default();
        // An empty prepared frustum must not fall back to drawing everything.
        let fallback = if self.second_prepared { 0 } else { self.opaque_count };
        let visible = self
            .second_visible
            .iter()
            .copied()
            .chain((0..fallback).filter(|&i| self.frame[i].1.pass == PassKind::Color))
            .filter(|&i| keep(&self.frame[i].0));
        for run in instance_runs(visible, &self.continues_instance) {
            self.record(Encoder::Pass(pass), &mut bound, run);
        }
    }

    /// Records one draw, setting only what differs from the one before (an
    /// outlined primitive's three passes share its buffers and material).
    fn record<'a>(&'a self, target: Encoder<'_, 'a, '_>, bound: &mut Bound, run: std::ops::Range<usize>) {
        self.record_ranges(target, bound, run, None);
    }

    fn record_ranges<'a>(
        &'a self,
        mut target: Encoder<'_, 'a, '_>,
        bound: &mut Bound,
        run: std::ops::Range<usize>,
        ranges: Option<&[std::ops::Range<u32>]>,
    ) {
        // RenderPass and RenderBundleEncoder have different resource lifetimes.
        macro_rules! emit {
            ($method:ident($($arg:expr),*)) => {
                match &mut target {
                    Encoder::Pass(pass) => pass.$method($($arg),*),
                    Encoder::Bundle(bundle) => bundle.$method($($arg),*),
                }
            };
        }
        let i = run.start;
        let (draw, key) = &self.frame[i];
        let model = &self.models[draw.model.0];
        let primitive = &model.primitives[draw.primitive];
        let index = model.material_index(draw, primitive);
        // Keep the frame slots and blend ordering, including in the mirror.
        // Only skip before changing pass state, and never skip a depth writer.
        if draw.alpha.is_some_and(|a| a <= 0.) && model.materials[index].skip_faded {
            return;
        }
        if bound.pipeline != Some(*key) {
            emit!(set_pipeline(if bound.depth {
                &self.depth_pipelines[key]
            } else {
                &self.pipelines[key]
            }));
            bound.pipeline = Some(*key);
            if key.instanced {
                emit!(set_vertex_buffer(1, self.draw_buffer.slice(..)));
            }
        }
        emit!(set_bind_group(
            1,
            &self.draw_bind_group,
            &[(i as u64 * DRAW_STRIDE) as u32]
        ));
        let material = (draw.model.0, index);
        if bound.material != Some(material) {
            emit!(set_bind_group(2, &model.materials[index].bind_group, &[]));
            bound.material = Some(material);
        }
        let outline = key.pass != PassKind::Color && primitive.outline_vertex.is_some();
        let morph = self.frame_morphs.get(i).and_then(Option::as_ref);
        let buffers = (draw.model.0, draw.primitive, outline, morph.map(|_| i));
        if bound.buffers != Some(buffers) {
            let vertex = if let Some(morph) = morph {
                morph.stream(outline)
            } else {
                match (&primitive.outline_vertex, outline) {
                    (Some(smoothed), true) => smoothed,
                    _ => &primitive.vertex,
                }
            };
            emit!(set_vertex_buffer(0, vertex.slice(..)));
            if let Some(skin) = &primitive.skin {
                emit!(set_vertex_buffer(1, skin.slice(..)));
            }
            if let Some(skin) = &primitive.secondary_skin {
                emit!(set_vertex_buffer(2, skin.slice(..)));
            }
            if let Some(centers) = &primitive.rotation_centers {
                emit!(set_vertex_buffer(3, centers.slice(..)));
            }
            if let Some(colors) = &primitive.colors {
                emit!(set_vertex_buffer(1, colors.slice(..)));
            }
            emit!(set_index_buffer(primitive.index.slice(..), wgpu::IndexFormat::Uint32));
            bound.buffers = Some(buffers);
        }
        let instances = if key.instanced {
            run.start as u32..run.end as u32
        } else {
            0..1
        };
        if let Some(ranges) = ranges {
            for range in ranges {
                emit!(draw_indexed(range.clone(), 0, instances.clone()));
            }
        } else {
            emit!(draw_indexed(0..primitive.count, 0, instances));
        }
    }

    fn main_runs(&self, opaque: bool) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let slots = if opaque {
            0..self.opaque_count
        } else {
            self.opaque_count..self.frame.len()
        };
        let visible = slots.filter(|&i| self.frame_visible[i]);
        instance_runs(visible, &self.continues_instance)
    }

    fn draw_range(&self, pass: &mut wgpu::RenderPass<'_>, opaque: bool) {
        pass.set_bind_group(0, &self.globals_bind_group, &[]);
        let mut bound = Bound::default();
        for run in self.main_runs(opaque) {
            self.record(Encoder::Pass(pass), &mut bound, run);
        }
    }

    /// How many primitives a model has, by handle.
    #[must_use]
    pub fn primitive_count(&self, model: ModelHandle) -> usize {
        self.models.get(model.0).map_or(0, |m| m.primitives.len())
    }
}

// A culled or filtered slot breaks a run even if its neighbors match.
// The instance index addresses the original 256-byte uniform slots.
fn instance_runs(indices: impl Iterator<Item = usize>, joins: &[bool]) -> impl Iterator<Item = std::ops::Range<usize>> {
    let mut visible = indices.peekable();
    std::iter::from_fn(move || {
        let start = visible.next()?;
        let mut end = start + 1;
        while joins.get(end) == Some(&true) && visible.peek() == Some(&end) {
            visible.next();
            end += 1;
        }
        Some(start..end)
    })
}

/// A rigged primitive's joints and weights as a vertex stream.
fn skin_vertices(p: &ModelPrimitive) -> Option<Vec<SkinVertex>> {
    let skin = p.skin.as_ref()?;
    Some(
        (0..p.positions.len())
            .map(|i| SkinVertex {
                joints: skin.joints.get(i).copied().unwrap_or([0; 4]),
                weights: skin.weights.get(i).copied().unwrap_or([0.0; 4]),
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {

    /// Two triangles that share an edge with split normals, rigged.
    #[test]
    fn outline_normals_are_worked_out_only_when_asked() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let model = GltfModel {
            primitives: vec![ModelPrimitive {
                name: "split".into(),
                node: 0,
                node_scale: Vec3::ONE,
                node_matrix: Mat4::IDENTITY,
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 0., 0.], [0., 1., 0.]],
                normals: vec![[1., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 1., 0.]],
                uvs: vec![[0.; 2]; 4],
                indices: vec![0, 1, 3, 2, 3, 1],
                material: None,
                bounds_center: Vec3::ZERO,
                creation_order: 0,
                skin: Some(crate::loader::model::gltf_model::PrimitiveSkin {
                    skin: 0,
                    joints: vec![[0; 4]; 4],
                    weights: vec![[1., 0., 0., 0.]; 4],
                }),
            }],
            materials: Vec::new(),
            images: Vec::new(),
            attachment_points: Default::default(),
            skeleton: Default::default(),
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let mut outlined = |on| {
            renderer.set_outline_normals(on);
            let ModelHandle(i) = renderer.upload(&gpu, &model, |_| ModelMaterialMode::Lit);
            renderer.models[i].primitives[0].outline_vertex.is_some()
        };
        assert!(outlined(true));
        assert!(!outlined(false));
    }

    #[test]
    fn cloth_turns_pack_exactly_and_zero_means_none() {
        // As `cloth_turn` in model.wgsl reads it.
        let decode = |w: f32| {
            let code = w as u32;
            if code == 0 {
                return [0.; 3];
            }
            [0, 8, 16].map(|shift| (((code >> shift) & 255) as f32 - 128.) / 127.)
        };
        let turn = [0.25, -0.5, 1.];
        let w = encode_cloth_turn(turn);
        assert_eq!(w, w.round(), "an exact integer");
        assert!(w < 16_777_216., "within f32's exact integers");
        for (got, want) in decode(w).iter().zip(turn) {
            assert!((got - want).abs() < 0.5 / 127. + 1e-6);
        }
        assert_eq!(decode(0.), [0.; 3]);
        assert_eq!(decode(encode_cloth_turn([0.; 3])), [0.; 3]);
    }
    use super::*;

    #[test]
    fn lights_reach_the_boxes_their_range_touches() {
        let lights = [
            DynamicLight::pooled(Vec3::X * 3.0, Vec3::ONE, 1.0, 2.5),
            DynamicLight::pooled(Vec3::X * 30.0, Vec3::ONE, 1.0, 2.5),
            // Past a corner: nearer than its range on each axis, not in all.
            DynamicLight::pooled(Vec3::new(2.5, 2.5, 0.0), Vec3::ONE, 1.0, 2.0),
        ];
        let block = DynamicLightBlock::pack(&lights);
        let bounds = (Vec3::splat(-1.0), Vec3::ONE);
        let draw = ModelDraw::new(ModelHandle(0), 0, Mat4::IDENTITY);
        assert_eq!(reaching_lights(&block, &draw, bounds, false), 0b001);
        assert_eq!(reaching_lights(&block, &draw, bounds, true), 0b111);
        let moved = ModelDraw::new(ModelHandle(0), 0, Mat4::from_translation(Vec3::X * 28.0));
        assert_eq!(reaching_lights(&block, &moved, bounds, false), 0b010);
        let full = DynamicLightBlock::pack(&[lights[0]; 16]);
        assert_eq!(reaching_lights(&full, &draw, bounds, true), 0xffff);
        assert_eq!(reaching_lights(&DynamicLightBlock::default(), &draw, bounds, true), 0);
    }
    use crate::rendering::camera::Camera;

    #[test]
    fn instance_runs_preserve_gaps_and_draw_boundaries() {
        let joins = [false, true, true, true, false, true];
        let ranges = instance_runs([0, 2, 3, 4, 5].into_iter(), &joins).collect::<Vec<_>>();
        assert_eq!(ranges, [0..1, 2..4, 4..6]);
        assert_eq!(instance_runs(0..6, &[]).count(), 6);
    }

    #[test]
    fn compact_preparation_preserves_passes_and_stable_blend_ties() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -0.5, 0.5, [1.; 4]);
        let mut upload = |mode| {
            renderer
                .upload_mesh(&gpu, &mesh, &ModelMaterial::default(), MeshTextures::default(), mode)
                .unwrap()
        };
        let glass = upload(ModelMaterialMode::Glass(0.5));
        let solid = upload(ModelMaterialMode::Lit);
        let later = upload(ModelMaterialMode::Glass(0.5));
        renderer.models[later.0].primitives[0].creation_order = 10;
        renderer.models[glass.0].primitives[0].creation_order = 0;
        for mat in &mut renderer.models[glass.0].materials {
            mat.separate_culling = true;
        }
        let mut a = ModelDraw::new(glass, 0, Mat4::IDENTITY);
        a.tint = Some(Vec3::X);
        let mut b = a;
        b.tint = Some(Vec3::Y);
        let mut outlined = ModelDraw::new(solid, 0, Mat4::IDENTITY);
        outlined.outline = Some(Outline {
            color: Vec3::ONE,
            width: 0.01,
        });
        let near = ModelDraw::new(later, 0, Mat4::IDENTITY);
        let far = ModelDraw::new(later, 0, Mat4::from_translation(Vec3::Z * 0.25));
        let draws = [near, a, outlined, far, b];
        renderer
            .prepare_with_morphs(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[], &[None; 5])
            .unwrap();
        assert_eq!(renderer.frame_morphs.len(), 9);
        assert_eq!(renderer.main_runs(true).collect::<Vec<_>>(), [0..1, 1..2, 2..3]);
        assert_eq!(renderer.main_runs(false).count(), 6);
        let sorted: Vec<_> = renderer.frame.iter().map(|(draw, _)| *draw).collect();
        assert_eq!(sorted, [outlined, outlined, outlined, far, a, a, b, b, near]);
        for i in [4, 6] {
            assert_eq!(renderer.frame[i].1.cull, Cull::Front);
            assert_eq!(renderer.frame[i + 1].1.cull, Cull::Back);
        }
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &[near], &[]);
        assert!(renderer.frame_morphs.is_empty());
        assert_eq!(renderer.main_runs(true).count(), 0);
        assert_eq!(renderer.main_runs(false).next(), Some(0..1));
        assert_eq!(renderer.upload_scratch.len(), DRAW_STRIDE as usize);
        assert!(std::mem::size_of::<PendingBlend>() < std::mem::size_of::<ModelDraw>());
    }

    #[test]
    fn opaque_instances_preserve_transforms_overrides_and_second_view_filters() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -0.18, 0.18, [1.; 4]);
        let mat = ModelMaterial {
            double_sided: true,
            emissive: [0.8; 3],
            ..Default::default()
        };
        let handle = renderer
            .upload_mesh(&gpu, &mesh, &mat, MeshTextures::default(), ModelMaterialMode::Lit)
            .unwrap();
        // Match a loaded glTF primitive with no separate colour stream.
        renderer.models[handle.0].primitives[0].colors = None;
        let mut draws =
            [-0.8, -0.4, 0., 0.4, 0.8].map(|x| ModelDraw::new(handle, 0, Mat4::from_translation(Vec3::X * x)));
        draws[0].emissive = Some(Vec3::X);
        let render = |renderer: &mut ModelRenderer| {
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[]);
            renderer.set_second_view(&gpu, Mat4::IDENTITY, Vec3::ZERO);
            let main = render_to_rgba(&gpu, 50, 2, wgpu::Color::BLACK, |pass| renderer.draw_opaque(pass));
            let second = render_to_rgba(&gpu, 50, 2, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque_view(pass, &|d| d.world.w_axis.x != 0.);
            });
            (main, second)
        };
        let original = render(&mut renderer);
        assert_eq!(renderer.opaque_draw_count(), 5);
        assert_ne!(original.0[25 * 4], 0);
        assert_eq!(original.1[25 * 4], 0);
        renderer.set_opaque_instancing(true);
        assert_eq!(render(&mut renderer), original);
        assert_eq!(renderer.opaque_draw_count(), 2);
        renderer.set_second_view(&gpu, Mat4::from_translation(Vec3::X * 5.), Vec3::ZERO);
        assert!(renderer.second_visible.is_empty());
        render_to_rgba(&gpu, 50, 2, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque_view(pass, &|_| panic!("empty frustum reached the filter"));
        });
        renderer.set_second_view(&gpu, Mat4::IDENTITY, Vec3::ZERO);
        assert_eq!(renderer.second_visible, [0, 1, 2, 3, 4]);
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws[..1], &[]);
        assert!(renderer.second_visible.is_empty() && !renderer.second_prepared);
        renderer.set_opaque_instancing(false);
        assert_eq!(render(&mut renderer), original);
        assert_eq!(renderer.opaque_draw_count(), 5);
    }

    #[test]
    fn alternating_slots_reuse_bundles_until_the_mesh_changes() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else { return };
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 0.0, [1.; 4]);
        let model = renderer
            .upload_mesh(
                &gpu,
                &mesh,
                &ModelMaterial::default(),
                MeshTextures::default(),
                ModelMaterialMode::LitTwoSided,
            )
            .unwrap();
        let mut draws = [ModelDraw::new(model, 0, Mat4::IDENTITY); 5];
        draws[0].world = Mat4::from_translation(Vec3::X * 100.);
        for d in &mut draws[1..] {
            d.emissive = Some(Vec3::X);
        }
        let render = |renderer: &mut ModelRenderer, start| {
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::Z, &draws[start..], &[]);
            render_to_rgba(&gpu, 8, 2, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque_depth(pass);
                renderer.draw_opaque(pass);
            })
        };
        let before = render(&mut renderer, 0);
        renderer.set_opaque_bundles(true);
        for i in 0..8 {
            assert_eq!(render(&mut renderer, i % 2), before);
            assert_eq!(renderer.bundled_draw_count(), if i < 4 { 0 } else { 4 });
        }
        renderer.rewrite_mesh(&gpu, model, &mesh).unwrap();
        assert_eq!(renderer.bundled_draw_count(), 4);
        quad(&mut mesh, 0., 1., [1.; 4]);
        renderer.rewrite_mesh(&gpu, model, &mesh).unwrap();
        assert_eq!(renderer.bundled_draw_count(), 0);
        let after = render(&mut renderer, 0);
        assert_ne!(before, after);
        assert_eq!(renderer.bundled_draw_count(), 0);
        assert_eq!(render(&mut renderer, 1), after);
        assert_eq!(renderer.bundled_draw_count(), 0);
    }

    #[test]
    fn opaque_groups_keep_independent_histories_and_limit_recording() {
        use crate::rendering::offscreen::OFFSCREEN_FORMAT;
        let Ok(gpu) = Gpu::headless() else { return };
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -0.5, 0.5, [1.; 4]);
        let model = renderer
            .upload_mesh(
                &gpu,
                &mesh,
                &ModelMaterial::default(),
                MeshTextures::default(),
                ModelMaterialMode::LitTwoSided,
            )
            .unwrap();
        renderer.set_opaque_bundles(true);
        let stable = BUNDLE_SLOTS * (NEW_GROUPS_PER_FRAME + 1);
        let mut draws = vec![ModelDraw::new(model, 0, Mat4::IDENTITY); stable + 8];
        for i in 0..12 {
            // Same total count, different hidden slot within the tail.
            draws[stable + (i + 2) % 3].world = Mat4::IDENTITY;
            draws[stable + i % 3].world = Mat4::from_translation(Vec3::X * 100.);
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::Z, &draws, &[]);
            let expected = match i {
                0 | 1 => 0,
                2 => NEW_GROUPS_PER_FRAME * BUNDLE_SLOTS,
                3..=5 => stable,
                _ => stable + 7,
            };
            assert_eq!(renderer.bundled_draw_count(), expected);
        }
    }

    #[test]
    fn opaque_bundles_refresh_bindings_visibility_and_uniforms() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else { return };
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -0.15, 0.15, [1.; 4]);
        let mat = ModelMaterial {
            double_sided: true,
            emissive: [0.8; 3],
            ..Default::default()
        };
        let handle = renderer
            .upload_mesh(&gpu, &mesh, &mat, MeshTextures::default(), ModelMaterialMode::Lit)
            .unwrap();
        renderer.models[handle.0].primitives[0].colors = None;
        let mut draws: Vec<_> = (0..BUNDLE_SLOTS + 4)
            .map(|i| {
                let x = [-0.8, -0.4, 0., 0.4, 0.8][i % 5];
                ModelDraw::new(handle, 0, Mat4::from_translation(Vec3::X * x))
            })
            .collect();
        let render = |renderer: &mut ModelRenderer, draws: &[ModelDraw]| {
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, draws, &[]);
            render_to_rgba(&gpu, 50, 2, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque_depth(pass);
                renderer.draw_opaque(pass);
            })
        };
        let original = render(&mut renderer, &draws);
        renderer.set_opaque_bundles(true);
        for _ in 0..3 {
            assert_eq!(render(&mut renderer, &draws), original);
        }
        assert_eq!(renderer.bundled_draw_count(), draws.len());
        assert!(
            renderer
                .opaque_groups
                .as_ref()
                .unwrap()
                .slots
                .iter()
                .all(|g| g[0].depth_bundle.is_some())
        );
        // Uniform updates do not need new commands.
        draws.last_mut().unwrap().emissive = Some(Vec3::X);
        let changed = render(&mut renderer, &draws);
        assert_ne!(original, changed);
        assert_eq!(renderer.bundled_draw_count(), draws.len());
        // Only the tail falls back inline after a visibility change.
        draws.last_mut().unwrap().world = Mat4::from_translation(Vec3::X * 100.);
        assert_eq!(render(&mut renderer, &draws), original);
        assert_eq!(renderer.bundled_draw_count(), BUNDLE_SLOTS);
        assert!(
            renderer.opaque_groups.as_ref().unwrap().slots[1][0]
                .depth_bundle
                .is_none()
        );
        renderer.rebind_globals(&gpu);
        assert_eq!(renderer.bundled_draw_count(), 0);
        renderer.set_opaque_instancing(true);
        for (i, d) in draws.iter_mut().enumerate() {
            d.tint = Some(if i % 2 == 0 { Vec3::Y } else { Vec3::X });
        }
        for _ in 0..3 {
            render(&mut renderer, &draws);
        }
        assert_eq!(renderer.bundled_draw_count(), BUNDLE_SLOTS);
        draws.resize(renderer.draw_capacity + 1, draws[0]);
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[]);
        assert_eq!(renderer.bundled_draw_count(), 0);
        renderer.set_opaque_bundles(false);
        assert_eq!(renderer.bundled_draw_count(), 0);
    }

    fn image_model() -> GltfModel {
        let mut png = Vec::new();
        image::RgbaImage::from_pixel(16, 16, image::Rgba([200, 100, 50, 255]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let image = |bytes: Vec<u8>| crate::loader::model::gltf_model::ModelImage {
            name: "image".to_owned(),
            mime_type: None,
            bytes,
        };
        let material = |base: Option<usize>, normal: Option<usize>| ModelMaterial {
            base_color_image: base,
            normal_image: normal,
            ..Default::default()
        };
        GltfModel {
            primitives: Vec::new(),
            // The same PNG under two indices, and bytes that do not decode.
            materials: vec![material(Some(0), Some(2)), material(Some(1), None)],
            images: vec![image(png.clone()), image(png), image(b"not an image".to_vec())],
            attachment_points: Default::default(),
            skeleton: Default::default(),
        }
    }

    #[test]
    fn painted_creases_lose_their_highlights_and_keep_the_diffuse_light() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        // Fully occluded, facing the viewer.
        let mut model = image_model();
        model.images.truncate(1);
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(1, 1, image::Rgb([0, 255, 255]))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        model.images[0].bytes = png.into_inner();
        model.primitives = vec![ModelPrimitive {
            name: "fold".to_owned(),
            node: 0,
            node_scale: Vec3::ONE,
            node_matrix: Mat4::IDENTITY,
            positions: vec![[-1., -1., 0.5], [1., -1., 0.5], [1., 1., 0.5], [-1., 1., 0.5]],
            normals: vec![[0., 0., 1.]; 4],
            uvs: vec![[0.5; 2]; 4],
            indices: vec![0, 2, 1, 0, 3, 2],
            material: Some(0),
            bounds_center: Vec3::ZERO,
            creation_order: 0,
            skin: None,
        }];
        let mut brightness = |base: f32, painted_creases: bool, light: ModelLight| {
            model.materials = vec![ModelMaterial {
                base_color: [base, base, base, 1.],
                metallic: 0.,
                roughness: 0.4,
                metallic_roughness_image: Some(0),
                occlusion_image: Some(0),
                occlusion_strength: 1.,
                double_sided: true,
                ..Default::default()
            }];
            let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
            renderer.set_packed_occlusion(true);
            renderer.set_lights(vec![light]);
            let skin = ModelMaterialMode::Skin(SkinShading {
                painted_creases,
                transmission: Vec3::ZERO,
                ..Default::default()
            });
            let handle = renderer.upload(&gpu, &model, |_| skin);
            let draw = ModelDraw::new(handle, 0, Mat4::IDENTITY);
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::Z * 3., &[draw], &[]);
            let rgba = render_to_rgba(&gpu, 8, 8, wgpu::Color::BLACK, |pass| renderer.draw_opaque(pass));
            rgba[(4 * 8 + 4) * 4]
        };
        let lamp = ModelLight::Directional {
            direction: -Vec3::Z,
            diffuse: Vec3::ONE,
            specular: Vec3::ZERO,
            intensity: 1.,
        };
        assert!(brightness(0., false, lamp) > 5);
        assert_eq!(brightness(0., true, lamp), 0);
        assert!(brightness(1., true, lamp) > 50);
        let sky = ModelLight::Hemispheric {
            direction: Vec3::Z,
            diffuse: Vec3::ONE,
            specular: Vec3::ZERO,
            ground: Vec3::ONE,
            intensity: 1.,
        };
        assert_eq!(brightness(1., false, sky), 0);
        assert!(brightness(1., true, sky) > 50);
    }

    #[test]
    fn model_images_decode_each_encoding_once_and_fit_the_limit() {
        let images = ModelImages::decode(&image_model(), 8);
        assert_eq!(images.chains.len(), 2);
        let sizes: Vec<_> = images.chains[0].2.as_ref().unwrap().iter().map(|l| l.width).collect();
        assert_eq!(sizes, [8, 4, 2, 1]);
        assert!(images.chains[1].2.is_none());
    }

    #[test]
    fn block_images_validate_mip_tails_and_keep_normals_separate() {
        let Ok(gpu) = Gpu::headless() else { return };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let mut model = image_model();
        model.materials[0].normal_image = Some(0);
        let key = &model.images[0].bytes;
        let bc7 = wgpu::TextureFormat::Bc7RgbaUnorm;
        let bc5 = wgpu::TextureFormat::Bc5RgUnorm;
        // 12x4, 6x2, 3x1, 1x1 consume 3 + 2 + 1 + 1 blocks.
        assert!(!renderer.add_block_image(&gpu, key, [12, 4], bc7, &[0; 96]));
        assert!(!renderer.add_block_image(&gpu, key, [0, 4], bc7, &[]));
        assert!(!renderer.add_block_image(&gpu, key, [10, 4], bc7, &[0; 112]));
        assert!(renderer.images.is_empty());
        let supported = gpu.device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        assert_eq!(renderer.add_block_image(&gpu, key, [12, 4], bc5, &[0; 112]), supported);
        assert!(renderer.images.is_empty());
        assert_eq!(renderer.add_block_image(&gpu, key, [12, 4], bc7, &[0; 112]), supported);
        assert!(!renderer.add_block_image(&gpu, key, [12, 4], bc7, &[0; 112]));
        renderer.upload(&gpu, &model, |_| ModelMaterialMode::Lit);
        let texture = renderer.images[key].as_ref().unwrap().texture();
        if supported {
            assert_eq!(texture.format(), bc7);
            assert_eq!(texture.mip_level_count(), 4);
        }
    }

    #[test]
    fn added_images_are_reused_by_upload() {
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let model = image_model();
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let max = gpu.device.limits().max_texture_dimension_2d;
        // Cut for a larger device than this one: left for upload to decode.
        renderer.add_images(&gpu, ModelImages::decode(&model, max + 1));
        assert!(renderer.images.is_empty());
        renderer.add_images(&gpu, ModelImages::decode(&model, max));
        assert_eq!(renderer.images.len(), 2);
        renderer.upload(&gpu, &model, |_| ModelMaterialMode::Lit);
        assert_eq!(renderer.images.len(), 2);
    }

    #[test]
    fn shadow_casters_preserve_repeated_slots_and_reset_between_frames() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        renderer.set_lights(vec![ModelLight::Directional {
            direction: Vec3::Z,
            diffuse: Vec3::ONE,
            specular: Vec3::ZERO,
            intensity: 1.0,
        }]);
        renderer.set_shadow(
            &gpu,
            Some(ModelShadow {
                resolution: 64,
                ..Default::default()
            }),
        );
        let mut mesh = MeshData::default();
        quad(&mut mesh, -0.2, 0.2, [1.; 4]);
        let mut upload = |mode| {
            renderer
                .upload_mesh(&gpu, &mesh, &ModelMaterial::default(), MeshTextures::default(), mode)
                .unwrap()
        };
        let solid = upload(ModelMaterialMode::Lit);
        let glass = upload(ModelMaterialMode::Glass(0.5));
        let a = ModelDraw::new(solid, 0, Mat4::IDENTITY);
        let b = ModelDraw::new(solid, 0, Mat4::from_translation(Vec3::X * 0.5));
        let pane = ModelDraw::new(glass, 0, Mat4::IDENTITY);
        let mut outlined = a;
        outlined.outline = Some(Outline {
            color: Vec3::ONE,
            width: 0.01,
        });
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &[a, pane, b, outlined], &[]);
        let casters: Vec<_> = renderer.shadow_casters.iter().map(|&i| renderer.frame[i].0).collect();
        assert_eq!(casters, [a, b, outlined]);
        renderer.models[solid.0].materials[0].casts_shadow = false;
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &[a, pane], &[]);
        assert!(renderer.shadow_casters.is_empty());
    }

    #[test]
    fn shadow_box_holds_its_region_and_faces_the_light() {
        let shadow = ModelShadow {
            center: Vec3::new(0.3, 1.2, -0.4),
            radius: 1.0,
            resolution: 1024,
            ..ModelShadow::default()
        };
        let direction = Vec3::new(-0.7, -0.6, 0.4);
        let m = shadow_view_projection(&shadow, direction);
        let c = m.project_point3(shadow.center);
        // Snapping moves the centre by under a texel.
        assert!(c.x.abs() < 2.0 / 1024.0 && c.y.abs() < 2.0 / 1024.0, "{c}");
        assert!((c.z - 0.5).abs() < 1e-4, "{c}");
        // Nearer the light is nearer in depth; the region's corners fit.
        let toward_light = m.project_point3(shadow.center - direction.normalize() * 0.5);
        assert!(toward_light.z < c.z);
        for corner in [Vec3::splat(-0.55), Vec3::splat(0.55), Vec3::new(0.55, -0.55, 0.0)] {
            let p = m.project_point3(shadow.center + corner);
            assert!(
                p.x.abs() <= 1.0 && p.y.abs() <= 1.0 && (0.0..=1.0).contains(&p.z),
                "{p}"
            );
        }
    }

    #[test]
    fn skin_uniform_marks_skin_and_carries_its_settings() {
        let skin = SkinShading::default().uniform();
        assert_eq!(skin[0][0], 1.0);
        assert_eq!(skin[3][3], 0.028);
        assert_eq!(skin[1][3], 0.75);
        assert_eq!(skin[2][3], 1.3);
    }

    #[test]
    fn toon_shades_in_two_tones_from_the_viewers_side() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let mark = ToonShading {
            key: [3.0, 4.0],
            ..Default::default()
        }
        .uniform();
        assert_eq!(mark[0][0], 3.0);
        assert_eq!(mark[3][..2], [0.6, 0.8]);
        let decal = ToonShading {
            decal: true,
            ..Default::default()
        };
        assert!(decal.uniform()[0][0] > 3.5, "the shader cuts it out");
        let Ok(gpu) = Gpu::headless() else { return };
        // A quad facing the viewer, who looks along +z, whose normals run from
        // up to down.
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 1.0, [1.0; 4]);
        mesh.indices.reverse();
        mesh.normals = mesh.positions.iter().map(|p| [0.0, p[1] * 0.9, -1.0]).collect();
        mesh.uvs = vec![[0.0; 2]; mesh.positions.len()];
        // The scene's one light shines from below: the shade does not care.
        let picture = |mode| {
            let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
            renderer.set_lights(vec![ModelLight::Directional {
                direction: Vec3::Y,
                diffuse: Vec3::splat(3.0),
                specular: Vec3::ZERO,
                intensity: 1.0,
            }]);
            let material = ModelMaterial {
                double_sided: true,
                ..Default::default()
            };
            let handle = renderer
                .upload_mesh(&gpu, &mesh, &material, MeshTextures::default(), mode)
                .unwrap();
            let draw = ModelDraw::new(handle, 0, Mat4::IDENTITY);
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::NEG_Z * 9.0, &[draw], &[]);
            let rgba = render_to_rgba(&gpu, 8, 32, wgpu::Color::BLACK, |pass| renderer.draw_opaque(pass));
            (0..32).map(|y| rgba[(y * 8 + 4) * 4]).collect::<Vec<u8>>()
        };
        let toon = picture(ModelMaterialMode::Toon(ToonShading {
            key: [0.0, 0.9],
            rim: Vec3::ZERO,
            ..Default::default()
        }));
        let (top, bottom) = (toon[2], toon[29]);
        assert!(top > bottom && bottom > 0, "{toon:?}");
        let between = toon.iter().filter(|c| **c != top && **c != bottom).count();
        assert!(between <= 4, "two tones and an edge: {toon:?}");
        // An untextured surface is opaque, so a decal of it is the same picture.
        let decal = picture(ModelMaterialMode::Toon(ToonShading {
            key: [0.0, 0.9],
            rim: Vec3::ZERO,
            decal: true,
            ..Default::default()
        }));
        assert_eq!(decal, toon);
        let lit = picture(ModelMaterialMode::Lit);
        assert!(lit[2] < lit[29], "{lit:?}");
    }

    #[test]
    fn eye_uniform_marks_an_eye_apart_from_skin() {
        let eye = EyeShading {
            irises: [[0.7, 0.3, 0.11], [0.3, 0.7, 0.11]],
            ..EyeShading::default()
        }
        .uniform();
        // model.wgsl takes skin.x 1 as skin and 2 as an eye.
        assert_eq!(eye[0][0], 2.0);
        assert_eq!(eye[1][..3], [0.7, 0.3, 0.11]);
        assert_eq!(eye[2][..3], [0.3, 0.7, 0.11]);
        assert_eq!(eye[3][3], 45.0);
    }

    #[test]
    fn draws_out_of_view_are_culled_unless_told_not_to() {
        let frustum = Frustum::from_view_projection(Camera::default().view_projection(16.0 / 9.0));
        let unit = (Vec3::splat(-1.0), Vec3::splat(1.0));
        let at = |z: f32| ModelDraw::new(ModelHandle(0), 0, Mat4::from_translation(Vec3::new(0.0, 0.0, z)));
        assert!(draw_visible(&frustum, &at(100.0), unit, false));
        assert!(!draw_visible(&frustum, &at(-100.0), unit, false));
        // A ragdoll's box says nothing about where its bones are.
        let free = ModelDraw {
            cull: false,
            ..at(-100.0)
        };
        assert!(draw_visible(&frustum, &free, unit, false));
        // A box just behind the near plane, reached by its scale.
        let scaled = ModelDraw::new(
            ModelHandle(0),
            0,
            Mat4::from_scale_rotation_translation(Vec3::splat(10.0), glam::Quat::IDENTITY, Vec3::new(0.0, 0.0, -5.0)),
        );
        assert!(draw_visible(&frustum, &scaled, unit, false));
        assert_eq!(position_bounds(&[]), (Vec3::ZERO, Vec3::ZERO));
    }

    /// A quad over `x0..x1` of the view (identity camera), coloured `color`.
    fn quad(mesh: &mut MeshData, x0: f32, x1: f32, color: [f32; 4]) {
        let base = mesh.positions.len() as u32;
        for [x, y] in [[x0, -1.0], [x1, -1.0], [x1, 1.0], [x0, 1.0]] {
            mesh.positions.push([x, y, 0.5]);
            mesh.colors.push(color);
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }

    #[test]
    fn diffuse_alpha_preserves_filtered_edges_fades_and_other_blends() {
        use crate::babylon::materials::standard_material::{FresnelParameters, TextureUse};
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else { return };
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 1.0, [1.; 4]);
        mesh.normals = vec![[0., 0., 1.]; 4];
        mesh.uvs = vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        let render = |skip| {
            let mut r = ModelRenderer::with_shading_options(&gpu, OFFSCREEN_FORMAT, 1, skip);
            let mut image = solid([80, 210, 60, 255]);
            image.pixels[3] = 0;
            image.pixels[7] = 96;
            let textures = MeshTextures {
                base: r.add_texture(&gpu, &image).ok(),
                ..Default::default()
            };
            assert!(textures.base.is_some());
            let mut images = Vec::new();
            let leaf = StandardMaterialParams {
                alpha_blend: true,
                back_face_culling: false,
                ambient_color: Vec3::splat(0.25),
                texture: TextureUse {
                    diffuse: true,
                    alpha_from_diffuse: true,
                    ..Default::default()
                },
                ..Default::default()
            };
            let opacity = FresnelParameters {
                left_color: Vec3::X,
                right_color: Vec3::Y,
                bias: 0.,
                power: 1.,
            };
            for (params, specialized) in [
                (leaf, true),
                (
                    StandardMaterialParams {
                        alpha_mode: StandardAlphaMode::Add,
                        ..leaf
                    },
                    true,
                ),
                (
                    StandardMaterialParams {
                        alpha_mode: StandardAlphaMode::OneOne,
                        ..leaf
                    },
                    false,
                ),
                (
                    StandardMaterialParams {
                        opacity_fresnel: Some(opacity),
                        ..leaf
                    },
                    false,
                ),
            ] {
                let handle = r
                    .upload_mesh(
                        &gpu,
                        &mesh,
                        &ModelMaterial::default(),
                        textures,
                        ModelMaterialMode::Standard(params),
                    )
                    .unwrap();
                assert_eq!(r.models[handle.0].materials[0].skip_faded, skip && specialized);
                for alpha in [None, Some(0.4), Some(0.)] {
                    let mut draw = ModelDraw::new(handle, 0, Mat4::IDENTITY);
                    draw.alpha = alpha;
                    r.prepare(&gpu, Mat4::IDENTITY, Vec3::Z * 2., &[draw], &[]);
                    assert_eq!(r.frame[0].1.diffuse_alpha, skip && specialized);
                    images.push(render_to_rgba(&gpu, 18, 18, wgpu::Color::BLACK, |pass| {
                        r.draw_blended(pass)
                    }));
                }
            }
            images
        };
        let reference = render(false);
        assert!(reference[0] != reference[1]);
        assert!(reference == render(true));
    }

    #[test]
    fn lit_specialization_follows_the_draw_material() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else { return };
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 1.0, [1.; 4]);
        mesh.normals = vec![[0., 0., 1.]; 4];
        let mat = ModelMaterial {
            double_sided: true,
            roughness: 0.6,
            metallic: 0.4,
            ..Default::default()
        };
        let render = |skip| {
            let mut r = ModelRenderer::with_shading_options(&gpu, OFFSCREEN_FORMAT, 1, skip);
            r.set_lights(vec![ModelLight::Hemispheric {
                direction: Vec3::Z,
                diffuse: Vec3::ONE,
                specular: Vec3::ZERO,
                ground: Vec3::ONE,
                intensity: 1.,
            }]);
            let handle = r
                .upload_mesh(&gpu, &mesh, &mat, MeshTextures::default(), ModelMaterialMode::Lit)
                .unwrap();
            let base = r.add_texture(&gpu, &solid([190, 130, 90, 255])).unwrap();
            let packed = r.add_texture(&gpu, &solid([255, 40, 20, 255])).unwrap();
            let mut images = Vec::new();
            for (mode, alpha, plain) in [
                (ModelMaterialMode::LitTwoSided, AlphaMode::Opaque, true),
                (ModelMaterialMode::Lit, AlphaMode::Blend, true),
                (ModelMaterialMode::Glass(0.35), AlphaMode::Opaque, true),
                (ModelMaterialMode::Skin(Default::default()), AlphaMode::Blend, false),
                (ModelMaterialMode::Eye(Default::default()), AlphaMode::Opaque, false),
                (ModelMaterialMode::Toon(Default::default()), AlphaMode::Opaque, false),
                (ModelMaterialMode::AddedLight, AlphaMode::Opaque, false),
            ] {
                let mut mat = mat.clone();
                mat.alpha_mode = alpha;
                if alpha == AlphaMode::Blend {
                    mat.base_color[3] = 0.6;
                }
                let textures = MeshTextures {
                    base: Some(base),
                    metallic_roughness: Some(packed),
                    ..Default::default()
                };
                let index = r.add_material(&gpu, handle, &mat, textures, mode).unwrap();
                for (material, fade) in [(Some(index), None), (None, None), (Some(index), Some(0.))] {
                    let mut draw = ModelDraw::new(handle, 0, Mat4::IDENTITY);
                    draw.material = material;
                    draw.alpha = fade;
                    r.prepare(&gpu, Mat4::IDENTITY, Vec3::Z * 2., &[draw], &[]);
                    assert_eq!(r.frame[0].1.plain_pbr, skip && (plain || material.is_none()));
                    assert_eq!(r.frame[0].1.simple_surface, skip && material.is_none());
                    images.push(render_to_rgba(&gpu, 16, 16, wgpu::Color::BLACK, |pass| {
                        r.draw_opaque_depth(pass);
                        r.draw_opaque(pass);
                        r.draw_blended(pass);
                    }));
                }
            }
            images
        };
        let reference = render(false);
        assert_ne!(reference[0], reference[1]);
        // The same textured surface at full, blended and glass opacity.
        assert!(reference[0][0] > reference[3][0] && reference[3][0] > reference[6][0]);
        assert!(reference[6][0] > 0);
        // An opaque draw still writes its colour and the overridden alpha.
        assert_eq!(&reference[0][..3], &reference[2][..3]);
        assert_eq!(reference[2][3], 0);
        assert_eq!(reference[5][0], 0);
        assert_eq!(reference[8][0], 0);
        assert_eq!(reference, render(true));
    }

    #[test]
    fn unused_shading_preserves_active_ripples_and_point_lights() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 1.0, [1.; 4]);
        mesh.normals = vec![[0., 0., 1.]; 4];
        let mat = ModelMaterial {
            double_sided: true,
            ..Default::default()
        };
        let render = |skip| {
            let mut renderer = ModelRenderer::with_shading_options(&gpu, OFFSCREEN_FORMAT, 1, skip);
            renderer.set_lights(Vec::new());
            let mut images = Vec::new();
            for standard in [false, true] {
                let mode = if standard {
                    ModelMaterialMode::Standard(StandardMaterialParams {
                        back_face_culling: false,
                        ..Default::default()
                    })
                } else {
                    ModelMaterialMode::Lit
                };
                let handle = renderer
                    .upload_mesh(&gpu, &mesh, &mat, MeshTextures::default(), mode)
                    .unwrap();
                for active in [false, true] {
                    let mut draw = ModelDraw::new(handle, 0, Mat4::IDENTITY);
                    let mut lights = vec![DynamicLight::pooled(Vec3::Z * 10., Vec3::ONE, 1., 1.)];
                    if active && standard {
                        lights.push(DynamicLight::pooled(Vec3::Z, Vec3::Y, 0.75, 1.));
                    } else if active {
                        draw.pole_ripple = Some(PoleRipple {
                            radius: 0.8,
                            pole_z: 0.1,
                            strength: 1.,
                            time: 0.25,
                            tint: Vec3::X,
                            warp: 0.1,
                            ring_frequency: 3.,
                            ring_speed: 1.,
                        });
                    }
                    renderer.set_dynamic_lights(&lights);
                    renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::Z * 2., &[draw], &[]);
                    images.push(render_to_rgba(&gpu, 16, 16, wgpu::Color::BLACK, |pass| {
                        renderer.draw_opaque(pass)
                    }));
                }
            }
            images
        };
        let reference = render(false);
        assert!(reference[0] != reference[1]);
        assert!(reference[2] != reference[3]);
        assert!(reference == render(true));
    }

    #[test]
    fn blended_ranges_keep_disjoint_spans_and_leave_the_full_draw_intact() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = Gpu::headless() else { return };
        let mut r = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1., -0.5, [1., 0., 0., 1.]);
        quad(&mut mesh, -0.5, 0.5, [0., 1., 0., 1.]);
        quad(&mut mesh, 0.5, 1., [0., 0., 1., 1.]);
        let handle = r
            .upload_mesh(
                &gpu,
                &mesh,
                &ModelMaterial::default(),
                MeshTextures::default(),
                ModelMaterialMode::AddedLight,
            )
            .unwrap();
        let draw = ModelDraw::new(handle, 0, Mat4::IDENTITY);
        r.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &[draw], &[]);
        let partial = render_to_rgba(&gpu, 8, 2, wgpu::Color::BLACK, |pass| {
            r.draw_blended_ranges(pass, |d, count, ranges| {
                assert_eq!((d.model, count), (handle, 18));
                ranges.extend([0..6, 12..18]);
            });
        });
        let full = render_to_rgba(&gpu, 8, 2, wgpu::Color::BLACK, |pass| r.draw_blended(pass));
        assert_eq!(&partial[..3], &[255, 0, 0]);
        assert_eq!(&partial[16..19], &[0, 0, 0]);
        assert_eq!(&partial[28..31], &[0, 0, 255]);
        assert_eq!(&full[16..19], &[0, 255, 0]);
    }

    #[test]
    fn built_meshes_take_vertex_colours_and_grow_when_rewritten() {
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 0.0, [0.5, 0.0, 0.0, 1.0]);
        quad(&mut mesh, 0.0, 1.0, [0.0, 0.25, 0.0, 1.0]);
        let material = ModelMaterial {
            double_sided: true,
            ..ModelMaterial::default()
        };
        // Unlit and added over black: the albedo as it is.
        let handle = renderer
            .upload_mesh(
                &gpu,
                &mesh,
                &material,
                MeshTextures::default(),
                ModelMaterialMode::AddedLight,
            )
            .unwrap();
        let draws = [ModelDraw {
            cull: false,
            ..ModelDraw::new(handle, 0, Mat4::IDENTITY)
        }];
        let frame = |renderer: &mut ModelRenderer| {
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[]);
            crate::rendering::offscreen::render_to_rgba(&gpu, 8, 2, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque(pass);
                renderer.draw_blended(pass);
            })
        };
        let px = |rgba: &[u8], x: usize| [rgba[x * 4], rgba[x * 4 + 1], rgba[x * 4 + 2]];
        let rgba = frame(&mut renderer);
        let near = |a: [u8; 3], b: [u8; 3]| a.iter().zip(b).all(|(&a, b)| a.abs_diff(b) <= 2);
        assert!(near(px(&rgba, 1), [128, 0, 0]), "{:?}", px(&rgba, 1));
        assert!(near(px(&rgba, 6), [0, 64, 0]), "{:?}", px(&rgba, 6));
        // Grown past its first buffers: three quads, the last over the rest.
        let mut bigger = MeshData::default();
        quad(&mut bigger, -1.0, -0.5, [0.0, 0.0, 1.0, 1.0]);
        quad(&mut bigger, -0.5, 0.5, [1.0, 1.0, 1.0, 1.0]);
        quad(&mut bigger, 0.5, 1.0, [0.0, 1.0, 1.0, 1.0]);
        for _ in 0..20 {
            quad(&mut bigger, 2.0, 3.0, [1.0; 4]);
        }
        renderer.rewrite_mesh(&gpu, handle, &bigger).unwrap();
        let rgba = frame(&mut renderer);
        assert!(near(px(&rgba, 0), [0, 0, 255]), "{:?}", px(&rgba, 0));
        assert!(near(px(&rgba, 4), [255, 255, 255]), "{:?}", px(&rgba, 4));
        assert!(near(px(&rgba, 7), [0, 255, 255]), "{:?}", px(&rgba, 7));
        // Loaded models keep drawing as before: no colour buffer, white.
        assert!(renderer.rewrite_mesh(&gpu, ModelHandle(7), &bigger).is_err());
        bigger.indices.push(9999);
        assert!(renderer.rewrite_mesh(&gpu, handle, &bigger).is_err());
    }

    #[test]
    fn oriented_mirrors_reflect_the_eye_and_preserve_winding() {
        let wall = MirrorPlane::new(Vec3::X * 3.0, Vec3::X * 5.0).unwrap();
        let eye = Vec3::new(4.0, 2.0, 1.0);
        assert_eq!(wall.reflect_point(eye), Vec3::new(2.0, 2.0, 1.0));
        let tilted = MirrorPlane::new(Vec3::X, Vec3::X + Vec3::Y).unwrap();
        let m = tilted.view_projection(Mat4::IDENTITY);
        let reflected = Vec3::new(-1.0, -3.0, 1.0);
        assert!(tilted.reflect_point(eye).abs_diff_eq(reflected, 1e-5));
        assert!(m.transform_point3(eye).abs_diff_eq(reflected.with_x(1.0), 1e-5));
        assert!(m.determinant() > 0.0);
        assert!(MirrorPlane::new(Vec3::ZERO, Vec3::ZERO).is_none());
        assert!(MirrorPlane::new(Vec3::NAN, Vec3::Y).is_none());
    }

    #[test]
    fn the_mirror_view_reflects_in_its_plane_and_keeps_winding() {
        let camera = glam::camera::rh::proj::directx::perspective(1.0, 1.5, 0.1, 50.0)
            * glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 3.0, 6.0), Vec3::ZERO, Vec3::Y);
        let m = mirror_view_projection(camera, 0.5);
        // A point above the plane lands where its reflection would, flipped
        // left to right.
        let p = Vec3::new(1.0, 2.0, -1.0);
        let reflected = camera.project_point3(Vec3::new(1.0, -1.0, -1.0));
        let drawn = m.project_point3(p);
        assert!((drawn.x + reflected.x).abs() < 1e-5 && (drawn.y - reflected.y).abs() < 1e-5);
        // Two mirrorings: the determinant keeps its sign.
        assert!(m.determinant().signum() == camera.determinant().signum());
    }

    #[test]
    fn mirrors_show_their_view_flipped_and_pixel_outlines_keep_their_width() {
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let format = crate::rendering::offscreen::OFFSCREEN_FORMAT;
        let mut renderer = ModelRenderer::new(&gpu, format);
        // The mirror's view: red on the left, green on the right.
        let mirror = gpu
            .device
            .create_texture_with_data(
                &gpu.queue,
                &wgpu::TextureDescriptor {
                    label: Some("test mirror"),
                    size: wgpu::Extent3d {
                        width: 2,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &[255, 0, 0, 255, 0, 255, 0, 255],
            )
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut floor = MeshData::default();
        quad(&mut floor, -1.0, 1.0, [1.0; 4]);
        floor.normals = vec![[0.0, 0.0, -1.0]; 4];
        let black = ModelMaterial {
            base_color: [0.0, 0.0, 0.0, 1.0],
            double_sided: true,
            ..ModelMaterial::default()
        };
        let floor = renderer
            .upload_mesh(&gpu, &floor, &black, MeshTextures::default(), ModelMaterialMode::Lit)
            .unwrap();
        // A small quad whose corner normals point out, with an outline.
        let mut card = MeshData::default();
        quad(&mut card, -0.125, 0.125, [1.0; 4]);
        for p in &mut card.positions {
            p[1] *= 0.125;
            p[2] = 0.25;
        }
        card.normals = card
            .positions
            .iter()
            .map(|p| Vec3::new(p[0], p[1], 0.0).normalize().into())
            .collect();
        let card = renderer
            .upload_mesh(&gpu, &card, &black, MeshTextures::default(), ModelMaterialMode::Lit)
            .unwrap();
        renderer.set_target_size([32, 32]);
        renderer.set_mirror_texture(&gpu, Some(&mirror));
        let draws = [
            ModelDraw {
                mirror: 1.0,
                cull: false,
                ..ModelDraw::new(floor, 0, Mat4::IDENTITY)
            },
            ModelDraw {
                outline: Some(Outline {
                    color: Vec3::new(0.0, 0.0, 1.0),
                    width: 4.0,
                }),
                outline_in_pixels: true,
                cull: false,
                ..ModelDraw::new(card, 0, Mat4::IDENTITY)
            },
        ];
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[]);
        let rgba = crate::rendering::offscreen::render_to_rgba(&gpu, 32, 32, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
        });
        let px = |x: usize, y: usize| {
            let i = (y * 32 + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2]]
        };
        // Flipped: the left half shows the view's right (green).
        let (left, right) = (px(2, 4), px(29, 4));
        assert!(left[1] > 40 && left[0] == 0, "{left:?}");
        assert!(right[0] > 40 && right[1] == 0, "{right:?}");
        // The card is 4 px wide (14..18) and its outline reaches 4 px out
        // along the diagonals, about 3 px each way.
        assert_eq!(px(16, 16), [0, 0, 0]);
        assert!(px(12, 13)[2] > 200, "{:?}", px(12, 13));
        assert!(px(9, 16)[2] < 200, "{:?}", px(9, 16));
        // A wall through x=0 and the clip-space X flip cancel out.
        // The black quad should replace white only in the retained half.
        for normal in [Vec3::X, -Vec3::X] {
            let plane = MirrorPlane::new(Vec3::ZERO, normal).unwrap();
            renderer.set_mirror_plane_view(&gpu, Mat4::IDENTITY, normal, plane);
            let wall = crate::rendering::offscreen::render_to_rgba(&gpu, 32, 32, wgpu::Color::WHITE, |pass| {
                renderer.draw_opaque_view(pass, &|_| true);
            });
            let left = wall[(4 * 32 + 2) * 4];
            let right = wall[(4 * 32 + 29) * 4];
            assert_eq!((left, right), if normal.x > 0.0 { (255, 0) } else { (0, 255) });
        }
        // A vertical face on a tabletop mesh must not pick up its top reflection.
        let rim = ModelDraw {
            mirror: 1.0,
            horizontal_mirror: true,
            cull: false,
            ..ModelDraw::new(floor, 0, Mat4::IDENTITY)
        };
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &[rim], &[]);
        let rgba = crate::rendering::offscreen::render_to_rgba(&gpu, 32, 32, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
        });
        assert!(rgba.chunks(4).all(|p| p[..3] == [0, 0, 0]));
        // Unbound, the floor is its own black again.
        renderer.set_mirror_texture(&gpu, None);
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws[..1], &[]);
        let rgba = crate::rendering::offscreen::render_to_rgba(&gpu, 32, 32, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
        });
        assert!(rgba.chunks(4).all(|p| p[..3] == [0, 0, 0]));
    }

    #[test]
    fn right_handed_views_keep_the_other_winding() {
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 1.0, [1.0; 4]);
        // One-sided and glowing: drawn only when its winding faces front.
        let glow = ModelMaterial {
            emissive: [1.0; 3],
            ..ModelMaterial::default()
        };
        let handle = renderer
            .upload_mesh(&gpu, &mesh, &glow, MeshTextures::default(), ModelMaterialMode::Lit)
            .unwrap();
        let mut drawn = |right_handed: bool| {
            renderer.set_right_handed(right_handed);
            let draws = [ModelDraw {
                cull: false,
                ..ModelDraw::new(handle, 0, Mat4::IDENTITY)
            }];
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[]);
            let rgba = crate::rendering::offscreen::render_to_rgba(&gpu, 2, 2, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque(pass);
                renderer.draw_blended(pass);
            });
            rgba[0] > 0
        };
        let left = drawn(false);
        assert_ne!(left, drawn(true));
        assert_eq!(left, drawn(false));
    }

    #[test]
    fn built_meshes_read_textures_made_for_them() {
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        // Four red texels then four green: the sampler repeats and filters,
        // so read away from the seams.
        let image = Rgba8Image {
            width: 8,
            height: 1,
            pixels: [[255, 0, 0, 255]; 4]
                .into_iter()
                .chain([[0, 255, 0, 255]; 4])
                .flatten()
                .collect(),
        };
        let texture = renderer.add_texture(&gpu, &image).unwrap();
        assert!(
            renderer
                .add_texture(
                    &gpu,
                    &Rgba8Image {
                        width: 2,
                        height: 2,
                        pixels: vec![0; 4]
                    }
                )
                .is_err()
        );
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
        mesh.uvs = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let material = ModelMaterial {
            double_sided: true,
            ..ModelMaterial::default()
        };
        let textures = MeshTextures {
            base: Some(texture),
            ..MeshTextures::default()
        };
        let handle = renderer
            .upload_mesh(&gpu, &mesh, &material, textures, ModelMaterialMode::AddedLight)
            .unwrap();
        let draws = [ModelDraw {
            cull: false,
            ..ModelDraw::new(handle, 0, Mat4::IDENTITY)
        }];
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[]);
        let rgba = crate::rendering::offscreen::render_to_rgba(&gpu, 8, 1, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
            renderer.draw_blended(pass);
        });
        assert!(rgba[8] > 250 && rgba[9] < 5, "{:?}", &rgba[8..12]);
        assert!(rgba[20] < 5 && rgba[21] > 250, "{:?}", &rgba[20..24]);
    }

    fn solid(rgba: [u8; 4]) -> Rgba8Image {
        Rgba8Image {
            width: 2,
            height: 2,
            pixels: [rgba; 4].into_iter().flatten().collect(),
        }
    }

    #[test]
    fn lightmap_groups_blend_on_their_own() {
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        renderer.set_material_inspection(ModelMaterialInspection::Irradiance);
        let model = GltfModel {
            primitives: vec![ModelPrimitive {
                name: "wall".into(),
                node: 0,
                node_scale: Vec3::ONE,
                node_matrix: Mat4::IDENTITY,
                positions: vec![[-1., -1., 0.5], [1., -1., 0.5], [1., 1., 0.5], [-1., 1., 0.5]],
                normals: vec![[0., 0., 1.]; 4],
                uvs: vec![[0.; 2]; 4],
                indices: vec![0, 1, 2, 0, 2, 3],
                material: Some(0),
                bounds_center: Vec3::ZERO,
                creation_order: 0,
                skin: None,
            }],
            materials: vec![ModelMaterial {
                double_sided: true,
                ..ModelMaterial::default()
            }],
            images: Vec::new(),
            attachment_points: Default::default(),
            skeleton: Default::default(),
        };
        let uvs = [Some(vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]])];
        // Groups 0, 1 and 2 from left to right, then three at once.
        let one = |group| LightmapBlend::texel([group, 0, 0], [255, 0]);
        let texels = [0, one(1), one(2), LightmapBlend::texel([1, 5, 31], [102, 51])];
        let atlas = |value: u8| Rgba8Image {
            width: 4,
            height: 1,
            pixels: [value, value, value, 255].repeat(4),
        };
        let (first, other) = (atlas(255), atlas(0));
        let blend = |groups| LightmapBlend { other: &other, groups };
        let lit = |_: &ModelMaterial| ModelMaterialMode::Lit;
        let wrong = renderer.upload_lightmapped_blend(&gpu, &model, lit, &uvs, &first, 1., blend(&texels[..2]));
        assert!(wrong.is_err());
        let blended = renderer
            .upload_lightmapped_blend(&gpu, &model, lit, &uvs, &first, 1., blend(&texels))
            .unwrap();
        let plain = renderer
            .upload_lightmapped(&gpu, &model, lit, &uvs, &first, 1.)
            .unwrap();
        let mut columns = |handle, shares: &[f32]| {
            renderer.set_lightmap_blend(shares);
            let draw = ModelDraw::new(handle, 0, Mat4::IDENTITY);
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::Z, &[draw], &[]);
            let image = render_to_rgba(&gpu, 4, 1, wgpu::Color::BLACK, |pass| renderer.draw_opaque(pass));
            [0, 1, 2, 3].map(|x| image[x * 4])
        };
        assert_eq!(columns(blended, &[]), [255; 4]);
        // Group 0 stays, whatever it is given.
        assert_eq!(columns(blended, &[1.; LIGHTMAP_GROUPS]), [255, 0, 0, 0]);
        let half = columns(blended, &[0., 0., 0.5]);
        assert_eq!([half[0], half[1], half[3]], [255; 3]);
        // Half the light, not half the encoded value.
        assert!(half[2] < 255 && half[2] > 0, "{half:?}");
        // Three groups change the last texel by 0.4, 0.2 and 0.4.
        let mut with = |group: usize| {
            let mut shares = [0.; LIGHTMAP_GROUPS];
            shares[group] = 1.;
            columns(blended, &shares)[3]
        };
        let [first, second, third] = [with(1), with(5), with(31)];
        assert!(
            first.abs_diff(third) <= 1 && first < second && second < 255,
            "{first} {second} {third}"
        );
        assert_eq!(columns(plain, &[1.; 8]), [255; 4]);
    }

    #[test]
    fn draws_can_wear_a_material_added_to_their_model() {
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let red = renderer.add_texture(&gpu, &solid([255, 0, 0, 255])).unwrap();
        let green = renderer.add_texture(&gpu, &solid([0, 255, 0, 255])).unwrap();
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 1.0, [1.0; 4]);
        let material = ModelMaterial {
            double_sided: true,
            ..ModelMaterial::default()
        };
        let with = |base| MeshTextures {
            base: Some(base),
            ..MeshTextures::default()
        };
        let mode = ModelMaterialMode::AddedLight;
        let handle = renderer.upload_mesh(&gpu, &mesh, &material, with(red), mode).unwrap();
        let kit = renderer
            .add_material(&gpu, handle, &material, with(green), mode)
            .unwrap();
        assert_eq!(kit, 1);
        assert!(
            renderer
                .add_material(&gpu, ModelHandle(99), &material, with(green), mode)
                .is_err()
        );
        // Both are built ahead, so the override never stalls a frame.
        let before = renderer.precompile(&gpu);
        let mut pixel = |material: Option<usize>| {
            let draws = [ModelDraw {
                cull: false,
                material,
                ..ModelDraw::new(handle, 0, Mat4::IDENTITY)
            }];
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[]);
            let rgba = crate::rendering::offscreen::render_to_rgba(&gpu, 2, 1, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque(pass);
                renderer.draw_blended(pass);
            });
            [rgba[0], rgba[1]]
        };
        assert!(matches!(pixel(None), [r, g] if r > 250 && g < 5));
        assert!(matches!(pixel(Some(kit)), [r, g] if r < 5 && g > 250));
        // An index the model lacks keeps the primitive's own.
        assert!(matches!(pixel(Some(7)), [r, g] if r > 250 && g < 5));
        assert_eq!(renderer.precompile(&gpu), before);
    }

    #[test]
    fn built_meshes_can_be_skinned_by_the_draw_palette() {
        let Ok(gpu) = crate::rendering::gpu::Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut renderer = ModelRenderer::new(&gpu, crate::rendering::offscreen::OFFSCREEN_FORMAT);
        let white = renderer.add_texture(&gpu, &solid([255; 4])).unwrap();
        // The left half, bound wholly to joint 0.
        let mut mesh = MeshData::default();
        quad(&mut mesh, -1.0, 0.0, [1.0; 4]);
        mesh.colors.clear();
        mesh.joints = vec![[0; 4]; 4];
        mesh.weights = vec![[1.0, 0.0, 0.0, 0.0]; 4];
        let material = ModelMaterial {
            double_sided: true,
            ..ModelMaterial::default()
        };
        let textures = MeshTextures {
            base: Some(white),
            ..MeshTextures::default()
        };
        let handle = renderer
            .upload_mesh(&gpu, &mesh, &material, textures, ModelMaterialMode::AddedLight)
            .unwrap();
        assert!(renderer.rewrite_mesh(&gpu, handle, &mesh).is_err());
        let mut uneven = mesh.clone();
        uneven.weights.pop();
        assert!(
            renderer
                .upload_mesh(&gpu, &uneven, &material, textures, ModelMaterialMode::AddedLight)
                .is_err()
        );
        let mut pixels = |skin: Option<u32>, joint: Mat4| {
            let draws = [ModelDraw {
                cull: false,
                skin,
                ..ModelDraw::new(handle, 0, Mat4::IDENTITY)
            }];
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::ZERO, &draws, &[joint]);
            let rgba = crate::rendering::offscreen::render_to_rgba(&gpu, 4, 1, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque(pass);
                renderer.draw_blended(pass);
            });
            [rgba[0], rgba[12]]
        };
        // The palette carries it to the right half.
        let [left, right] = pixels(Some(0), Mat4::from_translation(Vec3::X));
        assert!(left < 5 && right > 250, "{left} {right}");
        let [left, right] = pixels(Some(0), Mat4::IDENTITY);
        assert!(left > 250 && right < 5, "{left} {right}");
        // A skinned draw needs its palette, as a loaded rig does.
        assert_eq!(pixels(None, Mat4::IDENTITY), [0, 0]);

        // A new palette uses the same buffers even when the pose changes.
        let body = renderer
            .upload_mesh(&gpu, &mesh, &material, textures, ModelMaterialMode::LitTwoSided)
            .unwrap();
        let draws = [ModelDraw {
            cull: false,
            skin: Some(0),
            emissive: Some(Vec3::ONE),
            ..ModelDraw::new(body, 0, Mat4::IDENTITY)
        }; 4];
        let render = |renderer: &mut ModelRenderer, joint| {
            renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::Z, &draws, &[joint]);
            crate::rendering::offscreen::render_to_rgba(&gpu, 4, 1, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque_depth(pass);
                renderer.draw_opaque(pass);
            })
        };
        let shifted = Mat4::from_translation(Vec3::X);
        let left = render(&mut renderer, Mat4::IDENTITY);
        let right = render(&mut renderer, shifted);
        assert_ne!(left, right);
        renderer.set_opaque_bundles(true);
        for _ in 0..3 {
            assert_eq!(render(&mut renderer, Mat4::IDENTITY), left);
        }
        assert_eq!(renderer.bundled_draw_count(), draws.len());
        assert_eq!(render(&mut renderer, shifted), right);
        assert_eq!(renderer.bundled_draw_count(), draws.len());
        // The group participates only in color. A depth-only replay is empty.
        assert!(
            renderer.opaque_groups.as_ref().unwrap().slots[0][0]
                .depth_bundle
                .is_none()
        );
    }

    #[test]
    fn the_model_shader_validates() {
        let source = concat!(include_str!("fog.wgsl"), include_str!("model.wgsl"));
        let module = wgpu::naga::front::wgsl::parse_str(source).expect("model.wgsl parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("model.wgsl validates");
        // The draw uniform fits its dynamic offset stride.
        assert!(std::mem::size_of::<DrawUniform>() as u64 <= DRAW_STRIDE);
    }
}
