//! SHAG `src/engine/sprites/ModelSprite.ts`: a 3D model shown as a
//! pixel-art sprite ("virtual pixels").
//!
//! The model (any meshes under one root, skinned or not) is drawn only by
//! its sprite's capture. Each frame an orthographic camera looks at it from
//! the main camera's direction and renders it into a small texture, one
//! texel per `units_per_pixel` world units, with no anti-aliasing. The model
//! is shaded flat: its own colour times a few light bands from a fixed key
//! light, so it reads as drawn. That texture is the sheet of a [`LitSprite`]
//! standing where the model stands, so the sprite gets the light grid, the
//! shadow, the outline, the rim light and pixel-art anti-aliasing like a
//! drawn one.
//!
//! Held poses are the caller's: pose the model (its joint palette) and the
//! texture shows whatever pose it is in. `directions` snaps the view to that
//! many angles around the model (0 = follow the camera exactly) for a
//! classic "drawn in N directions" look; it also means the texture only
//! changes on a step or a new angle.
//!
//! The capture looks down at the model at the camera's pitch, while the
//! sprite stands upright; the sprite is stretched by 1 / cos(pitch) so the
//! picture lands on screen at the size it was captured.
//!
//! What changed:
//! - There is no Babylon scene, root node or layer mask. The model is a list
//!   of meshes, each with its [`SourceMaterial`] (or none), handed to
//!   [`ModelSprite::new`]; each frame [`ModelSprite::update`] takes the
//!   root's place and turn ([`ModelRoot`]) and the view camera's position.
//!   The layer masks SHAG sets are still worked out
//!   ([`ModelSprite::mesh_layer_mask`], [`ModelSprite::sprite_layer_mask`]),
//!   and `isModelSpriteQuad` and `isModelSpritePart` are not needed: the
//!   game knows its own quads and meshes.
//! - The capture camera is Babylon's `FreeCamera`
//!   ([`TargetCamera`]); its texture is a [`ModelSpriteCapture`] the game
//!   makes, and the model's meshes are [`ModelSpriteMesh`]es uploaded to a
//!   [`ModelSpritePipelines`]. `RenderTargetTexture.refreshRate = 0` and
//!   `resetRefreshCounter` are [`ModelSprite::needs_capture`]:
//!   [`ModelSpriteCapture::capture`] draws, merges and makes the mipmaps
//!   only when the pose key or the view changed.
//! - SHAGGER's `LitSprite` has no vertical scale, so the stretch is
//!   [`ModelSprite::scale_y`], as [`RigSprite`](super::rig_sprite)'s: draw
//!   [`ModelSprite::instance`] and [`ModelSprite::glow_instance`] over
//!   [`ModelSpriteCapture::sheet`], and the sprite's own `shadow_instance`.
//! - The body (`body = true`) is drawn by a [`ModelSpriteBody`] with the
//!   flat material, in the scene's pass.
//! - The scene's image processing is taken as the identity, as SHAGGER's
//!   sprite shader takes it: the capture holds the flat material's colours.
//!   A mesh without a material, which Babylon draws with the scene's default
//!   material, draws white with the default bands.
//!
//! The camera placement, snapping, capture key, layer masks, merge
//! settings and band uniforms are bit for bit with V8
//! (`tests/model_sprite_golden.rs`).

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use shagger_shared::js::{js_atan2, js_cos, js_hypot, js_max, js_min, js_round, js_sin};
use shagger_shared::js_to_fixed::js_to_fixed;
use wgpu::util::DeviceExt;

use super::lit_sprite::{LitSprite, LitSpriteOptions};
use super::sprite_glow::SpriteGlowInstance;
use super::sprite_materials::{FrameSheet, SpriteInstance, SpritePipelines, SpriteSheetTexture, sprite_instance};
use crate::babylon::cameras::target_camera::TargetCamera;
use crate::babylon::maths::math_rotation::to_euler_angles;
use crate::babylon::maths::math_vector::{Matrix, Quaternion, Vector3, compose};
use crate::rendering::gpu::Gpu;
use crate::rendering::model_renderer::MeshData;
use crate::rendering::world_renderer::{DEPTH_FORMAT, Rgba8Image, mip_chain, sampler_entry, texture_entry};

const MODEL_WGSL: &str = include_str!("model_sprite.wgsl");
const MERGE_WGSL: &str = include_str!("model_sprite_merge.wgsl");

/// `MODEL_SPRITE_LAYER`: the layer model meshes draw on: no regular camera
/// includes it.
pub const MODEL_SPRITE_LAYER: u32 = 0x2000_0000;

/// `SCENE_LAYERS`: Babylon cameras' default layer mask, the layers a
/// regular camera draws.
pub const SCENE_LAYERS: u32 = 0x0fff_ffff;

/// `CAPTURE_KEY`: the capture's fixed key light (world space, towards the
/// light).
pub const CAPTURE_KEY: Vector3 = Vector3::new(-0.5, 0.8, -0.6);

const WHITE: [f64; 3] = [1.0, 1.0, 1.0];

/// The texture format of a capture: Babylon's RGBA8 render target.
pub const CAPTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// `FlatBandsPlugin`: flat banded shading for the capture, colour times N
/// light bands.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatBands {
    pub key: Vector3,
    /// Light bands (2 or more); fewer than 2 shades smoothly.
    pub bands: f64,
    /// Brightness of the darkest band (1 = no shading).
    pub shade_low: f64,
    /// Multiplies the result (the light at the model, when drawn in the scene).
    pub tint: [f64; 3],
    /// Mixed over the colour before shading, by `fill_amount` (0 = the model's own colour).
    pub fill: [f64; 3],
    pub fill_amount: f64,
    /// The colour texture decodes to linear light (an sRGB texture): convert back for the sprite sheet.
    pub linear: bool,
    /// Read the colour texture this many mip levels down (0 = as is): busy textures become flat areas.
    pub flatten: f64,
    /// Snap each colour channel to this many levels (0 = off): a small palette.
    pub levels: f64,
}

impl Default for FlatBands {
    fn default() -> Self {
        Self {
            key: CAPTURE_KEY,
            bands: 3.0,
            shade_low: 0.55,
            tint: WHITE,
            fill: WHITE,
            fill_amount: 0.0,
            linear: false,
            flatten: 0.0,
            levels: 0.0,
        }
    }
}

impl FlatBands {
    /// `hardBindForSubMesh`: what goes into `modelKey`, `modelParams`,
    /// `modelTint` and `modelFill`, as the four `updateFloat4` calls pass
    /// them (the uniform buffer stores them as f32).
    #[must_use]
    pub fn uniforms(&self) -> [[f64; 4]; 4] {
        let k = self.key.normalize();
        let bands = js_round(self.bands);
        [
            [k.x, k.y, k.z, if bands >= 2.0 { bands } else { 0.0 }],
            [
                if self.linear { 1.0 / 2.2 } else { 1.0 },
                js_max(0.0, self.flatten),
                js_max(0.0, js_round(self.levels)),
                js_max(0.0, js_min(1.0, self.shade_low)),
            ],
            [self.tint[0], self.tint[1], self.tint[2], 0.0],
            [
                self.fill[0],
                self.fill[1],
                self.fill[2],
                js_max(0.0, js_min(1.0, self.fill_amount)),
            ],
        ]
    }
}

/// What a source colour texture says about itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SourceTexture {
    /// `_texture._useSRGBBuffer`: sampling decodes it to linear light.
    pub srgb_buffer: bool,
    /// `gammaSpace`.
    pub gamma_space: bool,
}

/// A model mesh's own material, as `flatten` reads it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SourceMaterial {
    /// Which material this is: meshes sharing one share its flat material.
    pub id: u64,
    /// `albedoTexture ?? diffuseTexture`.
    pub texture: Option<SourceTexture>,
    /// `albedoColor` (a PBR material's, white unless set); `None` for a
    /// material without one (a `StandardMaterial`).
    pub albedo_color: Option<[f64; 3]>,
    pub back_face_culling: bool,
}

/// The flat `StandardMaterial` made for a source material (`flatten`).
#[derive(Debug, Clone, PartialEq)]
pub struct FlatMaterial {
    /// The source material's id.
    pub source: u64,
    /// `diffuseColor`: the albedo colour or white. (The bands shade the
    /// texture's colour only, as in SHAG.)
    pub diffuse_color: [f64; 3],
    /// Whether it has the source's colour texture.
    pub texture: bool,
    pub back_face_culling: bool,
    pub bands: FlatBands,
}

/// `ModelSpriteOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ModelSpriteOptions {
    /// Texture size in art pixels.
    pub width: u32,
    pub height: u32,
    /// Art pixels of empty space under the feet (1 when left out).
    pub foot_margin: Option<f64>,
    /// The sprite's options; `units_per_pixel` is the sprite's own.
    pub sprite: LitSpriteOptions,
}

/// The model's root as `update` reads it: `getAbsolutePosition()` and its
/// turn (`rotationQuaternion`, else `rotation.y`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ModelRoot {
    pub position: Vector3,
    pub rotation_y: f64,
    pub rotation_quaternion: Option<Quaternion>,
}

/// `ModelSprite`.
#[derive(Debug, Clone)]
pub struct ModelSprite {
    pub sprite: LitSprite,
    /// The texture's size in art pixels.
    pub width: u32,
    pub height: u32,
    /// World units per art pixel.
    pub units_per_pixel: f64,
    /// Snap the view to this many angles around the model (0 = follow the camera).
    pub directions: f64,
    /// Move the sprite in whole art pixels (as seen), so moving figures do not shimmer.
    pub snap: bool,
    /// `sprite.mesh.scaling.y`: the stretch for a picture captured looking
    /// down.
    pub scale_y: f64,
    body_shown: bool,
    capture_camera: TargetCamera,
    /// The flat materials, in the order they were made (`bands` and
    /// `materials` in SHAG).
    materials: Vec<FlatMaterial>,
    /// Each mesh's flat material.
    meshes: Vec<Option<usize>>,
    foot_margin: f64,
    last_key: String,
    merge_target: bool,
    merge_passes: u32,
    merge_tolerance: f64,
    merge_levels: f64,
    /// The texture renders on the next frame (a render target whose
    /// refresh counter was reset).
    refresh: bool,
}

impl ModelSprite {
    /// `new ModelSprite(name, scene, viewCamera, root, unitsPerPixel,
    /// options)` over the root's meshes, in SHAG's order (the root's child
    /// meshes, then the root if it is a mesh), each with its material.
    #[must_use]
    pub fn new(units_per_pixel: f64, options: &ModelSpriteOptions, meshes: &[Option<SourceMaterial>]) -> Self {
        let mut materials: Vec<FlatMaterial> = Vec::new();
        let meshes = meshes
            .iter()
            .map(|material| {
                material.map(|source| {
                    if let Some(known) = materials.iter().position(|m| m.source == source.id) {
                        return known;
                    }
                    materials.push(Self::flatten(&source));
                    materials.len() - 1
                })
            })
            .collect();
        let mut camera = TargetCamera::new(Vector3::zero());
        camera.min_z = 1.0;
        camera.max_z = 2000.0;
        let mut sprite_options = options.sprite;
        sprite_options.units_per_pixel = units_per_pixel;
        let mut sprite = LitSprite::new(
            FrameSheet {
                frame_width: f64::from(options.width),
                frame_height: f64::from(options.height),
                columns: 1.0,
                rows: 1.0,
            },
            &sprite_options,
        );
        // The texture is drawn upright (row 0 at the top): show it the right way up
        sprite.set_frame(0, 0);
        Self {
            sprite,
            width: options.width,
            height: options.height,
            units_per_pixel,
            directions: 0.0,
            snap: false,
            scale_y: 1.0,
            body_shown: false,
            capture_camera: camera,
            materials,
            meshes,
            foot_margin: options.foot_margin.unwrap_or(1.0),
            last_key: String::new(),
            merge_target: false,
            merge_passes: 0,
            merge_tolerance: 0.0,
            merge_levels: 0.0,
            refresh: true,
        }
    }

    /// `flatten`: the model's own material, drawn flat (its colour texture
    /// only) with banded light.
    fn flatten(source: &SourceMaterial) -> FlatMaterial {
        // glTF colour textures are sRGB; Babylon decodes them to linear light when sampling
        let linear = source.texture.is_some_and(|t| t.srgb_buffer || !t.gamma_space);
        FlatMaterial {
            source: source.id,
            diffuse_color: source.albedo_color.unwrap_or(WHITE),
            texture: source.texture.is_some(),
            back_face_culling: source.back_face_culling,
            bands: FlatBands {
                linear,
                ..FlatBands::default()
            },
        }
    }

    /// The flat materials, in the order they were made.
    #[must_use]
    pub fn materials(&self) -> &[FlatMaterial] {
        &self.materials
    }

    /// Mesh `i`'s flat material (an index into [`Self::materials`]); `None`
    /// for a mesh without a material.
    #[must_use]
    pub fn mesh_material(&self, i: usize) -> Option<usize> {
        self.meshes.get(i).copied().flatten()
    }

    /// How many meshes the model has.
    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// The capture camera.
    #[must_use]
    pub fn capture_camera(&self) -> &TargetCamera {
        &self.capture_camera
    }

    /// The capture camera's view and projection, for the GPU (depth 0..1).
    #[must_use]
    pub fn capture_view_projection(&self) -> Mat4 {
        let view = Mat4::from_cols_array(&self.capture_camera.view_matrix());
        let projection = Mat4::from_cols_array(&self.capture_camera.projection_matrix(true));
        projection * view
    }

    /// The last capture key (`lastKey`).
    #[must_use]
    pub fn key(&self) -> &str {
        &self.last_key
    }

    /// Whether the texture renders on the next frame.
    #[must_use]
    pub fn needs_capture(&self) -> bool {
        self.refresh
    }

    /// `texture.resetRefreshCounter()`: capture again on the next frame.
    pub fn reset_refresh_counter(&mut self) {
        self.refresh = true;
    }

    /// The capture was drawn.
    pub fn mark_captured(&mut self) {
        self.refresh = false;
    }

    /// `set body`: show the model itself in the scene instead of its sprite:
    /// the meshes join the regular layers, shaded by the same flat material
    /// (see [`Self::set_body_look`]), and the sprite's quad leaves them. The
    /// capture still runs, so the quad keeps casting the figure's shadow.
    pub fn set_body(&mut self, on: bool) {
        if on == self.body_shown {
            return;
        }
        self.body_shown = on;
        if !on {
            self.set_body_look(&BodyLook::default());
        }
    }

    /// `get body`.
    #[must_use]
    pub fn body(&self) -> bool {
        self.body_shown
    }

    /// The model meshes' `layerMask`.
    #[must_use]
    pub fn mesh_layer_mask(&self) -> u32 {
        if self.body_shown {
            MODEL_SPRITE_LAYER | SCENE_LAYERS
        } else {
            MODEL_SPRITE_LAYER
        }
    }

    /// The sprite quad's `layerMask`.
    #[must_use]
    pub fn sprite_layer_mask(&self) -> u32 {
        if self.body_shown {
            MODEL_SPRITE_LAYER << 1
        } else {
            SCENE_LAYERS
        }
    }

    /// `setBodyLook`: the flat material's other knobs. `tint` multiplies
    /// the colour (the light at the model, when it is drawn in the scene),
    /// `fill` and `fill_amount` mix a solid colour over the model's own,
    /// `shade_low` is the darkest band's brightness and `key` the direction
    /// towards the light (world space). Left out, each goes back to the
    /// capture's default.
    pub fn set_body_look(&mut self, look: &BodyLook) {
        for band in self.materials.iter_mut().map(|m| &mut m.bands) {
            band.tint = look.tint.unwrap_or(WHITE);
            band.fill = look.fill.unwrap_or(WHITE);
            band.fill_amount = look.fill_amount.unwrap_or(0.0);
            band.shade_low = look.shade_low.unwrap_or(0.55);
            band.key = look.key.unwrap_or(CAPTURE_KEY);
        }
    }

    /// `set bandCount`: light bands on the model (2 or more).
    pub fn set_band_count(&mut self, count: f64) {
        for m in &mut self.materials {
            m.bands.bands = count;
        }
    }

    /// `set flatLevels`: read the model's colours this many mip levels down
    /// (0 = as is), flattening busy textures.
    pub fn set_flat_levels(&mut self, levels: f64) {
        for m in &mut self.materials {
            m.bands.flatten = levels;
        }
    }

    /// `set colorLevels`: snap colours to this many levels per channel (0 = off).
    pub fn set_color_levels(&mut self, levels: f64) {
        for m in &mut self.materials {
            m.bands.levels = levels;
        }
    }

    /// `setMerge`: merge close shades in the capture into flat patches:
    /// `tolerance` is the RGB distance two neighbours may differ by and
    /// still merge (0 = off, about 0.05-0.2 is useful), `passes` how far a
    /// patch can spread (about one pixel per pass), `levels` snaps the
    /// result per channel (0 = off, the default).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn set_merge(&mut self, tolerance: f64, passes: f64, levels: Option<f64>) {
        self.merge_tolerance = js_max(0.0, tolerance);
        self.merge_levels = js_max(0.0, js_round(levels.unwrap_or(0.0)));
        // Passes go there and back between the capture and a scratch target: an even count
        self.merge_passes = if self.merge_tolerance > 0.0 {
            (2.0 * (js_max(1.0, js_min(16.0, js_round(passes))) / 2.0).ceil()) as u32
        } else {
            0
        };
        if self.merge_passes > 0 && !self.merge_target {
            self.merge_target = true;
        } else if self.merge_passes == 0 && self.merge_target {
            self.merge_target = false;
        }
    }

    /// The merge settings: passes, tolerance, levels, and whether the
    /// scratch target exists.
    #[must_use]
    pub fn merge(&self) -> (u32, f64, f64, bool) {
        (
            self.merge_passes,
            self.merge_tolerance,
            self.merge_levels,
            self.merge_target,
        )
    }

    /// `update`: follow the model and capture it if its pose or view
    /// changed. `pose_key` changes when the pose steps (for example the
    /// stepped frame number, as JavaScript writes it); `eye` is the view
    /// camera's `globalPosition`.
    pub fn update(&mut self, pose_key: &str, root: &ModelRoot, eye: Vector3) {
        use std::f64::consts::PI;
        let t = self.units_per_pixel;
        let feet = root.position;
        self.sprite.position = feet;

        // View direction from the camera to the model, optionally snapped around it
        let eye = eye.subtract(feet);
        let mut yaw = js_atan2(eye.x, eye.z);
        if self.directions > 0.0 {
            let step = (PI * 2.0) / self.directions;
            let facing = root
                .rotation_quaternion
                .map_or(root.rotation_y, |q| to_euler_angles(q).y);
            yaw = facing + js_round((yaw - facing) / step) * step;
        }
        let flat = js_hypot(&[eye.x, eye.z]);
        let pitch = js_atan2(eye.y, js_max(1e-3, flat));
        let cos_pitch = js_max(0.2, js_cos(pitch));
        if self.snap {
            // Move in whole art pixels as seen: across the view by t, into it by
            // the ground distance one pixel row covers. Sub-pixel steps would
            // shift which texels land on screen pixels, and the edges would shimmer.
            let view = js_atan2(eye.x, eye.z);
            let rx = js_cos(view);
            let rz = -js_sin(view);
            let across = feet.x * rx + feet.z * rz;
            let depth_step = t / js_max(0.2, js_sin(pitch));
            let deep = -(feet.x * js_sin(view) + feet.z * js_cos(view));
            let da = js_round(across / t) * t - across;
            let dd = js_round(deep / depth_step) * depth_step - deep;
            self.sprite.position.x += rx * da - js_sin(view) * dd;
            self.sprite.position.z += rz * da - js_cos(view) * dd;
        }

        let camera = &mut self.capture_camera;
        let half_w = (f64::from(self.width) * t) / 2.0;
        let half_h = (f64::from(self.height) * t) / 2.0;
        camera.ortho_left = -half_w;
        camera.ortho_right = half_w;
        camera.ortho_top = half_h;
        camera.ortho_bottom = -half_h;
        // Look at the point whose picture lands in the texture's middle, from far along the view
        let to_eye = Vector3::new(js_sin(yaw) * js_cos(pitch), js_sin(pitch), js_cos(yaw) * js_cos(pitch));
        let up = Vector3::new(
            -js_sin(yaw) * js_sin(pitch),
            js_cos(pitch),
            -js_cos(yaw) * js_sin(pitch),
        );
        let centre = feet.add(up.scale(half_h - self.foot_margin * t));
        camera.position = centre.add(to_eye.scale(1000.0));
        camera.up_vector = up;
        camera.set_target(centre);

        // Stand the sprite upright, stretched so the picture keeps its captured size on screen
        self.scale_y = 1.0 / cos_pitch;
        self.sprite.position.y -= (self.foot_margin * t) / cos_pitch;

        let angle = if self.directions > 0.0 {
            js_to_fixed(yaw, 3)
        } else {
            format!("{},{}", js_to_fixed(yaw, 2), js_to_fixed(pitch, 2))
        };
        let key = format!("{pose_key}:{angle}");
        if key != self.last_key {
            self.last_key = key;
            self.reset_refresh_counter();
        }
    }

    /// The quad's world matrix: the sprite's, stretched by `scale_y`.
    #[must_use]
    pub fn world_matrix(&self) -> Matrix {
        let scaling = Vector3::new(if self.sprite.flipped() { -1.0 } else { 1.0 }, self.scale_y, 1.0);
        compose(
            scaling,
            Quaternion::rotation_yaw_pitch_roll(self.sprite.rotation_y(), 0.0, 0.0),
            self.sprite.position,
        )
    }

    /// The sprite for the sprite pipeline, drawn over the capture's
    /// [`ModelSpriteCapture::sheet`]; `None` when hidden or while the body
    /// is shown (the quad has left the regular layers).
    #[must_use]
    pub fn instance(&self) -> Option<SpriteInstance> {
        let sprite = &self.sprite;
        if !sprite.visible || self.body_shown {
            return None;
        }
        let half = sprite.width / 2.0;
        let e = sprite.emissive();
        Some(sprite_instance(
            &self.world_matrix(),
            [e[0], e[1], e[2], 1.0],
            sprite.edges().map(super::sprite_edge_plugin::SpriteEdgeState::uniforms),
            sprite.uvs(),
            [-half, 0.0, half, sprite.height],
        ))
    }

    /// The sprite's glow, stretched with it; `None` without one or while it
    /// is hidden.
    #[must_use]
    pub fn glow_instance(&self) -> Option<SpriteGlowInstance> {
        let glow = self.sprite.glow.as_ref().filter(|g| g.visible())?;
        Some(glow.instance(&self.world_matrix(), self.sprite.pixel_aa))
    }
}

/// `setBodyLook`'s argument: each knob left out goes back to the capture's
/// default.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BodyLook {
    pub tint: Option<[f64; 3]>,
    pub fill: Option<[f64; 3]>,
    pub fill_amount: Option<f64>,
    pub shade_low: Option<f64>,
    pub key: Option<Vector3>,
}

// ---------------------------------------------------------------------------
// GPU

/// A model vertex as the capture draws it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ModelSpriteVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
    joints: [u32; 4],
    weights: [f32; 4],
}

/// One draw's uniforms (`model_sprite.wgsl`'s `Draw`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DrawUniforms {
    view_proj: [[f32; 4]; 4],
    world: [[f32; 4]; 4],
    key: [f32; 4],
    params: [f32; 4],
    tint: [f32; 4],
    fill: [f32; 4],
    flags: [f32; 4],
}

/// `StandardMaterial`'s `alphaCutOff`, used when the colour texture has
/// alpha (a glTF `MASK` or `BLEND` material).
pub const ALPHA_CUT_OFF: f32 = 0.4;

/// One mesh of a model, uploaded for its sprite's capture.
pub struct ModelSpriteMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    texture: Option<wgpu::BindGroup>,
    alpha_test: bool,
    skinned: bool,
}

/// A mesh of the model drawn this frame.
#[derive(Clone, Copy)]
pub struct ModelSpritePart<'a> {
    pub mesh: &'a ModelSpriteMesh,
    /// The mesh's index in the list given to [`ModelSprite::new`]: its
    /// flat material.
    pub index: usize,
    pub world: Mat4,
    /// A skinned mesh's first joint in the frame's palette.
    pub skin: Option<u32>,
}

/// The capture's pipelines: the flat model material, the merge and the
/// mipmaps, and the body's in the scene's format when asked for.
pub struct ModelSpritePipelines {
    draw_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    merge_layout: wgpu::BindGroupLayout,
    mip_layout: wgpu::BindGroupLayout,
    /// [cull back][mirrored]
    capture: [[wgpu::RenderPipeline; 2]; 2],
    body: Option<[[wgpu::RenderPipeline; 2]; 2]>,
    merge: wgpu::RenderPipeline,
    mip: wgpu::RenderPipeline,
    white: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    /// `minUniformBufferOffsetAlignment`, the stride of draw uniforms.
    stride: u64,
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

fn load_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn model_pipeline(
    gpu: &Gpu,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    cull: bool,
    mirrored: bool,
) -> wgpu::RenderPipeline {
    let attributes = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4, 4 => Uint32x4, 5 => Float32x4
    ];
    gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("model sprite"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_model"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<ModelSpriteVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            // As the model renderer: glTF's counter-clockwise front, seen
            // through Babylon's left-handed view, turns clockwise on screen;
            // a mirroring world matrix flips it.
            front_face: if mirrored {
                wgpu::FrontFace::Ccw
            } else {
                wgpu::FrontFace::Cw
            },
            cull_mode: cull.then_some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_model"),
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
}

fn full_screen_pipeline(
    gpu: &Gpu,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::RenderPipeline {
    let pipeline_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_full"),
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
            // ALPHA_DISABLE
            targets: &[Some(wgpu::ColorTargetState {
                format: CAPTURE_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl ModelSpritePipelines {
    /// The capture's pipelines; with `body_format`, the body's too, drawing
    /// into that format (the HDR target's) over the scene's depth.
    #[must_use]
    pub fn new(gpu: &Gpu, body_format: Option<wgpu::TextureFormat>) -> Self {
        let device = &gpu.device;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model sprite draw"),
            entries: &[
                uniform_entry(0, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model sprite texture"),
            entries: &[texture_entry(0, wgpu::TextureViewDimension::D2), sampler_entry(1)],
        });
        let merge_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model sprite merge"),
            entries: &[load_entry(0), uniform_entry(1, false)],
        });
        let mip_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model sprite mip"),
            entries: &[load_entry(2)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("model sprite"),
            bind_group_layouts: &[Some(&draw_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("model sprite"),
            source: wgpu::ShaderSource::Wgsl(MODEL_WGSL.into()),
        });
        let merge_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("model sprite merge"),
            source: wgpu::ShaderSource::Wgsl(MERGE_WGSL.into()),
        });
        let set = |format| {
            [false, true]
                .map(|cull| [false, true].map(|mirrored| model_pipeline(gpu, &layout, &shader, format, cull, mirrored)))
        };
        let capture = set(CAPTURE_FORMAT);
        let body = body_format.map(set);
        let merge = full_screen_pipeline(gpu, "model sprite merge", &merge_layout, &merge_shader, "fs_merge");
        let mip = full_screen_pipeline(gpu, "model sprite mip", &mip_layout, &merge_shader, "fs_mip");
        // A material's colour texture: Babylon's default trilinear, repeat.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("model sprite texture"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let white_texture = upload_image(gpu, "model sprite white", &Rgba8Image::white(), false);
        let white = texture_bind_group(gpu, &texture_layout, &white_texture, &sampler);
        let stride = u64::from(device.limits().min_uniform_buffer_offset_alignment)
            .max(std::mem::size_of::<DrawUniforms>() as u64)
            .next_multiple_of(u64::from(device.limits().min_uniform_buffer_offset_alignment));
        Self {
            draw_layout,
            texture_layout,
            merge_layout,
            mip_layout,
            capture,
            body,
            merge,
            mip,
            white,
            sampler,
            stride,
        }
    }

    /// Uploads one mesh of a model with its colour texture (RGBA8, row 0 at
    /// the top). `srgb` uploads it as an sRGB texture, which sampling
    /// decodes to linear light (`SourceTexture::srgb_buffer`); `alpha_test`
    /// cuts texels below [`ALPHA_CUT_OFF`] (a texture with alpha). A mesh
    /// with joints is skinned by its part's palette.
    ///
    /// # Errors
    /// When the mesh's streams differ in length or its indices are not
    /// triangles of its vertices.
    pub fn upload_mesh(
        &self,
        gpu: &Gpu,
        mesh: &MeshData,
        texture: Option<&Rgba8Image>,
        srgb: bool,
        alpha_test: bool,
    ) -> Result<ModelSpriteMesh, &'static str> {
        let n = mesh.positions.len();
        if [mesh.normals.len(), mesh.uvs.len(), mesh.colors.len()]
            .iter()
            .any(|&len| len != 0 && len != n)
            || mesh.joints.len() != mesh.weights.len()
            || (!mesh.joints.is_empty() && mesh.joints.len() != n)
        {
            return Err("mesh streams differ in length");
        }
        if !mesh.indices.len().is_multiple_of(3) || mesh.indices.iter().any(|&i| i as usize >= n) {
            return Err("mesh indices are not triangles of its vertices");
        }
        let vertices: Vec<ModelSpriteVertex> = (0..n)
            .map(|i| ModelSpriteVertex {
                position: mesh.positions[i],
                normal: mesh.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                uv: mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                color: mesh.colors.get(i).copied().unwrap_or([1.0; 4]),
                joints: mesh.joints.get(i).copied().unwrap_or([0; 4]),
                weights: mesh.weights.get(i).copied().unwrap_or([0.0; 4]),
            })
            .collect();
        let device = &gpu.device;
        let vertex_bytes: &[u8] = if vertices.is_empty() {
            &[0; std::mem::size_of::<ModelSpriteVertex>()]
        } else {
            bytemuck::cast_slice(&vertices)
        };
        let index_bytes: &[u8] = if mesh.indices.is_empty() {
            &[0; 4]
        } else {
            bytemuck::cast_slice(&mesh.indices)
        };
        let texture = texture.map(|image| {
            let uploaded = upload_image(gpu, "model sprite mesh texture", image, srgb);
            texture_bind_group(gpu, &self.texture_layout, &uploaded, &self.sampler)
        });
        Ok(ModelSpriteMesh {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model sprite vertices"),
                contents: vertex_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model sprite indices"),
                contents: index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            }),
            index_count: mesh.indices.len() as u32,
            texture,
            alpha_test,
            skinned: !mesh.joints.is_empty(),
        })
    }
}

/// An image with its mipmaps, as Babylon's textures have them.
fn upload_image(gpu: &Gpu, label: &str, image: &Rgba8Image, srgb: bool) -> wgpu::Texture {
    let levels = mip_chain(image);
    gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: image.width.max(1),
                height: image.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if srgb {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &levels
            .iter()
            .flat_map(|l| l.pixels.iter().copied())
            .collect::<Vec<u8>>(),
    )
}

fn texture_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("model sprite texture"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// A frame's draws of a model: their uniforms and the joint palette.
struct Draws {
    uniforms: wgpu::Buffer,
    joints: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    /// Per draw: its uniform offset, mesh, pipeline (cull, mirrored).
    list: Vec<(u32, usize, bool, bool)>,
}

#[allow(clippy::cast_possible_truncation)]
fn f32s<const N: usize>(v: [f64; N]) -> [f32; N] {
    v.map(|x| x as f32)
}

impl Draws {
    fn new(gpu: &Gpu) -> Self {
        let empty = |label, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 256,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            uniforms: empty("model sprite draws", wgpu::BufferUsages::UNIFORM),
            joints: empty("model sprite joints", wgpu::BufferUsages::STORAGE),
            bind_group: None,
            list: Vec::new(),
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn prepare(
        &mut self,
        gpu: &Gpu,
        pipelines: &ModelSpritePipelines,
        sprite: &ModelSprite,
        view_proj: Mat4,
        parts: &[ModelSpritePart<'_>],
        joints: &[Mat4],
    ) {
        let stride = pipelines.stride as usize;
        let mut bytes = vec![0u8; (stride * parts.len()).max(256)];
        self.list.clear();
        let default_bands = FlatBands::default();
        for (i, part) in parts.iter().enumerate() {
            let material = sprite.mesh_material(part.index).map(|m| &sprite.materials[m]);
            let bands = material.map_or(&default_bands, |m| &m.bands);
            let [key, params, tint, fill] = bands.uniforms().map(f32s);
            let skin = part.skin.filter(|_| part.mesh.skinned);
            let uniforms = DrawUniforms {
                view_proj: view_proj.to_cols_array_2d(),
                world: part.world.to_cols_array_2d(),
                key,
                params,
                tint,
                fill,
                flags: [
                    if material.is_some_and(|m| m.texture) && part.mesh.texture.is_some() {
                        1.0
                    } else {
                        0.0
                    },
                    if part.mesh.alpha_test { ALPHA_CUT_OFF } else { 0.0 },
                    if skin.is_some() { 1.0 } else { 0.0 },
                    skin.unwrap_or(0) as f32,
                ],
            };
            bytes[i * stride..i * stride + std::mem::size_of::<DrawUniforms>()]
                .copy_from_slice(bytemuck::bytes_of(&uniforms));
            let cull = material.is_none_or(|m| m.back_face_culling);
            self.list
                .push(((i * stride) as u32, i, cull, part.world.determinant() < 0.0));
        }
        let joint_bytes: Vec<u8> = if joints.is_empty() {
            vec![0; 64]
        } else {
            bytemuck::cast_slice(&joints.iter().map(Mat4::to_cols_array).collect::<Vec<_>>()).to_vec()
        };
        let mut grown = false;
        for (buffer, data, usage, label) in [
            (
                &mut self.uniforms,
                &bytes,
                wgpu::BufferUsages::UNIFORM,
                "model sprite draws",
            ),
            (
                &mut self.joints,
                &joint_bytes,
                wgpu::BufferUsages::STORAGE,
                "model sprite joints",
            ),
        ] {
            if data.len() as u64 > buffer.size() {
                *buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (data.len() as u64).next_power_of_two(),
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                grown = true;
            }
            gpu.queue.write_buffer(buffer, 0, data);
        }
        if grown || self.bind_group.is_none() {
            self.bind_group = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model sprite draws"),
                layout: &pipelines.draw_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.uniforms,
                            offset: 0,
                            size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniforms>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.joints.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &ModelSpritePipelines,
        set: &[[wgpu::RenderPipeline; 2]; 2],
        parts: &[ModelSpritePart<'_>],
    ) {
        let Some(bind_group) = &self.bind_group else { return };
        for &(offset, i, cull, mirrored) in &self.list {
            let Some(part) = parts.get(i) else { continue };
            let mesh = part.mesh;
            if mesh.index_count == 0 {
                continue;
            }
            pass.set_pipeline(&set[usize::from(cull)][usize::from(mirrored)]);
            pass.set_bind_group(0, bind_group, &[offset]);
            pass.set_bind_group(1, mesh.texture.as_ref().unwrap_or(&pipelines.white), &[]);
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }
}

/// A model sprite's texture (`texture`, a `RenderTargetTexture` with
/// mipmaps, sampled nearest with linear mip blending and clamped), its depth,
/// the merge's scratch target, and the sheet the sprite pipelines draw the
/// sprite with.
pub struct ModelSpriteCapture {
    texture: wgpu::Texture,
    /// One view per mip level.
    levels: Vec<wgpu::TextureView>,
    depth: wgpu::TextureView,
    scratch: Option<(wgpu::Texture, wgpu::TextureView)>,
    merge_settings: wgpu::Buffer,
    draws: Draws,
    /// The capture as the sprite's sheet: bind it with
    /// [`SpriteDrawList::draw_opaque`](super::sprite_materials::SpriteDrawList::draw_opaque).
    pub sheet: SpriteSheetTexture,
}

fn size(width: u32, height: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: width.max(1),
        height: height.max(1),
        depth_or_array_layers: 1,
    }
}

impl ModelSpriteCapture {
    /// The texture for `sprite`, `width` × `height` art pixels, cleared.
    #[must_use]
    pub fn new(gpu: &Gpu, sprite_pipelines: &SpritePipelines, sprite: &ModelSprite) -> Self {
        let device = &gpu.device;
        let extent = size(sprite.width, sprite.height);
        let mip_level_count = extent.max_mips(wgpu::TextureDimension::D2);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("model sprite"),
            size: extent,
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CAPTURE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let levels = (0..mip_level_count)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("model sprite depth"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        // TEXTURE_NEAREST_NEAREST_MIPLINEAR, clamped: Babylon only clamps a
        // render target made with plain nearest sampling, and wrapping let
        // the feet row bleed in as a line above the head.
        let sampler = |label, filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            })
        };
        let nearest = sampler("model sprite nearest", wgpu::FilterMode::Nearest);
        let smooth = sampler("model sprite trilinear", wgpu::FilterMode::Linear);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model sprite sheet"),
            layout: &sprite_pipelines.sheet_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&nearest),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&smooth),
                },
            ],
        });
        let merge_settings = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("model sprite merge"),
            size: 512,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            texture,
            levels,
            depth,
            scratch: None,
            merge_settings,
            draws: Draws::new(gpu),
            sheet: SpriteSheetTexture {
                bind_group,
                width: sprite.width,
                height: sprite.height,
            },
        }
    }

    /// The capture's texture (mip 0 is the picture, row 0 at the top).
    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Draws the model into the texture when the sprite asks for it
    /// ([`ModelSprite::needs_capture`]), runs the merge passes and makes
    /// the mipmaps; `parts` are the model's meshes this frame and `joints`
    /// the palette their skins index. Returns whether it drew.
    pub fn capture(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &ModelSpritePipelines,
        sprite: &mut ModelSprite,
        parts: &[ModelSpritePart<'_>],
        joints: &[Mat4],
    ) -> bool {
        // The scratch target follows the merge settings, as `setMerge` makes and disposes it
        let (passes, tolerance, levels, scratch) = sprite.merge();
        if scratch && self.scratch.is_none() {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("model sprite merge"),
                size: size(sprite.width, sprite.height),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: CAPTURE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.scratch = Some((texture, view));
        } else if !scratch {
            self.scratch = None;
        }
        if !sprite.needs_capture() {
            return false;
        }
        sprite.mark_captured();
        self.draws
            .prepare(gpu, pipelines, sprite, sprite.capture_view_projection(), parts, joints);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("model sprite capture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.levels[0],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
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
            self.draws.draw(&mut pass, pipelines, &pipelines.capture, parts);
        }
        if let Some((_, scratch)) = &self.scratch
            && passes > 0
        {
            self.merge(gpu, encoder, pipelines, scratch, passes, tolerance, levels);
        }
        self.mipmaps(gpu, encoder, pipelines);
        true
    }

    /// `merge`: the passes, there and back between the capture and the
    /// scratch target; only the last snaps to `levels`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn merge(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &ModelSpritePipelines,
        scratch: &wgpu::TextureView,
        passes: u32,
        tolerance: f64,
        levels: f64,
    ) {
        let settings = |levels: f64| [tolerance as f32, levels as f32, 0.0, 0.0];
        gpu.queue
            .write_buffer(&self.merge_settings, 0, bytemuck::cast_slice(&settings(0.0)));
        gpu.queue
            .write_buffer(&self.merge_settings, 256, bytemuck::cast_slice(&settings(levels)));
        for i in 0..passes {
            let (source, target) = if i % 2 == 0 {
                (&self.levels[0], scratch)
            } else {
                (scratch, &self.levels[0])
            };
            let offset = if i == passes - 1 { 256 } else { 0 };
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model sprite merge"),
                layout: &pipelines.merge_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.merge_settings,
                            offset,
                            size: wgpu::BufferSize::new(16),
                        }),
                    },
                ],
            });
            full_screen(encoder, "model sprite merge", target, &pipelines.merge, &bind_group);
        }
    }

    /// `engine.generateMipmaps`: each level from the one above.
    fn mipmaps(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, pipelines: &ModelSpritePipelines) {
        for level in 1..self.levels.len() {
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model sprite mip"),
                layout: &pipelines.mip_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.levels[level - 1]),
                }],
            });
            full_screen(
                encoder,
                "model sprite mip",
                &self.levels[level],
                &pipelines.mip,
                &bind_group,
            );
        }
    }
}

fn full_screen(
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

/// The model drawn in the scene with its flat material while the body is
/// shown ([`ModelSprite::set_body`]); needs pipelines made with a body
/// format.
pub struct ModelSpriteBody {
    draws: Draws,
}

impl ModelSpriteBody {
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        Self { draws: Draws::new(gpu) }
    }

    /// The frame's draws, seen by the scene's camera; nothing while the
    /// body is not shown.
    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        pipelines: &ModelSpritePipelines,
        sprite: &ModelSprite,
        view_proj: Mat4,
        parts: &[ModelSpritePart<'_>],
        joints: &[Mat4],
    ) {
        if sprite.body() {
            self.draws.prepare(gpu, pipelines, sprite, view_proj, parts, joints);
        } else {
            self.draws.list.clear();
        }
    }

    /// Draws the body in the scene's pass (opaque, with the world's opaque
    /// surfaces), with the parts given to [`Self::prepare`].
    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &ModelSpritePipelines,
        parts: &[ModelSpritePart<'_>],
    ) {
        if let Some(set) = &pipelines.body {
            self.draws.draw(pass, pipelines, set, parts);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::camera::Camera;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, begin_main_pass, output_texture, read_back};
    use crate::sprites::lit_sprite::SpriteLightContext;
    use crate::sprites::sprite_materials::SpriteDrawList;

    /// A box `w` × `h` × `w` standing on the origin: red on its top half,
    /// green below, as two flat colours in vertex colours.
    fn post(w: f32, h: f32) -> MeshData {
        let mut mesh = MeshData::default();
        let x = w / 2.0;
        // Faces: +Z, -Z, +X, -X, +Y, each as two quads (lower and upper half).
        let faces: [([f32; 3], [f32; 3], [f32; 3]); 4] = [
            ([0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 0.0, x]),
            ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -x]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [x, 0.0, 0.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [-x, 0.0, 0.0]),
        ];
        for (normal, side, centre) in faces {
            for (y0, y1, color) in [(0.0, h / 2.0, [0.0, 1.0, 0.0, 1.0]), (h / 2.0, h, [1.0, 0.0, 0.0, 1.0])] {
                let base = mesh.positions.len() as u32;
                for (s, y) in [(-x, y0), (x, y0), (x, y1), (-x, y1)] {
                    mesh.positions
                        .push([centre[0] + side[0] * s, y, centre[2] + side[2] * s]);
                    mesh.normals.push(normal);
                    mesh.colors.push(color);
                }
                // Both windings, so the test does not depend on the front face.
                mesh.indices
                    .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
                mesh.indices
                    .extend([base, base + 2, base + 1, base, base + 3, base + 2]);
            }
        }
        mesh
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_model_sprite_captures_its_model_and_shows_it_upright() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = (32u32, 48u32);
        let material = SourceMaterial {
            id: 1,
            texture: None,
            albedo_color: None,
            back_face_culling: false,
        };
        let mut sprite = ModelSprite::new(
            0.05,
            &ModelSpriteOptions {
                width: w,
                height: h,
                foot_margin: None,
                sprite: LitSpriteOptions::default(),
            },
            &[Some(material)],
        );
        let pipelines = ModelSpritePipelines::new(&gpu, None);
        let sprite_pipelines = SpritePipelines::new(&gpu, OFFSCREEN_FORMAT);
        let mesh = pipelines
            .upload_mesh(&gpu, &post(0.6, 1.8), None, false, false)
            .expect("mesh");
        let mut capture = ModelSpriteCapture::new(&gpu, &sprite_pipelines, &sprite);
        let root = ModelRoot::default();
        let eye = Vector3::new(0.0, 0.0, -6.0);
        sprite.update("0", &root, eye);
        assert!(sprite.needs_capture());
        sprite.set_merge(0.1, 2.0, None);
        let parts = [ModelSpritePart {
            mesh: &mesh,
            index: 0,
            world: Mat4::IDENTITY,
            skin: None,
        }];

        // The capture alone: red over green, upright, transparent around.
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        assert!(capture.capture(&gpu, &mut encoder, &pipelines, &mut sprite, &parts, &[]));
        let picture = read_back(&gpu, encoder, capture.texture(), w, h);
        let at = |x: u32, y: u32| &picture[((y * w + x) * 4) as usize..][..4];
        let rows =
            |pred: &dyn Fn(&[u8]) -> bool| (0..h).filter(|&y| (0..w).any(|x| pred(at(x, y)))).collect::<Vec<_>>();
        let red = rows(&|p| p[3] == 255 && p[0] > 100 && p[1] < 40);
        let green = rows(&|p| p[3] == 255 && p[1] > 100 && p[0] < 40);
        assert!(red.len() > 5 && green.len() > 5, "red {red:?} green {green:?}");
        assert!(red.iter().max() < green.iter().min(), "red above green");
        assert_eq!(at(0, 0)[3], 0, "clear around the model");
        // Seen level, the feet stand one art pixel (the foot margin) above
        // the bottom.
        assert_eq!(*green.iter().max().unwrap(), h - 2, "feet row");
        // Nothing changed: no capture.
        sprite.update("0", &root, eye);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        assert!(!capture.capture(&gpu, &mut encoder, &pipelines, &mut sprite, &parts, &[]));
        gpu.queue.submit([encoder.finish()]);

        // The sprite in the scene shows the capture the right way up.
        let grid = |_| None;
        let mut random = || 0.5;
        let mut ctx = SpriteLightContext {
            keep_hue: false,
            grid: &grid,
            occlusion: None,
            dt: 0.016,
            random: &mut random,
        };
        sprite.sprite.update_lighting(eye, &mut ctx);
        let (sw, sh) = (64u32, 64u32);
        let camera = Camera {
            position: glam::Vec3::new(0.0, 1.0, -4.0),
            ..Camera::default()
        };
        sprite_pipelines.prepare(&gpu, camera.view_projection(1.0));
        let out = output_texture(&gpu, sw, sh);
        let view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("test depth"),
                size: size(sw, sh),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut list = SpriteDrawList::new();
        list.sprites.extend(sprite.instance());
        list.upload(&gpu);
        {
            let mut pass = begin_main_pass(&mut encoder, &view, &depth, wgpu::Color::BLACK);
            list.draw_opaque(&mut pass, &sprite_pipelines, &capture.sheet);
        }
        let shown = read_back(&gpu, encoder, &out, sw, sh);
        let at = |x: u32, y: u32| &shown[((y * sw + x) * 4) as usize..][..4];
        let rows =
            |pred: &dyn Fn(&[u8]) -> bool| (0..sh).filter(|&y| (0..sw).any(|x| pred(at(x, y)))).collect::<Vec<_>>();
        let red = rows(&|p| p[0] > 60 && p[1] < 30);
        let green = rows(&|p| p[1] > 60 && p[0] < 30);
        assert!(!red.is_empty() && !green.is_empty(), "red {red:?} green {green:?}");
        assert!(red.iter().max() < green.iter().min(), "upright on screen");

        // Shown as its body, the sprite leaves the scene.
        sprite.set_body(true);
        assert!(sprite.instance().is_none());
    }
}
