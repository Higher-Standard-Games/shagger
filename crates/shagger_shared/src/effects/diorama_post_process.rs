//! Port of SHAG `src/engine/effects/DioramaPostProcess.ts`, the parts that
//! need no GPU: [`DioramaPostProcessSettings`], [`DEFAULT_PASS_SETTINGS`] and
//! the uniform values its `onApply` sets ([`diorama_uniforms`]). The pass
//! itself is the engine's `effects::diorama_post_process`.
//!
//! What changed: the settings' textures (`lutTextures`, `shadeMap`) live on
//! the engine's pass, not here; [`DioramaFrame`] says which of them are
//! bound and ready.

use super::grade_profiles::{GradeState, neutral_grade};
use crate::js::{js_max, js_min, js_pow, js_tan};
use crate::lighting::pixel_cone_light::{
    ConeLightSettings, ConeLightUniforms, DEFAULT_CONE_LIGHT, cone_light_uniforms, normalize_to_new,
};

/// `[r, g, b]`, linear.
pub type Rgb = [f64; 3];

/// `DioramaPostProcessSettings`.
#[derive(Debug, Clone, PartialEq)]
pub struct DioramaPostProcessSettings {
    /// Maximum blur radius in pixels at 720 lines (scaled with the screen). 0 turns depth of field off.
    pub blur: f64,
    /// Depth of field samples per pixel, 4 to 32: fewer is cheaper and a little grainier.
    pub taps: f64,
    /// Half width of the sharp band, as a share of the focus distance.
    pub focus_band: f64,
    /// Distance from the band's edge to full blur, as a share of the focus distance.
    pub falloff: f64,
    /// Mist density per focus distance behind the start; 0 turns it off.
    pub mist_density: f64,
    /// Where mist starts, as a share of the focus distance.
    pub mist_start: f64,
    /// Most mist a pixel can get (0..1).
    pub mist_max: f64,
    pub mist_color: Rgb,
    /// How much of the most mist the sky gets (0 keeps the sky clear).
    pub sky_mist: f64,
    pub saturation: f64,
    /// Split tone strength: cool shadows, warm highlights (0 = none).
    pub split_tone: f64,
    /// Contrast around mid grey: 1 = none, above 1 deepens shadows and lifts highlights.
    pub contrast: f64,
    /// Blur in front of the focus grows this much faster than behind it.
    pub near_blur: f64,
    /// Split tone colours for dark and bright pixels.
    pub shadow_tint: Rgb,
    pub highlight_tint: Rgb,
    /// Height haze amount (0 = off).
    pub haze_amount: f64,
    /// World height where the haze is thickest.
    pub haze_base: f64,
    /// Height over which the haze thins to a third, world units.
    pub haze_height: f64,
    /// How fast the haze builds with distance, per focus distance.
    pub haze_distance: f64,
    pub haze_color: Rgb,
    /// Direction the sunlight travels (pointing down), for the haze's glow towards the sun.
    pub sun_direction: [f64; 3],
    /// How much brighter and thicker the haze gets looking towards the sun.
    pub sun_glow: f64,
    /// Depth ranges (sharp band, falloff, mist and haze build-up) are shares
    /// of the focus distance times this. Passing tan(fov/2) / tan(reference/2)
    /// keeps the ranges the same in world units when the lens changes.
    pub lens: f64,
    /// Film grain strength (0 = off).
    pub grain: f64,
    /// Unsharp mask on the in-focus picture (0 = off).
    pub sharpen: f64,
    /// The blended mood grade (see `grade_profiles`); neutral when `None`.
    pub grade: Option<GradeState>,
    /// Vignette: how much of the tint applies at the edges (0..1), inner and
    /// outer radius (1 = edge middle), roundness (1 = circle), and the tint
    /// the picture is multiplied by there (never black, so edges keep detail).
    pub vignette: f64,
    pub vignette_inner: f64,
    pub vignette_outer: f64,
    pub vignette_roundness: f64,
    pub vignette_color: Rgb,
    /// Extra blur towards the vignette's edges, as a share of `blur` (0 = none).
    pub edge_blur: f64,
    /// Spotlight on a box of ground, for a stage such as a fight board (0 = off).
    /// Outside the box the picture keeps `spot_dim` of its brightness and
    /// `spot_saturation` of its colour, takes `spot_tint` and blurs by
    /// `spot_blur` (a share of `blur`); inside it is multiplied by
    /// `spot_gain`. Anything higher than `spot_top` counts as outside.
    pub spot: f64,
    /// World x and z of the box's centre (y unused).
    pub spot_centre: [f64; 3],
    /// Half the box's size along world x and z.
    pub spot_half_x: f64,
    pub spot_half_z: f64,
    /// Soft edge, world units.
    pub spot_soft: f64,
    /// World height above which counts as outside, and its softness.
    pub spot_top: f64,
    pub spot_top_soft: f64,
    pub spot_dim: f64,
    pub spot_saturation: f64,
    pub spot_blur: f64,
    pub spot_gain: f64,
    pub spot_tint: Rgb,
    /// Shade field over a box of ground: how much applies (0 = off), the
    /// field's corner and size in world x and z, the height above which
    /// nothing is shaded, what the dark keeps (brightness, tint) and what the
    /// unseen keeps (brightness, saturation). The field texture is the pass's.
    pub shade: f64,
    pub shade_origin_x: f64,
    pub shade_origin_z: f64,
    pub shade_size_x: f64,
    pub shade_size_z: f64,
    pub shade_top: f64,
    pub shade_dark: f64,
    pub shade_dark_tint: Rgb,
    pub shade_fog: f64,
    pub shade_fog_saturation: f64,
    /// A hand-held cone light (`pixel_cone_light`); off while its strength is 0.
    pub cone: ConeLightSettings,
}

/// `DEFAULT_PASS_SETTINGS`.
pub const DEFAULT_PASS_SETTINGS: DioramaPostProcessSettings = DioramaPostProcessSettings {
    blur: 7.0,
    taps: 32.0,
    focus_band: 0.06,
    falloff: 0.3,
    mist_density: 0.6,
    mist_start: 1.0,
    mist_max: 0.45,
    mist_color: [0.78, 0.84, 0.92],
    sky_mist: 1.0,
    saturation: 1.15,
    split_tone: 0.6,
    contrast: 1.0,
    near_blur: 1.0,
    shadow_tint: [0.92, 0.97, 1.08],
    highlight_tint: [1.07, 1.0, 0.9],
    haze_amount: 0.0,
    haze_base: 0.0,
    haze_height: 60.0,
    haze_distance: 1.0,
    haze_color: [0.9, 0.86, 0.78],
    sun_direction: [0.0, -1.0, 0.0],
    sun_glow: 1.0,
    lens: 1.0,
    grain: 0.0,
    sharpen: 0.0,
    grade: None,
    vignette: 0.0,
    vignette_inner: 0.6,
    vignette_outer: 1.5,
    vignette_roundness: 0.3,
    vignette_color: [0.32, 0.27, 0.24],
    edge_blur: 0.0,
    spot: 0.0,
    spot_centre: [0.0; 3],
    spot_half_x: 240.0,
    spot_half_z: 240.0,
    spot_soft: 96.0,
    spot_top: 1e6,
    spot_top_soft: 64.0,
    spot_dim: 0.35,
    spot_saturation: 0.25,
    spot_blur: 0.6,
    spot_gain: 1.0,
    spot_tint: [0.85, 0.9, 1.05],
    shade: 0.0,
    shade_origin_x: 0.0,
    shade_origin_z: 0.0,
    shade_size_x: 1.0,
    shade_size_z: 1.0,
    shade_top: 1e6,
    shade_dark: 0.1,
    shade_dark_tint: [0.6, 0.72, 1.0],
    shade_fog: 0.015,
    shade_fog_saturation: 0.0,
    cone: DEFAULT_CONE_LIGHT,
};

impl Default for DioramaPostProcessSettings {
    fn default() -> Self {
        DEFAULT_PASS_SETTINGS
    }
}

/// What `onApply` reads besides the settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DioramaFrame {
    /// `focusDistance()`: camera-space distance to keep sharp.
    pub focus_distance: f64,
    /// The pass's size in pixels.
    pub width: f64,
    pub height: f64,
    /// The camera's vertical field of view (radians) and far plane.
    pub fov: f64,
    pub far: f64,
    /// Extra depth is bound, the lookup tables are ready, the shade field is ready.
    pub extra_depth: bool,
    pub luts_ready: [bool; 2],
    pub shade_ready: bool,
    /// The grain's frame seed (`frame`, already advanced).
    pub frame: f64,
}

/// The uniforms `onApply` sets, but the matrices (`invView`, `coneView`) and textures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DioramaUniforms {
    pub texel_size: [f64; 2],
    pub focus: [f64; 4],
    pub max_blur: f64,
    pub dof_taps: f64,
    pub mist_color: Rgb,
    pub mist: [f64; 3],
    pub grade: [f64; 2],
    pub shape: [f64; 2],
    pub shadow_tint: Rgb,
    pub sky_mist: f64,
    pub highlight_tint: Rgb,
    pub use_extra_depth: f64,
    pub haze: [f64; 4],
    pub haze_color: Rgb,
    pub sun_glow: [f64; 4],
    pub view_scale: [f64; 2],
    pub grade_r: Rgb,
    pub grade_g: Rgb,
    pub grade_b: Rgb,
    pub grade_lift: Rgb,
    pub grade_gamma_inv: Rgb,
    pub grade_gain: Rgb,
    pub grade_tint: Rgb,
    pub grade_shape: Rgb,
    pub vignette: [f64; 4],
    pub vignette_color: Rgb,
    pub edge_blur: f64,
    pub spot: [f64; 4],
    pub spot_box: [f64; 4],
    pub spot_edge: [f64; 3],
    pub spot_look: [f64; 4],
    pub spot_tint: Rgb,
    pub shade: [f64; 4],
    pub shade_box: [f64; 4],
    pub shade_tint: [f64; 4],
    pub aspect: f64,
    pub lut_amounts: [f64; 2],
    pub grain: [f64; 2],
    pub sharpen: f64,
    pub cone: ConeLightUniforms,
}

/// `camera.fov || 0.8`, `camera.maxZ || 1e6`: 0 and NaN take the default.
fn or(x: f64, default: f64) -> f64 {
    if x == 0.0 || x.is_nan() { default } else { x }
}

/// `onApply`'s numbers.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn diorama_uniforms(s: &DioramaPostProcessSettings, frame: &DioramaFrame) -> DioramaUniforms {
    let f = js_max(1.0, frame.focus_distance);
    let (width, height) = (frame.width, frame.height);
    // The ranges, in world units, scaled by the lens
    let r = f * js_max(0.01, s.lens);
    let to_sun = normalize_to_new(s.sun_direction).map(|c| -c);
    let tan_y = js_tan(or(frame.fov, 0.8) / 2.0);
    let neutral = neutral_grade();
    let g = s.grade.as_ref().unwrap_or(&neutral);
    let m = g.matrix;
    let inv = |x: f64| 1.0 / js_max(0.05, x);
    // The profile's vignette adds to the base one and pulls its colour
    let extra = js_max(0.0, g.vignette);
    let total = js_max(0.0, s.vignette) + extra;
    let share = if total > 0.0 { extra / total } else { 0.0 };
    let vc = s.vignette_color;
    let amount = |i: usize| g.luts.get(i).map_or(0.0, |l| l.amount);
    DioramaUniforms {
        texel_size: [1.0 / width, 1.0 / height],
        focus: [f, s.focus_band * r, js_max(1.0, s.falloff * r), or(frame.far, 1e6)],
        max_blur: js_max(0.0, s.blur) * (height / 720.0),
        dof_taps: s.taps,
        mist_color: s.mist_color,
        // The shader divides mist and haze build-up by the focus distance: hand it the lens-scaled range instead
        mist: [
            js_max(0.0, s.mist_density) * (f / r),
            f - (1.0 - s.mist_start) * r,
            js_min(1.0, js_max(0.0, s.mist_max)),
        ],
        grade: [s.saturation, s.split_tone],
        shape: [js_max(0.1, s.contrast), js_max(0.0, s.near_blur)],
        shadow_tint: s.shadow_tint,
        sky_mist: js_max(0.0, s.sky_mist),
        highlight_tint: s.highlight_tint,
        use_extra_depth: if frame.extra_depth { 1.0 } else { 0.0 },
        haze: [
            js_max(0.0, s.haze_amount),
            s.haze_base,
            s.haze_height,
            js_max(0.0, s.haze_distance) * (f / r),
        ],
        haze_color: s.haze_color,
        sun_glow: [to_sun[0], to_sun[1], to_sun[2], js_max(0.0, s.sun_glow)],
        view_scale: [tan_y * (width / height), tan_y],
        grade_r: [m[0], m[1], m[2]],
        grade_g: [m[3], m[4], m[5]],
        grade_b: [m[6], m[7], m[8]],
        grade_lift: g.lift,
        grade_gamma_inv: g.gamma.map(inv),
        grade_gain: g.gain,
        grade_tint: g.tint,
        grade_shape: [
            js_max(0.0, g.saturation),
            js_max(0.1, g.contrast),
            js_pow(2.0, g.exposure),
        ],
        vignette: [total, s.vignette_inner, s.vignette_outer, s.vignette_roundness],
        vignette_color: [
            vc[0] + (g.vignette_color[0] - vc[0]) * share,
            vc[1] + (g.vignette_color[1] - vc[1]) * share,
            vc[2] + (g.vignette_color[2] - vc[2]) * share,
        ],
        edge_blur: js_max(0.0, s.edge_blur),
        spot: [js_min(1.0, js_max(0.0, s.spot)), 0.0, 0.0, 0.0],
        spot_box: [
            s.spot_centre[0],
            s.spot_centre[2],
            js_max(1.0, s.spot_half_x),
            js_max(1.0, s.spot_half_z),
        ],
        spot_edge: [js_max(1.0, s.spot_soft), s.spot_top, js_max(1.0, s.spot_top_soft)],
        spot_look: [
            s.spot_dim,
            s.spot_saturation,
            js_max(0.0, s.spot_blur),
            js_max(0.0, s.spot_gain),
        ],
        spot_tint: s.spot_tint,
        shade: [
            if frame.shade_ready { js_max(0.0, s.shade) } else { 0.0 },
            s.shade_top,
            s.shade_dark,
            s.shade_fog,
        ],
        shade_box: [s.shade_origin_x, s.shade_origin_z, s.shade_size_x, s.shade_size_z],
        shade_tint: [
            s.shade_dark_tint[0],
            s.shade_dark_tint[1],
            s.shade_dark_tint[2],
            s.shade_fog_saturation,
        ],
        aspect: width / height,
        lut_amounts: [
            if frame.luts_ready[0] { amount(0) } else { 0.0 },
            if frame.luts_ready[1] { amount(1) } else { 0.0 },
        ],
        grain: [js_max(0.0, s.grain), frame.frame],
        sharpen: js_max(0.0, s.sharpen),
        cone: cone_light_uniforms(&s.cone, height),
    }
}
