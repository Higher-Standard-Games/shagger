//! Port of SHAG `src/engine/effects/InkPostProcess.ts`, the parts that need
//! no GPU: [`InkSettings`] and the uniform values its two passes set
//! ([`ink_mask_uniforms`], [`ink_line_uniforms`]). The passes are the
//! engine's `effects::ink_post_process`.

use crate::js::{js_max, js_min, js_round, js_tan};

/// `[r, g, b]`, linear.
pub type Rgb = [f64; 3];

/// `InkSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkSettings {
    /// Depth step that draws a line, world units.
    pub step: f64,
    /// Crease that draws a line, as a share of a pixel's size in the world (lower = more lines).
    pub crease: f64,
    /// 0 pixel (hard), 1 pencil (anti-aliased), 2 both (a hard core in a pencil stroke).
    pub style: f64,
    /// Marked meshes' style, or -1 for `style`.
    pub marked_style: f64,
    /// Marked meshes' line width, or 0 for `width`.
    pub marked_width: f64,
    /// Line width, pixels.
    pub width: f64,
    pub opacity: f64,
    /// Pencil wobble, pixels.
    pub wobble: f64,
    /// Pencil paper grain, 0..1.
    pub grain: f64,
    pub color: Rgb,
}

/// The settings an `InkPostProcess` starts with.
pub const DEFAULT_INK: InkSettings = InkSettings {
    step: 6.0,
    crease: 0.6,
    style: 0.0,
    marked_style: -1.0,
    marked_width: 0.0,
    width: 1.0,
    opacity: 1.0,
    wobble: 0.8,
    grain: 0.4,
    color: [0.0; 3],
};

impl Default for InkSettings {
    fn default() -> Self {
        DEFAULT_INK
    }
}

/// `styleOf`.
#[must_use]
pub fn style_of(style: f64) -> f64 {
    js_max(0.0, js_min(2.0, js_round(style)))
}

/// The mask pass's uniforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMaskUniforms {
    pub depth_texel: [f64; 2],
    /// x step (world units), y crease (share of a pixel's size), z use extra depth, w far.
    pub edge: [f64; 4],
    /// x a pixel's size in the world per unit of depth, y the depth's relative precision.
    pub pixel_angle: [f64; 2],
    pub use_mark: f64,
}

/// What the mask pass reads besides the settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMaskFrame {
    /// Drawn pixels across and down (the smaller of the depth map and the pass).
    pub width: f64,
    pub height: f64,
    /// The camera's vertical field of view (radians) and far plane.
    pub fov: f64,
    pub far: f64,
    /// Depth, extra depth and the marked meshes' depth are bound.
    pub depth: bool,
    pub extra_depth: bool,
    pub mark: bool,
    /// Relative precision of the depth values.
    pub depth_precision: f64,
}

/// `camera.fov || 0.8`: 0 and NaN take the default.
fn or(x: f64, default: f64) -> f64 {
    if x == 0.0 || x.is_nan() { default } else { x }
}

/// `mask.onApply`'s numbers.
#[must_use]
pub fn ink_mask_uniforms(s: &InkSettings, frame: &InkMaskFrame) -> InkMaskUniforms {
    let far = or(frame.far, 1e6);
    let tan_y = js_tan(or(frame.fov, 0.8) / 2.0);
    InkMaskUniforms {
        depth_texel: [1.0 / frame.width, 1.0 / frame.height],
        edge: [
            if frame.depth { js_max(0.01, s.step) } else { 1e9 },
            js_max(0.01, s.crease),
            if frame.extra_depth { 1.0 } else { 0.0 },
            far,
        ],
        pixel_angle: [(2.0 * tan_y) / frame.height, js_max(0.0, frame.depth_precision)],
        use_mark: if frame.mark { 1.0 } else { 0.0 },
    }
}

/// The line pass's uniforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkLineUniforms {
    pub texel_size: [f64; 2],
    /// x width (pixels), y style, z opacity, w wobble (pixels).
    pub line: [f64; 4],
    /// Marked meshes' lines: x style, y width, z any marked.
    pub marked: [f64; 3],
    /// rgb ink colour, a paper grain.
    pub ink_color: [f64; 4],
}

/// `lines.onApply`'s numbers; `marking` is true while marked meshes' depth is drawn.
#[must_use]
pub fn ink_line_uniforms(s: &InkSettings, width: f64, height: f64, marking: bool) -> InkLineUniforms {
    let marked_style = if s.marked_style < 0.0 { s.style } else { s.marked_style };
    let marked_width = if s.marked_width > 0.0 { s.marked_width } else { s.width };
    InkLineUniforms {
        texel_size: [1.0 / width, 1.0 / height],
        line: [
            js_max(1.0, js_min(4.0, s.width)),
            style_of(s.style),
            js_max(0.0, js_min(1.0, s.opacity)),
            js_max(0.0, js_min(3.0, s.wobble)),
        ],
        marked: [
            style_of(marked_style),
            js_max(1.0, js_min(4.0, marked_width)),
            if marking { 1.0 } else { 0.0 },
        ],
        ink_color: [s.color[0], s.color[1], s.color[2], js_max(0.0, js_min(1.0, s.grain))],
    }
}
