//! Port of SHAG `src/engine/rendering/SeeThrough.ts`, the parts that need no
//! GPU and no Babylon maths: [`SeeThroughSettings`], [`SeeThroughBlocker`],
//! [`BLOCKER_SLOTS`] and the ink pass's uniforms ([`see_ink_uniforms`]).
//! The cut itself (the per-frame circle, `cuts`, the shaders) is the
//! engine's `rendering::see_through`.

use crate::js::js_round;

/// `[r, g, b]`, linear.
pub type Rgb = [f64; 3];

/// How many blocker boxes the shaders take.
pub const BLOCKER_SLOTS: usize = 8;

/// `SeeThroughSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeeThroughSettings {
    /// Circle radius, as a share of the screen's height.
    pub radius: f64,
    /// Rim softness, 0 (hard) .. 1 (fades from the centre).
    pub softness: f64,
    /// Height above the target's feet below which nothing is cut (world units).
    pub lift: f64,
    /// How much nearer than the target a surface must be to be cut (world units).
    pub margin: f64,
    /// Ink: line and wash opacity, colour, silhouette step and crease threshold.
    pub line_opacity: f64,
    pub wash_opacity: f64,
    pub ink_color: Rgb,
    pub step: f64,
    pub crease: f64,
    /// The ghost pass's size as a share of the screen.
    pub depth_scale: f64,
    /// Paint what the cut lays bare in `cap_color` (see the engine's
    /// `rendering::see_through` for what SHAGGER does with it).
    pub cap: bool,
    pub cap_color: Rgb,
    /// Draw the cut shapes back as ink (lines and wash). Off skips the pass
    /// that renders the cut world a second time, the see-through's main cost.
    pub outlines: bool,
    /// With blockers set: the share of a blocker's fragments kept inside the
    /// circle (0 cuts it away, 0.3 leaves it faintly there).
    pub keep: f64,
}

/// The settings a `SeeThrough` starts with.
pub const DEFAULT_SEE_THROUGH: SeeThroughSettings = SeeThroughSettings {
    radius: 0.26,
    softness: 0.15,
    lift: 12.0,
    margin: 24.0,
    line_opacity: 0.85,
    wash_opacity: 0.12,
    ink_color: [0.06, 0.05, 0.09],
    step: 24.0,
    crease: 0.004,
    depth_scale: 0.5,
    cap: false,
    cap_color: [0.11, 0.09, 0.12],
    outlines: true,
    keep: 0.3,
};

impl Default for SeeThroughSettings {
    fn default() -> Self {
        DEFAULT_SEE_THROUGH
    }
}

/// `SeeThroughBlocker`: a box (Babylon axes) of what blocks the view, with its fade 0..1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeeThroughBlocker {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub fade: f64,
}

/// `writeBoxes`: the blocker boxes as the shaders take them, min xyz with
/// its fade then max xyz, [`BLOCKER_SLOTS`] pairs; an empty slot can hold
/// nothing (min above max).
#[must_use]
pub fn blocker_boxes(blockers: Option<&[SeeThroughBlocker]>) -> [[f64; 4]; BLOCKER_SLOTS * 2] {
    let mut boxes = [[0.0; 4]; BLOCKER_SLOTS * 2];
    let list = blockers.unwrap_or(&[]);
    for i in 0..BLOCKER_SLOTS {
        if let Some(b) = list.get(i) {
            boxes[i * 2] = [b.min[0], b.min[1], b.min[2], b.fade];
            boxes[i * 2 + 1] = [b.max[0], b.max[1], b.max[2], 0.0];
        } else {
            boxes[i * 2] = [1.0, 1.0, 1.0, 0.0];
            boxes[i * 2 + 1] = [0.0, 0.0, 0.0, 0.0];
        }
    }
    boxes
}

/// `blockedAt`: the blocker fade at a world point (0 outside every box).
#[must_use]
pub fn blocked_at(blockers: Option<&[SeeThroughBlocker]>, world: [f64; 3]) -> f64 {
    let mut f: f64 = 0.0;
    for b in blockers.unwrap_or(&[]) {
        if (0..3).all(|a| world[a] >= b.min[a]) && (0..3).all(|a| world[a] <= b.max[a]) {
            f = crate::js::js_max(f, b.fade);
        }
    }
    f
}

/// The ghost pass's size: the render size times `depth_scale`, at least 1.
#[must_use]
pub fn ghost_size(width: f64, height: f64, depth_scale: f64) -> (f64, f64) {
    (
        crate::js::js_max(1.0, js_round(width * depth_scale)),
        crate::js::js_max(1.0, js_round(height * depth_scale)),
    )
}

/// The ink pass's uniforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeeInkUniforms {
    pub texel: [f64; 2],
    /// x silhouette step (world units), y crease (share of the depth), z line opacity, w wash opacity.
    pub ink: [f64; 4],
    pub ink_color: Rgb,
}

/// `ink.onApply`'s numbers: `ghost` is the ghost target's size, `target`
/// whether there is a point to keep in view.
#[must_use]
pub fn see_ink_uniforms(s: &SeeThroughSettings, ghost: (f64, f64), target: bool) -> SeeInkUniforms {
    let show = if target && s.outlines { 1.0 } else { 0.0 };
    SeeInkUniforms {
        texel: [1.0 / ghost.0, 1.0 / ghost.1],
        ink: [s.step, s.crease, s.line_opacity * show, s.wash_opacity * show],
        ink_color: s.ink_color,
    }
}
