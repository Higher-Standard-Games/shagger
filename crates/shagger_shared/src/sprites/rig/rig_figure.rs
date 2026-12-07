//! Port of SHAG `src/engine/sprites/rig/RigFigure.ts`: a pixel figure on a
//! skeleton, simple solid shapes hung on a clip's joints, drawn straight
//! into a small indexed pixel buffer from any view.
//!
//! This is the "pixel parts on a 3D rig" technique (each body part is a
//! flat drawing moved by a 3D skeleton), with the drawings generated instead
//! of hand-made: every part is a shape (a tube between two joints, or a ball
//! at one) whose pixels are decided per view and pose at the final pixel
//! size, so nothing is pixelised after the fact. Pixels hold a colour *slot*
//! and a *shade*, not a colour: the caller colours them with any palette,
//! so many people can share one set of shapes.
//!
//! Units: shape sizes are in art pixels; the skeleton is scaled by
//! `pixels_per_unit`. View space: x right, y up, z into the screen, in
//! pixels.
//!
//! What changed: a part is a [`Part`] (the shared fields) with its
//! [`PartShape`]; a paint returns `None` for the part's own slot (the
//! TypeScript's `null`). Joints are `usize`. Every value is computed as the
//! TypeScript computes it (`Math.hypot`, `Math.atan2` as V8's) and the
//! depth buffer is `f32`, so a picture matches V8's bit for bit.

use std::f64::consts::PI;

use crate::animation::rig_clip::{RigPose, rotate32};
use crate::js::{js_atan2, js_cos, js_hypot, js_max, js_min, js_sin, to_uint8};

/// Shades in a pixel's low two bits.
pub const SHADE_DARK: u8 = 0;
pub const SHADE_MID: u8 = 1;
pub const SHADE_LIGHT: u8 = 2;
/// Outline and inner lines.
pub const SHADE_LINE: u8 = 3;

/// `Paint`: what a part's surface shows at a point. `u` goes round the part
/// (0 at its front, which is the frame joint's +Z, -1..1), `v` along it (0
/// at `a`, 1 at `b`; a ball's v is its height, -1..1). Returns a slot,
/// `Some(-1)` for a hole (the part is not there), or `None` for the part's
/// own slot.
pub type Paint = Box<dyn Fn(f64, f64) -> Option<i32>>;

/// `Tube` and `Ball`.
#[derive(Debug, Clone, PartialEq)]
pub enum PartShape {
    /// A tapering tube from joint `a` to joint `b`.
    Tube {
        a: usize,
        b: usize,
        /// Radius in pixels along the tube: (v, radius) pairs, v from 0 (at
        /// a) to 1 (at b).
        radius: Vec<[f64; 2]>,
        /// Depth over width of the cross-section (1 = round; a chest is
        /// about 0.65).
        squash: Option<f64>,
        /// Lengthen the tube past a and b, in pixels (negative shortens).
        extend_a: Option<f64>,
        extend_b: Option<f64>,
        /// Move both ends, in pixels, in the frame joint's axes.
        offset: Option<[f64; 3]>,
    },
    /// An ellipsoid at a joint.
    Ball {
        joint: usize,
        /// Centre offset from the joint in pixels, in the frame joint's
        /// axes.
        offset: [f64; 3],
        /// Half sizes in pixels along the frame's x, y, z.
        radii: [f64; 3],
    },
}

/// `Part` (`PartBase` with its shape).
pub struct Part {
    /// Colour slot (1..63).
    pub slot: i32,
    /// Joint whose rotation orients the part (its +Z is the part's front).
    pub frame: usize,
    pub paint: Option<Paint>,
    /// Pull the part towards the viewer by this many pixels when depths tie
    /// (clothes over skin).
    pub bias: Option<f64>,
    /// Shade the part flat (no light and dark sides).
    pub flat: bool,
    pub shape: PartShape,
}

impl std::fmt::Debug for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Part")
            .field("slot", &self.slot)
            .field("frame", &self.frame)
            .field("paint", &self.paint.is_some())
            .field("bias", &self.bias)
            .field("flat", &self.flat)
            .field("shape", &self.shape)
            .finish()
    }
}

/// `Mark`: a single pixel on a part's surface: an eye, a button, a badge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mark {
    pub joint: usize,
    pub frame: usize,
    /// Position from the joint in pixels, in the frame's axes.
    pub offset: [f64; 3],
    /// The way it faces, in the frame's axes: hidden when turned away.
    pub facing: [f64; 3],
    pub slot: i32,
    pub shade: Option<u8>,
}

/// `RigFigure`.
#[derive(Debug, Default)]
pub struct RigFigure {
    pub parts: Vec<Part>,
    pub marks: Vec<Mark>,
    /// Skeleton units (metres for Mixamo) to art pixels.
    pub pixels_per_unit: f64,
}

/// `RigView`: which way the figure is seen.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RigView {
    /// The viewer's direction round the figure, radians: 0 looks at its
    /// front, PI at its back.
    pub yaw: f64,
    /// How far the viewer looks down, radians (0 = level).
    pub pitch: f64,
}

/// `RigBuffer`: a figure drawn in slots, `index` is slot << 2 | shade per
/// pixel, 0 for empty.
#[derive(Debug, Clone, PartialEq)]
pub struct RigBuffer {
    pub width: usize,
    pub height: usize,
    pub index: Vec<u8>,
    pub depth: Vec<f32>,
    pub part: Vec<u8>,
}

impl RigBuffer {
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            index: vec![0; width * height],
            depth: vec![0.0; width * height],
            part: vec![0; width * height],
        }
    }

    pub fn clear(&mut self) {
        self.index.fill(0);
        self.depth.fill(f32::INFINITY);
        self.part.fill(0);
    }
}

/// `RasterOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RasterOptions {
    /// Pixels between the feet and the bottom edge (1 when left out).
    pub foot_margin: Option<f64>,
    /// Outline round the figure, in the darkest colour of the slot it
    /// borders (on when left out).
    pub outline: Option<bool>,
    /// Draw a line where a part passes in front of another this many pixels
    /// deeper (0 = no inner lines).
    pub inner_lines: Option<f64>,
    /// Direction towards the light in view space (x right, y up, z into the
    /// screen).
    pub light: Option<[f64; 3]>,
}

type V = [f64; 3];

/// `DEFAULT_LIGHT`.
fn default_light() -> V {
    normalise([-0.55, 0.65, -0.55])
}

/// `rasterizeFigure`: draw `figure` in `pose` seen from `view` into `out`
/// (cleared first). The skeleton's origin (the ground between the feet)
/// lands at the bottom middle, `foot_margin` pixels up.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn rasterize_figure(
    figure: &RigFigure,
    pose: &RigPose,
    view: RigView,
    out: &mut RigBuffer,
    options: &RasterOptions,
) {
    out.clear();
    let (width, height) = (out.width as f64, out.height as f64);
    let s = figure.pixels_per_unit;
    let cy = js_cos(view.yaw);
    let sy = js_sin(view.yaw);
    let cp = js_cos(view.pitch);
    let sp = js_sin(view.pitch);
    // Toward the eye (skeleton space): the figure faces +Z, so yaw 0 sees
    // its front.
    let to_eye: V = [sy * cp, sp, cy * cp];
    let right: V = [cy, 0.0, -sy];
    let up: V = [-sy * sp, cp, -cy * sp];
    let ox = (width / 2.0).floor();
    let oy = height - 1.0 - options.foot_margin.unwrap_or(1.0);
    let light = options.light.unwrap_or_else(default_light);

    // Skeleton space vector to view space (pixels; z into the screen).
    let to_view = |v: V, scale: f64| -> V {
        [
            (v[0] * right[0] + v[1] * right[1] + v[2] * right[2]) * scale,
            (v[0] * up[0] + v[1] * up[1] + v[2] * up[2]) * scale,
            -(v[0] * to_eye[0] + v[1] * to_eye[1] + v[2] * to_eye[2]) * scale,
        ]
    };
    let joint_view = |j: usize| -> V {
        let p = &pose.positions[j * 3..j * 3 + 3];
        to_view([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])], s)
    };
    // A joint's frame axes in view space (unit vectors).
    let frame_view = |j: usize| -> [V; 3] {
        let q = &pose.rotations[j * 4..j * 4 + 4];
        [
            to_view(rotate32(q, &[1.0, 0.0, 0.0]), 1.0),
            to_view(rotate32(q, &[0.0, 1.0, 0.0]), 1.0),
            to_view(rotate32(q, &[0.0, 0.0, 1.0]), 1.0),
        ]
    };

    for (index, part) in figure.parts.iter().enumerate() {
        let id = index as f64 + 1.0;
        match &part.shape {
            PartShape::Ball { joint, offset, radii } => {
                let [ax, ay, az] = frame_view(part.frame);
                let c = add(joint_view(*joint), combine(ax, ay, az, *offset));
                draw_ellipsoid(out, c, ax, ay, az, *radii, part, id, light, ox, oy, None);
            }
            PartShape::Tube {
                a,
                b,
                radius,
                squash,
                extend_a,
                extend_b,
                offset,
            } => {
                let mut pa = joint_view(*a);
                let mut pb = joint_view(*b);
                let [_, _, fz0] = frame_view(part.frame);
                if let Some(offset) = offset {
                    let [ax, ay, az] = frame_view(part.frame);
                    let o = combine(ax, ay, az, *offset);
                    pa = add(pa, o);
                    pb = add(pb, o);
                }
                let axis = sub(pb, pa);
                let length = js_max(1e-3, len(axis));
                let dir = scale(axis, 1.0 / length);
                let ea = extend_a.unwrap_or(0.0);
                let eb = extend_b.unwrap_or(0.0);
                let start = sub(pa, scale(dir, ea));
                let total = js_max(1e-3, length + ea + eb);
                // Cross-section axes: the frame's x and z made square to the
                // tube.
                let mut fz = normalise(sub(fz0, scale(dir, dot(fz0, dir))));
                if !fz[0].is_finite() {
                    fz = normalise(cross(dir, [0.0, 0.0, 1.0]));
                }
                let fx = normalise(cross(dir, fz));
                let squash = squash.unwrap_or(1.0);
                // Spheres (ellipsoids) along the tube, under a pixel apart.
                let steps = js_max(1.0, (total * 1.25).ceil());
                let mut k = 0.0;
                while k <= steps {
                    let v = k / steps;
                    let r = profile(radius, v);
                    if r > 0.05 {
                        let c = add(start, scale(dir, v * total));
                        let radii: V = [r, r, r * squash];
                        draw_ellipsoid(out, c, fx, dir, fz, radii, part, id, light, ox, oy, Some(v));
                    }
                    k += 1.0;
                }
            }
        }
    }

    for mark in &figure.marks {
        let [ax, ay, az] = frame_view(mark.frame);
        let p = add(joint_view(mark.joint), combine(ax, ay, az, mark.offset));
        let facing = combine(ax, ay, az, mark.facing);
        if facing[2] > -0.15 {
            continue;
        }
        let x = (ox + p[0]).floor();
        let y = (oy - p[1]).floor();
        // NaN coordinates draw nothing, as a typed array ignores a NaN
        // index.
        if !(x >= 0.0 && y >= 0.0 && x < width && y < height) {
            continue;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let at = (y * width + x) as usize;
        if out.index[at] == 0 || p[2] > f64::from(out.depth[at]) + 1.5 {
            continue;
        }
        out.index[at] = slot_shade(mark.slot, mark.shade.unwrap_or(SHADE_DARK));
        out.part[at] = 255;
    }

    let inner = options.inner_lines.unwrap_or(0.0);
    if inner > 0.0 {
        inner_lines(out, inner);
    }
    if options.outline.unwrap_or(true) {
        outline_figure(out);
    }
}

/// `(slot << 2) | shade`, stored into a `Uint8Array`.
fn slot_shade(slot: i32, shade: u8) -> u8 {
    to_uint8(f64::from(slot.wrapping_shl(2) | i32::from(shade)))
}

/// `drawEllipsoid`: one ellipsoid (centre c, unit axes ax ay az, half sizes
/// radii) into the buffer. `tube_v` is a tube's v at this sphere; a ball's
/// v is the hit point's height.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn draw_ellipsoid(
    out: &mut RigBuffer,
    c: V,
    ax: V,
    ay: V,
    az: V,
    radii: V,
    part: &Part,
    id: f64,
    light: V,
    ox: f64,
    oy: f64,
    tube_v: Option<f64>,
) {
    let (width, height) = (out.width as f64, out.height as f64);
    // Screen extent: the ellipsoid's half width along screen x and y.
    let ex = js_hypot(&[ax[0] * radii[0], ay[0] * radii[1], az[0] * radii[2]]);
    let ey = js_hypot(&[ax[1] * radii[0], ay[1] * radii[1], az[1] * radii[2]]);
    let x0 = js_max(0.0, (ox + c[0] - ex).floor());
    let x1 = js_min(width - 1.0, (ox + c[0] + ex).ceil());
    let y0 = js_max(0.0, (oy - c[1] - ey).floor());
    let y1 = js_min(height - 1.0, (oy - c[1] + ey).ceil());
    if x0 > x1 || y0 > y1 {
        return;
    }
    // The ray direction (0, 0, 1) in the ellipsoid's unit space.
    let d: V = [ax[2] / radii[0], ay[2] / radii[1], az[2] / radii[2]];
    let dd = dot(d, d);
    let bias = part.bias.unwrap_or(0.0);
    let mut y = y0;
    while y <= y1 {
        let mut x = x0;
        while x <= x1 {
            // Ray through the pixel's centre, from z = 0, in unit space.
            let rx = x + 0.5 - ox - c[0];
            let ry = oy - (y + 0.5) - c[1];
            let rz = -c[2];
            let o: V = [
                (rx * ax[0] + ry * ax[1] + rz * ax[2]) / radii[0],
                (rx * ay[0] + ry * ay[1] + rz * ay[2]) / radii[1],
                (rx * az[0] + ry * az[1] + rz * az[2]) / radii[2],
            ];
            let b = dot(o, d);
            let disc = b * b - dd * (dot(o, o) - 1.0);
            // `disc < 0` skips the pixel; NaN goes on, as in the TypeScript.
            if disc.is_nan() || disc >= 0.0 {
                let root = disc.sqrt();
                // Near side first; if it is a hole, the far side (the inside
                // of a hair cap).
                for t in [(-b - root) / dd, (-b + root) / dd] {
                    let n: V = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
                    let v = tube_v.unwrap_or(n[1]);
                    let u = js_atan2(n[0], n[2]) / PI;
                    let mut slot = part.slot;
                    if let Some(paint) = &part.paint {
                        match paint(u, v) {
                            Some(-1) => continue,
                            Some(painted) => slot = painted,
                            None => {}
                        }
                    }
                    let z = t - bias;
                    let at = (y * width + x) as usize;
                    if z >= f64::from(out.depth[at]) {
                        break;
                    }
                    out.depth[at] = z as f32;
                    out.part[at] = to_uint8(id);
                    // Normal: unit-space point through the inverse scale,
                    // back to view space.
                    let nl: V = [n[0] / radii[0], n[1] / radii[1], n[2] / radii[2]];
                    let nv = normalise(combine(ax, ay, az, nl));
                    let lit = dot(nv, light);
                    let shade = if part.flat {
                        SHADE_MID
                    } else if lit > 0.42 {
                        SHADE_LIGHT
                    } else if lit > -0.2 {
                        SHADE_MID
                    } else {
                        SHADE_DARK
                    };
                    out.index[at] = slot_shade(slot, shade);
                    break;
                }
            }
            x += 1.0;
        }
        y += 1.0;
    }
}

const NEIGHBOURS: [(i64, i64); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];

/// `innerLines`: lines where a part passes in front of a clearly deeper
/// one; the deeper pixel goes dark.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn inner_lines(out: &mut RigBuffer, gap: f64) {
    let (width, height) = (out.width as i64, out.height as i64);
    let mut marked = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let at = (y * width + x) as usize;
            if out.index[at] == 0 || out.part[at] == 255 {
                continue;
            }
            for (dx, dy) in NEIGHBOURS {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= width || ny >= height {
                    continue;
                }
                let n = (ny * width + nx) as usize;
                if out.index[n] != 0
                    && out.part[n] != out.part[at]
                    && out.part[n] != 255
                    && f64::from(out.depth[at]) - f64::from(out.depth[n]) > gap
                {
                    marked.push(at);
                    break;
                }
            }
        }
    }
    for at in marked {
        out.index[at] = (out.index[at] & !3) | SHADE_LINE;
    }
}

/// `outlineFigure`: a one-pixel outline outside the figure, in the line
/// colour of the slot it touches.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn outline_figure(out: &mut RigBuffer) {
    let (width, height) = (out.width as i64, out.height as i64);
    let mut added = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if out.index[(y * width + x) as usize] != 0 {
                continue;
            }
            for (dx, dy) in NEIGHBOURS {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= width || ny >= height {
                    continue;
                }
                let n = out.index[(ny * width + nx) as usize];
                if n != 0 {
                    added.push(((y * width + x) as usize, (n & !3) | SHADE_LINE));
                    break;
                }
            }
        }
    }
    for (at, value) in added {
        out.index[at] = value;
    }
}

/// A slot's colours: [dark, mid, light, line] RGB triples (fewer allowed).
pub type Ramp = Vec<[f64; 3]>;

/// `colorizeFigure`: colour an indexed buffer into RGBA. `palette[slot]`
/// holds the slot's colours as [dark, mid, light, line] RGB triples; a
/// missing line colour is the dark one darkened.
#[must_use]
pub fn colorize_figure(buffer: &RigBuffer, palette: &[Option<Ramp>]) -> Vec<u8> {
    let mut out = vec![0u8; buffer.width * buffer.height * 4];
    colorize_figure_into(buffer, palette, &mut out);
    out
}

/// `colorizeFigure(buffer, palette, out)`: into `out`.
pub fn colorize_figure_into(buffer: &RigBuffer, palette: &[Option<Ramp>], out: &mut [u8]) {
    for (i, &value) in buffer.index.iter().enumerate() {
        let o = i * 4;
        if value == 0 {
            out[o..o + 4].fill(0);
            continue;
        }
        let ramp = palette.get(usize::from(value >> 2)).and_then(Option::as_ref);
        let shade = value & 3;
        let c = ramp
            .and_then(|r| r.get(usize::from(shade)).copied())
            .unwrap_or_else(|| {
                let dark = ramp.and_then(|r| r.first().copied()).unwrap_or([255.0, 0.0, 255.0]);
                if shade == SHADE_LINE {
                    [dark[0] * 0.45, dark[1] * 0.45, dark[2] * 0.5]
                } else {
                    dark
                }
            });
        out[o] = to_uint8(c[0]);
        out[o + 1] = to_uint8(c[1]);
        out[o + 2] = to_uint8(c[2]);
        out[o + 3] = 255;
    }
}

fn profile(points: &[[f64; 2]], v: f64) -> f64 {
    if points.len() == 1 {
        return points[0][1];
    }
    if v <= points[0][0] {
        return points[0][1];
    }
    for i in 1..points.len() {
        let [v1, r1] = points[i];
        if v <= v1 {
            let [v0, r0] = points[i - 1];
            return r0 + ((r1 - r0) * (v - v0)) / js_max(1e-6, v1 - v0);
        }
    }
    points[points.len() - 1][1]
}

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V, k: f64) -> V {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V) -> f64 {
    js_hypot(&a)
}
fn normalise(a: V) -> V {
    let l = len(a);
    let l = if l == 0.0 || l.is_nan() { 1.0 } else { l };
    [a[0] / l, a[1] / l, a[2] / l]
}
/// `combine`: x * a + y * b + z * c (a point given in a frame's axes).
fn combine(a: V, b: V, c: V, p: V) -> V {
    [
        a[0] * p[0] + b[0] * p[1] + c[0] * p[2],
        a[1] * p[0] + b[1] * p[1] + c[1] * p[2],
        a[2] * p[0] + b[2] * p[1] + c[2] * p[2],
    ]
}
