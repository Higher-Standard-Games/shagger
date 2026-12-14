//! A frame's 2D shapes and text, as vertices over one glyph atlas.
//!
//! Coordinates are CSS pixels from the top left; `scale` maps them to the
//! target's pixels (the browser's `devicePixelRatio`). Colours are
//! straight (not premultiplied) RGBA in 0 to 1, in the display's gamma, as
//! CSS colours are.

use bytemuck::{Pod, Zeroable};
use swash::scale::ScaleContext;

use crate::ui::font::Font;
use crate::ui::glyph_atlas::GlyphAtlas;

/// The largest glyph drawn into the atlas, in device pixels. Larger text
/// is drawn from a glyph this size, stretched: text that scales with
/// distance (a bomb site's letter) can ask for thousands of pixels up
/// close, and rasterizing that freezes the frame (or overflows the
/// rasterizer's mask).
pub const MAX_GLYPH_PX: f32 = 256.0;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct HudVertex {
    pub position: [f32; 2],
    /// Texture coordinates as unsigned normalized 16-bit (0 to 65535 for 0
    /// to 1): [`HudVertex::uv`] reads them.
    pub uv_unorm: [u16; 2],
    /// Straight colour as half floats, which keep values over 1 and under 0
    /// that 8-bit colour would clamp: [`HudVertex::color`] reads them.
    pub color_half: [u16; 4],
}

impl HudVertex {
    /// 20 bytes on the GPU instead of the 32 that `f32`s took. Not SHAG's.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x2, 1 => Unorm16x2, 2 => Float16x4];

    #[must_use]
    pub fn new(position: [f32; 2], uv: [f32; 2], color: [f32; 4]) -> Self {
        let unorm = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
        Self {
            position,
            uv_unorm: [unorm(uv[0]), unorm(uv[1])],
            color_half: color.map(|c| half::f16::from_f32(c).to_bits()),
        }
    }

    #[must_use]
    pub fn uv(&self) -> [f32; 2] {
        self.uv_unorm.map(|v| f32::from(v) / 65535.0)
    }

    #[must_use]
    pub fn color(&self) -> [f32; 4] {
        self.color_half.map(|c| half::f16::from_bits(c).to_f32())
    }

    /// Sets the colour, as [`HudVertex::new`] stores it.
    pub fn set_color(&mut self, color: [f32; 4]) {
        self.color_half = color.map(|c| half::f16::from_f32(c).to_bits());
    }
}

/// A font loaded into a [`Hud2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FontId(pub usize);

/// Text alignment against the x given (`text-align`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
}

/// How a run of text looks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextStyle {
    pub font: FontId,
    /// `font-size` in CSS pixels.
    pub size: f32,
    pub color: [f32; 4],
    /// `letter-spacing` in CSS pixels.
    pub letter_spacing: f32,
    pub align: Align,
    /// `text-shadow`: offset in CSS pixels and colour (no blur).
    pub shadow: Option<([f32; 2], [f32; 4])>,
}

impl TextStyle {
    #[must_use]
    pub fn new(font: FontId, size: f32, color: [f32; 4]) -> Self {
        Self {
            font,
            size,
            color,
            letter_spacing: 0.0,
            align: Align::Left,
            shadow: None,
        }
    }

    #[must_use]
    pub fn align(mut self, align: Align) -> Self {
        self.align = align;
        self
    }

    #[must_use]
    pub fn spacing(mut self, letter_spacing: f32) -> Self {
        self.letter_spacing = letter_spacing;
        self
    }

    #[must_use]
    pub fn shadow(mut self, offset: [f32; 2], color: [f32; 4]) -> Self {
        self.shadow = Some((offset, color));
        self
    }
}

/// `#rrggbb` or `#rrggbbaa` (or `#rgb`) with an alpha on top.
#[must_use]
pub fn hex(color: &str, alpha: f32) -> [f32; 4] {
    let digits = color.trim_start_matches('#');
    let channel = |i: usize, n: usize| -> f32 {
        let s = &digits[i * n..i * n + n];
        let v = u8::from_str_radix(s, 16).unwrap_or(0);
        let v = if n == 1 { v * 17 } else { v };
        f32::from(v) / 255.0
    };
    match digits.len() {
        3 => [channel(0, 1), channel(1, 1), channel(2, 1), alpha],
        8 => [channel(0, 2), channel(1, 2), channel(2, 2), channel(3, 2) * alpha],
        6 => [channel(0, 2), channel(1, 2), channel(2, 2), alpha],
        _ => [1.0, 1.0, 1.0, alpha],
    }
}

/// An image added to the renderer ([`crate::rendering::hud_2d_renderer::Hud2dRenderer::add_image`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HudImage(pub usize);

/// Where the frame's indices switch texture: from `first_index` on, they
/// draw from `image`, or the glyph atlas when `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HudBatch {
    pub first_index: u32,
    pub image: Option<HudImage>,
}

/// The frame's shapes, the fonts and their atlas.
pub struct Hud2d {
    fonts: Vec<Font>,
    pub atlas: GlyphAtlas,
    context: ScaleContext,
    pub vertices: Vec<HudVertex>,
    pub indices: Vec<u32>,
    /// The target's size in its pixels, and CSS pixels to target pixels.
    pub target: [f32; 2],
    pub scale: f32,
    /// Texture switches, in index order; none means all from the atlas.
    pub batches: Vec<HudBatch>,
}

impl Default for Hud2d {
    fn default() -> Self {
        Self::new()
    }
}

impl Hud2d {
    #[must_use]
    pub fn new() -> Self {
        Self::with_atlas(1024)
    }

    /// A batch whose glyph atlas is `atlas_size` texels square, made once
    /// (setting [`Hud2d::atlas`] after [`Hud2d::new`] makes the default one
    /// first). Not SHAG's.
    #[must_use]
    pub fn with_atlas(atlas_size: u32) -> Self {
        Self {
            fonts: Vec::new(),
            atlas: GlyphAtlas::new(atlas_size),
            context: ScaleContext::new(),
            vertices: Vec::new(),
            indices: Vec::new(),
            target: [1.0, 1.0],
            scale: 1.0,
            batches: Vec::new(),
        }
    }

    pub fn add_font(&mut self, font: Font) -> FontId {
        self.fonts.push(font);
        FontId(self.fonts.len() - 1)
    }

    /// Starts a frame on a target `width` by `height` pixels.
    pub fn begin(&mut self, width: f32, height: f32, scale: f32) {
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        self.target = [width.max(1.0), height.max(1.0)];
        self.scale = scale.max(0.01);
    }

    /// The viewport in CSS pixels.
    #[must_use]
    pub fn size(&self) -> [f32; 2] {
        [self.target[0] / self.scale, self.target[1] / self.scale]
    }

    fn quad(&mut self, p0: [f32; 2], p1: [f32; 2], uv0: [f32; 2], uv1: [f32; 2], color: [f32; 4]) {
        let base = self.vertices.len() as u32;
        for (position, uv) in [
            ([p0[0], p0[1]], [uv0[0], uv0[1]]),
            ([p1[0], p0[1]], [uv1[0], uv0[1]]),
            ([p0[0], p1[1]], [uv0[0], uv1[1]]),
            ([p1[0], p1[1]], [uv1[0], uv1[1]]),
        ] {
            self.vertices.push(HudVertex::new(position, uv, color));
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }

    /// A textured quad by its four corners (top left, top right, bottom
    /// left, bottom right) in target pixels.
    fn quad_corners(&mut self, corners: [[f32; 2]; 4], uv0: [f32; 2], uv1: [f32; 2], color: [f32; 4]) {
        let base = self.vertices.len() as u32;
        for (position, uv) in
            corners
                .into_iter()
                .zip([[uv0[0], uv0[1]], [uv1[0], uv0[1]], [uv0[0], uv1[1]], [uv1[0], uv1[1]]])
        {
            self.vertices.push(HudVertex::new(position, uv, color));
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }

    /// The texture the indices from here on draw from.
    fn switch_to(&mut self, image: Option<HudImage>) {
        let first_index = self.indices.len() as u32;
        if self.batches.last().and_then(|b| b.image) == image {
            return;
        }
        match self.batches.last_mut() {
            // A switch with nothing drawn since the last: replace it, or
            // drop it when that returns to what came before.
            Some(last) if last.first_index == first_index => {
                let n = self.batches.len();
                let before = if n >= 2 { self.batches[n - 2].image } else { None };
                if before == image {
                    self.batches.pop();
                } else {
                    self.batches[n - 1].image = image;
                }
            }
            _ => self.batches.push(HudBatch { first_index, image }),
        }
    }

    /// An image (see [`HudImage`]) over the rectangle at `x`, `y`, `w` by
    /// `h` CSS pixels, its `uv0` to `uv1` corner, its texels times `tint`
    /// (straight alpha, as CSS colours). Not SHAG's: HUD art a game made.
    #[allow(clippy::too_many_arguments)]
    pub fn image(
        &mut self,
        image: HudImage,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        uv0: [f32; 2],
        uv1: [f32; 2],
        tint: [f32; 4],
    ) {
        if w <= 0.0 || h <= 0.0 || tint[3] <= 0.0 {
            return;
        }
        self.switch_to(Some(image));
        let s = self.scale;
        self.quad([x * s, y * s], [(x + w) * s, (y + h) * s], uv0, uv1, tint);
        self.switch_to(None);
    }

    /// The outline of a rounded rectangle in CSS pixels, grown by `grow`
    /// (shrunk when negative), each corner `segments` steps.
    fn rounded_points(x: f32, y: f32, w: f32, h: f32, radius: f32, grow: f32) -> Vec<[f32; 2]> {
        const SEGMENTS: usize = 8;
        let r0 = radius.clamp(0.0, w.min(h) / 2.0);
        let r = (r0 + grow).max(0.0);
        let (x0, y0, x1, y1) = (x + r0, y + r0, x + w - r0, y + h - r0);
        let mut points = Vec::with_capacity(4 * (SEGMENTS + 1));
        for (cx, cy, start) in [(x1, y0, -0.5), (x1, y1, 0.0), (x0, y1, 0.5), (x0, y0, 1.0)] {
            for i in 0..=SEGMENTS {
                let a = (start + 0.5 * i as f32 / SEGMENTS as f32) * std::f32::consts::PI;
                points.push([cx + r * a.cos(), cy + r * a.sin()]);
            }
        }
        points
    }

    /// A filled rectangle with corners of `radius` CSS pixels, its edges
    /// anti-aliased (`border-radius`). Not SHAG's.
    pub fn rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, color: [f32; 4]) {
        if w <= 0.0 || h <= 0.0 || color[3] <= 0.0 {
            return;
        }
        let points = Self::rounded_points(x, y, w, h, radius, 0.0);
        let colors = vec![color; points.len()];
        self.shape(Some(([x + w / 2.0, y + h / 2.0], color)), &points, &colors, &|_| true);
    }

    /// A rounded rectangle's soft shadow (`box-shadow` without spread):
    /// solid inside, fading to nothing across `blur` CSS pixels centred on
    /// its edge. Not SHAG's.
    #[allow(clippy::too_many_arguments)]
    pub fn rounded_shadow(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, blur: f32, color: [f32; 4]) {
        if w <= 0.0 || h <= 0.0 || color[3] <= 0.0 {
            return;
        }
        let half = (blur / 2.0).max(0.0);
        let half = half.min(w.min(h) / 2.0 - 0.01).max(0.0);
        let inner = Self::rounded_points(x, y, w, h, radius, -half);
        let outer = Self::rounded_points(x, y, w, h, radius, half);
        let s = self.scale;
        let uv = self.atlas.white_uv();
        let base = self.vertices.len() as u32;
        let n = inner.len() as u32;
        let clear = [color[0], color[1], color[2], 0.0];
        // Inner points are the solid shape, kept inside the box shrunk by
        // half the blur (a corner with no radius left); the outer ring
        // fades out.
        let inner_box = [x + half, y + half, x + w - half, y + h - half];
        for p in &inner {
            let p = [
                p[0].clamp(inner_box[0], inner_box[2]),
                p[1].clamp(inner_box[1], inner_box[3]),
            ];
            self.vertices.push(HudVertex::new([p[0] * s, p[1] * s], uv, color));
        }
        for p in &outer {
            self.vertices.push(HudVertex::new([p[0] * s, p[1] * s], uv, clear));
        }
        for i in 1..n - 1 {
            self.indices.extend_from_slice(&[base, base + i, base + i + 1]);
        }
        for i in 0..n {
            let k = (i + 1) % n;
            self.indices
                .extend_from_slice(&[base + i, base + n + i, base + k, base + k, base + n + i, base + n + k]);
        }
    }

    /// `text` with an outline `width` CSS pixels wide in `color` behind it
    /// (`-webkit-text-stroke` painted under the fill), and its style's
    /// shadow under both; returns its width. Not SHAG's.
    pub fn text_outlined(&mut self, x: f32, y: f32, text: &str, style: &TextStyle, width: f32, color: [f32; 4]) -> f32 {
        let measured = self.measure(text, style);
        let left = match style.align {
            Align::Left => x,
            Align::Center => x - measured / 2.0,
            Align::Right => x - measured,
        };
        if let Some((offset, shadow)) = style.shadow {
            self.ring(left + offset[0], y + offset[1], text, style, width, shadow);
        }
        if width > 0.0 {
            self.ring(left, y, text, style, width, color);
        }
        self.run(left, y, text, style, style.color);
        measured
    }

    /// `text` stamped round a circle of `width` (and half of it) about its
    /// place: a solid band that far round each glyph.
    fn ring(&mut self, x: f32, y: f32, text: &str, style: &TextStyle, width: f32, color: [f32; 4]) {
        const STEPS: usize = 16;
        let mut radii = vec![width.max(0.0)];
        if width > 1.5 {
            radii.push(width / 2.0);
        }
        for r in radii {
            for i in 0..STEPS {
                let a = i as f32 / STEPS as f32 * std::f32::consts::TAU;
                self.run(x + r * a.cos(), y + r * a.sin(), text, style, color);
            }
        }
        if width <= 0.0 {
            self.run(x, y, text, style, color);
        }
    }

    /// A filled rectangle in CSS pixels.
    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        if w <= 0.0 || h <= 0.0 || color[3] <= 0.0 {
            return;
        }
        let s = self.scale;
        let uv = self.atlas.white_uv();
        self.quad([x * s, y * s], [(x + w) * s, (y + h) * s], uv, uv, color);
    }

    /// A rectangle's border, `width` wide inside it.
    pub fn outline(&mut self, x: f32, y: f32, w: f32, h: f32, width: f32, color: [f32; 4]) {
        self.rect(x, y, w, width, color);
        self.rect(x, y + h - width, w, width, color);
        self.rect(x, y + width, width, h - 2.0 * width, color);
        self.rect(x + w - width, y + width, width, h - 2.0 * width, color);
    }

    /// A horizontal fill from `from` to `to` in the colours given
    /// (`linear-gradient(to right, ...)`).
    pub fn gradient_rect(&mut self, x: f32, y: f32, w: f32, h: f32, from: [f32; 4], to: [f32; 4]) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let s = self.scale;
        let uv = self.atlas.white_uv();
        let base = self.vertices.len() as u32;
        for (position, color) in [
            ([x * s, y * s], from),
            ([(x + w) * s, y * s], to),
            ([x * s, (y + h) * s], from),
            ([(x + w) * s, (y + h) * s], to),
        ] {
            self.vertices.push(HudVertex::new(position, uv, color));
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }

    /// A convex polygon in CSS pixels, a colour per point, its edges
    /// anti-aliased as the browser draws a `clip-path` or a canvas fill.
    pub fn polygon(&mut self, points: &[[f32; 2]], colors: &[[f32; 4]]) {
        self.shape(None, points, colors, &|_| true);
    }

    /// A convex polygon filled as a fan from the first point, with hard
    /// edges: for pieces that tile, where soft edges would show seams.
    pub fn polygon_hard(&mut self, points: &[[f32; 2]], colors: &[[f32; 4]]) {
        if points.len() < 3 || colors.len() != points.len() {
            return;
        }
        let s = self.scale;
        let uv = self.atlas.white_uv();
        let base = self.vertices.len() as u32;
        for (p, &color) in points.iter().zip(colors) {
            self.vertices.push(HudVertex::new([p[0] * s, p[1] * s], uv, color));
        }
        for i in 1..points.len() as u32 - 1 {
            self.indices.extend_from_slice(&[base, base + i, base + i + 1]);
        }
    }

    /// A convex shape in CSS pixels: its `outline` (a colour per point),
    /// filled as a fan from `centre` when given (else from the first
    /// point). Edge `i` runs from point `i` to the next; where `soft(i)`,
    /// it fades out over one target pixel straddling the edge, as the
    /// browser anti-aliases; elsewhere it stays hard, for a cut between
    /// pieces that meet.
    pub fn shape(
        &mut self,
        centre: Option<([f32; 2], [f32; 4])>,
        outline: &[[f32; 2]],
        colors: &[[f32; 4]],
        soft: &dyn Fn(usize) -> bool,
    ) {
        if colors.len() != outline.len() {
            return;
        }
        let s = self.scale;
        // Target pixels, without points repeated (their edges have no
        // direction); an edge keeps the softness of the one it continues.
        let mut points: Vec<([f32; 2], [f32; 4], bool)> = Vec::with_capacity(outline.len());
        for (i, (p, &c)) in outline.iter().zip(colors).enumerate() {
            let p = [p[0] * s, p[1] * s];
            let edge = soft(i);
            if let Some(last) = points.last_mut()
                && (last.0[0] - p[0]).abs() < 1e-3
                && (last.0[1] - p[1]).abs() < 1e-3
            {
                last.2 = edge;
                continue;
            }
            points.push((p, c, edge));
        }
        while points.len() > 1 {
            let (first, last) = (points[0].0, points[points.len() - 1].0);
            if (first[0] - last[0]).abs() < 1e-3 && (first[1] - last[1]).abs() < 1e-3 {
                points.pop();
            } else {
                break;
            }
        }
        let n = points.len();
        if n < 3 {
            return;
        }
        let area: f32 = (0..n)
            .map(|i| {
                let (a, b) = (points[i].0, points[(i + 1) % n].0);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        if area.abs() < 1e-6 {
            return;
        }
        // Outward unit normals, whichever way the outline winds.
        let turn = area.signum();
        let normals: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let (a, b) = (points[i].0, points[(i + 1) % n].0);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let len = dx.hypot(dy);
                [dy / len * turn, -dx / len * turn]
            })
            .collect();
        // How far each point moves so that each soft edge moves half a
        // pixel: in for the solid fill, out for where the fade ends.
        const HALF: f32 = 0.5;
        let offsets: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let j = (i + n - 1) % n;
                let (n1, n2) = (normals[j], normals[i]);
                let d1 = if points[j].2 { HALF } else { 0.0 };
                let d2 = if points[i].2 { HALF } else { 0.0 };
                let det = n1[0] * n2[1] - n1[1] * n2[0];
                let o = if det.abs() < 1e-4 {
                    let d = d1.max(d2);
                    [(n1[0] + n2[0]) / 2.0 * d, (n1[1] + n2[1]) / 2.0 * d]
                } else {
                    [(d1 * n2[1] - d2 * n1[1]) / det, (n1[0] * d2 - n2[0] * d1) / det]
                };
                // A sharp corner's miter would spike: cap it.
                let len = o[0].hypot(o[1]);
                if len > 4.0 * HALF {
                    [o[0] / len * 4.0 * HALF, o[1] / len * 4.0 * HALF]
                } else {
                    o
                }
            })
            .collect();
        let uv = self.atlas.white_uv();
        let base = self.vertices.len() as u32;
        for (i, &(p, color, _)) in points.iter().enumerate() {
            let o = offsets[i];
            self.vertices
                .push(HudVertex::new([p[0] - o[0], p[1] - o[1]], uv, color));
        }
        for (i, &(p, color, _)) in points.iter().enumerate() {
            let o = offsets[i];
            self.vertices.push(HudVertex::new(
                [p[0] + o[0], p[1] + o[1]],
                uv,
                [color[0], color[1], color[2], 0.0],
            ));
        }
        let n32 = n as u32;
        if let Some((c, color)) = centre {
            let middle = base + 2 * n32;
            self.vertices.push(HudVertex::new([c[0] * s, c[1] * s], uv, color));
            for i in 0..n32 {
                self.indices
                    .extend_from_slice(&[middle, base + i, base + (i + 1) % n32]);
            }
        } else {
            for i in 1..n32 - 1 {
                self.indices.extend_from_slice(&[base, base + i, base + i + 1]);
            }
        }
        for i in 0..n32 {
            if !points[i as usize].2 {
                continue;
            }
            let k = (i + 1) % n32;
            let (inner_a, inner_b, outer_a, outer_b) = (base + i, base + k, base + n32 + i, base + n32 + k);
            self.indices
                .extend_from_slice(&[inner_a, outer_a, inner_b, inner_b, outer_a, outer_b]);
        }
    }

    /// A canvas `createRadialGradient` from one centre: `stops` are
    /// (radius, colour) in CSS pixels, ascending. Inside the first radius
    /// is its colour; past the last, nothing is drawn.
    pub fn radial_gradient(&mut self, cx: f32, cy: f32, stops: &[(f32, [f32; 4])]) {
        const SEGMENTS: usize = 64;
        let Some(&(r0, c0)) = stops.first() else {
            return;
        };
        let at = |r: f32, i: usize| {
            let a = i as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
            [cx + r * a.cos(), cy + r * a.sin()]
        };
        if c0[3] > 0.0 && r0 > 0.0 {
            let mut points = Vec::with_capacity(SEGMENTS + 1);
            points.push([cx, cy]);
            points.extend((0..=SEGMENTS).map(|i| at(r0, i)));
            self.polygon_hard(&points, &vec![c0; points.len()]);
        }
        for pair in stops.windows(2) {
            let ((ra, ca), (rb, cb)) = (pair[0], pair[1]);
            if ca[3] <= 0.0 && cb[3] <= 0.0 {
                continue;
            }
            for i in 0..SEGMENTS {
                self.polygon_hard(&[at(ra, i), at(rb, i), at(rb, i + 1), at(ra, i + 1)], &[ca, cb, cb, ca]);
            }
        }
    }

    /// The width of `text` in CSS pixels.
    #[must_use]
    pub fn measure(&self, text: &str, style: &TextStyle) -> f32 {
        let Some(font) = self.fonts.get(style.font.0) else {
            return 0.0;
        };
        let px = (style.size * self.scale).round().max(1.0);
        let width: f32 = text
            .chars()
            .map(|ch| font.advance(font.glyph(ch), px) + style.letter_spacing * self.scale)
            .sum();
        width / self.scale
    }

    /// Ascent and descent of a style's font in CSS pixels.
    #[must_use]
    pub fn line_metrics(&self, style: &TextStyle) -> (f32, f32) {
        let Some(font) = self.fonts.get(style.font.0) else {
            return (style.size * 0.8, style.size * 0.2);
        };
        let px = (style.size * self.scale).round().max(1.0);
        let (ascent, descent) = font.vertical(px);
        (ascent / self.scale, descent / self.scale)
    }

    /// Draws `text` with its baseline at `y` (CSS pixels); returns its
    /// width.
    pub fn text(&mut self, x: f32, y: f32, text: &str, style: &TextStyle) -> f32 {
        let width = self.measure(text, style);
        let left = match style.align {
            Align::Left => x,
            Align::Center => x - width / 2.0,
            Align::Right => x - width,
        };
        if let Some((offset, color)) = style.shadow {
            self.run(left + offset[0], y + offset[1], text, style, color);
        }
        self.run(left, y, text, style, style.color);
        width
    }

    /// Draws `text` centred vertically in a box from `top` that is
    /// `height` tall (a flex row's `align-items: center`).
    pub fn text_in_box(&mut self, x: f32, top: f32, height: f32, text: &str, style: &TextStyle) -> f32 {
        let (ascent, descent) = self.line_metrics(style);
        let baseline = top + (height + ascent - descent) / 2.0;
        self.text(x, baseline, text, style)
    }

    /// `writing-mode: vertical-rl`: `text` turned a quarter clockwise,
    /// read top to bottom in a column whose left edge is `x` and top `y`
    /// (CSS pixels), its glyphs' tops to the right. The column is a line
    /// of the font wide; returns its length.
    pub fn text_vertical(&mut self, x: f32, y: f32, text: &str, style: &TextStyle) -> f32 {
        let length = self.measure(text, style);
        let (_, descent) = self.line_metrics(style);
        let baseline = x + descent;
        if let Some((offset, color)) = style.shadow {
            self.run_turned(
                Some((baseline + offset[0], y + offset[1])),
                0.0,
                0.0,
                text,
                style,
                color,
            );
        }
        self.run_turned(Some((baseline, y)), 0.0, 0.0, text, style, style.color);
        length
    }

    fn run(&mut self, x: f32, y: f32, text: &str, style: &TextStyle, color: [f32; 4]) {
        self.run_turned(None, x, y, text, style, color);
    }

    /// Lays `text` out along a baseline from (`x`, `y`); with `turned`,
    /// along a vertical baseline at `turned.0` from `turned.1` downwards,
    /// turned a quarter clockwise.
    fn run_turned(
        &mut self,
        turned: Option<(f32, f32)>,
        x: f32,
        y: f32,
        text: &str,
        style: &TextStyle,
        color: [f32; 4],
    ) {
        if self.fonts.get(style.font.0).is_none() || color[3] <= 0.0 {
            return;
        }
        let px = (style.size * self.scale).round().max(1.0);
        if !px.is_finite() {
            return;
        }
        // Rasterized at most `MAX_GLYPH_PX`, then stretched by `stretch`.
        let raster = px.min(MAX_GLYPH_PX);
        let stretch = px / raster;
        let (x, y) = turned.map_or((x, y), |_| (0.0, 0.0));
        let mut pen = (x * self.scale).round();
        let baseline = (y * self.scale).round();
        // A point of the flat run, placed: (pen, baseline) along the
        // column from its top, the glyphs' tops to its right.
        let origin = turned.map(|(bx, top)| ((bx * self.scale).round(), (top * self.scale).round()));
        let place = |p: [f32; 2]| match origin {
            Some((bx, top)) => [bx - p[1], top + p[0]],
            None => p,
        };
        let inv = 1.0 / self.atlas.size as f32;
        for ch in text.chars() {
            let font = &self.fonts[style.font.0];
            let glyph = font.glyph(ch);
            let advance = font.advance(glyph, px);
            let key = (style.font.0, glyph, raster as u32);
            let placed = match self.atlas.get(key) {
                Some(placed) => placed,
                None => {
                    let bitmap = font.rasterize(&mut self.context, glyph, raster).unwrap_or_default();
                    let placed = self.atlas.insert(
                        key,
                        bitmap.left,
                        bitmap.top,
                        bitmap.width,
                        bitmap.height,
                        &bitmap.coverage,
                    );
                    if placed.is_none() && bitmap.width > 0 && self.atlas.get(key).is_none() {
                        // Full: start over; this frame's earlier glyphs
                        // draw from texels that change, for one frame.
                        self.atlas.clear();
                        self.atlas.insert(
                            key,
                            bitmap.left,
                            bitmap.top,
                            bitmap.width,
                            bitmap.height,
                            &bitmap.coverage,
                        )
                    } else {
                        placed
                    }
                }
            };
            if let Some(g) = placed {
                let [gx, gy, gw, gh] = g.rect;
                let p0 = [pen + g.left as f32 * stretch, baseline - g.top as f32 * stretch];
                let p1 = [p0[0] + gw as f32 * stretch, p0[1] + gh as f32 * stretch];
                let uv0 = [gx as f32 * inv, gy as f32 * inv];
                let uv1 = [(gx + gw) as f32 * inv, (gy + gh) as f32 * inv];
                self.quad_corners(
                    [place(p0), place([p1[0], p0[1]]), place([p0[0], p1[1]]), place(p1)],
                    uv0,
                    uv1,
                    color,
                );
            }
            pen += (advance + style.letter_spacing * self.scale).round();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_switch_texture_and_switch_back() {
        let mut hud = Hud2d::new();
        hud.begin(100.0, 100.0, 1.0);
        hud.rect(0.0, 0.0, 10.0, 10.0, [1.0; 4]);
        hud.image(HudImage(3), 0.0, 0.0, 10.0, 10.0, [0.0; 2], [1.0; 2], [1.0; 4]);
        hud.image(HudImage(3), 10.0, 0.0, 10.0, 10.0, [0.0; 2], [1.0; 2], [1.0; 4]);
        hud.rect(0.0, 0.0, 10.0, 10.0, [1.0; 4]);
        let batch = |first_index, image| HudBatch { first_index, image };
        // One run of the image between two of the atlas.
        assert_eq!(hud.batches, [batch(6, Some(HudImage(3))), batch(18, None)]);
        // An image drawn first needs no leading atlas run, nor one that
        // draws nothing.
        hud.begin(100.0, 100.0, 1.0);
        hud.image(HudImage(1), 0.0, 0.0, 0.0, 10.0, [0.0; 2], [1.0; 2], [1.0; 4]);
        assert!(hud.batches.is_empty());
        hud.image(HudImage(1), 0.0, 0.0, 5.0, 10.0, [0.0; 2], [1.0; 2], [1.0; 4]);
        assert_eq!(hud.batches, [batch(0, Some(HudImage(1))), batch(6, None)]);
        hud.image(HudImage(2), 0.0, 0.0, 5.0, 10.0, [0.0; 2], [1.0; 2], [1.0; 4]);
        assert_eq!(
            hud.batches,
            [
                batch(0, Some(HudImage(1))),
                batch(6, Some(HudImage(2))),
                batch(12, None)
            ]
        );
    }

    #[test]
    fn rounded_rects_and_shadows_keep_inside_their_reach() {
        let mut hud = Hud2d::new();
        hud.begin(200.0, 200.0, 2.0);
        hud.rounded_rect(10.0, 20.0, 40.0, 30.0, 8.0, [1.0; 4]);
        let inside = |v: &HudVertex, grow: f32, scale: f32| {
            let [x, y] = v.position;
            x >= (10.0 - grow) * scale - 1e-3
                && x <= (50.0 + grow) * scale + 1e-3
                && y >= (20.0 - grow) * scale - 1e-3
                && y <= (50.0 + grow) * scale + 1e-3
        };
        // Solid points sit on the outline; the fade reaches half a pixel out.
        assert!(hud.vertices.iter().all(|v| inside(v, 0.5, 2.0)));
        assert!(hud.vertices.iter().any(|v| v.color()[3] == 0.0));
        let corner = hud.vertices.iter().filter(|v| v.color()[3] > 0.0).map(|v| v.position);
        // No solid point in the rounded-off corner.
        assert!(corner.clone().all(|[x, y]| !(x < 22.0 && y < 42.0)));
        hud.begin(200.0, 200.0, 1.0);
        hud.rounded_shadow(10.0, 20.0, 40.0, 30.0, 8.0, 12.0, [0.0, 0.0, 0.0, 0.5]);
        assert!(hud.vertices.iter().all(|v| inside(v, 6.0, 1.0)));
        let solid: Vec<_> = hud.vertices.iter().filter(|v| v.color()[3] > 0.0).collect();
        assert!(solid.iter().all(|v| inside(v, -6.0 + 1e-3, 1.0)));
        assert_eq!(hud.indices.len() % 3, 0);
        assert!(hud.indices.iter().all(|&i| (i as usize) < hud.vertices.len()));
        // Nothing for an empty or clear box.
        hud.begin(200.0, 200.0, 1.0);
        hud.rounded_rect(0.0, 0.0, 0.0, 5.0, 2.0, [1.0; 4]);
        hud.rounded_shadow(0.0, 0.0, 5.0, 5.0, 2.0, 4.0, [0.0; 4]);
        assert!(hud.vertices.is_empty());
    }

    #[test]
    fn reads_css_colours() {
        assert_eq!(hex("#ff8000", 1.0), [1.0, 128.0 / 255.0, 0.0, 1.0]);
        assert_eq!(hex("#fff", 0.5), [1.0, 1.0, 1.0, 0.5]);
        assert_eq!(hex("#00000080", 1.0)[3], 128.0 / 255.0);
    }

    #[test]
    fn rects_scale_to_the_target() {
        let mut hud = Hud2d::new();
        hud.begin(200.0, 100.0, 2.0);
        assert_eq!(hud.size(), [100.0, 50.0]);
        hud.rect(10.0, 5.0, 20.0, 10.0, [1.0; 4]);
        hud.outline(0.0, 0.0, 10.0, 10.0, 1.0, [1.0; 4]);
        assert_eq!(hud.vertices[0].position, [20.0, 10.0]);
        assert_eq!(hud.vertices[3].position, [60.0, 30.0]);
        assert_eq!(hud.indices.len(), 6 * 5);
        hud.polygon(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], &[[1.0; 4]; 4]);
        // Two triangles and a fading band of a quad along each edge.
        assert_eq!(hud.indices.len(), 6 * 5 + 6 + 4 * 6);
        assert_eq!(hud.vertices.last().unwrap().position, [-0.5, 8.5]);
        assert_eq!(hud.vertices.last().unwrap().color()[3], 0.0);
        hud.polygon_hard(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], &[[1.0; 4]; 4]);
        assert_eq!(hud.vertices.last().unwrap().position, [0.0, 8.0]);
        // Text without a font draws nothing and measures nothing.
        let style = TextStyle::new(FontId(0), 16.0, [1.0; 4]);
        assert_eq!(hud.text(0.0, 0.0, "x", &style), 0.0);
    }
}

#[cfg(test)]
mod soft_edges {
    use super::*;

    fn positions(hud: &Hud2d) -> Vec<[f32; 2]> {
        hud.vertices.iter().map(|v| v.position).collect()
    }

    #[test]
    fn soft_edges_straddle_the_outline_by_half_a_pixel() {
        let mut hud = Hud2d::new();
        hud.begin(100.0, 100.0, 1.0);
        // Either winding grows outward; a repeated closing point is dropped.
        let square = [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0], [10.0, 10.0]];
        hud.polygon(&square, &[[1.0; 4]; 5]);
        let forward = positions(&hud);
        assert_eq!(forward.len(), 8);
        assert_eq!(forward[0], [10.5, 10.5]);
        assert_eq!(forward[4], [9.5, 9.5]);
        hud.begin(100.0, 100.0, 1.0);
        let mut reversed = square;
        reversed.reverse();
        hud.polygon(&reversed, &[[1.0; 4]; 5]);
        assert_eq!(positions(&hud)[0], [10.5, 10.5]);
        assert_eq!(positions(&hud)[4], [9.5, 9.5]);
    }

    #[test]
    fn hard_edges_stay_on_the_outline() {
        let mut hud = Hud2d::new();
        hud.begin(100.0, 100.0, 2.0);
        // The right edge (1, from the second point) is a cut between pieces.
        let square = [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]];
        hud.shape(Some(([15.0, 15.0], [1.0; 4])), &square, &[[1.0; 4]; 4], &|i| i != 1);
        let p = positions(&hud);
        // Target pixels: the corners on the cut slide along it.
        assert_eq!(p[1], [40.0, 20.5]);
        assert_eq!(p[2], [40.0, 39.5]);
        assert_eq!(p[0], [20.5, 20.5]);
        assert_eq!(p[8], [30.0, 30.0]);
        // Four fan triangles and three bands.
        assert_eq!(hud.indices.len(), 4 * 3 + 3 * 6);
        // Nothing for a shape with no area.
        hud.begin(100.0, 100.0, 1.0);
        hud.polygon(&[[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]], &[[1.0; 4]; 3]);
        assert!(hud.indices.is_empty());
    }
}

#[cfg(test)]
mod with_a_font {
    use super::*;

    #[test]
    fn lays_out_text_when_given_a_font() {
        let Ok(path) = std::env::var("SHAGGER_TEST_FONT") else {
            return;
        };
        let mut hud = Hud2d::new();
        let font = hud.add_font(Font::from_bytes(std::fs::read(path).unwrap()).unwrap());
        hud.begin(800.0, 600.0, 1.0);
        let style = TextStyle::new(font, 32.0, [1.0; 4]);
        let one = hud.measure("8", &style);
        assert!(one > 8.0 && one < 32.0, "{one}");
        assert!((hud.measure("88", &style.spacing(2.0)) - 2.0 * (one + 2.0)).abs() < 0.01);
        let w = hud.text(400.0, 300.0, "8:05", &style.align(Align::Center));
        assert_eq!(hud.indices.len(), 6 * 4);
        let (left, right) = (hud.vertices[0].position[0], hud.vertices[12].position[0]);
        assert!(
            left >= 400.0 - w / 2.0 - 1.0 && right < 400.0 + w / 2.0,
            "{left} {right} {w}"
        );
        // The glyphs are in the atlas now, and a second run adds none.
        let used = hud.atlas.pixels.iter().filter(|&&p| p > 0).count();
        hud.text(0.0, 50.0, "58:0", &style);
        assert_eq!(hud.atlas.pixels.iter().filter(|&&p| p > 0).count(), used);
    }

    #[test]
    fn outlines_text_with_a_band_of_stamps_under_the_fill() {
        let Ok(path) = std::env::var("SHAGGER_TEST_FONT") else {
            return;
        };
        let mut hud = Hud2d::new();
        let font = hud.add_font(Font::from_bytes(std::fs::read(path).unwrap()).unwrap());
        hud.begin(800.0, 600.0, 1.0);
        let style = TextStyle::new(font, 32.0, [1.0; 4]);
        let plain = hud.text(100.0, 100.0, "8", &style);
        let quads = hud.indices.len() / 6;
        let outlined = hud.text_outlined(100.0, 100.0, "8", &style, 4.0, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(plain, outlined);
        // Two rings of sixteen stamps, then the fill, last.
        assert_eq!(hud.indices.len() / 6 - quads, 33 * quads);
        assert_eq!(hud.vertices.last().unwrap().color(), [1.0; 4]);
    }

    #[test]
    fn draws_huge_text_from_a_capped_glyph() {
        let Ok(path) = std::env::var("SHAGGER_TEST_FONT") else {
            return;
        };
        let mut hud = Hud2d::new();
        let font = hud.add_font(Font::from_bytes(std::fs::read(path).unwrap()).unwrap());
        hud.begin(800.0, 600.0, 1.0);
        // A bomb site's letter a hair from the camera: once a freeze.
        let started = std::time::Instant::now();
        hud.text(400.0, 300.0, "A", &TextStyle::new(font, 120_000.0, [1.0; 4]));
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        let ys: Vec<f32> = hud.vertices.iter().map(|v| v.position[1]).collect();
        let tall = ys.iter().copied().fold(f32::MIN, f32::max) - ys.iter().copied().fold(f32::MAX, f32::min);
        assert!(tall > 50_000.0, "stretched to its size: {tall}");
        let inked = hud.atlas.pixels.iter().filter(|&&p| p > 0).count();
        assert!(inked < (MAX_GLYPH_PX * MAX_GLYPH_PX) as usize, "{inked}");
        // A size past measure draws nothing.
        let before = hud.indices.len();
        hud.text(0.0, 0.0, "A", &TextStyle::new(font, f32::INFINITY, [1.0; 4]));
        assert_eq!(hud.indices.len(), before);
    }

    #[test]
    fn turns_vertical_text_a_quarter_clockwise() {
        let Ok(path) = std::env::var("SHAGGER_TEST_FONT") else {
            return;
        };
        let mut hud = Hud2d::new();
        let font = hud.add_font(Font::from_bytes(std::fs::read(path).unwrap()).unwrap());
        hud.begin(800.0, 600.0, 1.0);
        let style = TextStyle::new(font, 20.0, [1.0; 4]);
        let length = hud.text_vertical(100.0, 50.0, "TIME", &style);
        assert_eq!(hud.indices.len(), 6 * 4);
        let (ascent, descent) = hud.line_metrics(&style);
        for v in &hud.vertices {
            let [x, y] = v.position;
            assert!(x >= 99.0 && x <= 100.0 + ascent + descent + 1.0, "{x}");
            assert!(y >= 49.0 && y <= 50.0 + length + 1.0, "{y}");
        }
        // Top left of the T's glyph is its top right on screen: the
        // glyph's top faces right.
        let [tl, tr, bl, _] = [0, 1, 2, 3].map(|i| hud.vertices[i].position);
        assert!(tl[0] > bl[0] && (tl[1] - bl[1]).abs() < 0.01, "{tl:?} {bl:?}");
        assert!(tr[1] > tl[1], "{tl:?} {tr:?}");
    }
}
