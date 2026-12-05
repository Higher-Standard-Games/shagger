use font8x8::UnicodeFonts;

pub type Color = [f32; 4];
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}
impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    pub fn contains(&self, p: [f32; 2]) -> bool {
        p[0] >= self.x && p[0] <= self.x + self.w && p[1] >= self.y && p[1] <= self.y + self.h
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Vertex {
    position: [f32; 2],
    /// Texture coordinate (images, text), or the position relative to a panel's centre.
    uv: [f32; 2],
    color: Color,
    /// Outline (text) or border (panel) colour.
    second: Color,
    /// Panel half width, half height, corner radius and border width.
    shape: [f32; 4],
    /// Kind (`FLAT`, `IMAGE`, `TEXT`, `PANEL`) and its parameters: text outline and softening
    /// in distance-field units, panel edge softening in pixels.
    mode: [f32; 4],
}
const FLAT: f32 = 0.0;
const IMAGE: f32 = 1.0;
const TEXT: f32 = 2.0;
const PANEL: f32 = 3.0;

/// A run of overlay vertices drawn with one texture (or none), in painter's order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Batch {
    pub texture: Option<crate::immediate::resources::TextureHandle>,
    pub start: u32,
}

/// Horizontal anchoring of a label at its `at` point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
}
/// A soft drop shadow: offset in pixels, blur radius in pixels, colour.
#[derive(Clone, Copy, Debug)]
pub struct Shadow {
    pub offset: [f32; 2],
    pub blur: f32,
    pub color: Color,
}
/// How `Frame::label` draws text: size in pixels per em, fill colour, an optional outline
/// (width in pixels, at most about an eighth of the size) and drop shadow, and alignment.
#[derive(Clone, Copy, Debug)]
pub struct TextStyle {
    pub size: f32,
    pub color: Color,
    pub outline: f32,
    pub outline_color: Color,
    pub shadow: Option<Shadow>,
    pub align: Align,
}
impl TextStyle {
    pub fn new(size: f32, color: Color) -> Self {
        Self {
            size,
            color,
            outline: 0.0,
            outline_color: color,
            shadow: None,
            align: Align::Left,
        }
    }
    pub fn outlined(self, width: f32, color: Color) -> Self {
        Self {
            outline: width,
            outline_color: color,
            ..self
        }
    }
    pub fn shadowed(self, shadow: Shadow) -> Self {
        Self {
            shadow: Some(shadow),
            ..self
        }
    }
    pub fn aligned(self, align: Align) -> Self {
        Self { align, ..self }
    }
}
/// A rounded panel: fill, corner radius, an optional border (width, colour) and drop shadow.
/// A radius of half the shorter side makes a pill; equal sides, a circle.
#[derive(Clone, Copy, Debug)]
pub struct PanelStyle {
    pub fill: Color,
    pub radius: f32,
    pub border: f32,
    pub border_color: Color,
    pub shadow: Option<Shadow>,
}
impl PanelStyle {
    pub fn new(fill: Color, radius: f32) -> Self {
        Self {
            fill,
            radius,
            border: 0.0,
            border_color: fill,
            shadow: None,
        }
    }
    pub fn bordered(self, width: f32, color: Color) -> Self {
        Self {
            border: width,
            border_color: color,
            ..self
        }
    }
    pub fn shadowed(self, shadow: Shadow) -> Self {
        Self {
            shadow: Some(shadow),
            ..self
        }
    }
}

/// Immediate drawing in an application-defined logical pixel space.
pub struct Frame {
    pub(crate) vertices: Vec<Vertex>,
    pub(crate) batches: Vec<Batch>,
    /// The logical rectangle the window shows: the configured size at the origin when
    /// letterboxed, and more around it with `CanvasLayout::Extend`.
    bounds: Rect,
    pub clear: Color,
    pub scene: crate::immediate::scene::Scene3d,
}
impl Frame {
    pub fn new(size: [f32; 2]) -> Self {
        Self {
            vertices: Vec::with_capacity(32768),
            batches: Vec::new(),
            bounds: Rect::new(0.0, 0.0, size[0], size[1]),
            clear: [0.025, 0.035, 0.045, 1.0],
            scene: crate::immediate::scene::Scene3d::default(),
        }
    }
    /// The logical rectangle visible in the window this frame (see `CanvasLayout`): anchor
    /// edge-hugging elements to it; the configured size stays the safe area at the origin.
    pub fn bounds(&self) -> Rect {
        self.bounds
    }
    /// Sets the logical rectangle the window shows this frame: the
    /// renderer's `bounds` for the surface size, before drawing.
    pub fn set_bounds(&mut self, bounds: Rect) {
        self.bounds = bounds;
    }
    pub fn reset(&mut self) {
        self.vertices.clear();
        self.batches.clear();
        self.scene.clear();
    }
    /// Starts a batch for `texture` unless the current one can take it: untextured vertices
    /// fit any batch, and a batch that has drawn nothing textured yet adopts the texture.
    fn bind(&mut self, texture: Option<crate::immediate::resources::TextureHandle>) {
        let Some(texture) = texture else {
            if self.batches.is_empty() {
                self.batches.push(Batch {
                    texture: None,
                    start: 0,
                });
            }
            return;
        };
        match self.batches.last_mut() {
            Some(batch) if batch.texture == Some(texture) => {}
            Some(batch) if batch.texture.is_none() => batch.texture = Some(texture),
            _ => self.batches.push(Batch {
                texture: Some(texture),
                start: self.vertices.len() as u32,
            }),
        }
    }
    fn vertex(&mut self, p: [f32; 2], uv: [f32; 2], color: Color, extra: (Color, [f32; 4], [f32; 4])) {
        let b = self.bounds;
        self.vertices.push(Vertex {
            position: [(p[0] - b.x) / b.w * 2.0 - 1.0, 1.0 - (p[1] - b.y) / b.h * 2.0],
            uv,
            color,
            second: extra.0,
            shape: extra.1,
            mode: extra.2,
        });
    }
    /// Two triangles over `r`, with corner coordinates `uv` (x, y, w, h) and shared extras.
    fn quad(&mut self, r: Rect, uv: [f32; 4], color: Color, extra: (Color, [f32; 4], [f32; 4])) {
        let (x0, y0, x1, y1) = (r.x, r.y, r.x + r.w, r.y + r.h);
        let (u0, v0, u1, v1) = (uv[0], uv[1], uv[0] + uv[2], uv[1] + uv[3]);
        for (p, t) in [
            ([x0, y0], [u0, v0]),
            ([x1, y0], [u1, v0]),
            ([x0, y1], [u0, v1]),
            ([x0, y1], [u0, v1]),
            ([x1, y0], [u1, v0]),
            ([x1, y1], [u1, v1]),
        ] {
            self.vertex(p, t, color, extra);
        }
    }
    pub fn triangle(&mut self, points: [[f32; 2]; 3], color: Color) {
        self.bind(None);
        for p in points {
            self.vertex(p, [0.0; 2], color, (color, [0.0; 4], [FLAT, 0.0, 0.0, 0.0]));
        }
    }
    /// A retained texture (or its `uv` region, in 0..1 texture coordinates) over `r`, tinted.
    pub fn image(&mut self, texture: crate::immediate::resources::TextureHandle, r: Rect, uv: Rect, tint: Color) {
        self.bind(Some(texture));
        self.quad(
            r,
            [uv.x, uv.y, uv.w, uv.h],
            tint,
            (tint, [0.0; 4], [IMAGE, 0.0, 0.0, 0.0]),
        );
    }
    /// A rounded panel over `r` (see `PanelStyle`), its shadow first when it has one.
    pub fn panel(&mut self, r: Rect, style: &PanelStyle) {
        self.bind(None);
        if let Some(shadow) = style.shadow {
            let moved = Rect::new(r.x + shadow.offset[0], r.y + shadow.offset[1], r.w, r.h);
            self.panel_quad(moved, style.radius, 0.0, shadow.color, shadow.color, shadow.blur);
        }
        let border = if style.border > 0.0 {
            style.border_color
        } else {
            style.fill
        };
        self.panel_quad(r, style.radius, style.border, style.fill, border, 0.0);
    }
    fn panel_quad(&mut self, r: Rect, radius: f32, border: f32, fill: Color, edge: Color, soft: f32) {
        // Grown so the anti-aliased (or blurred) edge has room.
        let grow = soft + 1.5;
        let (hw, hh) = (r.w * 0.5, r.h * 0.5);
        let radius = radius.clamp(0.0, hw.min(hh));
        self.quad(
            Rect::new(r.x - grow, r.y - grow, r.w + 2.0 * grow, r.h + 2.0 * grow),
            [-hw - grow, -hh - grow, 2.0 * (hw + grow), 2.0 * (hh + grow)],
            fill,
            (edge, [hw, hh, radius, border], [PANEL, soft, 0.0, 0.0]),
        );
    }
    /// Draws one line of `text` in `font` (see `TextStyle`): `at` is the anchor on the line's
    /// top edge (left, centre or right by `align`). Returns the line's box. Nothing is drawn
    /// until the font is uploaded.
    pub fn label(&mut self, font: &crate::immediate::text::Font, at: [f32; 2], text: &str, style: &TextStyle) -> Rect {
        let size = style.size.max(0.1);
        let width = font.measure(text, size);
        let left = match style.align {
            Align::Left => at[0],
            Align::Center => at[0] - width * 0.5,
            Align::Right => at[0] - width,
        };
        let line = Rect::new(left, at[1], width, font.ascent(size) + font.descent(size));
        let Some(texture) = font.texture() else {
            return line;
        };
        self.bind(Some(texture));
        // Field units per pixel at this size: the field spans 2 x spread em from 0 to 1.
        let per_px = 1.0 / (2.0 * size * font.spread());
        // At most most of the field's spread: further out the outline would fill the glyph
        // cell's padding and show it as a box.
        let outline = (style.outline * per_px).clamp(0.0, 0.4);
        let quads = font.layout(text, [left, at[1] + font.ascent(size)], size);
        if let Some(shadow) = style.shadow {
            let soft = (shadow.blur * per_px).min(0.45);
            for (r, uv) in &quads {
                let r = Rect::new(r[0] + shadow.offset[0], r[1] + shadow.offset[1], r[2], r[3]);
                self.quad(
                    r,
                    [uv[0], uv[1], uv[2] - uv[0], uv[3] - uv[1]],
                    shadow.color,
                    (shadow.color, [0.0; 4], [TEXT, outline, soft, 0.0]),
                );
            }
        }
        let edge = if style.outline > 0.0 {
            style.outline_color
        } else {
            style.color
        };
        for (r, uv) in quads {
            self.quad(
                Rect::new(r[0], r[1], r[2], r[3]),
                [uv[0], uv[1], uv[2] - uv[0], uv[3] - uv[1]],
                style.color,
                (edge, [0.0; 4], [TEXT, outline, 0.0, 0.0]),
            );
        }
        line
    }
    pub fn rect(&mut self, r: Rect, c: Color) {
        self.triangle([[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h]], c);
        self.triangle([[r.x, r.y + r.h], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h]], c);
    }
    pub fn line(&mut self, a: [f32; 2], b: [f32; 2], width: f32, c: Color) {
        let d = [b[0] - a[0], b[1] - a[1]];
        let len = d[0].hypot(d[1]);
        if len < 0.001 {
            return;
        }
        let n = [-d[1] / len * width * 0.5, d[0] / len * width * 0.5];
        let p = [
            [a[0] + n[0], a[1] + n[1]],
            [b[0] + n[0], b[1] + n[1]],
            [b[0] - n[0], b[1] - n[1]],
            [a[0] - n[0], a[1] - n[1]],
        ];
        self.triangle([p[0], p[1], p[2]], c);
        self.triangle([p[0], p[2], p[3]], c);
    }
    pub fn circle(&mut self, p: [f32; 2], r: f32, c: Color) {
        for i in 0..32 {
            let a = i as f32 * std::f32::consts::TAU / 32.0;
            let b = (i + 1) as f32 * std::f32::consts::TAU / 32.0;
            self.triangle(
                [
                    p,
                    [p[0] + a.cos() * r, p[1] + a.sin() * r],
                    [p[0] + b.cos() * r, p[1] + b.sin() * r],
                ],
                c,
            );
        }
    }
    pub fn ring(&mut self, p: [f32; 2], r: f32, width: f32, c: Color) {
        for i in 0..64 {
            let a = i as f32 * std::f32::consts::TAU / 64.0;
            let b = (i + 1) as f32 * std::f32::consts::TAU / 64.0;
            self.line(
                [p[0] + a.cos() * r, p[1] + a.sin() * r],
                [p[0] + b.cos() * r, p[1] + b.sin() * r],
                width,
                c,
            );
        }
    }
    pub fn text(&mut self, p: [f32; 2], text: &str, scale: f32, c: Color) {
        let mut x = p[0];
        let mut y = p[1];
        for ch in text.chars() {
            if ch == '\n' {
                x = p[0];
                y += scale * 11.0;
                continue;
            }
            if let Some(rows) = font8x8::BASIC_FONTS.get(ch) {
                for (row, bits) in rows.iter().enumerate() {
                    for col in 0..8 {
                        if bits & (1 << col) != 0 {
                            self.rect(
                                Rect::new(x + col as f32 * scale, y + row as f32 * scale, scale, scale),
                                c,
                            );
                        }
                    }
                }
            }
            x += scale * 8.0;
        }
    }
    pub fn text_width(text: &str, scale: f32) -> f32 {
        text.chars().count() as f32 * 8.0 * scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::immediate::resources::TextureHandle;
    // The browser build of wgpu does not carry naga; native validation covers both.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_overlay_shader_parses_and_validates() {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(include_str!("flat.wgsl"))
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(include_str!("flat.wgsl"))));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }
    #[test]
    fn overlay_batches_split_only_where_the_texture_changes() {
        let mut f = Frame::new([100.0, 100.0]);
        f.rect(Rect::new(0.0, 0.0, 10.0, 10.0), [1.0; 4]);
        f.panel(Rect::new(0.0, 0.0, 20.0, 10.0), &PanelStyle::new([1.0; 4], 4.0));
        // An untextured batch adopts the first texture; the same texture continues it.
        f.image(
            TextureHandle(7),
            Rect::new(0.0, 0.0, 5.0, 5.0),
            Rect::new(0.0, 0.0, 1.0, 1.0),
            [1.0; 4],
        );
        f.rect(Rect::new(0.0, 0.0, 10.0, 10.0), [1.0; 4]);
        f.image(
            TextureHandle(7),
            Rect::new(0.0, 0.0, 5.0, 5.0),
            Rect::new(0.0, 0.0, 1.0, 1.0),
            [1.0; 4],
        );
        assert_eq!(f.batches.len(), 1);
        f.image(
            TextureHandle(9),
            Rect::new(0.0, 0.0, 5.0, 5.0),
            Rect::new(0.0, 0.0, 1.0, 1.0),
            [1.0; 4],
        );
        assert_eq!(f.batches.len(), 2);
        assert_eq!(f.batches[1].start as usize, f.vertices.len() - 6);
        f.reset();
        assert!(f.batches.is_empty() && f.vertices.is_empty());
    }
    #[test]
    fn a_panel_carries_its_shape_and_a_shadow_draws_first_and_softer() {
        let mut f = Frame::new([100.0, 100.0]);
        let style = PanelStyle::new([1.0; 4], 6.0)
            .bordered(3.0, [0.0, 0.0, 0.0, 1.0])
            .shadowed(Shadow {
                offset: [2.0, 3.0],
                blur: 4.0,
                color: [0.0, 0.0, 0.0, 0.4],
            });
        f.panel(Rect::new(10.0, 20.0, 40.0, 20.0), &style);
        assert_eq!(f.vertices.len(), 12);
        let (shadow, body) = (f.vertices[0], f.vertices[6]);
        assert_eq!(shadow.mode[0], PANEL);
        assert_eq!(shadow.mode[1], 4.0, "blurred");
        assert_eq!(body.mode[1], 0.0, "crisp");
        assert_eq!(body.shape, [20.0, 10.0, 6.0, 3.0]);
        assert_eq!(body.second, [0.0, 0.0, 0.0, 1.0]);
        // The corner radius never exceeds half the shorter side: a pill at most.
        f.panel(Rect::new(0.0, 0.0, 40.0, 10.0), &PanelStyle::new([1.0; 4], 50.0));
        assert_eq!(f.vertices.last().unwrap().shape[2], 5.0);
    }
}
