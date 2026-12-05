//! Font text for the 2D overlay: an application supplies TTF/OTF bytes; the engine builds one
//! signed-distance-field glyph atlas from them (so outlines, soft shadows and any size come from
//! a single texture), measures strings and lays them out for `Frame::label`.
//!
//! Design references reviewed first: Bevy's `bevy_text` (`font_atlas.rs`, `font_atlas_set.rs`;
//! https://github.com/bevyengine/bevy, main, 2026-11-03), which rasterises coverage bitmaps per
//! font size into dynamic atlases with `parley`/`swash`. This module is independently written
//! and differs on purpose: one distance-field atlas per font, rasterised once with `ab_glyph`
//! and an exact Euclidean distance transform (Felzenszwalb and Huttenlocher, "Distance
//! Transforms of Sampled Functions", 2012). No Bevy code is copied.
use crate::immediate::resources::{Resources, Sampling, Texture, TextureHandle};
use ab_glyph::{Font as _, FontVec, PxScale, VariableFont, point};
use std::collections::HashMap;

/// Atlas pixels per em the glyphs are rasterised at, and the distance (in those pixels) the
/// field spans either side of an edge: outlines and shadows up to about `SPREAD / RASTER` em.
const RASTER: f32 = 64.0;
const SPREAD: f32 = 10.0;
const ATLAS_WIDTH: usize = 1024;
/// Empty atlas pixels between glyph cells. Small text samples the atlas's mip levels, where a
/// texel averages 4, 8 or 16 base pixels: with the cells' own padding this keeps those
/// averages from reaching a neighbouring glyph (1 px let slivers of neighbours show).
const GUTTER: usize = 12;

/// Where one glyph lives in the atlas and how it sits on the pen, in em units.
#[derive(Clone, Copy, Debug)]
struct Glyph {
    uv: [f32; 4],
    /// Offset of the atlas cell's top-left from the pen on the baseline, and its size.
    offset: [f32; 2],
    size: [f32; 2],
    advance: f32,
}

/// A loaded font: glyph metrics and a distance-field atlas (`upload` it before drawing).
pub struct Font {
    font: FontVec,
    glyphs: HashMap<char, Glyph>,
    /// Ascent and descent (negative) per em, and the line height per em.
    ascent: f32,
    descent: f32,
    line: f32,
    atlas: Option<Texture>,
    handle: Option<TextureHandle>,
}

/// Errors loading a font.
#[derive(Debug)]
pub struct FontError(pub String);
impl std::fmt::Display for FontError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Font {
    /// Printable ASCII and Latin-1, plus typographic dashes and quotes.
    pub const DEFAULT_CHARS: &'static str = "\u{2013}\u{2014}\u{2018}\u{2019}\u{201C}\u{201D}\u{2026}\u{20AC}";

    /// Loads TTF/OTF bytes and builds the atlas for the default characters. `weight` sets a
    /// variable font's `wght` axis (ignored by static fonts).
    pub fn from_bytes(bytes: Vec<u8>, weight: Option<f32>) -> Result<Self, FontError> {
        let mut font = FontVec::try_from_vec(bytes).map_err(|e| FontError(e.to_string()))?;
        if let Some(weight) = weight {
            font.set_variation(b"wght", weight);
        }
        let upem = font
            .units_per_em()
            .ok_or(FontError("font has no units per em".into()))?;
        let chars: Vec<char> = (32u8..127)
            .map(char::from)
            .chain((160u8..=255).map(char::from))
            .chain(Self::DEFAULT_CHARS.chars())
            .collect();
        let mut font = Self {
            ascent: font.ascent_unscaled() / upem,
            descent: font.descent_unscaled() / upem,
            line: (font.ascent_unscaled() - font.descent_unscaled() + font.line_gap_unscaled()) / upem,
            font,
            glyphs: HashMap::new(),
            atlas: None,
            handle: None,
        };
        font.build(&chars, upem)?;
        Ok(font)
    }
    fn build(&mut self, chars: &[char], upem: f32) -> Result<(), FontError> {
        // ab_glyph scales by the font's height (ascent - descent); RASTER is per em.
        let height = (self.ascent - self.descent) * RASTER;
        let scale = PxScale::from(height);
        let pad = SPREAD.ceil() as i32 + 1;
        let mut fields: Vec<(char, Glyph, usize, usize, Vec<u8>)> = Vec::new();
        for &c in chars {
            let id = self.font.glyph_id(c);
            if id.0 == 0 && c != ' ' {
                continue;
            }
            let advance = self.font.h_advance_unscaled(id) / upem;
            let outlined = self
                .font
                .outline_glyph(id.with_scale_and_position(scale, point(0.0, 0.0)));
            let Some(outlined) = outlined else {
                self.glyphs.insert(
                    c,
                    Glyph {
                        uv: [0.0; 4],
                        offset: [0.0; 2],
                        size: [0.0; 2],
                        advance,
                    },
                );
                continue;
            };
            let bounds = outlined.px_bounds();
            let w = bounds.width().ceil() as i32 + 2 * pad;
            let h = bounds.height().ceil() as i32 + 2 * pad;
            let mut coverage = vec![0.0f32; (w * h) as usize];
            outlined.draw(|x, y, c| {
                let (x, y) = (x as i32 + pad, y as i32 + pad);
                if (0..w).contains(&x) && (0..h).contains(&y) {
                    coverage[(y * w + x) as usize] = c;
                }
            });
            let field = distance_field(&coverage, w as usize, h as usize);
            let glyph = Glyph {
                uv: [0.0; 4],
                offset: [
                    (bounds.min.x - pad as f32) / RASTER,
                    (bounds.min.y - pad as f32) / RASTER,
                ],
                size: [w as f32 / RASTER, h as f32 / RASTER],
                advance,
            };
            fields.push((c, glyph, w as usize, h as usize, field));
        }
        // Shelf packing, tallest first so shelves stay tight.
        fields.sort_by(|a, b| b.3.cmp(&a.3).then(a.0.cmp(&b.0)));
        let mut placed = Vec::with_capacity(fields.len());
        let (mut x, mut y, mut shelf) = (GUTTER, GUTTER, 0usize);
        for (c, glyph, w, h, field) in fields {
            if x + w + GUTTER > ATLAS_WIDTH {
                x = GUTTER;
                y += shelf + GUTTER;
                shelf = 0;
            }
            placed.push((c, glyph, x, y, w, h, field));
            x += w + GUTTER;
            shelf = shelf.max(h);
        }
        let atlas_height = (y + shelf + GUTTER).next_power_of_two();
        let mut rgba = vec![0u8; ATLAS_WIDTH * atlas_height * 4];
        for (c, mut glyph, gx, gy, w, h, field) in placed {
            for row in 0..h {
                for col in 0..w {
                    let i = ((gy + row) * ATLAS_WIDTH + gx + col) * 4;
                    let value = field[row * w + col];
                    rgba[i..i + 4].copy_from_slice(&[255, 255, 255, value]);
                }
            }
            glyph.uv = [
                gx as f32 / ATLAS_WIDTH as f32,
                gy as f32 / atlas_height as f32,
                (gx + w) as f32 / ATLAS_WIDTH as f32,
                (gy + h) as f32 / atlas_height as f32,
            ];
            self.glyphs.insert(c, glyph);
        }
        self.atlas = Some(
            Texture::rgba8(ATLAS_WIDTH as u32, atlas_height as u32, rgba)
                .map_err(|e| FontError(e.to_string()))?
                .linear(),
        );
        Ok(())
    }
    /// Uploads the atlas once; drawing before this draws nothing.
    pub fn upload(&mut self, resources: &mut Resources) {
        if let Some(atlas) = self.atlas.take() {
            self.handle = Some(resources.upload_texture(atlas, Sampling::default()));
        }
    }
    pub fn texture(&self) -> Option<TextureHandle> {
        self.handle
    }
    /// The distance (in em) the field spans either side of an edge: the widest outline.
    pub fn spread(&self) -> f32 {
        SPREAD / RASTER
    }
    /// Ascent above the baseline and descent below it, at `size` pixels per em.
    pub fn ascent(&self, size: f32) -> f32 {
        self.ascent * size
    }
    pub fn descent(&self, size: f32) -> f32 {
        -self.descent * size
    }
    pub fn line_height(&self, size: f32) -> f32 {
        self.line * size
    }
    fn kern(&self, a: char, b: char) -> f32 {
        let upem = self.font.units_per_em().unwrap_or(1000.0);
        self.font.kern_unscaled(self.font.glyph_id(a), self.font.glyph_id(b)) / upem
    }
    /// Width of one line of `text` at `size` pixels per em (missing characters count as `?`).
    pub fn measure(&self, text: &str, size: f32) -> f32 {
        let mut width = 0.0;
        let mut last = None;
        for c in text.chars() {
            if let Some(prev) = last {
                width += self.kern(prev, c) * size;
            }
            width += self.glyph(c).map_or(0.0, |g| g.advance) * size;
            last = Some(c);
        }
        width
    }
    fn glyph(&self, c: char) -> Option<&Glyph> {
        self.glyphs.get(&c).or_else(|| self.glyphs.get(&'?'))
    }
    /// Glyph quads for one line with its pen starting at `origin` (left of the baseline):
    /// (screen rectangle as x, y, w, h; atlas uv rectangle).
    pub(crate) fn layout(&self, text: &str, origin: [f32; 2], size: f32) -> Vec<([f32; 4], [f32; 4])> {
        let mut pen = origin[0];
        let mut last = None;
        let mut quads = Vec::with_capacity(text.len());
        for c in text.chars() {
            if let Some(prev) = last {
                pen += self.kern(prev, c) * size;
            }
            if let Some(g) = self.glyph(c) {
                if g.size[0] > 0.0 {
                    quads.push((
                        [
                            pen + g.offset[0] * size,
                            origin[1] + g.offset[1] * size,
                            g.size[0] * size,
                            g.size[1] * size,
                        ],
                        g.uv,
                    ));
                }
                pen += g.advance * size;
            }
            last = Some(c);
        }
        quads
    }
    #[cfg(test)]
    fn atlas(&self) -> Option<&Texture> {
        self.atlas.as_ref()
    }
}

/// A signed distance field from coverage: 128 on the edge, higher inside, `SPREAD` pixels
/// either side mapped to the full range. Coverage between 0 and 1 places edge pixels to
/// sub-pixel accuracy.
fn distance_field(coverage: &[f32], w: usize, h: usize) -> Vec<u8> {
    let inside: Vec<bool> = coverage.iter().map(|c| *c >= 0.5).collect();
    let to_inside = squared_distances(&inside, w, h, true);
    let to_outside = squared_distances(&inside, w, h, false);
    (0..w * h)
        .map(|i| {
            // Signed: positive inside. Only the pixels right at the edge (half a pixel either
            // side) take their place from coverage: everywhere else the rasteriser's float
            // noise (0.9999 deep inside, 1e-7 far out) would flatten the field.
            let d = if inside[i] {
                to_outside[i].sqrt() - 0.5
            } else {
                0.5 - to_inside[i].sqrt()
            };
            let d = if d.abs() <= 0.5 + 1e-3 {
                coverage[i].clamp(0.0, 1.0) - 0.5
            } else {
                d
            };
            ((0.5 + d / (2.0 * SPREAD)).clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect()
}
/// Squared Euclidean distance from every pixel to the nearest pixel where `inside == target`.
fn squared_distances(inside: &[bool], w: usize, h: usize, target: bool) -> Vec<f32> {
    const FAR: f32 = 1e12;
    let mut grid: Vec<f32> = inside.iter().map(|i| if *i == target { 0.0 } else { FAR }).collect();
    let mut column = vec![0.0; h];
    for x in 0..w {
        for y in 0..h {
            column[y] = grid[y * w + x];
        }
        let out = transform_1d(&column);
        for y in 0..h {
            grid[y * w + x] = out[y];
        }
    }
    for y in 0..h {
        let out = transform_1d(&grid[y * w..(y + 1) * w]);
        grid[y * w..(y + 1) * w].copy_from_slice(&out);
    }
    grid
}
/// One dimension of the distance transform: the lower envelope of parabolas rooted at `f`.
fn transform_1d(f: &[f32]) -> Vec<f32> {
    let n = f.len();
    let mut d = vec![0.0; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut k = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        loop {
            let p = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q - p) as f32);
            if s <= z[k] && k > 0 {
                k -= 1;
                continue;
            }
            if s <= z[k] {
                // k == 0: replace the first parabola.
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                break;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f32::INFINITY;
            break;
        }
    }
    k = 0;
    for (q, out) in d.iter_mut().enumerate() {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let p = v[k];
        let dq = q as f32 - p as f32;
        *out = dq * dq + f[p];
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    const FONT: &[u8] = include_bytes!("../../tests/assets/immediate/LilitaOne-Regular.ttf");

    #[test]
    fn the_distance_transform_measures_true_euclidean_distance() {
        // One inside pixel at (2, 1) in a 5 x 4 grid.
        let mut inside = vec![false; 20];
        inside[7] = true;
        let d = squared_distances(&inside, 5, 4, true);
        for y in 0..4 {
            for x in 0..5 {
                let expected = (x as f32 - 2.0).powi(2) + (y as f32 - 1.0).powi(2);
                assert_eq!(d[y * 5 + x], expected, "({x}, {y})");
            }
        }
    }
    #[test]
    fn a_font_builds_a_distance_field_atlas_and_measures_text() {
        let font = Font::from_bytes(FONT.to_vec(), None).unwrap();
        for c in ('A'..='Z').chain('0'..='9').chain("ÄÖÅéü!?:-".chars()) {
            assert!(font.glyphs.contains_key(&c), "{c}");
        }
        let atlas = font.atlas().unwrap();
        assert_eq!(atlas.width(), ATLAS_WIDTH as u32);
        assert!(atlas.height() <= 2048 && atlas.is_linear());
        // Every cell keeps the gutter from every other: mip levels never mix two glyphs.
        let cells: Vec<[f32; 4]> = font.glyphs.values().filter(|g| g.size[0] > 0.0).map(|g| g.uv).collect();
        let (w, h) = (atlas.width() as f32, atlas.height() as f32);
        for (i, a) in cells.iter().enumerate() {
            for b in &cells[i + 1..] {
                let gap_x = (b[0] * w - a[2] * w).max(a[0] * w - b[2] * w);
                let gap_y = (b[1] * h - a[3] * h).max(a[1] * h - b[3] * h);
                assert!(gap_x.max(gap_y) >= GUTTER as f32 - 0.01, "{a:?} {b:?}");
            }
        }
        // The middle of an "O"'s stroke is inside, the middle of its counter is outside.
        let o = font.glyphs[&'O'];
        let px = |u: f32, v: f32| {
            let x = ((o.uv[0] + (o.uv[2] - o.uv[0]) * u) * atlas.width() as f32) as u32;
            let y = ((o.uv[1] + (o.uv[3] - o.uv[1]) * v) * atlas.height() as f32) as u32;
            atlas.texel(x, y)[3]
        };
        assert!(px(0.5, 0.5) < 128, "counter is outside: {}", px(0.5, 0.5));
        assert!(px(0.5, 0.02) < 40, "the padding is far outside");
        let stroke = (0..40).map(|k| px(0.5, k as f32 / 40.0)).max().unwrap();
        assert!(stroke > 180, "the stroke is well inside: {stroke}");
        // A thick glyph's field rises toward its middle and is zero in the padding: rasteriser
        // noise once flattened interiors to the edge value and lifted the padding.
        let i = font.glyphs[&'I'];
        let at = |u: f32, v: f32| {
            let x = ((i.uv[0] + (i.uv[2] - i.uv[0]) * u) * atlas.width() as f32) as u32;
            let y = ((i.uv[1] + (i.uv[3] - i.uv[1]) * v) * atlas.height() as f32) as u32;
            atlas.texel(x, y)[3]
        };
        assert!(at(0.5, 0.5) > 180, "deep inside: {}", at(0.5, 0.5));
        for k in 0..10 {
            assert_eq!(at(0.01, k as f32 / 10.0), 0, "the padding is far outside");
        }
        // Widths scale with size, a space advances, and layout skips it.
        let w = font.measure("GOAL", 20.0);
        assert!((font.measure("GOAL", 40.0) - 2.0 * w).abs() < 1e-3);
        assert!(font.measure("A B", 20.0) > font.measure("AB", 20.0));
        assert_eq!(font.layout("A B", [0.0, 0.0], 20.0).len(), 2);
        assert!(font.ascent(20.0) > 10.0 && font.descent(20.0) > 0.0);
    }
}
