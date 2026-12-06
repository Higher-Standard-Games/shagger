//! Port of SHAG `src/engine/effects/WatercolorTexturePainter.ts`.
//!
//! Paints watercolour into a surface's texture once, ahead of time, instead
//! of re-painting the screen every frame. The paint belongs to the surface:
//! it moves with it, never slides under a turning camera, and costs nothing
//! at draw time. `r_watercolor_mode 1` uses it on the BSP world's lightmaps
//! (the engine's `effects::painted_lightmaps`).
//!
//! One layer is painted in three steps, all in texel units:
//!
//!  1. Brush dabs: a jittered grid of flat-brush marks, each laid along a
//!     direction field fixed in the world and carrying ONE colour, the target
//!     density at its centre with a little load variation. The bristles skip
//!     the paper's peaks (dry-brush tooth); overlapping dabs glaze darker.
//!  2. Wet paper: the dabs leave water as well as pigment. For a number of
//!     steps water spreads between wet texels and seeps into dry paper past a
//!     ragged front; texels with dry neighbours evaporate faster, so water
//!     keeps flowing to the edges of a wash and leaves its pigment there (the
//!     pooled rim, a tide line). Pigment settles as it goes, faster as the
//!     paper dries.
//!  3. Granulation: settled pigment collects in the paper's valleys.
//!
//! Densities are Beer-Lambert: a light or colour v is the density -ln(v).
//!
//! The TypeScript keeps every field in a `Float32Array`; so do these `Vec<f32>`,
//! and every value is worked out in f64 and rounded on store as there, so the
//! output matches V8 byte for byte (`tests/watercolor_golden.rs`). `exp` and
//! `log` are V8's fdlibm ports (`js_exp`, `js_log`), `**` is `js_pow`.

use crate::js::{js_cos, js_exp, js_log, js_max, js_min, js_pow, js_round, js_sin, to_int32};

/// `PaintSurface`.
#[derive(Debug, Clone)]
pub struct PaintSurface<'a> {
    /// Atlas width and height, texels.
    pub size: usize,
    /// 1 where a surface covers the texel.
    pub mask: &'a [u8],
    /// World position per texel (xyz), for world-fixed noise.
    pub pos: &'a [f32],
    /// Target pigment density per texel (rgb): what the painter aims to lay down.
    pub target: &'a [f32],
}

/// `PaintParams`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaintParams {
    pub seed: f64,
    /// Dab grid spacing, texels.
    pub spacing: f64,
    /// Dab length and width as multiples of the spacing.
    pub dab_length: f64,
    pub dab_width: f64,
    /// Load variation per dab, 0-1.
    pub load_jitter: f64,
    /// How much darker overlapping dabs glaze, 0-1.
    pub glaze: f64,
    /// Dry-brush tooth: bristles skip the paper's peaks, 0-1.
    pub tooth: f64,
    /// Size of the world-fixed direction field's features, world units.
    pub flow_scale: f64,
    /// Water each dab leaves.
    pub water: f64,
    /// Wet-paper simulation steps (0 skips it).
    pub steps: f64,
    /// Water spreading rate per step (stable below 0.25).
    pub spread: f64,
    /// Evaporation per step inside a wash and at its edge.
    pub evaporate: f64,
    pub edge_evaporate: f64,
    /// How readily water seeps into dry paper past the front, 0-1.
    pub seep: f64,
    /// Pigment settling rate per step.
    pub absorb: f64,
    /// Granulation strength, 0-1.
    pub grain: f64,
    /// Paper bumps per 100 texels.
    pub paper_scale: f64,
}

/// `DEFAULT_PAINT`.
pub const DEFAULT_PAINT: PaintParams = PaintParams {
    seed: 1.0,
    spacing: 9.0,
    dab_length: 2.6,
    dab_width: 1.3,
    load_jitter: 0.12,
    glaze: 0.25,
    tooth: 0.35,
    flow_scale: 1.5,
    water: 1.0,
    steps: 28.0,
    spread: 0.2,
    evaporate: 0.012,
    edge_evaporate: 0.06,
    seep: 0.5,
    absorb: 0.02,
    grain: 0.35,
    paper_scale: 4.0,
};

impl Default for PaintParams {
    fn default() -> Self {
        DEFAULT_PAINT
    }
}

// ---- noise

/// `hash2`: its arguments go through `| 0` first.
fn hash2(x: f64, y: f64, seed: f64) -> f64 {
    let mut h = to_int32(x).wrapping_mul(374_761_393)
        ^ to_int32(y).wrapping_mul(668_265_263)
        ^ to_int32(seed).wrapping_mul(2_147_483_647);
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
    f64::from((h ^ ((h as u32) >> 16) as i32) as u32) / 4_294_967_296.0
}

fn hash3(x: f64, y: f64, z: f64, seed: f64) -> f64 {
    hash2(x + f64::from(to_int32(z).wrapping_mul(1_013_904_223)), y, seed)
}

fn noise3(x: f64, y: f64, z: f64, seed: f64) -> f64 {
    let xi = x.floor();
    let yi = y.floor();
    let zi = z.floor();
    let mut fx = x - xi;
    let mut fy = y - yi;
    let mut fz = z - zi;
    fx = fx * fx * (3.0 - 2.0 * fx);
    fy = fy * fy * (3.0 - 2.0 * fy);
    fz = fz * fz * (3.0 - 2.0 * fz);
    let c = |i: f64, j: f64, k: f64| hash3(xi + i, yi + j, zi + k, seed);
    let l = |a: f64, b: f64, t: f64| a + (b - a) * t;
    l(
        l(
            l(c(0.0, 0.0, 0.0), c(1.0, 0.0, 0.0), fx),
            l(c(0.0, 1.0, 0.0), c(1.0, 1.0, 0.0), fx),
            fy,
        ),
        l(
            l(c(0.0, 0.0, 1.0), c(1.0, 0.0, 1.0), fx),
            l(c(0.0, 1.0, 1.0), c(1.0, 1.0, 1.0), fx),
            fy,
        ),
        fz,
    )
}

fn noise2(x: f64, y: f64, seed: f64) -> f64 {
    let xi = x.floor();
    let yi = y.floor();
    let mut fx = x - xi;
    let mut fy = y - yi;
    fx = fx * fx * (3.0 - 2.0 * fx);
    fy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(xi, yi, seed);
    let b = hash2(xi + 1.0, yi, seed);
    let c = hash2(xi, yi + 1.0, seed);
    let d = hash2(xi + 1.0, yi + 1.0, seed);
    (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy
}

/// `paperHeight`: paper height per texel, 0-1: rounded bumps (cellular) over
/// a soft undulation.
#[must_use]
pub fn paper_height(size: usize, per_hundred: f64, seed: f64) -> Vec<f32> {
    let mut h = vec![0.0_f32; size * size];
    let cells = per_hundred / 100.0;
    for y in 0..size {
        for x in 0..size {
            let u = x as f64 * cells;
            let v = y as f64 * cells;
            let ui = u.floor();
            let vi = v.floor();
            let mut best = 9.0;
            for j in -1..=1 {
                for i in -1..=1 {
                    let (i, j) = (f64::from(i), f64::from(j));
                    let px = ui + i + hash2(ui + i, vi + j, seed) - u;
                    let py = vi + j + hash2(ui + i, vi + j, seed + 7.0) - v;
                    best = js_min(best, px * px + py * py);
                }
            }
            let bump = 1.0 - js_min(best.sqrt(), 1.0);
            h[y * size + x] = js_min(
                js_max(bump * bump * 0.75 + noise2(u * 0.25, v * 0.25, seed + 3.0) * 0.25, 0.0),
                1.0,
            ) as f32;
        }
    }
    h
}

// ---- painting

/// Reads a `Float32Array` element as the number JavaScript sees.
#[inline]
fn rd(a: &[f32], i: usize) -> f64 {
    f64::from(a[i])
}

/// `paintLayer`: paint one layer; returns settled pigment density per texel (rgb).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn paint_layer(surface: &PaintSurface<'_>, p: &PaintParams) -> Vec<f32> {
    let PaintSurface {
        size,
        mask,
        pos,
        target,
    } = *surface;
    let n = size * size;
    let paper = paper_height(size, p.paper_scale, p.seed + 101.0);

    // 1. dabs: loose pigment P (rgb) and water W
    let mut pg = vec![0.0_f32; n * 3];
    let mut w = vec![0.0_f32; n];
    let sp = js_max(2.0, p.spacing);
    let cells_across = (size as f64 / sp).ceil() as i64;
    let last = (size - 1) as f64;
    for gy in 0..cells_across {
        for gx in 0..cells_across {
            let (gx, gy) = (gx as f64, gy as f64);
            let cx = (gx + 0.15 + 0.7 * hash2(gx, gy, p.seed)) * sp;
            let cy = (gy + 0.15 + 0.7 * hash2(gx, gy, p.seed + 1.0)) * sp;
            let ci = (js_min(last, cy.floor()) as usize) * size + js_min(last, cx.floor()) as usize;
            if mask[ci] == 0 {
                continue;
            }
            // its direction: a slow field fixed in the world, with a little play per dab
            let wx = rd(pos, ci * 3) / p.flow_scale;
            let wy = rd(pos, ci * 3 + 1) / p.flow_scale;
            let wz = rd(pos, ci * 3 + 2) / p.flow_scale;
            let ang = noise3(wx, wy, wz, p.seed + 5.0) * std::f64::consts::PI * 2.0
                + (hash2(gx, gy, p.seed + 2.0) - 0.5) * 0.6;
            let ax = js_cos(ang);
            let ay = js_sin(ang);
            let len = sp * p.dab_length * (0.75 + 0.5 * hash2(gx, gy, p.seed + 3.0)) * 0.5;
            let wid = sp * p.dab_width * (0.75 + 0.5 * hash2(gx, gy, p.seed + 4.0)) * 0.5;
            let load = 1.0 + (hash2(gx, gy, p.seed + 6.0) - 0.5) * 2.0 * p.load_jitter;
            let r = js_max(len, wid).ceil() + 2.0;
            let t = [
                rd(target, ci * 3) * load,
                rd(target, ci * 3 + 1) * load,
                rd(target, ci * 3 + 2) * load,
            ];
            let x0 = js_max(0.0, (cx - r).floor()) as usize;
            let x1 = js_min(last, (cx + r).ceil());
            let y0 = js_max(0.0, (cy - r).floor()) as usize;
            let y1 = js_min(last, (cy + r).ceil());
            if x1 < 0.0 || y1 < 0.0 {
                continue;
            }
            let (x1, y1) = (x1 as usize, y1 as usize);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let i = y * size + x;
                    if mask[i] == 0 {
                        continue;
                    }
                    let dx = x as f64 + 0.5 - cx;
                    let dy = y as f64 + 0.5 - cy;
                    let along = (dx * ax + dy * ay) / len;
                    let across = (-dx * ay + dy * ax) / wid;
                    let rag = (noise2(along * 3.0 + gx * 7.1, gy * 3.3, p.seed + 8.0) - 0.5) * 0.3;
                    let shape = js_pow(along.abs(), 3.0) + across * across;
                    let mut m = 1.0 - smooth(0.8 + rag, 1.0 + rag, shape);
                    if m <= 0.0 {
                        continue;
                    }
                    // dry-brush: the bristles skip the paper's peaks near the dab's edge
                    m *= 1.0 - p.tooth * smooth(0.55, 0.9, rd(&paper, i)) * smooth(0.3, 0.9, shape);
                    let k = i * 3;
                    for (c, &col) in t.iter().enumerate() {
                        let prev = rd(&pg, k + c);
                        // wet-in-wet: the new dab mostly replaces, a little glazes on top
                        pg[k + c] = (prev + (col - prev) * m + js_min(prev, col) * m * p.glaze) as f32;
                    }
                    w[i] = js_max(rd(&w, i), p.water * m) as f32;
                }
            }
        }
    }

    // 2. wet paper
    let mut s = vec![0.0_f32; n * 3];
    let mut front = vec![0.0_f32; n];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            front[i] = (0.15 + 0.6 * noise2(x as f64 / 7.0, y as f64 / 7.0, p.seed + 11.0) * (1.0 - p.seep)) as f32;
        }
    }
    let active: Vec<usize> = (0..n).filter(|&i| mask[i] != 0).collect();
    let mut w2 = vec![0.0_f32; n];
    let mut p2 = vec![0.0_f32; n * 3];
    let nb: [isize; 4] = [-1, 1, -(size as isize), size as isize];
    let mut step = 0.0;
    while step < p.steps {
        step += 1.0;
        w2.copy_from_slice(&w);
        p2.copy_from_slice(&pg);
        for &i in &active {
            let wi = rd(&w, i);
            if wi <= 1e-4 {
                continue;
            }
            let x = i % size;
            let mut dry = 0;
            for (k, &offset) in nb.iter().enumerate() {
                let j = i as isize + offset;
                if (k == 0 && x == 0) || (k == 1 && x == size - 1) || j < 0 || j >= n as isize || mask[j as usize] == 0
                {
                    dry += 1;
                    continue;
                }
                let j = j as usize;
                let wj = rd(&w, j);
                if wj <= 1e-4 {
                    dry += 1;
                    // seep into dry paper only past the ragged front
                    if wi < rd(&front, j) {
                        continue;
                    }
                }
                if wi <= wj {
                    continue;
                }
                let flux = p.spread * (wi - wj);
                w2[i] = (rd(&w2, i) - flux) as f32;
                w2[j] = (rd(&w2, j) + flux) as f32;
                let share = flux / wi;
                for c in 0..3 {
                    let moved = rd(&pg, i * 3 + c) * share;
                    p2[i * 3 + c] = (rd(&p2, i * 3 + c) - moved) as f32;
                    p2[j * 3 + c] = (rd(&p2, j * 3 + c) + moved) as f32;
                }
            }
            // edges dry first, so water keeps flowing to them and leaves its pigment there
            w2[i] = (rd(&w2, i) - if dry > 0 { p.edge_evaporate } else { p.evaporate }) as f32;
        }
        for &i in &active {
            let wi = js_max(rd(&w2, i), 0.0);
            w[i] = wi as f32;
            let rate = if wi <= 1e-4 {
                1.0
            } else {
                p.absorb * (1.0 + 3.0 * (1.0 - js_min(wi / p.water, 1.0)))
            };
            for c in 0..3 {
                let k = i * 3 + c;
                let settle = js_max(rd(&p2, k), 0.0) * rate;
                s[k] = (rd(&s, k) + settle) as f32;
                pg[k] = (js_max(rd(&p2, k), 0.0) - settle) as f32;
            }
        }
    }
    for &i in &active {
        for c in 0..3 {
            s[i * 3 + c] = (rd(&s, i * 3 + c) + rd(&pg, i * 3 + c)) as f32;
        }
    }
    // Texels no dab reached keep the target, so nothing shows bare paper by accident
    for &i in &active {
        if w[i] == 0.0 && s[i * 3] == 0.0 && s[i * 3 + 1] == 0.0 && s[i * 3 + 2] == 0.0 {
            s[i * 3] = target[i * 3];
            s[i * 3 + 1] = target[i * 3 + 1];
            s[i * 3 + 2] = target[i * 3 + 2];
        }
    }

    // 3. granulation
    for &i in &active {
        let d = (rd(&s, i * 3) + rd(&s, i * 3 + 1) + rd(&s, i * 3 + 2)) / 3.0;
        let dens = js_min(d / 1.5, 1.0);
        let g = 1.0 + (0.5 - rd(&paper, i)) * 1.6 * p.grain * dens * (1.0 - dens) * 4.0;
        for c in 0..3 {
            s[i * 3 + c] = (rd(&s, i * 3 + c) * g) as f32;
        }
    }
    s
}

/// `dilate`: copy covered texels into uncovered ones next to them, so
/// bilinear reads at a chart's edge see paint.
pub fn dilate(size: usize, mask: &[u8], rgb: &mut [f32], passes: usize) {
    let mut filled = mask.to_vec();
    for _ in 0..passes {
        let mut next = filled.clone();
        for y in 0..size {
            for x in 0..size {
                let i = y * size + x;
                if filled[i] != 0 {
                    continue;
                }
                let (mut r, mut g, mut b, mut count) = (0.0, 0.0, 0.0, 0.0);
                for (dx, dy) in [(-1_isize, 0_isize), (1, 0), (0, -1), (0, 1)] {
                    let xx = x as isize + dx;
                    let yy = y as isize + dy;
                    if xx < 0 || yy < 0 || xx >= size as isize || yy >= size as isize {
                        continue;
                    }
                    let j = yy as usize * size + xx as usize;
                    if filled[j] == 0 {
                        continue;
                    }
                    r += rd(rgb, j * 3);
                    g += rd(rgb, j * 3 + 1);
                    b += rd(rgb, j * 3 + 2);
                    count += 1.0;
                }
                if count == 0.0 {
                    continue;
                }
                rgb[i * 3] = (r / count) as f32;
                rgb[i * 3 + 1] = (g / count) as f32;
                rgb[i * 3 + 2] = (b / count) as f32;
                next[i] = 1;
            }
        }
        filled = next;
    }
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = js_min(js_max((x - a) / (b - a), 0.0), 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---- atlases

/// `AtlasSource`.
#[derive(Debug, Clone, Copy)]
pub struct AtlasSource<'a> {
    pub positions: &'a [f32],
    pub normals: Option<&'a [f32]>,
    /// RGBA per vertex, or none for white.
    pub colors: Option<&'a [f32]>,
    /// Paint UVs in [0, 1] (for lightmaps, the UV2 set).
    pub uvs: &'a [f32],
    pub indices: &'a [u32],
}

/// `AtlasTexels`.
#[derive(Debug, Clone, PartialEq)]
pub struct AtlasTexels {
    pub size: usize,
    pub mask: Vec<u8>,
    pub pos: Vec<f32>,
    pub nrm: Vec<f32>,
    /// RGB per texel.
    pub col: Vec<f32>,
}

/// `rasterise`: rasterise triangles into texel centres (row 0 = v 0, as a
/// raw texture uploads without a flip).
#[must_use]
pub fn rasterise(src: &AtlasSource<'_>, size: usize) -> AtlasTexels {
    let n = size * size;
    let mut out = AtlasTexels {
        size,
        mask: vec![0; n],
        pos: vec![0.0; n * 3],
        nrm: vec![0.0; n * 3],
        col: vec![0.0; n * 3],
    };
    let AtlasSource {
        positions: pp,
        normals,
        colors,
        uvs: u,
        indices,
    } = *src;
    let fs = size as f64;
    let last = (size - 1) as f64;
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        // texel space: x = u * size, y = v * size
        let ax = rd(u, a * 2) * fs;
        let ay = rd(u, a * 2 + 1) * fs;
        let bx = rd(u, b * 2) * fs;
        let by = rd(u, b * 2 + 1) * fs;
        let cx = rd(u, c * 2) * fs;
        let cy = rd(u, c * 2 + 1) * fs;
        let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if area.abs() < 1e-9 {
            continue;
        }
        let x0 = js_max(0.0, (js_min(js_min(ax, bx), cx) - 1.0).floor());
        let x1 = js_min(last, (js_max(js_max(ax, bx), cx) + 1.0).ceil());
        let y0 = js_max(0.0, (js_min(js_min(ay, by), cy) - 1.0).floor());
        let y1 = js_min(last, (js_max(js_max(ay, by), cy) + 1.0).ceil());
        let mut y = y0;
        while y <= y1 {
            let mut x = x0;
            while x <= x1 {
                let px = x + 0.5;
                let py = y + 0.5;
                let w0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / area;
                let w1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / area;
                let w2 = 1.0 - w0 - w1;
                // a little outside the edge too, so neighbouring triangles leave no cracks
                if !(w0 < -0.02 || w1 < -0.02 || w2 < -0.02) {
                    let i = y as usize * size + x as usize;
                    out.mask[i] = 1;
                    for k in 0..3 {
                        out.pos[i * 3 + k] =
                            (rd(pp, a * 3 + k) * w0 + rd(pp, b * 3 + k) * w1 + rd(pp, c * 3 + k) * w2) as f32;
                        out.nrm[i * 3 + k] = match normals {
                            Some(nn) => {
                                (rd(nn, a * 3 + k) * w0 + rd(nn, b * 3 + k) * w1 + rd(nn, c * 3 + k) * w2) as f32
                            }
                            None => 0.0,
                        };
                        out.col[i * 3 + k] = match colors {
                            Some(cc) => {
                                (rd(cc, a * 4 + k) * w0 + rd(cc, b * 4 + k) * w1 + rd(cc, c * 4 + k) * w2) as f32
                            }
                            None => 1.0,
                        };
                    }
                }
                x += 1.0;
            }
            y += 1.0;
        }
    }
    out
}

// ---- lightmaps

/// One surface that reads a lightmap: world positions, its UV2 and triangles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LightmapSurface {
    pub positions: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
}

/// `LightmapPaintInput`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LightmapPaintInput {
    /// The lightmap's side, texels.
    pub size: usize,
    /// Its RGBA bytes, row 0 at v 0.
    pub pixels: Vec<u8>,
    /// The texture's level: a byte of 255 is this much light.
    pub level: f64,
    /// Paint texels per lightmap texel (1-4).
    pub scale: f64,
    /// The surfaces that read it.
    pub surfaces: Vec<LightmapSurface>,
}

/// `LightmapPaintSettings`: three tones of light (deep, shade, lit) and
/// where they change, as the wash tones, and the brushwork.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightmapPaintSettings {
    pub tones: [f64; 3],
    pub cuts: [f64; 2],
    pub full_light: f64,
    pub softness: f64,
    pub uneven: f64,
    pub blotch: f64,
    pub paint: PaintParams,
}

/// `paintLightmap`: paint a lightmap. Its light is flattened into three
/// tones with ragged, world-fixed borders, turned into density (shadow is
/// pigment), painted with dabs and wet paper, and turned back into light.
/// Returns RGBA bytes at `size * scale`, row 0 at v 0, for the same level.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn paint_lightmap(input: &LightmapPaintInput, settings: &LightmapPaintSettings) -> Vec<u8> {
    let size = input.size;
    let pixels = &input.pixels;
    let level = input.level;
    let scale = js_max(1.0, js_min(4.0, js_round(input.scale)));
    let big = size * scale as usize;
    let n = big * big;
    let mut mask = vec![0_u8; n];
    let mut pos = vec![0.0_f32; n * 3];
    for surface in &input.surfaces {
        let t = rasterise(
            &AtlasSource {
                positions: &surface.positions,
                normals: None,
                colors: None,
                uvs: &surface.uvs,
                indices: &surface.indices,
            },
            big,
        );
        for i in 0..n {
            if t.mask[i] == 0 {
                continue;
            }
            mask[i] = 1;
            pos[i * 3] = t.pos[i * 3];
            pos[i * 3 + 1] = t.pos[i * 3 + 1];
            pos[i * 3 + 2] = t.pos[i * 3 + 2];
        }
    }
    // The lightmap's light at each paint texel, bilinear
    let mut light = vec![0.0_f32; n * 3];
    let last = (size - 1) as f64;
    for y in 0..big {
        let fy = js_min(js_max((y as f64 + 0.5) / scale - 0.5, 0.0), last);
        let y0 = fy.floor();
        let y1 = js_min(y0 + 1.0, last) as usize;
        let ty = fy - y0;
        let y0 = y0 as usize;
        for x in 0..big {
            let fx = js_min(js_max((x as f64 + 0.5) / scale - 0.5, 0.0), last);
            let x0 = fx.floor();
            let x1 = js_min(x0 + 1.0, last) as usize;
            let tx = fx - x0;
            let x0 = x0 as usize;
            for c in 0..3 {
                let a = f64::from(pixels[(y0 * size + x0) * 4 + c]);
                let b = f64::from(pixels[(y0 * size + x1) * 4 + c]);
                let d = f64::from(pixels[(y1 * size + x0) * 4 + c]);
                let e = f64::from(pixels[(y1 * size + x1) * 4 + c]);
                let v = (a + (b - a) * tx) * (1.0 - ty) + (d + (e - d) * tx) * ty;
                light[(y * big + x) * 3 + c] = ((v / 255.0) * level) as f32;
            }
        }
    }
    // Tones, then density
    let mut target = vec![0.0_f32; n * 3];
    let seed = settings.paint.seed;
    let [deep, shade, lit] = settings.tones;
    let w = js_max(settings.softness, 1e-4);
    for i in 0..n {
        if mask[i] == 0 {
            continue;
        }
        let r = rd(&light, i * 3);
        let g = rd(&light, i * 3 + 1);
        let b = rd(&light, i * 3 + 2);
        let l = js_max(r * 0.299 + g * 0.587 + b * 0.114, 1e-4);
        let blot = noise3(
            rd(&pos, i * 3) / settings.blotch,
            rd(&pos, i * 3 + 1) / settings.blotch,
            rd(&pos, i * 3 + 2) / settings.blotch,
            seed + 21.0,
        );
        let x = l / settings.full_light + (blot - 0.5) * settings.uneven;
        let t1 = smooth(settings.cuts[0] - w, settings.cuts[0] + w, x);
        let t2 = smooth(settings.cuts[1] - w, settings.cuts[1] + w, x);
        let tone = deep + (shade - deep) * t1 + (lit - (deep + (shade - deep) * t1)) * t2;
        // keep the light's hue, at the tone's brightness, against full light
        let k = (tone * settings.full_light) / l;
        for c in 0..3 {
            let v = (rd(&light, i * 3 + c) * k) / settings.full_light;
            target[i * 3 + c] = (-js_log(js_min(js_max(v, 1e-3), 1.0))) as f32;
        }
    }
    let mut painted = paint_layer(
        &PaintSurface {
            size: big,
            mask: &mask,
            pos: &pos,
            target: &target,
        },
        &settings.paint,
    );
    dilate(big, &mask, &mut painted, 4);
    let mut out = vec![0_u8; n * 4];
    for i in 0..n {
        for c in 0..3 {
            let painted01 = js_exp(-rd(&painted, i * 3 + c)) * settings.full_light;
            // texels no surface covers keep the lightmap's own light
            let covered = mask[i] != 0 || rd(&painted, i * 3) + rd(&painted, i * 3 + 1) + rd(&painted, i * 3 + 2) > 0.0;
            let v = if covered { painted01 } else { rd(&light, i * 3 + c) };
            out[i * 4 + c] = js_round(js_min(js_max(v / level, 0.0), 1.0) * 255.0) as u8;
        }
        out[i * 4 + 3] = 255;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash3_adds_the_mixed_z_unwrapped() {
        // x + imul(z, 1013904223) is a plain sum, then `| 0` in hash2.
        let a = hash3(5.0, 2.0, 3.0, 1.0);
        let b = hash2(5.0 + f64::from(3_i32.wrapping_mul(1_013_904_223)), 2.0, 1.0);
        assert_eq!(a, b);
    }

    #[test]
    fn an_empty_lightmap_paints_its_own_light() {
        let input = LightmapPaintInput {
            size: 2,
            pixels: vec![128; 16],
            level: 1.0,
            scale: 1.0,
            surfaces: vec![],
        };
        let settings = LightmapPaintSettings {
            tones: [0.38, 0.6, 0.95],
            cuts: [0.3, 0.62],
            full_light: 1.5,
            softness: 0.03,
            uneven: 0.35,
            blotch: 64.0,
            paint: DEFAULT_PAINT,
        };
        let out = paint_lightmap(&input, &settings);
        assert_eq!(out, [128, 128, 128, 255].repeat(4));
    }
}
