//! Port of SHAG `src/engine/effects/WatercolorPaper.ts`.
//!
//! A tileable cold-press watercolour paper for the watercolour pass, made on
//! the CPU the first time the pass is switched on: rounded bumps of two sizes
//! from tileable Worley noise over a gentle fBm undulation, lit by a raking
//! light for the visible relief, plus a fibre noise.
//!
//! Channels: r = height (valleys take pigment: granulation), g = shade under a
//! raking light (relief), b = fibre, a = 255.
//!
//! What changed: [`paper_rgba`] returns the bytes; the engine uploads them
//! (`createPaperTexture` made the Babylon texture here).

use crate::js::{js_hypot, js_max, js_min, js_round, to_uint8};

const SIZE: usize = 512;

/// `PAPER_SIZE`: the paper's side, texels.
pub const PAPER_SIZE: usize = SIZE;

/// `hash`: `Math.imul` mixing to a number in [0, 1).
fn hash(x: i32, y: i32, seed: i32) -> f64 {
    let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263) ^ seed.wrapping_mul(2_147_483_647);
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
    f64::from((h ^ ((h as u32) >> 16) as i32) as u32) / 4_294_967_296.0
}

/// `mod`: the remainder that is never negative.
fn modulo(a: f64, n: f64) -> f64 {
    ((a % n) + n) % n
}

/// The lattice index `mod(i, per)` as the integer `hash` takes.
fn cell(i: f64, per: f64) -> i32 {
    modulo(i, per) as i32
}

/// `tnoise`: value noise on a lattice of `per` cells that wraps over the unit square.
fn tnoise(u: f64, v: f64, per: f64, seed: i32) -> f64 {
    let x = u * per;
    let y = v * per;
    let xi = x.floor();
    let yi = y.floor();
    let mut fx = x - xi;
    let mut fy = y - yi;
    fx = fx * fx * (3.0 - 2.0 * fx);
    fy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash(cell(xi, per), cell(yi, per), seed);
    let b = hash(cell(xi + 1.0, per), cell(yi, per), seed);
    let c = hash(cell(xi, per), cell(yi + 1.0, per), seed);
    let d = hash(cell(xi + 1.0, per), cell(yi + 1.0, per), seed);
    (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy
}

/// `tfbm`: five octaves of [`tnoise`].
fn tfbm(u: f64, v: f64, mut per: f64, seed: i32) -> f64 {
    let mut s = 0.0;
    let mut a = 0.5;
    for i in 0..5 {
        s += a * tnoise(u, v, per, seed + i * 7);
        per *= 2.0;
        a *= 0.5;
    }
    s / 0.96875
}

/// `worley`: distance to the nearest jittered feature point, tileable over `per` cells.
fn worley(u: f64, v: f64, per: f64, seed: i32) -> f64 {
    let x = u * per;
    let y = v * per;
    let xi = x.floor();
    let yi = y.floor();
    let mut best: f64 = 9.0;
    for j in -1..=1 {
        for i in -1..=1 {
            let cx = cell(xi + f64::from(i), per);
            let cy = cell(yi + f64::from(j), per);
            let px = xi + f64::from(i) + hash(cx, cy, seed) - x;
            let py = yi + f64::from(j) + hash(cx, cy, seed + 31) - y;
            best = best.min(px * px + py * py);
        }
    }
    best.sqrt()
}

/// `makePaperHeight`: the paper's height, `PAPER_SIZE`² values in 0..1
/// (a `Float32Array`).
#[must_use]
pub fn make_paper_height(cells: f64) -> Vec<f32> {
    let mut h = vec![0.0_f32; SIZE * SIZE];
    let cells2 = js_round(cells * 2.3);
    let size = SIZE as f64;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let u = x as f64 / size;
            let v = y as f64 / size;
            let b1 = 1.0 - worley(u, v, cells, 1);
            let b2 = 1.0 - worley(modulo(u + 0.37, 1.0), modulo(v + 0.37, 1.0), cells2, 2);
            let mut k = b1 * b1 * 0.6 + b2 * b2 * 0.25 + tfbm(u, v, cells * 3.0, 3) * 0.1;
            k += (tfbm(u, v, 6.0, 4) - 0.5) * 0.25;
            h[y * SIZE + x] = js_min(js_max(k, 0.0), 1.0) as f32;
        }
    }
    h
}

/// `createPaperTexture`'s pixels: `PAPER_SIZE`² RGBA bytes, row 0 first.
/// The texture repeats and is sampled trilinear, with mipmaps.
#[must_use]
pub fn paper_rgba() -> Vec<u8> {
    let h = make_paper_height(40.0);
    let mut data = vec![0_u8; SIZE * SIZE * 4];
    let l = [-0.55, 0.6, 0.6];
    let ll = js_hypot(&l);
    let n = SIZE as i64;
    let at = |x: i64, y: i64| f64::from(h[(y.rem_euclid(n) * n + x.rem_euclid(n)) as usize]);
    let size = SIZE as f64;
    for y in 0..n {
        for x in 0..n {
            let hx = at(x + 1, y) - at(x - 1, y);
            let hy = at(x, y + 1) - at(x, y - 1);
            let nx = -hx * 3.0;
            let ny = -hy * 3.0;
            let nz = 1.0;
            let nl = js_hypot(&[nx, ny, nz]);
            let ndl = (nx * l[0] + ny * l[1] + nz * l[2]) / (nl * ll);
            let shade = js_min(js_max(0.5 + (ndl - l[2] / ll) * 1.6, 0.0), 1.0);
            let fibre = tfbm(x as f64 / size, y as f64 / size, 48.0, 9);
            let i = ((y * n + x) * 4) as usize;
            data[i] = to_uint8(js_round(f64::from(h[(y * n + x) as usize]) * 255.0));
            data[i + 1] = to_uint8(js_round(shade * 255.0));
            data[i + 2] = to_uint8(js_round(fibre * 255.0));
            data[i + 3] = 255;
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_in_the_unit_interval() {
        for x in -3..3 {
            let v = hash(x, 7, 2);
            assert!((0.0..1.0).contains(&v));
        }
        assert_eq!(modulo(-1.0, 40.0), 39.0);
    }
}
