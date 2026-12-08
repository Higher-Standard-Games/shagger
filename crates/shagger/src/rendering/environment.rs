//! Optional image-based lighting for PBR models: an environment's radiance
//! as a cubemap, turned into the prefiltered specular probe
//! ([`SpecularProbe`]) and the diffuse irradiance (nine spherical-harmonic
//! coefficients) that [`ModelRenderer::set_environment`] binds.
//!
//! Native extension. Sources: a Radiance `.hdr` panorama
//! ([`read_radiance_hdr`], [`Environment::from_equirect`]), a procedural
//! studio ([`Studio`]) or any function of direction. Directions are the
//! engine's Y-up; a panorama's centre column looks along -Z, three
//! quarters across along +X ([`equirect_direction`]).
//!
//! [`ModelRenderer::set_environment`]: super::model_renderer::ModelRenderer::set_environment
use std::f32::consts::{PI, TAU};

use glam::Vec3;

use super::reflection_probe::SpecularProbe;

/// An environment's radiance on the six faces of a cube (+X, -X, +Y, -Y,
/// +Z, -Z, rows top to bottom, the GPU's cubemap convention), linear RGB.
#[derive(Debug, Clone)]
pub struct Environment {
    size: u32,
    faces: [Vec<Vec3>; 6],
}

/// What [`ModelRenderer::set_environment`] binds: the specular probe, the
/// diffuse irradiance and how strongly each applies.
///
/// [`ModelRenderer::set_environment`]: super::model_renderer::ModelRenderer::set_environment
#[derive(Debug, Clone)]
pub struct EnvironmentLighting {
    pub probe: SpecularProbe,
    /// Irradiance over pi (the Lambert radiance for white), as nine
    /// spherical-harmonic coefficients (bands 0 to 2), linear RGB.
    pub irradiance: [[f32; 3]; 9],
    /// Scales the diffuse irradiance.
    pub diffuse_intensity: f32,
    /// Scales the environment's light through thin skin (from behind,
    /// times the skin material's own transmission colour); 0 none.
    pub transmission: f32,
}

/// A soft box: a disc of light on the sphere.
#[derive(Debug, Clone, Copy)]
pub struct StudioLight {
    /// Toward the light (normalized when used).
    pub direction: Vec3,
    /// Angular radius (radians).
    pub radius: f32,
    /// Radiance at its centre; the edge falls off over a fifth of the radius.
    pub radiance: Vec3,
}

/// A procedural studio: a vertical gradient (floor, horizon, ceiling) and
/// soft boxes.
#[derive(Debug, Clone)]
pub struct Studio {
    pub floor: Vec3,
    pub horizon: Vec3,
    pub ceiling: Vec3,
    pub lights: Vec<StudioLight>,
}

impl Studio {
    /// Radiance seen along `direction` (unit).
    pub fn radiance(&self, direction: Vec3) -> Vec3 {
        let y = direction.y.clamp(-1.0, 1.0);
        let mut c = if y >= 0.0 {
            self.horizon.lerp(self.ceiling, smoothstep(0.0, 0.6, y))
        } else {
            self.horizon.lerp(self.floor, smoothstep(0.0, 0.25, -y))
        };
        for light in &self.lights {
            let angle = direction
                .dot(light.direction.normalize_or_zero())
                .clamp(-1.0, 1.0)
                .acos();
            let edge = (light.radius * 0.2).max(1e-4);
            c += light.radiance * (1.0 - smoothstep(light.radius - edge, light.radius + edge, angle));
        }
        c
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The direction through face `face`'s texel at (s, t) in -1..1 (t down).
pub fn cube_direction(face: usize, s: f32, t: f32) -> Vec3 {
    let d = match face {
        0 => Vec3::new(1.0, -t, -s),
        1 => Vec3::new(-1.0, -t, s),
        2 => Vec3::new(s, 1.0, t),
        3 => Vec3::new(s, -1.0, -t),
        4 => Vec3::new(s, -t, 1.0),
        _ => Vec3::new(-s, -t, -1.0),
    };
    d.normalize()
}

/// The face and (s, t) in -1..1 a direction lands on.
fn cube_coordinates(d: Vec3) -> (usize, f32, f32) {
    let a = d.abs();
    if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 {
            (0, -d.z / a.x, -d.y / a.x)
        } else {
            (1, d.z / a.x, -d.y / a.x)
        }
    } else if a.y >= a.z {
        if d.y > 0.0 {
            (2, d.x / a.y, d.z / a.y)
        } else {
            (3, d.x / a.y, -d.z / a.y)
        }
    } else if d.z > 0.0 {
        (4, d.x / a.z, -d.y / a.z)
    } else {
        (5, -d.x / a.z, -d.y / a.z)
    }
}

/// The direction through a panorama's (u, v) in 0..1 (v down from the
/// top, +Y): u = 0.5 looks along -Z, u = 0.75 along +X.
pub fn equirect_direction(u: f32, v: f32) -> Vec3 {
    let phi = (u - 0.5) * TAU;
    let theta = v * PI;
    Vec3::new(theta.sin() * phi.sin(), theta.cos(), -theta.sin() * phi.cos())
}

/// The panorama's (u, v) for a direction (the inverse of
/// [`equirect_direction`]).
pub fn equirect_coordinates(d: Vec3) -> (f32, f32) {
    let u = d.x.atan2(-d.z) / TAU + 0.5;
    let v = d.y.clamp(-1.0, 1.0).acos() / PI;
    (u, v)
}

impl Environment {
    /// Samples `radiance` (of a unit direction) at each texel's centre.
    pub fn from_fn(size: u32, radiance: impl Fn(Vec3) -> Vec3) -> Self {
        let n = size.max(1) as usize;
        let faces = std::array::from_fn(|face| {
            let mut out = Vec::with_capacity(n * n);
            for y in 0..n {
                for x in 0..n {
                    let s = 2.0 * (x as f32 + 0.5) / n as f32 - 1.0;
                    let t = 2.0 * (y as f32 + 0.5) / n as f32 - 1.0;
                    out.push(radiance(cube_direction(face, s, t)));
                }
            }
            out
        });
        Self {
            size: size.max(1),
            faces,
        }
    }

    /// A procedural studio, supersampled 2x2 per texel (its box edges).
    pub fn studio(studio: &Studio, size: u32) -> Self {
        let fine = Self::from_fn(size.max(1) * 2, |d| studio.radiance(d));
        fine.halved()
    }

    /// From a panorama (`width` by `height`, rows top to bottom), sampled
    /// bilinearly, 2x2 per texel.
    pub fn from_equirect(width: u32, height: u32, pixels: &[[f32; 3]], size: u32) -> Result<Self, &'static str> {
        let (w, h) = (width as usize, height as usize);
        if w < 2 || h < 2 || pixels.len() != w * h {
            return Err("panorama size and pixel count disagree");
        }
        let at = |x: usize, y: usize| Vec3::from_array(pixels[y.min(h - 1) * w + x % w]);
        let sample = |d: Vec3| {
            let (u, v) = equirect_coordinates(d);
            let fx = u * w as f32 - 0.5;
            let fy = (v * h as f32 - 0.5).max(0.0);
            let (x0, y0) = (fx.floor(), fy.floor());
            let (ax, ay) = (fx - x0, fy - y0);
            let x0 = x0.rem_euclid(w as f32) as usize;
            let y0 = y0 as usize;
            let top = at(x0, y0).lerp(at(x0 + 1, y0), ax);
            let bottom = at(x0, y0 + 1).lerp(at(x0 + 1, y0 + 1), ax);
            top.lerp(bottom, ay)
        };
        Ok(Self::from_fn(size.max(1) * 2, sample).halved())
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    /// Half the size, each texel the mean of four.
    fn halved(&self) -> Self {
        let n = self.size as usize;
        if n < 2 {
            return self.clone();
        }
        let m = n / 2;
        let faces = std::array::from_fn(|face| {
            let src = &self.faces[face];
            let mut out = Vec::with_capacity(m * m);
            for y in 0..m {
                for x in 0..m {
                    let i = 2 * y * n + 2 * x;
                    out.push((src[i] + src[i + 1] + src[i + n] + src[i + n + 1]) * 0.25);
                }
            }
            out
        });
        Self { size: m as u32, faces }
    }

    /// Bilinear radiance along `d` (within a face; edges clamp).
    pub fn radiance(&self, d: Vec3) -> Vec3 {
        let (face, s, t) = cube_coordinates(d);
        let n = self.size as usize;
        let fx = ((s + 1.0) * 0.5 * n as f32 - 0.5).clamp(0.0, n as f32 - 1.0);
        let fy = ((t + 1.0) * 0.5 * n as f32 - 0.5).clamp(0.0, n as f32 - 1.0);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(n - 1), (y0 + 1).min(n - 1));
        let (ax, ay) = (fx - x0 as f32, fy - y0 as f32);
        let p = &self.faces[face];
        let top = p[y0 * n + x0].lerp(p[y0 * n + x1], ax);
        let bottom = p[y1 * n + x0].lerp(p[y1 * n + x1], ax);
        top.lerp(bottom, ay)
    }

    /// Each texel's direction and solid angle, for integrals over the sphere.
    fn texels(&self) -> impl Iterator<Item = (usize, usize, Vec3, f32)> + '_ {
        let n = self.size as usize;
        (0..6).flat_map(move |face| {
            (0..n * n).map(move |i| {
                let (x, y) = (i % n, i / n);
                let s = 2.0 * (x as f32 + 0.5) / n as f32 - 1.0;
                let t = 2.0 * (y as f32 + 0.5) / n as f32 - 1.0;
                let step = 2.0 / n as f32;
                let solid = step * step / (1.0 + s * s + t * t).powf(1.5);
                (face, i, cube_direction(face, s, t), solid)
            })
        })
    }

    /// Irradiance over pi as nine spherical-harmonic coefficients (Ramamoorthi
    /// and Hanrahan 2001): the radiance projected on bands 0 to 2, each band
    /// convolved with the clamped cosine.
    pub fn irradiance_sh(&self) -> [[f32; 3]; 9] {
        let mut c = [Vec3::ZERO; 9];
        for (face, i, d, solid) in self.texels() {
            let l = self.faces[face][i] * solid;
            for (k, y) in sh_basis(d).into_iter().enumerate() {
                c[k] += l * y;
            }
        }
        // A_l (pi, 2pi/3, pi/4) over pi.
        let band = [1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25];
        std::array::from_fn(|k| (c[k] * band[k]).to_array())
    }

    /// The specular probe: `levels` mips from the base size down, roughness
    /// spaced evenly from 0 to 1 (as [`SpecularProbe`] reads it), each mip
    /// GGX-prefiltered by importance sampling (`samples` per texel) with
    /// the source's mips (filtered importance sampling, Krivanek and Colbert
    /// 2008).
    pub fn specular_probe(&self, levels: usize, samples: u32, intensity: f32) -> SpecularProbe {
        let max_levels = self.size.ilog2() as usize + 1;
        let levels = levels.clamp(1, max_levels);
        let mut chain = vec![self.clone()];
        while chain.last().is_some_and(|e| e.size > 1) {
            let next = chain.last().map(Self::halved).unwrap_or_else(|| self.clone());
            chain.push(next);
        }
        let texel_solid = 4.0 * PI / (6.0 * (self.size * self.size) as f32);
        let sample_lod = |lod: f32, d: Vec3| {
            let lod = lod.clamp(0.0, (chain.len() - 1) as f32);
            let (a, k) = (lod.floor() as usize, lod.fract());
            let near = chain[a].radiance(d);
            if k > 0.0 && a + 1 < chain.len() {
                near.lerp(chain[a + 1].radiance(d), k)
            } else {
                near
            }
        };
        let mut out = Vec::with_capacity(levels);
        for mip in 0..levels {
            let roughness = if levels > 1 {
                mip as f32 / (levels - 1) as f32
            } else {
                0.0
            };
            let size = (self.size >> mip).max(1);
            let level = if mip == 0 {
                self.faces
                    .clone()
                    .map(|f| f.into_iter().map(|c| c.to_array()).collect())
            } else {
                let alpha = (roughness * roughness).max(1e-4);
                let points: Vec<(Vec3, f32)> = (0..samples.max(1))
                    .map(|i| {
                        let (u, v) = hammersley(i, samples.max(1));
                        let cos_theta = ((1.0 - v) / (1.0 + (alpha * alpha - 1.0) * v)).sqrt();
                        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                        let phi = TAU * u;
                        let h = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta);
                        // D * NdotH / (4 VdotH) with N = V: D / 4.
                        let a2 = alpha * alpha;
                        let denom = cos_theta * cos_theta * (a2 - 1.0) + 1.0;
                        let pdf = a2 / (PI * denom * denom) / 4.0;
                        let solid = 1.0 / (samples.max(1) as f32 * pdf.max(1e-6));
                        let lod = (0.5 * (solid / texel_solid).log2() + 1.0).max(0.0);
                        (h, lod)
                    })
                    .collect();
                let n = size as usize;
                std::array::from_fn(|face| {
                    let mut pixels = Vec::with_capacity(n * n);
                    for y in 0..n {
                        for x in 0..n {
                            let s = 2.0 * (x as f32 + 0.5) / n as f32 - 1.0;
                            let t = 2.0 * (y as f32 + 0.5) / n as f32 - 1.0;
                            let normal = cube_direction(face, s, t);
                            let (tx, ty) = tangent_frame(normal);
                            let mut sum = Vec3::ZERO;
                            let mut weight = 0.0;
                            for &(h, lod) in &points {
                                let h = tx * h.x + ty * h.y + normal * h.z;
                                let l = 2.0 * normal.dot(h) * h - normal;
                                let ndl = normal.dot(l);
                                if ndl > 0.0 {
                                    sum += sample_lod(lod, l) * ndl;
                                    weight += ndl;
                                }
                            }
                            pixels.push((sum / weight.max(1e-6)).to_array());
                        }
                    }
                    pixels
                })
            };
            out.push(level);
        }
        SpecularProbe {
            base_size: self.size,
            levels: out,
            intensity,
        }
    }

    /// The probe and the irradiance together, at the defaults the lab uses:
    /// every mip down to 4x4, 64 samples per texel.
    pub fn lighting(&self, intensity: f32, transmission: f32) -> EnvironmentLighting {
        let levels = (self.size.ilog2() as usize).saturating_sub(1).max(1);
        EnvironmentLighting {
            probe: self.specular_probe(levels, 64, intensity),
            irradiance: self.irradiance_sh(),
            diffuse_intensity: intensity,
            transmission,
        }
    }

    /// The radiance as a `width` by `width / 2` panorama in Radiance `.hdr`
    /// form, looking up each pixel's direction through `to_engine` (from
    /// the panorama's own frame, as [`equirect_direction`] gives it, to the
    /// engine's), for an offline renderer to light the same scene.
    pub fn write_radiance_hdr(&self, width: u32, to_engine: impl Fn(Vec3) -> Vec3) -> Vec<u8> {
        let (w, h) = (width.max(2) as usize, (width.max(2) / 2) as usize);
        let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
        for y in 0..h {
            for x in 0..w {
                let d = equirect_direction((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
                out.extend_from_slice(&rgbe(self.radiance(to_engine(d))));
            }
        }
        out
    }
}

fn tangent_frame(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let x = up.cross(n).normalize();
    (x, n.cross(x))
}

fn hammersley(i: u32, n: u32) -> (f32, f32) {
    (i as f32 / n as f32, i.reverse_bits() as f32 * 2.328_306_4e-10)
}

/// Real spherical harmonics, bands 0 to 2, at a unit direction.
pub fn sh_basis(d: Vec3) -> [f32; 9] {
    let (x, y, z) = (d.x, d.y, d.z);
    [
        0.282_095,
        0.488_603 * y,
        0.488_603 * z,
        0.488_603 * x,
        1.092_548 * x * y,
        1.092_548 * y * z,
        0.315_392 * (3.0 * z * z - 1.0),
        1.092_548 * x * z,
        0.546_274 * (x * x - y * y),
    ]
}

fn rgbe(c: Vec3) -> [u8; 4] {
    let m = c.max_element();
    if m < 1e-32 {
        return [0; 4];
    }
    let (mantissa, exponent) = frexp(m);
    let scale = mantissa * 256.0 / m;
    [
        (c.x * scale).clamp(0.0, 255.0) as u8,
        (c.y * scale).clamp(0.0, 255.0) as u8,
        (c.z * scale).clamp(0.0, 255.0) as u8,
        (exponent + 128) as u8,
    ]
}

fn frexp(x: f32) -> (f32, i32) {
    let e = x.log2().floor() as i32 + 1;
    (x / 2f32.powi(e), e)
}

/// Reads a Radiance `.hdr` (RGBE, flat or run-length encoded, `-Y h +X w`
/// rows top to bottom): width, height and linear RGB pixels.
pub fn read_radiance_hdr(bytes: &[u8]) -> Result<(u32, u32, Vec<[f32; 3]>), &'static str> {
    let mut pos = 0;
    let mut line = || -> Option<&[u8]> {
        let start = pos;
        let end = start + bytes.get(start..)?.iter().position(|&b| b == b'\n')?;
        pos = end + 1;
        Some(&bytes[start..end])
    };
    let first = line().ok_or("not a Radiance file")?;
    if !first.starts_with(b"#?") {
        return Err("not a Radiance file");
    }
    loop {
        let l = line().ok_or("no size line")?;
        if l.is_empty() {
            break;
        }
        if l.starts_with(b"FORMAT=") && l != b"FORMAT=32-bit_rle_rgbe" {
            return Err("only RGBE Radiance files");
        }
    }
    let size = std::str::from_utf8(line().ok_or("no size line")?).map_err(|_| "bad size line")?;
    let parts: Vec<&str> = size.split_whitespace().collect();
    let (h, w) = match parts.as_slice() {
        ["-Y", h, "+X", w] => (
            h.parse::<usize>().map_err(|_| "bad height")?,
            w.parse::<usize>().map_err(|_| "bad width")?,
        ),
        _ => return Err("only -Y h +X w orientation"),
    };
    if w == 0 || h == 0 || w > 1 << 15 || h > 1 << 15 {
        return Err("bad size");
    }
    let data = &bytes[pos..];
    let mut at = 0;
    let mut pixels = Vec::with_capacity(w * h);
    let mut row = vec![[0u8; 4]; w];
    for _ in 0..h {
        let head = data.get(at..at + 4).ok_or("truncated")?;
        if (8..0x8000).contains(&w) && head[0] == 2 && head[1] == 2 && head[2] & 0x80 == 0 {
            if ((head[2] as usize) << 8 | head[3] as usize) != w {
                return Err("bad scanline width");
            }
            at += 4;
            for channel in 0..4 {
                let mut x = 0;
                while x < w {
                    let count = *data.get(at).ok_or("truncated")? as usize;
                    at += 1;
                    if count > 128 {
                        let run = count - 128;
                        let value = *data.get(at).ok_or("truncated")?;
                        at += 1;
                        if x + run > w {
                            return Err("run past scanline");
                        }
                        for p in &mut row[x..x + run] {
                            p[channel] = value;
                        }
                        x += run;
                    } else {
                        if count == 0 || x + count > w {
                            return Err("bad literal run");
                        }
                        let values = data.get(at..at + count).ok_or("truncated")?;
                        for (p, &v) in row[x..x + count].iter_mut().zip(values) {
                            p[channel] = v;
                        }
                        at += count;
                        x += count;
                    }
                }
            }
        } else {
            for p in row.iter_mut() {
                let v = data.get(at..at + 4).ok_or("truncated")?;
                p.copy_from_slice(v);
                at += 4;
            }
        }
        pixels.extend(row.iter().map(|p| {
            if p[3] == 0 {
                [0.0; 3]
            } else {
                let f = 2f32.powi(p[3] as i32 - 136);
                [p[0] as f32 * f, p[1] as f32 * f, p[2] as f32 * f]
            }
        }));
    }
    Ok((w as u32, h as u32, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_directions_round_trip() {
        for face in 0..6 {
            for &(s, t) in &[(-0.7, 0.3), (0.2, -0.9), (0.0, 0.0)] {
                let d = cube_direction(face, s, t);
                let (f, s2, t2) = cube_coordinates(d);
                assert_eq!(f, face);
                assert!(
                    (s - s2).abs() < 1e-5 && (t - t2).abs() < 1e-5,
                    "{face} {s} {t} {s2} {t2}"
                );
            }
        }
    }

    #[test]
    fn equirect_round_trips() {
        for &(u, v) in &[(0.1, 0.3), (0.5, 0.5), (0.8, 0.9)] {
            let (u2, v2) = equirect_coordinates(equirect_direction(u, v));
            assert!((u - u2).abs() < 1e-5 && (v - v2).abs() < 1e-5);
        }
        assert!(equirect_direction(0.75, 0.5).abs_diff_eq(Vec3::X, 1e-5));
    }

    #[test]
    fn uniform_light_gives_its_own_irradiance() {
        // White everywhere: irradiance pi, over pi 1, in every direction.
        let env = Environment::from_fn(16, |_| Vec3::ONE);
        let sh = env.irradiance_sh();
        for d in [Vec3::X, Vec3::NEG_Y, Vec3::new(0.3, 0.5, -0.8).normalize()] {
            let e: f32 = sh_basis(d).iter().zip(&sh).map(|(y, c)| y * c[0]).sum();
            assert!((e - 1.0).abs() < 0.01, "{e}");
        }
    }

    #[test]
    fn a_light_above_lights_upward_faces() {
        let env = Environment::from_fn(16, |d| Vec3::splat(if d.y > 0.0 { 1.0 } else { 0.0 }));
        let sh = env.irradiance_sh();
        let e = |d: Vec3| -> f32 { sh_basis(d).iter().zip(&sh).map(|(y, c)| y * c[0]).sum() };
        // Half the sky: 1 straight up, a half sideways, 0 straight down
        // (band 2 rings a little).
        assert!((e(Vec3::Y) - 1.0).abs() < 0.08, "{}", e(Vec3::Y));
        assert!((e(Vec3::X) - 0.5).abs() < 0.03, "{}", e(Vec3::X));
        assert!(e(Vec3::NEG_Y).abs() < 0.08, "{}", e(Vec3::NEG_Y));
    }

    #[test]
    fn prefiltering_keeps_a_uniform_environment() {
        let env = Environment::from_fn(16, |_| Vec3::splat(2.0));
        let probe = env.specular_probe(4, 16, 1.0);
        assert!(probe.validate().is_ok());
        assert_eq!(probe.levels.len(), 4);
        for level in &probe.levels {
            for face in level {
                for c in face {
                    assert!((c[0] - 2.0).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn radiance_files_round_trip() {
        let studio = Studio {
            floor: Vec3::splat(0.05),
            horizon: Vec3::splat(0.2),
            ceiling: Vec3::new(0.4, 0.5, 0.6),
            lights: vec![StudioLight {
                direction: Vec3::new(0.0, 1.0, -1.0),
                radius: 0.4,
                radiance: Vec3::splat(8.0),
            }],
        };
        let env = Environment::studio(&studio, 16);
        let bytes = env.write_radiance_hdr(64, |d| d);
        let (w, h, pixels) = read_radiance_hdr(&bytes).unwrap();
        assert_eq!((w, h), (64, 32));
        let back = Environment::from_equirect(w, h, &pixels, 16).unwrap();
        let d = Vec3::new(0.0, 1.0, -1.0).normalize();
        let (a, b) = (env.radiance(d), back.radiance(d));
        assert!((a - b).length() < 0.15 * a.length(), "{a} {b}");
    }
}
