//! Port of SHAG `src/engine/effects/GradeProfiles.ts`: colour-grade profiles
//! ("mood"), named looks that blend, so a map or the game can tint the
//! picture towards ember red near a fire, cold blue on a mountain, or sepia
//! for a memory, and crossfade as the camera moves.
//!
//! A profile is data: a channel-mixing matrix, lift / gamma / gain (shadows,
//! midtones, highlights), saturation, contrast, exposure, a tint, a shaped
//! vignette, and an optional lookup table (a 16x16x16 colour cube laid out as
//! a 256x16 strip, the usual LUT image). Every field is optional; a missing
//! field is neutral.
//!
//! [`GradeMixer`] turns weighted profiles into one set of numbers per frame:
//! each profile pulls the result away from neutral by its weight
//! (`neutral + sum(weight * (profile - neutral))`), so two half-weighted
//! profiles mix and one fully weighted profile is exact. Weights come from
//! layers the game pushes and pops with fades, and from zones (a point, a
//! radius and a falloff) that weigh themselves by distance to a point the
//! caller passes in (the camera's target). Up to two lookup tables blend at
//! once; the two heaviest win.
//!
//! This file only does the numbers; the engine's `DioramaPostProcess`
//! applies them.

use crate::js::{js_hypot, js_max, js_min, js_round};

/// `Rgb`: linear colour, 0-1 (may leave that range).
pub type Rgb = [f64; 3];
/// `Mat3`: row-major 3x3, applied as `out = M * rgb`.
pub type Mat3 = [f64; 9];

/// `GradeProfile`. `None` is neutral.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GradeProfile {
    pub matrix: Option<Mat3>,
    /// Added to the shadows (0 = none).
    pub lift: Option<Rgb>,
    /// Midtone power (1 = none; above 1 brightens).
    pub gamma: Option<Rgb>,
    /// Multiplies the highlights (1 = none).
    pub gain: Option<Rgb>,
    /// Multiplies everything (1 = none).
    pub tint: Option<Rgb>,
    pub saturation: Option<f64>,
    /// Around mid grey (1 = none).
    pub contrast: Option<f64>,
    /// In stops (0 = none).
    pub exposure: Option<f64>,
    /// Extra vignette (0 = none) and the tint it multiplies the edges by.
    pub vignette: Option<f64>,
    pub vignette_color: Option<Rgb>,
    /// A LUT strip image (URL or PK3 path) and how much of it to apply (default 1).
    pub lut: Option<String>,
    pub lut_amount: Option<f64>,
}

/// One of [`GradeState::luts`].
#[derive(Debug, Clone, PartialEq)]
pub struct GradeLut {
    pub lut: String,
    pub amount: f64,
}

/// `GradeState`: the blended numbers, ready for a shader.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeState {
    pub matrix: Mat3,
    pub lift: Rgb,
    pub gamma: Rgb,
    pub gain: Rgb,
    pub tint: Rgb,
    pub saturation: f64,
    pub contrast: f64,
    pub exposure: f64,
    pub vignette: f64,
    pub vignette_color: Rgb,
    /// Up to two lookup tables with their amounts.
    pub luts: Vec<GradeLut>,
}

impl Default for GradeState {
    fn default() -> Self {
        neutral_grade()
    }
}

/// Edge tint for a profile vignette that names no colour: dark and a little warm.
const DEFAULT_VIGNETTE_TINT: Rgb = [0.32, 0.27, 0.24];
const IDENTITY: Mat3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

/// `neutralGrade`.
#[must_use]
pub fn neutral_grade() -> GradeState {
    GradeState {
        matrix: IDENTITY,
        lift: [0.0; 3],
        gamma: [1.0; 3],
        gain: [1.0; 3],
        tint: [1.0; 3],
        saturation: 1.0,
        contrast: 1.0,
        exposure: 0.0,
        vignette: 0.0,
        vignette_color: [0.0; 3],
        luts: Vec::new(),
    }
}

/// `BUILT_IN_GRADES`: a few starting looks, in order; games register their
/// own with [`GradeMixer::define`].
#[must_use]
pub fn built_in_grades() -> Vec<(&'static str, GradeProfile)> {
    vec![
        ("neutral", GradeProfile::default()),
        // Late afternoon: warm highlights, slightly lifted amber shadows.
        (
            "golden",
            GradeProfile {
                gain: Some([1.08, 1.0, 0.86]),
                lift: Some([0.012, 0.006, 0.0]),
                saturation: Some(1.08),
                contrast: Some(1.05),
                ..GradeProfile::default()
            },
        ),
        // Fire nearby: red-orange, deep shadows, heavy vignette.
        (
            "burning",
            GradeProfile {
                matrix: Some([1.12, 0.08, 0.0, 0.06, 0.88, 0.0, 0.02, 0.04, 0.7]),
                gain: Some([1.15, 0.92, 0.72]),
                lift: Some([0.02, 0.0, -0.005]),
                saturation: Some(1.15),
                contrast: Some(1.18),
                vignette: Some(0.45),
                vignette_color: Some([0.7, 0.2, 0.08]),
                ..GradeProfile::default()
            },
        ),
        // Night: blue, darker, less colour; warm lights still read against it.
        (
            "night",
            GradeProfile {
                gain: Some([0.62, 0.72, 0.95]),
                gamma: Some([0.9, 0.92, 1.0]),
                saturation: Some(0.7),
                exposure: Some(-0.6),
                vignette: Some(0.35),
                vignette_color: Some([0.22, 0.28, 0.45]),
                ..GradeProfile::default()
            },
        ),
        // Cold, high ground: teal shadows, pale highlights.
        (
            "cold",
            GradeProfile {
                lift: Some([-0.01, 0.012, 0.035]),
                gain: Some([0.88, 0.98, 1.12]),
                saturation: Some(0.78),
                contrast: Some(1.05),
                ..GradeProfile::default()
            },
        ),
        // A memory or a dream: sepia, soft, faded blacks.
        (
            "memory",
            GradeProfile {
                matrix: Some([0.48, 0.66, 0.16, 0.42, 0.62, 0.14, 0.33, 0.5, 0.12]),
                lift: Some([0.03, 0.025, 0.015]),
                contrast: Some(0.9),
                vignette: Some(0.5),
                vignette_color: Some([0.55, 0.42, 0.28]),
                ..GradeProfile::default()
            },
        ),
    ]
}

#[derive(Debug, Clone)]
struct Layer {
    name: String,
    weight: f64,
    target: f64,
    /// Weight change per second.
    rate: f64,
}

/// `GradeZone`.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeZone {
    pub profile: String,
    /// Centre, in whatever space the caller's `update(point)` uses.
    pub x: f64,
    pub y: f64,
    pub z: f64,
    /// Full weight inside this radius.
    pub radius: f64,
    /// Fades to zero over this distance past the radius.
    pub falloff: f64,
    /// Most weight the zone gives (default 1).
    pub strength: Option<f64>,
}

/// `GradeMixer`.
#[derive(Debug, Clone)]
pub struct GradeMixer {
    /// A `Map`: names in the order first defined.
    profiles: Vec<(String, GradeProfile)>,
    layers: Vec<Layer>,
    zones: Vec<GradeZone>,
}

impl Default for GradeMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl GradeMixer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            profiles: built_in_grades()
                .into_iter()
                .map(|(name, p)| (name.to_owned(), p))
                .collect(),
            layers: Vec::new(),
            zones: Vec::new(),
        }
    }

    fn profile(&self, name: &str) -> Option<&GradeProfile> {
        self.profiles.iter().find(|(n, _)| n == name).map(|(_, p)| p)
    }

    /// `define`: add or replace a named profile.
    pub fn define(&mut self, name: &str, profile: GradeProfile) {
        if let Some(slot) = self.profiles.iter_mut().find(|(n, _)| n == name) {
            slot.1 = profile;
        } else {
            self.profiles.push((name.to_owned(), profile));
        }
    }

    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.profile(name).is_some()
    }

    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.profiles.iter().map(|(n, _)| n.clone()).collect()
    }

    /// `push(name, { fade, weight })`: fade a profile in as a layer on top
    /// (seconds; 0 = at once). `None` takes the defaults (1 and 1).
    pub fn push(&mut self, name: &str, fade: Option<f64>, weight: Option<f64>) {
        let target = weight.unwrap_or(1.0);
        let fade = fade.unwrap_or(1.0);
        let index = match self.layers.iter().position(|l| l.name == name) {
            Some(i) => i,
            None => {
                self.layers.push(Layer {
                    name: name.to_owned(),
                    weight: if fade > 0.0 { 0.0 } else { target },
                    target,
                    rate: 0.0,
                });
                self.layers.len() - 1
            }
        };
        let layer = &mut self.layers[index];
        layer.target = target;
        layer.rate = if fade > 0.0 { 1.0 / fade } else { f64::INFINITY };
    }

    /// `pop(name, { fade })`: fade a layer out and drop it (the last pushed
    /// when no name is given).
    pub fn pop(&mut self, name: Option<&str>, fade: Option<f64>) {
        let layer = match name.filter(|n| !n.is_empty()) {
            Some(n) => self.layers.iter_mut().find(|l| l.name == n),
            None => self.layers.last_mut(),
        };
        let Some(layer) = layer else { return };
        let fade = fade.unwrap_or(1.0);
        layer.target = 0.0;
        layer.rate = if fade > 0.0 { 1.0 / fade } else { f64::INFINITY };
    }

    /// `clear`: drop every layer at once.
    pub fn clear(&mut self) {
        self.layers.clear();
    }

    /// `setZones`.
    pub fn set_zones(&mut self, zones: Vec<GradeZone>) {
        self.zones = zones;
    }

    /// `weights`: current weight of each layer, for debugging.
    #[must_use]
    pub fn weights(&self) -> Vec<(String, f64)> {
        self.layers
            .iter()
            .map(|l| (format!("layer:{}", l.name), l.weight))
            .collect()
    }

    /// `update`: advance fades and blend. `base` is the always-on profile
    /// (a map's or the console's), `point` weighs the zones.
    pub fn update(&mut self, dt: f64, base: &str, point: Option<[f64; 3]>) -> GradeState {
        // `dt || 0`: NaN and 0 are 0.
        let dt = if dt.is_nan() { 0.0 } else { dt };
        for layer in &mut self.layers {
            // An instant layer (rate Infinity) is at its target whatever dt is: Infinity
            // times a zero dt is NaN, and a NaN weight would drop the layer for good
            if !layer.rate.is_finite() {
                layer.weight = layer.target;
                continue;
            }
            let step = layer.rate * js_max(0.0, dt);
            layer.weight = if layer.weight < layer.target {
                js_min(layer.target, layer.weight + step)
            } else {
                js_max(layer.target, layer.weight - step)
            };
        }
        self.layers.retain(|l| !(l.target == 0.0 && l.weight == 0.0));

        let mut sources: Vec<(&GradeProfile, f64)> = Vec::new();
        let mut add = |name: &str, weight: f64| {
            if let Some(profile) = self.profile(name)
                && weight > 0.0
            {
                sources.push((profile, js_min(1.0, weight)));
            }
        };
        add(base, 1.0);
        if let Some([x, y, z]) = point {
            for zone in &self.zones {
                let d = js_hypot(&[x - zone.x, y - zone.y, z - zone.z]);
                let w = if d <= zone.radius {
                    1.0
                } else {
                    1.0 - (d - zone.radius) / js_max(1.0, zone.falloff)
                };
                add(&zone.profile, js_max(0.0, w) * zone.strength.unwrap_or(1.0));
            }
        }
        for layer in &self.layers {
            add(&layer.name, layer.weight);
        }
        blend(&sources)
    }
}

/// `blend`: weighted profiles as neutral plus each profile's weighted difference.
#[must_use]
pub fn blend(sources: &[(&GradeProfile, f64)]) -> GradeState {
    let mut out = neutral_grade();
    // SHAG's `mixRgb(out.lift, p.lift, n.lift, w)` subtracts `n.lift`, but
    // `Object.assign(out, { ...n })` made `out.lift` and `n.lift` the same
    // array: the "neutral" is the running result, so each profile's colours
    // (lift, gamma, gain, tint) lerp the result towards it by its weight
    // instead of adding their difference from neutral. Kept as SHAG does it.
    let mix_rgb = |target: &mut Rgb, value: Option<Rgb>, w: f64| {
        if let Some(value) = value {
            for i in 0..3 {
                target[i] += (value[i] - target[i]) * w;
            }
        }
    };
    let mut luts: Vec<GradeLut> = Vec::new();
    let mut vignette_weight = 0.0;
    let mut vignette_color: Rgb = [0.0; 3];
    for &(p, w) in sources {
        if let Some(m) = p.matrix {
            for i in 0..9 {
                out.matrix[i] += (m[i] - IDENTITY[i]) * w;
            }
        }
        mix_rgb(&mut out.lift, p.lift, w);
        mix_rgb(&mut out.gamma, p.gamma, w);
        mix_rgb(&mut out.gain, p.gain, w);
        mix_rgb(&mut out.tint, p.tint, w);
        if let Some(s) = p.saturation {
            out.saturation += (s - 1.0) * w;
        }
        if let Some(c) = p.contrast {
            out.contrast += (c - 1.0) * w;
        }
        if let Some(e) = p.exposure {
            out.exposure += e * w;
        }
        if let Some(v) = p.vignette {
            out.vignette += v * w;
            let c = p.vignette_color.unwrap_or(DEFAULT_VIGNETTE_TINT);
            for i in 0..3 {
                vignette_color[i] += c[i] * v * w;
            }
            vignette_weight += v * w;
        }
        if let Some(lut) = &p.lut {
            luts.push(GradeLut {
                lut: lut.clone(),
                amount: p.lut_amount.unwrap_or(1.0) * w,
            });
        }
    }
    if vignette_weight > 0.0 {
        out.vignette_color = vignette_color.map(|c| c / vignette_weight);
    }
    // A stable sort, heaviest first, as Array.prototype.sort.
    luts.sort_by(|a, b| b.amount.partial_cmp(&a.amount).unwrap_or(std::cmp::Ordering::Equal));
    out.luts = luts
        .into_iter()
        .take(2)
        .map(|l| GradeLut {
            lut: l.lut,
            amount: js_min(1.0, l.amount),
        })
        .collect();
    out
}

/// `lutStrip`: a lookup-table strip (256x16, RGBA bytes) for a colour
/// transform, for making LUT images in code. Slice b runs left to right;
/// within a slice, red runs left to right and green top to bottom (row 0,
/// the top of the image, is green 0). Load it without flipping.
pub fn lut_strip(mut transform: impl FnMut(Rgb) -> Rgb) -> Vec<u8> {
    const SIZE: usize = 16;
    let mut bytes = vec![0u8; SIZE * SIZE * SIZE * 4];
    let top = (SIZE - 1) as f64;
    for b in 0..SIZE {
        for g in 0..SIZE {
            for r in 0..SIZE {
                let out = transform([r as f64 / top, g as f64 / top, b as f64 / top]);
                let x = b * SIZE + r;
                let y = g;
                let i = (y * SIZE * SIZE + x) * 4;
                for c in 0..3 {
                    // Uint8Array stores ToUint8 of the rounded value; NaN is 0.
                    let v = js_round(js_max(0.0, js_min(1.0, out[c])) * 255.0);
                    bytes[i + c] = if v.is_nan() { 0 } else { v as u8 };
                }
                bytes[i + 3] = 255;
            }
        }
    }
    bytes
}
