//! Port of SHAG `src/engine/lighting/DayCycle.ts`: day and night for mixed
//! lightmaps. What each light source looks like at an hour, as tints for
//! the lightmap mixer ([`day_cycle_mix`]), and a sun for real-time effects
//! ([`sun_direction_at`]).
//!
//! Colours are keyed by hour and blended in between (a 24-hour loop). The
//! defaults give a warm sunrise and sunset, a blue night with a cool moon,
//! and lamps that light at dusk and go out after dawn. Every curve can be
//! replaced. Tints scale the sets as they were baked, so 1 = the map as
//! authored.

use super::lightmap_mixer::{LightmapMixSlot, LightmapSetInfo, LightmapSetKind};
use super::pixel_cone_light::normalize_to_new;
use crate::js::{js_cos, js_hypot, js_max, js_min, js_sin};

/// `HourCurve`: colours at hours (`[hour, r, g, b]`), sorted by hour, between 0 and 24.
pub type HourCurve = Vec<[f64; 4]>;

/// `DayCycleCurves`.
#[derive(Debug, Clone, PartialEq)]
pub struct DayCycleCurves {
    pub sun: HourCurve,
    pub sky: HourCurve,
    pub moon: HourCurve,
    pub lamps: HourCurve,
}

impl Default for DayCycleCurves {
    /// `DEFAULT_DAY_CURVES`.
    fn default() -> Self {
        Self {
            sun: vec![
                [0.0, 0.0, 0.0, 0.0],
                [5.6, 0.0, 0.0, 0.0],
                [6.6, 1.0, 0.5, 0.25],
                [8.5, 1.0, 0.88, 0.75],
                [11.0, 1.0, 1.0, 1.0],
                [13.0, 1.0, 1.0, 1.0],
                [15.5, 1.0, 0.88, 0.75],
                [17.4, 1.0, 0.5, 0.25],
                [18.4, 0.0, 0.0, 0.0],
                [24.0, 0.0, 0.0, 0.0],
            ],
            sky: vec![
                [0.0, 0.22, 0.26, 0.45],
                [4.8, 0.22, 0.26, 0.45],
                [6.2, 0.6, 0.48, 0.55],
                [8.0, 1.0, 1.0, 1.0],
                [16.5, 1.0, 1.0, 1.0],
                [18.0, 0.85, 0.55, 0.5],
                [19.5, 0.3, 0.3, 0.5],
                [21.0, 0.22, 0.26, 0.45],
                [24.0, 0.22, 0.26, 0.45],
            ],
            moon: vec![
                [0.0, 0.55, 0.7, 1.1],
                [5.0, 0.55, 0.7, 1.1],
                [6.4, 0.0, 0.0, 0.0],
                [17.6, 0.0, 0.0, 0.0],
                [19.5, 0.55, 0.7, 1.1],
                [24.0, 0.55, 0.7, 1.1],
            ],
            lamps: vec![
                [0.0, 1.0, 1.0, 1.0],
                [5.8, 1.0, 1.0, 1.0],
                [7.0, 0.0, 0.0, 0.0],
                [17.2, 0.0, 0.0, 0.0],
                [18.6, 1.0, 1.0, 1.0],
                [24.0, 1.0, 1.0, 1.0],
            ],
        }
    }
}

/// `((hour % 24) + 24) % 24`.
fn wrap_hour(hour: f64) -> f64 {
    ((hour % 24.0) + 24.0) % 24.0
}

/// `curveAt`: a curve's colour at `hour` (wrapped into 0-24), linear between keys.
///
/// # Panics
/// On an empty curve, where SHAG reads `undefined`.
#[must_use]
pub fn curve_at(curve: &[[f64; 4]], hour: f64) -> [f64; 3] {
    let h = wrap_hour(hour);
    let mut i = 0usize;
    while (i as isize) < curve.len() as isize - 2 && curve[i + 1][0] <= h {
        i += 1;
    }
    let a = curve[i];
    let b = curve[(i + 1).min(curve.len() - 1)];
    let span = b[0] - a[0];
    let f = if span > 0.0 {
        js_max(0.0, js_min(1.0, (h - a[0]) / span))
    } else {
        0.0
    };
    [
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        a[3] + (b[3] - a[3]) * f,
    ]
}

/// `DayWeather`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DayWeather {
    /// 0..1: cloud cover; dims the sun and greys the sky.
    pub overcast: f64,
    /// 0..: a lightning flash now, lighting the sky and sun or moon bakes blue-white.
    pub flash: f64,
}

fn tint(c: [f64; 3], scale: f64) -> [f64; 3] {
    [c[0] * scale, c[1] * scale, c[2] * scale]
}

/// `dayCycleMix`: the mix for `hour`: sky, lamps, and the two sun bakes
/// either side of the sun (or, before the first and after the last, the
/// nearest sun and the moon). `moon` scales the moon, 1 = as baked.
#[must_use]
pub fn day_cycle_mix(
    sets: &[LightmapSetInfo],
    hour: f64,
    moon: f64,
    curves: &DayCycleCurves,
    weather: DayWeather,
) -> Vec<LightmapMixSlot> {
    let h = wrap_hour(hour);
    let mut slots = Vec::new();
    let index = |kind: LightmapSetKind| sets.iter().position(|set| set.kind == kind);
    let cover = js_max(0.0, js_min(1.0, weather.overcast));
    let flash = js_max(0.0, weather.flash);
    if let Some(sky) = index(LightmapSetKind::Sky) {
        let c = curve_at(&curves.sky, h);
        // Clouds grey the sky a little and dim it; lightning lights it blue-white
        let grey = (c[0] + c[1] + c[2]) / 3.0;
        let dim = 1.0 - 0.3 * cover;
        slots.push(LightmapMixSlot {
            set: sky,
            tint: [
                (c[0] + (grey - c[0]) * cover * 0.6) * dim + flash * 1.0,
                (c[1] + (grey - c[1]) * cover * 0.6) * dim + flash * 1.05,
                (c[2] + (grey - c[2]) * cover * 0.6) * dim + flash * 1.25,
            ],
        });
    }
    if let Some(lamps) = index(LightmapSetKind::Lamps) {
        slots.push(LightmapMixSlot {
            set: lamps,
            tint: tint(curve_at(&curves.lamps, h), 1.0),
        });
    }
    let mut suns: Vec<(usize, &LightmapSetInfo)> = sets
        .iter()
        .enumerate()
        .filter(|(_, set)| set.kind == LightmapSetKind::Sun)
        .collect();
    // Array.prototype.sort is stable; a NaN comparison counts as equal
    suns.sort_by(|a, b| {
        let d = a.1.hour - b.1.hour;
        if d < 0.0 {
            std::cmp::Ordering::Less
        } else if d > 0.0 {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    let sun = tint(curve_at(&curves.sun, h), 1.0 - 0.8 * cover);
    // Lightning on a directional set: shadows from the flash, split like the sun
    let strike = |t: [f64; 3], share: f64| {
        [
            t[0] + flash * 0.8 * share,
            t[1] + flash * 0.85 * share,
            t[2] + flash * 1.05 * share,
        ]
    };
    let moon_set = index(LightmapSetKind::Moon);
    let moon_slot = |set: usize| LightmapMixSlot {
        set,
        tint: strike(tint(curve_at(&curves.moon, h), moon * (1.0 - 0.8 * cover)), 1.0),
    };
    if let (Some(first), Some(last)) = (suns.first(), suns.last()) {
        if h <= first.1.hour || h >= last.1.hour {
            let nearest = if h <= first.1.hour { first } else { last };
            slots.push(LightmapMixSlot {
                set: nearest.0,
                tint: tint(sun, 1.0),
            });
            if let Some(m) = moon_set {
                slots.push(moon_slot(m));
            }
        } else {
            let mut k = 0;
            while suns[k + 1].1.hour <= h {
                k += 1;
            }
            let (a, b) = (suns[k], suns[k + 1]);
            let f = (h - a.1.hour) / js_max(1e-6, b.1.hour - a.1.hour);
            slots.push(LightmapMixSlot {
                set: a.0,
                tint: strike(tint(sun, 1.0 - f), 1.0 - f),
            });
            slots.push(LightmapMixSlot {
                set: b.0,
                tint: strike(tint(sun, f), f),
            });
        }
    } else if let Some(m) = moon_set {
        slots.push(moon_slot(m));
    }
    slots
}

/// `sunDirectionAt`: the sun's direction of travel at `hour`, Babylon axes,
/// on the arc the compiler baked: up at 6, `noon` at 12, down at 18. `noon`
/// is the noon sun's direction of travel (pointing down). At night it gives
/// the moon's, mirrored across the sky.
#[must_use]
pub fn sun_direction_at(noon: [f64; 3], hour: f64) -> [f64; 3] {
    let h = wrap_hour(hour);
    // Towards the sun, Babylon axes: Y up
    let to = normalize_to_new(noon.map(|c| -c));
    let flat = js_hypot(&[to[0], to[2]]);
    let south = if flat > 1e-6 {
        [to[0] / flat, 0.0, to[2] / flat]
    } else {
        [0.0, 0.0, -1.0]
    };
    // Not `contains`: a NaN hour takes the sun's path, as in SHAG
    #[allow(clippy::manual_range_contains)]
    if h < 6.0 || h > 18.0 {
        // The moon: high over the other side, a little lower than the noon sun
        return normalize_to_new([to[0], -to[1], to[2]]);
    }
    // Sunrise a quarter turn from the noon sun's compass direction
    let east = [-south[2], 0.0, south[0]];
    let angle = (std::f64::consts::PI * (h - 6.0)) / 12.0;
    let c = js_cos(angle);
    let s = js_sin(angle);
    normalize_to_new([
        -(east[0] * c + to[0] * s),
        -(east[1] * c + to[1] * s),
        -(east[2] * c + to[2] * s),
    ])
}
