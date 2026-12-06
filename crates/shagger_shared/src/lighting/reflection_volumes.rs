//! Port of SHAG `src/engine/lighting/ReflectionVolumes.ts`, the part that
//! needs no GPU: a [`ReflectionVolumeSpec`] made into a
//! [`ReflectionVolume`] ([`volume_from_spec`], the numbers `build` works
//! out). The captures are the engine's `lighting::reflection_volumes`.

use super::bsp_reflection_plugin::{ReflectionFaces, ReflectionVolume};
use crate::js::{js_max, js_min};

/// `PROBE_SIZE`: pixels per cube face.
pub const PROBE_SIZE: u32 = 256;

/// `ReflectionVolumeSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ReflectionVolumeSpec {
    /// Box corners, Babylon space.
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Capture point; default the box's middle lifted by `probe_height`.
    pub probe: Option<[f64; 3]>,
    pub probe_height: Option<f64>,
    pub strength: Option<f64>,
    pub tint: Option<[f64; 3]>,
    pub faces: Option<ReflectionFaces>,
    pub puddles: Option<f64>,
    pub reach: Option<f64>,
}

/// The volume `build` makes of `spec`.
#[must_use]
pub fn volume_from_spec(spec: &ReflectionVolumeSpec) -> ReflectionVolume {
    let min: [f64; 3] = std::array::from_fn(|i| js_min(spec.min[i], spec.max[i]));
    let max: [f64; 3] = std::array::from_fn(|i| js_max(spec.min[i], spec.max[i]));
    let lift = [0.0, spec.probe_height.unwrap_or(48.0), 0.0];
    let probe = spec
        .probe
        .unwrap_or_else(|| std::array::from_fn(|i| (min[i] + max[i]) * 0.5 + lift[i]));
    ReflectionVolume {
        min,
        max,
        probe,
        strength: spec.strength.unwrap_or(0.6),
        tint: spec.tint.unwrap_or([0.85, 0.88, 0.95]),
        faces: spec.faces.unwrap_or_default(),
        puddles: spec.puddles.unwrap_or(0.0),
        reach: spec.reach.unwrap_or(256.0),
    }
}
