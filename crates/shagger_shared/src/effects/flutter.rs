//! SHAG `src/engine/effects/Flutter.ts`, the numbers: cloth in the wind
//! (washing on the lines, flags, banners). A material plugin moves the
//! vertices of the given meshes' materials back and forth along the wind,
//! each by its own phase (from where it is), so a line of washing ripples
//! instead of swinging as one. The motion steps at a few frames a second,
//! like hand-drawn animation, unless `fps` is 0.
//!
//! What changed: there are no material plugins. [`Flutter::attach`] keeps
//! which materials took it (by the caller's id), and
//! [`flutter_params`] is the plugin's `flutterParams` uniform, which the
//! engine's vertex shader reads (`effects::flutter::FLUTTER_WGSL`).

use std::collections::HashSet;

use crate::js::{js_hypot, js_max, js_min};

/// `FlutterSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlutterSettings {
    /// Seconds, for example `performance.now() / 1000`.
    pub time: f64,
    /// How far the cloth moves, world units, at full wind.
    pub amplitude: f64,
    /// Wind strength 0..1 (a still day still stirs a little: `calm`).
    pub wind: f64,
    pub calm: f64,
    /// Wind direction on the ground (Babylon x, z), need not be unit length.
    pub wind_x: f64,
    pub wind_z: f64,
    /// Animation steps a second; 0 moves smoothly.
    pub fps: f64,
}

impl Default for FlutterSettings {
    fn default() -> Self {
        Self {
            time: 0.0,
            amplitude: 2.5,
            wind: 0.0,
            calm: 0.35,
            wind_x: 1.0,
            wind_z: 0.3,
            fps: 8.0,
        }
    }
}

/// A material's class, as `getClassName` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialClass {
    /// `StandardMaterial`.
    Standard,
    /// `PBRMaterial`.
    Pbr,
    /// Any other.
    Other,
}

/// A mesh's material, as `attach` sees it: the caller's id for it and its
/// class (`None`: the mesh has no material).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PluginTarget {
    pub material: Option<(u64, MaterialClass)>,
}

/// `FlutterPlugin.bindForSubMesh`: `flutterParams` (the stepped time, the
/// amplitude now, the wind's unit direction on the ground).
#[must_use]
pub fn flutter_params(s: &FlutterSettings) -> [f64; 4] {
    let t = if s.fps > 0.0 {
        (s.time * s.fps).floor() / s.fps
    } else {
        s.time
    };
    let mut length = js_hypot(&[s.wind_x, s.wind_z]);
    if length == 0.0 || length.is_nan() {
        length = 1.0;
    }
    let strength = s.calm + (1.0 - s.calm) * js_max(0.0, js_min(1.0, s.wind));
    [t, s.amplitude * strength, s.wind_x / length, s.wind_z / length]
}

/// `Flutter`.
#[derive(Debug, Clone, Default)]
pub struct Flutter {
    pub settings: FlutterSettings,
    plugins: Vec<u64>,
    attached: HashSet<u64>,
}

impl Flutter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Make the meshes' materials flutter (Standard and PBR materials).
    /// Returns how many took it.
    pub fn attach(&mut self, meshes: &[PluginTarget]) -> usize {
        let mut count = 0;
        for mesh in meshes {
            let Some((id, class)) = mesh.material else {
                continue;
            };
            if !matches!(class, MaterialClass::Standard | MaterialClass::Pbr) {
                continue;
            }
            if !self.attached.insert(id) {
                continue;
            }
            self.plugins.push(id);
            count += 1;
        }
        count
    }

    /// The materials that took it, in order.
    #[must_use]
    pub fn materials(&self) -> &[u64] {
        &self.plugins
    }

    /// `count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.plugins.len()
    }

    /// The uniform every attached material binds this frame.
    #[must_use]
    pub fn params(&self) -> [f64; 4] {
        flutter_params(&self.settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_motion_steps_and_the_wind_is_a_unit_direction() {
        let mut f = Flutter::new();
        f.settings.time = 1.3;
        f.settings.wind_x = 3.0;
        f.settings.wind_z = 4.0;
        let p = f.params();
        assert_eq!(p[0], 10.0 / 8.0);
        assert_eq!(p[1], 2.5 * 0.35);
        assert_eq!((p[2], p[3]), (0.6, 0.8));
        let target = |id, class| PluginTarget {
            material: Some((id, class)),
        };
        let meshes = [
            target(1, MaterialClass::Standard),
            target(1, MaterialClass::Standard),
            target(2, MaterialClass::Other),
            PluginTarget { material: None },
            target(3, MaterialClass::Pbr),
        ];
        assert_eq!(f.attach(&meshes), 2);
        assert_eq!(f.attach(&meshes), 0);
    }
}
