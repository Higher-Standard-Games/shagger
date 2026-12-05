//! Port of SHAG `src/engine/effects/WatercolorPostProcess.ts`, the parts
//! that need no GPU: the settings, a pigment's absorbance and the view
//! angles behind the paper offset. The passes are the engine's
//! `effects::watercolor_post_process`.

use crate::js::{js_atan2, js_log, js_max, js_min};

/// `[r, g, b]`, 0-1.
pub type Rgb = [f64; 3];

/// `WatercolorSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WatercolorSettings {
    /// Scales all pigment density.
    pub strength: f64,
    /// The grey density the darkest wash rolls off toward.
    pub darkest: f64,
    /// 0: the scene's own colours, 1: one pigment (`pigment_color`).
    pub pigment: f64,
    /// The single pigment at full strength on the paper, display RGB 0-1.
    pub pigment_color: Rgb,
    /// Paper colour, display RGB 0-1.
    pub paper_color: Rgb,
    /// Hand tremor, px.
    pub wobble: f64,
    /// Size of the tremor's features, px.
    pub wobble_scale: f64,
    /// Aerial perspective: distance thins the paint toward bare paper, 0-1.
    pub distance_fade: f64,
    /// How much of the sky's colour is painted, 0-1.
    pub sky_wash: f64,
    /// Radius of the density blur, px (0-12).
    pub blur: f64,
    pub edge_darken: f64,
    pub gaps: f64,
    pub bleed: f64,
    pub wet_edge: f64,
    pub grain: f64,
    pub relief: f64,
    /// Paper texels per screen pixel.
    pub paper_zoom: f64,
    pub outline: f64,
    pub outline_width: f64,
    pub outline_wobble: f64,
    /// Relative depth jump that draws an outline.
    pub outline_threshold: f64,
    /// Ink density per channel.
    pub ink_color: Rgb,
    /// Brush dabs, 0 off.
    pub dabs: f64,
    pub dab_length: f64,
    pub dab_width: f64,
}

/// `DEFAULT_WATERCOLOR`.
pub const DEFAULT_WATERCOLOR: WatercolorSettings = WatercolorSettings {
    strength: 0.8,
    darkest: 1.2,
    pigment: 0.0,
    pigment_color: [0.43, 0.53, 0.79],
    paper_color: [0.957, 0.937, 0.89],
    wobble: 1.5,
    wobble_scale: 38.0,
    distance_fade: 0.45,
    sky_wash: 0.6,
    blur: 4.0,
    edge_darken: 1.2,
    gaps: 0.15,
    bleed: 0.3,
    wet_edge: 0.5,
    grain: 0.25,
    relief: 0.015,
    paper_zoom: 1.8,
    outline: 0.3,
    outline_width: 1.2,
    outline_wobble: 3.0,
    outline_threshold: 0.12,
    ink_color: [0.9, 0.85, 0.7],
    dabs: 0.0,
    dab_length: 30.0,
    dab_width: 10.0,
};

impl Default for WatercolorSettings {
    fn default() -> Self {
        DEFAULT_WATERCOLOR
    }
}

/// `pigmentAbsorbance`: a pigment's density per unit of grey density on this
/// paper, normalised to mean 1.
#[must_use]
pub fn pigment_absorbance(pigment: &Rgb, paper: &Rgb) -> Rgb {
    let abs: [f64; 3] = std::array::from_fn(|i| -js_log(js_min(js_max(pigment[i] / paper[i], 1e-3), 1.0)));
    let mean = (abs[0] + abs[1] + abs[2]) / 3.0;
    // `|| 1`: zero and NaN are falsy
    let mean = if mean == 0.0 || mean.is_nan() { 1.0 } else { mean };
    [abs[0] / mean, abs[1] / mean, abs[2] / mean]
}

/// `ViewAngles`: follows a camera's yaw and pitch as a continuous angle (no
/// jump where yaw wraps at ±π), for the paper offset.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ViewAngles {
    pub yaw: f64,
    pub pitch: f64,
    last_yaw: Option<f64>,
}

impl ViewAngles {
    /// `update`, from the camera's forward direction (Babylon, left-handed).
    pub fn update(&mut self, forward: [f64; 3]) {
        let yaw = js_atan2(forward[0], forward[2]);
        match self.last_yaw {
            None => self.yaw = yaw,
            Some(last) => {
                let mut delta = yaw - last;
                if delta > std::f64::consts::PI {
                    delta -= 2.0 * std::f64::consts::PI;
                } else if delta < -std::f64::consts::PI {
                    delta += 2.0 * std::f64::consts::PI;
                }
                self.yaw += delta;
            }
        }
        self.last_yaw = Some(yaw);
        self.pitch = libm::asin(js_max(-1.0, js_min(1.0, forward[1])));
    }

    /// `paperOffset`: where the sheet is under the screen, px. Turning slides
    /// it as far as the view moves at the centre.
    #[must_use]
    pub fn paper_offset(&self, height_px: f64, fov_y: f64) -> [f64; 2] {
        let px_per_radian = height_px / js_max(fov_y, 1e-3);
        [self.yaw * px_per_radian, -self.pitch * px_per_radian]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absorbance_has_mean_one() {
        let a = pigment_absorbance(&DEFAULT_WATERCOLOR.pigment_color, &DEFAULT_WATERCOLOR.paper_color);
        assert!(((a[0] + a[1] + a[2]) / 3.0 - 1.0).abs() < 1e-12);
        // Paper on paper has no density: the mean falls back to 1.
        let p = DEFAULT_WATERCOLOR.paper_color;
        assert_eq!(pigment_absorbance(&p, &p), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn yaw_unwraps() {
        let mut v = ViewAngles::default();
        v.update([0.1, 0.0, -1.0]);
        let first = v.yaw;
        v.update([-0.1, 0.0, -1.0]);
        assert!(v.yaw > first, "turning across -z keeps going: {} {}", first, v.yaw);
        assert!(v.yaw > std::f64::consts::PI);
    }
}
