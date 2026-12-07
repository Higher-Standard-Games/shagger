//! SHAG `src/engine/effects/PixelSnow.ts`: slowly falling pixel snow for 2D
//! backdrops. Each flake falls at its own speed, sways sideways on a sine
//! and wraps from the bottom back to the top, so [`draw_pixel_snow`] called
//! every frame animates it without any state. Near flakes are 2 x 2 pixels
//! and fall faster, far ones single pixels.
//!
//! Pure, on an RGBA buffer, like `pixel_beams`.

use serde::Deserialize;
use shagger_shared::js::{js_round, js_sin};

use super::pixel_beams::{RgbaBuffer, to_uint8_clamp};

/// `PixelFlake`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PixelFlake {
    /// Position at time 0, in pixels.
    pub x: f64,
    pub y: f64,
    /// Fall speed in pixels per second.
    pub speed: f64,
    /// Sideways sway: amplitude in pixels, period in seconds, phase in radians.
    pub sway: f64,
    pub period: f64,
    pub phase: f64,
    /// 1 or 2 pixels square.
    pub size: f64,
    pub color: [f64; 3],
}

/// `drawPixelSnow`: draws the flakes as they are at `time` seconds; `clear`
/// empties the buffer first.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn draw_pixel_snow(target: &mut RgbaBuffer, flakes: &[PixelFlake], time: f64, clear: bool) {
    let width = f64::from(target.width);
    let height = f64::from(target.height);
    let data = &mut target.data;
    if clear {
        data.fill(0);
    }
    for f in flakes {
        let y = ((((f.y + f.speed * time) % height) + height) % height).floor();
        let x = js_round(f.x + f.sway * js_sin((time / f.period) * std::f64::consts::PI * 2.0 + f.phase));
        let mut j = 0.0;
        while j < f.size {
            let mut i = 0.0;
            while i < f.size {
                let px = x + i;
                let py = y + j;
                i += 1.0;
                if px < 0.0 || py < 0.0 || px >= width || py >= height {
                    continue;
                }
                let o = ((py * width + px) * 4.0) as usize;
                data[o] = to_uint8_clamp(f.color[0]);
                data[o + 1] = to_uint8_clamp(f.color[1]);
                data[o + 2] = to_uint8_clamp(f.color[2]);
                data[o + 3] = 255;
            }
            j += 1.0;
        }
    }
}
