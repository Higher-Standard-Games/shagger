//! SHAG `src/engine/effects/PixelBeams.ts`: swinging searchlight beams for
//! pixel-art backdrops (title screens, painted skies). Each beam is a thin
//! cone from a point on the horizon, drawn with 4 x 4 ordered dithering so it
//! stays crisp pixel art at any angle, fading along its length and
//! brightest along its axis. The angle swings on a sine, so calling
//! [`draw_pixel_beams`] every frame animates it; the dither pattern is fixed
//! to the screen, which makes moving beams shimmer like old film.
//!
//! Pure, on an RGBA buffer (`ImageData`, as `ui::canvas2d` makes it):
//! values are stored as a `Uint8ClampedArray` stores them.

use serde::Deserialize;
use shagger_shared::js::{js_cos, js_max, js_min, js_round, js_sin, js_tan};

pub use crate::ui::canvas2d::ImageData as RgbaBuffer;

/// `PixelBeam`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PixelBeam {
    /// Source on the buffer, in pixels.
    pub x: f64,
    pub y: f64,
    /// Centre angle in radians (screen space, -PI/2 points straight up).
    pub angle: f64,
    /// Swing amplitude in radians, period in seconds and phase in radians.
    pub swing: f64,
    pub period: f64,
    pub phase: f64,
    /// Half-width of the cone in radians and its length in pixels.
    pub width: f64,
    pub reach: f64,
    /// Colour (0..255 each) and coverage at the source (0..1).
    pub color: [f64; 3],
    pub strength: f64,
}

const BAYER4: [f64; 16] = [
    0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0,
];

/// A number as a `Uint8ClampedArray` stores it: clamped, rounded half to even.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn to_uint8_clamp(x: f64) -> u8 {
    if x.is_nan() {
        return 0;
    }
    x.clamp(0.0, 255.0).round_ties_even() as u8
}

/// `beamAngle`: the beam's angle at `time` seconds.
#[must_use]
pub fn beam_angle(beam: &PixelBeam, time: f64) -> f64 {
    beam.angle + beam.swing * js_sin((time / beam.period) * std::f64::consts::PI * 2.0 + beam.phase)
}

/// `drawPixelBeams`: draws `beams` as they stand at `time` into `target`
/// (opaque pixels over whatever is there). `clear` empties the buffer first,
/// for a beams-only layer. The lamp at each source is a small bright dot.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn draw_pixel_beams(target: &mut RgbaBuffer, beams: &[PixelBeam], time: f64, clear: bool) {
    let width = f64::from(target.width);
    let height = f64::from(target.height);
    let w = target.width as usize;
    let data = &mut target.data;
    if clear {
        data.fill(0);
    }
    for beam in beams {
        let a = beam_angle(beam, time);
        let dir_x = js_cos(a);
        let dir_y = js_sin(a);
        // Bounding box of the cone, to skip most of the buffer.
        let ends = [
            [beam.x, beam.y],
            [
                beam.x + js_cos(a - beam.width) * beam.reach,
                beam.y + js_sin(a - beam.width) * beam.reach,
            ],
            [
                beam.x + js_cos(a + beam.width) * beam.reach,
                beam.y + js_sin(a + beam.width) * beam.reach,
            ],
            [beam.x + dir_x * beam.reach, beam.y + dir_y * beam.reach],
        ];
        let min = |k: usize| ends.iter().map(|e| e[k]).fold(f64::INFINITY, js_min);
        let max = |k: usize| ends.iter().map(|e| e[k]).fold(f64::NEG_INFINITY, js_max);
        let x0 = js_max(0.0, min(0).floor());
        let x1 = js_min(width - 1.0, max(0).ceil());
        let y0 = js_max(0.0, min(1).floor());
        let y1 = js_min(height - 1.0, max(1).ceil());
        let tan_w = js_tan(beam.width);
        let mut y = y0;
        while y <= y1 {
            let mut x = x0;
            while x <= x1 {
                let dx = x + 0.5 - beam.x;
                let dy = y + 0.5 - beam.y;
                let along = dx * dir_x + dy * dir_y;
                x += 1.0;
                if along <= 0.0 || along > beam.reach {
                    continue;
                }
                let across = (-dx * dir_y + dy * dir_x).abs() / (along * tan_w + 0.6);
                if across > 1.0 {
                    continue;
                }
                let fade = 1.0 - along / beam.reach;
                let core = 1.0 - across;
                let coverage = beam.strength * fade * (0.35 + 0.65 * core);
                let (xi, yi) = ((x - 1.0) as usize, y as usize);
                if (BAYER4[(yi & 3) * 4 + (xi & 3)] + 0.5) / 16.0 >= coverage {
                    continue;
                }
                let o = (yi * w + xi) * 4;
                data[o] = to_uint8_clamp(beam.color[0]);
                data[o + 1] = to_uint8_clamp(beam.color[1]);
                data[o + 2] = to_uint8_clamp(beam.color[2]);
                data[o + 3] = 255;
            }
            y += 1.0;
        }
        // The lamp.
        let lx = js_round(beam.x);
        let ly = js_round(beam.y) - 1.0;
        for (ox, oy) in [(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0)] {
            let px = lx + ox;
            let py = ly + oy;
            if px < 0.0 || py < 0.0 || px >= width || py >= height {
                continue;
            }
            let o = ((py * width + px) * 4.0) as usize;
            data[o] = to_uint8_clamp(255f64.min(beam.color[0] + 30.0));
            data[o + 1] = to_uint8_clamp(255f64.min(beam.color[1] + 30.0));
            data[o + 2] = to_uint8_clamp(255f64.min(beam.color[2] + 30.0));
            data[o + 3] = 255;
        }
    }
}
