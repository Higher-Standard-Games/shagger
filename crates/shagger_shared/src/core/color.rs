//! SHAG `src/engine/core/Color.ts`.
//!
//! Colour helpers on 0..255 RGB triples, shared by the media generators, the
//! map tools and the game: parse `#rrggbb`, scale and mix with clamping.
//! Channels are `f64`, as JavaScript numbers are, so a NaN carries through
//! the way it does there.

use crate::js::{is_js_whitespace, js_max, js_min, js_round, to_int32};

/// `Rgb`: a colour as 0..255 red, green, blue.
pub type Rgb = [f64; 3];

/// `hexRgb(value)`: `#rrggbb` (the `#` is optional) as 0..255 RGB.
#[must_use]
pub fn hex_rgb(value: &str) -> Rgb {
    let n = to_int32(parse_int_hex(&value.replacen('#', "", 1)));
    [
        f64::from((n >> 16) & 255),
        f64::from((n >> 8) & 255),
        f64::from(n & 255),
    ]
}

/// `Number.parseInt(text, 16)`: leading whitespace, a sign, an optional
/// `0x`, then as many hex digits as there are; NaN without one.
fn parse_int_hex(text: &str) -> f64 {
    let mut rest = text.trim_start_matches(is_js_whitespace);
    let mut sign = 1.0;
    if let Some(r) = rest.strip_prefix('-') {
        sign = -1.0;
        rest = r;
    } else if let Some(r) = rest.strip_prefix('+') {
        rest = r;
    }
    if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        rest = r;
    }
    let mut value = f64::NAN;
    for c in rest.chars() {
        let Some(d) = c.to_digit(16) else { break };
        value = if value.is_nan() { 0.0 } else { value } * 16.0 + f64::from(d);
    }
    sign * value
}

/// `clampByte(v)`: round and clamp one channel to 0..255.
#[must_use]
pub fn clamp_byte(v: f64) -> f64 {
    js_max(0.0, js_min(255.0, js_round(v)))
}

/// `shadeRgb(c, k)`: scale a colour's value (grime darkens, sun-bleach
/// lightens), clamped to 0..255.
#[must_use]
pub fn shade_rgb(c: Rgb, k: f64) -> Rgb {
    [clamp_byte(c[0] * k), clamp_byte(c[1] * k), clamp_byte(c[2] * k)]
}

/// `mixRgb(a, b, t)`: `a` towards `b` by `t`, rounded and clamped to 0..255.
#[must_use]
pub fn mix_rgb(a: Rgb, b: Rgb, t: f64) -> Rgb {
    [
        clamp_byte(a[0] + (b[0] - a[0]) * t),
        clamp_byte(a[1] + (b[1] - a[1]) * t),
        clamp_byte(a[2] + (b[2] - a[2]) * t),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_reads_with_and_without_hash() {
        assert_eq!(hex_rgb("#ff8000"), [255.0, 128.0, 0.0]);
        assert_eq!(hex_rgb("102030"), [16.0, 32.0, 48.0]);
        assert_eq!(hex_rgb("nope"), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn clamp_keeps_nan() {
        assert!(clamp_byte(f64::NAN).is_nan());
        assert_eq!(clamp_byte(300.0), 255.0);
        assert_eq!(clamp_byte(-2.5), 0.0);
    }
}
