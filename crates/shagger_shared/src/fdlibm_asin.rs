// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
//
// Ported to Rust from fdlibm 5.3 (e_asin.c), which V8 uses for `Math.asin`
// (src/base/ieee754.cc). The arithmetic and its order are fdlibm's, so the
// results match V8 bit for bit. The notice above covers this file; the rest
// of the crate is MIT.

//! `Math.asin` exactly as V8 computes it (the platform's `asin` differs in
//! the last bit). Kept beside [`crate::fdlibm`] rather than in it, so the
//! port that needed it (SHAG's `ModelSprite`, through Babylon's
//! `toEulerAngles`) adds a file and changes none.

// fdlibm's constants are kept digit for digit, and its C casts as `as`.
#![allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

fn high(x: f64) -> i32 {
    (x.to_bits() >> 32) as i32
}

fn low(x: f64) -> u32 {
    x.to_bits() as u32
}

fn with_low(x: f64, lo: u32) -> f64 {
    f64::from_bits((x.to_bits() & 0xffff_ffff_0000_0000) | u64::from(lo))
}

/// `Math.asin` (e_asin.c).
#[must_use]
pub fn js_asin(x: f64) -> f64 {
    const ONE: f64 = 1.00000000000000000000e+00;
    const HUGE: f64 = 1.000e+300;
    const PIO2_HI: f64 = 1.57079632679489655800e+00; // 0x3FF921FB, 0x54442D18
    const PIO2_LO: f64 = 6.12323399573676603587e-17; // 0x3C91A626, 0x33145C07
    const PIO4_HI: f64 = 7.85398163397448278999e-01; // 0x3FE921FB, 0x54442D18
    const PS0: f64 = 1.66666666666666657415e-01; // 0x3FC55555, 0x55555555
    const PS1: f64 = -3.25565818622400915405e-01; // 0xBFD4D612, 0x03EB6F7D
    const PS2: f64 = 2.01212532134862925881e-01; // 0x3FC9C155, 0x0E884455
    const PS3: f64 = -4.00555345006794114027e-02; // 0xBFA48228, 0xB5688F3B
    const PS4: f64 = 7.91534994289814532176e-04; // 0x3F49EFE0, 0x7501B288
    const PS5: f64 = 3.47933107596021167570e-05; // 0x3F023DE1, 0x0DFDF709
    const QS1: f64 = -2.40339491173441421878e+00; // 0xC0033A27, 0x1C8A2D4B
    const QS2: f64 = 2.02094576023350569471e+00; // 0x40002AE5, 0x9C598AC8
    const QS3: f64 = -6.88283971605453293030e-01; // 0xBFE6066C, 0x1B8D0159
    const QS4: f64 = 7.70381505559019352791e-02; // 0x3FB3B8C5, 0xB12E9282
    let rational = |t: f64| {
        let p = t * (PS0 + t * (PS1 + t * (PS2 + t * (PS3 + t * (PS4 + t * PS5)))));
        let q = ONE + t * (QS1 + t * (QS2 + t * (QS3 + t * QS4)));
        (p, q)
    };
    let hx = high(x);
    let ix = hx & 0x7fff_ffff;
    if ix >= 0x3ff0_0000 {
        // |x| >= 1
        if ((ix - 0x3ff0_0000) as u32 | low(x)) == 0 {
            // asin(1) = +-pi/2 with inexact
            return x * PIO2_HI + x * PIO2_LO;
        }
        return f64::NAN; // asin(|x| > 1) is NaN
    } else if ix < 0x3fe0_0000 {
        // |x| < 0.5
        let mut t = 0.0;
        if ix < 0x3e40_0000 {
            // |x| < 2**-27
            if HUGE + x > ONE {
                return x; // x with inexact if x != 0
            }
        } else {
            t = x * x;
        }
        let (p, q) = rational(t);
        let w = p / q;
        return x + x * w;
    }
    // 1 > |x| >= 0.5
    let w = ONE - x.abs();
    let t = w * 0.5;
    let (p, q) = rational(t);
    let s = t.sqrt();
    let t = if ix >= 0x3fef_3333 {
        // |x| > 0.975
        let w = p / q;
        PIO2_HI - (2.0 * (s + s * w) - PIO2_LO)
    } else {
        let w = with_low(s, 0);
        let c = (t - w * w) / (s + w);
        let r = p / q;
        let p = 2.0 * s * r - (PIO2_LO - 2.0 * c);
        let q = PIO4_HI - 2.0 * w;
        PIO4_HI - (p - q)
    };
    if hx > 0 { t } else { -t }
}

#[cfg(test)]
mod tests {
    use super::js_asin;

    #[test]
    fn asin_of_the_easy_values() {
        assert_eq!(js_asin(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(js_asin(-0.0).to_bits(), (-0.0f64).to_bits());
        assert!((js_asin(1.0) - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        assert!((js_asin(0.5) - std::f64::consts::FRAC_PI_6).abs() < 1e-15);
        assert!(js_asin(1.5).is_nan());
        assert!(js_asin(f64::NAN).is_nan());
    }
}
