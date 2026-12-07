//! `Number.prototype.toFixed` as the specification (and V8) defines it:
//! the integer `n` for which `n / 10^digits - x` is nearest zero, the
//! larger `n` on a tie, worked on the double's exact decimal value. Rust's
//! `{:.N}` rounds a tie to even instead, and writes `-0` with its sign.
//! Kept in a file of its own, so the port that needed it (SHAG's
//! `ModelSprite` capture key) adds a file and changes none.

use crate::js::js_number_to_string;

/// `x.toFixed(digits)` for `digits` 0 to 100.
#[must_use]
pub fn js_to_fixed(x: f64, digits: usize) -> String {
    if x.is_nan() {
        return "NaN".to_owned();
    }
    if x.abs() >= 1e21 {
        return js_number_to_string(x);
    }
    let (sign, x) = if x < 0.0 { ("-", -x) } else { ("", x.abs()) };
    // The exact decimal value: a double below 1e21 has at most 1074
    // fraction digits.
    let exact = format!("{x:.1074}");
    let (int_part, frac_part) = exact.split_once('.').unwrap_or((&exact, ""));
    let mut digits_kept: Vec<u8> = int_part.bytes().chain(frac_part.bytes().take(digits)).collect();
    // Round half up on the first dropped digit (a tie goes to the larger n).
    if frac_part.as_bytes().get(digits).is_some_and(|&d| d >= b'5') {
        let mut i = digits_kept.len();
        loop {
            if i == 0 {
                digits_kept.insert(0, b'1');
                break;
            }
            i -= 1;
            if digits_kept[i] == b'9' {
                digits_kept[i] = b'0';
            } else {
                digits_kept[i] += 1;
                break;
            }
        }
    }
    let text = String::from_utf8(digits_kept).expect("ASCII digits");
    let split = text.len() - digits;
    if digits == 0 {
        format!("{sign}{text}")
    } else {
        format!("{sign}{}.{}", &text[..split], &text[split..])
    }
}

#[cfg(test)]
mod tests {
    use super::js_to_fixed;

    #[test]
    fn to_fixed_rounds_ties_up_and_keeps_signs() {
        assert_eq!(js_to_fixed(0.0625, 3), "0.063");
        assert_eq!(js_to_fixed(-0.0625, 3), "-0.063");
        assert_eq!(js_to_fixed(-0.0, 2), "0.00");
        assert_eq!(js_to_fixed(-1e-7, 3), "-0.000");
        assert_eq!(js_to_fixed(2.675, 2), "2.67");
        assert_eq!(js_to_fixed(9.999, 2), "10.00");
        assert_eq!(js_to_fixed(1.5, 0), "2");
        assert_eq!(js_to_fixed(f64::INFINITY, 2), "Infinity");
        assert_eq!(js_to_fixed(1e21, 2), "1e+21");
    }
}
