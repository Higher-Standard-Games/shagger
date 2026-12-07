//! SHAG `src/engine/ui/PixelFont.ts`: a 5 x 7 capital pixel font (A to Z,
//! 0 to 9, space and `. , : ; ? ! ' " - / < > ( ) _ = + % # *`) for
//! pixel-art menus and title screens drawn on a canvas or an RGBA buffer.
//! Each glyph is seven rows of five bits; letters are 6 px apart at scale 1.
//! Pure: no GPU, no canvas.

/// Each glyph's seven rows of five bits, `1` lit, rows split by spaces
/// (SHAG's `PIXEL_GLYPHS`, in its order).
pub const PIXEL_GLYPHS: &[(char, &str)] = &[
    ('0', "01110 10001 10011 10101 11001 10001 01110"),
    ('1', "00100 01100 00100 00100 00100 00100 01110"),
    ('2', "01110 10001 00001 00010 00100 01000 11111"),
    ('3', "11110 00001 00001 01110 00001 00001 11110"),
    ('4', "00010 00110 01010 10010 11111 00010 00010"),
    ('5', "11111 10000 11110 00001 00001 10001 01110"),
    ('6', "00110 01000 10000 11110 10001 10001 01110"),
    ('7', "11111 00001 00010 00100 01000 01000 01000"),
    ('8', "01110 10001 10001 01110 10001 10001 01110"),
    ('9', "01110 10001 10001 01111 00001 00010 01100"),
    ('A', "01110 10001 10001 11111 10001 10001 10001"),
    ('B', "11110 10001 10001 11110 10001 10001 11110"),
    ('C', "01110 10001 10000 10000 10000 10001 01110"),
    ('D', "11110 10001 10001 10001 10001 10001 11110"),
    ('E', "11111 10000 10000 11110 10000 10000 11111"),
    ('F', "11111 10000 10000 11110 10000 10000 10000"),
    ('G', "01110 10001 10000 10111 10001 10001 01111"),
    ('H', "10001 10001 10001 11111 10001 10001 10001"),
    ('I', "01110 00100 00100 00100 00100 00100 01110"),
    ('J', "00111 00010 00010 00010 00010 10010 01100"),
    ('K', "10001 10010 10100 11000 10100 10010 10001"),
    ('L', "10000 10000 10000 10000 10000 10000 11111"),
    ('M', "10001 11011 10101 10101 10001 10001 10001"),
    ('N', "10001 11001 10101 10011 10001 10001 10001"),
    ('O', "01110 10001 10001 10001 10001 10001 01110"),
    ('P', "11110 10001 10001 11110 10000 10000 10000"),
    ('Q', "01110 10001 10001 10001 10101 10010 01101"),
    ('R', "11110 10001 10001 11110 10100 10010 10001"),
    ('S', "01111 10000 10000 01110 00001 00001 11110"),
    ('T', "11111 00100 00100 00100 00100 00100 00100"),
    ('U', "10001 10001 10001 10001 10001 10001 01110"),
    ('V', "10001 10001 10001 10001 10001 01010 00100"),
    ('W', "10001 10001 10001 10101 10101 10101 01010"),
    ('X', "10001 10001 01010 00100 01010 10001 10001"),
    ('Y', "10001 10001 01010 00100 00100 00100 00100"),
    ('Z', "11111 00001 00010 00100 01000 10000 11111"),
    (':', "00000 01100 01100 00000 01100 01100 00000"),
    ('-', "00000 00000 00000 11111 00000 00000 00000"),
    (' ', "00000 00000 00000 00000 00000 00000 00000"),
    ('.', "00000 00000 00000 00000 00000 01100 01100"),
    (',', "00000 00000 00000 00000 01100 00100 01000"),
    ('?', "01110 10001 00001 00110 00100 00000 00100"),
    ('!', "00100 00100 00100 00100 00100 00000 00100"),
    ('\'', "00100 00100 01000 00000 00000 00000 00000"),
    ('/', "00001 00010 00010 00100 01000 01000 10000"),
    ('>', "01000 00100 00010 00001 00010 00100 01000"),
    ('<', "00010 00100 01000 10000 01000 00100 00010"),
    ('(', "00010 00100 01000 01000 01000 00100 00010"),
    (')', "01000 00100 00010 00010 00010 00100 01000"),
    ('_', "00000 00000 00000 00000 00000 00000 11111"),
    ('=', "00000 00000 11111 00000 11111 00000 00000"),
    ('+', "00000 00100 00100 11111 00100 00100 00000"),
    ('%', "11001 11010 00010 00100 01000 01011 10011"),
    ('#', "01010 01010 11111 01010 11111 01010 01010"),
    ('*', "00000 10101 01110 11111 01110 10101 00000"),
    ('"', "01010 01010 00000 00000 00000 00000 00000"),
    (';', "00000 01100 01100 00000 01100 00100 01000"),
];

/// The rows of `ch`'s glyph, or `None` when the font has none.
#[must_use]
pub fn pixel_glyph(ch: char) -> Option<&'static str> {
    PIXEL_GLYPHS.iter().find(|(c, _)| *c == ch).map(|(_, rows)| *rows)
}

/// `pixelTextWidth`: width in pixels of `text` at `scale` (no trailing
/// gap). The length is JavaScript's, in UTF-16 code units.
#[must_use]
pub fn pixel_text_width(text: &str, scale: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let length = text.encode_utf16().count() as f64;
    (length * 6.0 - 1.0).max(0.0) * scale
}

/// `plotPixelText`: calls `plot(x, y)` for every lit pixel of `text` at
/// `scale`, top-left at (`x`, `y`). Unknown characters draw as spaces.
pub fn plot_pixel_text(text: &str, x: f64, y: f64, mut plot: impl FnMut(f64, f64), scale: f64) {
    let mut cx = x;
    let space = pixel_glyph(' ').unwrap_or_default();
    for ch in text.to_uppercase().chars() {
        let rows = pixel_glyph(ch).unwrap_or(space);
        for (j, row) in rows.split(' ').enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let j = j as f64;
            for (i, bit) in row.bytes().take(5).enumerate() {
                if bit != b'1' {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let i = i as f64;
                let mut sy = 0.0;
                while sy < scale {
                    let mut sx = 0.0;
                    while sx < scale {
                        plot(cx + i * scale + sx, y + j * scale + sy);
                        sx += 1.0;
                    }
                    sy += 1.0;
                }
            }
        }
        cx += 6.0 * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_glyph_is_seven_rows_of_five() {
        assert_eq!(PIXEL_GLYPHS.len(), 57);
        for (ch, rows) in PIXEL_GLYPHS {
            let rows: Vec<&str> = rows.split(' ').collect();
            assert_eq!(rows.len(), 7, "{ch}");
            assert!(rows.iter().all(|r| r.len() == 5), "{ch}");
        }
        assert_eq!(pixel_text_width("", 1.0), 0.0);
        assert_eq!(pixel_text_width("AB", 2.0), 22.0);
    }
}
