//! SHAG `src/engine/ui/FogOfWar.ts`: fog of war for a map screen, a coarse
//! grid of cells over a map sheet, each either unseen or seen. Revealing is
//! permanent (it is what the player has explored), so the grid only ever
//! fills in, and it packs into a short string for a save.
//!
//! What changed: `deserialize` returns false for a string whose base64 the
//! browser's `atob` would throw on, where SHAG throws.

use shagger_shared::js::js_string_to_number;

/// `FogOfWar`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FogOfWar {
    pub cols: usize,
    pub rows: usize,
    pub cells: Vec<u8>,
    /// Bumped on every change, so a view can tell when to redraw.
    pub revision: u64,
}

impl FogOfWar {
    /// `cols` x `rows` cells over the sheet.
    #[must_use]
    pub fn new(cols: usize, rows: usize) -> Self {
        Self {
            cols,
            rows,
            cells: vec![0; cols * rows],
            revision: 0,
        }
    }

    /// Is cell (`c`, `r`) seen? Cells off the grid (or not whole) count as unseen.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn seen(&self, c: f64, r: f64) -> bool {
        if c < 0.0 || r < 0.0 || c >= self.cols as f64 || r >= self.rows as f64 {
            return false;
        }
        // A fractional or NaN index reads `undefined` in JavaScript, which is not 0.
        if c.fract() != 0.0 || r.fract() != 0.0 {
            return true;
        }
        self.cells[r as usize * self.cols + c as usize] != 0
    }

    /// Reveal every cell whose centre lies within `radius` cells of (`c`,
    /// `r`) (fractional). Returns how many were new.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn reveal(&mut self, c: f64, r: f64, radius: f64) -> usize {
        let mut added = 0;
        let r2 = radius * radius;
        let cols = self.cols as f64;
        let rows = self.rows as f64;
        let mut y = (r - radius).floor().max(0.0);
        while y <= (rows - 1.0).min((r + radius).ceil()) {
            let mut x = (c - radius).floor().max(0.0);
            while x <= (cols - 1.0).min((c + radius).ceil()) {
                let dx = x + 0.5 - c;
                let dy = y + 0.5 - r;
                if dx * dx + dy * dy <= r2 {
                    let o = (y * cols + x) as usize;
                    if self.cells[o] == 0 {
                        self.cells[o] = 1;
                        added += 1;
                    }
                }
                x += 1.0;
            }
            y += 1.0;
        }
        if added > 0 {
            self.revision += 1;
        }
        added
    }

    /// `revealRect`: reveal a rectangle of cells, [`c0`, `c1`) x [`r0`, `r1`).
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn reveal_rect(&mut self, c0: f64, r0: f64, c1: f64, r1: f64) -> usize {
        let mut added = 0;
        let cols = self.cols as f64;
        let rows = self.rows as f64;
        let mut y = r0.floor().max(0.0);
        while y < rows.min(r1.ceil()) {
            let mut x = c0.floor().max(0.0);
            while x < cols.min(c1.ceil()) {
                let o = (y * cols + x) as usize;
                if self.cells[o] == 0 {
                    self.cells[o] = 1;
                    added += 1;
                }
                x += 1.0;
            }
            y += 1.0;
        }
        if added > 0 {
            self.revision += 1;
        }
        added
    }

    /// `revealAll`.
    pub fn reveal_all(&mut self) {
        self.cells.fill(1);
        self.revision += 1;
    }

    pub fn clear(&mut self) {
        self.cells.fill(0);
        self.revision += 1;
    }

    /// The grid as a string: its size, then one bit per cell in base64.
    #[must_use]
    pub fn serialize(&self) -> String {
        let mut bytes = vec![0u8; self.cells.len().div_ceil(8)];
        for (k, &cell) in self.cells.iter().enumerate() {
            if cell != 0 {
                bytes[k >> 3] |= 1 << (k & 7);
            }
        }
        format!("{}x{}:{}", self.cols, self.rows, btoa(&bytes))
    }

    /// Load a string from `serialize`; one for another grid size (or one
    /// that is not a grid) is ignored. Returns whether it loaded.
    #[allow(clippy::cast_precision_loss)]
    pub fn deserialize(&mut self, data: &str) -> bool {
        // /^(\d+)x(\d+):(.*)$/: `.` stops at line ends.
        let Some((size, rest)) = data.split_once(':') else {
            return false;
        };
        let Some((cols, rows)) = size.split_once('x') else {
            return false;
        };
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(cols) || !digits(rows) || rest.contains(['\n', '\r', '\u{2028}', '\u{2029}']) {
            return false;
        }
        if js_string_to_number(cols) != self.cols as f64 || js_string_to_number(rows) != self.rows as f64 {
            return false;
        }
        let Some(text) = atob(rest) else {
            return false;
        };
        for k in 0..self.cells.len() {
            self.cells[k] = text.get(k >> 3).map_or(0, |b| (b >> (k & 7)) & 1);
        }
        self.revision += 1;
        true
    }
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// `btoa` over bytes (each a Latin-1 character).
fn btoa(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(BASE64[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// `atob` (the HTML forgiving-base64 decode): ASCII whitespace is skipped,
/// padding is optional; `None` where the browser throws.
fn atob(text: &str) -> Option<Vec<u8>> {
    let mut s: Vec<u8> = text
        .bytes()
        .filter(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\x0c' | b'\r'))
        .collect();
    if !text.is_ascii() {
        return None;
    }
    if s.len().is_multiple_of(4) {
        if s.ends_with(b"==") {
            s.truncate(s.len() - 2);
        } else if s.ends_with(b"=") {
            s.truncate(s.len() - 1);
        }
    }
    if s.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buffer = 0u32;
    let mut bits = 0;
    for b in s {
        let v = BASE64.iter().position(|&c| c == b)?;
        #[allow(clippy::cast_possible_truncation)]
        let v = v as u32;
        buffer = (buffer << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            #[allow(clippy::cast_possible_truncation)]
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trips() {
        for n in 0..10u8 {
            let bytes: Vec<u8> = (0..n).map(|i| i.wrapping_mul(97)).collect();
            assert_eq!(atob(&btoa(&bytes)).unwrap(), bytes);
        }
        assert_eq!(btoa(b"Man"), "TWFu");
        assert_eq!(btoa(b"Ma"), "TWE=");
        assert_eq!(atob("TWE"), Some(b"Ma".to_vec()));
        assert_eq!(atob("T"), None);
        assert_eq!(atob("T*=="), None);
    }
}
