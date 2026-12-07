//! SHAG `src/engine/audio/music/Dsp.ts`, the part `MusicDirector.ts`
//! uses: `makeRand`, `hashText` and `pick` (unweighted). The sample
//! generators are the browser composer's and are not ported.

use crate::shared::js::to_uint32;
use crate::shared::spread_utils::mulberry32;

/// `makeRand(seed)`: Mulberry32 from the seed's `>>> 0`.
pub fn make_rand(seed: f64) -> impl FnMut() -> f64 {
    mulberry32(to_uint32(seed))
}

/// `hashText`: FNV-1a over the UTF-16 code units, for seeds named by a word.
#[must_use]
pub fn hash_text(text: &str) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for unit in text.encode_utf16() {
        h ^= u32::from(unit);
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// `pick(r, items)`: one of the items (`None` where JavaScript reads
/// `undefined` from an empty list).
pub fn pick<'a, T>(r: &mut dyn FnMut() -> f64, items: &'a [T]) -> Option<&'a T> {
    let n = items.len() as f64;
    let i = (r() * n).floor() % n;
    if i.is_nan() { None } else { items.get(i as usize) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_and_pick_match_the_typescript() {
        // hashText("") is the FNV offset basis.
        assert_eq!(hash_text(""), 2_166_136_261);
        let mut r = || 0.999_999;
        assert_eq!(pick(&mut r, &[1, 2, 3]), Some(&3));
        assert_eq!(pick::<u8>(&mut r, &[]), None);
    }
}
