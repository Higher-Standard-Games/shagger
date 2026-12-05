//! SHAG `src/engine/core/Random.ts`.
//!
//! Small deterministic random helpers shared by the game, its tools and the
//! engine candidates: the same seed or place always gives the same number, so
//! generated media, maps and crowds come out the same on every run, and the
//! same as SHAG's in the browser.

use crate::js::{js_round, js_sin, to_int32};

/// `seededRandom(seed)`: Mulberry32, a seeded generator of numbers in [0, 1).
/// The seed is read as JavaScript's `seed >>> 0` reads a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeededRandom {
    state: u32,
}

impl SeededRandom {
    #[must_use]
    pub fn new(seed: f64) -> Self {
        Self {
            state: crate::js::to_uint32(seed),
        }
    }

    /// The next number in [0, 1).
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = self.state;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

/// `seededRandom(seed)`.
#[must_use]
pub fn seeded_random(seed: f64) -> SeededRandom {
    SeededRandom::new(seed)
}

/// `hash01(x)`: the classic sine hash of one number, in [0, 1): cheap noise
/// for shaders' CPU twins and flicker.
#[must_use]
pub fn hash01(x: f64) -> f64 {
    let s = js_sin(x * 12.9898) * 43_758.545_3;
    s - s.floor()
}

/// `placeHash01(x, y)`: a number in [0, 1) fixed by a place on a grid
/// (coordinates are rounded first).
#[must_use]
pub fn place_hash01(x: f64, y: f64) -> f64 {
    let a = to_int32(js_round(x)).wrapping_mul(73_856_093);
    let b = to_int32(js_round(y)).wrapping_mul(19_349_663);
    f64::from((a ^ b).cast_unsigned()) / 4_294_967_296.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_sequence() {
        let mut a = seeded_random(42.0);
        let mut b = seeded_random(42.0);
        for _ in 0..100 {
            let x = a.next();
            assert_eq!(x.to_bits(), b.next().to_bits());
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn place_hash_rounds_first() {
        assert_eq!(place_hash01(3.4, -2.2), place_hash01(3.0, -2.0));
        assert!((0.0..1.0).contains(&place_hash01(1e12, -7.5)));
    }
}
