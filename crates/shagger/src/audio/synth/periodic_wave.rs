//! The oscillator's band-limited wave tables (W3C Web Audio API,
//! "Basic Waveform Phase" and "PeriodicWave"), built the way Chromium's
//! `PeriodicWave` builds them so a render sits next to a browser's:
//!
//! - the Fourier series of the specification for `sine`, `square`,
//!   `sawtooth` and `triangle` (sine terms only, positive slope at 0);
//! - a table of 2048 frames at sample rates up to 24 kHz, 4096 up to
//!   88.2 kHz, 16384 above;
//! - three tables per octave (`ranges`), each keeping only the partials
//!   below Nyquist for the pitches it serves, all scaled so the first
//!   table's peak is 1;
//! - an oscillator reads two neighbouring tables, linearly within each and
//!   across them by its pitch.
//!
//! Chromium reads the tables with a 3- or 5-point Lagrange interpolator
//! below about 3 Hz; this reads them linearly at every pitch (the
//! difference on a 4096-frame sine is under 1e-6).

use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

/// `OscillatorType` (no `custom`: SHAG's sounds use the built-in waves).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OscillatorType {
    #[default]
    Sine,
    Square,
    Sawtooth,
    Triangle,
}

impl OscillatorType {
    /// The Web Audio name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Sine => "sine",
            Self::Square => "square",
            Self::Sawtooth => "sawtooth",
            Self::Triangle => "triangle",
        }
    }

    /// The `n`th sine coefficient of the type's Fourier series.
    fn coefficient(self, n: usize) -> f64 {
        let pi_factor = 2.0 / (n as f64 * PI);
        match self {
            Self::Sine => {
                if n == 1 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Square => {
                if n & 1 == 1 {
                    2.0 * pi_factor
                } else {
                    0.0
                }
            }
            Self::Sawtooth => {
                if n & 1 == 1 {
                    pi_factor
                } else {
                    -pi_factor
                }
            }
            Self::Triangle => {
                if n & 1 == 1 {
                    let sign = if ((n - 1) >> 1) & 1 == 1 { -1.0 } else { 1.0 };
                    8.0 / (PI * PI) / (n * n) as f64 * sign
                } else {
                    0.0
                }
            }
        }
    }
}

const OCTAVE_BANDS: f32 = 3.0;
const CENTS_PER_RANGE: f32 = 1200.0 / OCTAVE_BANDS;

/// One waveform's tables at one sample rate.
#[derive(Debug)]
pub struct PeriodicWave {
    size: usize,
    /// Table size over the sample rate: phase per hertz per frame.
    rate_scale: f32,
    lowest_fundamental: f32,
    tables: Vec<Vec<f32>>,
}

/// The tables' size at a sample rate (`PeriodicWaveSize`).
#[must_use]
pub fn periodic_wave_size(sample_rate: f32) -> usize {
    if sample_rate <= 24_000.0 {
        2048
    } else if sample_rate <= 88_200.0 {
        4096
    } else {
        16384
    }
}

impl PeriodicWave {
    /// The built-in waveform's tables, made once per type and rate.
    #[must_use]
    pub fn basic(kind: OscillatorType, sample_rate: f32) -> Arc<Self> {
        type Cache = Mutex<Vec<(OscillatorType, u32, Arc<PeriodicWave>)>>;
        static CACHE: OnceLock<Cache> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = sample_rate.to_bits();
        if let Ok(list) = cache.lock()
            && let Some((_, _, wave)) = list.iter().find(|(k, r, _)| *k == kind && *r == key)
        {
            return wave.clone();
        }
        let wave = Arc::new(Self::build(kind, sample_rate));
        if let Ok(mut list) = cache.lock() {
            list.push((kind, key, wave.clone()));
        }
        wave
    }

    fn build(kind: OscillatorType, sample_rate: f32) -> Self {
        let size = periodic_wave_size(sample_rate);
        let half = size / 2;
        let ranges = (OCTAVE_BANDS * (size as f32).log2()).round() as usize;
        let max_partials = half as f32;
        let nyquist = sample_rate / 2.0;
        let coefficients: Vec<f64> = (0..half)
            .map(|n| if n == 0 { 0.0 } else { kind.coefficient(n) })
            .collect();
        let mut tables = Vec::with_capacity(ranges);
        let mut scale = 1.0f32;
        for range in 0..ranges {
            let cents = range as f32 * CENTS_PER_RANGE;
            let culling = 2f64.powf(f64::from(-cents / 1200.0)) as f32;
            let partials = (culling * max_partials) as usize;
            let keep = half.min(partials + 1);
            let table = inverse_sine_series(&coefficients[..keep], size);
            let mut table: Vec<f32> = table.iter().map(|&v| v as f32).collect();
            if range == 0 {
                let peak = table.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                if peak > 0.0 {
                    scale = 1.0 / peak;
                }
            }
            for v in &mut table {
                *v *= scale;
            }
            tables.push(table);
        }
        Self {
            size,
            rate_scale: size as f32 / sample_rate,
            lowest_fundamental: nyquist / max_partials,
            tables,
        }
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    #[must_use]
    pub fn rate_scale(&self) -> f32 {
        self.rate_scale
    }

    /// The two tables for a pitch and the weight of the one with fewer
    /// partials (`WaveDataForFundamentalFrequency`): (more, fewer, weight).
    #[must_use]
    pub fn tables_for(&self, frequency: f32) -> (&[f32], &[f32], f32) {
        let frequency = frequency.abs();
        let ratio = if frequency > 0.0 {
            frequency / self.lowest_fundamental
        } else {
            0.5
        };
        let cents_above_lowest = ratio.log2() * 1200.0;
        let pitch_range = (1.0 + cents_above_lowest / CENTS_PER_RANGE)
            .max(0.0)
            .min((self.tables.len() - 1) as f32);
        let higher = pitch_range as usize;
        let lower = if higher < self.tables.len() - 1 {
            higher + 1
        } else {
            higher
        };
        (&self.tables[higher], &self.tables[lower], pitch_range - higher as f32)
    }
}

/// `sum b[n] sin(2 pi n k / size)` for every k, through a complex FFT.
fn inverse_sine_series(b: &[f64], size: usize) -> Vec<f64> {
    let mut re = vec![0.0f64; size];
    let mut im = vec![0.0f64; size];
    for (n, &c) in b.iter().enumerate().skip(1) {
        // Z[n] = -i b/2 and Z[size - n] = +i b/2 make b sin.
        im[n] -= c / 2.0;
        im[size - n] += c / 2.0;
    }
    fft(&mut re, &mut im, true);
    re
}

/// In-place radix-2 FFT; `inverse` uses e^(+i...) without scaling.
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let step = sign * 2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (step * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_series_comes_out_of_the_fft() {
        let b = [0.0, 1.0, 0.0, 0.5];
        let t = inverse_sine_series(&b, 64);
        for (k, v) in t.iter().enumerate() {
            let x = 2.0 * PI * k as f64 / 64.0;
            assert!((v - (x.sin() + 0.5 * (3.0 * x).sin())).abs() < 1e-12);
        }
    }

    #[test]
    fn tables_are_normalised_and_band_limited() {
        let wave = PeriodicWave::basic(OscillatorType::Square, 48_000.0);
        assert_eq!(wave.size(), 4096);
        assert_eq!(wave.tables.len(), 36);
        let peak = wave.tables[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - 1.0).abs() < 1e-6);
        let sine = PeriodicWave::basic(OscillatorType::Sine, 22_050.0);
        assert_eq!(sine.size(), 2048);
        assert!((sine.tables[0][512] - 1.0).abs() < 1e-6);
    }
}
