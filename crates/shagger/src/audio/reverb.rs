//! A room's echo for the mixer: a feedback delay network of eight lines
//! with a Hadamard-like (Householder) mix and a low-pass in every loop, fed
//! by what each voice sends to it. SHAG has no counterpart; a mixer nobody
//! gives a [`Room`] does not run it.
//!
//! The delay lines are taken once, at construction, so the audio thread
//! never allocates, and stay as long as they are: another room only changes
//! how fast they fade, how dull they get and how loud they are, which can
//! ramp while sound rings on in them.

use std::f32::consts::TAU;

const LINES: usize = 8;
/// Delays in ms, prime-like to each other so their echoes do not line up.
const DELAYS_MS: [f32; LINES] = [23.3, 29.1, 33.7, 38.9, 43.3, 49.9, 56.3, 63.1];
/// Short all-passes in front, which blur a click into a wash.
const DIFFUSERS_MS: [[f32; 3]; 2] = [[4.7, 7.9, 12.7], [5.3, 8.3, 11.9]];
const DIFFUSION: f32 = 0.6;
/// Seconds a change of room takes, about.
const CHANGE_SECONDS: f32 = 0.25;
/// Under this the tail is silence, and the network may rest.
const SILENT: f32 = 1e-5;

/// What the room does to sound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Room {
    /// How loud the echo is, 0 for none.
    pub gain: f32,
    /// Seconds until the echo has faded by 60 dB.
    pub decay: f32,
    /// Hz over which the echo fades much sooner: low for carpets and
    /// curtains, high for tiles.
    pub brightness: f32,
}

impl Default for Room {
    fn default() -> Self {
        Self {
            gain: 0.0,
            decay: 0.5,
            brightness: 5000.0,
        }
    }
}

#[derive(Debug, Clone)]
struct Delay {
    samples: Vec<f32>,
    at: usize,
}

impl Delay {
    fn new(ms: f32, sample_rate: f32) -> Self {
        let length = ((ms * 0.001 * sample_rate) as usize).max(1);
        Self {
            samples: vec![0.0; length],
            at: 0,
        }
    }

    fn read(&self) -> f32 {
        self.samples[self.at]
    }

    fn write(&mut self, sample: f32) {
        self.samples[self.at] = sample;
        self.at += 1;
        if self.at == self.samples.len() {
            self.at = 0;
        }
    }

    fn diffuse(&mut self, input: f32) -> f32 {
        let delayed = self.read();
        let fed = input - DIFFUSION * delayed;
        self.write(fed);
        delayed + DIFFUSION * fed
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Reverb {
    sample_rate: f32,
    room: Room,
    gain: f32,
    damping: f32,
    lines: [Delay; LINES],
    feedback: [f32; LINES],
    dulled: [f32; LINES],
    diffusers: [[Delay; 3]; 2],
    /// Whether anything still rings.
    ringing: bool,
}

impl Reverb {
    pub(crate) fn new(sample_rate: u32) -> Self {
        let sample_rate = sample_rate as f32;
        let mut reverb = Self {
            sample_rate,
            room: Room::default(),
            gain: 0.0,
            damping: 0.0,
            lines: DELAYS_MS.map(|ms| Delay::new(ms, sample_rate)),
            feedback: [0.0; LINES],
            dulled: [0.0; LINES],
            diffusers: DIFFUSERS_MS.map(|side| side.map(|ms| Delay::new(ms, sample_rate))),
            ringing: false,
        };
        reverb.approach(1.0);
        reverb
    }

    pub(crate) fn set_room(&mut self, room: Room) {
        self.room = room;
    }

    /// Whether sends have to be mixed at all.
    pub(crate) fn is_on(&self) -> bool {
        self.room.gain > 0.0 || self.gain > 0.0
    }

    /// Moves by `share` from the room as it sounds to the one asked for.
    fn approach(&mut self, share: f32) {
        let Room {
            gain,
            decay,
            brightness,
        } = self.room;
        self.gain += (gain.max(0.0) - self.gain) * share;
        if gain <= 0.0 && self.gain < SILENT {
            self.gain = 0.0;
        }
        let damping = 1.0 - (-TAU * brightness.max(20.0) / self.sample_rate).exp();
        self.damping += (damping - self.damping) * share;
        for (feedback, line) in self.feedback.iter_mut().zip(&self.lines) {
            let trips = decay.max(0.05) * self.sample_rate / line.samples.len() as f32;
            let wanted = 10f32.powf(-3.0 / trips);
            *feedback += (wanted - *feedback) * share;
        }
    }

    /// Adds the echo of `send` (interleaved stereo) to `out`.
    pub(crate) fn render(&mut self, send: &[f32], out: &mut [f32]) {
        let frames = out.len() / 2;
        let before = self.gain;
        self.approach(1.0 - (-(frames as f32) / (CHANGE_SECONDS * self.sample_rate)).exp());
        let fed = send.iter().any(|s| s.abs() > SILENT);
        if !fed && !self.ringing {
            return;
        }
        let step = (self.gain - before) / frames.max(1) as f32;
        let mut gain = before;
        let mut loudest = 0.0f32;
        for (send, out) in send.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<2>().0) {
            gain += step;
            let mut input = *send;
            for (sample, side) in input.iter_mut().zip(&mut self.diffusers) {
                for diffuser in side {
                    *sample = diffuser.diffuse(*sample);
                }
            }
            let mut taps = [0.0; LINES];
            for (i, tap) in taps.iter_mut().enumerate() {
                self.dulled[i] += (self.lines[i].read() - self.dulled[i]) * self.damping;
                *tap = self.dulled[i] * self.feedback[i];
            }
            // Householder: every line hears all the others, and no energy
            // comes or goes.
            let shared = taps.iter().sum::<f32>() * (2.0 / LINES as f32);
            for (i, line) in self.lines.iter_mut().enumerate() {
                line.write(input[i % 2] * 0.5 + taps[i] - shared);
            }
            let left = taps[0] - taps[2] + taps[4] - taps[6];
            let right = taps[1] - taps[3] + taps[5] - taps[7];
            loudest = loudest.max(left.abs()).max(right.abs());
            out[0] += left * gain;
            out[1] += right * gain;
        }
        // A quantum is shorter than the longest line: look at what is in
        // them before the network rests.
        self.ringing = fed
            || loudest > SILENT
            || self
                .lines
                .iter()
                .any(|line| line.samples.iter().step_by(7).any(|s| s.abs() > SILENT));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48000;

    /// The echo of one click, in quanta of 128 frames.
    fn click(room: Room, seconds: f32) -> Vec<f32> {
        let mut reverb = Reverb::new(RATE);
        reverb.set_room(room);
        reverb.approach(1.0);
        let mut heard = Vec::new();
        for quantum in 0..(seconds * RATE as f32) as usize / 128 {
            let mut send = [0.0; 256];
            if quantum == 0 {
                send[0] = 1.0;
                send[1] = 1.0;
            }
            let mut out = [0.0; 256];
            reverb.render(&send, &mut out);
            heard.extend(out);
        }
        heard
    }

    fn energy(heard: &[f32], from: f32, to: f32) -> f32 {
        let at = |seconds: f32| (seconds * RATE as f32) as usize * 2;
        heard[at(from)..at(to)].iter().map(|s| s * s).sum()
    }

    #[test]
    fn it_fades_by_sixty_decibels_in_its_decay_time() {
        for decay in [0.4, 1.2, 2.5] {
            let room = Room {
                gain: 1.0,
                decay,
                brightness: 20000.0,
            };
            let heard = click(room, decay + 0.2);
            let early = energy(&heard, 0.1, 0.2);
            let late = energy(&heard, decay * 0.5 + 0.1, decay * 0.5 + 0.2);
            let fallen = 10.0 * (early / late).log10();
            assert!((20.0..42.0).contains(&fallen), "{decay}: {fallen} dB in half of it");
            assert!(heard.iter().all(|s| s.abs() < 1.0));
        }
    }

    #[test]
    fn a_dull_room_fades_sooner() {
        let room = |brightness| Room {
            gain: 1.0,
            decay: 1.0,
            brightness,
        };
        let bright = energy(&click(room(12000.0), 0.6), 0.4, 0.5);
        let dull = energy(&click(room(1500.0), 0.6), 0.4, 0.5);
        assert!(dull < bright * 0.5, "{dull} {bright}");
    }

    #[test]
    fn it_rests_once_it_is_silent() {
        let mut reverb = Reverb::new(RATE);
        reverb.set_room(Room {
            gain: 1.0,
            decay: 0.3,
            brightness: 4000.0,
        });
        let mut out = [0.0; 256];
        reverb.render(&[0.5; 256], &mut out);
        assert!(reverb.ringing);
        for _ in 0..RATE * 2 / 128 {
            reverb.render(&[0.0; 256], &mut out);
        }
        assert!(!reverb.ringing);
    }
}
