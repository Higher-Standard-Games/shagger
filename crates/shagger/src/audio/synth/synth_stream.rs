//! Playing an [`AudioContext`](super::audio_context::AudioContext): the
//! game thread renders it a little ahead into a lock-free ring buffer, and
//! the mixer plays the ring as a stream (`Command::PlayStream`).
//!
//! SHAG's generated sounds each own a Web Audio context apart from
//! Babylon's (so neither `s_sfxvolume` nor the music volume touches them;
//! the game passes their loudness in). [`SynthOutput`] is that: a sound
//! card stream of its own, a second [`DeviceOutput`] whose mixer plays
//! only this ring. A game that wants them in the shared mixer instead
//! hands [`SynthStream::new`]'s consumer to `AudioV2Sfx::play_stream`,
//! which puts it on the music bus (the mixer has no bus for generated
//! streams).
//!
//! `currentTime` is the render position, ahead of what is heard by the
//! ring's fill, as a browser's is ahead by its output latency.

use crate::audio::device::DeviceOutput;
use crate::audio::mixer::{Command, RENDER_QUANTUM};

/// Frames rendered ahead by default: about 43 ms at 48 kHz.
pub const DEFAULT_AHEAD_FRAMES: usize = 2048;

/// The game thread's end of a generated stream.
pub struct SynthStream {
    producer: rtrb::Producer<f32>,
    capacity: usize,
    ahead: usize,
}

impl SynthStream {
    /// A stream that keeps `ahead_frames` rendered, and the consumer the
    /// mixer plays.
    #[must_use]
    pub fn new(ahead_frames: usize) -> (Self, rtrb::Consumer<f32>) {
        let ahead = ahead_frames.max(RENDER_QUANTUM);
        let capacity = (ahead + RENDER_QUANTUM) * 2;
        let (producer, consumer) = rtrb::RingBuffer::new(capacity);
        (
            Self {
                producer,
                capacity,
                ahead,
            },
            consumer,
        )
    }

    /// Frames rendered and not yet played.
    #[must_use]
    pub fn queued_frames(&self) -> usize {
        (self.capacity - self.producer.slots()) / 2
    }

    /// Renders quanta with `render` (interleaved stereo) until the ring
    /// holds the frames ahead it should; returns how many it rendered.
    pub fn pump(&mut self, mut render: impl FnMut(&mut [f32; RENDER_QUANTUM * 2])) -> usize {
        let mut rendered = 0;
        let mut quantum = [0.0f32; RENDER_QUANTUM * 2];
        while self.queued_frames() < self.ahead && self.producer.slots() >= quantum.len() {
            render(&mut quantum);
            if let Ok(mut chunk) = self.producer.write_chunk(quantum.len()) {
                let (a, b) = chunk.as_mut_slices();
                let n = a.len();
                a.copy_from_slice(&quantum[..n]);
                b.copy_from_slice(&quantum[n..]);
                chunk.commit_all();
            }
            rendered += 1;
        }
        rendered
    }
}

/// A generated stream on a sound card stream of its own (SHAG's own
/// `AudioContext`).
pub struct SynthOutput {
    device: DeviceOutput,
    stream: SynthStream,
}

impl SynthOutput {
    /// Opens the default output device, at `rate` when it plays it.
    ///
    /// # Errors
    /// No device, or none that would open.
    pub fn open(rate: Option<u32>, ahead_frames: usize) -> Result<Self, String> {
        let mut device = DeviceOutput::open(rate)?;
        let (stream, samples) = SynthStream::new(ahead_frames);
        device
            .send(Command::PlayStream {
                id: 1,
                samples,
                volume: 1.0,
            })
            .map_err(|_| "the device's queue is full".to_string())?;
        Ok(Self { device, stream })
    }

    /// The rate to make the context at.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.device.sample_rate()
    }

    /// Renders ahead (see [`SynthStream::pump`]); call every frame.
    pub fn pump(&mut self, render: impl FnMut(&mut [f32; RENDER_QUANTUM * 2])) -> usize {
        self.device.collect_garbage();
        self.stream.pump(render)
    }

    /// The device died; open another.
    #[must_use]
    pub fn lost(&self) -> bool {
        self.device.lost()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stream_stays_ahead_by_whole_quanta() {
        let (mut stream, mut consumer) = SynthStream::new(300);
        let mut n = 0.0f32;
        let rendered = stream.pump(|q| {
            q.fill(n);
            n += 1.0;
        });
        assert_eq!(rendered, 3);
        assert_eq!(stream.queued_frames(), 384);
        assert_eq!(stream.pump(|_| {}), 0);
        for _ in 0..RENDER_QUANTUM * 2 {
            assert_eq!(consumer.pop(), Ok(0.0));
        }
        assert_eq!(stream.pump(|q| q.fill(9.0)), 1);
        assert_eq!(consumer.pop(), Ok(1.0));
    }
}
