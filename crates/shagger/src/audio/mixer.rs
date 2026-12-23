//! The mixer behind `AudioV2Sfx` (RUST.md 22.7): what Babylon's AudioV2
//! graph and Web Audio do for SHAG's sounds, as one render function that
//! runs on the device's audio thread or offline.
//!
//! ```text
//! sfx bus ─┬─ effects ─┐
//!          ├─ players  ├─ voices: one-shot or loop, play volume,
//!          ├─ hits     │  optional fixed position (inverse distance,
//!          └─ announcer┘  equal-power pan), slot, instance group
//! music bus ──────────── voices
//! ```
//!
//! Every gain change ramps linearly over 10 ms (Babylon's
//! `parameterRampDuration`), and the spatial gains are worked out once per
//! 128-frame render quantum, as Web Audio does. After construction nothing
//! here allocates: voices live in a fixed-capacity list and sound data is
//! shared through `Arc`s that the caller's cache keeps alive.
//!
//! SHAG's sounds stop there. A game may also ask, voice by voice, for a
//! [`VoiceTone`] (a low-pass for what comes through a wall, a send to the
//! room's echo, a wider image), play streams from a place, and turn on the
//! room ([`Command::SetRoom`]) and the limiter; a voice with no tone is
//! mixed exactly as before.
//!
//! The voice rules of RUST.md 22.5: at most 48 spatial one-shots, cutting
//! the one closest to its end; a new sound in a slot cuts the last; a 2D
//! sound group keeps at most `max_instances`, stopping the oldest.

use std::sync::Arc;

use glam::DVec3;

use crate::audio::decode::SoundBuffer;
use crate::audio::reverb::{Reverb, Room};
use crate::audio::spatial::{Listener, REFERENCE_DISTANCE, equal_power_gains, inverse_distance_gain, pan_stereo};

/// Web Audio's render quantum.
pub const RENDER_QUANTUM: usize = 128;
/// Babylon's `parameterRampDuration`.
pub const PARAMETER_RAMP_SECONDS: f64 = 0.01;
/// `MAX_ACTIVE_SPATIAL_SOUNDS`.
pub const MAX_ACTIVE_SPATIAL_SOUNDS: usize = 48;
/// Voices at once, of every kind; past it the oldest is stolen.
pub const MAX_VOICES: usize = 256;

/// `SfxChannel`: the mix a sound belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SfxChannel {
    #[default]
    Effects,
    Players,
    Hits,
    Announcer,
}

impl SfxChannel {
    /// `SFX_CHANNELS`.
    pub const ALL: [Self; 4] = [Self::Effects, Self::Players, Self::Hits, Self::Announcer];

    fn index(self) -> usize {
        self as usize
    }
}

/// Where a voice goes: an sfx channel or the music bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Sfx(SfxChannel),
    Music,
}

const MUSIC_BUS: usize = 4;
/// How long a change of [`VoiceTone`] takes: a door that opens is heard to.
const TONE_SECONDS: f32 = 0.05;

fn bus(route: Route) -> usize {
    match route {
        Route::Sfx(channel) => channel.index(),
        Route::Music => MUSIC_BUS,
    }
}

/// A voice's handle.
pub type VoiceId = u64;

/// A sound placed in the world, fixed where it started.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spatial {
    pub position: DVec3,
    /// The attenuation class (`rolloffFactor`).
    pub rolloff: f64,
}

/// What lies between a voice and the ear, beyond distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceTone {
    /// Hz over which a wall or a shut door takes the sound away, 12 dB per
    /// octave; from [`VoiceTone::OPEN`] up nothing is.
    pub cutoff: f32,
    /// How much of it reaches the room's echo, before distance.
    pub send: f32,
    /// How wide a placed sound is, from 0, a point, to 1, all round.
    pub spread: f32,
}

impl VoiceTone {
    /// A cutoff that lets everything through.
    pub const OPEN: f32 = 20_000.0;
}

impl Default for VoiceTone {
    fn default() -> Self {
        Self {
            cutoff: Self::OPEN,
            send: 0.0,
            spread: 0.0,
        }
    }
}

/// A stream to start, with everything a sound can have.
#[derive(Debug)]
pub struct StreamPlay {
    pub id: VoiceId,
    /// Interleaved stereo at the mixer's rate.
    pub samples: rtrb::Consumer<f32>,
    pub route: Route,
    pub volume: f32,
    pub spatial: Option<Spatial>,
    pub tone: VoiceTone,
}

/// One sound to start.
#[derive(Debug, Clone)]
pub struct Play {
    pub id: VoiceId,
    pub buffer: Arc<SoundBuffer>,
    pub route: Route,
    pub volume: f32,
    pub looped: bool,
    /// The frame a loop repeats from (after an intro played once).
    pub loop_start: usize,
    pub spatial: Option<Spatial>,
    /// One sound at a time per slot.
    pub slot: Option<u64>,
    /// A 2D sound's group and its `maxInstances`.
    pub instances: Option<(u64, usize)>,
}

/// What the game thread asks of the mixer.
#[derive(Debug)]
pub enum Command {
    Play(Play),
    /// Music: interleaved stereo at the mixer's rate, pushed by a decoder
    /// thread, on the music bus until stopped. An empty queue plays
    /// silence.
    PlayStream {
        id: VoiceId,
        samples: rtrb::Consumer<f32>,
        volume: f32,
    },
    /// A sound that starts with its tone.
    PlayToned(Play, VoiceTone),
    /// A stream on any bus, placed or not: a voice line, or music from a
    /// loudspeaker.
    PlayStreamAt(StreamPlay),
    Stop(VoiceId),
    /// A music stream holds where it is, or carries on (`HTMLAudioElement`'s
    /// `pause` and `play`): a paused stream takes nothing from its queue.
    SetStreamPaused(VoiceId, bool),
    SetVoiceVolume(VoiceId, f32),
    /// A placed voice moves (`SfxLoop.setPosition`).
    SetVoicePosition(VoiceId, DVec3),
    /// Ramps a voice's or a stream's tone.
    SetVoiceTone(VoiceId, VoiceTone),
    SetListener(Listener),
    /// The room whose echo the voices' sends feed.
    SetRoom(Room),
    /// Turns the mix down where it would clip, instead of clipping.
    SetLimiter(bool),
    /// The sfx bus (`s_sfxvolume`, 0 when muted).
    SetSfxGain(f32),
    SetChannelGain(SfxChannel, f32),
    SetMusicGain(f32),
    StopAll,
}

/// A gain that ramps linearly to its target.
#[derive(Debug, Clone, Copy)]
struct Ramp {
    value: f32,
    target: f32,
    step: f32,
}

impl Ramp {
    fn new(value: f32) -> Self {
        Self {
            value,
            target: value,
            step: 0.0,
        }
    }

    fn set(&mut self, target: f32, ramp_frames: f32) {
        self.target = target;
        self.step = (target - self.value) / ramp_frames.max(1.0);
    }

    fn next(&mut self) -> f32 {
        if self.value != self.target {
            self.value += self.step;
            if (self.step > 0.0 && self.value > self.target) || (self.step < 0.0 && self.value < self.target) {
                self.value = self.target;
            }
        }
        self.value
    }
}

/// A [`VoiceTone`] at work: two one-pole low-passes in a row on each side.
#[derive(Debug, Clone, Copy)]
struct Tone {
    /// The poles' share of each new sample; 1 lets everything through.
    open: Ramp,
    send: Ramp,
    spread: Ramp,
    poles: [[f32; 2]; 2],
}

impl Tone {
    fn new(tone: VoiceTone, sample_rate: u32) -> Self {
        Self {
            open: Ramp::new(Self::share(tone.cutoff, sample_rate)),
            send: Ramp::new(tone.send.max(0.0)),
            spread: Ramp::new(tone.spread.clamp(0.0, 1.0)),
            poles: [[0.0; 2]; 2],
        }
    }

    fn share(cutoff: f32, sample_rate: u32) -> f32 {
        if cutoff >= VoiceTone::OPEN {
            return 1.0;
        }
        1.0 - (-std::f32::consts::TAU * cutoff.max(10.0) / sample_rate as f32).exp()
    }

    fn set(&mut self, tone: VoiceTone, sample_rate: u32, frames: f32) {
        self.open.set(Self::share(tone.cutoff, sample_rate), frames);
        self.send.set(tone.send.max(0.0), frames);
        self.spread.set(tone.spread.clamp(0.0, 1.0), frames);
    }

    /// Whether it does nothing and is not about to: the sample is left
    /// alone, bit for bit.
    fn is_plain(&self) -> bool {
        self.open.value == 1.0 && self.open.target == 1.0 && self.send.value == 0.0 && self.send.target == 0.0
    }

    /// The sample with its low-pass, and its share put into the room's echo.
    #[expect(clippy::too_many_arguments, reason = "the mixer's inner loop")]
    fn shape(
        &mut self,
        l: f32,
        r: f32,
        gain: f32,
        plain: bool,
        frame: usize,
        echoes: bool,
        sends: &mut [f32],
    ) -> (f32, f32) {
        if plain {
            return (l, r);
        }
        let (l, r) = self.filter(l, r);
        let send = self.send.next() * gain;
        if echoes {
            sends[frame * 2] += l * send;
            sends[frame * 2 + 1] += r * send;
        }
        (l, r)
    }

    /// The sample as it is heard from `place`.
    fn place(&mut self, place: Option<&Place>, l: f32, r: f32, mono: bool) -> (f32, f32) {
        let Some(place) = place else {
            return (l, r);
        };
        let heard = if mono { place.mono(l) } else { place.stereo(l, r) };
        let spread = self.spread.next();
        if spread == 0.0 {
            return heard;
        }
        place.widen(heard, (l, r), spread)
    }

    fn filter(&mut self, l: f32, r: f32) -> (f32, f32) {
        let open = self.open.next();
        let mut sides = [l, r];
        for (sample, poles) in sides.iter_mut().zip(&mut self.poles) {
            for pole in poles {
                *pole += (*sample - *pole) * open;
                *sample = *pole;
            }
        }
        (sides[0], sides[1])
    }
}

/// Where a placed voice is heard for a quantum: how loud by its distance,
/// and the share of each input side in each ear.
#[derive(Debug, Clone, Copy)]
struct Place {
    distance: f32,
    azimuth: f64,
    ears: (f64, f64),
}

impl Place {
    fn new(spatial: Spatial, listener: &Listener) -> Self {
        let distance = (spatial.position - listener.position).length();
        let azimuth = listener.azimuth(spatial.position);
        Self {
            distance: inverse_distance_gain(distance, REFERENCE_DISTANCE, spatial.rolloff) as f32,
            azimuth,
            ears: equal_power_gains(azimuth, false),
        }
    }

    fn mono(&self, s: f32) -> (f32, f32) {
        let (gl, gr) = self.ears;
        (s * gl as f32 * self.distance, s * gr as f32 * self.distance)
    }

    fn stereo(&self, l: f32, r: f32) -> (f32, f32) {
        let (l, r) = pan_stereo(self.azimuth, l, r);
        (l * self.distance, r * self.distance)
    }

    /// Towards the sound as it is, from no direction.
    fn widen(&self, (l, r): (f32, f32), plain: (f32, f32), spread: f32) -> (f32, f32) {
        let all_round = |s: f32| s * self.distance;
        (
            l + (all_round(plain.0) - l) * spread,
            r + (all_round(plain.1) - r) * spread,
        )
    }
}

/// Holds the mix under full scale: down at once, up again slowly.
#[derive(Debug, Clone, Copy)]
struct Limiter {
    on: bool,
    gain: f32,
}

impl Limiter {
    const CEILING: f32 = 0.95;
    const RELEASE_SECONDS: f32 = 0.25;

    fn run(&mut self, out: &mut [f32], sample_rate: u32) {
        let up = 1.0 / (Self::RELEASE_SECONDS * sample_rate as f32);
        for frame in out.as_chunks_mut::<2>().0 {
            self.gain += (1.0 - self.gain) * up;
            let peak = frame[0].abs().max(frame[1].abs());
            if peak * self.gain > Self::CEILING {
                self.gain = Self::CEILING / peak;
            }
            frame[0] *= self.gain;
            frame[1] *= self.gain;
        }
    }
}

#[derive(Debug, Clone)]
struct Voice {
    id: VoiceId,
    buffer: Arc<SoundBuffer>,
    cursor: usize,
    looped: bool,
    /// Where a loop repeats from, past its intro.
    loop_start: usize,
    gain: Ramp,
    bus: usize,
    spatial: Option<Spatial>,
    tone: Tone,
    slot: Option<u64>,
    instances: Option<u64>,
    started: u64,
    finished: bool,
}

impl Voice {
    fn remaining(&self) -> usize {
        self.buffer.frames().saturating_sub(self.cursor)
    }

    fn is_spatial_one_shot(&self) -> bool {
        self.spatial.is_some() && !self.looped
    }
}

/// Streams at once: music (a track and the one fading out) and the voices
/// of people who talk.
const MAX_STREAMS: usize = 16;
/// Stream queues waiting to be freed off the audio thread.
const RETIRED: usize = 32;

#[derive(Debug)]
struct StreamVoice {
    id: VoiceId,
    samples: rtrb::Consumer<f32>,
    gain: Ramp,
    bus: usize,
    spatial: Option<Spatial>,
    tone: Tone,
    paused: bool,
}

pub struct Mixer {
    sample_rate: u32,
    ramp_frames: f32,
    voices: Vec<Voice>,
    streams: Vec<StreamVoice>,
    retired: Vec<rtrb::Consumer<f32>>,
    /// sfx, then the four channels, then music.
    sfx: Ramp,
    buses: [Ramp; 5],
    /// Each bus's gain per frame of the quantum.
    bus_gains: [[f32; RENDER_QUANTUM]; 5],
    listener: Listener,
    reverb: Reverb,
    /// What the voices of a quantum send to the reverb.
    sends: [f32; RENDER_QUANTUM * 2],
    limiter: Limiter,
    started: u64,
}

impl Mixer {
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            ramp_frames: (PARAMETER_RAMP_SECONDS * f64::from(sample_rate)) as f32,
            voices: Vec::with_capacity(MAX_VOICES),
            streams: Vec::with_capacity(MAX_STREAMS),
            retired: Vec::with_capacity(RETIRED),
            sfx: Ramp::new(1.0),
            buses: [Ramp::new(1.0); 5],
            bus_gains: [[0.0; RENDER_QUANTUM]; 5],
            listener: Listener::default(),
            reverb: Reverb::new(sample_rate),
            sends: [0.0; RENDER_QUANTUM * 2],
            limiter: Limiter { on: false, gain: 1.0 },
            started: 0,
        }
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Voices playing, for tests and the debug overlay.
    #[must_use]
    pub fn voice_count(&self) -> usize {
        self.voices.len()
    }

    /// Spatial one-shots playing.
    #[must_use]
    pub fn spatial_count(&self) -> usize {
        self.voices.iter().filter(|v| v.is_spatial_one_shot()).count()
    }

    #[must_use]
    pub fn is_playing(&self, id: VoiceId) -> bool {
        self.voices.iter().any(|v| v.id == id) || self.streams.iter().any(|v| v.id == id)
    }

    /// Keeps a finished stream's queue for [`Self::take_retired`]: dropping
    /// it here would free its buffer on the audio thread.
    fn retire(&mut self, samples: rtrb::Consumer<f32>) {
        if self.retired.len() < RETIRED {
            self.retired.push(samples);
        }
    }

    /// A stream queue the mixer is done with, to drop off the audio thread.
    pub fn take_retired(&mut self) -> Option<rtrb::Consumer<f32>> {
        self.retired.pop()
    }

    pub fn apply(&mut self, command: Command) {
        match command {
            Command::Play(play) => self.play(play, VoiceTone::default()),
            Command::PlayToned(play, tone) => self.play(play, tone),
            Command::PlayStream { id, samples, volume } => self.play_stream(StreamPlay {
                id,
                samples,
                route: Route::Music,
                volume,
                spatial: None,
                tone: VoiceTone::default(),
            }),
            Command::PlayStreamAt(stream) => self.play_stream(stream),
            Command::Stop(id) => {
                self.voices.retain(|v| v.id != id);
                if let Some(at) = self.streams.iter().position(|v| v.id == id) {
                    let stream = self.streams.remove(at);
                    self.retire(stream.samples);
                }
            }
            Command::SetStreamPaused(id, paused) => {
                if let Some(v) = self.streams.iter_mut().find(|v| v.id == id) {
                    v.paused = paused;
                }
            }
            Command::SetVoiceVolume(id, volume) => {
                let frames = self.ramp_frames;
                if let Some(v) = self.voices.iter_mut().find(|v| v.id == id) {
                    v.gain.set(volume, frames);
                }
                if let Some(v) = self.streams.iter_mut().find(|v| v.id == id) {
                    v.gain.set(volume, frames);
                }
            }
            Command::SetVoicePosition(id, position) => {
                let voice = self.voices.iter_mut().find(|v| v.id == id);
                let stream = self.streams.iter_mut().find(|v| v.id == id);
                let spatial = voice.map(|v| &mut v.spatial).or(stream.map(|v| &mut v.spatial));
                if let Some(Some(spatial)) = spatial {
                    spatial.position = position;
                }
            }
            Command::SetVoiceTone(id, tone) => {
                let voice = self.voices.iter_mut().find(|v| v.id == id);
                let stream = self.streams.iter_mut().find(|v| v.id == id);
                if let Some(at) = voice.map(|v| &mut v.tone).or(stream.map(|v| &mut v.tone)) {
                    at.set(tone, self.sample_rate, TONE_SECONDS * self.sample_rate as f32);
                }
            }
            Command::SetRoom(room) => self.reverb.set_room(room),
            Command::SetLimiter(on) => self.limiter = Limiter { on, gain: 1.0 },
            Command::SetListener(listener) => self.listener = listener,
            Command::SetSfxGain(gain) => self.sfx.set(gain, self.ramp_frames),
            Command::SetChannelGain(channel, gain) => self.buses[channel.index()].set(gain, self.ramp_frames),
            Command::SetMusicGain(gain) => self.buses[MUSIC_BUS].set(gain, self.ramp_frames),
            // Music is not a sound effect: its streams keep playing.
            Command::StopAll => self.voices.clear(),
        }
    }

    fn play_stream(&mut self, stream: StreamPlay) {
        if self.streams.len() >= MAX_STREAMS {
            self.retire(stream.samples);
            return;
        }
        self.streams.push(StreamVoice {
            id: stream.id,
            samples: stream.samples,
            gain: Ramp::new(stream.volume.max(0.0)),
            bus: bus(stream.route),
            spatial: stream.spatial,
            tone: Tone::new(stream.tone, self.sample_rate),
            paused: false,
        });
    }

    fn play(&mut self, play: Play, tone: VoiceTone) {
        if play.buffer.frames() == 0 {
            return;
        }
        if let Some(slot) = play.slot {
            self.voices.retain(|v| v.slot != Some(slot));
        }
        if let Some((group, max)) = play.instances {
            // Babylon's maxInstances: the oldest started instance stops.
            while self.voices.iter().filter(|v| v.instances == Some(group)).count() >= max.max(1) {
                self.remove_oldest(|v| v.instances == Some(group));
            }
        }
        if self.voices.len() >= MAX_VOICES {
            self.remove_oldest(|_| true);
        }
        self.started += 1;
        let loop_start = play.loop_start.min(play.buffer.frames() - 1);
        self.voices.push(Voice {
            id: play.id,
            buffer: play.buffer,
            cursor: 0,
            looped: play.looped,
            loop_start,
            gain: Ramp::new(play.volume.max(0.0)),
            bus: bus(play.route),
            spatial: play.spatial,
            tone: Tone::new(tone, self.sample_rate),
            slot: play.slot,
            instances: play.instances.map(|(group, _)| group),
            started: self.started,
            finished: false,
        });
        // Over the cap, cut the sound nearest its end: a footstep's last
        // moment before an explosion's long tail.
        while self.spatial_count() > MAX_ACTIVE_SPATIAL_SOUNDS {
            let nearest = self
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_spatial_one_shot())
                .min_by_key(|(_, v)| v.remaining())
                .map(|(i, _)| i);
            match nearest {
                Some(i) => {
                    self.voices.remove(i);
                }
                None => break,
            }
        }
    }

    fn remove_oldest(&mut self, mut matches: impl FnMut(&Voice) -> bool) {
        let oldest = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| matches(v))
            .min_by_key(|(_, v)| v.started)
            .map(|(i, _)| i);
        if let Some(i) = oldest {
            self.voices.remove(i);
        }
    }

    /// Mixes the next `out.len() / 2` stereo frames into `out`
    /// (interleaved left, right), replacing what was there.
    pub fn render(&mut self, out: &mut [f32]) {
        for chunk in out.chunks_mut(RENDER_QUANTUM * 2) {
            self.render_quantum(chunk);
        }
        self.voices.retain(|v| !v.finished);
    }

    fn render_quantum(&mut self, out: &mut [f32]) {
        let frames = out.len() / 2;
        out.fill(0.0);
        for f in 0..frames {
            let sfx = self.sfx.next();
            for (bus, ramp) in self.buses.iter_mut().enumerate() {
                let gain = ramp.next();
                self.bus_gains[bus][f] = if bus == MUSIC_BUS { gain } else { gain * sfx };
            }
        }
        let echoes = self.reverb.is_on();
        if echoes {
            self.sends.fill(0.0);
        }
        let sends = &mut self.sends;
        let listener = self.listener;
        for voice in &mut self.voices {
            if voice.finished {
                continue;
            }
            let buffer = &voice.buffer;
            let channels = buffer.channels;
            let total = buffer.frames();
            // Web Audio's k-rate panner: once per quantum.
            let place = voice.spatial.map(|s| Place::new(s, &listener));
            let plain = voice.tone.is_plain();
            let gains = &self.bus_gains[voice.bus];
            for f in 0..frames {
                if voice.cursor >= total {
                    if voice.looped {
                        voice.cursor = voice.loop_start;
                    } else {
                        voice.finished = true;
                        break;
                    }
                }
                let gain = voice.gain.next() * gains[f];
                let at = voice.cursor * channels;
                let (l, r, mono) = if channels == 1 {
                    let s = buffer.samples[at];
                    (s, s, true)
                } else {
                    (buffer.samples[at], buffer.samples[at + 1], false)
                };
                let (l, r) = voice.tone.shape(l, r, gain, plain, f, echoes, sends);
                let (l, r) = voice.tone.place(place.as_ref(), l, r, mono);
                out[f * 2] += l * gain;
                out[f * 2 + 1] += r * gain;
                voice.cursor += 1;
            }
        }
        for stream in self.streams.iter_mut().filter(|s| !s.paused) {
            let place = stream.spatial.map(|s| Place::new(s, &listener));
            let plain = stream.tone.is_plain();
            let gains = &self.bus_gains[stream.bus];
            for f in 0..frames {
                let gain = stream.gain.next() * gains[f];
                if stream.samples.slots() < 2 {
                    continue;
                }
                let l = stream.samples.pop().unwrap_or(0.0);
                let r = stream.samples.pop().unwrap_or(0.0);
                let (l, r) = stream.tone.shape(l, r, gain, plain, f, echoes, sends);
                let (l, r) = stream.tone.place(place.as_ref(), l, r, false);
                out[f * 2] += l * gain;
                out[f * 2 + 1] += r * gain;
            }
        }
        if echoes {
            self.reverb.render(&self.sends[..frames * 2], out);
        }
        if self.limiter.on {
            self.limiter.run(out, self.sample_rate);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frames: usize, channels: usize) -> Arc<SoundBuffer> {
        Arc::new(SoundBuffer {
            channels,
            sample_rate: 48000,
            samples: vec![0.5; frames * channels],
        })
    }

    fn play(id: VoiceId, buffer: &Arc<SoundBuffer>) -> Play {
        Play {
            id,
            buffer: buffer.clone(),
            route: Route::Sfx(SfxChannel::Effects),
            volume: 1.0,
            looped: false,
            loop_start: 0,
            spatial: None,
            slot: None,
            instances: None,
        }
    }

    #[test]
    fn a_loop_repeats_from_past_its_intro_and_moves() {
        let buffer = Arc::new(SoundBuffer {
            channels: 1,
            sample_rate: 48000,
            samples: (0..8).map(|i| i as f32 / 8.0).collect(),
        });
        let mut mixer = Mixer::new(48000);
        mixer.apply(Command::Play(Play {
            looped: true,
            loop_start: 5,
            ..play(1, &buffer)
        }));
        let mut out = vec![0.0; 2 * 14];
        mixer.render(&mut out);
        let left: Vec<f32> = out.iter().step_by(2).copied().collect();
        let expect: Vec<f32> = [0, 1, 2, 3, 4, 5, 6, 7, 5, 6, 7, 5, 6, 7]
            .iter()
            .map(|&i| i as f32 / 8.0)
            .collect();
        for (a, b) in left.iter().zip(&expect) {
            assert!((a - b).abs() < 1e-3, "{left:?}");
        }
        mixer.apply(Command::SetVoicePosition(1, DVec3::ONE));
    }

    #[test]
    fn a_2d_mono_sound_plays_in_both_ears_and_ends() {
        let mut mixer = Mixer::new(48000);
        mixer.apply(Command::Play(Play {
            volume: 0.5,
            ..play(1, &tone(200, 1))
        }));
        let mut out = vec![0.0; 2 * 256];
        mixer.render(&mut out);
        assert_eq!(out[0], 0.25);
        assert_eq!(out[1], 0.25);
        assert_eq!(out[2 * 199 + 1], 0.25);
        assert_eq!(out[2 * 200], 0.0);
        assert_eq!(mixer.voice_count(), 0);
    }

    #[test]
    fn a_spatial_sound_fades_and_pans() {
        let mut mixer = Mixer::new(48000);
        mixer.apply(Command::SetListener(Listener::from_camera(
            DVec3::ZERO,
            DVec3::Z,
            DVec3::Y,
        )));
        mixer.apply(Command::Play(Play {
            spatial: Some(Spatial {
                position: DVec3::new(250.0, 0.0, 0.0),
                rolloff: 1.0,
            }),
            ..play(1, &tone(100, 1))
        }));
        let mut out = vec![0.0; 2 * 64];
        mixer.render(&mut out);
        // Half volume at 250 for Normal, all of it on the right.
        assert!(out[0].abs() < 1e-6, "{}", out[0]);
        assert!((out[1] - 0.25).abs() < 1e-6, "{}", out[1]);
    }

    #[test]
    fn gain_changes_ramp_over_ten_ms() {
        let mut mixer = Mixer::new(48000);
        mixer.apply(Command::Play(Play {
            looped: true,
            loop_start: 0,
            ..play(1, &tone(10, 1))
        }));
        mixer.apply(Command::SetSfxGain(0.0));
        let mut out = vec![0.0; 2 * 960];
        mixer.render(&mut out);
        assert!(out[2 * 240] > 0.2 && out[2 * 240] < 0.3, "{}", out[2 * 240]);
        assert_eq!(out[2 * 480], 0.0);
        assert_eq!(mixer.voice_count(), 1);
    }

    #[test]
    fn a_stream_plays_what_it_is_given() {
        let mut mixer = Mixer::new(48000);
        let (mut producer, consumer) = rtrb::RingBuffer::new(16);
        for s in [0.5, -0.5, 0.25, -0.25] {
            producer.push(s).unwrap();
        }
        mixer.apply(Command::PlayStream {
            id: 9,
            samples: consumer,
            volume: 1.0,
        });
        mixer.apply(Command::SetMusicGain(0.5));
        let mut out = vec![0.0; 8];
        mixer.render(&mut out);
        // The music ramp has barely started: still close to full.
        assert!((out[0] - 0.5).abs() < 0.01 && (out[1] + 0.5).abs() < 0.01);
        assert_eq!(out[4..], [0.0; 4]);
        assert!(mixer.is_playing(9));
        mixer.apply(Command::Stop(9));
        assert!(!mixer.is_playing(9));
        // Its queue waits to be freed off the audio thread; the producer
        // still sees it until then.
        assert!(!producer.is_abandoned());
        drop(mixer.take_retired().unwrap());
        assert!(producer.is_abandoned());
    }

    #[test]
    fn a_paused_stream_holds_its_place() {
        let mut mixer = Mixer::new(48000);
        let (mut producer, consumer) = rtrb::RingBuffer::new(16);
        for s in [0.5, -0.5, 0.25, -0.25] {
            producer.push(s).unwrap();
        }
        mixer.apply(Command::PlayStream {
            id: 3,
            samples: consumer,
            volume: 1.0,
        });
        mixer.apply(Command::SetStreamPaused(3, true));
        let mut out = vec![0.0; 2];
        mixer.render(&mut out);
        assert_eq!(out, [0.0; 2]);
        assert_eq!(producer.slots(), 12);
        mixer.apply(Command::SetStreamPaused(3, false));
        mixer.render(&mut out);
        assert!((out[0] - 0.5).abs() < 0.01);
        assert_eq!(producer.slots(), 14);
    }

    #[test]
    fn the_voice_rules_hold() {
        let mut mixer = Mixer::new(48000);
        let short = tone(100, 1);
        let long = tone(10_000, 1);
        let spatial = Some(Spatial {
            position: DVec3::X,
            rolloff: 1.0,
        });
        // 48 long sounds and one short: the 50th cuts the short one.
        for id in 0..48 {
            mixer.apply(Command::Play(Play {
                spatial,
                ..play(id, &long)
            }));
        }
        mixer.apply(Command::Play(Play {
            spatial,
            ..play(100, &short)
        }));
        assert!(!mixer.is_playing(100));
        assert_eq!(mixer.spatial_count(), 48);
        // A slot keeps one.
        mixer.apply(Command::StopAll);
        for id in 0..3 {
            mixer.apply(Command::Play(Play {
                slot: Some(7),
                ..play(id, &long)
            }));
        }
        assert_eq!(mixer.voice_count(), 1);
        assert!(mixer.is_playing(2));
        // Two instances at most: the oldest stops.
        mixer.apply(Command::StopAll);
        for id in 0..3 {
            mixer.apply(Command::Play(Play {
                instances: Some((9, 2)),
                ..play(id, &long)
            }));
        }
        assert!(!mixer.is_playing(0) && mixer.is_playing(1) && mixer.is_playing(2));
    }

    fn power(out: &[f32]) -> f32 {
        out.iter().map(|s| s * s).sum::<f32>() / out.len() as f32
    }

    fn whine(hz: f32) -> Arc<SoundBuffer> {
        Arc::new(SoundBuffer {
            channels: 1,
            sample_rate: 48000,
            samples: (0..48000)
                .map(|i| (std::f32::consts::TAU * hz * i as f32 / 48000.0).sin())
                .collect(),
        })
    }

    #[test]
    fn a_wall_takes_the_treble_and_leaves_the_bass() {
        let heard = |hz| {
            let mut mixer = Mixer::new(48000);
            let tone = VoiceTone {
                cutoff: 400.0,
                ..Default::default()
            };
            mixer.apply(Command::PlayToned(play(1, &whine(hz)), tone));
            let mut out = vec![0.0; 2 * 24000];
            mixer.render(&mut out);
            power(&out[2 * 12000..])
        };
        assert!(heard(60.0) > 0.4);
        assert!(heard(4000.0) < 0.001);
    }

    #[test]
    fn a_tone_comes_and_goes_without_a_trace() {
        let render = |toned: bool| {
            let mut mixer = Mixer::new(48000);
            mixer.apply(Command::Play(play(1, &whine(500.0))));
            if toned {
                mixer.apply(Command::SetVoiceTone(
                    1,
                    VoiceTone {
                        cutoff: 300.0,
                        ..Default::default()
                    },
                ));
                mixer.render(&mut vec![0.0; 2 * 9600]);
                mixer.apply(Command::SetVoiceTone(1, VoiceTone::default()));
                mixer.render(&mut vec![0.0; 2 * 9600]);
            } else {
                mixer.render(&mut vec![0.0; 2 * 19200]);
            }
            let mut out = vec![0.0; 2 * 1280];
            mixer.render(&mut out);
            out
        };
        assert_eq!(render(true), render(false));
    }

    #[test]
    fn an_echo_outlasts_its_sound_only_in_a_room() {
        let tail = |gain, send| {
            let mut mixer = Mixer::new(48000);
            mixer.apply(Command::SetRoom(Room {
                gain,
                decay: 1.0,
                brightness: 6000.0,
            }));
            let tone = VoiceTone {
                send,
                ..Default::default()
            };
            mixer.apply(Command::PlayToned(play(1, &tone_of(4800)), tone));
            mixer.render(&mut vec![0.0; 2 * 9600]);
            let mut out = vec![0.0; 2 * 4800];
            mixer.render(&mut out);
            power(&out)
        };
        fn tone_of(frames: usize) -> Arc<SoundBuffer> {
            let mut buffer = whine(700.0).as_ref().clone();
            buffer.samples.truncate(frames);
            Arc::new(buffer)
        }
        assert!(tail(1.0, 1.0) > 1e-6);
        assert_eq!(tail(0.0, 1.0), 0.0);
        assert_eq!(tail(1.0, 0.0), 0.0);
    }

    #[test]
    fn a_placed_stream_is_on_its_side_and_moves() {
        let mut mixer = Mixer::new(48000);
        mixer.apply(Command::SetListener(Listener::from_camera(
            DVec3::ZERO,
            DVec3::Z,
            DVec3::Y,
        )));
        let (mut producer, consumer) = rtrb::RingBuffer::new(16384);
        for _ in 0..16384 {
            producer.push(0.25).unwrap();
        }
        mixer.apply(Command::PlayStreamAt(StreamPlay {
            id: 5,
            samples: consumer,
            route: Route::Sfx(SfxChannel::Players),
            volume: 1.0,
            spatial: Some(Spatial {
                position: DVec3::X * 100.0,
                rolloff: 1.0,
            }),
            tone: VoiceTone::default(),
        }));
        let mut out = vec![0.0; 2 * 128];
        mixer.render(&mut out);
        assert!(out[0].abs() < 1e-6 && out[1] > 0.3, "{:?}", &out[..2]);
        mixer.apply(Command::SetVoicePosition(5, DVec3::NEG_X * 100.0));
        mixer.render(&mut out);
        assert!(out[0] > 0.3 && out[1].abs() < 1e-6, "{:?}", &out[..2]);
        // All round, it is in both ears.
        mixer.apply(Command::SetVoiceTone(
            5,
            VoiceTone {
                spread: 1.0,
                ..Default::default()
            },
        ));
        mixer.render(&mut vec![0.0; 2 * 3840]);
        mixer.render(&mut out);
        assert!(out[0] > 0.2 && out[1] > 0.1, "{:?}", &out[..2]);
    }

    #[test]
    fn the_limiter_keeps_a_crowd_under_full_scale() {
        let mut mixer = Mixer::new(48000);
        mixer.apply(Command::SetLimiter(true));
        for id in 0..12 {
            mixer.apply(Command::Play(play(id, &whine(300.0 + 10.0 * id as f32))));
        }
        let mut out = vec![0.0; 2 * 24000];
        mixer.render(&mut out);
        assert!(out.iter().all(|s| s.abs() <= 0.9501));
        assert!(power(&out) > 0.05);
    }
}
