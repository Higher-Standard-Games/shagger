//! A small Web Audio node graph (W3C Web Audio API) for SHAG's generated
//! sounds: the nodes `RetroSfx.ts` and `RetroAmbience.ts` make, rendered
//! in 128-frame quanta into interleaved stereo.
//!
//! | Web Audio | Here |
//! | --- | --- |
//! | `OscillatorNode` (`sine`, `square`, `sawtooth`, `triangle`; `frequency`, `detune`) | [`AudioContext::create_oscillator`], band-limited tables as Chromium builds them ([`super::periodic_wave`]) |
//! | `BiquadFilterNode` (every type; `frequency`, `detune`, `Q`, `gain`) | [`AudioContext::create_biquad_filter`], the specification's coefficients with Chromium's edge cases, worked out per frame while a param moves |
//! | `GainNode` | [`AudioContext::create_gain`] |
//! | `AudioBufferSourceNode` (`loop`, `playbackRate`, `detune`) | [`AudioContext::create_buffer_source`], linear interpolation, a buffer at another rate resampled as it plays |
//! | `StereoPannerNode` | [`AudioContext::create_stereo_panner`], equal power |
//! | `WaveShaperNode` (`oversample: "none"`) | [`AudioContext::create_wave_shaper`] |
//! | `AudioParam` (`value`, `setValueAtTime`, `linearRampToValueAtTime`, `exponentialRampToValueAtTime`, `setTargetAtTime`, a node connected into it) | [`super::audio_param`] |
//!
//! Channels follow the specification's mixing rules for these nodes: a
//! gain, filter or shaper takes as many channels as its widest input
//! (`"max"`), a stereo panner at most two, the destination two; mono goes
//! up to both sides, stereo down to mono as the average.
//!
//! Each quantum pulls the graph from the destination, as Web Audio does:
//! a node runs once, after its inputs; a node nobody pulls does not run;
//! and the nodes driving a param run only when its node works the param
//! out (a source that is not playing, or a gain or panner with nothing
//! connected, does not), so an LFO on an oscillator that has not started
//! does not advance.
//!
//! Chromium's habits kept, so a render sits next to a browser's
//! (`tools/golden/web_audio.mjs` found them):
//! - an event or a start is in force from frame `ceil(time * rate)`, the
//!   product first rounded to 1/1024 of a frame;
//! - an oscillator started between frames begins that far into its wave,
//!   except in the context's first quantum;
//! - an oscillator started inside a quantum reads that quantum's frequency
//!   values from the first frame on (frame `k` plays the value of frame
//!   `k - start`).
//!
//! Nodes are handles ([`NodeId`]). Where JavaScript lets go of a node, the
//! caller calls [`AudioContext::release`]: a released source is dropped
//! once it has finished, and a released node with no inputs left is
//! dropped after it, as a browser collects them.
//!
//! [`AudioContext::enable_trace`] records every call as a line of text, the
//! same lines `tools/golden/retro_audio.mjs` records from SHAG's code
//! running on a fake `AudioContext`, so a port's scheduling is checked bit
//! for bit apart from the sound.

// Channel and frame loops index several buffers at once, as the DSP reads.
#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use crate::audio::mixer::RENDER_QUANTUM;
use crate::audio::synth::audio_param::{AudioParam, AutomationRate, time_to_frame};
use crate::audio::synth::periodic_wave::{OscillatorType, PeriodicWave};

/// A node in an [`AudioContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId {
    index: u32,
    generation: u32,
}

/// An `AudioParam` of a node, by its Web Audio name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Param {
    Frequency,
    Detune,
    Gain,
    Q,
    Pan,
    PlaybackRate,
}

impl Param {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Frequency => "frequency",
            Self::Detune => "detune",
            Self::Gain => "gain",
            Self::Q => "Q",
            Self::Pan => "pan",
            Self::PlaybackRate => "playbackRate",
        }
    }
}

/// `BiquadFilterType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BiquadFilterType {
    #[default]
    Lowpass,
    Highpass,
    Bandpass,
    Lowshelf,
    Highshelf,
    Peaking,
    Notch,
    Allpass,
}

impl BiquadFilterType {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Lowpass => "lowpass",
            Self::Highpass => "highpass",
            Self::Bandpass => "bandpass",
            Self::Lowshelf => "lowshelf",
            Self::Highshelf => "highshelf",
            Self::Peaking => "peaking",
            Self::Notch => "notch",
            Self::Allpass => "allpass",
        }
    }
}

/// `AudioBuffer`: planar samples at a rate of their own.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: f32,
    pub channels: Vec<Vec<f32>>,
}

impl AudioBuffer {
    /// `createBuffer(channels, length, sampleRate)`: silence.
    #[must_use]
    pub fn new(channels: usize, length: usize, sample_rate: f32) -> Self {
        Self {
            sample_rate,
            channels: vec![vec![0.0; length]; channels.max(1)],
        }
    }

    #[must_use]
    pub fn length(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// `getChannelData(channel)`.
    pub fn channel_data_mut(&mut self, channel: usize) -> &mut [f32] {
        &mut self.channels[channel]
    }
}

/// FNV-1a 64 over a channel's `f32` bytes, as the trace prints buffers and
/// curves.
#[must_use]
pub fn fnv_f32(data: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in data {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// A number in the trace: its `f64` bit pattern in hex.
#[must_use]
pub fn hex(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

#[derive(Debug, Clone, Copy, Default)]
struct Schedule {
    start: Option<f64>,
    stop: Option<f64>,
    playing: bool,
    finished: bool,
}

#[derive(Debug)]
enum Kind {
    Destination,
    Oscillator {
        kind: OscillatorType,
        wave: Arc<PeriodicWave>,
        phase: f64,
    },
    Gain,
    Biquad {
        kind: BiquadFilterType,
        /// x1, x2, y1, y2 per channel.
        state: [[f64; 4]; 2],
    },
    BufferSource {
        buffer: Option<Arc<AudioBuffer>>,
        looped: bool,
        read: f64,
    },
    StereoPanner,
    WaveShaper {
        curve: Option<Vec<f32>>,
    },
}

impl Kind {
    fn name(&self) -> &'static str {
        match self {
            Self::Destination => "destination",
            Self::Oscillator { .. } => "oscillator",
            Self::Gain => "gain",
            Self::Biquad { .. } => "biquad",
            Self::BufferSource { .. } => "buffer_source",
            Self::StereoPanner => "stereo_panner",
            Self::WaveShaper { .. } => "wave_shaper",
        }
    }

    fn is_source(&self) -> bool {
        matches!(self, Self::Oscillator { .. } | Self::BufferSource { .. })
    }
}

#[derive(Debug)]
struct ParamSlot {
    name: Param,
    param: AudioParam,
    inputs: Vec<NodeId>,
}

type Quantum = [f32; RENDER_QUANTUM];

#[derive(Debug)]
struct Node {
    serial: u64,
    kind: Kind,
    schedule: Schedule,
    inputs: Vec<NodeId>,
    params: Vec<ParamSlot>,
    channels: usize,
    out: [Quantum; 2],
    released: bool,
}

impl Node {
    fn param(&mut self, name: Param) -> Option<&mut ParamSlot> {
        self.params.iter_mut().find(|p| p.name == name)
    }
}

/// The largest float (`FLT_MAX`), the bound of most nominal ranges.
const MOST: f32 = f32::MAX;
/// `1200 * log2(FLT_MAX)`: the detune range.
const DETUNE_RANGE: f32 = 153_600.0;

/// `BaseAudioContext` rendering offline, quantum by quantum.
#[derive(Debug)]
pub struct AudioContext {
    sample_rate: f32,
    frame: u64,
    nodes: Vec<Option<Node>>,
    generations: Vec<u32>,
    free: Vec<u32>,
    /// Which nodes this quantum has processed.
    pulled: Vec<bool>,
    serial: u64,
    destination: NodeId,
    trace: Option<Vec<String>>,
}

impl AudioContext {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let mut ctx = Self {
            sample_rate,
            frame: 0,
            nodes: Vec::new(),
            generations: Vec::new(),
            free: Vec::new(),
            pulled: Vec::new(),
            serial: 0,
            destination: NodeId {
                index: 0,
                generation: 0,
            },
            trace: None,
        };
        ctx.destination = ctx.add(Kind::Destination, Vec::new());
        ctx
    }

    #[must_use]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// `currentTime`: the frames rendered over the rate.
    #[must_use]
    pub fn current_time(&self) -> f64 {
        self.frame as f64 / f64::from(self.sample_rate)
    }

    #[must_use]
    pub fn current_frame(&self) -> u64 {
        self.frame
    }

    #[must_use]
    pub fn destination(&self) -> NodeId {
        self.destination
    }

    /// Nodes alive, the destination included.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_some()).count()
    }

    #[must_use]
    pub fn is_live(&self, id: NodeId) -> bool {
        self.node(id).is_some()
    }

    /// Records every call from now on (see the module's notes).
    pub fn enable_trace(&mut self) {
        self.trace = Some(Vec::new());
    }

    /// The lines recorded so far, emptied.
    pub fn take_trace(&mut self) -> Vec<String> {
        self.trace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Adds a line of the caller's to the trace (a resume, a close).
    pub fn trace_note(&mut self, line: impl FnOnce() -> String) {
        if let Some(trace) = self.trace.as_mut() {
            trace.push(line());
        }
    }

    fn log(&mut self, line: impl FnOnce(&Self) -> String) {
        if self.trace.is_some() {
            let text = line(self);
            if let Some(trace) = self.trace.as_mut() {
                trace.push(text);
            }
        }
    }

    fn serial_of(&self, id: NodeId) -> u64 {
        self.node(id).map_or(u64::MAX, |n| n.serial)
    }

    fn node(&self, id: NodeId) -> Option<&Node> {
        let i = id.index as usize;
        if self.generations.get(i) != Some(&id.generation) {
            return None;
        }
        self.nodes.get(i).and_then(Option::as_ref)
    }

    fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        let i = id.index as usize;
        if self.generations.get(i) != Some(&id.generation) {
            return None;
        }
        self.nodes.get_mut(i).and_then(Option::as_mut)
    }

    fn add(&mut self, kind: Kind, params: Vec<(Param, AudioParam)>) -> NodeId {
        let serial = self.serial;
        self.serial += 1;
        let name = kind.name();
        let node = Node {
            serial,
            kind,
            schedule: Schedule::default(),
            inputs: Vec::new(),
            params: params
                .into_iter()
                .map(|(name, param)| ParamSlot {
                    name,
                    param,
                    inputs: Vec::new(),
                })
                .collect(),
            channels: 1,
            out: [[0.0; RENDER_QUANTUM]; 2],
            released: false,
        };
        let id = if let Some(index) = self.free.pop() {
            let i = index as usize;
            self.generations[i] = self.generations[i].wrapping_add(1);
            self.nodes[i] = Some(node);
            NodeId {
                index,
                generation: self.generations[i],
            }
        } else {
            self.nodes.push(Some(node));
            self.generations.push(0);
            NodeId {
                index: (self.nodes.len() - 1) as u32,
                generation: 0,
            }
        };
        if name != "destination" {
            self.log(|_| format!("new {serial} {name}"));
        }
        id
    }

    fn nyquist(&self) -> f32 {
        self.sample_rate / 2.0
    }

    /// `createOscillator()`: a sine at 440 Hz.
    pub fn create_oscillator(&mut self) -> NodeId {
        let rate = self.sample_rate;
        let n = self.nyquist();
        let wave = PeriodicWave::basic(OscillatorType::Sine, self.sample_rate);
        self.add(
            Kind::Oscillator {
                kind: OscillatorType::Sine,
                wave,
                phase: 0.0,
            },
            vec![
                (
                    Param::Frequency,
                    AudioParam::new(440.0, -n, n, AutomationRate::ARate, rate),
                ),
                (
                    Param::Detune,
                    AudioParam::new(0.0, -DETUNE_RANGE, DETUNE_RANGE, AutomationRate::ARate, rate),
                ),
            ],
        )
    }

    /// `createGain()`.
    pub fn create_gain(&mut self) -> NodeId {
        let rate = self.sample_rate;
        self.add(
            Kind::Gain,
            vec![(
                Param::Gain,
                AudioParam::new(1.0, -MOST, MOST, AutomationRate::ARate, rate),
            )],
        )
    }

    /// `createBiquadFilter()`: a low-pass at 350 Hz.
    pub fn create_biquad_filter(&mut self) -> NodeId {
        let rate = self.sample_rate;
        let n = self.nyquist();
        self.add(
            Kind::Biquad {
                kind: BiquadFilterType::Lowpass,
                state: [[0.0; 4]; 2],
            },
            vec![
                (
                    Param::Frequency,
                    AudioParam::new(350.0, 0.0, n, AutomationRate::ARate, rate),
                ),
                (
                    Param::Detune,
                    AudioParam::new(0.0, -DETUNE_RANGE, DETUNE_RANGE, AutomationRate::ARate, rate),
                ),
                (Param::Q, AudioParam::new(1.0, -MOST, MOST, AutomationRate::ARate, rate)),
                (
                    Param::Gain,
                    AudioParam::new(0.0, -MOST, 1541.0, AutomationRate::ARate, rate),
                ),
            ],
        )
    }

    /// `createBufferSource()`.
    pub fn create_buffer_source(&mut self) -> NodeId {
        let rate = self.sample_rate;
        self.add(
            Kind::BufferSource {
                buffer: None,
                looped: false,
                read: 0.0,
            },
            vec![
                (
                    Param::PlaybackRate,
                    AudioParam::new(1.0, -MOST, MOST, AutomationRate::KRate, rate),
                ),
                (
                    Param::Detune,
                    AudioParam::new(0.0, -MOST, MOST, AutomationRate::KRate, rate),
                ),
            ],
        )
    }

    /// `createStereoPanner()`.
    pub fn create_stereo_panner(&mut self) -> NodeId {
        let rate = self.sample_rate;
        self.add(
            Kind::StereoPanner,
            vec![(Param::Pan, AudioParam::new(0.0, -1.0, 1.0, AutomationRate::ARate, rate))],
        )
    }

    /// `createWaveShaper()`: no curve, the input passes.
    pub fn create_wave_shaper(&mut self) -> NodeId {
        self.add(Kind::WaveShaper { curve: None }, Vec::new())
    }

    /// An oscillator's `type`.
    pub fn set_oscillator_type(&mut self, id: NodeId, kind: OscillatorType) {
        let rate = self.sample_rate;
        if let Some(Node {
            kind: Kind::Oscillator { kind: k, wave, .. },
            ..
        }) = self.node_mut(id)
        {
            *k = kind;
            *wave = PeriodicWave::basic(kind, rate);
        }
        self.log(|c| format!("type {} {}", c.serial_of(id), kind.name()));
    }

    /// A biquad filter's `type`.
    pub fn set_biquad_type(&mut self, id: NodeId, kind: BiquadFilterType) {
        if let Some(Node {
            kind: Kind::Biquad { kind: k, .. },
            ..
        }) = self.node_mut(id)
        {
            *k = kind;
        }
        self.log(|c| format!("type {} {}", c.serial_of(id), kind.name()));
    }

    /// A buffer source's `buffer`.
    pub fn set_buffer(&mut self, id: NodeId, buffer: Arc<AudioBuffer>) {
        self.log(|c| {
            format!(
                "buffer {} {} {} {} {:016x}",
                c.serial_of(id),
                buffer.channels.len(),
                buffer.length(),
                hex(f64::from(buffer.sample_rate)),
                fnv_f32(&buffer.channels[0])
            )
        });
        if let Some(Node {
            kind: Kind::BufferSource { buffer: b, .. },
            ..
        }) = self.node_mut(id)
        {
            *b = Some(buffer);
        }
    }

    /// A buffer source's `loop`.
    pub fn set_loop(&mut self, id: NodeId, looped: bool) {
        if let Some(Node {
            kind: Kind::BufferSource { looped: l, .. },
            ..
        }) = self.node_mut(id)
        {
            *l = looped;
        }
        self.log(|c| format!("loop {} {looped}", c.serial_of(id)));
    }

    /// A wave shaper's `curve`.
    pub fn set_curve(&mut self, id: NodeId, curve: Vec<f32>) {
        self.log(|c| format!("curve {} {} {:016x}", c.serial_of(id), curve.len(), fnv_f32(&curve)));
        if let Some(Node {
            kind: Kind::WaveShaper { curve: c },
            ..
        }) = self.node_mut(id)
        {
            *c = Some(curve);
        }
    }

    /// `from.connect(to)`; returns `to` for chaining.
    pub fn connect(&mut self, from: NodeId, to: NodeId) -> NodeId {
        self.log(|c| format!("connect {} {}", c.serial_of(from), c.serial_of(to)));
        if self.is_live(from)
            && let Some(node) = self.node_mut(to)
            && !node.inputs.contains(&from)
        {
            node.inputs.push(from);
        }
        to
    }

    /// `from.connect(to.param)`.
    pub fn connect_param(&mut self, from: NodeId, to: NodeId, param: Param) {
        self.log(|c| format!("connect {} {}.{}", c.serial_of(from), c.serial_of(to), param.name()));
        if self.is_live(from)
            && let Some(slot) = self.node_mut(to).and_then(|n| n.param(param))
            && !slot.inputs.contains(&from)
        {
            slot.inputs.push(from);
        }
    }

    fn with_param(&mut self, id: NodeId, param: Param, f: impl FnOnce(&mut AudioParam)) {
        if let Some(slot) = self.node_mut(id).and_then(|n| n.param(param)) {
            f(&mut slot.param);
        }
    }

    /// `param.value = value`.
    pub fn set_param_value(&mut self, id: NodeId, param: Param, value: f64) {
        self.log(|c| format!("value {}.{} {}", c.serial_of(id), param.name(), hex(value)));
        let now = self.current_time();
        self.with_param(id, param, |p| p.set_value(value, now));
    }

    pub fn set_value_at_time(&mut self, id: NodeId, param: Param, value: f64, time: f64) {
        self.log(|c| format!("set {}.{} {} {}", c.serial_of(id), param.name(), hex(value), hex(time)));
        self.with_param(id, param, |p| p.set_value_at_time(value, time));
    }

    pub fn linear_ramp_to_value_at_time(&mut self, id: NodeId, param: Param, value: f64, time: f64) {
        self.log(|c| {
            format!(
                "linear {}.{} {} {}",
                c.serial_of(id),
                param.name(),
                hex(value),
                hex(time)
            )
        });
        let now = self.current_time();
        self.with_param(id, param, |p| p.linear_ramp_to_value_at_time(value, time, now));
    }

    pub fn exponential_ramp_to_value_at_time(&mut self, id: NodeId, param: Param, value: f64, time: f64) {
        self.log(|c| format!("exp {}.{} {} {}", c.serial_of(id), param.name(), hex(value), hex(time)));
        let now = self.current_time();
        self.with_param(id, param, |p| p.exponential_ramp_to_value_at_time(value, time, now));
    }

    pub fn set_target_at_time(&mut self, id: NodeId, param: Param, target: f64, time: f64, time_constant: f64) {
        self.log(|c| {
            format!(
                "target {}.{} {} {} {}",
                c.serial_of(id),
                param.name(),
                hex(target),
                hex(time),
                hex(time_constant)
            )
        });
        self.with_param(id, param, |p| p.set_target_at_time(target, time, time_constant));
    }

    /// The automation's value now (`param.value` while automated), for
    /// tests and meters.
    pub fn param_value(&mut self, id: NodeId, param: Param) -> Option<f32> {
        let now = self.current_time();
        self.node_mut(id)
            .and_then(|n| n.param(param))
            .map(|slot| slot.param.value_at(now))
    }

    /// A source's `start(when)`.
    pub fn start(&mut self, id: NodeId, when: f64) {
        self.log(|c| format!("start {} {}", c.serial_of(id), hex(when)));
        if let Some(node) = self.node_mut(id)
            && node.kind.is_source()
            && node.schedule.start.is_none()
        {
            node.schedule.start = Some(when.max(0.0));
        }
    }

    /// A source's `stop(when)`.
    pub fn stop(&mut self, id: NodeId, when: f64) {
        self.log(|c| format!("stop {} {}", c.serial_of(id), hex(when)));
        if let Some(node) = self.node_mut(id)
            && node.kind.is_source()
        {
            node.schedule.stop = Some(when.max(0.0));
        }
    }

    /// Lets go of a node (JavaScript dropping its last reference): it is
    /// dropped when it can make no more sound.
    pub fn release(&mut self, id: NodeId) {
        if let Some(node) = self.node_mut(id) {
            node.released = true;
        }
    }

    /// Moves the clock to `frame` without rendering (a golden test's way to
    /// stand at a time; the sounds in between are not heard).
    pub fn skip_to_frame(&mut self, frame: u64) {
        self.frame = self.frame.max(frame);
    }

    /// Renders `out.len() / 2` stereo frames (interleaved left, right), a
    /// whole number of render quanta.
    pub fn render(&mut self, out: &mut [f32]) {
        for chunk in out.chunks_mut(RENDER_QUANTUM * 2) {
            let mut quantum = [0.0f32; RENDER_QUANTUM * 2];
            self.render_quantum(&mut quantum);
            let n = chunk.len();
            chunk.copy_from_slice(&quantum[..n]);
        }
    }

    /// Renders one render quantum into `out` (interleaved stereo).
    pub fn render_quantum(&mut self, out: &mut [f32; RENDER_QUANTUM * 2]) {
        self.collect();
        self.pulled.clear();
        self.pulled.resize(self.nodes.len(), false);
        self.pull(self.destination);
        let dest = self.node(self.destination).expect("destination");
        for k in 0..RENDER_QUANTUM {
            out[k * 2] = dest.out[0][k];
            out[k * 2 + 1] = dest.out[1][k];
        }
        self.frame += RENDER_QUANTUM as u64;
    }

    /// Processes a node for this quantum, once, after its inputs (Web
    /// Audio's pull: a node no one pulls does not run, and a param's inputs
    /// run only when the node works its param out).
    fn pull(&mut self, id: NodeId) {
        let i = id.index as usize;
        if self.node(id).is_none() || self.pulled[i] {
            return;
        }
        self.pulled[i] = true;
        let inputs = self.nodes[i].as_ref().map(|n| n.inputs.clone()).unwrap_or_default();
        for input in inputs {
            self.pull(input);
        }
        let Some(mut node) = self.nodes[i].take() else { return };
        self.process(&mut node);
        self.nodes[i] = Some(node);
    }

    /// Drops released nodes that can make no more sound.
    fn collect(&mut self) {
        loop {
            let mut dead = Vec::new();
            for (i, slot) in self.nodes.iter().enumerate() {
                let Some(node) = slot else { continue };
                if !node.released {
                    continue;
                }
                let gone = if node.kind.is_source() {
                    node.schedule.finished || node.schedule.start.is_none()
                } else {
                    node.inputs.is_empty() && node.params.iter().all(|p| p.inputs.is_empty())
                };
                if gone {
                    dead.push(i);
                }
            }
            if dead.is_empty() {
                return;
            }
            let ids: Vec<NodeId> = dead
                .iter()
                .map(|&i| NodeId {
                    index: i as u32,
                    generation: self.generations[i],
                })
                .collect();
            for &i in &dead {
                self.nodes[i] = None;
                self.free.push(i as u32);
            }
            for node in self.nodes.iter_mut().flatten() {
                node.inputs.retain(|id| !ids.contains(id));
                for p in &mut node.params {
                    p.inputs.retain(|id| !ids.contains(id));
                }
            }
        }
    }

    /// Sums `inputs` into `channels` channels, by the speaker mixing rules.
    fn mix(&self, inputs: &[NodeId], channels: usize, out: &mut [Quantum; 2]) {
        out[0].fill(0.0);
        out[1].fill(0.0);
        for id in inputs {
            let Some(input) = self.node(*id) else { continue };
            match (input.channels, channels) {
                (1, 2) => {
                    for k in 0..RENDER_QUANTUM {
                        out[0][k] += input.out[0][k];
                        out[1][k] += input.out[0][k];
                    }
                }
                (2, 1) => {
                    for k in 0..RENDER_QUANTUM {
                        out[0][k] += 0.5 * (input.out[0][k] + input.out[1][k]);
                    }
                }
                _ => {
                    for c in 0..channels {
                        for k in 0..RENDER_QUANTUM {
                            out[c][k] += input.out[c][k];
                        }
                    }
                }
            }
        }
    }

    fn widest_input(&self, inputs: &[NodeId]) -> usize {
        inputs
            .iter()
            .filter_map(|id| self.node(*id))
            .map(|n| n.channels)
            .max()
            .unwrap_or(1)
    }

    /// A param's computed values over the quantum: automation, plus its
    /// inputs down-mixed to mono, clamped.
    fn param_values(&self, slot: &mut ParamSlot) -> Quantum {
        let mut values = [0.0f32; RENDER_QUANTUM];
        slot.param
            .automation_values(self.frame, f64::from(self.sample_rate), &mut values);
        if !slot.inputs.is_empty() {
            let mut sum = [[0.0f32; RENDER_QUANTUM]; 2];
            self.mix(&slot.inputs, 1, &mut sum);
            if slot.param.rate == AutomationRate::KRate {
                let first = sum[0][0];
                for v in &mut values {
                    *v += first;
                }
            } else {
                for (v, s) in values.iter_mut().zip(sum[0].iter()) {
                    *v += s;
                }
            }
        }
        for v in &mut values {
            *v = slot.param.clamp(*v);
        }
        values
    }

    fn values_of(&mut self, node: &mut Node, name: Param) -> Quantum {
        let slot = node
            .params
            .iter_mut()
            .find(|p| p.name == name)
            .expect("the node's param");
        for input in slot.inputs.clone() {
            self.pull(input);
        }
        self.param_values(slot)
    }

    /// The frames of this quantum a source plays: `(first, end, offset)`,
    /// with the start's fraction of a frame; updates its state.
    fn active(&self, schedule: &mut Schedule) -> Option<(usize, usize, f64)> {
        let start = schedule.start?;
        if schedule.finished {
            return None;
        }
        let rate = f64::from(self.sample_rate);
        let q0 = self.frame;
        let q1 = q0 + RENDER_QUANTUM as u64;
        let start_frame = time_to_frame(start, rate);
        if start_frame >= q1 {
            return None;
        }
        let first = start_frame.saturating_sub(q0) as usize;
        let offset = if start_frame >= q0 {
            start_frame as f64 - start * rate
        } else {
            0.0
        };
        let mut end = RENDER_QUANTUM;
        if let Some(stop) = schedule.stop {
            let stop_frame = time_to_frame(stop, rate).max(start_frame);
            if stop_frame <= q0 + first as u64 {
                schedule.finished = true;
                return None;
            }
            if stop_frame <= q1 {
                end = (stop_frame - q0) as usize;
                schedule.finished = true;
            }
        }
        let fresh = !schedule.playing;
        schedule.playing = true;
        Some((first, end, if fresh { offset } else { 0.0 }))
    }

    fn process(&mut self, node: &mut Node) {
        node.out[0].fill(0.0);
        node.out[1].fill(0.0);
        match node.kind {
            Kind::Destination => {
                node.channels = 2;
                let inputs = std::mem::take(&mut node.inputs);
                self.mix(&inputs, 2, &mut node.out);
                node.inputs = inputs;
            }
            // With nothing connected, silence, and the param is not worked
            // out (its inputs do not run).
            Kind::Gain if node.inputs.is_empty() => node.channels = 1,
            Kind::StereoPanner if node.inputs.is_empty() => node.channels = 2,
            Kind::Gain => {
                let gain = self.values_of(node, Param::Gain);
                let channels = self.widest_input(&node.inputs);
                node.channels = channels;
                let inputs = std::mem::take(&mut node.inputs);
                self.mix(&inputs, channels, &mut node.out);
                node.inputs = inputs;
                for c in 0..channels {
                    for (s, g) in node.out[c].iter_mut().zip(gain.iter()) {
                        *s *= g;
                    }
                }
            }
            Kind::StereoPanner => {
                let pan = self.values_of(node, Param::Pan);
                let channels = self.widest_input(&node.inputs).min(2);
                let mut input = [[0.0f32; RENDER_QUANTUM]; 2];
                self.mix(&node.inputs, channels, &mut input);
                node.channels = 2;
                stereo_pan(&input, channels, &pan, &mut node.out);
            }
            Kind::WaveShaper { .. } => {
                let channels = self.widest_input(&node.inputs);
                node.channels = channels;
                let inputs = std::mem::take(&mut node.inputs);
                self.mix(&inputs, channels, &mut node.out);
                node.inputs = inputs;
                if let Kind::WaveShaper { curve: Some(curve) } = &node.kind {
                    for c in 0..channels {
                        for s in &mut node.out[c] {
                            *s = shape(curve, *s);
                        }
                    }
                }
            }
            Kind::Biquad { .. } => self.process_biquad(node),
            Kind::Oscillator { .. } => self.process_oscillator(node),
            Kind::BufferSource { .. } => self.process_buffer_source(node),
        }
    }

    fn process_biquad(&mut self, node: &mut Node) {
        let frequency = self.values_of(node, Param::Frequency);
        let detune = self.values_of(node, Param::Detune);
        let q = self.values_of(node, Param::Q);
        let gain = self.values_of(node, Param::Gain);
        let channels = self.widest_input(&node.inputs);
        let mut input = [[0.0f32; RENDER_QUANTUM]; 2];
        self.mix(&node.inputs, channels, &mut input);
        node.channels = channels;
        let nyquist = f64::from(self.nyquist());
        let Kind::Biquad { kind, state } = &mut node.kind else {
            return;
        };
        let steady = (1..RENDER_QUANTUM)
            .all(|k| frequency[k] == frequency[0] && detune[k] == detune[0] && q[k] == q[0] && gain[k] == gain[0]);
        let coefficients = |k: usize| {
            let mut f = f64::from(frequency[k]);
            if detune[k] != 0.0 {
                f *= 2f64.powf(f64::from(detune[k]) / 1200.0);
            }
            biquad_coefficients(*kind, f / nyquist, f64::from(q[k]), f64::from(gain[k]))
        };
        let fixed = coefficients(0);
        for c in 0..channels {
            let [mut x1, mut x2, mut y1, mut y2] = state[c];
            for k in 0..RENDER_QUANTUM {
                let [b0, b1, b2, a1, a2] = if steady { fixed } else { coefficients(k) };
                let x = f64::from(input[c][k]);
                let y = (b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) as f32;
                node.out[c][k] = y;
                x2 = x1;
                x1 = x;
                y2 = y1;
                y1 = f64::from(y);
            }
            state[c] = [x1, x2, flush(y1), flush(y2)];
        }
    }

    fn process_oscillator(&mut self, node: &mut Node) {
        node.channels = 1;
        // Not playing: the params (and what drives them) are not worked out.
        let Some((first, end, offset)) = self.active(&mut node.schedule) else {
            return;
        };
        let frequency = self.values_of(node, Param::Frequency);
        let detune = self.values_of(node, Param::Detune);
        let nyquist = self.nyquist();
        let Kind::Oscillator { wave, phase, .. } = &mut node.kind else {
            return;
        };
        let size = wave.size() as f64;
        let mask = wave.size() - 1;
        let rate_scale = wave.rate_scale();
        // A start between frames begins that far into the wave, except in
        // the context's first quantum (as Chromium does).
        let mut offset = if self.frame == 0 { 0.0 } else { offset };
        for k in first..end {
            // Chromium works out a quantum's phase steps from its first frame
            // and reads them from the first one on, wherever the start falls
            // in the quantum: an oscillator starting at frame `first` plays
            // the frequency of frame `k - first`.
            let at = k - first;
            let mut f = frequency[at];
            if detune[at] != 0.0 {
                f *= 2f32.powf(detune[at] / 1200.0);
            }
            let f = f.clamp(-nyquist, nyquist);
            let incr = f * rate_scale;
            if offset > 0.0 {
                *phase += offset * f64::from(incr);
                offset = 0.0;
            }
            let (higher, lower, weight) = wave.tables_for(f);
            let i0 = phase.floor();
            let t = *phase - i0;
            let i0 = i0 as usize;
            let (a, b) = (i0 & mask, (i0 + 1) & mask);
            let high = (1.0 - t) * f64::from(higher[a]) + t * f64::from(higher[b]);
            let low = (1.0 - t) * f64::from(lower[a]) + t * f64::from(lower[b]);
            let w = f64::from(weight);
            node.out[0][k] = ((1.0 - w) * high + w * low) as f32;
            *phase += f64::from(incr);
            *phase -= (*phase / size).floor() * size;
        }
    }

    fn process_buffer_source(&mut self, node: &mut Node) {
        let context_rate = f64::from(self.sample_rate);
        let Kind::BufferSource { buffer, .. } = &node.kind else {
            return;
        };
        let Some(buffer) = buffer.clone() else {
            node.channels = 1;
            return;
        };
        let channels = buffer.channels.len().min(2);
        node.channels = channels;
        let Some((first, end, offset)) = self.active(&mut node.schedule) else {
            return;
        };
        let playback = self.values_of(node, Param::PlaybackRate)[0];
        let detune = self.values_of(node, Param::Detune)[0];
        let Kind::BufferSource { looped, read, .. } = &mut node.kind else {
            return;
        };
        let mut rate = f64::from(buffer.sample_rate) / context_rate * f64::from(playback);
        if detune != 0.0 {
            rate *= 2f64.powf(f64::from(detune) / 1200.0);
        }
        let rate = if rate.is_finite() {
            rate.clamp(-1024.0, 1024.0)
        } else {
            1.0
        };
        let length = buffer.length();
        let max = length as f64;
        if offset > 0.0 {
            *read += offset * rate;
        }
        for k in first..end {
            if *read >= max || length == 0 {
                if *looped && length > 0 {
                    *read -= max;
                } else {
                    node.schedule.finished = true;
                    break;
                }
            }
            let i0 = read.floor() as usize;
            let t = *read - i0 as f64;
            let mut i1 = i0 + 1;
            if i1 >= length {
                i1 = if *looped {
                    (*read + 1.0 - max).floor() as usize
                } else {
                    i0
                };
            }
            for c in 0..channels {
                let data = &buffer.channels[c];
                let s = (1.0 - t) * f64::from(data[i0]) + t * f64::from(data[i1.min(length - 1)]);
                node.out[c][k] = s as f32;
            }
            *read += rate;
            if *read >= max && *looped {
                *read -= max;
            }
        }
    }
}

/// Denormals in a filter's memory are flushed to zero.
fn flush(x: f64) -> f64 {
    if x.abs() < f64::from(f32::MIN_POSITIVE) { 0.0 } else { x }
}

/// `WaveShaperNode`'s curve lookup.
fn shape(curve: &[f32], input: f32) -> f32 {
    let n = curve.len();
    if n == 0 {
        return input;
    }
    let v = 0.5 * (f64::from(input) + 1.0) * (n - 1) as f64;
    if v < 0.0 {
        curve[0]
    } else if v >= (n - 1) as f64 {
        curve[n - 1]
    } else {
        let i = v as usize;
        let t = v - i as f64;
        ((1.0 - t) * f64::from(curve[i]) + t * f64::from(curve[i + 1])) as f32
    }
}

/// `StereoPannerNode`'s equal-power pan of a mono or stereo input.
fn stereo_pan(input: &[Quantum; 2], channels: usize, pan: &Quantum, out: &mut [Quantum; 2]) {
    use std::f64::consts::FRAC_PI_2;
    for k in 0..RENDER_QUANTUM {
        let p = f64::from(pan[k]);
        if channels == 1 {
            let x = (p * 0.5 + 0.5) * FRAC_PI_2;
            let s = f64::from(input[0][k]);
            out[0][k] = (s * x.cos()) as f32;
            out[1][k] = (s * x.sin()) as f32;
        } else {
            let (l, r) = (f64::from(input[0][k]), f64::from(input[1][k]));
            if p <= 0.0 {
                let x = (p + 1.0) * FRAC_PI_2;
                out[0][k] = (l + r * x.cos()) as f32;
                out[1][k] = (r * x.sin()) as f32;
            } else {
                let x = p * FRAC_PI_2;
                out[0][k] = (l * x.cos()) as f32;
                out[1][k] = (r + l * x.sin()) as f32;
            }
        }
    }
}

/// A biquad's normalised coefficients `[b0, b1, b2, a1, a2]` for a
/// frequency as a fraction of Nyquist (the specification's formulas, with
/// Chromium's limits at 0 and Nyquist).
#[must_use]
pub fn biquad_coefficients(kind: BiquadFilterType, frequency: f64, q: f64, gain: f64) -> [f64; 5] {
    use std::f64::consts::PI;
    let norm = |b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64| [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
    let unit = [1.0, 0.0, 0.0, 0.0, 0.0];
    let zero = [0.0, 0.0, 0.0, 0.0, 0.0];
    match kind {
        BiquadFilterType::Lowpass | BiquadFilterType::Highpass => {
            let cutoff = frequency.clamp(0.0, 1.0);
            let low = kind == BiquadFilterType::Lowpass;
            if cutoff == 1.0 {
                if low { unit } else { zero }
            } else if cutoff > 0.0 {
                let resonance = 10f64.powf(q / 20.0);
                let theta = PI * cutoff;
                let alpha = theta.sin() / (2.0 * resonance);
                let cosw = theta.cos();
                if low {
                    let beta = (1.0 - cosw) / 2.0;
                    norm(beta, 2.0 * beta, beta, 1.0 + alpha, -2.0 * cosw, 1.0 - alpha)
                } else {
                    let beta = (1.0 + cosw) / 2.0;
                    norm(beta, -2.0 * beta, beta, 1.0 + alpha, -2.0 * cosw, 1.0 - alpha)
                }
            } else if low {
                zero
            } else {
                unit
            }
        }
        BiquadFilterType::Lowshelf | BiquadFilterType::Highshelf => {
            let f = frequency.clamp(0.0, 1.0);
            let a = 10f64.powf(gain / 40.0);
            let low = kind == BiquadFilterType::Lowshelf;
            if f == 1.0 {
                if low { [a * a, 0.0, 0.0, 0.0, 0.0] } else { unit }
            } else if f > 0.0 {
                let w0 = PI * f;
                // The shelf slope S is 1: sqrt((A + 1/A)(1/S - 1) + 2) = sqrt(2).
                let alpha = 0.5 * w0.sin() * std::f64::consts::SQRT_2;
                let k = w0.cos();
                let k2 = 2.0 * a.sqrt() * alpha;
                let (ap, am) = (a + 1.0, a - 1.0);
                if low {
                    norm(
                        a * (ap - am * k + k2),
                        2.0 * a * (am - ap * k),
                        a * (ap - am * k - k2),
                        ap + am * k + k2,
                        -2.0 * (am + ap * k),
                        ap + am * k - k2,
                    )
                } else {
                    norm(
                        a * (ap + am * k + k2),
                        -2.0 * a * (am + ap * k),
                        a * (ap + am * k - k2),
                        ap - am * k + k2,
                        2.0 * (am - ap * k),
                        ap - am * k - k2,
                    )
                }
            } else if low {
                unit
            } else {
                [a * a, 0.0, 0.0, 0.0, 0.0]
            }
        }
        BiquadFilterType::Bandpass
        | BiquadFilterType::Peaking
        | BiquadFilterType::Notch
        | BiquadFilterType::Allpass => {
            let f = frequency.max(0.0);
            let a = 10f64.powf(gain / 40.0);
            if f > 0.0 && f < 1.0 {
                let w0 = PI * f;
                let k = w0.cos();
                if q > 0.0 {
                    let alpha = w0.sin() / (2.0 * q);
                    match kind {
                        BiquadFilterType::Bandpass => norm(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * k, 1.0 - alpha),
                        BiquadFilterType::Peaking => norm(
                            1.0 + alpha * a,
                            -2.0 * k,
                            1.0 - alpha * a,
                            1.0 + alpha / a,
                            -2.0 * k,
                            1.0 - alpha / a,
                        ),
                        BiquadFilterType::Notch => norm(1.0, -2.0 * k, 1.0, 1.0 + alpha, -2.0 * k, 1.0 - alpha),
                        _ => norm(1.0 - alpha, -2.0 * k, 1.0 + alpha, 1.0 + alpha, -2.0 * k, 1.0 - alpha),
                    }
                } else {
                    match kind {
                        BiquadFilterType::Bandpass => unit,
                        BiquadFilterType::Peaking => [a * a, 0.0, 0.0, 0.0, 0.0],
                        BiquadFilterType::Notch => zero,
                        _ => [-1.0, 0.0, 0.0, 0.0, 0.0],
                    }
                }
            } else if kind == BiquadFilterType::Bandpass {
                zero
            } else {
                unit
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(ctx: &mut AudioContext, quanta: usize) -> Vec<f32> {
        let mut out = vec![0.0; quanta * RENDER_QUANTUM * 2];
        ctx.render(&mut out);
        out
    }

    #[test]
    fn an_oscillator_starts_on_the_frame_after_its_time() {
        let mut ctx = AudioContext::new(48_000.0);
        let o = ctx.create_oscillator();
        ctx.set_param_value(o, Param::Frequency, 1000.0);
        let d = ctx.destination();
        ctx.connect(o, d);
        ctx.start(o, 10.3 / 48_000.0);
        ctx.stop(o, 100.5 / 48_000.0);
        let out = render(&mut ctx, 1);
        assert_eq!(out[11 * 2], 0.0);
        assert!((out[12 * 2] - 0.130_526).abs() < 1e-4);
        assert!(out[100 * 2] != 0.0);
        assert_eq!(out[101 * 2], 0.0);
    }

    #[test]
    fn a_buffer_starts_between_frames_and_loops_with_interpolation() {
        let mut ctx = AudioContext::new(48_000.0);
        let mut buffer = AudioBuffer::new(1, 10, 11_025.0);
        for (i, v) in buffer.channel_data_mut(0).iter_mut().enumerate() {
            *v = (i + 1) as f32;
        }
        let s = ctx.create_buffer_source();
        ctx.set_buffer(s, Arc::new(buffer));
        ctx.set_loop(s, true);
        ctx.set_param_value(s, Param::PlaybackRate, 1.37);
        let d = ctx.destination();
        ctx.connect(s, d);
        ctx.start(s, 0.0);
        let out = render(&mut ctx, 1);
        // Chromium's values (tools/golden/web_audio.mjs reference).
        assert!((out[28 * 2] - 9.810_813).abs() < 1e-5);
        assert!((out[29 * 2] - 8.870_641).abs() < 1e-5);
        assert!((out[32 * 2] - 1.069_5).abs() < 1e-5);
    }

    #[test]
    fn released_nodes_go_when_silent() {
        let mut ctx = AudioContext::new(48_000.0);
        let o = ctx.create_oscillator();
        let g = ctx.create_gain();
        let d = ctx.destination();
        ctx.connect(o, g);
        ctx.connect(g, d);
        ctx.start(o, 0.0);
        ctx.stop(o, 0.001);
        ctx.release(o);
        ctx.release(g);
        render(&mut ctx, 1);
        assert_eq!(ctx.node_count(), 3);
        render(&mut ctx, 1);
        assert_eq!(ctx.node_count(), 1);
        assert!(!ctx.is_live(g));
    }

    #[test]
    fn the_panner_is_equal_power() {
        let input = [[1.0f32; RENDER_QUANTUM], [0.0; RENDER_QUANTUM]];
        let mut out = [[0.0f32; RENDER_QUANTUM]; 2];
        stereo_pan(&input, 1, &[0.0; RENDER_QUANTUM], &mut out);
        assert!((out[0][0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((out[1][0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }
}
