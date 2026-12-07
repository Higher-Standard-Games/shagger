//! SHAG `src/engine/audio/RetroSfx.ts`: tiny generated one-shot sounds
//! (lo-fi, like `RetroAmbience`): a falling hum, a noise burst, a low
//! click, a pea whistle, a hand-cranked siren, a car horn.
//!
//! SHAG shares one lazily made `AudioContext` between every caller through
//! module globals; here a game owns one [`RetroSfx`] and plays it through a
//! [`SynthOutput`](crate::audio::synth::synth_stream::SynthOutput) or a
//! [`SynthStream`](crate::audio::synth::synth_stream::SynthStream) with
//! [`RetroSfx::render_quantum`]. The context is made on the first sound, at
//! the rate given to [`RetroSfx::new`]. `Math.random` is passed in.

use std::sync::Arc;

use crate::audio::mixer::RENDER_QUANTUM;
use crate::audio::synth::audio_context::{AudioBuffer, AudioContext, BiquadFilterType, NodeId, Param};
use crate::audio::synth::periodic_wave::OscillatorType;
use crate::shared::js::{js_max, js_min, js_pow};

/// `sfxBurst`'s defaults: length (s), level, pitch (Hz).
pub const BURST_DEFAULTS: (f64, f64, f64) = (0.08, 0.25, 1800.0);
/// `sfxWhistle`'s default level.
pub const WHISTLE_LEVEL: f64 = 0.07;
/// `sfxCrankSiren`'s default level.
pub const CRANK_SIREN_LEVEL: f64 = 0.05;
/// `sfxHorn`'s default level.
pub const HORN_LEVEL: f64 = 0.05;

/// The shared context and loudness of `RetroSfx.ts`.
pub struct RetroSfx {
    sample_rate: f32,
    shared: Option<AudioContext>,
    master: Option<NodeId>,
    level: Box<dyn FnMut() -> f64 + Send>,
    random: Box<dyn FnMut() -> f64 + Send>,
    trace: bool,
}

impl RetroSfx {
    /// Sounds rendered at `sample_rate`, with `random` as `Math.random`.
    #[must_use]
    pub fn new(sample_rate: f32, random: Box<dyn FnMut() -> f64 + Send>) -> Self {
        Self {
            sample_rate,
            shared: None,
            master: None,
            level: Box::new(|| 1.0),
            random,
            trace: false,
        }
    }

    /// `setRetroSfxLevel`: where the effects' loudness (0 to 1) comes from,
    /// read at each sound; 1 until a game sets it.
    pub fn set_retro_sfx_level(&mut self, source: Box<dyn FnMut() -> f64 + Send>) {
        self.level = source;
    }

    /// Records the context's calls from its creation (golden tests).
    pub fn enable_trace(&mut self) {
        self.trace = true;
        if let Some(c) = self.shared.as_mut() {
            c.enable_trace();
        }
    }

    /// The shared context, once a sound made it.
    pub fn context_mut(&mut self) -> Option<&mut AudioContext> {
        self.shared.as_mut()
    }

    /// The next render quantum (silence before the first sound).
    pub fn render_quantum(&mut self, out: &mut [f32; RENDER_QUANTUM * 2]) {
        match self.shared.as_mut() {
            Some(c) => c.render_quantum(out),
            None => out.fill(0.0),
        }
    }

    /// `audio()`: the shared context, its master gain set from the level.
    fn audio(&mut self) -> (&mut AudioContext, NodeId) {
        let c = self.shared.get_or_insert_with(|| {
            let mut c = AudioContext::new(self.sample_rate);
            if self.trace {
                c.enable_trace();
            }
            c
        });
        let master = match self.master {
            Some(m) => m,
            None => {
                let m = c.create_gain();
                let d = c.destination();
                c.connect(m, d);
                self.master = Some(m);
                m
            }
        };
        let v = (self.level)();
        let gain = if v.is_finite() {
            js_max(0.0, js_min(1.0, v))
        } else {
            1.0
        };
        c.set_param_value(master, Param::Gain, gain);
        (c, master)
    }

    /// `sfxPowerDown`: a falling hum, the city's power dying.
    pub fn sfx_power_down(&mut self) {
        let (c, out) = self.audio();
        let o = c.create_oscillator();
        let g = c.create_gain();
        c.set_oscillator_type(o, OscillatorType::Sawtooth);
        let now = c.current_time();
        c.set_value_at_time(o, Param::Frequency, 120.0, now);
        c.exponential_ramp_to_value_at_time(o, Param::Frequency, 28.0, c.current_time() + 0.9);
        c.set_value_at_time(g, Param::Gain, 0.08, c.current_time());
        c.exponential_ramp_to_value_at_time(g, Param::Gain, 0.001, c.current_time() + 1.0);
        c.connect(o, g);
        c.connect(g, out);
        c.start(o, 0.0);
        c.stop(o, c.current_time() + 1.0);
        c.release(o);
        c.release(g);
    }

    /// `sfxBurst`: a burst of filtered noise (a floodlight's contactor, a
    /// shot, a thump). See [`BURST_DEFAULTS`].
    pub fn sfx_burst(&mut self, length: f64, level: f64, pitch: f64) {
        self.audio();
        let rate = self.sample_rate;
        let frames = (f64::from(rate) * length).ceil().max(0.0) as usize;
        let mut buffer = AudioBuffer::new(1, frames, rate);
        let data = buffer.channel_data_mut(0);
        let n = data.len() as f64;
        for (i, v) in data.iter_mut().enumerate() {
            *v = (((self.random)() * 2.0 - 1.0) * js_pow(1.0 - i as f64 / n, 2.0)) as f32;
        }
        let (c, out) = self.audio_again();
        let source = c.create_buffer_source();
        c.set_buffer(source, Arc::new(buffer));
        let filter = c.create_biquad_filter();
        c.set_biquad_type(filter, BiquadFilterType::Lowpass);
        c.set_param_value(filter, Param::Frequency, pitch);
        let g = c.create_gain();
        c.set_param_value(g, Param::Gain, level);
        c.connect(source, filter);
        c.connect(filter, g);
        c.connect(g, out);
        c.start(source, 0.0);
        for id in [source, filter, g] {
            c.release(id);
        }
    }

    /// The context and master without reading the level again.
    fn audio_again(&mut self) -> (&mut AudioContext, NodeId) {
        let master = self.master.expect("audio() made the master");
        (self.shared.as_mut().expect("audio() made the context"), master)
    }

    /// `sfxClick`: a low square click falling in pitch (a switch, a
    /// breaker).
    pub fn sfx_click(&mut self) {
        let (c, out) = self.audio();
        let o = c.create_oscillator();
        let g = c.create_gain();
        c.set_oscillator_type(o, OscillatorType::Square);
        c.set_value_at_time(o, Param::Frequency, 140.0, c.current_time());
        c.exponential_ramp_to_value_at_time(o, Param::Frequency, 50.0, c.current_time() + 0.12);
        c.set_value_at_time(g, Param::Gain, 0.15, c.current_time());
        c.exponential_ramp_to_value_at_time(g, Param::Gain, 0.001, c.current_time() + 0.15);
        c.connect(o, g);
        c.connect(g, out);
        c.start(o, 0.0);
        c.stop(o, c.current_time() + 0.16);
        c.release(o);
        c.release(g);
    }

    /// `sfxWhistle`: a pea whistle, a shrill trill, two short blasts.
    pub fn sfx_whistle(&mut self, level: f64) {
        let (c, out) = self.audio();
        for (start, length) in [(0.0, 0.22), (0.3, 0.45)] {
            let o = c.create_oscillator();
            let trill = c.create_oscillator();
            let depth = c.create_gain();
            let g = c.create_gain();
            c.set_oscillator_type(o, OscillatorType::Square);
            c.set_param_value(o, Param::Frequency, 2400.0);
            c.set_param_value(trill, Param::Frequency, 28.0);
            c.set_param_value(depth, Param::Gain, 260.0);
            c.connect(trill, depth);
            c.connect_param(depth, o, Param::Frequency);
            let t = c.current_time() + start;
            c.set_value_at_time(g, Param::Gain, 0.0, t);
            c.linear_ramp_to_value_at_time(g, Param::Gain, level, t + 0.02);
            c.set_value_at_time(g, Param::Gain, level, t + length - 0.04);
            c.linear_ramp_to_value_at_time(g, Param::Gain, 0.0, t + length);
            c.connect(o, g);
            c.connect(g, out);
            c.start(o, t);
            c.start(trill, t);
            c.stop(o, t + length);
            c.stop(trill, t + length);
            for id in [o, trill, depth, g] {
                c.release(id);
            }
        }
    }

    /// `sfxCrankSiren`: a hand-cranked siren, a wail rising as the handle
    /// turns, falling away.
    pub fn sfx_crank_siren(&mut self, level: f64) {
        let (c, out) = self.audio();
        let o = c.create_oscillator();
        let g = c.create_gain();
        c.set_oscillator_type(o, OscillatorType::Sawtooth);
        let t = c.current_time();
        c.set_value_at_time(o, Param::Frequency, 260.0, t);
        c.linear_ramp_to_value_at_time(o, Param::Frequency, 760.0, t + 1.3);
        c.linear_ramp_to_value_at_time(o, Param::Frequency, 380.0, t + 2.4);
        c.set_value_at_time(g, Param::Gain, 0.0, t);
        c.linear_ramp_to_value_at_time(g, Param::Gain, level, t + 0.4);
        c.linear_ramp_to_value_at_time(g, Param::Gain, 0.0, t + 2.4);
        let filter = c.create_biquad_filter();
        c.set_biquad_type(filter, BiquadFilterType::Lowpass);
        c.set_param_value(filter, Param::Frequency, 1400.0);
        c.connect(o, filter);
        c.connect(filter, g);
        c.connect(g, out);
        c.start(o, t);
        c.stop(o, t + 2.5);
        for id in [o, g, filter] {
            c.release(id);
        }
    }

    /// `sfxHorn`: a car horn, two flat honks.
    pub fn sfx_horn(&mut self, level: f64) {
        let (c, out) = self.audio();
        for start in [0.0, 0.32] {
            let o = c.create_oscillator();
            let g = c.create_gain();
            c.set_oscillator_type(o, OscillatorType::Square);
            c.set_param_value(o, Param::Frequency, 330.0);
            let t = c.current_time() + start;
            c.set_value_at_time(g, Param::Gain, level, t);
            c.set_value_at_time(g, Param::Gain, 0.0, t + 0.22);
            c.connect(o, g);
            c.connect(g, out);
            c.start(o, t);
            c.stop(o, t + 0.25);
            c.release(o);
            c.release(g);
        }
    }
}
