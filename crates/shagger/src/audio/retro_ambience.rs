//! SHAG `src/engine/audio/RetroAmbience.ts`: a city's background sound
//! made in code, no recordings, through a lo-fi chain (noise played from
//! 11 kHz buffers, a low-pass and a 4-bit-ish quantiser) so it sits with
//! pixel art.
//!
//! Layers, each following the state given to [`RetroAmbience::set`]:
//! - wind: band-passed noise whose pitch wanders, louder with the wind
//! - rain: hissing high noise with ticks, by the rain's strength
//! - hum: a low, slightly beating drone (generators, the city), more at night
//! - birds: short chirps now and then by day, fewer in rain
//! - crickets: pulsing high chirps on warm nights
//! - far off: now and then a siren's wail at night, a train horn, a dog
//! - on call ([`RetroAmbience::bells`], [`RetroAmbience::siren`]): a bell
//!   tower striking the hour, a chime, an air raid siren's curfew warning
//!   or all clear
//!
//! And sounds placed in the world ([`RetroAmbience::add_spot`]): a
//! generator's put-put drone, a fire's crackle, water lapping. Each kind is
//! one voice whose loudness is the sum of its spots near the listener
//! ([`RetroAmbience::set_listener`]), and whose stereo position leans
//! towards them, so a hundred spots cost three voices.
//!
//! Silent until [`RetroAmbience::start`]. `volume` 0 is off. Owns its
//! [`AudioContext`] (rendered by [`RetroAmbience::render_quantum`], played
//! through a `SynthOutput` or `SynthStream`); [`RetroAmbience::dispose`]
//! closes it. The browser's `setInterval(tick, 100)` is
//! [`RetroAmbience::advance`], counted from the frame's time. `Math.random`
//! is passed in.

// The hour's comparisons stay as written: NaN fails each, as in JavaScript.
#![allow(clippy::manual_range_contains)]

use std::sync::Arc;

use crate::audio::mixer::RENDER_QUANTUM;
use crate::audio::synth::audio_context::{AudioBuffer, AudioContext, BiquadFilterType, NodeId, Param};
use crate::audio::synth::periodic_wave::OscillatorType;
use crate::shared::js::{js_hypot, js_max, js_min, js_round, js_sin};

/// `AmbienceState`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbienceState {
    /// The clock's hour 0..24, or `None` (no clock: afternoon).
    pub hour: Option<f64>,
    /// 0..1
    pub wind: f64,
    /// 0..1
    pub rain: f64,
    /// Overall loudness 0..1.
    pub volume: f64,
}

impl Default for AmbienceState {
    fn default() -> Self {
        Self {
            hour: None,
            wind: 0.0,
            rain: 0.0,
            volume: 0.5,
        }
    }
}

/// `Partial<AmbienceState>` for [`RetroAmbience::set`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AmbienceStatePatch {
    pub hour: Option<Option<f64>>,
    pub wind: Option<f64>,
    pub rain: Option<f64>,
    pub volume: Option<f64>,
}

const LOFI_RATE: usize = 11025;

/// `SpotKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpotKind {
    Generator,
    Fire,
    Water,
}

impl SpotKind {
    /// `SPOT_REACH`: how far each kind carries (world units) and how loud
    /// it is up close.
    #[must_use]
    pub fn reach(self) -> (f64, f64) {
        match self {
            Self::Generator => (700.0, 0.09),
            Self::Fire => (450.0, 0.07),
            Self::Water => (900.0, 0.12),
        }
    }
}

/// A placed kind's voice.
#[derive(Debug, Clone, Copy)]
pub struct Voice {
    pub gain: NodeId,
    pub pan: NodeId,
    pub level: f64,
}

#[derive(Debug, Clone, Copy)]
struct Spot {
    kind: SpotKind,
    x: f64,
    #[allow(dead_code)]
    y: f64,
    z: f64,
}

#[derive(Debug, Clone, Copy)]
struct ListenerPlace {
    x: f64,
    #[allow(dead_code)]
    y: f64,
    z: f64,
    right_x: f64,
    right_z: f64,
    scale: f64,
}

/// `kind` of [`RetroAmbience::bells`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BellKind {
    Toll,
    Chimes,
}

/// `kind` of [`RetroAmbience::siren`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SirenKind {
    Curfew,
    Clear,
}

/// `TICK_MS`: the interval between ticks, in seconds.
const TICK_SECONDS: f64 = 0.1;

pub struct RetroAmbience {
    sample_rate: f32,
    context: Option<AudioContext>,
    master: Option<NodeId>,
    wind: Option<(NodeId, NodeId)>,
    rain: Option<NodeId>,
    hum: Option<NodeId>,
    timer: Option<f64>,
    state: AmbienceState,
    next_bird: f64,
    next_cricket: f64,
    next_far: f64,
    next_tick: f64,
    next_crackle: f64,
    spots: Vec<Spot>,
    voices: Vec<(SpotKind, Voice)>,
    listener: ListenerPlace,
    random: Box<dyn FnMut() -> f64 + Send>,
    trace: bool,
    /// The drone's loudness at night (0 = none).
    pub hum_level: f64,
}

impl RetroAmbience {
    /// An ambience that renders at `sample_rate` once started, with
    /// `random` as `Math.random`.
    #[must_use]
    pub fn new(sample_rate: f32, random: Box<dyn FnMut() -> f64 + Send>) -> Self {
        Self {
            sample_rate,
            context: None,
            master: None,
            wind: None,
            rain: None,
            hum: None,
            timer: None,
            state: AmbienceState::default(),
            next_bird: 0.0,
            next_cricket: 0.0,
            next_far: 0.0,
            next_tick: 0.0,
            next_crackle: 0.0,
            spots: Vec::new(),
            voices: Vec::new(),
            listener: ListenerPlace {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                right_x: 1.0,
                right_z: 0.0,
                scale: 1.0,
            },
            random,
            trace: false,
            hum_level: 0.012,
        }
    }

    /// Records every context call from the next start (golden tests).
    pub fn enable_trace(&mut self) {
        self.trace = true;
    }

    /// The context, once started.
    pub fn context_mut(&mut self) -> Option<&mut AudioContext> {
        self.context.as_mut()
    }

    #[must_use]
    pub fn started(&self) -> bool {
        self.context.is_some()
    }

    #[must_use]
    pub fn state(&self) -> AmbienceState {
        self.state
    }

    /// A placed kind's voice, once started.
    #[must_use]
    pub fn voice(&self, kind: SpotKind) -> Option<Voice> {
        self.voices.iter().find(|(k, _)| *k == kind).map(|(_, v)| *v)
    }

    /// The next render quantum (silence until started).
    pub fn render_quantum(&mut self, out: &mut [f32; RENDER_QUANTUM * 2]) {
        match self.context.as_mut() {
            Some(c) => c.render_quantum(out),
            None => out.fill(0.0),
        }
    }

    /// The interval: runs a tick for every 100 ms of `dt` while started.
    pub fn advance(&mut self, dt: f64) {
        let Some(mut left) = self.timer else { return };
        left -= dt;
        while left <= 0.0 && self.timer.is_some() {
            self.tick();
            left += TICK_SECONDS;
        }
        if self.timer.is_some() {
            self.timer = Some(left);
        }
    }

    /// `start`: makes the sound (or resumes it).
    pub fn start(&mut self) {
        if let Some(c) = self.context.as_mut() {
            c.trace_note(|| "resume".to_string());
            return;
        }
        let mut ctx = AudioContext::new(self.sample_rate);
        if self.trace {
            ctx.enable_trace();
        }
        let c = &mut ctx;

        // The lo-fi chain: master -> low-pass -> quantiser -> out
        let crush = c.create_wave_shaper();
        let curve: Vec<f32> = (0..1024)
            .map(|i| {
                let x = (f64::from(i) / 1023.0) * 2.0 - 1.0;
                // Fine enough steps that quiet layers do not turn into buzz
                (js_round(x * 64.0) / 64.0) as f32
            })
            .collect();
        c.set_curve(crush, curve);
        let tone = c.create_biquad_filter();
        c.set_biquad_type(tone, BiquadFilterType::Lowpass);
        c.set_param_value(tone, Param::Frequency, 4800.0);
        let master = c.create_gain();
        c.set_param_value(master, Param::Gain, 0.0);
        let d = c.destination();
        c.connect(master, tone);
        c.connect(tone, crush);
        c.connect(crush, d);

        // Two seconds of noise at a low sample rate: played back, it has the old samplers' grit
        let mut noise = AudioBuffer::new(1, LOFI_RATE * 2, LOFI_RATE as f32);
        for v in noise.channel_data_mut(0) {
            *v = ((self.random)() * 2.0 - 1.0) as f32;
        }
        let noise = Arc::new(noise);

        // Wind
        let wind_source = looped(c, &noise, 1.0);
        let wind_filter = c.create_biquad_filter();
        c.set_biquad_type(wind_filter, BiquadFilterType::Bandpass);
        c.set_param_value(wind_filter, Param::Frequency, 500.0);
        c.set_param_value(wind_filter, Param::Q, 1.2);
        let wind_gain = c.create_gain();
        c.set_param_value(wind_gain, Param::Gain, 0.0);
        c.connect(wind_source, wind_filter);
        c.connect(wind_filter, wind_gain);
        c.connect(wind_gain, master);

        // Rain
        let rain_source = looped(c, &noise, 1.37);
        let rain_filter = c.create_biquad_filter();
        c.set_biquad_type(rain_filter, BiquadFilterType::Highpass);
        c.set_param_value(rain_filter, Param::Frequency, 1800.0);
        let rain_gain = c.create_gain();
        c.set_param_value(rain_gain, Param::Gain, 0.0);
        c.connect(rain_source, rain_filter);
        c.connect(rain_filter, rain_gain);
        c.connect(rain_gain, master);

        // Hum
        let hum_gain = c.create_gain();
        c.set_param_value(hum_gain, Param::Gain, 0.0);
        let hum_filter = c.create_biquad_filter();
        c.set_biquad_type(hum_filter, BiquadFilterType::Lowpass);
        c.set_param_value(hum_filter, Param::Frequency, 220.0);
        for f in [55.0, 57.3, 110.4] {
            let osc = c.create_oscillator();
            c.set_oscillator_type(osc, OscillatorType::Triangle);
            c.set_param_value(osc, Param::Frequency, f);
            c.connect(osc, hum_filter);
            c.start(osc, 0.0);
        }
        c.connect(hum_filter, hum_gain);
        c.connect(hum_gain, master);

        // Placed sounds: one voice per kind
        let generator = make_voice(c, master);
        set_voice(&mut self.voices, SpotKind::Generator, generator);
        let engine = c.create_oscillator();
        c.set_oscillator_type(engine, OscillatorType::Square);
        c.set_param_value(engine, Param::Frequency, 46.0);
        let engine_tone = c.create_biquad_filter();
        c.set_biquad_type(engine_tone, BiquadFilterType::Lowpass);
        c.set_param_value(engine_tone, Param::Frequency, 260.0);
        let putput = c.create_gain();
        c.set_param_value(putput, Param::Gain, 0.6);
        let beat = c.create_oscillator();
        c.set_param_value(beat, Param::Frequency, 7.5);
        let beat_depth = c.create_gain();
        c.set_param_value(beat_depth, Param::Gain, 0.4);
        c.connect(beat, beat_depth);
        c.connect_param(beat_depth, putput, Param::Gain);
        c.connect(engine, engine_tone);
        c.connect(engine_tone, putput);
        c.connect(putput, generator.gain);
        c.start(engine, 0.0);
        c.start(beat, 0.0);
        let water = make_voice(c, master);
        set_voice(&mut self.voices, SpotKind::Water, water);
        let lap = looped(c, &noise, 0.61);
        let lap_tone = c.create_biquad_filter();
        c.set_biquad_type(lap_tone, BiquadFilterType::Lowpass);
        c.set_param_value(lap_tone, Param::Frequency, 520.0);
        let swell = c.create_gain();
        c.set_param_value(swell, Param::Gain, 0.6);
        let wave = c.create_oscillator();
        c.set_param_value(wave, Param::Frequency, 0.23);
        let wave_depth = c.create_gain();
        c.set_param_value(wave_depth, Param::Gain, 0.4);
        c.connect(wave, wave_depth);
        c.connect_param(wave_depth, swell, Param::Gain);
        c.connect(lap, lap_tone);
        c.connect(lap_tone, swell);
        c.connect(swell, water.gain);
        c.start(wave, 0.0);
        let fire = make_voice(c, master);
        set_voice(&mut self.voices, SpotKind::Fire, fire);

        self.context = Some(ctx);
        self.master = Some(master);
        self.wind = Some((wind_gain, wind_filter));
        self.rain = Some(rain_gain);
        self.hum = Some(hum_gain);
        self.timer = Some(TICK_SECONDS);
    }

    /// `addSpot`: a sound at a place in the world (the listener's axes).
    pub fn add_spot(&mut self, kind: SpotKind, x: f64, y: f64, z: f64) {
        self.spots.push(Spot { kind, x, y, z });
    }

    pub fn clear_spots(&mut self) {
        self.spots.clear();
    }

    /// `setListener`: where the listener is (for example the camera's
    /// target, on the ground), its right on the ground (for stereo), and
    /// how near the view is (1 close, smaller when zoomed out: everything
    /// placed gets quieter).
    pub fn set_listener(&mut self, x: f64, y: f64, z: f64, right_x: f64, right_z: f64, scale: f64) {
        self.listener = ListenerPlace {
            x,
            y,
            z,
            right_x,
            right_z,
            scale,
        };
    }

    /// `placeSpots`: each kind's loudness and lean from the spots near the
    /// listener.
    fn place_spots(&mut self, now: f64) {
        let l = self.listener;
        // Kinds in the order first summed, as a Map keeps them.
        let mut sums: Vec<(SpotKind, f64, f64)> = Vec::new();
        for spot in &self.spots {
            let (reach, loud) = spot.kind.reach();
            let dx = spot.x - l.x;
            let dz = spot.z - l.z;
            // On the ground plane: the listener's height may be a camera's, not the ground's
            let d = js_hypot(&[dx, dz]);
            if d >= reach {
                continue;
            }
            let near = 1.0 - d / reach;
            let level = near * near * loud;
            let side = if d > 1.0 {
                (dx * l.right_x + dz * l.right_z) / d
            } else {
                0.0
            };
            match sums.iter_mut().find(|(k, _, _)| *k == spot.kind) {
                Some(sum) => {
                    sum.1 += level;
                    sum.2 += side * level;
                }
                None => sums.push((spot.kind, level, side * level)),
            }
        }
        let Some(c) = self.context.as_mut() else { return };
        for (kind, voice) in &mut self.voices {
            let sum = sums.iter().find(|(k, _, _)| k == kind);
            let level = js_min(kind.reach().1 * 1.5, sum.map_or(0.0, |s| s.1)) * l.scale;
            voice.level = level;
            // The fire's voice carries only its crackles, scheduled in tick
            if *kind != SpotKind::Fire {
                c.set_target_at_time(voice.gain, Param::Gain, level, now, 0.3);
            } else {
                c.set_target_at_time(voice.gain, Param::Gain, if level > 0.0 { 1.0 } else { 0.0 }, now, 0.3);
            }
            let lean = match sum {
                Some(&(_, level, side)) if level > 0.0 => js_max(-1.0, js_min(1.0, side / level)) * 0.8,
                _ => 0.0,
            };
            c.set_target_at_time(voice.pan, Param::Pan, lean, now, 0.3);
        }
    }

    /// `set`: merges a partial state.
    pub fn set(&mut self, state: AmbienceStatePatch) {
        if let Some(hour) = state.hour {
            self.state.hour = hour;
        }
        if let Some(v) = state.wind {
            self.state.wind = v;
        }
        if let Some(v) = state.rain {
            self.state.rain = v;
        }
        if let Some(v) = state.volume {
            self.state.volume = v;
        }
    }

    /// `daylight`: 0 by night .. 1 by day, from the hour.
    #[must_use]
    pub fn daylight(&self) -> f64 {
        let h = self.state.hour.unwrap_or(15.0);
        if h < 5.0 || h > 20.5 {
            return 0.0;
        }
        if h < 7.0 {
            return (h - 5.0) / 2.0;
        }
        if h > 18.5 {
            return (20.5 - h) / 2.0;
        }
        1.0
    }

    fn random(&mut self) -> f64 {
        (self.random)()
    }

    /// What the 100 ms interval runs ([`Self::advance`] calls it).
    pub fn tick(&mut self) {
        let (Some(master), Some((wind_gain, wind_filter)), Some(rain), Some(hum)) =
            (self.master, self.wind, self.rain, self.hum)
        else {
            return;
        };
        let day = self.daylight();
        let s = self.state;
        let hum_level = self.hum_level;
        let Some(c) = self.context.as_mut() else { return };
        let now = c.current_time();
        let smooth = 0.6;
        c.set_target_at_time(master, Param::Gain, js_max(0.0, js_min(1.0, s.volume)), now, smooth);
        c.set_target_at_time(wind_gain, Param::Gain, 0.015 + 0.25 * s.wind, now, smooth);
        // The wind's pitch wanders, higher in gusts
        c.set_target_at_time(
            wind_filter,
            Param::Frequency,
            320.0 + 500.0 * s.wind + 140.0 * js_sin(now * 0.37) + 90.0 * js_sin(now * 1.13),
            now,
            0.4,
        );
        c.set_target_at_time(rain, Param::Gain, 0.28 * s.rain, now, smooth);
        // Barely there: a city's low murmur, a little more at night
        c.set_target_at_time(hum, Param::Gain, hum_level * (0.4 + 0.6 * (1.0 - day)), now, smooth);
        self.place_spots(now);
        if s.volume <= 0.001 {
            return;
        }

        if let Some(fire) = self.voice(SpotKind::Fire)
            && fire.level > 0.002
            && now >= self.next_crackle
        {
            // Crackles and pops, more the nearer
            let freq = 700.0 + self.random() * 2600.0;
            let length = 0.012 + self.random() * 0.02;
            self.blip(
                freq,
                length,
                fire.level,
                OscillatorType::Square,
                None,
                0.0,
                Some(fire.gain),
            );
            self.next_crackle = now + 0.03 + self.random() * 0.25;
        }

        if s.rain > 0.1 && now >= self.next_tick {
            // Drips on tin
            let freq = 1800.0 + self.random() * 1400.0;
            self.blip(freq, 0.03, 0.05 * s.rain, OscillatorType::Square, None, 0.0, None);
            self.next_tick = now + 0.05 + self.random() * (0.5 / s.rain);
        }
        if day > 0.2 && now >= self.next_bird {
            if self.random() < 1.0 - s.rain {
                self.chirp(day);
            }
            self.next_bird = now + 2.0 + self.random() * 7.0;
        }
        let h = s.hour.unwrap_or(15.0);
        let night = h > 21.0 || h < 4.0;
        if night && s.rain < 0.2 && now >= self.next_cricket {
            self.crickets();
            self.next_cricket = now + 0.8 + self.random() * 1.6;
        }
        if now >= self.next_far {
            if self.next_far > 0.0 {
                self.far_off(night);
            }
            self.next_far = now + 35.0 + self.random() * 80.0;
        }
    }

    /// `blip`: a short tone with a quick fade.
    #[allow(clippy::too_many_arguments)]
    fn blip(
        &mut self,
        freq: f64,
        length: f64,
        gain: f64,
        kind: OscillatorType,
        sweep_to: Option<f64>,
        at: f64,
        out: Option<NodeId>,
    ) {
        let Some(master) = self.master else { return };
        let Some(c) = self.context.as_mut() else { return };
        let t = c.current_time() + at;
        let osc = c.create_oscillator();
        c.set_oscillator_type(osc, kind);
        c.set_value_at_time(osc, Param::Frequency, freq, t);
        // `if (sweepTo)`: 0 and NaN are false
        if let Some(to) = sweep_to
            && to != 0.0
            && !to.is_nan()
        {
            c.linear_ramp_to_value_at_time(osc, Param::Frequency, to, t + length);
        }
        let g = c.create_gain();
        c.set_value_at_time(g, Param::Gain, 0.0, t);
        c.linear_ramp_to_value_at_time(g, Param::Gain, gain, t + js_min(0.01, length * 0.2));
        c.exponential_ramp_to_value_at_time(g, Param::Gain, 0.0001, t + length);
        c.connect(osc, g);
        c.connect(g, out.unwrap_or(master));
        c.start(osc, t);
        c.stop(osc, t + length + 0.02);
        c.release(osc);
        c.release(g);
    }

    fn chirp(&mut self, day: f64) {
        let notes = 2.0 + (self.random() * 4.0).floor();
        let base = 2200.0 + self.random() * 1600.0;
        let mut i = 0.0;
        while i < notes {
            let freq = base * (1.0 + 0.15 * self.random());
            self.blip(
                freq,
                0.06,
                0.025 * day,
                OscillatorType::Square,
                Some(base * 1.3),
                i * 0.11,
                None,
            );
            i += 1.0;
        }
    }

    fn crickets(&mut self) {
        for i in 0..6 {
            self.blip(
                4300.0,
                0.018,
                0.008,
                OscillatorType::Square,
                None,
                f64::from(i) * 0.035,
                None,
            );
        }
    }

    /// `farOff`: something far away, a siren at night, a train horn, a dog.
    fn far_off(&mut self, night: bool) {
        let roll = self.random();
        if night && roll < 0.4 {
            let Some(master) = self.master else { return };
            let Some(c) = self.context.as_mut() else { return };
            // A siren's slow wail, quiet and muffled
            let osc = c.create_oscillator();
            c.set_oscillator_type(osc, OscillatorType::Triangle);
            let t = c.current_time();
            for k in 0..4 {
                let k = f64::from(k);
                c.set_value_at_time(osc, Param::Frequency, 520.0, t + k * 1.6);
                c.linear_ramp_to_value_at_time(osc, Param::Frequency, 760.0, t + k * 1.6 + 0.8);
                c.linear_ramp_to_value_at_time(osc, Param::Frequency, 520.0, t + k * 1.6 + 1.6);
            }
            let lp = c.create_biquad_filter();
            c.set_biquad_type(lp, BiquadFilterType::Lowpass);
            c.set_param_value(lp, Param::Frequency, 900.0);
            let g = c.create_gain();
            c.set_value_at_time(g, Param::Gain, 0.0, t);
            c.linear_ramp_to_value_at_time(g, Param::Gain, 0.025, t + 1.5);
            c.linear_ramp_to_value_at_time(g, Param::Gain, 0.0, t + 6.4);
            c.connect(osc, lp);
            c.connect(lp, g);
            c.connect(g, master);
            c.start(osc, t);
            c.stop(osc, t + 6.5);
            for id in [osc, lp, g] {
                c.release(id);
            }
        } else if roll < 0.75 {
            // A train horn: two notes together, long
            for f in [311.0, 370.0] {
                self.blip(f, 1.6, 0.018, OscillatorType::Sawtooth, None, 0.0, None);
            }
        } else {
            // A dog, twice
            self.blip(420.0, 0.09, 0.03, OscillatorType::Square, Some(260.0), 0.0, None);
            self.blip(400.0, 0.09, 0.03, OscillatorType::Square, Some(240.0), 0.25, None);
        }
    }

    /// `bells`: a bell tower striking, `strikes` slow strokes of one bell
    /// (`Toll`), or a four-note chime first and then the strokes on a
    /// deeper bell (`Chimes`). `level` is the loudness (a tower across the
    /// map is far and quiet), `pan` -1..1 its side (0 by default), `far`
    /// muffles it.
    pub fn bells(&mut self, kind: BellKind, strikes: f64, level: f64, pan: f64, far: bool) {
        if self.context.is_none() || self.master.is_none() || level <= 0.0 {
            return;
        }
        let Some(out) = self.placed(pan, if far { 700.0 } else { 3200.0 }) else {
            return;
        };
        let mut t = 0.0;
        if kind == BellKind::Chimes {
            // A short phrase on the small bells
            for (k, note) in [392.0, 330.0, 349.0, 262.0].into_iter().enumerate() {
                self.strike(note, t + k as f64 * 0.9, level * 0.6, 2.6, out);
            }
            t += 4.6;
        }
        let base = if kind == BellKind::Chimes { 147.0 } else { 196.0 };
        let mut k = 0.0;
        while k < strikes {
            self.strike(base, t + k * 2.4, level, 5.0, out);
            k += 1.0;
        }
        if let Some(c) = self.context.as_mut() {
            c.release(out);
        }
    }

    /// `siren`: an air raid siren winding up and down, the curfew warning
    /// (`Curfew`, three slow wails) or the all clear (`Clear`, one steady
    /// tone).
    pub fn siren(&mut self, kind: SirenKind, level: f64, pan: f64, far: bool) {
        if self.context.is_none() || self.master.is_none() || level <= 0.0 {
            return;
        }
        let Some(out) = self.placed(pan, if far { 900.0 } else { 2400.0 }) else {
            return;
        };
        let Some(c) = self.context.as_mut() else { return };
        let t = c.current_time();
        let osc = c.create_oscillator();
        c.set_oscillator_type(osc, OscillatorType::Sawtooth);
        let g = c.create_gain();
        let end = if kind == SirenKind::Curfew {
            c.set_value_at_time(osc, Param::Frequency, 140.0, t);
            for k in 0..3 {
                let s0 = t + f64::from(k) * 7.0;
                c.linear_ramp_to_value_at_time(osc, Param::Frequency, 620.0, s0 + 3.5);
                c.linear_ramp_to_value_at_time(osc, Param::Frequency, 220.0, s0 + 7.0);
            }
            t + 21.0
        } else {
            c.set_value_at_time(osc, Param::Frequency, 140.0, t);
            c.linear_ramp_to_value_at_time(osc, Param::Frequency, 560.0, t + 4.0);
            c.set_value_at_time(osc, Param::Frequency, 560.0, t + 14.0);
            c.linear_ramp_to_value_at_time(osc, Param::Frequency, 120.0, t + 19.0);
            t + 19.0
        };
        c.set_value_at_time(g, Param::Gain, 0.0, t);
        c.linear_ramp_to_value_at_time(g, Param::Gain, level, t + 2.5);
        c.set_value_at_time(g, Param::Gain, level, end - 3.0);
        c.linear_ramp_to_value_at_time(g, Param::Gain, 0.0, end);
        c.connect(osc, g);
        c.connect(g, out);
        c.start(osc, t);
        c.stop(osc, end + 0.1);
        for id in [osc, g, out] {
            c.release(id);
        }
    }

    /// `placed`: a low-pass into a panner into the master, for one placed
    /// sound; returns the low-pass.
    fn placed(&mut self, pan: f64, cutoff: f64) -> Option<NodeId> {
        let master = self.master?;
        let c = self.context.as_mut()?;
        let lp = c.create_biquad_filter();
        c.set_biquad_type(lp, BiquadFilterType::Lowpass);
        c.set_param_value(lp, Param::Frequency, cutoff);
        let panner = c.create_stereo_panner();
        c.set_param_value(panner, Param::Pan, js_max(-1.0, js_min(1.0, pan)));
        c.connect(lp, panner);
        c.connect(panner, master);
        c.release(panner);
        Some(lp)
    }

    /// `strike`: one stroke of a bell, inharmonic partials, the high ones
    /// dying first.
    fn strike(&mut self, freq: f64, at: f64, level: f64, ring: f64, out: NodeId) {
        let Some(c) = self.context.as_mut() else { return };
        let t = c.current_time() + at;
        let partials: [(f64, f64); 7] = [
            (0.5, 0.5),
            (1.0, 1.0),
            (1.19, 0.45),
            (1.5, 0.35),
            (2.0, 0.5),
            (2.74, 0.22),
            (3.0, 0.15),
        ];
        for (ratio, amp) in partials {
            let osc = c.create_oscillator();
            c.set_oscillator_type(osc, OscillatorType::Sine);
            c.set_param_value(osc, Param::Frequency, freq * ratio);
            let g = c.create_gain();
            let life = ring / (ratio + 0.5).sqrt();
            c.set_value_at_time(g, Param::Gain, 0.0, t);
            c.linear_ramp_to_value_at_time(g, Param::Gain, level * amp * 0.4, t + 0.008);
            c.exponential_ramp_to_value_at_time(g, Param::Gain, 0.0001, t + life);
            c.connect(osc, g);
            c.connect(g, out);
            c.start(osc, t);
            c.stop(osc, t + life + 0.05);
            c.release(osc);
            c.release(g);
        }
    }

    /// `dispose`: stops the interval and closes the context.
    pub fn dispose(&mut self) {
        self.timer = None;
        if let Some(c) = self.context.as_mut() {
            c.trace_note(|| "close".to_string());
        }
        self.context = None;
        self.master = None;
    }
}

/// `loop`: a buffer source looping `buffer` at `rate`, started.
fn looped(c: &mut AudioContext, buffer: &Arc<AudioBuffer>, rate: f64) -> NodeId {
    let source = c.create_buffer_source();
    c.set_buffer(source, buffer.clone());
    c.set_loop(source, true);
    c.set_param_value(source, Param::PlaybackRate, rate);
    c.start(source, 0.0);
    source
}

/// `voice`: a gain into a panner into the master.
fn make_voice(c: &mut AudioContext, master: NodeId) -> Voice {
    let gain = c.create_gain();
    c.set_param_value(gain, Param::Gain, 0.0);
    let pan = c.create_stereo_panner();
    c.connect(gain, pan);
    c.connect(pan, master);
    Voice { gain, pan, level: 0.0 }
}

/// `this.voices.set(kind, voice)`: a Map keeps a key's first place.
fn set_voice(voices: &mut Vec<(SpotKind, Voice)>, kind: SpotKind, voice: Voice) {
    match voices.iter_mut().find(|(k, _)| *k == kind) {
        Some(slot) => slot.1 = voice,
        None => voices.push((kind, voice)),
    }
}
