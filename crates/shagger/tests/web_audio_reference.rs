//! SHAGGER's Web Audio stand-in (`audio::synth`) and the sounds of
//! `RetroSfx` and `RetroAmbience` against Chromium's `OfflineAudioContext`
//! (`tools/golden/web_audio.mjs`): node graphs written as op lists both
//! sides replay, SHAG's own sound effects, and two ambience scenes ticked
//! at the same frames.
//!
//! A browser's DSP is not bit for bit with anything (float32 throughout,
//! its own FFT for the wave tables, SIMD sums), so each render is compared
//! with tolerances, per case, on the largest difference of any sample and
//! on the RMS of the difference over the RMS of the reference:
//!
//! | Case | Largest difference | Relative RMS |
//! | --- | --- | --- |
//! | node graphs | [`NODE_MAX`] | [`NODE_RMS`] |
//! | `RetroSfx` sounds | [`SFX_MAX`] | [`SFX_RMS`] |
//! | `RetroAmbience` scenes | [`SCENE_MAX`] | [`SCENE_RMS`] |
//!
//! and in the scenes at most [`SCENE_OUTLIERS`] of the samples more than
//! 1e-3 apart (the rest are within a few float32 roundings).

use std::sync::Arc;

use shagger::audio::mixer::RENDER_QUANTUM;
use shagger::audio::retro_ambience::{AmbienceStatePatch, BellKind, RetroAmbience, SirenKind, SpotKind};
use shagger::audio::retro_sfx::{BURST_DEFAULTS, CRANK_SIREN_LEVEL, HORN_LEVEL, RetroSfx, WHISTLE_LEVEL};
use shagger::audio::synth::audio_context::{AudioBuffer, AudioContext, BiquadFilterType, NodeId, Param};
use shagger::audio::synth::periodic_wave::OscillatorType;
use shagger_shared::js::js_round;
use shagger_shared::json::{self, Value};

const NODE_MAX: f32 = 5e-4;
const NODE_RMS: f64 = 2e-4;
const SFX_MAX: f32 = 2e-4;
const SFX_RMS: f64 = 2e-3;
/// The ambience ends in a 1/64-step quantiser: a difference of 1e-6 at a
/// step's edge is a whole step out. A few samples in a thousand land there.
const SCENE_MAX: f32 = 4.5 / 64.0;
const SCENE_RMS: f64 = 3e-2;
/// The share of samples more than 1e-3 out.
const SCENE_OUTLIERS: f64 = 2e-2;

fn doc() -> Value {
    json::parse(include_str!("golden/web_audio.json")).expect("reference json")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn g<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn n(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn base64(text: &str) -> Vec<u8> {
    let value = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => u32::from(c - b'A'),
            b'a'..=b'z' => u32::from(c - b'a') + 26,
            b'0'..=b'9' => u32::from(c - b'0') + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("base64"),
        }
    };
    let bytes: Vec<u8> = text.bytes().filter(|&c| c != b'=').collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            acc |= value(c) << (18 - 6 * i);
        }
        let take = chunk.len() - 1;
        for i in 0..take {
            out.push((acc >> (16 - 8 * i)) as u8);
        }
    }
    out
}

/// The reference's left and right.
fn reference(case: &Value) -> [Vec<f32>; 2] {
    let chans: Vec<Vec<f32>> = arr(g(case, "channels"))
        .iter()
        .map(|c| {
            base64(s(c))
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        })
        .collect();
    let right = chans.get(1).cloned().unwrap_or_else(|| chans[0].clone());
    [chans[0].clone(), right]
}

fn xorshift(start: u32) -> impl FnMut() -> f64 + Send {
    let mut seed = start;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed) / 4_294_967_296.0
    }
}

fn render(frames: usize, mut quantum: impl FnMut(&mut [f32; RENDER_QUANTUM * 2])) -> [Vec<f32>; 2] {
    let mut out = [Vec::with_capacity(frames), Vec::with_capacity(frames)];
    let mut q = [0.0f32; RENDER_QUANTUM * 2];
    while out[0].len() < frames {
        quantum(&mut q);
        for k in 0..RENDER_QUANTUM {
            out[0].push(q[k * 2]);
            out[1].push(q[k * 2 + 1]);
        }
    }
    out[0].truncate(frames);
    out[1].truncate(frames);
    out
}

/// (largest difference, RMS of the difference over the reference's RMS,
/// share of samples more than 1e-3 apart).
fn difference(got: &[Vec<f32>; 2], want: &[Vec<f32>; 2]) -> (f32, f64, f64) {
    let mut max = 0.0f32;
    let (mut err, mut power) = (0.0f64, 0.0f64);
    let mut outliers = 0usize;
    for c in 0..2 {
        assert_eq!(got[c].len(), want[c].len());
        for (a, b) in got[c].iter().zip(&want[c]) {
            max = max.max((a - b).abs());
            if (a - b).abs() > 1e-3 {
                outliers += 1;
            }
            err += f64::from(a - b).powi(2);
            power += f64::from(*b).powi(2);
        }
    }
    let samples = (got[0].len() + got[1].len()).max(1) as f64;
    (max, (err / power.max(1e-30)).sqrt(), outliers as f64 / samples)
}

fn check(what: &str, got: &[Vec<f32>; 2], want: &[Vec<f32>; 2], max: f32, rms: f64, report: &mut Vec<String>) {
    let (m, r, o) = difference(got, want);
    report.push(format!(
        "{what}: largest {m:.3e}, relative rms {r:.3e}, outliers {o:.2e}"
    ));
    assert!(
        m <= max && r <= rms,
        "{what}: largest difference {m:e}, relative rms {r:e}"
    );
    if max > 1e-3 {
        assert!(o <= SCENE_OUTLIERS, "{what}: {o:e} of the samples more than 1e-3 out");
    }
}

fn param(name: &str) -> Param {
    match name {
        "frequency" => Param::Frequency,
        "detune" => Param::Detune,
        "gain" => Param::Gain,
        "Q" => Param::Q,
        "pan" => Param::Pan,
        "playbackRate" => Param::PlaybackRate,
        other => panic!("param {other}"),
    }
}

fn biquad_type(name: &str) -> BiquadFilterType {
    match name {
        "lowpass" => BiquadFilterType::Lowpass,
        "highpass" => BiquadFilterType::Highpass,
        "bandpass" => BiquadFilterType::Bandpass,
        "lowshelf" => BiquadFilterType::Lowshelf,
        "highshelf" => BiquadFilterType::Highshelf,
        "peaking" => BiquadFilterType::Peaking,
        "notch" => BiquadFilterType::Notch,
        "allpass" => BiquadFilterType::Allpass,
        other => panic!("biquad {other}"),
    }
}

fn osc_type(name: &str) -> OscillatorType {
    match name {
        "sine" => OscillatorType::Sine,
        "square" => OscillatorType::Square,
        "sawtooth" => OscillatorType::Sawtooth,
        "triangle" => OscillatorType::Triangle,
        other => panic!("oscillator {other}"),
    }
}

fn replay(ctx: &mut AudioContext, ops: &[Value]) {
    let mut nodes: Vec<(i64, NodeId)> = vec![(0, ctx.destination())];
    let mut buffers: Vec<(i64, Arc<AudioBuffer>)> = Vec::new();
    let id = |nodes: &[(i64, NodeId)], v: &Value| -> NodeId {
        let k = n(v) as i64;
        nodes.iter().find(|(i, _)| *i == k).expect("node").1
    };
    for op in ops {
        let op = arr(op);
        let k = n(&op[1]) as i64;
        match s(&op[0]) {
            "osc" => nodes.push((k, ctx.create_oscillator())),
            "gain" => nodes.push((k, ctx.create_gain())),
            "biquad" => nodes.push((k, ctx.create_biquad_filter())),
            "source" => nodes.push((k, ctx.create_buffer_source())),
            "panner" => nodes.push((k, ctx.create_stereo_panner())),
            "shaper" => nodes.push((k, ctx.create_wave_shaper())),
            "type" => {
                let node = id(&nodes, &op[1]);
                let name = s(&op[2]);
                if name.ends_with("pass") || name.ends_with("shelf") || name == "peaking" || name == "notch" {
                    ctx.set_biquad_type(node, biquad_type(name));
                } else {
                    ctx.set_oscillator_type(node, osc_type(name));
                }
            }
            "value" => ctx.set_param_value(id(&nodes, &op[1]), param(s(&op[2])), n(&op[3])),
            "set" => ctx.set_value_at_time(id(&nodes, &op[1]), param(s(&op[2])), n(&op[3]), n(&op[4])),
            "linear" => ctx.linear_ramp_to_value_at_time(id(&nodes, &op[1]), param(s(&op[2])), n(&op[3]), n(&op[4])),
            "exp" => {
                ctx.exponential_ramp_to_value_at_time(id(&nodes, &op[1]), param(s(&op[2])), n(&op[3]), n(&op[4]));
            }
            "target" => ctx.set_target_at_time(id(&nodes, &op[1]), param(s(&op[2])), n(&op[3]), n(&op[4]), n(&op[5])),
            "connect" => {
                let (a, b) = (id(&nodes, &op[1]), id(&nodes, &op[2]));
                ctx.connect(a, b);
            }
            "connectParam" => {
                let (a, b) = (id(&nodes, &op[1]), id(&nodes, &op[2]));
                ctx.connect_param(a, b, param(s(&op[3])));
            }
            "start" => ctx.start(id(&nodes, &op[1]), n(&op[2])),
            "stop" => ctx.stop(id(&nodes, &op[1]), n(&op[2])),
            "noise" => {
                let mut r = xorshift(n(&op[2]) as u32);
                let mut buffer = AudioBuffer::new(1, n(&op[3]) as usize, n(&op[4]) as f32);
                for v in buffer.channel_data_mut(0) {
                    *v = (r() * 2.0 - 1.0) as f32;
                }
                buffers.push((k, Arc::new(buffer)));
            }
            "buffer" => {
                let b = n(&op[2]) as i64;
                let buffer = buffers.iter().find(|(i, _)| *i == b).expect("buffer").1.clone();
                ctx.set_buffer(id(&nodes, &op[1]), buffer);
            }
            "loop" => ctx.set_loop(id(&nodes, &op[1]), op[2].as_bool().expect("loop")),
            "curve" => {
                let curve = (0..1024)
                    .map(|i| (js_round(((f64::from(i) / 1023.0) * 2.0 - 1.0) * 64.0) / 64.0) as f32)
                    .collect();
                ctx.set_curve(id(&nodes, &op[1]), curve);
            }
            other => panic!("op {other}"),
        }
    }
}

#[test]
fn node_graphs_match_chromium() {
    let doc = doc();
    let mut report = Vec::new();
    for case in arr(g(&doc, "nodes")) {
        let mut ctx = AudioContext::new(n(g(case, "rate")) as f32);
        replay(&mut ctx, arr(g(case, "ops")));
        let got = render(n(g(case, "frames")) as usize, |q| ctx.render_quantum(q));
        check(
            s(g(case, "name")),
            &got,
            &reference(case),
            NODE_MAX,
            NODE_RMS,
            &mut report,
        );
    }
    eprintln!("{}", report.join("\n"));
}

#[test]
fn retro_sfx_sounds_match_chromium() {
    let doc = doc();
    let mut report = Vec::new();
    for case in arr(g(&doc, "sfx")) {
        let rate = n(g(case, "rate")) as f32;
        let mut sfx = RetroSfx::new(rate, Box::new(xorshift(n(g(case, "seed")) as u32)));
        let args: Vec<f64> = arr(g(case, "args")).iter().map(n).collect();
        let call = s(g(case, "call"));
        match call {
            "sfxPowerDown" => sfx.sfx_power_down(),
            "sfxBurst" => {
                let (l, v, p) = if args.is_empty() {
                    BURST_DEFAULTS
                } else {
                    (args[0], args[1], args[2])
                };
                sfx.sfx_burst(l, v, p);
            }
            "sfxClick" => sfx.sfx_click(),
            "sfxWhistle" => sfx.sfx_whistle(args.first().copied().unwrap_or(WHISTLE_LEVEL)),
            "sfxCrankSiren" => sfx.sfx_crank_siren(args.first().copied().unwrap_or(CRANK_SIREN_LEVEL)),
            "sfxHorn" => sfx.sfx_horn(args.first().copied().unwrap_or(HORN_LEVEL)),
            other => panic!("call {other}"),
        }
        let got = render(n(g(case, "frames")) as usize, |q| sfx.render_quantum(q));
        check(
            &format!("{call} {args:?}"),
            &got,
            &reference(case),
            SFX_MAX,
            SFX_RMS,
            &mut report,
        );
    }
    eprintln!("{}", report.join("\n"));
}

fn apply(amb: &mut RetroAmbience, call: &Value) {
    let call = arr(call);
    let num = |i: usize| n(&call[i]);
    match s(&call[0]) {
        "set" => {
            let p = &call[1];
            amb.set(AmbienceStatePatch {
                hour: p.get("hour").map(|v| v.as_f64()),
                wind: p.get("wind").map(n),
                rain: p.get("rain").map(n),
                volume: p.get("volume").map(n),
            });
        }
        "spot" => {
            let kind = match s(&call[1]) {
                "generator" => SpotKind::Generator,
                "fire" => SpotKind::Fire,
                _ => SpotKind::Water,
            };
            amb.add_spot(kind, num(2), num(3), num(4));
        }
        "listener" => amb.set_listener(num(1), num(2), num(3), num(4), num(5), num(6)),
        "bells" => {
            let kind = if s(&call[1]) == "toll" {
                BellKind::Toll
            } else {
                BellKind::Chimes
            };
            amb.bells(kind, num(2), num(3), num(4), call[5].as_bool().expect("far"));
        }
        "siren" => {
            let kind = if s(&call[1]) == "curfew" {
                SirenKind::Curfew
            } else {
                SirenKind::Clear
            };
            amb.siren(kind, num(2), num(3), call[4].as_bool().expect("far"));
        }
        "tick" => amb.tick(),
        other => panic!("call {other}"),
    }
}

#[test]
fn retro_ambience_scenes_match_chromium() {
    let doc = doc();
    let mut report = Vec::new();
    for case in arr(g(&doc, "scenes")) {
        let rate = n(g(case, "rate")) as f32;
        let frames = n(g(case, "frames")) as usize;
        let mut amb = RetroAmbience::new(rate, Box::new(xorshift(n(g(case, "seed")) as u32)));
        for call in arr(g(case, "setup")) {
            apply(&mut amb, call);
        }
        amb.start();
        let mut got = [Vec::new(), Vec::new()];
        let mut q = [0.0f32; RENDER_QUANTUM * 2];
        let mut frame = 0;
        let mut steps = arr(g(case, "steps")).iter().peekable();
        while frame < frames {
            while let Some(step) = steps.peek()
                && n(g(step, "frame")) as usize == frame
            {
                for call in arr(g(step, "calls")) {
                    apply(&mut amb, call);
                }
                steps.next();
            }
            amb.render_quantum(&mut q);
            for k in 0..RENDER_QUANTUM {
                got[0].push(q[k * 2]);
                got[1].push(q[k * 2 + 1]);
            }
            frame += RENDER_QUANTUM;
        }
        check(
            s(g(case, "name")),
            &got,
            &reference(case),
            SCENE_MAX,
            SCENE_RMS,
            &mut report,
        );
    }
    eprintln!("{}", report.join("\n"));
}
