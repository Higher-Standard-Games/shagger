//! Web Audio's `AudioParam` (W3C Web Audio API, "The AudioParam
//! Interface" and "Computation of Value"): an intrinsic value, a timeline
//! of automation events, and inputs from other nodes added to it, the sum
//! clamped to the nominal range.
//!
//! Event values are kept in `f32` and times in `f64`, as Chromium's
//! `AudioParamTimeline` does. Each frame's value is worked out from the
//! specification's formulas at the frame's time.
//!
//! Not ported (nothing in SHAG's generated audio uses them):
//! `setValueCurveAtTime`, `cancelScheduledValues`,
//! `cancelAndHoldAtTime`. A ramp that follows a `setTargetAtTime` starts
//! from the target event's start (the specification's rule for a target
//! that has not started yet) even when the target has started.

use crate::audio::mixer::RENDER_QUANTUM;

/// Whether a value is worked out for every frame (`"a-rate"`) or once per
/// render quantum (`"k-rate"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutomationRate {
    ARate,
    KRate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum EventKind {
    SetValue,
    LinearRamp,
    ExponentialRamp,
    SetTarget { time_constant: f64 },
}

impl EventKind {
    fn is_ramp(self) -> bool {
        matches!(self, Self::LinearRamp | Self::ExponentialRamp)
    }

    fn same_type(self, other: Self) -> bool {
        std::mem::discriminant(&self) == std::mem::discriminant(&other)
    }
}

#[derive(Debug, Clone, Copy)]
struct Event {
    kind: EventKind,
    time: f64,
    /// The first frame the event is in force at.
    frame: u64,
    value: f32,
    /// A target's start value (the value just before it), once known.
    start: Option<f32>,
    /// A ramp with no event before it ramps from where the param was when
    /// it was scheduled.
    anchor: (f64, f32),
}

/// One automatable value of a node.
#[derive(Debug, Clone)]
pub struct AudioParam {
    pub default_value: f32,
    pub min_value: f32,
    pub max_value: f32,
    pub rate: AutomationRate,
    /// The context's rate, which places events on frames.
    sample_rate: f64,
    /// The `value` attribute's intrinsic value, used before any event.
    intrinsic: f32,
    events: Vec<Event>,
}

impl AudioParam {
    #[must_use]
    pub fn new(default_value: f32, min_value: f32, max_value: f32, rate: AutomationRate, sample_rate: f32) -> Self {
        Self {
            default_value,
            min_value,
            max_value,
            rate,
            sample_rate: f64::from(sample_rate),
            intrinsic: default_value,
            events: Vec::new(),
        }
    }

    /// The `value` setter: the intrinsic value, and a `setValueAtTime` at
    /// the context's current time (as Chromium does).
    pub fn set_value(&mut self, value: f64, now: f64) {
        self.intrinsic = value as f32;
        self.set_value_at_time(value, now);
    }

    pub fn set_value_at_time(&mut self, value: f64, time: f64) {
        self.insert(EventKind::SetValue, value, time.max(0.0), (time, 0.0));
    }

    pub fn linear_ramp_to_value_at_time(&mut self, value: f64, time: f64, now: f64) {
        let anchor = (now, self.value_at(now));
        self.insert(EventKind::LinearRamp, value, time.max(0.0), anchor);
    }

    pub fn exponential_ramp_to_value_at_time(&mut self, value: f64, time: f64, now: f64) {
        let anchor = (now, self.value_at(now));
        self.insert(EventKind::ExponentialRamp, value, time.max(0.0), anchor);
    }

    pub fn set_target_at_time(&mut self, target: f64, time: f64, time_constant: f64) {
        let anchor = (time, 0.0);
        self.insert(EventKind::SetTarget { time_constant }, target, time.max(0.0), anchor);
    }

    /// Whether any automation event is scheduled.
    #[must_use]
    pub fn has_automation(&self) -> bool {
        !self.events.is_empty()
    }

    fn insert(&mut self, kind: EventKind, value: f64, time: f64, anchor: (f64, f32)) {
        let event = Event {
            kind,
            time,
            frame: time_to_frame(time, self.sample_rate),
            value: value as f32,
            start: None,
            anchor,
        };
        // An event of the same type at the same time replaces it; otherwise
        // it goes after the events at its time.
        if let Some(same) = self
            .events
            .iter_mut()
            .find(|e| e.time == time && e.kind.same_type(kind))
        {
            *same = event;
        } else {
            let at = self.events.partition_point(|e| e.time <= time);
            self.events.insert(at, event);
        }
        // Start values after the change may differ.
        for e in &mut self.events {
            if e.time >= time {
                e.start = None;
            }
        }
    }

    /// The automation's value at `time` (inputs not included).
    pub fn value_at(&mut self, time: f64) -> f32 {
        self.value_at_frame(time, time_to_frame(time, self.sample_rate))
    }

    /// The value at `time`, which is frame `frame`: an event is in force
    /// from its first frame on ([`time_to_frame`]).
    fn value_at_frame(&mut self, time: f64, frame: u64) -> f32 {
        let after = self.events.partition_point(|e| e.frame <= frame);
        if after < self.events.len() && self.events[after].kind.is_ramp() {
            let (t0, v0) = if after == 0 {
                self.events[0].anchor
            } else {
                self.end_of(after - 1)
            };
            let e = self.events[after];
            return ramp(e.kind, t0, v0, e.time, e.value, time);
        }
        if after == 0 {
            return self.intrinsic;
        }
        self.value_of(after - 1, time)
    }

    /// Where an event leaves the value, for a ramp after it.
    fn end_of(&mut self, at: usize) -> (f64, f32) {
        let e = self.events[at];
        match e.kind {
            EventKind::SetTarget { .. } => (e.time, self.start_of(at)),
            _ => (e.time, e.value),
        }
    }

    /// The value during event `at`, which has started by `time`.
    fn value_of(&mut self, at: usize, time: f64) -> f32 {
        let e = self.events[at];
        match e.kind {
            EventKind::SetTarget { time_constant } => {
                let v0 = self.start_of(at);
                target_value(v0, e.value, e.time, time_constant, time)
            }
            _ => e.value,
        }
    }

    /// The value just before event `at` starts.
    fn start_of(&mut self, at: usize) -> f32 {
        if let Some(v) = self.events[at].start {
            return v;
        }
        let time = self.events[at].time;
        let v = if at == 0 {
            self.intrinsic
        } else {
            let before = self.events[at - 1];
            match before.kind {
                EventKind::SetTarget { .. } => self.value_of(at - 1, time),
                _ => before.value,
            }
        };
        self.events[at].start = Some(v);
        v
    }

    /// Drops the events that can no longer matter from `time` on, keeping
    /// the one in force (and its start value).
    fn prune(&mut self, frame: u64) {
        let after = self.events.partition_point(|e| e.frame <= frame);
        if after >= 2 {
            let keep = after - 1;
            self.start_of(keep);
            self.events.drain(..keep);
        }
    }

    /// The automation's values for the quantum starting at `frame`, into
    /// `out` (`RENDER_QUANTUM` frames; a k-rate param fills every frame
    /// with the quantum's first value).
    pub fn automation_values(&mut self, frame: u64, sample_rate: f64, out: &mut [f32; RENDER_QUANTUM]) {
        if self.events.is_empty() {
            out.fill(self.intrinsic);
            return;
        }
        let start = frame as f64 / sample_rate;
        self.prune(frame);
        match self.rate {
            AutomationRate::KRate => out.fill(self.value_at_frame(start, frame)),
            AutomationRate::ARate => {
                for (k, v) in out.iter_mut().enumerate() {
                    let at = frame + k as u64;
                    *v = self.value_at_frame(at as f64 / sample_rate, at);
                }
            }
        }
    }

    /// Clamps a computed value to the nominal range.
    #[must_use]
    pub fn clamp(&self, v: f32) -> f32 {
        if v.is_nan() {
            return v;
        }
        v.max(self.min_value).min(self.max_value)
    }
}

/// The first frame at or after `time`: `ceil(time * rate)` after rounding
/// to 1/1024 of a frame, as Chromium's `TimeToSampleFrame` does, so a time
/// made from a frame count (0.3 s at 22050 Hz is 6615.000000000001 frames)
/// lands on that frame.
#[must_use]
pub fn time_to_frame(time: f64, rate: f64) -> u64 {
    let frame = (time * rate * 1024.0).round() / 1024.0;
    frame.ceil().max(0.0) as u64
}

/// `setTargetAtTime`: V1 + (V0 - V1) e^(-(t - T0) / tau).
fn target_value(v0: f32, v1: f32, t0: f64, time_constant: f64, t: f64) -> f32 {
    if time_constant <= 0.0 {
        return v1;
    }
    let v0 = f64::from(v0);
    let v1 = f64::from(v1);
    (v1 + (v0 - v1) * (-(t - t0) / time_constant).exp()) as f32
}

fn ramp(kind: EventKind, t0: f64, v0: f32, t1: f64, v1: f32, t: f64) -> f32 {
    if t >= t1 || t1 <= t0 {
        return v1;
    }
    if t < t0 {
        return v0;
    }
    let x = (t - t0) / (t1 - t0);
    let (a, b) = (f64::from(v0), f64::from(v1));
    match kind {
        EventKind::LinearRamp => (a + (b - a) * x) as f32,
        _ => {
            // Opposite signs or a zero start: hold V0 until the end.
            if a == 0.0 || a * b < 0.0 {
                v0
            } else {
                (a * (b / a).powf(x)) as f32
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param() -> AudioParam {
        AudioParam::new(1.0, f32::MIN, f32::MAX, AutomationRate::ARate, 48_000.0)
    }

    #[test]
    fn linear_and_exponential_ramps_follow_the_spec() {
        let mut p = param();
        p.set_value_at_time(0.0, 1.0);
        p.linear_ramp_to_value_at_time(2.0, 2.0, 0.0);
        p.exponential_ramp_to_value_at_time(0.5, 3.0, 0.0);
        assert_eq!(p.value_at(0.5), 1.0);
        assert_eq!(p.value_at(1.0), 0.0);
        assert_eq!(p.value_at(1.5), 1.0);
        assert_eq!(p.value_at(2.0), 2.0);
        assert!((p.value_at(2.5) - 1.0).abs() < 1e-6);
        assert_eq!(p.value_at(9.0), 0.5);
    }

    #[test]
    fn exponential_ramp_from_zero_holds() {
        let mut p = param();
        p.set_value_at_time(0.0, 0.0);
        p.exponential_ramp_to_value_at_time(1.0, 1.0, 0.0);
        assert_eq!(p.value_at(0.5), 0.0);
        assert_eq!(p.value_at(1.0), 1.0);
    }

    #[test]
    fn targets_chain_from_where_the_last_one_was() {
        let mut p = param();
        p.set_value(0.0, 0.0);
        p.set_target_at_time(1.0, 0.0, 0.5);
        p.set_target_at_time(0.0, 1.0, 0.5);
        let at_one = 1.0 - (-2.0f64).exp();
        assert!((f64::from(p.value_at(1.0)) - at_one).abs() < 1e-6);
        let later = at_one * (-1.0f64).exp();
        assert!((f64::from(p.value_at(1.5)) - later).abs() < 1e-6);
        // Pruning keeps the value.
        p.prune(57_600);
        assert!((f64::from(p.value_at(1.5)) - later).abs() < 1e-6);
    }

    #[test]
    fn same_type_at_the_same_time_replaces() {
        let mut p = param();
        p.set_value_at_time(3.0, 1.0);
        p.set_value_at_time(4.0, 1.0);
        assert_eq!(p.value_at(1.0), 4.0);
        assert_eq!(p.events.len(), 1);
    }
}
