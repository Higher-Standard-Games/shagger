//! Fixed simulation steps from variable frame times.
//!
//! No SHAG source: SHAG's client steps its prediction from the server's
//! ticks. For a game that simulates locally at a fixed rate whatever the
//! display does. Adapted from SHAGR's `time::FixedClock` (Higher Standard
//! Games, MIT).

/// How many fixed steps each frame should run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedClock {
    step: f32,
    accumulator: f32,
    max_frame: f32,
}

impl FixedClock {
    /// The longest frame counted, in seconds: after a stall (a hidden tab,
    /// a breakpoint) the simulation runs at most this far ahead.
    pub const DEFAULT_MAX_FRAME: f32 = 0.1;

    /// A clock stepping `hz` times a second.
    ///
    /// # Panics
    /// When `hz` is 0.
    #[must_use]
    pub fn new(hz: u32) -> Self {
        assert!(hz > 0, "a fixed clock needs a positive rate");
        #[expect(clippy::cast_precision_loss, reason = "rates are small")]
        let step = 1.0 / hz as f32;
        Self {
            step,
            accumulator: 0.0,
            max_frame: Self::DEFAULT_MAX_FRAME,
        }
    }

    /// The same clock counting frames of at most `seconds`.
    #[must_use]
    pub fn with_max_frame(mut self, seconds: f32) -> Self {
        if seconds.is_finite() && seconds > 0.0 {
            self.max_frame = seconds;
        }
        self
    }

    /// One step's length in seconds.
    #[must_use]
    pub fn step(&self) -> f32 {
        self.step
    }

    /// Drops the time not yet stepped.
    pub fn reset(&mut self) {
        self.accumulator = 0.0;
    }

    /// How far the time not yet stepped is into the next step, from 0 to 1,
    /// for drawing between two simulated states.
    #[must_use]
    pub fn alpha(&self) -> f32 {
        (self.accumulator / self.step).clamp(0.0, 1.0)
    }

    /// Adds a frame of `elapsed` seconds and returns how many steps to run.
    /// A negative or non-finite time adds nothing.
    pub fn advance(&mut self, elapsed: f32) -> u32 {
        if !elapsed.is_finite() || elapsed < 0.0 {
            return 0;
        }
        self.accumulator += elapsed.min(self.max_frame);
        // A hair of slack, so that 1/60 s frames at 60 Hz never leave a
        // step behind to rounding.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative and bounded by max_frame / step"
        )]
        let steps = ((self.accumulator + 1e-6) / self.step).floor() as u32;
        #[expect(clippy::cast_precision_loss, reason = "steps are few")]
        let used = steps as f32 * self.step;
        self.accumulator = (self.accumulator - used).max(0.0);
        steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_display_rate_does_not_change_simulated_time() {
        for fps in [30_u32, 60, 75, 120, 144] {
            let mut clock = FixedClock::new(60);
            #[expect(clippy::cast_precision_loss, reason = "small")]
            let frame = 1.0 / fps as f32;
            let steps: u32 = (0..fps * 10).map(|_| clock.advance(frame)).sum();
            assert!((599..=600).contains(&steps), "{fps} fps gave {steps} steps");
        }
    }

    #[test]
    fn a_stall_runs_at_most_the_longest_frame() {
        let mut clock = FixedClock::new(60);
        assert_eq!(clock.advance(120.0), 6);
        assert_eq!(clock.advance(f32::NAN), 0);
        assert_eq!(clock.advance(-1.0), 0);
        let mut clock = FixedClock::new(60).with_max_frame(0.5);
        assert_eq!(clock.advance(120.0), 30);
    }

    #[test]
    fn alpha_is_the_part_of_a_step_left_over() {
        let mut clock = FixedClock::new(10).with_max_frame(1.0);
        assert_eq!(clock.advance(0.25), 2);
        assert!((clock.alpha() - 0.5).abs() < 1e-4);
        clock.reset();
        assert_eq!(clock.alpha(), 0.0);
    }
}
