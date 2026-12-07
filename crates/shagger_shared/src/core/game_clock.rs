//! Port of SHAG `src/engine/core/GameClock.ts`: a virtual 24-hour day and
//! night cycle.
//!
//! - Configurable day length (default: 3 minutes real time = 24 hours game
//!   time)
//! - Day counting
//! - Time-based events
//! - Pause and resume
//!
//! What changed:
//! - No singleton (`GameClock.getInstance`): a game owns its clock
//!   ([`GameClock::new`]) and hands it to what reads it.
//! - Events are a [`ClockEvent`] (its [`ClockEvent::name`] is the
//!   TypeScript's event string) given to listeners added with
//!   [`GameClock::on`], which returns the id [`GameClock::off`] takes, in
//!   place of the callback's identity.
//! - `devLog` lines are left out.
//! - Days, hours and minutes stay `f64`, as JavaScript numbers, so a save
//!   or a scripted hour gives the same clock bit for bit.

// The comparisons are the TypeScript's, NaN included (`!(a..b).contains`
// is true for NaN where `x < a || x >= b` is false).
#![allow(clippy::manual_range_contains)]

use crate::js::js_number_to_string;

/// A listener of [`GameClock::on`].
type ClockListener = Box<dyn FnMut(&ClockEvent)>;

/// `TimePeriod`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimePeriod {
    /// 0:00 - 5:00
    Night,
    /// 5:00 - 7:00
    Dawn,
    /// 7:00 - 12:00
    Morning,
    /// 12:00 - 17:00
    Afternoon,
    /// 17:00 - 19:00
    Dusk,
    /// 19:00 - 24:00
    Evening,
}

impl TimePeriod {
    /// The TypeScript's string for the period (`"night"`, `"dawn"`, ...).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Night => "night",
            Self::Dawn => "dawn",
            Self::Morning => "morning",
            Self::Afternoon => "afternoon",
            Self::Dusk => "dusk",
            Self::Evening => "evening",
        }
    }
}

/// `TimeOfDay`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeOfDay {
    /// 0-23
    pub hour: f64,
    /// 0-59
    pub minute: f64,
    /// 0-1439 (total minutes in the day)
    pub total_minutes: f64,
    /// 0-1 (0 = midnight, 0.5 = noon)
    pub normalized: f64,
    pub period: TimePeriod,
    /// 0-1 progress through the current period
    pub period_progress: f64,
}

/// `GameClockConfig`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GameClockConfig {
    /// Real seconds for one full day cycle.
    pub day_length_seconds: f64,
    /// Starting hour (0-23), 8 (8 AM) when left out.
    pub start_hour: Option<f64>,
    /// Starting day number, 1 when left out.
    pub start_day: Option<f64>,
}

/// `ScheduledEvent`.
pub struct ScheduledEvent {
    pub id: String,
    pub hour: f64,
    pub minute: Option<f64>,
    pub callback: Box<dyn FnMut()>,
    pub recurring: bool,
    pub last_triggered_day: Option<f64>,
}

impl std::fmt::Debug for ScheduledEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScheduledEvent")
            .field("id", &self.id)
            .field("hour", &self.hour)
            .field("minute", &self.minute)
            .field("recurring", &self.recurring)
            .field("last_triggered_day", &self.last_triggered_day)
            .finish_non_exhaustive()
    }
}

/// What the clock tells its listeners: the TypeScript's `(event, data)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClockEvent {
    /// `"day_changed"`, `{ day }`.
    DayChanged { day: f64 },
    /// `"period_changed"`, `{ from, to, time }`.
    PeriodChanged {
        from: Option<TimePeriod>,
        to: TimePeriod,
        time: TimeOfDay,
    },
    /// `"time_update"`, every update.
    TimeUpdate(TimeOfDay),
    /// `"time_set"`.
    TimeSet(TimeOfDay),
    /// `"paused"`.
    Paused,
    /// `"resumed"`.
    Resumed,
    /// `"speed_changed"`, `{ dayLengthSeconds }`.
    SpeedChanged { day_length_seconds: f64 },
    /// `"reset"`.
    Reset,
}

impl ClockEvent {
    /// The TypeScript's event string.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::DayChanged { .. } => "day_changed",
            Self::PeriodChanged { .. } => "period_changed",
            Self::TimeUpdate(_) => "time_update",
            Self::TimeSet(_) => "time_set",
            Self::Paused => "paused",
            Self::Resumed => "resumed",
            Self::SpeedChanged { .. } => "speed_changed",
            Self::Reset => "reset",
        }
    }
}

/// `getSaveData()`, and what `loadSaveData` reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GameClockSaveData {
    pub current_time_normalized: f64,
    pub current_day: f64,
    /// Kept when left out (or 0, as the TypeScript tests it for truth).
    pub day_length_seconds: Option<f64>,
}

/// A listener's id, from [`GameClock::on`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClockListenerId(u64);

/// `TIME_PERIODS`: period, start hour, end hour.
const TIME_PERIODS: [(TimePeriod, f64, f64); 6] = [
    (TimePeriod::Night, 0.0, 5.0),
    (TimePeriod::Dawn, 5.0, 7.0),
    (TimePeriod::Morning, 7.0, 12.0),
    (TimePeriod::Afternoon, 12.0, 17.0),
    (TimePeriod::Dusk, 17.0, 19.0),
    (TimePeriod::Evening, 19.0, 24.0),
];

/// `GameClock`.
pub struct GameClock {
    day_length_seconds: f64,
    current_time_normalized: f64,
    current_day: f64,
    is_paused: bool,
    /// A `Map` in the TypeScript: kept in insertion order, an id set again
    /// keeps its place.
    scheduled_events: Vec<ScheduledEvent>,
    last_period: Option<TimePeriod>,
    event_listeners: Vec<(ClockListenerId, ClockListener)>,
    next_listener: u64,
}

impl std::fmt::Debug for GameClock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GameClock")
            .field("day_length_seconds", &self.day_length_seconds)
            .field("current_time_normalized", &self.current_time_normalized)
            .field("current_day", &self.current_day)
            .field("is_paused", &self.is_paused)
            .field("scheduled_events", &self.scheduled_events)
            .field("last_period", &self.last_period)
            .finish_non_exhaustive()
    }
}

impl Default for GameClock {
    fn default() -> Self {
        Self::new()
    }
}

/// `n.toString().padStart(2, "0")`.
fn pad2(n: f64) -> String {
    format!("{:0>2}", js_number_to_string(n))
}

impl GameClock {
    /// A clock as `getInstance` first makes it: a 3-minute day at midnight
    /// of day 1, not yet initialised.
    #[must_use]
    pub fn new() -> Self {
        Self {
            day_length_seconds: 180.0,
            current_time_normalized: 0.0,
            current_day: 1.0,
            is_paused: false,
            scheduled_events: Vec::new(),
            last_period: None,
            event_listeners: Vec::new(),
            next_listener: 0,
        }
    }

    /// `init`: set up the clock. With `preserve_time`, only the day length
    /// is set and the time and day are kept (loading a save).
    pub fn init(&mut self, config: &GameClockConfig, preserve_time: bool) {
        self.day_length_seconds = config.day_length_seconds;
        if !preserve_time {
            self.current_day = config.start_day.unwrap_or(1.0);
            let start_hour = config.start_hour.unwrap_or(8.0);
            self.current_time_normalized = start_hour / 24.0;
        }
        self.last_period = Some(self.get_time_of_day().period);
    }

    /// `update`: advance by `delta_time` seconds. Call every frame.
    pub fn update(&mut self, delta_time: f64) {
        if self.is_paused {
            return;
        }
        let day_progress = delta_time / self.day_length_seconds;
        let previous_time = self.current_time_normalized;
        self.current_time_normalized += day_progress;

        if self.current_time_normalized >= 1.0 {
            self.current_time_normalized -= 1.0;
            self.current_day += 1.0;
            self.emit(&ClockEvent::DayChanged { day: self.current_day });
        }

        let current_period = self.get_time_of_day().period;
        if Some(current_period) != self.last_period {
            let event = ClockEvent::PeriodChanged {
                from: self.last_period,
                to: current_period,
                time: self.get_time_of_day(),
            };
            self.emit(&event);
            self.last_period = Some(current_period);
        }

        self.check_scheduled_events(previous_time);

        let time = self.get_time_of_day();
        self.emit(&ClockEvent::TimeUpdate(time));
    }

    /// `getTimeOfDay`.
    #[must_use]
    pub fn get_time_of_day(&self) -> TimeOfDay {
        let total_minutes = (self.current_time_normalized * 1440.0).floor();
        let hour = (total_minutes / 60.0).floor();
        let minute = total_minutes % 60.0;

        let mut period = TimePeriod::Night;
        let mut period_progress = 0.0;
        for (p, start, end) in TIME_PERIODS {
            if hour >= start && hour < end {
                period = p;
                let period_length = end - start;
                let hour_in_period = hour - start + minute / 60.0;
                period_progress = hour_in_period / period_length;
                break;
            }
        }

        TimeOfDay {
            hour,
            minute,
            total_minutes,
            normalized: self.current_time_normalized,
            period,
            period_progress,
        }
    }

    /// `getCurrentDay`.
    #[must_use]
    pub const fn get_current_day(&self) -> f64 {
        self.current_day
    }

    /// `formatTime`: "14:30".
    #[must_use]
    pub fn format_time(&self) -> String {
        let time = self.get_time_of_day();
        format!("{}:{}", pad2(time.hour), pad2(time.minute))
    }

    /// `formatTime12h`: "2:30 PM".
    #[must_use]
    pub fn format_time_12h(&self) -> String {
        let time = self.get_time_of_day();
        let h = time.hour % 12.0;
        // `time.hour % 12 || 12`: 0, -0 and NaN are falsy.
        let hour12 = if h == 0.0 || h.is_nan() { 12.0 } else { h };
        let ampm = if time.hour < 12.0 { "AM" } else { "PM" };
        format!("{}:{} {ampm}", js_number_to_string(hour12), pad2(time.minute))
    }

    /// `isDaytime`: 6 AM to 6 PM.
    #[must_use]
    pub fn is_daytime(&self) -> bool {
        let hour = self.get_time_of_day().hour;
        hour >= 6.0 && hour < 18.0
    }

    /// `isNighttime`.
    #[must_use]
    pub fn is_nighttime(&self) -> bool {
        !self.is_daytime()
    }

    /// `getSunPosition`: 0 at sunrise, 0.5 at noon, 1 at sunset; -1 at
    /// night.
    #[must_use]
    pub fn get_sun_position(&self) -> f64 {
        let hour = self.get_time_of_day().hour + self.get_time_of_day().minute / 60.0;
        if hour < 6.0 || hour >= 18.0 {
            return -1.0;
        }
        (hour - 6.0) / 12.0
    }

    /// `getMoonPosition`: 0 at moonrise, 0.5 at midnight, 1 at moonset; -1
    /// by day.
    #[must_use]
    pub fn get_moon_position(&self) -> f64 {
        let hour = self.get_time_of_day().hour + self.get_time_of_day().minute / 60.0;
        if hour >= 6.0 && hour < 18.0 {
            return -1.0;
        }
        if hour >= 18.0 {
            (hour - 18.0) / 12.0
        } else {
            (hour + 6.0) / 12.0
        }
    }

    /// `setTime(hour, minute = 0)`.
    pub fn set_time(&mut self, hour: f64, minute: f64) {
        self.current_time_normalized = (hour + minute / 60.0) / 24.0;
        let time = self.get_time_of_day();
        self.last_period = Some(time.period);
        self.emit(&ClockEvent::TimeSet(time));
    }

    /// `setDay`.
    pub fn set_day(&mut self, day: f64) {
        self.current_day = day;
        self.emit(&ClockEvent::DayChanged { day });
    }

    /// `scheduleEvent`: an event with an id already scheduled replaces it,
    /// in its place.
    pub fn schedule_event(&mut self, event: ScheduledEvent) {
        if let Some(known) = self.scheduled_events.iter_mut().find(|e| e.id == event.id) {
            *known = event;
        } else {
            self.scheduled_events.push(event);
        }
    }

    /// `removeScheduledEvent`.
    pub fn remove_scheduled_event(&mut self, id: &str) {
        self.scheduled_events.retain(|e| e.id != id);
    }

    /// The scheduled events, in the order they run.
    #[must_use]
    pub fn scheduled_events(&self) -> &[ScheduledEvent] {
        &self.scheduled_events
    }

    /// `checkScheduledEvents`.
    fn check_scheduled_events(&mut self, previous_time: f64) {
        let current_time = self.current_time_normalized;
        let mut i = 0;
        while i < self.scheduled_events.len() {
            let event = &mut self.scheduled_events[i];
            let event_time = (event.hour + event.minute.unwrap_or(0.0) / 60.0) / 24.0;
            let crossed = previous_time < event_time && current_time >= event_time;
            let crossed_midnight =
                previous_time > current_time && (previous_time < event_time || current_time >= event_time);
            if (crossed || crossed_midnight) && event.last_triggered_day != Some(self.current_day) {
                (event.callback)();
                event.last_triggered_day = Some(self.current_day);
                if !event.recurring {
                    self.scheduled_events.remove(i);
                    continue;
                }
            }
            i += 1;
        }
    }

    /// `pause`.
    pub fn pause(&mut self) {
        self.is_paused = true;
        self.emit(&ClockEvent::Paused);
    }

    /// `resume`.
    pub fn resume(&mut self) {
        self.is_paused = false;
        self.emit(&ClockEvent::Resumed);
    }

    /// `isPausedState`.
    #[must_use]
    pub const fn is_paused_state(&self) -> bool {
        self.is_paused
    }

    /// `getDayLengthSeconds`.
    #[must_use]
    pub const fn get_day_length_seconds(&self) -> f64 {
        self.day_length_seconds
    }

    /// `setDayLengthSeconds`: changes the time's speed.
    pub fn set_day_length_seconds(&mut self, seconds: f64) {
        self.day_length_seconds = seconds;
        self.emit(&ClockEvent::SpeedChanged {
            day_length_seconds: seconds,
        });
    }

    /// `getTimeSpeed`: against the default 3-minute day.
    #[must_use]
    pub fn get_time_speed(&self) -> f64 {
        180.0 / self.day_length_seconds
    }

    /// `reset`: 8 AM of day 1, running, nothing scheduled.
    pub fn reset(&mut self) {
        self.current_time_normalized = 8.0 / 24.0;
        self.current_day = 1.0;
        self.is_paused = false;
        self.scheduled_events.clear();
        self.last_period = Some(self.get_time_of_day().period);
        self.emit(&ClockEvent::Reset);
    }

    /// `getSaveData`.
    #[must_use]
    pub const fn get_save_data(&self) -> GameClockSaveData {
        GameClockSaveData {
            current_time_normalized: self.current_time_normalized,
            current_day: self.current_day,
            day_length_seconds: Some(self.day_length_seconds),
        }
    }

    /// `loadSaveData`.
    pub fn load_save_data(&mut self, data: &GameClockSaveData) {
        self.current_time_normalized = data.current_time_normalized;
        self.current_day = data.current_day;
        if let Some(length) = data.day_length_seconds.filter(|l| *l != 0.0 && !l.is_nan()) {
            self.day_length_seconds = length;
        }
        self.last_period = Some(self.get_time_of_day().period);
    }

    /// `on`: subscribe to clock events.
    pub fn on(&mut self, callback: impl FnMut(&ClockEvent) + 'static) -> ClockListenerId {
        let id = ClockListenerId(self.next_listener);
        self.next_listener += 1;
        self.event_listeners.push((id, Box::new(callback)));
        id
    }

    /// `off`: unsubscribe.
    pub fn off(&mut self, id: ClockListenerId) {
        if let Some(index) = self.event_listeners.iter().position(|(known, _)| *known == id) {
            drop(self.event_listeners.remove(index));
        }
    }

    fn emit(&mut self, event: &ClockEvent) {
        for (_, callback) in &mut self.event_listeners {
            callback(event);
        }
    }
}
