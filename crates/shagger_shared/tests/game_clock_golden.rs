//! SHAG's `GameClock` against golden vectors from the TypeScript
//! (`tools/golden/game_clock.mjs`): scripted runs of every call, with each
//! event, scheduled callback and reading compared bit for bit.

mod common;

use std::cell::RefCell;
use std::rc::Rc;

use common::{f, s};
use shagger_shared::core::game_clock::{
    ClockEvent, GameClock, GameClockConfig, GameClockSaveData, ScheduledEvent, TimeOfDay, TimePeriod,
};
use shagger_shared::json::{self, Value};

/// An event or callback: its name and data as strings.
type Logged = (String, Vec<String>);

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn g<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

fn opt(v: &Value) -> Option<f64> {
    if matches!(v, Value::Null) { None } else { Some(f(v)) }
}

fn boolean(v: &Value) -> bool {
    matches!(v, Value::Bool(true))
}

fn hex(x: f64) -> String {
    if x.is_nan() {
        "nan".to_owned()
    } else {
        format!("{:016x}", x.to_bits())
    }
}

fn period(p: Option<TimePeriod>) -> String {
    p.map_or("null", TimePeriod::as_str).to_owned()
}

fn time(t: &TimeOfDay) -> Vec<String> {
    vec![
        hex(t.hour),
        hex(t.minute),
        hex(t.total_minutes),
        hex(t.normalized),
        t.period.as_str().to_owned(),
        hex(t.period_progress),
    ]
}

/// A golden value flattened to strings, nulls as "null".
fn strings(v: &Value) -> Vec<String> {
    match v {
        Value::Array(items) => items.iter().flat_map(strings).collect(),
        Value::String(text) => vec![text.clone()],
        Value::Null => vec!["null".to_owned()],
        other => vec![format!("{other:?}")],
    }
}

fn event(e: &ClockEvent) -> (String, Vec<String>) {
    let data = match e {
        ClockEvent::DayChanged { day } => vec![hex(*day)],
        ClockEvent::PeriodChanged { from, to, time: t } => {
            let mut d = vec![period(*from), to.as_str().to_owned()];
            d.extend(time(t));
            d
        }
        ClockEvent::TimeUpdate(t) | ClockEvent::TimeSet(t) => time(t),
        ClockEvent::SpeedChanged { day_length_seconds } => vec![hex(*day_length_seconds)],
        ClockEvent::Paused | ClockEvent::Resumed | ClockEvent::Reset => vec![],
    };
    (e.name().to_owned(), data)
}

#[test]
fn game_clock_matches_shag() {
    let doc = json::parse(include_str!("golden/game_clock.json")).expect("golden json");
    let mut steps_checked = 0;
    for run in arr(g(&doc, "runs")) {
        let log: Rc<RefCell<Vec<Logged>>> = Rc::default();
        let mut clock = GameClock::new();
        let sink = log.clone();
        clock.on(move |e| sink.borrow_mut().push(event(e)));
        for (k, step) in arr(run).iter().enumerate() {
            let op = arr(g(step, "op"));
            match s(&op[0]) {
                "init" => clock.init(
                    &GameClockConfig {
                        day_length_seconds: f(&op[2]),
                        start_hour: opt(&op[3]),
                        start_day: opt(&op[4]),
                    },
                    boolean(&op[1]),
                ),
                "update" => clock.update(f(&op[1])),
                "setTime" => clock.set_time(f(&op[1]), f(&op[2])),
                "setDay" => clock.set_day(f(&op[1])),
                "schedule" => {
                    let id = s(&op[1]).to_owned();
                    let sink = log.clone();
                    let name = id.clone();
                    clock.schedule_event(ScheduledEvent {
                        id,
                        hour: f(&op[2]),
                        minute: opt(&op[3]),
                        callback: Box::new(move || sink.borrow_mut().push(("callback".to_owned(), vec![name.clone()]))),
                        recurring: boolean(&op[4]),
                        last_triggered_day: None,
                    });
                }
                "remove" => clock.remove_scheduled_event(s(&op[1])),
                "pause" => clock.pause(),
                "resume" => clock.resume(),
                "speed" => clock.set_day_length_seconds(f(&op[1])),
                "reset" => clock.reset(),
                "load" => clock.load_save_data(&GameClockSaveData {
                    current_time_normalized: f(&op[1]),
                    current_day: f(&op[2]),
                    day_length_seconds: opt(&op[3]),
                }),
                other => panic!("unknown op {other}"),
            }
            let want: Vec<(String, Vec<String>)> = arr(g(step, "log"))
                .iter()
                .map(|e| {
                    let e = arr(e);
                    (s(&e[0]).to_owned(), strings(&e[1]))
                })
                .collect();
            let got: Vec<_> = log.borrow_mut().drain(..).collect();
            assert_eq!(got, want, "step {k} {op:?}: events");
            assert_eq!(
                time(&clock.get_time_of_day()),
                strings(g(step, "time")),
                "step {k}: time"
            );
            assert_eq!(hex(clock.get_current_day()), s(g(step, "day")));
            let text = arr(g(step, "text"));
            assert_eq!(clock.format_time(), s(&text[0]), "step {k}");
            assert_eq!(clock.format_time_12h(), s(&text[1]), "step {k}");
            let flags = arr(g(step, "flags"));
            assert_eq!(clock.is_daytime(), boolean(&flags[0]));
            assert_eq!(clock.is_nighttime(), boolean(&flags[1]));
            assert_eq!(clock.is_paused_state(), boolean(&flags[2]));
            assert_eq!(hex(clock.get_sun_position()), s(g(step, "sun")), "step {k}: sun");
            assert_eq!(hex(clock.get_moon_position()), s(g(step, "moon")), "step {k}: moon");
            assert_eq!(hex(clock.get_time_speed()), s(g(step, "speed")));
            assert_eq!(hex(clock.get_day_length_seconds()), s(g(step, "length")));
            let save = clock.get_save_data();
            let want = strings(g(step, "save"));
            assert_eq!(hex(save.current_time_normalized), want[0]);
            assert_eq!(hex(save.current_day), want[1]);
            assert_eq!(hex(save.day_length_seconds.expect("length")), want[2]);
            steps_checked += 1;
        }
    }
    assert!(steps_checked > 1000);
}
