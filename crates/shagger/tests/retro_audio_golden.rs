//! SHAG's generated sound against golden vectors from the TypeScript
//! (`tools/golden/retro_audio.mjs`): every Web Audio call `RetroSfx` and
//! `RetroAmbience` make (nodes, types, buffers and curves by hash,
//! connections, values, automation, starts and stops) with a scripted
//! `Math.random` and clock, so the scheduling, the random draws, the
//! layers' levels, the spots' sums and lean and the bells and sirens match
//! bit for bit; and `MusicDirector`'s tracks, titles, rules, playlists and
//! picks over random catalogs.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use shagger::audio::music::music_director::{
    MusicCatalog, MusicContext, MusicDirector, all_tracks, choose_rule, generated_title, is_night, playlist_tracks,
};
use shagger::audio::retro_ambience::{AmbienceStatePatch, BellKind, RetroAmbience, SirenKind, SpotKind};
use shagger::audio::retro_sfx::{BURST_DEFAULTS, CRANK_SIREN_LEVEL, HORN_LEVEL, RetroSfx, WHISTLE_LEVEL};
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/retro_audio.json")).expect("golden json")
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

/// A hex f64 bit pattern.
fn f(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(s(v), 16).expect("hex"))
}

fn xorshift(start: u32) -> Box<dyn FnMut() -> f64 + Send> {
    let mut seed = start;
    Box::new(move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed) / 4_294_967_296.0
    })
}

fn seed_of(case: &Value) -> u32 {
    g(case, "seed").as_f64().expect("seed") as u32
}

fn compare(what: &str, got: &[String], want: &Value) {
    let want: Vec<&str> = arr(want).iter().map(s).collect();
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(a, b, "{what}: line {i}");
    }
    assert_eq!(got.len(), want.len(), "{what}: lines");
}

#[test]
fn retro_sfx_calls_match() {
    let doc = doc();
    for case in arr(g(&doc, "sfx")) {
        let level = Arc::new(AtomicU64::new(1f64.to_bits()));
        let mut sfx = RetroSfx::new(48_000.0, xorshift(seed_of(case)));
        sfx.enable_trace();
        let source = level.clone();
        sfx.set_retro_sfx_level(Box::new(move || f64::from_bits(source.load(Ordering::Relaxed))));
        for step in arr(g(case, "steps")) {
            let frame = g(step, "frame").as_f64().expect("frame") as u64;
            if let Some(c) = sfx.context_mut() {
                c.skip_to_frame(frame);
            }
            level.store(f(g(step, "level")).to_bits(), Ordering::Relaxed);
            let args: Vec<f64> = arr(g(step, "args")).iter().map(f).collect();
            match s(g(step, "call")) {
                "power_down" => sfx.sfx_power_down(),
                "burst" => {
                    let (l, v, p) = if args.is_empty() {
                        BURST_DEFAULTS
                    } else {
                        (args[0], args[1], args[2])
                    };
                    sfx.sfx_burst(l, v, p);
                }
                "click" => sfx.sfx_click(),
                "whistle" => sfx.sfx_whistle(args.first().copied().unwrap_or(WHISTLE_LEVEL)),
                "crank_siren" => sfx.sfx_crank_siren(args.first().copied().unwrap_or(CRANK_SIREN_LEVEL)),
                "horn" => sfx.sfx_horn(args.first().copied().unwrap_or(HORN_LEVEL)),
                other => panic!("unknown call {other}"),
            }
        }
        let trace = sfx.context_mut().expect("context").take_trace();
        compare(&format!("sfx {}", seed_of(case)), &trace, g(case, "trace"));
    }
}

fn spot_kind(name: &str) -> SpotKind {
    match name {
        "generator" => SpotKind::Generator,
        "fire" => SpotKind::Fire,
        "water" => SpotKind::Water,
        other => panic!("unknown spot {other}"),
    }
}

#[test]
fn retro_ambience_calls_match() {
    let doc = doc();
    let mut cases = 0;
    for case in arr(g(&doc, "ambience")) {
        let mut amb = RetroAmbience::new(48_000.0, xorshift(seed_of(case)));
        amb.enable_trace();
        let mut trace = Vec::new();
        let mut frame = 0u64;
        for step in arr(g(case, "steps")) {
            let num = |k: &str| f(g(step, k));
            match s(g(step, "kind")) {
                "start" => {
                    amb.start();
                    if let Some(c) = amb.context_mut() {
                        // The fake's contexts all read the driver's clock.
                        c.skip_to_frame(frame);
                    }
                }
                "hum" => amb.hum_level = num("value"),
                "set" => {
                    let patch = g(step, "patch");
                    let field = |k: &str| {
                        patch
                            .get(k)
                            .map(|v| if matches!(v, Value::Null) { f64::NAN } else { f(v) })
                    };
                    amb.set(AmbienceStatePatch {
                        hour: patch
                            .get("hour")
                            .map(|v| if matches!(v, Value::Null) { None } else { Some(f(v)) }),
                        wind: field("wind"),
                        rain: field("rain"),
                        volume: field("volume"),
                    });
                }
                "spot" => amb.add_spot(spot_kind(s(g(step, "spot"))), num("x"), num("y"), num("z")),
                "clear" => amb.clear_spots(),
                "listener" => {
                    let a: Vec<f64> = arr(g(step, "args")).iter().map(f).collect();
                    amb.set_listener(a[0], a[1], a[2], a[3], a[4], a[5]);
                }
                "tick" => {
                    frame = num("frame") as u64;
                    if let Some(c) = amb.context_mut() {
                        c.skip_to_frame(frame);
                    }
                    amb.tick();
                }
                "bells" => {
                    let kind = if s(g(step, "bell")) == "toll" {
                        BellKind::Toll
                    } else {
                        BellKind::Chimes
                    };
                    let far = g(step, "far").as_bool().expect("far");
                    amb.bells(kind, num("strikes"), num("level"), num("pan"), far);
                }
                "siren" => {
                    let kind = if s(g(step, "siren")) == "curfew" {
                        SirenKind::Curfew
                    } else {
                        SirenKind::Clear
                    };
                    let far = g(step, "far").as_bool().expect("far");
                    amb.siren(kind, num("level"), num("pan"), far);
                }
                "dispose" => {
                    if let Some(c) = amb.context_mut() {
                        trace.extend(c.take_trace());
                    }
                    amb.dispose();
                    assert!(!amb.started());
                }
                other => panic!("unknown step {other}"),
            }
            if let Some(c) = amb.context_mut() {
                trace.extend(c.take_trace());
            }
        }
        compare(&format!("ambience {}", seed_of(case)), &trace, g(case, "trace"));
        cases += 1;
    }
    assert_eq!(cases, 4);
}

fn context(v: &Value) -> MusicContext {
    let text = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
    MusicContext {
        view: text("view"),
        city: text("city"),
        zone: text("zone"),
        hour: v.get("hour").map(f),
        mission: text("mission"),
        place: text("place"),
    }
}

fn opt_str(v: &Value) -> Option<&str> {
    v.as_str()
}

#[test]
fn music_director_choices_match() {
    let doc = doc();
    for case in arr(g(&doc, "music")) {
        let catalog = MusicCatalog::from_json(g(case, "catalog")).expect("catalog");
        let tracks = all_tracks(&catalog);
        let want = arr(g(case, "tracks"));
        assert_eq!(tracks.len(), want.len());
        for (t, w) in tracks.iter().zip(want) {
            let w = arr(w);
            assert_eq!(t.id, s(&w[0]));
            assert_eq!(t.title, s(&w[1]));
            assert_eq!(t.style.name(), s(&w[2]));
            assert_eq!(t.seed.to_bits(), f(&w[3]).to_bits());
            let moods: Vec<&str> = arr(&w[4]).iter().map(s).collect();
            assert_eq!(t.moods, moods);
            assert_eq!(t.city.as_deref(), opt_str(&w[5]));
        }
        for pair in arr(g(case, "titles")) {
            let pair = arr(pair);
            assert_eq!(generated_title(catalog.title_words.as_ref(), s(&pair[0])), s(&pair[1]));
        }
        let mut director = MusicDirector::new(catalog.clone(), f(g(case, "seed")));
        for c in arr(g(case, "cases")) {
            let ctx = context(g(c, "ctx"));
            assert_eq!(is_night(ctx.hour), g(c, "night").as_bool().expect("night"));
            let rule = choose_rule(&catalog.rules, &ctx).map_or(-1.0, |r| {
                catalog.rules.iter().position(|x| std::ptr::eq(x, r)).expect("rule") as f64
            });
            assert_eq!(rule, g(c, "rule").as_f64().expect("rule"));
            let chosen = director.playlist_for(&ctx).map(|(id, p)| (id.to_string(), p.clone()));
            assert_eq!(chosen.as_ref().map(|(id, _)| id.as_str()), opt_str(g(c, "playlist")));
            if let Some((_, playlist)) = &chosen {
                let list: Vec<&str> = playlist_tracks(playlist, &tracks, &ctx)
                    .iter()
                    .map(|t| t.id.as_str())
                    .collect();
                let want: Vec<&str> = arr(g(c, "list")).iter().map(s).collect();
                assert_eq!(list, want);
            }
            for pick in arr(g(c, "picks")) {
                let got = director.next(&ctx).map(|n| (n.track.id, n.playlist_id));
                let want = pick.as_array().map(|p| (s(&p[0]).to_string(), s(&p[1]).to_string()));
                assert_eq!(got, want);
            }
        }
        let ctx = context(g(&arr(g(case, "cases"))[0], "ctx"));
        for (k, want) in arr(g(case, "long")).iter().enumerate() {
            let got = director.next(&ctx).map(|n| n.track.id);
            assert_eq!(got.as_deref(), opt_str(want), "long run {k}");
        }
    }
}
