//! SHAG's day and night against golden vectors from the TypeScript
//! (`tools/golden/day_night.mjs`): DayCycle's `curveAt`, `dayCycleMix` and
//! `sunDirectionAt`, `parseLightmapSets` over synthetic sidecars,
//! LightmapMixer's `setMix` and `sampleGrid` over synthetic set grids,
//! TileNeighbours' tile names and grid, and `Math.acos`, bit for bit.

use shagger::lighting::day_cycle::{DayCycleCurves, DayWeather, curve_at, day_cycle_mix, sun_direction_at};
use shagger::lighting::lightmap_mixer::{
    LightmapMixSlot, LightmapMixer, LightmapSetInfo, LightmapSetKind, LightmapSets, LightmapSetsGrid,
    parse_lightmap_sets,
};
use shagger::loader::bsp::bsp_loader::LightGrid;
use shagger::loader::bsp::light_grid_sampling::LightSample;
use shagger::loader::bsp::tile_neighbours::{parse_tile_name, ring_count, tile_name, wanted_tiles};
use shagger_shared::js::js_acos;
use shagger_shared::json::{self, Value};

fn doc() -> Value {
    json::parse(include_str!("golden/day_night.json")).expect("golden json")
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().expect("array")
}

fn g<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

fn n(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn is_null(v: &Value) -> bool {
    matches!(v, Value::Null)
}

/// A hex f64 bit pattern.
fn f(v: &Value) -> f64 {
    let text = s(v);
    if text == "nan" {
        return f64::NAN;
    }
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn fs<const N: usize>(v: &Value) -> [f64; N] {
    let a = arr(v);
    assert_eq!(a.len(), N);
    std::array::from_fn(|i| f(&a[i]))
}

fn bits<const N: usize>(values: [f64; N]) -> [u64; N] {
    values.map(f64::to_bits)
}

fn bytes(v: &Value) -> Vec<u8> {
    let text = s(v);
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
        .collect()
}

/// Little-endian f32 data in hex.
fn f32s(v: &Value) -> Vec<f32> {
    bytes(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn curve(v: &Value) -> Vec<[f64; 4]> {
    arr(v).iter().map(fs).collect()
}

fn kind(text: &str) -> LightmapSetKind {
    match text {
        "sky" => LightmapSetKind::Sky,
        "lamps" => LightmapSetKind::Lamps,
        "sun" => LightmapSetKind::Sun,
        "moon" => LightmapSetKind::Moon,
        other => panic!("kind {other}"),
    }
}

#[test]
fn acos_matches_v8() {
    for (i, case) in arr(g(&doc(), "acos")).iter().enumerate() {
        let [x, want] = fs(case);
        let got = js_acos(x);
        // The golden writes every NaN as "nan"
        if want.is_nan() {
            assert!(got.is_nan(), "case {i}: acos({x})");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "case {i}: acos({x})");
        }
    }
}

#[test]
fn curves_match() {
    for (i, case) in arr(g(&doc(), "curves")).iter().enumerate() {
        let keys = curve(g(case, "curve"));
        for sample in arr(g(case, "samples")) {
            let [hour, r, gg, b] = fs(sample);
            assert_eq!(bits(curve_at(&keys, hour)), bits([r, gg, b]), "case {i} at {hour}");
        }
    }
}

#[test]
fn day_cycle_mixes_match() {
    for (i, case) in arr(g(&doc(), "mixes")).iter().enumerate() {
        let sets: Vec<LightmapSetInfo> = arr(g(case, "sets"))
            .iter()
            .map(|set| {
                let a = arr(set);
                LightmapSetInfo {
                    name: String::new(),
                    kind: kind(s(&a[0])),
                    hour: f(&a[1]),
                    to_sun: [0.0, 0.0, 1.0],
                }
            })
            .collect();
        let curves = match g(case, "curves") {
            Value::Null => DayCycleCurves::default(),
            c => DayCycleCurves {
                sun: curve(g(c, "sun")),
                sky: curve(g(c, "sky")),
                moon: curve(g(c, "moon")),
                lamps: curve(g(c, "lamps")),
            },
        };
        let weather = match g(case, "weather") {
            Value::Null => DayWeather::default(),
            w => {
                let [overcast, flash] = fs(w);
                DayWeather { overcast, flash }
            }
        };
        let slots = day_cycle_mix(&sets, f(g(case, "hour")), f(g(case, "moon")), &curves, weather);
        let want = arr(g(case, "slots"));
        assert_eq!(slots.len(), want.len(), "case {i} slots");
        for (j, (slot, w)) in slots.iter().zip(want).enumerate() {
            assert_eq!(slot.set, n(g(w, "set")) as usize, "case {i} slot {j} set");
            assert_eq!(bits(slot.tint), bits(fs(g(w, "tint"))), "case {i} slot {j} tint");
        }
    }
}

#[test]
fn sun_directions_match() {
    for (i, case) in arr(g(&doc(), "suns")).iter().enumerate() {
        let [x, y, z, hour, dx, dy, dz] = fs(case);
        assert_eq!(
            bits(sun_direction_at([x, y, z], hour)),
            bits([dx, dy, dz]),
            "case {i}: noon ({x}, {y}, {z}) at {hour}"
        );
    }
}

#[test]
fn sidecars_parse_as_shag_reads_them() {
    let mut read = 0;
    for (i, case) in arr(g(&doc(), "sidecars")).iter().enumerate() {
        let got = parse_lightmap_sets(&bytes(g(case, "bytes")));
        let want = g(case, "sets");
        if is_null(want) {
            assert!(got.is_none(), "case {i}");
            continue;
        }
        let got = got.unwrap_or_else(|| panic!("case {i}: not read"));
        read += 1;
        assert_eq!(got.page_size, n(g(want, "pageSize")) as usize, "case {i}");
        assert_eq!(got.page_count, n(g(want, "pageCount")) as usize, "case {i}");
        assert_eq!(got.moon.to_bits(), f(g(want, "moon")).to_bits(), "case {i}");
        let grid: [f64; 9] = fs(g(want, "grid"));
        let mine = [got.grid.origin, got.grid.size, got.grid.count].concat();
        assert_eq!(
            mine.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            bits(grid).to_vec(),
            "case {i}"
        );
        let sets = arr(g(want, "sets"));
        assert_eq!(got.sets.len(), sets.len(), "case {i}");
        for (set, w) in got.sets.iter().zip(sets) {
            assert_eq!(set.name, s(g(w, "name")), "case {i}");
            assert_eq!(set.kind, kind(s(g(w, "kind"))), "case {i}");
            assert_eq!(set.hour.to_bits(), f(g(w, "hour")).to_bits(), "case {i}");
            assert_eq!(bits(set.to_sun), bits(fs(g(w, "toSun"))), "case {i}");
        }
        let pages = |v: &Value| -> Vec<Vec<Vec<u8>>> {
            arr(v).iter().map(|set| arr(set).iter().map(bytes).collect()).collect()
        };
        assert_eq!(got.pages, pages(g(want, "pages")), "case {i} pages");
        match g(want, "directions") {
            Value::Null => assert!(got.directions.is_none(), "case {i}"),
            d => assert_eq!(got.directions.as_ref(), Some(&pages(d)), "case {i} directions"),
        }
        assert_eq!(
            got.grids,
            arr(g(want, "grids")).iter().map(bytes).collect::<Vec<_>>(),
            "case {i} grids"
        );
    }
    assert!(read > 100);
}

#[test]
fn mixer_mixes_and_samples_as_shag_does() {
    let mut sampled = 0;
    for (i, case) in arr(g(&doc(), "mixers")).iter().enumerate() {
        let set_count = n(g(case, "setCount")) as usize;
        let size: [f64; 3] = std::array::from_fn(|k| n(&arr(g(case, "size"))[k]));
        let grids: Vec<Vec<u8>> = arr(g(case, "grids")).iter().map(bytes).collect();
        let mut mixer = LightmapMixer::new(LightmapSets {
            page_size: 1,
            page_count: 0,
            moon: 1.0,
            grid: LightmapSetsGrid::default(),
            sets: (0..set_count)
                .map(|_| LightmapSetInfo {
                    name: String::new(),
                    kind: LightmapSetKind::Sky,
                    hour: 12.0,
                    to_sun: [0.0, 0.0, 1.0],
                })
                .collect(),
            pages: vec![Vec::new(); set_count],
            even: false,
            directions: None,
            grids,
        });
        let grid = LightGrid {
            origin: fs(g(case, "origin")),
            size,
            step: fs(g(case, "step")),
        };
        let used = mixer.use_grid_layout(Some(grid), n(g(case, "lightVols")) as usize);
        assert_eq!(used, g(case, "used").as_bool().expect("bool"), "case {i} used");
        for (j, frame) in arr(g(case, "frames")).iter().enumerate() {
            let slots: Vec<LightmapMixSlot> = arr(g(frame, "slots"))
                .iter()
                .map(|slot| {
                    let set = n(g(slot, "set"));
                    LightmapMixSlot {
                        // -1 clamps to 0 as SHAG's Math.max does
                        set: if set < 0.0 { 0 } else { set as usize },
                        tint: fs(g(slot, "tint")),
                    }
                })
                .collect();
            // A slot of -1 is out of the sets: SHAG's samples skip those frames
            mixer.set_mix(&slots);
            let tag = format!("case {i} frame {j}");
            let want_sets = f32s(g(frame, "sets"));
            assert_eq!(
                mixer.mix.sets.map(f32::to_bits).to_vec(),
                want_sets.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{tag} sets"
            );
            let want_tints = f32s(g(frame, "tints"));
            assert_eq!(
                mixer.mix.tints.map(f32::to_bits).to_vec(),
                want_tints.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{tag} tints"
            );
            assert_eq!(mixer.revision(), n(g(frame, "revision")) as u32, "{tag} revision");
            for (k, sample) in arr(g(frame, "samples")).iter().enumerate() {
                let at: [f64; 3] = fs(g(sample, "at"));
                let mut out = LightSample {
                    direction: [7, 9],
                    ..LightSample::default()
                };
                let got = mixer.sample_grid(at, &mut out);
                match g(sample, "got") {
                    Value::Null => assert!(!got, "{tag} sample {k}"),
                    w => {
                        assert!(got, "{tag} sample {k}");
                        sampled += 1;
                        assert_eq!(bits(out.ambient), bits(fs(g(w, "ambient"))), "{tag} sample {k} ambient");
                        assert_eq!(
                            bits(out.directional),
                            bits(fs(g(w, "directional"))),
                            "{tag} sample {k} directional"
                        );
                        let d = arr(g(w, "direction"));
                        assert_eq!(
                            out.direction,
                            [n(&d[0]) as u8, n(&d[1]) as u8],
                            "{tag} sample {k} direction"
                        );
                    }
                }
            }
        }
    }
    assert!(sampled > 100);
}

#[test]
fn tile_names_and_grids_match() {
    for (i, case) in arr(g(&doc(), "names")).iter().enumerate() {
        let name = s(g(case, "name"));
        let parsed = parse_tile_name(name);
        match g(case, "parsed") {
            Value::Null => assert!(parsed.is_none(), "case {i}: {name:?}"),
            w => {
                let p = parsed.unwrap_or_else(|| panic!("case {i}: {name:?} not parsed"));
                assert_eq!(p.stem, s(g(w, "stem")), "case {i}");
                assert_eq!(p.row.to_bits(), f(g(w, "row")).to_bits(), "case {i}");
                assert_eq!(p.col.to_bits(), f(g(w, "col")).to_bits(), "case {i}");
                assert_eq!(tile_name(&p), s(g(w, "name")), "case {i}");
            }
        }
        let rings = match g(case, "rings") {
            Value::Null => None,
            r => Some(f(r)),
        };
        let wanted = wanted_tiles(name, ring_count(rings), None);
        let want = arr(g(case, "wanted"));
        assert_eq!(wanted.len(), want.len(), "case {i}: {name:?}");
        for (t, w) in wanted.iter().zip(want) {
            let w = arr(w);
            assert_eq!(t.name, s(&w[0]), "case {i}");
            assert_eq!(f64::from(t.rows), n(&w[1]), "case {i}");
            assert_eq!(f64::from(t.cols), n(&w[2]), "case {i}");
        }
    }
}
