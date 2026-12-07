//! SHAG `src/engine/audio/music/MusicDirector.ts`: which music plays
//! where. A catalog of tracks tagged by mood, playlists that draw tracks by
//! mood (and style, place, medium), and ordered rules that pick a playlist
//! from where the player is and what is going on. The first rule whose
//! every field matches wins; a field left out matches anything.
//!
//! Tracks are named songs (a style and a seed) plus generators: a style and
//! a run of seeds, each seed a new song, tagged by the style's moods. So a
//! long game can have hundreds of songs from a few lines of data.
//!
//! SHAGGER plays the songs from their shipped MP3s (`MusicPlayer`); the
//! browser's composer and renderer are not ported. A `string | string[]`
//! field is a list here; [`MusicCatalog::from_json`] reads a catalog as the
//! game's JSON writes it.

use crate::audio::music::dsp::{hash_text, make_rand, pick};
use crate::shared::js::js_number_to_string;
use crate::shared::json::Value;

/// `MusicStyle` (`Composer.ts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MusicStyle {
    Swing,
    Ballad,
    Jazz,
    Tango,
    Waltz,
    Drift,
    Tension,
}

impl MusicStyle {
    pub const ALL: [Self; 7] = [
        Self::Swing,
        Self::Ballad,
        Self::Jazz,
        Self::Tango,
        Self::Waltz,
        Self::Drift,
        Self::Tension,
    ];

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Swing => "swing",
            Self::Ballad => "ballad",
            Self::Jazz => "jazz",
            Self::Tango => "tango",
            Self::Waltz => "waltz",
            Self::Drift => "drift",
            Self::Tension => "tension",
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }
}

/// `Medium` (`Renderer.ts`): how a playlist is heard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Medium {
    Clean,
    Record,
    Tape,
    Radio,
}

impl Medium {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Record => "record",
            Self::Tape => "tape",
            Self::Radio => "radio",
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Clean, Self::Record, Self::Tape, Self::Radio]
            .into_iter()
            .find(|m| m.name() == name)
    }
}

/// `MusicContext`: where the player is and what is happening, as the game
/// sees it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MusicContext {
    /// The view: city, area, side, fight, bar, room, scene, menu, car...
    pub view: Option<String>,
    pub city: Option<String>,
    /// The zone's kind under the player (ward, dark, contested...).
    pub zone: Option<String>,
    /// The clock's hour 0..24.
    pub hour: Option<f64>,
    pub mission: Option<String>,
    /// A map or place id (a bar, a room).
    pub place: Option<String>,
}

/// `MusicRule`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MusicRule {
    pub view: Option<Vec<String>>,
    pub city: Option<Vec<String>>,
    pub zone: Option<Vec<String>>,
    /// true: 20:00 to 6:00; false: by day.
    pub night: Option<bool>,
    /// Mission ids; a trailing * matches a prefix ("ch09_*").
    pub mission: Option<Vec<String>>,
    pub place: Option<Vec<String>>,
    pub playlist: String,
    pub note: Option<String>,
}

/// `Playlist`.
#[derive(Debug, Clone, PartialEq)]
pub struct Playlist {
    pub title: String,
    /// Tracks with any of these moods.
    pub moods: Vec<String>,
    /// Only these styles (default any).
    pub styles: Option<Vec<MusicStyle>>,
    /// Mix in the songs of the context's city (songs of other cities never
    /// play).
    pub local: Option<bool>,
    /// How it is heard: on the radio, a jukebox's records, the score's tape.
    pub medium: Medium,
    /// Seconds of quiet between songs (the score breathes).
    pub gap: Option<f64>,
}

/// `MusicTrack`.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicTrack {
    pub id: String,
    pub title: String,
    pub style: MusicStyle,
    pub seed: f64,
    pub moods: Vec<String>,
    /// A city the track belongs to (place flavour), if any.
    pub city: Option<String>,
}

/// `TrackGenerator`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackGenerator {
    pub style: MusicStyle,
    /// Seeds from..to inclusive, each one a song.
    pub seeds: (f64, f64),
    pub moods: Vec<String>,
    pub city: Option<String>,
    /// Id prefix (default the style).
    pub prefix: Option<String>,
}

/// `titleWords`: words for generated titles, "{a} {b}" from two lists.
#[derive(Debug, Clone, PartialEq)]
pub struct TitleWords {
    pub a: Vec<String>,
    pub b: Vec<String>,
}

/// `MusicCatalog`.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicCatalog {
    pub moods: Vec<(String, String)>,
    pub tracks: Vec<MusicTrack>,
    pub generators: Vec<TrackGenerator>,
    /// By id, in the catalog's order.
    pub playlists: Vec<(String, Playlist)>,
    pub rules: Vec<MusicRule>,
    pub title_words: Option<TitleWords>,
}

fn strings(v: &Value) -> Result<Vec<String>, String> {
    match v {
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(items) => items
            .iter()
            .map(|x| {
                x.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "expected a string".to_string())
            })
            .collect(),
        _ => Err("expected a string or a list of strings".into()),
    }
}

fn opt_strings(v: &Value, key: &str) -> Result<Option<Vec<String>>, String> {
    v.get(key).map(strings).transpose()
}

fn text(v: &Value, key: &str) -> Result<String, String> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing {key}"))
}

fn opt_text(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).map(str::to_string)
}

fn style(v: &Value) -> Result<MusicStyle, String> {
    let name = v.as_str().ok_or("style is not a string")?;
    MusicStyle::from_name(name).ok_or_else(|| format!("unknown style {name}"))
}

fn members(v: Option<&Value>) -> &[(String, Value)] {
    match v {
        Some(Value::Object(m)) => m,
        _ => &[],
    }
}

impl MusicCatalog {
    /// Reads a catalog from its JSON.
    ///
    /// # Errors
    /// A missing field, or a style or medium SHAG does not have.
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let moods = members(v.get("moods"))
            .iter()
            .map(|(k, d)| (k.clone(), d.as_str().unwrap_or_default().to_string()))
            .collect();
        let tracks = v
            .get("tracks")
            .and_then(Value::as_array)
            .unwrap_or_default()
            .iter()
            .map(|t| {
                Ok(MusicTrack {
                    id: text(t, "id")?,
                    title: text(t, "title")?,
                    style: style(t.get("style").ok_or("missing style")?)?,
                    seed: t.get("seed").and_then(Value::as_f64).ok_or("missing seed")?,
                    moods: opt_strings(t, "moods")?.unwrap_or_default(),
                    city: opt_text(t, "city"),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let generators = v
            .get("generators")
            .and_then(Value::as_array)
            .unwrap_or_default()
            .iter()
            .map(|g| {
                let seeds = g.get("seeds").and_then(Value::as_array).ok_or("missing seeds")?;
                let seed = |i: usize| seeds.get(i).and_then(Value::as_f64).ok_or("bad seeds");
                Ok(TrackGenerator {
                    style: style(g.get("style").ok_or("missing style")?)?,
                    seeds: (seed(0)?, seed(1)?),
                    moods: opt_strings(g, "moods")?.unwrap_or_default(),
                    city: opt_text(g, "city"),
                    prefix: opt_text(g, "prefix"),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let playlists = members(v.get("playlists"))
            .iter()
            .map(|(id, p)| {
                let medium = text(p, "medium")?;
                Ok((
                    id.clone(),
                    Playlist {
                        title: text(p, "title")?,
                        moods: opt_strings(p, "moods")?.unwrap_or_default(),
                        styles: p
                            .get("styles")
                            .and_then(Value::as_array)
                            .map(|s| s.iter().map(style).collect::<Result<Vec<_>, String>>())
                            .transpose()?,
                        local: p.get("local").and_then(Value::as_bool),
                        medium: Medium::from_name(&medium).ok_or_else(|| format!("unknown medium {medium}"))?,
                        gap: p.get("gap").and_then(Value::as_f64),
                    },
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let rules = v
            .get("rules")
            .and_then(Value::as_array)
            .unwrap_or_default()
            .iter()
            .map(|r| {
                Ok(MusicRule {
                    view: opt_strings(r, "view")?,
                    city: opt_strings(r, "city")?,
                    zone: opt_strings(r, "zone")?,
                    night: r.get("night").and_then(Value::as_bool),
                    mission: opt_strings(r, "mission")?,
                    place: opt_strings(r, "place")?,
                    playlist: text(r, "playlist")?,
                    note: opt_text(r, "note"),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let title_words = match v.get("titleWords") {
            Some(w) => Some(TitleWords {
                a: opt_strings(w, "a")?.unwrap_or_default(),
                b: opt_strings(w, "b")?.unwrap_or_default(),
            }),
            None => None,
        };
        Ok(Self {
            moods,
            tracks,
            generators,
            playlists,
            rules,
            title_words,
        })
    }

    /// `catalog.playlists[id]`.
    #[must_use]
    pub fn playlist(&self, id: &str) -> Option<&Playlist> {
        self.playlists.iter().find(|(k, _)| k == id).map(|(_, p)| p)
    }
}

fn matches(value: Option<&str>, want: Option<&[String]>) -> bool {
    let Some(want) = want else { return true };
    let Some(value) = value else { return false };
    want.iter().any(|w| match w.strip_suffix('*') {
        Some(prefix) => value.starts_with(prefix),
        None => value == w,
    })
}

/// `isNight`: 20:00 to 6:00.
// NaN is never night, as in JavaScript; a range's `contains` would say it is.
#[allow(clippy::manual_range_contains)]
#[must_use]
pub fn is_night(hour: Option<f64>) -> bool {
    hour.is_some_and(|h| h >= 20.0 || h < 6.0)
}

/// `chooseRule`: the first rule that fits the context.
#[must_use]
pub fn choose_rule<'a>(rules: &'a [MusicRule], ctx: &MusicContext) -> Option<&'a MusicRule> {
    rules.iter().find(|rule| {
        matches(ctx.view.as_deref(), rule.view.as_deref())
            && matches(ctx.city.as_deref(), rule.city.as_deref())
            && matches(ctx.zone.as_deref(), rule.zone.as_deref())
            && matches(ctx.mission.as_deref(), rule.mission.as_deref())
            && matches(ctx.place.as_deref(), rule.place.as_deref())
            && rule.night.is_none_or(|n| n == is_night(ctx.hour))
    })
}

/// `generatedTitle`: a generated song's title from the catalog's words, the
/// same for a seed.
#[must_use]
pub fn generated_title(words: Option<&TitleWords>, id: &str) -> String {
    let Some(words) = words else { return id.to_string() };
    let mut r = make_rand(f64::from(hash_text(id)));
    let a = pick(&mut r, &words.a).map_or("undefined", String::as_str).to_string();
    let b = pick(&mut r, &words.b).map_or("undefined", String::as_str);
    format!("{a} {b}")
}

/// `allTracks`: named tracks and every generated one.
#[must_use]
pub fn all_tracks(catalog: &MusicCatalog) -> Vec<MusicTrack> {
    let mut out = catalog.tracks.clone();
    for g in &catalog.generators {
        let mut seed = g.seeds.0;
        while seed <= g.seeds.1 {
            let prefix = g.prefix.as_deref().unwrap_or(g.style.name());
            let id = format!("{prefix}_{}", js_number_to_string(seed));
            out.push(MusicTrack {
                title: generated_title(catalog.title_words.as_ref(), &id),
                id,
                style: g.style,
                seed,
                moods: g.moods.clone(),
                city: g.city.clone(),
            });
            seed += 1.0;
        }
    }
    out
}

/// `playlistTracks`: the tracks a playlist can play in the context.
#[must_use]
pub fn playlist_tracks<'a>(playlist: &Playlist, tracks: &'a [MusicTrack], ctx: &MusicContext) -> Vec<&'a MusicTrack> {
    tracks
        .iter()
        .filter(|t| {
            t.moods.iter().any(|m| playlist.moods.contains(m))
                && playlist.styles.as_ref().is_none_or(|s| s.contains(&t.style))
        })
        // Place songs stay at home: local playlists mix them in, others leave them out
        .filter(|t| match t.city.as_deref() {
            None | Some("") => true,
            Some(city) => playlist.local == Some(true) && ctx.city.as_deref() == Some(city),
        })
        .collect()
}

/// What [`MusicDirector::next`] picked.
#[derive(Debug, Clone, PartialEq)]
pub struct NextSong {
    pub track: MusicTrack,
    pub playlist: Playlist,
    pub playlist_id: String,
}

/// `MusicDirector`: picks songs from the playlist that fits the context,
/// shuffled, never the same song twice in a row and not again until most of
/// the list has played.
pub struct MusicDirector {
    catalog: MusicCatalog,
    tracks: Vec<MusicTrack>,
    played: Vec<String>,
    r: Box<dyn FnMut() -> f64 + Send>,
}

impl MusicDirector {
    /// A director over `catalog`, shuffled from `seed` (SHAG's default is
    /// `Date.now()`).
    #[must_use]
    pub fn new(catalog: MusicCatalog, seed: f64) -> Self {
        Self {
            tracks: all_tracks(&catalog),
            catalog,
            played: Vec::new(),
            r: Box::new(make_rand(seed)),
        }
    }

    #[must_use]
    pub fn catalog(&self) -> &MusicCatalog {
        &self.catalog
    }

    /// `allTracks` of the catalog, made once.
    #[must_use]
    pub fn tracks(&self) -> &[MusicTrack] {
        &self.tracks
    }

    /// `playlistFor`: the playlist the first fitting rule names.
    #[must_use]
    pub fn playlist_for(&self, ctx: &MusicContext) -> Option<(&str, &Playlist)> {
        let rule = choose_rule(&self.catalog.rules, ctx)?;
        self.catalog
            .playlists
            .iter()
            .find(|(k, _)| *k == rule.playlist)
            .map(|(k, p)| (k.as_str(), p))
    }

    /// `next`: the next song for the context, or `None` (silence).
    pub fn next(&mut self, ctx: &MusicContext) -> Option<NextSong> {
        let (id, playlist) = self.playlist_for(ctx)?;
        let (id, playlist) = (id.to_string(), playlist.clone());
        let list = playlist_tracks(&playlist, &self.tracks, ctx);
        if list.is_empty() {
            return None;
        }
        let memory = (list.len() as f64 * 0.7).floor() as usize;
        // `played.slice(-memory)`: -0 is 0, the whole list.
        let recent = &self.played[self
            .played
            .len()
            .saturating_sub(if memory == 0 { usize::MAX } else { memory })..];
        let fresh: Vec<&MusicTrack> = list.iter().copied().filter(|t| !recent.contains(&t.id)).collect();
        let from = if fresh.is_empty() { &list } else { &fresh };
        let track = (*pick(&mut self.r, from)?).clone();
        self.played.push(track.id.clone());
        if self.played.len() > 400 {
            self.played.drain(..200);
        }
        Some(NextSong {
            track,
            playlist,
            playlist_id: id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_match_lists_prefixes_and_night() {
        let rule = MusicRule {
            mission: Some(vec!["ch09_*".into()]),
            night: Some(true),
            playlist: "p".into(),
            ..MusicRule::default()
        };
        let mut ctx = MusicContext {
            mission: Some("ch09_end".into()),
            hour: Some(21.0),
            ..MusicContext::default()
        };
        assert!(choose_rule(std::slice::from_ref(&rule), &ctx).is_some());
        ctx.hour = Some(12.0);
        assert!(choose_rule(std::slice::from_ref(&rule), &ctx).is_none());
        assert!(!is_night(None));
        assert!(is_night(Some(5.99)));
    }
}
