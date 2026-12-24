//! Port of SHAG `src/engine/lighting/LightmapMixer.ts`, the part that needs
//! no GPU: the compiler's sidecar ([`parse_lightmap_sets`]) and the mix the
//! shader reads ([`LightmapMix::set_mix`]). The texture arrays, the shading
//! and the mixed light grid are the engine's `lighting::lightmap_mixer`.
//!
//! Mixed lightmaps: a map's light baked once per light source (sky, lamps,
//! the sun at several hours, the moon) and mixed live on the GPU, so the
//! baked light can follow a clock: `light = Σ tint_i * set_i` over up to
//! [`MIX_SLOTS`] sets. The sets come from a sidecar written next to the BSP
//! by the block map compiler (`src/cli/blockmap/DayCycle.ts`); they share
//! the BSP's lightmap pages.

use crate::js::{js_max, js_min};
use crate::json::{self, Value};

/// `LightmapSetKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightmapSetKind {
    Sky,
    Lamps,
    Sun,
    Moon,
}

impl LightmapSetKind {
    fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "sky" => Self::Sky,
            "lamps" => Self::Lamps,
            "sun" => Self::Sun,
            "moon" => Self::Moon,
            _ => return None,
        })
    }
}

/// `LightmapSetInfo`.
#[derive(Debug, Clone, PartialEq)]
pub struct LightmapSetInfo {
    pub name: String,
    pub kind: LightmapSetKind,
    /// Hour the set was baked for (sun sets).
    pub hour: f64,
    /// Direction towards the sun or moon it was baked with, Q3 axes.
    pub to_sun: [f64; 3],
}

/// The sidecar's light grid: first point, spacing and counts, Q3 axes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LightmapSetsGrid {
    pub origin: [f64; 3],
    pub size: [f64; 3],
    pub count: [f64; 3],
}

/// `LightmapSets`: a parsed sidecar.
#[derive(Debug, Clone, PartialEq)]
pub struct LightmapSets {
    pub page_size: usize,
    pub page_count: usize,
    /// Moon strength the map asks for, 1 = the sun's.
    pub moon: f64,
    pub grid: LightmapSetsGrid,
    pub sets: Vec<LightmapSetInfo>,
    /// Per set, its pages as RGB bytes.
    pub pages: Vec<Vec<Vec<u8>>>,
    /// The pages hold light in even steps (a full byte is the IBSP lightmap
    /// level, 3), not on the IBSP byte curve.
    pub even: bool,
    /// Deluxe bakes: per set, the direction page of each page (RGB, the
    /// light's direction as `d * 0.5 + 0.5`, Q3 axes).
    pub directions: Option<Vec<Vec<Vec<u8>>>>,
    /// Per set, its light grid (8 bytes a point, as the BSP lump).
    pub grids: Vec<Vec<u8>>,
}

/// `Uint8Array.subarray(begin, end)` for non-negative bounds: clamped to the bytes.
fn subarray(bytes: &[u8], begin: f64, end: f64) -> &[u8] {
    let clamp = |x: f64| {
        if x.is_nan() {
            0
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i = x.max(0.0).min(bytes.len() as f64) as usize;
            i
        }
    };
    let (b, e) = (clamp(begin), clamp(end));
    if e <= b { &[] } else { &bytes[b..e] }
}

fn number(v: Option<&Value>) -> Option<f64> {
    v?.as_f64()
}

fn triple(v: Option<&Value>) -> Option<[f64; 3]> {
    let a = v?.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?])
}

fn range(v: Option<&Value>) -> Option<[f64; 2]> {
    let a = v?.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
}

/// `parseLightmapSets`: the compiler's sidecar (`"DCYC"`), or `None` when the
/// bytes are not one (or not one this port can read: SHAG would read a
/// malformed header as far as JavaScript lets it).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn parse_lightmap_sets(bytes: &[u8]) -> Option<LightmapSets> {
    if bytes.len() < 8 || &bytes[..4] != b"DCYC" {
        return None;
    }
    let header_length = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    let text = String::from_utf8_lossy(bytes.get(8..8 + header_length)?);
    let header = json::parse(&text).ok()?;
    if number(header.get("version")) != Some(1.0) {
        return None;
    }
    let start = (8 + header_length).div_ceil(4) * 4;
    let page_size = number(header.get("pageSize"))?;
    let page_count = number(header.get("pageCount"))?;
    let page_bytes = page_size * page_size * 3.0;
    let slice = |[offset, length]: [f64; 2]| subarray(bytes, start as f64 + offset, start as f64 + offset + length);
    let pages_of = |all: &[u8]| -> Vec<Vec<u8>> {
        (0..page_count as usize)
            .map(|p| subarray(all, p as f64 * page_bytes, (p + 1) as f64 * page_bytes).to_vec())
            .collect()
    };
    let grid = header.get("grid")?;
    let sets_json = header.get("sets")?.as_array()?;
    let mut sets = Vec::new();
    let mut pages = Vec::new();
    let mut grids = Vec::new();
    for set in sets_json {
        sets.push(LightmapSetInfo {
            name: set.get("name")?.as_str()?.to_owned(),
            kind: LightmapSetKind::parse(set.get("kind")?.as_str()?)?,
            hour: number(set.get("hour"))?,
            to_sun: triple(set.get("toSun"))?,
        });
        pages.push(pages_of(slice(range(set.get("lightmaps"))?)));
        grids.push(slice(range(set.get("grid"))?).to_vec());
    }
    let directions = if !sets_json.is_empty() && sets_json.iter().all(|set| set.get("directions").is_some()) {
        let mut all = Vec::new();
        for set in sets_json {
            all.push(pages_of(slice(range(set.get("directions"))?)));
        }
        Some(all)
    } else {
        None
    };
    Some(LightmapSets {
        page_size: page_size as usize,
        page_count: page_count as usize,
        moon: number(header.get("moon"))?,
        grid: LightmapSetsGrid {
            origin: triple(grid.get("origin"))?,
            size: triple(grid.get("size"))?,
            count: triple(grid.get("count"))?,
        },
        sets,
        pages,
        even: matches!(header.get("even"), Some(Value::Bool(true))),
        directions,
        grids,
    })
}

/// `LightmapMixSlot`: one slot of the mix, a set and its tint (linear RGB, 0 = off).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightmapMixSlot {
    pub set: usize,
    pub tint: [f64; 3],
}

/// `MIX_SLOTS`: slots the shader mixes; unused slots get a zero tint.
pub const MIX_SLOTS: usize = 4;

/// `MAX_ARRAY_LAYERS`: layers one texture array may have, the least WebGL2
/// and WebGPU both guarantee.
pub const MAX_ARRAY_LAYERS: usize = 256;

/// The mix every surface reads at draw time (SHAG's `MixState`, with the
/// mixer's `slots` and `revision`).
#[derive(Debug, Clone, PartialEq)]
pub struct LightmapMix {
    /// How many sets the sidecar has.
    pub set_count: usize,
    /// Set of each slot (a `Float32Array`).
    pub sets: [f32; MIX_SLOTS],
    /// Slot tints, xyz per slot (a `Float32Array`).
    pub tints: [f32; MIX_SLOTS * 3],
    /// The slots as given, up to [`MIX_SLOTS`].
    pub slots: Vec<LightmapMixSlot>,
    /// Counts the mixes that differed from the one before: unchanged, still
    /// things need no relighting.
    pub revision: u32,
}

impl LightmapMix {
    #[must_use]
    pub fn new(set_count: usize) -> Self {
        Self {
            set_count,
            sets: [0.0; MIX_SLOTS],
            tints: [0.0; MIX_SLOTS * 3],
            slots: Vec::new(),
            revision: 0,
        }
    }

    /// `setMix`: up to [`MIX_SLOTS`] sets with their tints.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn set_mix(&mut self, slots: &[LightmapMixSlot]) {
        self.slots.clear();
        self.slots.extend(slots.iter().take(MIX_SLOTS).copied());
        let mut changed = false;
        for i in 0..MIX_SLOTS {
            let slot = slots.get(i);
            let set = slot.map_or(0.0, |s| js_max(0.0, js_min(self.set_count as f64 - 1.0, s.set as f64))) as f32;
            if self.sets[i] != set {
                changed = true;
            }
            self.sets[i] = set;
            for c in 0..3 {
                // Stored as float32: compare as stored
                let tint = slot.map_or(0.0, |s| s.tint[c]) as f32;
                if self.tints[i * 3 + c] != tint {
                    changed = true;
                }
                self.tints[i * 3 + c] = tint;
            }
        }
        if changed {
            self.revision += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_lightmap_sets;

    /// A one-texel sidecar with a sky set, `extra` in its header.
    fn sidecar(extra: &str) -> Vec<u8> {
        let header = format!(
            concat!(
                r#"{{"version":1,"pageSize":1,"pageCount":1,"moon":0.3,{}"#,
                r#""grid":{{"origin":[0,0,0],"size":[1,1,1],"count":[1,1,1]}},"#,
                r#""sets":[{{"name":"sky","kind":"sky","hour":12,"toSun":[0,0,1],"lightmaps":[0,3],"grid":[3,8]}}]}}"#
            ),
            extra
        );
        let mut bytes = b"DCYC".to_vec();
        bytes.extend(u32::try_from(header.len()).expect("short").to_le_bytes());
        bytes.extend(header.as_bytes());
        bytes.resize(bytes.len().div_ceil(4) * 4, 0);
        bytes.extend([4, 32, 120, 0, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    }

    #[test]
    fn even_pages_say_so() {
        let even = parse_lightmap_sets(&sidecar(r#""even":true,"#)).expect("a sidecar");
        assert!(even.even);
        assert_eq!(even.pages[0][0], [4, 32, 120]);
        assert!(!parse_lightmap_sets(&sidecar("")).expect("a sidecar").even);
    }
}
