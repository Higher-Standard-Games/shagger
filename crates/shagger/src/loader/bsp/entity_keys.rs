//! SHAG `src/engine/loader/bsp/EntityKeys.ts`.
//!
//! Readers for the text keys on a compiled map's entities (Quake 3 style):
//! vectors such as `origin`, the worldspawn's keys, and positions in
//! Babylon's axes. Missing or malformed keys read as `None`, never NaN.

use shagger_shared::js::{is_js_whitespace, js_string_to_number, js_trim};
use shagger_shared::server::simulation::types::Vec3;

use super::bsp_loader::{BspCommon, BspEntity, Properties};
use super::mesh::coordinates::q3_to_babylon;

/// `parseVec3`: three numbers from text such as `"12 -40 8"`, or `None`
/// when there are not exactly three finite numbers.
#[must_use]
pub fn parse_vec3(text: Option<&str>) -> Option<[f64; 3]> {
    let words: Vec<f64> = js_trim(text.unwrap_or(""))
        .split(is_js_whitespace)
        .filter(|w| !w.is_empty())
        .map(js_string_to_number)
        .collect();
    match words.as_slice() {
        [x, y, z] if words.iter().all(|v| v.is_finite()) => Some([*x, *y, *z]),
        // `"".split(/\s+/)` is `[""]`, one number (0): not three either.
        _ => None,
    }
}

/// `entityOrigin`: an entity's `origin` in Quake axes.
#[must_use]
pub fn entity_origin(entity: &BspEntity) -> Option<[f64; 3]> {
    parse_vec3(entity.properties.get("origin"))
}

/// `entityPosition`: an entity's `origin` in Babylon axes (Quake x, y, z is
/// Babylon x, z, y).
#[must_use]
pub fn entity_position(entity: &BspEntity) -> Option<Vec3> {
    entity_origin(entity).map(|[x, y, z]| {
        let [bx, by, bz] = q3_to_babylon(x, y, z);
        Vec3::new(bx, by, bz)
    })
}

/// `worldspawnKeys`: the map's worldspawn keys (empty when there is no map
/// or no worldspawn).
#[must_use]
pub fn worldspawn_keys(bsp: Option<&BspCommon>) -> Properties {
    bsp.and_then(|b| b.entities.iter().find(|e| e.classname == "worldspawn"))
        .map(|e| e.properties.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_three_numbers_only() {
        assert_eq!(parse_vec3(Some(" 12 -40\t8 ")), Some([12.0, -40.0, 8.0]));
        assert_eq!(parse_vec3(Some("1 2")), None);
        assert_eq!(parse_vec3(Some("1 2 x")), None);
        assert_eq!(parse_vec3(Some("1 2 Infinity")), None);
        assert_eq!(parse_vec3(Some("")), None);
        assert_eq!(parse_vec3(None), None);
    }

    #[test]
    fn position_swaps_to_babylon_axes() {
        let mut entity = BspEntity::default();
        entity.properties.set("origin", "1 2 3");
        assert_eq!(entity_position(&entity), Some(Vec3::new(1.0, 3.0, 2.0)));
    }
}
