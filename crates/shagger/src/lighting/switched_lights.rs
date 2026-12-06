//! Port of SHAG `src/engine/lighting/SwitchedLights.ts`: lamps that come on
//! during play, over a map's baked light. The lamps and their warm-up are
//! `shagger_shared::lighting::switched_lights`, re-exported here;
//! [`dynamic_lights`] hands the lit ones to the renderer.
//!
//! What changed: as `flicker_lights`; a lamp whose key is off is left out
//! (SHAG disables its light).

use super::flicker_lights::lamp_light;
use crate::rendering::dynamic_lights::DynamicLight;
pub use shagger_shared::lighting::switched_lights::*;

/// The lit lamps as dynamic lights this frame.
#[must_use]
pub fn dynamic_lights(lights: &SwitchedLights) -> Vec<DynamicLight> {
    lights
        .lights()
        .iter()
        .filter(|l| l.enabled)
        .map(|l| lamp_light(l.spec.origin, l.spec.color, l.intensity, l.spec.radius))
        .collect()
}
