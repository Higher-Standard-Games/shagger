//! Port of SHAG `src/engine/lighting/FlickerLights.ts`: flickering lamps on
//! top of baked light. The lamps and their swing are
//! `shagger_shared::lighting::flicker_lights`, re-exported here;
//! [`dynamic_lights`] hands them to the renderer as SHAG's cluster does.
//!
//! What changed: SHAG adds each lamp to its dynamic light cluster. Pass
//! [`dynamic_lights`] (with any other dynamic lights) to
//! `WorldRenderer::set_dynamic_lights` and `ModelRenderer::set_dynamic_lights`
//! each frame; at most `MAX_DYNAMIC_LIGHTS` reach the shaders. SHAG keeps the
//! lamps out of water captures (`excludeFromWaterCapture`): leave them out of
//! what the water's reflection draws with.

use glam::Vec3;

use crate::rendering::dynamic_lights::DynamicLight;
pub use shagger_shared::lighting::flicker_lights::*;

/// One Babylon point light as the cluster hands it to materials: diffuse is
/// the colour times the intensity, specular black.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn lamp_light(origin: [f64; 3], color: [f64; 3], intensity: f64, radius: f64) -> DynamicLight {
    let v = |a: [f64; 3]| Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32);
    DynamicLight {
        position: v(origin),
        diffuse: v(color) * intensity as f32,
        specular: Vec3::ZERO,
        range: radius as f32,
    }
}

/// The lamps as dynamic lights this frame.
#[must_use]
pub fn dynamic_lights(lights: &FlickerLights) -> Vec<DynamicLight> {
    lights
        .lights()
        .iter()
        .map(|l| lamp_light(l.spec.origin, l.spec.color, l.intensity, l.spec.radius))
        .collect()
}
