//! SHAG `src/engine/effects/Flutter.ts`: cloth in the wind. The settings,
//! the attach bookkeeping and the `flutterParams` uniform are
//! [`shagger_shared::effects::flutter`]; [`FLUTTER_WGSL`] is the plugin's
//! `CUSTOM_VERTEX_UPDATE_POSITION` code as a WGSL function.
//!
//! Not drawn yet: SHAGGER's model and world shaders have no hook for it.
//! A material that flutters calls `flutter_position` on its local position
//! before the world matrix, with the frame's `flutterParams`.

pub use shagger_shared::effects::flutter::*;

/// The vertex code: the local position moved along the wind (and a little
/// across it) by its own phase. `params` is `flutterParams`.
pub const FLUTTER_WGSL: &str = r"
fn flutter_position(position: vec3f, params: vec4f) -> vec3f {
    let phase = dot(position, vec3f(0.11, 0.05, 0.13));
    let t = params.x;
    let d = sin(t * 5.0 + phase) * (0.6 + 0.4 * sin(t * 1.7 + phase * 0.5));
    return position + vec3f(params.z, 0.0, params.w) * d * params.y
        + vec3f(-params.w, 0.0, params.z) * d * params.y * 0.4;
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::effect_mesh::validate_wgsl;

    #[test]
    fn the_vertex_code_validates() {
        validate_wgsl(&format!(
            "{FLUTTER_WGSL}\n@vertex fn vs(@location(0) p: vec3f) -> @builtin(position) vec4f {{ return vec4f(flutter_position(p, vec4f(1.0, 2.0, 1.0, 0.0)), 1.0); }}"
        ));
    }
}
