//! SHAG `src/engine/effects/SnowCover.ts`: settled snow on every surface
//! facing the sky. The settings, the attach bookkeeping and the
//! `snowParams` and `snowTint` uniforms are
//! [`shagger_shared::effects::snow_cover`]; [`SNOW_COVER_WGSL`] is the
//! plugin's `CUSTOM_FRAGMENT_DEFINITIONS` and `CUSTOM_FRAGMENT_BEFORE_FOG`
//! code as WGSL functions.
//!
//! Not drawn yet: SHAGGER's world shader has no hook for it. A surface with
//! snow calls `snow_cover` on its lit colour before the fog.

pub use shagger_shared::effects::snow_cover::*;

/// The fragment code. `color` is the lit colour, `base` the texture's
/// colour and `diffuse` the material's diffuse colour (`baseColor.rgb *
/// diffuseColor` is the surface's own colour), `normal` the world normal and
/// `position` the world position; `params` and `tint` are `snowParams` and
/// `snowTint`. Returns the colour with the snow mixed in.
pub const SNOW_COVER_WGSL: &str = r"
fn sn_hash(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}
fn sn_noise(p: vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(sn_hash(i), sn_hash(i + vec2f(1.0, 0.0)), f.x), mix(sn_hash(i + vec2f(0.0, 1.0)), sn_hash(i + vec2f(1.0, 1.0)), f.x), f.y);
}
fn snow_cover(color: vec3f, base: vec3f, diffuse: vec3f, normal: vec3f, position: vec3f, params: vec4f, tint: vec4f) -> vec3f {
    let up = normalize(normal).y;
    let p = floor(position.xz / params.y);
    let n = sn_noise(p / 13.0) * 0.6 + sn_noise(p / 3.0) * 0.3 + sn_hash(p) * 0.1;
    let threshold = 1.15 - 1.3 * params.x;
    let mask = smoothstep(params.z, params.z + 0.15, up) * step(threshold, n);
    let own = max(base * diffuse, vec3f(0.0));
    let lum = dot(own, vec3f(0.299, 0.587, 0.114));
    let grey = vec3f(dot(color, vec3f(0.299, 0.587, 0.114)) / max(lum, 0.04));
    let light = clamp(mix(grey, color / max(own, vec3f(0.04)), smoothstep(vec3f(0.03), vec3f(0.2), own)), vec3f(0.0), vec3f(2.5));
    let detail = mix(1.0, clamp(lum * 2.2, 0.6, 1.25), tint.w);
    return mix(color, tint.rgb * light * detail, mask);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rendering::effect_mesh::validate_wgsl;

    #[test]
    fn the_fragment_code_validates() {
        validate_wgsl(&format!(
            "{SNOW_COVER_WGSL}\n@fragment fn fs(@location(0) p: vec3f) -> @location(0) vec4f {{ return vec4f(snow_cover(vec3f(0.5), vec3f(0.4), vec3f(1.0), vec3f(0.0, 1.0, 0.0), p, vec4f(1.0, 3.0, 0.6, 0.0), vec4f(0.8, 0.83, 0.88, 0.35)), 1.0); }}"
        ));
    }
}
