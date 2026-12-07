// SHAG's low mist (MIT): LowMist's vertex and fragment shaders. Needs
// EFFECT_COMMON_WGSL (bayer4, effect_noise) before it.

struct LowMist {
    view_proj: mat4x4f,
    color: vec4f,
    // x amount, y time, z art pixel size (world units)
    mist: vec4f,
};

@group(0) @binding(0) var<uniform> low_mist: LowMist;

struct MistIn {
    // World position (each layer's quad moved to its place).
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    @location(2) seed: f32,
};

struct MistOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) world: vec2f,
    @location(2) seed: f32,
};

@vertex
fn vs_low_mist(in: MistIn) -> MistOut {
    var out: MistOut;
    out.position = low_mist.view_proj * vec4f(in.position, 1.0);
    out.uv = in.uv;
    out.world = in.position.xz;
    out.seed = in.seed;
    return out;
}

@fragment
fn fs_low_mist(in: MistOut) -> @location(0) vec4f {
    let mist = low_mist.mist;
    // Art pixels in world space, so the mist is drawn on the same grid however far
    let cell = floor(in.world / mist.z);
    let p = cell * mist.z;
    let drift = vec2f(mist.y * 9.0, mist.y * 3.5);
    let n = effect_noise((p + drift) / 260.0 + in.seed * 17.0) * 0.65
        + effect_noise((p - drift * 0.6) / 90.0 + in.seed * 5.0) * 0.35;
    // Thin towards the area's edges
    let e = min(in.uv, 1.0 - in.uv);
    let edge = smoothstep(0.0, 0.18, min(e.x, e.y));
    var a = smoothstep(0.35, 0.85, n) * edge * mist.x;
    // Alpha in steps with an ordered dither
    let steps = a * 4.0;
    a = (floor(steps) + step(bayer4(cell), fract(steps))) / 4.0;
    if a < 0.01 {
        discard;
    }
    return vec4f(low_mist.color.rgb, a * 0.55);
}
