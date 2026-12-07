// SHAG's glow markers (MIT): GlowMarker's ring and column shaders. Needs
// EFFECT_COMMON_WGSL (bayer4) before it.

struct Marker {
    view_proj: mat4x4f,
    ring_world: mat4x4f,
    column_world: mat4x4f,
    // x: radius, y: time, z: pixel, w: intensity
    ring_params: vec4f,
    // x: height, y: time, z: pixel, w: intensity
    column_params: vec4f,
    // rgb colour, w: dashed (1) or whole (0)
    tint: vec4f,
};

@group(0) @binding(0) var<uniform> marker: Marker;

// GLSL's pow(x, 2.0), which drivers fold to x * x; WGSL's pow is undefined
// below 0.
fn sq(x: f32) -> f32 {
    return x * x;
}

fn band(v: f32, p: vec2f, pixel: f32) -> f32 {
    if pixel <= 0.0 {
        return v;
    }
    return floor(v * 4.0 + bayer4(p / pixel)) / 4.0;
}

struct RingOut {
    @builtin(position) position: vec4f,
    @location(0) local: vec2f,
    @location(1) world: vec3f,
};

@vertex
fn vs_ring(@location(0) position: vec3f) -> RingOut {
    var out: RingOut;
    out.local = position.xz;
    let w = marker.ring_world * vec4f(position, 1.0);
    out.world = w.xyz;
    out.position = marker.view_proj * w;
    return out;
}

@fragment
fn fs_ring(in: RingOut) -> @location(0) vec4f {
    let params = marker.ring_params;
    let radius = params.x;
    let pixel = params.z;
    var p = in.local;
    if pixel > 0.0 {
        p = (floor(p / pixel) + 0.5) * pixel;
    }
    let r = length(p);
    let width = max(2.0, radius * 0.08);
    let pulse = 0.8 + 0.2 * sin(params.y * 3.0);
    var rim = exp(-sq((r - radius) / width));
    if marker.tint.w > 0.5 {
        let a = atan2(p.y, p.x) + params.y * 0.8;
        rim *= step(0.45, fract(a * 8.0 / 6.2831853));
    }
    let inner = smoothstep(radius, 0.0, r) * 0.28;
    let halo = exp(-sq(max(0.0, r - radius) / (radius * 0.35))) * 0.22;
    // A second, smaller ring that swells out now and then
    let wave = fract(params.y * 0.45);
    let ripple = exp(-sq((r - radius * wave) / width)) * (1.0 - wave) * 0.45;
    var v = (rim + inner + halo + ripple) * pulse * params.w;
    v = band(v, in.world.xz, pixel);
    return vec4f(marker.tint.rgb * v, 1.0);
}

struct ColumnOut {
    @builtin(position) position: vec4f,
    @location(0) height: f32,
    @location(1) world: vec3f,
};

@vertex
fn vs_column(@location(0) position: vec3f) -> ColumnOut {
    var out: ColumnOut;
    out.height = position.y;
    let w = marker.column_world * vec4f(position, 1.0);
    out.world = w.xyz;
    out.position = marker.view_proj * w;
    return out;
}

@fragment
fn fs_column(in: ColumnOut) -> @location(0) vec4f {
    let params = marker.column_params;
    let t = clamp(in.height / max(params.x, 1.0), 0.0, 1.0);
    let fade = pow(1.0 - t, 2.2);
    // Motes drifting up: faint bands moving through the column
    let motes = 0.75 + 0.25 * sin(in.height * 0.25 - params.y * 2.5);
    var v = fade * motes * 0.35 * params.w;
    v = band(v, vec2f(in.world.x + in.world.z, in.world.y), params.z);
    return vec4f(marker.tint.rgb * v, 1.0);
}
