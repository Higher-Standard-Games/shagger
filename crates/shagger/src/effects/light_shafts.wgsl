// SHAG's light shafts (MIT): LightShafts' vertex and fragment shaders.

struct Shafts {
    view_proj: mat4x4f,
    eye: vec4f,
    to_sun: vec4f,
    // rgb colour, w intensity
    color: vec4f,
    // x time
    time: vec4f,
};

@group(0) @binding(0) var<uniform> shafts: Shafts;

struct ShaftIn {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    // x width, y length, z phase
    @location(2) shaft: vec3f,
};

struct ShaftOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) phase: f32,
};

@vertex
fn vs_shaft(in: ShaftIn) -> ShaftOut {
    let to_sun = shafts.to_sun.xyz;
    let mid = in.position + to_sun * in.shaft.y * 0.5;
    var side = cross(to_sun, normalize(shafts.eye.xyz - mid));
    let l = length(side);
    side = select(vec3f(1.0, 0.0, 0.0), side / l, l > 1e-4);
    let p = in.position + to_sun * (in.uv.y * in.shaft.y) + side * (in.uv.x * in.shaft.x * 0.5);
    var out: ShaftOut;
    out.position = shafts.view_proj * vec4f(p, 1.0);
    out.uv = in.uv;
    out.phase = in.shaft.z;
    return out;
}

@fragment
fn fs_shaft(in: ShaftOut) -> @location(0) vec4f {
    let time = shafts.time.x;
    var across = 1.0 - abs(in.uv.x);
    across = across * across * (3.0 - 2.0 * across);
    let streak = 0.6 + 0.4 * sin(in.uv.x * 7.0 + in.phase * 19.0 + sin(time * 0.31 + in.phase * 5.0) * 1.5);
    let along = smoothstep(0.0, 0.18, in.uv.y) * (1.0 - smoothstep(0.35, 1.0, in.uv.y));
    let breathe = 0.7 + 0.3 * sin(time * 0.55 + in.phase * 6.2831);
    let a = across * streak * along * breathe * shafts.color.w;
    return vec4f(shafts.color.rgb * a, 1.0);
}
