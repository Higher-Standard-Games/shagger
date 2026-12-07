// SHAG's sky backdrop (MIT): SkyBackdrop's dome shaders, from GLSL. No
// sampler parameters and no sampling in branches.

struct Sky {
    view_proj: mat4x4f,
    eye: vec4f,
    centre: vec4f,
    zenith: vec4f,
    horizon: vec4f,
    ground: vec4f,
    glow_color: vec4f,
    // x light (scales everything), y glow strength, z layer count
    levels: vec4f,
    // per layer: x radius, y height, z base, w repeat
    layers: array<vec4f, 3>,
    hazes: vec4f,
    // x 1 to pin the layers' feet to the horizon line, y that line's slope
    foot: vec4f,
    // per layer: how far above the line its foot sits
    lifts: vec4f,
};

@group(0) @binding(0) var<uniform> sky: Sky;
@group(1) @binding(0) var tex0: texture_2d<f32>;
@group(1) @binding(1) var sampler0: sampler;
@group(1) @binding(2) var tex1: texture_2d<f32>;
@group(1) @binding(3) var sampler1: sampler;
@group(1) @binding(4) var tex2: texture_2d<f32>;
@group(1) @binding(5) var sampler2: sampler;

const TAU: f32 = 6.28318530718;

struct SkyOut {
    @builtin(position) position: vec4f,
    @location(0) dir: vec3f,
};

// The dome is kept round the eye (Babylon's infiniteDistance).
@vertex
fn vs_sky(@location(0) position: vec3f) -> SkyOut {
    var out: SkyOut;
    out.dir = position;
    out.position = sky.view_proj * vec4f(position + sky.eye.xyz, 1.0);
    return out;
}

// Where the view ray meets a ring: x u, y v (0..1 up the strip), z 1 if it does
fn ring(d: vec3f, l: vec4f, lift: f32) -> vec3f {
    let flat2 = d.xz;
    let len_flat = max(length(flat2), 1e-4);
    let dir = flat2 / len_flat;
    let o = sky.eye.xz - sky.centre.xz;
    let b = dot(o, dir);
    let c = dot(o, o) - l.x * l.x;
    let disc = b * b - c;
    let s = -b + sqrt(max(disc, 0.0));
    let p = o + dir * s;
    // Pinned: trace from the height that puts the foot at the line's angle at this distance
    let eye_y = mix(sky.eye.y, l.z - sky.foot.y * s - lift, sky.foot.x);
    let y = eye_y + d.y / len_flat * s;
    let v = (y - l.z) / l.y;
    let u = fract(atan2(p.y, p.x) / TAU * l.w);
    let hit = select(0.0, 1.0, length(d.xz) >= 1e-4 && disc >= 0.0 && s > 0.0 && v >= 0.0 && v < 1.0);
    return vec3f(u, clamp(v, 0.0, 0.999), hit);
}

fn glsl_smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4f {
    let d = normalize(in.dir);
    let horizon = sky.horizon.rgb;
    var color = select(
        mix(horizon, sky.ground.rgb, glsl_smoothstep(0.0, 0.18, -d.y)),
        mix(horizon, sky.zenith.rgb, glsl_smoothstep(0.0, 0.55, d.y)),
        d.y >= 0.0,
    );
    let light = sky.levels.x;
    color *= light;
    var glow = vec3f(0.0);
    let r2 = ring(d, sky.layers[2], sky.lifts.z);
    let r1 = ring(d, sky.layers[1], sky.lifts.y);
    let r0 = ring(d, sky.layers[0], sky.lifts.x);
    let a2 = textureSampleLevel(tex2, sampler2, vec2f(r2.x, 0.5 + r2.y * 0.5), 0.0);
    let a1 = textureSampleLevel(tex1, sampler1, vec2f(r1.x, 0.5 + r1.y * 0.5), 0.0);
    let a0 = textureSampleLevel(tex0, sampler0, vec2f(r0.x, 0.5 + r0.y * 0.5), 0.0);
    let g2 = textureSampleLevel(tex2, sampler2, vec2f(r2.x, r2.y * 0.5), 0.0).r * a2.a;
    let g1 = textureSampleLevel(tex1, sampler1, vec2f(r1.x, r1.y * 0.5), 0.0).r * a1.a;
    let g0 = textureSampleLevel(tex0, sampler0, vec2f(r0.x, r0.y * 0.5), 0.0).r * a0.a;
    // Far to near, each over the last
    let k2 = a2.a * r2.z * step(2.5, sky.levels.z);
    let k1 = a1.a * r1.z * step(1.5, sky.levels.z);
    let k0 = a0.a * r0.z * step(0.5, sky.levels.z);
    color = mix(color, mix(a2.rgb * light, horizon * light, sky.hazes.z), k2);
    glow = mix(glow, sky.glow_color.rgb * g2, k2);
    color = mix(color, mix(a1.rgb * light, horizon * light, sky.hazes.y), k1);
    glow = mix(glow, sky.glow_color.rgb * g1, k1);
    color = mix(color, mix(a0.rgb * light, horizon * light, sky.hazes.x), k0);
    glow = mix(glow, sky.glow_color.rgb * g0, k0);
    return vec4f(color + glow * sky.levels.y, 1.0);
}
