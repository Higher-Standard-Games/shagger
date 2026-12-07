// SHAG's chimney smoke (MIT): SmokePlumes' vertex and fragment shaders.
// Needs EFFECT_COMMON_WGSL (bayer4, effect_noise) before it.

struct Smoke {
    view_proj: mat4x4f,
    camera_right: vec4f,
    camera_up: vec4f,
    wind: vec4f,
    // x: rise height, y: start size, z: end size, w: seconds per life
    plume: vec4f,
    color: vec4f,
    lit_color: vec4f,
    // xy: light direction on screen (towards the sun), z: time, w: opacity
    sun_time_opacity: vec4f,
    // x world units per art pixel (0 = smooth), y alpha levels (0 = smooth)
    pixel: vec4f,
};

@group(0) @binding(0) var<uniform> smoke: Smoke;

struct PuffIn {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    // x: life phase 0..1, y: random 0..1, z: plume seed
    @location(2) puff: vec3f,
};

struct PuffOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) life: f32,
    @location(2) seed: f32,
    @location(3) size: f32,
};

@vertex
fn vs_smoke(in: PuffIn) -> PuffOut {
    let time = smoke.sun_time_opacity.z;
    let plume = smoke.plume;
    let right = smoke.camera_right.xyz;
    let up = smoke.camera_up.xyz;
    let life = fract(time / plume.w + in.puff.x);
    let rise = plume.x * (life * (1.6 - 0.6 * life));
    let sway = sin(time * 0.9 + in.puff.y * 6.2831 + life * 4.0) * 6.0 * life;
    let center = in.position + vec3f(0.0, rise, 0.0) + smoke.wind.xyz * life * plume.w + right * sway;
    let size = mix(plume.y, plume.z, sqrt(life)) * (0.8 + 0.4 * in.puff.y);
    let angle = in.puff.y * 6.2831 + life * (in.puff.y - 0.5) * 2.0;
    let corner = in.uv * 2.0 - 1.0;
    let r = vec2f(corner.x * cos(angle) - corner.y * sin(angle), corner.x * sin(angle) + corner.y * cos(angle));
    let p = center + (right * r.x + up * r.y) * size * 0.5;
    var out: PuffOut;
    out.position = smoke.view_proj * vec4f(p, 1.0);
    out.uv = in.uv;
    out.life = life;
    out.seed = in.puff.y + in.puff.z;
    out.size = size;
    return out;
}

@fragment
fn fs_smoke(in: PuffOut) -> @location(0) vec4f {
    let pixel = smoke.pixel.xy;
    // Pixel art: the puff drawn on a grid of art pixels, its alpha in steps with an ordered dither
    var uv = in.uv;
    var cell = vec2f(0.0);
    if pixel.x > 0.0 {
        let n = max(2.0, floor(in.size / pixel.x));
        cell = floor(in.uv * n);
        uv = (cell + 0.5) / n;
    }
    let c = uv * 2.0 - 1.0;
    let d = length(c) + (effect_noise(uv * 5.0 + in.seed * 13.0) - 0.5) * 0.35;
    let body = 1.0 - smoothstep(0.35, 1.0, d);
    let fade = smoothstep(0.0, 0.12, in.life) * (1.0 - smoothstep(0.45, 1.0, in.life));
    var a = body * fade * smoke.sun_time_opacity.w;
    if pixel.y > 0.0 {
        let steps = a * pixel.y;
        let base = floor(steps);
        a = (base + step(bayer4(cell + in.seed * 7.0), steps - base)) / pixel.y;
    }
    if a < 0.004 {
        discard;
    }
    let lit = clamp(0.5 + 0.5 * dot(c, smoke.sun_time_opacity.xy), 0.0, 1.0);
    return vec4f(mix(smoke.color.rgb, smoke.lit_color.rgb, lit), a);
}
