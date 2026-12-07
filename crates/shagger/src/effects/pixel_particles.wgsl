// SHAG's pixel particles (MIT): PixelParticles' vertex and fragment
// shaders.

struct Particles {
    view_proj: mat4x4f,
    camera_right: vec4f,
    camera_up: vec4f,
    // x: 0 motes, 1 embers, 2 fall; y: speck size, world units; z: seconds per life (embers); w: rise (embers)
    kind: vec4f,
    // Motes, rain and snow: box centre (xyz) and size (w)
    box_: vec4f,
    // xyz drift, w time
    drift_time: vec4f,
    // Rain and snow: x streak length (0 = square speck), y sway, z box height (0 = box.w)
    shape: vec4f,
    color: vec4f,
    // rgb hot colour, w intensity
    hot_intensity: vec4f,
};

@group(0) @binding(0) var<uniform> particles: Particles;

struct SpeckIn {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    // xyz: random 0..1, w: life phase 0..1
    @location(2) speck: vec4f,
};

struct SpeckOut {
    @builtin(position) position: vec4f,
    @location(0) glow: f32,
    @location(1) heat: f32,
};

@vertex
fn vs_particles(in: SpeckIn) -> SpeckOut {
    let time = particles.drift_time.w;
    let drift = particles.drift_time.xyz;
    let kind = particles.kind;
    let box_ = particles.box_;
    let shape = particles.shape;
    let right = particles.camera_right.xyz;
    let r = in.speck.xyz;
    var p: vec3f;
    var glow: f32;
    var heat = 0.0;
    var along = particles.camera_up.xyz;
    var extent = kind.y;
    if kind.x > 1.5 {
        // Fall: drift is the velocity; snow also sways on its own slow loop
        let sway = vec3f(sin(time * 0.9 + r.x * 6.28), 0.0, cos(time * 0.7 + r.z * 6.28)) * shape.y;
        // The box may be lower than it is wide (shape.z, 0 = a cube)
        let size = vec3f(box_.w, select(box_.w, shape.z, shape.z > 0.0), box_.w);
        let local = fract(r + (drift * time * (0.8 + 0.4 * r.y) + sway - box_.xyz) / size) - 0.5;
        p = box_.xyz + local * size;
        let edge = 1.0 - smoothstep(0.36, 0.5, max(max(abs(local.x), abs(local.y)), abs(local.z)));
        glow = (0.55 + 0.45 * r.z) * edge;
        if shape.x > 0.0 {
            along = normalize(drift);
            extent = shape.x;
        }
    } else if kind.x < 0.5 {
        // Wander: a slow drift plus a small loop of its own, wrapped into the box round the centre
        let wander = drift * time
            + vec3f(sin(time * 0.31 + r.x * 6.28), sin(time * 0.23 + r.y * 6.28) * 0.6, cos(time * 0.27 + r.z * 6.28)) * 9.0;
        let local = fract(r + (wander - box_.xyz) / box_.w) - 0.5;
        p = box_.xyz + local * box_.w;
        // Twinkle, and fade towards the box's edges so wrapping never shows
        let edge = 1.0 - smoothstep(0.32, 0.5, max(max(abs(local.x), abs(local.y)), abs(local.z)));
        glow = (0.35 + 0.65 * pow(0.5 + 0.5 * sin(time * (0.7 + r.y * 1.6) + r.z * 40.0), 3.0)) * edge;
    } else {
        let life = fract(time / kind.z + in.speck.w);
        let sway = sin(time * 1.7 + r.x * 6.28 + life * 5.0) * 7.0 * life;
        p = in.position + vec3f((r.x - 0.5) * 14.0, kind.w * life * (0.6 + 0.4 * r.y), (r.z - 0.5) * 14.0) + right * sway;
        // Flicker while it burns, out at the end of its life
        glow = (1.0 - smoothstep(0.55, 1.0, life)) * smoothstep(0.0, 0.05, life) * (0.75 + 0.25 * sin(time * 23.0 + r.y * 50.0));
        heat = 1.0 - life;
    }
    let corner = in.uv - 0.5;
    p += right * corner.x * kind.y + along * corner.y * extent;
    var out: SpeckOut;
    out.position = particles.view_proj * vec4f(p, 1.0);
    out.glow = glow;
    out.heat = heat;
    return out;
}

@fragment
fn fs_particles(in: SpeckOut) -> @location(0) vec4f {
    let a = in.glow * particles.hot_intensity.w;
    if a < 0.004 {
        discard;
    }
    return vec4f(mix(particles.color.rgb, particles.hot_intensity.rgb, in.heat) * a, 1.0);
}
