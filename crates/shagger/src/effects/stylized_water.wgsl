// SHAG's stylised water (MIT): WORLD_POSITION_VERTEX (the mesh comes in
// world space) and StylizedWater's fragment shader.

struct Water {
    view_proj: mat4x4f,
    // xy: grid origin (world x, z), zw: 1 / grid size
    shore_rect: vec4f,
    shallow: vec4f,
    deep: vec4f,
    foam: vec4f,
    eye: vec4f,
    to_sun: vec4f,
    // x: brightness, y: foam, z: glints, w: pixel size (world units)
    look: vec4f,
    // xy: flow (world units per second along x, z), z: time, w: maxDistance
    flow_time: vec4f,
};

@group(0) @binding(0) var<uniform> water: Water;
@group(1) @binding(0) var shore: texture_2d<f32>;
@group(1) @binding(1) var shore_sampler: sampler;

fn hash(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2f(1.0, 0.0)), f.x), mix(hash(i + vec2f(0.0, 1.0)), hash(i + vec2f(1.0, 1.0)), f.x), f.y);
}

struct WaterOut {
    @builtin(position) position: vec4f,
    @location(0) world: vec3f,
};

@vertex
fn vs_water(@location(0) position: vec3f) -> WaterOut {
    var out: WaterOut;
    out.world = position;
    out.position = water.view_proj * vec4f(position, 1.0);
    return out;
}

@fragment
fn fs_water(in: WaterOut) -> @location(0) vec4f {
    let look = water.look;
    let time = water.flow_time.z;
    let px = max(0.5, look.w);
    let cell = floor(in.world.xz / px);
    let p = cell * px;
    let d = textureSampleLevel(shore, shore_sampler, (p - water.shore_rect.xy) * water.shore_rect.zw, 0.0).r * water.flow_time.w;
    let drift = p - water.flow_time.xy * time;
    let n = noise(drift * 0.03) * 0.6 + noise(drift * 0.09) * 0.4;

    var color = mix(water.shallow.rgb, water.deep.rgb, smoothstep(2.0, 36.0, d + (n - 0.5) * 10.0));
    // Lighter streaks drifting with the current
    color += (smoothstep(0.62, 0.78, n) * 0.08) * vec3f(0.8, 0.95, 1.0);

    // Ripple lines that run along the bank and roll in towards it
    let band = sin(d * 0.42 + time * 1.5 + n * 2.5);
    let ripple = step(0.9, band) * (1.0 - smoothstep(8.0, 26.0, d));
    // Foam at the edge, ragged and moving
    let edge = d + (noise(p * 0.12 + vec2f(time * 0.35, -time * 0.2)) - 0.5) * 5.0;
    let foam = 1.0 - smoothstep(1.5, 4.5, edge);
    color = mix(color, water.foam.rgb, clamp(max(foam * 0.9, ripple * 0.4) * look.y, 0.0, 1.0));

    // Sun glints: sparse pixels that flash, brighter looking towards the sun
    let view = normalize(in.world - water.eye.xyz);
    let mirrored = reflect(view, vec3f(0.0, 1.0, 0.0));
    let towards = pow(max(0.0, dot(mirrored, water.to_sun.xyz)), 3.0);
    let flash = step(0.994 - towards * 0.02, hash(cell + floor(time * 4.0 + hash(cell) * 4.0)));
    color += flash * look.z * (0.4 + towards) * vec3f(1.0, 0.95, 0.85) * (1.0 - foam);

    return vec4f(color * look.x, 1.0);
}
