// SHAG's ground light (MIT): GroundLight's board and column shaders, from
// GLSL. Needs EFFECT_COMMON_WGSL (bayer4) before it.

struct Ground {
    view_proj: mat4x4f,
    // xy: board origin (world x, z), zw: cols, rows
    board: vec4f,
    // x: cell size, y: time, z: pixel block (0 = smooth), w: opacity
    params: vec4f,
    area_color: vec4f,
    danger_color: vec4f,
    path_color: vec4f,
    // xyz centre, w radius (0 = off)
    rings: array<vec4f, 4>,
    // rgb, w style (1 pulse, 2 dashes)
    ring_colors: array<vec4f, 4>,
    // x: time, y: pixel block (0 = smooth), z: opacity
    column_params: vec4f,
};

@group(0) @binding(0) var<uniform> ground: Ground;
@group(1) @binding(0) var field: texture_2d<f32>;
@group(1) @binding(1) var field_sampler: sampler;

// GLSL's pow(x, 2.0), which drivers fold to x * x; WGSL's pow is undefined
// below 0.
fn sq(x: f32) -> f32 {
    return x * x;
}

// GLSL's smoothstep, also with the edges reversed.
fn glsl_smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn ring_light(p: vec2f, ring: vec4f, color: vec4f, time: f32) -> vec3f {
    if ring.w <= 0.0 {
        return vec3f(0.0);
    }
    let d = p - ring.xz;
    let r = length(d);
    let pulse = select(1.0, 0.75 + 0.25 * sin(time * 4.0), color.w > 0.5 && color.w < 1.5);
    var rim = exp(-sq((r - ring.w) / 3.0));
    var inner = glsl_smoothstep(ring.w, 0.0, r) * 0.35;
    let halo = exp(-sq(max(0.0, r - ring.w) / 10.0)) * 0.25;
    if color.w > 1.5 {
        let a = atan2(d.y, d.x) + time * 1.2;
        rim *= step(0.5, fract(a * 6.0 / 6.2831853));
        inner *= 0.4;
    }
    return color.rgb * (rim + inner + halo) * pulse;
}

struct BoardOut {
    @builtin(position) position: vec4f,
    @location(0) world: vec3f,
};

@vertex
fn vs_board(@location(0) position: vec3f) -> BoardOut {
    var out: BoardOut;
    out.world = position;
    out.position = ground.view_proj * vec4f(position, 1.0);
    return out;
}

@fragment
fn fs_board(in: BoardOut) -> @location(0) vec4f {
    let params = ground.params;
    let cell = params.x;
    let time = params.y;
    var p = in.world.xz;
    if params.z > 0.0 {
        p = (floor(p / params.z) + 0.5) * params.z;
    }
    let local = (p - ground.board.xy) / cell;
    let size = ground.board.zw;
    // Smooth (linear) and per-cell (crisp) reads of the field
    let smooth_f = textureSampleLevel(field, field_sampler, local / size, 0.0);
    let cell_f = textureSampleLevel(field, field_sampler, (floor(local) + 0.5) / size, 0.0);

    // The area: a pool with a bright rim where the filtered value crosses a half
    let area = glsl_smoothstep(0.42, 0.62, smooth_f.r);
    let rim = exp(-sq((smooth_f.r - 0.5) * 7.0)) * step(0.02, smooth_f.r);
    var light = ground.area_color.rgb * (area * 0.09 + rim * 0.5);

    // Faint cell lines on open cells, stronger inside the area
    let f = fract(local);
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) * cell;
    let line = (1.0 - glsl_smoothstep(0.5, 1.8, edge)) * cell_f.b;
    light += ground.area_color.rgb * line * (0.04 + area * 0.12);

    // Danger: a pulsing fill with hatching
    let hatch = step(0.55, fract((p.x + p.y) / 14.0 - time * 0.6));
    let pulse = 0.6 + 0.4 * sin(time * 6.0);
    light += ground.danger_color.rgb * cell_f.g * (0.18 + 0.22 * hatch) * pulse;
    light += ground.danger_color.rgb * exp(-sq((smooth_f.g - 0.5) * 7.0)) * step(0.02, smooth_f.g) * 0.6 * pulse;

    // The path: a warm dot in each cell's middle, with a small halo
    let dot_d = length((fract(local) - 0.5) * cell);
    let dot_core = 1.0 - glsl_smoothstep(cell * 0.09, cell * 0.13, dot_d);
    light += ground.path_color.rgb * cell_f.a * (dot_core * 1.4 + exp(-sq(dot_d / (cell * 0.25))) * 0.35 + 0.06);

    for (var i = 0; i < 4; i++) {
        light += ring_light(p, ground.rings[i], ground.ring_colors[i], time);
    }

    light *= params.w;
    if params.z > 0.0 {
        // Dithered bands, like a few shades of pixel art
        let level = max(max(light.r, light.g), light.b);
        let banded = floor(level * 4.0 + bayer4(in.world.xz / params.z)) / 4.0;
        light *= select(0.0, banded / level, level > 0.0);
    }
    return vec4f(light, 1.0);
}

struct ColumnOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) world: vec3f,
};

@vertex
fn vs_column(@location(0) position: vec3f, @location(1) uv: vec2f, @location(2) color: vec4f) -> ColumnOut {
    var out: ColumnOut;
    out.uv = uv;
    out.color = color;
    out.world = position;
    out.position = ground.view_proj * vec4f(position, 1.0);
    return out;
}

@fragment
fn fs_column(in: ColumnOut) -> @location(0) vec4f {
    let params = ground.column_params;
    // uv.y: 0 at the ground, 1 at the top; uv.x across the face
    let up = in.uv.y;
    let fade = pow(max(1.0 - up, 0.0), 2.2);
    let sides = 0.55 + 0.45 * glsl_smoothstep(0.0, 0.12, min(in.uv.x, 1.0 - in.uv.x));
    let shimmer = 0.85 + 0.15 * sin(params.x * 3.0 + up * 9.0);
    var level = fade * sides * shimmer * params.z * 0.55;
    if params.y > 0.0 {
        level = floor(level * 4.0 + bayer4(vec2f(in.world.x + in.world.z, in.world.y) / params.y)) / 4.0;
    }
    return vec4f(in.color.rgb * level, 1.0);
}
