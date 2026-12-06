// Port of SHAG src/engine/rendering/SeeThrough.ts's ghost and ink shaders.
//
// `vs_ghost` / `fs_ghost`: the world drawn again where the cut takes it
// away, writing each cut fragment's distance from the eye and its rim
// (GHOST_FRAGMENT). `fs_ink`: ink lines and a faint wash over the scene
// from that (INK_FRAGMENT). The world's own cut is in world.wgsl.
//
// Babylon's post-process UV (origin bottom left, v up); `tex` and `ghost_at`
// flip v where they sample a wgpu target (origin top left).

struct Ghost {
    view_proj: mat4x4f,
    // xyz the eye, w the ghost target's height in pixels
    eye: vec4f,
    // aim: the target xyz and its distance from the eye
    aim: vec4f,
    // circle centre (screen pixels, origin bottom left) and radius; w unused
    circle: vec4f,
    // x lift, y margin, z rim softness
    params: vec4f,
    // x 1 for blocker boxes only, y share kept
    mode: vec4f,
    // xy screen pixels per ghost pixel
    scale: vec4f,
    boxes: array<vec4f, 16>,
};

struct Ink {
    // xy the ghost's texel
    texel: vec4f,
    // x silhouette step (world units), y crease (share of the depth), z line opacity, w wash opacity
    ink: vec4f,
    ink_color: vec4f,
    // xy the output's texel
    screen_texel: vec4f,
};

@group(0) @binding(0) var<uniform> g: Ghost;
@group(0) @binding(1) var<uniform> k: Ink;
@group(0) @binding(2) var source: texture_2d<f32>;
@group(0) @binding(3) var ghost: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var nearest_sampler: sampler;

fn see_bayer(p: vec2f) -> f32 {
    let x = i32(p.x) % 4;
    let y = i32(p.y) % 4;
    var m = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    return (m[x + y * 4] + 0.5) / 16.0;
}

fn see_in_box(p: vec3f, a: vec4f, b: vec4f) -> f32 {
    if (all(p >= a.xyz) && all(p <= b.xyz)) {
        return a.w;
    }
    return 0.0;
}

// seeThroughCut: whether the fragment is in the cut, and its rim (rim.y 1 when cut)
fn see_cut(world: vec3f, frag: vec2f) -> vec2f {
    let d = (frag - g.circle.xy) / max(g.circle.z, 1.0);
    let r = length(d);
    if (r >= 1.0 || world.y < g.aim.y + g.params.x) {
        return vec2f(0.0);
    }
    if (distance(world, g.eye.xyz) > g.aim.w - g.params.y) {
        return vec2f(0.0);
    }
    var rim = smoothstep(1.0 - g.params.z, 1.0, r);
    if (g.mode.x > 0.5) {
        // Only what blocks the target, by its fade, and a share kept: see-through, not cut away
        var f = 0.0;
        for (var i = 0; i < 8; i++) {
            f = max(f, see_in_box(world, g.boxes[i * 2], g.boxes[i * 2 + 1]));
        }
        if (f <= 0.0) {
            return vec2f(0.0);
        }
        rim = 1.0 - (1.0 - rim) * f * (1.0 - g.mode.y);
    }
    return vec2f(rim, 1.0);
}

// --- ghost

struct GhostOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
};

@vertex
fn vs_ghost(@location(0) position: vec3f) -> GhostOut {
    var out: GhostOut;
    out.world = position;
    out.clip = g.view_proj * vec4f(position, 1.0);
    return out;
}

@fragment
fn fs_ghost(in: GhostOut) -> @location(0) vec4f {
    // The ghost may be smaller than the screen: compare in screen pixels
    let fc = vec2f(in.clip.x, g.eye.w - in.clip.y);
    let cut = see_cut(in.world, fc * g.scale.xy);
    if (cut.y < 0.5) {
        discard;
    }
    return vec4f(distance(in.world, g.eye.xyz), cut.x, 0.0, 1.0);
}

// --- ink

struct FullOut {
    @builtin(position) position: vec4f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> FullOut {
    let xy = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    var out: FullOut;
    out.position = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

fn ghost_at(uv: vec2f) -> vec2f {
    return textureSampleLevel(ghost, nearest_sampler, vec2f(uv.x, 1.0 - uv.y), 0.0).rg;
}

@fragment
fn fs_ink(in: FullOut) -> @location(0) vec4f {
    let uv = vec2f(in.position.x * k.screen_texel.x, 1.0 - in.position.y * k.screen_texel.y);
    let texel = k.texel.xy;
    let color = textureSampleLevel(source, linear_sampler, vec2f(uv.x, 1.0 - uv.y), 0.0);
    let here = ghost_at(uv);
    let sl = ghost_at(uv - vec2f(texel.x, 0.0));
    let sr = ghost_at(uv + vec2f(texel.x, 0.0));
    let sd = ghost_at(uv - vec2f(0.0, texel.y));
    let su = ghost_at(uv + vec2f(0.0, texel.y));
    let c = here.x;
    let l = sl.x;
    let r = sr.x;
    let d = sd.x;
    let u = su.x;
    var line = 0.0;
    var rim = here.y;
    if (c <= 0.0) {
        // Outside the cut shapes: a silhouette where a neighbour is inside
        let near = max(max(l, r), max(d, u));
        if (near > 0.0) {
            line = 1.0;
            rim = max(max(sl.y, sr.y), max(sd.y, su.y));
        }
    } else {
        // Inside: a step in depth (one shape in front of another) or a crease (a corner, an edge)
        let lx = select(c, l, l > 0.0);
        let rx = select(c, r, r > 0.0);
        let dy = select(c, d, d > 0.0);
        let uy = select(c, u, u > 0.0);
        let depth_step = max(max(c - lx, c - rx), max(c - dy, c - uy));
        let bend_x = abs(1.0 / lx + 1.0 / rx - 2.0 / c) * c;
        let bend_y = abs(1.0 / dy + 1.0 / uy - 2.0 / c) * c;
        if (depth_step > k.ink.x || max(bend_x, bend_y) > k.ink.y) {
            line = 1.0;
        }
    }
    let fade = 1.0 - rim;
    var out = color.rgb;
    if (c > 0.0) {
        out = mix(out, k.ink_color.rgb, k.ink.w * fade);
    }
    out = mix(out, k.ink_color.rgb, line * k.ink.z * fade);
    return vec4f(out, color.a);
}
