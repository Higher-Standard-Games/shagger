// Port of SHAG src/engine/effects/InkPostProcess.ts's GLSL: ink outlines
// from camera-space depth. `fs_mask` writes the edge mask into the colour's
// alpha (negative for marked meshes' lines); `fs_lines` draws the lines
// from it and puts the alpha back to 1.
//
// Babylon's post-process UV (origin bottom left, v up); `tex` and `depth_at`
// flip v where they sample a wgpu target (origin top left). The depths are
// camera-space Z, 0 where nothing is drawn, sampled nearest.

struct Uniforms {
    // xy depthTexel, z useMark (1 when the marked meshes' depth is bound)
    depth_texel: vec4f,
    // x step (world units), y crease (share of a pixel's size), z use extra depth, w far
    edge: vec4f,
    // x: 2 tan(fov / 2) / depth height, a pixel's size in the world per unit of depth;
    // y: the depth's relative precision (noise floor)
    pixel_angle: vec4f,
    // xy the lines' texelSize
    texel: vec4f,
    // x width (pixels), y style (0 pixel, 1 pencil, 2 both), z opacity, w wobble (pixels)
    line: vec4f,
    // Marked meshes' lines: x style, y width, z any marked
    marked: vec4f,
    // rgb ink colour, a paper grain
    ink_color: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// Babylon's textureSampler: the scene (mask) or the mask (lines).
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var depth_map: texture_2d<f32>;
@group(0) @binding(3) var extra_depth_map: texture_2d<f32>;
@group(0) @binding(4) var mark_map: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var depth_sampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let xy = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    var out: VertexOut;
    out.position = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

fn tex(uv: vec2f) -> vec4f {
    return textureSampleLevel(source, linear_sampler, vec2f(uv.x, 1.0 - uv.y), 0.0);
}

fn sample_depth(t: texture_2d<f32>, uv: vec2f) -> f32 {
    return textureSampleLevel(t, depth_sampler, vec2f(uv.x, 1.0 - uv.y), 0.0).r;
}

// --- mask

fn depth_at(uv: vec2f) -> f32 {
    var z = sample_depth(depth_map, uv);
    if (u.edge.z > 0.5) {
        let e = sample_depth(extra_depth_map, uv);
        if (e > 0.0 && (z <= 0.0 || e < z)) {
            z = e;
        }
    }
    return select(min(z, u.edge.w), u.edge.w, z <= 0.0);
}

// A marked mesh is the nearest thing drawn here
fn marked_at(uv: vec2f) -> bool {
    let m = sample_depth(mark_map, uv);
    return m > 0.0 && m <= depth_at(uv) * 1.002 + 0.5;
}

@fragment
fn fs_mask(in: VertexOut) -> @location(0) vec4f {
    // The mask is as large as the depth's drawn pixels
    let v_uv = vec2f(in.position.x * u.texel.x, 1.0 - in.position.y * u.texel.y);
    let dt = u.depth_texel.xy;
    let color = tex(v_uv);
    let zc = depth_at(v_uv);
    let wc = 1.0 / zc;
    let wl = 1.0 / depth_at(v_uv - vec2f(dt.x, 0.0));
    let wr = 1.0 / depth_at(v_uv + vec2f(dt.x, 0.0));
    let wd = 1.0 / depth_at(v_uv - vec2f(0.0, dt.y));
    let wu = 1.0 / depth_at(v_uv + vec2f(0.0, dt.y));
    // Leaving the plane, in world units; positive on the far side of a step
    let scale = 1.0 / (wc * wc);
    let dx = (wl + wr - 2.0 * wc) * scale;
    let dy = (wd + wu - 2.0 * wc) * scale;
    let far_side = max(dx, dy);
    let size = max(abs(dx), abs(dy));
    // Below a few steps of the depth's own precision is noise, not shape
    let floor_noise = 6.0 * zc * u.pixel_angle.y;
    let step_at = max(u.edge.x, floor_noise);
    let step_line = select(0.0, 1.0, far_side > step_at);
    let crease_at = max(u.edge.y * zc * u.pixel_angle.x, floor_noise);
    let crease_line = select(0.0, 1.0, size <= step_at && size > crease_at && zc < u.edge.w * 0.999);
    var a = max(step_line, crease_line);
    // A marked mesh's line: on it (creases) or just outside it (its silhouette)
    if (a > 0.0 && u.depth_texel.z > 0.5) {
        let marked = marked_at(v_uv) || marked_at(v_uv - vec2f(dt.x, 0.0)) || marked_at(v_uv + vec2f(dt.x, 0.0))
            || marked_at(v_uv - vec2f(0.0, dt.y)) || marked_at(v_uv + vec2f(0.0, dt.y));
        if (marked) {
            a = -a;
        }
    }
    return vec4f(color.rgb, a);
}

// --- lines

fn hash(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    let a = hash(i);
    let b = hash(i + vec2f(1.0, 0.0));
    let c = hash(i + vec2f(0.0, 1.0));
    let d = hash(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// The mask's lines of one kind: 1 unmarked (positive), -1 marked (negative)
fn mask_at(uv: vec2f, kind: f32) -> f32 {
    return max(0.0, tex(uv).a * kind);
}

// Hard: every pixel within reach of a mask pixel
fn pixel_line(v_uv: vec2f, reach: f32, kind: f32) -> f32 {
    for (var j = -3; j <= 3; j++) {
        for (var i = -3; i <= 3; i++) {
            let o = vec2f(f32(i), f32(j));
            if (abs(o.x) > reach || abs(o.y) > reach) {
                continue;
            }
            if (mask_at(v_uv + o * u.texel.xy, kind) > 0.5) {
                return 1.0;
            }
        }
    }
    return 0.0;
}

// Pencil: the mask splatted with a Gaussian, so a stair-stepped mask gives a
// smooth stroke; its width breathes along the line, it wobbles
fn pencil_line(v_uv: vec2f, width: f32, kind: f32, px: vec2f) -> f32 {
    let sigma = max(0.35, width * 0.5 * (0.6 + 0.8 * noise(px * 0.025)));
    let wobble = (vec2f(noise(px * 0.04), noise(px * 0.04 + 31.7)) * 2.0 - 1.0) * u.line.w;
    let q = v_uv + wobble * u.texel.xy;
    let reach = min(5.0, ceil(2.5 * sigma));
    var sum = 0.0;
    for (var j = -5; j <= 5; j++) {
        for (var i = -5; i <= 5; i++) {
            let o = vec2f(f32(i), f32(j));
            if (abs(o.x) > reach || abs(o.y) > reach) {
                continue;
            }
            sum += mask_at(q + o * u.texel.xy, kind) * exp(-dot(o, o) / (2.0 * sigma * sigma));
        }
    }
    // A straight one-pixel line sums to sigma * sqrt(2 pi) across it
    let a = smoothstep(0.05, 1.0, clamp(1.6 * sum / (sigma * 2.5066), 0.0, 1.0));
    // Graphite on paper: grain, and pressure that varies along the stroke
    let grain = 0.55 + 0.45 * hash(floor(px / 1.5));
    return a * mix(1.0, grain, u.ink_color.a) * (0.75 + 0.25 * noise(px * 0.06 + 7.0));
}

// One kind of line in a style: 0 pixel, 1 pencil, 2 both (a hard core in a pencil stroke)
fn styled(v_uv: vec2f, style: f32, width: f32, kind: f32, px: vec2f) -> f32 {
    if (style < 0.5) {
        return pixel_line(v_uv, max(0.0, width - 1.0), kind);
    }
    if (style < 1.5) {
        return pencil_line(v_uv, width, kind, px);
    }
    return max(pixel_line(v_uv, floor(max(0.0, width - 1.0) * 0.5), kind), pencil_line(v_uv, width, kind, px));
}

@fragment
fn fs_lines(in: VertexOut) -> @location(0) vec4f {
    let v_uv = vec2f(in.position.x * u.texel.x, 1.0 - in.position.y * u.texel.y);
    let color = tex(v_uv);
    let px = v_uv / u.texel.xy;
    var a = styled(v_uv, u.line.y, u.line.x, 1.0, px);
    if (u.marked.z > 0.5) {
        a = max(a, styled(v_uv, u.marked.x, u.marked.y, -1.0, px));
    }
    return vec4f(mix(color.rgb, u.ink_color.rgb, a * u.line.z), 1.0);
}
