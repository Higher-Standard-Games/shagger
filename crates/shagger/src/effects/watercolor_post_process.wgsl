// Port of SHAG src/engine/effects/WatercolorPostProcess.ts's GLSL: the
// watercolour's passes, depth → density → blur H → blur V → composite.
//
// The GLSL works in Babylon's post-process UV (origin bottom left, v up);
// so does this, and `tex` flips v where it samples a wgpu target (origin top
// left). The paper is a raw upload, row 0 at v 0 in both, and is sampled
// without a flip. Every sample is `textureSampleLevel` at level 0 (the
// targets have no mips; WGSL allows that in the dabs' non-uniform loops),
// and the paper's `texture2D(.., 1.5)` bias is the explicit level it gives.
//
// The depth pass stands in for Babylon's DepthRenderer: it turns the
// scene's depth buffer into the linear view depth that renderer writes,
// (z_clip + near) / (near + far) with a half-range (WebGPU) projection,
// 1 where nothing was drawn.

struct Uniforms {
    texel: vec2f,
    screen: vec2f,
    paper_offset: vec2f,
    // Blur: the step in UV; radius in w of paper_color.
    direction: vec2f,
    // rgb paper colour, w blur radius
    paper_color: vec4f,
    ink_color: vec4f,
    // x wobble px, y wobble feature size px, z ink strength, w darkest density
    paint: vec4f,
    // x pigment mix, y distance fade, z sky wash
    wash: vec4f,
    // one pigment's density per unit of grey density (mean 1)
    pigment_abs: vec4f,
    // x paper scale px, y relief, z grain, w the paper's mip level
    paper: vec4f,
    // x edge darkening, y gaps, z bleed, w wet edge
    edges: vec4f,
    // x strength, y width px, z wobble px, w relative depth jump
    outline: vec4f,
    // x strength, y length px, z width px
    dabs: vec4f,
    // x near, y far
    depth: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// Babylon's textureSampler: the pass's input.
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var density_map: texture_2d<f32>;
@group(0) @binding(3) var depth_map: texture_2d<f32>;
@group(0) @binding(4) var paper_map: texture_2d<f32>;
@group(0) @binding(5) var clamp_sampler: sampler;
@group(0) @binding(6) var paper_sampler: sampler;

@group(0) @binding(7) var scene_depth: texture_depth_2d;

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

// vUV at this fragment.
fn uv_of(position: vec4f) -> vec2f {
    let uv = position.xy * u.texel;
    return vec2f(uv.x, 1.0 - uv.y);
}

fn tex(t: texture_2d<f32>, uv: vec2f) -> vec4f {
    return textureSampleLevel(t, clamp_sampler, vec2f(uv.x, 1.0 - uv.y), 0.0);
}

fn hash12(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn vnoise(p: vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2f(1.0, 0.0)), f.x), mix(hash12(i + vec2f(0.0, 1.0)), hash12(i + vec2f(1.0, 1.0)), f.x), f.y);
}

fn fbm(p_in: vec2f) -> f32 {
    var p = p_in;
    var v = 0.0;
    var a = 0.5;
    for (var i = 0; i < 4; i++) {
        v += a * vnoise(p);
        p = p * 2.03 + 17.1;
        a *= 0.5;
    }
    return v / 0.9375;
}

// --- depth

@fragment
fn fs_depth(in: VertexOut) -> @location(0) vec4f {
    let d = textureLoad(scene_depth, vec2i(in.position.xy), 0);
    let near = u.depth.x;
    let far = u.depth.y;
    if (d >= 1.0) {
        return vec4f(1.0);
    }
    let view_z = near * far / (far - d * (far - near));
    let clip_z = far * (view_z - near) / (far - near);
    return vec4f((clip_z + near) / (near + far));
}

// --- density

@fragment
fn fs_density(in: VertexOut) -> @location(0) vec4f {
    let v_uv = uv_of(in.position);
    let px = v_uv * u.screen + u.paper_offset;
    let q = px / u.paint.y;
    let w = vec2f(fbm(q), fbm(q + 17.3)) - 0.5;
    let uv = v_uv + w * u.paint.x * u.texel * 2.0;
    let c = pow(clamp(tex(source, uv).rgb, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
    var d = -log(clamp(c / u.paper_color.rgb, vec3f(1e-3), vec3f(1.0))) * u.paint.z;
    d = mix(d, vec3f((d.r + d.g + d.b) / 3.0) * u.pigment_abs.rgb, u.wash.x);
    // The darkest a wash gets: density rolls off toward paint.w at the same hue
    let g = (d.r + d.g + d.b) / 3.0;
    if (g > 1e-4) {
        d *= u.paint.w * (1.0 - exp(-g / u.paint.w)) / g;
    }
    let z = tex(depth_map, uv).r;
    if (z > 0.999) {
        d *= u.wash.z;
    } else {
        d *= 1.0 - u.wash.y * smoothstep(0.02, 0.5, z);
    }
    return vec4f(d, 1.0);
}

// --- blur

@fragment
fn fs_blur(in: VertexOut) -> @location(0) vec4f {
    let v_uv = uv_of(in.position);
    var acc = tex(source, v_uv);
    let taps = floor(u.paper_color.w + 0.5);
    if (taps < 1.0) {
        return acc;
    }
    let s = max(taps / 2.5, 0.5);
    var sum = 1.0;
    for (var i = 1; i <= 12; i++) {
        let fi = f32(i);
        if (fi > taps) {
            break;
        }
        let w = exp(-0.5 * fi * fi / (s * s));
        acc += w * (tex(source, v_uv + u.direction * fi) + tex(source, v_uv - u.direction * fi));
        sum += 2.0 * w;
    }
    return acc / sum;
}

// --- composite

fn Z(uv: vec2f) -> f32 {
    return tex(depth_map, uv).r;
}

// Depth discontinuity across a cross of half-width w px, relative to the nearer depth
fn depth_jump(uv: vec2f, w: f32) -> f32 {
    let o = u.texel * w;
    let a = Z(uv + vec2f(o.x, 0.0));
    let b = Z(uv - vec2f(o.x, 0.0));
    let c = Z(uv + vec2f(0.0, o.y));
    let d = Z(uv - vec2f(0.0, o.y));
    let e = Z(uv);
    let lo = min(min(min(a, b), min(c, d)), e);
    let hi = max(max(max(a, b), max(c, d)), e);
    return (hi - lo) / max(lo, 1e-3);
}

@fragment
fn fs_composite(in: VertexOut) -> @location(0) vec4f {
    let v_uv = uv_of(in.position);
    let px = v_uv * u.screen + u.paper_offset;
    var d = tex(density_map, v_uv).rgb;
    let b = tex(source, v_uv).rgb;

    // Brush dabs: discrete, overlapping flat marks of one colour each, the paint at
    // the dab's centre, laid along the washes' edges. Two layers of a jittered grid on
    // the sheet; a pixel takes the dab drawn last of those covering it, and a dab only
    // paints over the surface its centre is on (same depth).
    if (u.dabs.x > 0.0) {
        var painted = d;
        var cover = 0.0;
        let z_here = Z(v_uv);
        for (var layer = 0; layer < 2; layer++) {
            let cell = u.dabs.z * select(1.3, 2.2, layer == 0);
            let gi = floor(px / cell);
            var best = -1.0;
            for (var j = -1; j <= 1; j++) {
                for (var i = -1; i <= 1; i++) {
                    let id = gi + vec2f(f32(i), f32(j)) + f32(layer) * 71.3;
                    let c = (gi + vec2f(f32(i), f32(j)) + 0.2 + 0.6 * vec2f(hash12(id), hash12(id + 19.7))) * cell;
                    let cuv = (c - u.paper_offset) / u.screen;
                    if (cuv.x < 0.0 || cuv.y < 0.0 || cuv.x > 1.0 || cuv.y > 1.0) {
                        continue;
                    }
                    let zc = Z(cuv);
                    if (abs(zc - z_here) > 0.03 * max(z_here, zc) + 0.002) {
                        continue;
                    }
                    let e = u.texel * 5.0;
                    let grad = vec2f(
                        dot(tex(source, cuv + vec2f(e.x, 0.0)).rgb - tex(source, cuv - vec2f(e.x, 0.0)).rgb, vec3f(1.0)),
                        dot(tex(source, cuv + vec2f(0.0, e.y)).rgb - tex(source, cuv - vec2f(0.0, e.y)).rgb, vec3f(1.0)));
                    let ang = (fbm(c / 300.0 + 3.3) - 0.5) * 1.6 + (hash12(id + 5.1) - 0.5) * 0.5;
                    var dir = vec2f(cos(ang), sin(ang));
                    if (length(grad) > 0.02) {
                        dir = normalize(mix(dir, normalize(vec2f(-grad.y, grad.x)), 0.85));
                    }
                    let rel = px - c;
                    let q = vec2f(dot(rel, dir), dot(rel, vec2f(-dir.y, dir.x)));
                    let len = u.dabs.y * (0.6 + 0.6 * hash12(id + 3.0)) * select(0.6, 1.0, layer == 0);
                    let wid = u.dabs.z * (0.7 + 0.5 * hash12(id + 7.0)) * select(0.7, 1.0, layer == 0);
                    let along = abs(q.x) / (len * 0.5);
                    let across = abs(q.y) / (wid * 0.5);
                    let rag = (vnoise(vec2f(q.x / 3.0, id.x * 13.0 + id.y)) - 0.5) * 0.25;
                    let shape = along * along * along + across * across;
                    let m = 1.0 - smoothstep(0.85 + rag, 1.0 + rag, shape);
                    if (m <= 0.0) {
                        continue;
                    }
                    let order = hash12(id + 41.0);
                    if (order < best) {
                        continue;
                    }
                    best = order;
                    let col = tex(density_map, cuv).rgb;
                    painted = mix(painted, col * (1.0 + smoothstep(0.55, 0.95, shape) * 0.1), m);
                    cover = max(cover, m);
                }
            }
        }
        d = mix(d, painted, clamp(u.dabs.x, 0.0, 1.0) * cover);
    }

    // Wet edge: pigment pooled in a thin, crisp line where a wash dried, on its dense side
    if (u.edges.w > 0.0) {
        let t = u.texel * 1.5;
        let gx = tex(density_map, v_uv + vec2f(t.x, 0.0)).rgb - tex(density_map, v_uv - vec2f(t.x, 0.0)).rgb;
        let gy = tex(density_map, v_uv + vec2f(0.0, t.y)).rgb - tex(density_map, v_uv - vec2f(0.0, t.y)).rgb;
        let edge = length(vec2f(dot(gx, vec3f(1.0 / 3.0)), dot(gy, vec3f(1.0 / 3.0)))) * 0.5;
        let dense = step(0.0, dot(d - b, vec3f(1.0)));
        d *= 1.0 + clamp(edge * 3.0, 0.0, 0.8) * u.edges.w * dense;
    }

    // Colour bleeding: across a depth edge, where a noise lets it, the denser
    // neighbour's pigment runs over the edge
    if (u.edges.z > 0.0) {
        let jump = smoothstep(0.05, 0.2, depth_jump(v_uv, 3.0));
        let mask = smoothstep(0.45, 0.7, fbm(px / 45.0 + 9.7));
        d = mix(d, max(d, b), jump * mask * u.edges.z);
    }

    // Edge darkening (dense side) and gaps (light side) from the difference of Gaussians
    let dog = d - b;
    d += max(dog, vec3f(0.0)) * u.edges.x;
    d -= max(-dog, vec3f(0.0)) * u.edges.y;
    d = max(d, vec3f(0.0));

    // Granulation: pigment settles in the paper's valleys, most in mid-tones
    let sheet = textureSampleLevel(paper_map, paper_sampler, px / u.paper.x, u.paper.w);
    let dens = clamp((d.r + d.g + d.b) * (2.0 / 3.0), 0.0, 1.0);
    d *= 1.0 + (0.5 - sheet.r) * 1.6 * u.paper.z * dens * (1.0 - dens) * 4.0;

    // Ink outline from depth, wobbling and lifting off the paper with pressure
    if (u.outline.x > 0.0) {
        let wq = px / 70.0;
        let off = (vec2f(vnoise(wq), vnoise(wq + 31.7)) - 0.5) * u.outline.z * u.texel;
        let line = smoothstep(u.outline.w * 0.6, u.outline.w, depth_jump(v_uv + off, u.outline.y));
        let press = mix(1.0, smoothstep(0.25, 0.75, vnoise(px / 55.0 + 57.1)), 0.7);
        let tooth = smoothstep(0.25, 0.65, sheet.r * 0.7 + sheet.b * 0.3);
        d += u.ink_color.rgb * line * press * mix(1.0, tooth, 0.5) * u.outline.x;
    }

    let col = u.paper_color.rgb * (1.0 + (sheet.g - 0.5) * u.paper.y) * exp(-d);
    return vec4f(pow(max(col, vec3f(0.0)), vec3f(2.2)), 1.0);
}
