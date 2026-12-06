// Port of SHAG src/engine/rendering/PixelLayer.ts's COMPOSITE: each screen
// pixel takes its layer cell where the cell is covered and nearer than the
// scene, with inner edges, optional Kuwahara cleanup and colour levels; an
// uncovered cell next to a covered one becomes outline.
//
// Babylon's post-process UV (origin bottom left, v up); `tex` and `cell_at`
// flip v where they sample the wgpu targets (origin top left). Everything
// is sampled nearest, as SHAG's targets are.

struct Uniforms {
    // Layer size in cells, and its inverse
    layer_size: vec4f,
    // x outline strength, y colour levels (0 = off), z depth tolerance (share of depth), w use scene depth
    params: vec4f,
    // rgb outline colour, w Kuwahara radius in cells (0 = off)
    outline_color: vec4f,
    // x strength, y depth threshold (relative), z normal threshold, w world size of a cell per unit of depth
    edges: vec4f,
    // xy the screen's texel size
    texel: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var layer_color: texture_2d<f32>;
@group(0) @binding(3) var layer_depth: texture_2d<f32>;
@group(0) @binding(4) var scene_depth: texture_2d<f32>;
@group(0) @binding(5) var nearest: sampler;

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

fn tex(t: texture_2d<f32>, uv: vec2f) -> vec4f {
    return textureSampleLevel(t, nearest, vec2f(uv.x, 1.0 - uv.y), 0.0);
}

fn cell_color(cell: vec2f) -> vec4f {
    return tex(layer_color, (cell + 0.5) * u.layer_size.zw);
}

fn cell_depth(cell: vec2f) -> f32 {
    return tex(layer_depth, (cell + 0.5) * u.layer_size.zw).r;
}

fn in_front(model_z: f32, v_uv: vec2f) -> bool {
    if (u.params.w < 0.5) {
        return true;
    }
    let z = tex(scene_depth, v_uv).r;
    // 0: nothing drawn (sky)
    return z <= 0.0 || model_z <= z * (1.0 + u.params.z);
}

// The cell's surface normal in view space, from its depth and its right and lower neighbours
fn cell_normal(cell: vec2f, z: f32) -> vec3f {
    var zr = cell_depth(cell + vec2f(1.0, 0.0));
    var zd = cell_depth(cell + vec2f(0.0, -1.0));
    if (zr <= 0.0) {
        zr = z;
    }
    if (zd <= 0.0) {
        zd = z;
    }
    let span = max(1e-4, z * u.edges.w);
    return normalize(vec3f(z - zr, z - zd, span));
}

// 0..1: how much this covered cell sits on an inner edge (a step in depth or a crease)
fn inner_edge(cell: vec2f, z: f32) -> f32 {
    if (u.edges.x <= 0.0) {
        return 0.0;
    }
    // Depth step: draw on the far side only, so lines stay one cell wide
    var step_edge = 0.0;
    let n = cell_normal(cell, z);
    var crease = 0.0;
    for (var i = 0; i < 2; i++) {
        let nb = cell + select(vec2f(0.0, -1.0), vec2f(1.0, 0.0), i == 0);
        let zn = cell_depth(nb);
        if (zn <= 0.0 || cell_color(nb).a <= 0.5) {
            continue;
        }
        if ((z - zn) / max(z, 1e-3) > u.edges.y) {
            step_edge = 1.0;
        }
        let m = cell_normal(nb, zn);
        crease = max(crease, 1.0 - abs(dot(n, m)));
    }
    return max(step_edge, select(0.0, 1.0, crease > u.edges.z)) * u.edges.x;
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.299, 0.587, 0.114));
}

// Kuwahara over covered cells: of the four (r+1) x (r+1) quadrants round the
// cell, take the mean colour of the one with the least variance.
fn kuwahara(cell: vec2f, fallback: vec3f) -> vec3f {
    let r = u.outline_color.w;
    var best = fallback;
    var best_variance = 1e30;
    for (var q = 0; q < 4; q++) {
        let dir = vec2f(select(1.0, -1.0, q == 0 || q == 2), select(1.0, -1.0, q < 2));
        var sum = vec3f(0.0);
        var sum2 = 0.0;
        var count = 0.0;
        for (var j = 0; j <= 3; j++) {
            for (var i = 0; i <= 3; i++) {
                if (f32(i) > r || f32(j) > r) {
                    continue;
                }
                let s = cell_color(cell + dir * vec2f(f32(i), f32(j)));
                if (s.a <= 0.5) {
                    continue;
                }
                let l = luma(s.rgb);
                sum += s.rgb;
                sum2 += l * l;
                count += 1.0;
            }
        }
        if (count < 1.0) {
            continue;
        }
        let mean = sum / count;
        let m = luma(mean);
        let variance = sum2 / count - m * m;
        if (variance < best_variance) {
            best_variance = variance;
            best = mean;
        }
    }
    return best;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    let v_uv = vec2f(in.position.x * u.texel.x, 1.0 - in.position.y * u.texel.y);
    let base = tex(source, v_uv);
    let cell = floor(v_uv * u.layer_size.xy);
    let c = cell_color(cell);
    if (c.a > 0.5) {
        let z = cell_depth(cell);
        if (in_front(z, v_uv)) {
            var color = select(c.rgb, kuwahara(cell, c.rgb), u.outline_color.w > 0.5);
            let levels = u.params.y;
            if (levels > 1.5) {
                color = floor(color * (levels - 1.0) + 0.5) / (levels - 1.0);
            }
            color = mix(color, u.outline_color.rgb, inner_edge(cell, z));
            return vec4f(color, base.a);
        }
    } else if (u.params.x > 0.0) {
        // Outline: the nearest covered neighbour's depth decides whether it shows
        var nearest_z = 1e30;
        for (var i = 0; i < 4; i++) {
            var offset = vec2f(1.0, 0.0);
            if (i == 1) {
                offset = vec2f(-1.0, 0.0);
            } else if (i == 2) {
                offset = vec2f(0.0, 1.0);
            } else if (i == 3) {
                offset = vec2f(0.0, -1.0);
            }
            let n = cell + offset;
            if (cell_color(n).a > 0.5) {
                nearest_z = min(nearest_z, cell_depth(n));
            }
        }
        if (nearest_z < 1e29 && in_front(nearest_z, v_uv)) {
            return vec4f(mix(base.rgb, u.outline_color.rgb, u.params.x), base.a);
        }
    }
    return base;
}
