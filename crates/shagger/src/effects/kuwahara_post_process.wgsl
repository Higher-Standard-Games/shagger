// Port of SHAG src/engine/effects/KuwaharaPostProcess.ts's GLSL: each pixel
// takes the mean colour of whichever of its four (r+1) x (r+1) quadrants
// varies least, optionally in cells, then optional colour levels.
//
// Babylon's post-process UV (origin bottom left, v up); `tex` flips v where
// it samples the wgpu target (origin top left). Sampled nearest.

struct Uniforms {
    // xy texelSize
    texel: vec4f,
    // x radius (0 = no filter, 1..3), y colour levels (0 = off), z cell size (pixels, 1 = none)
    params: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var nearest: sampler;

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
    return textureSampleLevel(source, nearest, vec2f(uv.x, 1.0 - uv.y), 0.0);
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.299, 0.587, 0.114));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    let p = u.params.xyz;
    let texel = u.texel.xy;
    let v_uv = vec2f(in.position.x * texel.x, 1.0 - in.position.y * texel.y);
    // Cells: every pixel of a cell reads the cell's centre and steps a cell at a time
    let cell_size = texel * max(1.0, p.z);
    // The cell's middle pixel's centre, so nearest sampling reads one pixel
    let uv = select(v_uv, floor(v_uv / cell_size) * cell_size + (floor(p.z * 0.5) + 0.5) * texel, p.z > 1.5);
    let base = tex(uv);
    let r = p.x;
    var best = base.rgb;
    var best_variance = 1e30;
    for (var q = 0; q < 4; q++) {
        if (r < 0.5) {
            break;
        }
        let dir = vec2f(select(1.0, -1.0, q == 0 || q == 2), select(1.0, -1.0, q < 2));
        var sum = vec3f(0.0);
        var sum2 = 0.0;
        var count = 0.0;
        for (var j = 0; j <= 3; j++) {
            for (var i = 0; i <= 3; i++) {
                if (f32(i) > r || f32(j) > r) {
                    continue;
                }
                let s = tex(uv + dir * vec2f(f32(i), f32(j)) * cell_size).rgb;
                let l = luma(s);
                sum += s;
                sum2 += l * l;
                count += 1.0;
            }
        }
        let mean = sum / count;
        let m = luma(mean);
        let variance = sum2 / count - m * m;
        if (variance < best_variance) {
            best_variance = variance;
            best = mean;
        }
    }
    // Levels in perceptual (gamma) space: the frame here is still linear, before tone mapping
    if (p.y > 1.5) {
        let g = pow(max(best, vec3f(0.0)), vec3f(1.0 / 2.2));
        best = pow(floor(g * (p.y - 1.0) + 0.5) / (p.y - 1.0), vec3f(2.2));
    }
    return vec4f(best, base.a);
}
