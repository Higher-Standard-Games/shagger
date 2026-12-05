// The 2D overlay: flat triangles, textured quads, distance-field text and rounded panels in one
// pipeline, told apart per vertex by `mode.x` (see `draw.rs`). Sampling and derivatives happen
// before any branch: WGSL needs them in uniform control flow.
struct In {
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) second: vec4<f32>,
    @location(4) shape: vec4<f32>,
    @location(5) mode: vec4<f32>,
};
struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) second: vec4<f32>,
    @location(3) shape: vec4<f32>,
    @location(4) mode: vec4<f32>,
};
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var image_sampler: sampler;

@vertex fn vs_main(v: In) -> Out {
    var out: Out;
    out.position = vec4<f32>(v.position, 0.0, 1.0);
    out.uv = v.uv;
    out.color = v.color;
    out.second = v.second;
    out.shape = v.shape;
    out.mode = v.mode;
    return out;
}

// Distance from a rounded box of half size `half` and corner radius `radius`, centred on 0.
fn rounded_box(p: vec2<f32>, half: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - (half - vec2<f32>(radius));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}
// `top` over `bottom`, both straight alpha.
fn over(top: vec4<f32>, bottom: vec4<f32>) -> vec4<f32> {
    let a = top.a + bottom.a * (1.0 - top.a);
    if (a <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>((top.rgb * top.a + bottom.rgb * bottom.a * (1.0 - top.a)) / a, a);
}

@fragment fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let texel = textureSample(image, image_sampler, in.uv);
    let field_aa = max(fwidth(texel.a), 0.0001) * 0.7;
    let box = rounded_box(in.uv, in.shape.xy, in.shape.z);
    let box_aa = max(fwidth(box), 0.0001) * 0.75;
    let kind = i32(round(in.mode.x));
    if (kind == 1) {
        return texel * in.color;
    }
    if (kind == 2) {
        // Distance-field text: fill at the 0.5 edge, the outline `mode.y` further out. A
        // shadow softens outward only, by `mode.z`, and never reaches the cell's far-outside
        // padding (field near 0), so no box shows round the glyph.
        let soft = in.mode.z;
        let fill = smoothstep(max(0.5 - field_aa - soft, 0.03), 0.5 + field_aa, texel.a);
        let edge = 0.5 - in.mode.y;
        let outline = smoothstep(max(edge - field_aa - soft, 0.03), edge + field_aa, texel.a);
        return over(
            vec4<f32>(in.color.rgb, in.color.a * fill),
            vec4<f32>(in.second.rgb, in.second.a * outline),
        );
    }
    if (kind == 3) {
        // Rounded panel: fill inside, the border band `shape.w` wide along the edge, an
        // anti-aliased or (`mode.y` pixels) blurred outer edge.
        let aa = box_aa + in.mode.y;
        let coverage = 1.0 - smoothstep(-aa, aa, box);
        let band = smoothstep(-in.shape.w - box_aa, -in.shape.w + box_aa, box);
        let color = mix(in.color, in.second, select(0.0, band, in.shape.w > 0.0));
        return vec4<f32>(color.rgb, color.a * coverage);
    }
    return in.color;
}
