// The 2D layer: pixels to clip space, colour times the atlas coverage,
// straight alpha.

struct Screen {
    size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(@location(0) position: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) color: vec4<f32>) -> VertexOut {
    var out: VertexOut;
    let ndc = position / screen.size.xy * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = uv;
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Letters mostly lie on whole pixels: each pixel is one texel then, and
    // not what the filter's rounding makes of it and its neighbours, by
    // where the letter lies in the atlas.
    let at = in.uv * vec2<f32>(textureDimensions(atlas));
    let whole = all(abs(fract(at) - 0.5) < vec2<f32>(0.03125));
    let between = textureSample(atlas, atlas_sampler, in.uv).r;
    let coverage = select(between, textureLoad(atlas, vec2<i32>(at), 0).r, whole);
    return vec4<f32>(in.color.rgb, in.color.a * coverage);
}

// Not SHAG's: a Hud2d image, its colour (display gamma, straight alpha)
// times the vertex colour.
@fragment
fn fs_image(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(atlas, atlas_sampler, in.uv) * in.color;
}
