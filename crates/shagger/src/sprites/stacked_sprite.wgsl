// SHAG's sprite stacks (MIT): StackedSprite's and StackBatch's slices drawn
// with sliceMaterial (SpriteMaterials.cutoutMaterial, a StandardMaterial
// with lighting off), and StackBatch's additive glow layers.
//
// Stack sheets are made with invertY off: v = 0 is the image's top row, as
// wgpu reads it, so the UVs are used as they are.

struct Globals {
    view_proj: mat4x4f,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var sheet: texture_2d<f32>;
// TEXTURE_NEAREST_SAMPLINGMODE, clamped.
@group(1) @binding(1) var sheet_nearest: sampler;
@group(1) @binding(2) var sheet_smooth: sampler;

struct StackIn {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
    @location(3) m0: vec4f,
    @location(4) m1: vec4f,
    @location(5) m2: vec4f,
    @location(6) m3: vec4f,
    // rgb: emissiveColor; w: 1 when the vertex colours shade the mesh.
    @location(7) emissive: vec4f,
    // The thin instance's colour (white for a mesh without).
    @location(8) tint: vec4f,
};

struct StackOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) @interpolate(flat) emissive: vec3f,
};

@vertex
fn vs_stack(in: StackIn) -> StackOut {
    var out: StackOut;
    let world = mat4x4f(in.m0, in.m1, in.m2, in.m3);
    out.position = globals.view_proj * (world * vec4f(in.position, 1.0));
    out.uv = in.uv;
    // vertexColorMixing: vColor = 1; rgb *= the vertex colour (no vertex
    // alpha); *= the instance colour.
    let vertex = select(vec3f(1.0), in.color.rgb, in.emissive.w >= 0.5);
    out.color = vec4f(vertex, 1.0) * in.tint;
    out.emissive = in.emissive.rgb;
    return out;
}

@fragment
fn fs_stack(in: StackOut) -> @location(0) vec4f {
    let base = textureSample(sheet, sheet_nearest, in.uv);
    // alphaCutOff 0.5, on the texture's alpha.
    if base.a < 0.5 {
        discard;
    }
    // baseColor.rgb *= vColor.rgb; finalDiffuse = clamp(emissive, 0, 1) *
    // baseColor (diffuse, ambient and specular black); alpha *= vColor.a.
    let color = clamp(in.emissive, vec3f(0.0), vec3f(1.0)) * base.rgb * in.color.rgb;
    return vec4f(max(color, vec3f(0.0)), base.a * in.color.a);
}
