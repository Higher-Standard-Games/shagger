// SHAG src/engine/sprites/ModelSprite.ts: the capture of a model sprite.
//
// vs_model / fs_model: the model's own material drawn flat, as SHAG's
// StandardMaterial with lighting off and its FlatBandsPlugin: the colour
// texture (times the vertex colour), shaded by a few light bands from a
// fixed key light (CUSTOM_FRAGMENT_BEFORE_FOG). The scene's image
// processing is taken as the identity, as SHAGGER's sprite shader takes it,
// so the capture holds the art's colours.
//
// The merge and the mipmaps are in model_sprite_merge.wgsl.

struct Draw {
    view_proj: mat4x4f,
    world: mat4x4f,
    // modelKey: towards the light (xyz), light bands (w, 0 = smooth).
    key: vec4f,
    // modelParams: output gamma, mip level to read, colour levels, darkest band.
    params: vec4f,
    // modelTint (rgb).
    tint: vec4f,
    // modelFill: colour (rgb) and amount (a).
    fill: vec4f,
    // x: 1 with a colour texture, y: alpha cut-off (0 = none), z: 1 for a
    // skinned draw, w: its first joint.
    flags: vec4f,
}

@group(0) @binding(0) var<uniform> draw: Draw;
@group(0) @binding(1) var<storage, read> joints: array<mat4x4f>;
@group(1) @binding(0) var diffuse_texture: texture_2d<f32>;
@group(1) @binding(1) var diffuse_sampler: sampler;

struct ModelIn {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
    @location(4) joints: vec4u,
    @location(5) weights: vec4f,
}

struct ModelOut {
    @builtin(position) clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
}

@vertex
fn vs_model(in: ModelIn) -> ModelOut {
    var world = draw.world;
    if draw.flags.z > 0.5 {
        let base = u32(draw.flags.w);
        world = world * (joints[base + in.joints.x] * in.weights.x
            + joints[base + in.joints.y] * in.weights.y
            + joints[base + in.joints.z] * in.weights.z
            + joints[base + in.joints.w] * in.weights.w);
    }
    var out: ModelOut;
    out.clip = draw.view_proj * world * vec4f(in.position, 1.0);
    // normalWorld = mat3(finalWorld)
    out.normal = normalize(mat3x3f(world[0].xyz, world[1].xyz, world[2].xyz) * in.normal);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_model(in: ModelOut) -> @location(0) vec4f {
    let textured = draw.flags.x > 0.5;
    let sampled = textureSample(diffuse_texture, diffuse_sampler, in.uv);
    let flattened = textureSampleLevel(diffuse_texture, diffuse_sampler, in.uv, draw.params.y);
    var base_color = vec4f(1.0);
    if textured {
        base_color = sampled;
        if draw.flags.y > 0.0 && base_color.a < draw.flags.y {
            discard;
        }
    }
    base_color = vec4f(base_color.rgb * in.color.rgb, base_color.a);

    // MODEL_FLAT_BANDS
    let mb_l = dot(normalize(in.normal), draw.key.xyz) * 0.5 + 0.5;
    let mb_n = draw.key.w;
    var mb_b = clamp(mb_l, 0.0, 1.0);
    if mb_n >= 2.0 {
        mb_b = min(floor(mb_b * mb_n), mb_n - 1.0) / (mb_n - 1.0);
    }
    var mb_c = base_color.rgb;
    if textured && draw.params.y > 0.0 {
        mb_c = flattened.rgb;
    }
    let mb_g = vec3f(draw.params.x);
    var mb_out = mix(pow(max(mb_c, vec3f(0.0)), mb_g), draw.fill.rgb, draw.fill.a);
    mb_out = mb_out * pow(vec3f(mix(draw.params.w, 1.0, mb_b)), mb_g);
    if draw.params.z > 0.0 {
        mb_out = floor(mb_out * draw.params.z + 0.5) / draw.params.z;
    }
    // Opaque: the material's alpha is 1.
    return vec4f(mb_out * draw.tint.rgb, 1.0);
}
