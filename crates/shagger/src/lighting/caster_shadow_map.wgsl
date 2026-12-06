// Port of SHAG src/engine/lighting/CasterShadowMap.ts's depth shaders: the
// casters' depth along the sun into a float target, with an alpha cut-out
// and sprites turned across the sun.
//
// Depth is wgpu's clip depth (0..1) and the receiver (world.wgsl's
// caster_shadow) compares the same; UVs are Babylon's (v up), flipped where
// the alpha image is sampled.

struct Globals {
    view_proj: mat4x4f,
    // Direction the sunlight travels (normalised)
    sun: vec4f,
};

struct Caster {
    // x 1 to cut out by the alpha image, y 1 to face the sun
    flags: vec4f,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<uniform> caster: Caster;
@group(1) @binding(1) var alpha_texture: texture_2d<f32>;
@group(1) @binding(2) var alpha_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    // The instance's world matrix, by columns
    @location(2) world0: vec4f,
    @location(3) world1: vec4f,
    @location(4) world2: vec4f,
    @location(5) world3: vec4f,
    // The instance's image rectangle (SHAGGER: a sprite sheet's frame), xy offset, zw scale
    @location(6) uv_rect: vec4f,
};

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) depth: f32,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let world = mat4x4f(v.world0, v.world1, v.world2, v.world3);
    var w = world * vec4f(v.position, 1.0);
    if (caster.flags.y > 0.5) {
        // Stand the quad across the sun about its own vertical axis, so a figure
        // casts its full silhouette whichever way it faces the view
        var h = vec3f(g.sun.x, 0.0, g.sun.z);
        h = select(vec3f(0.0, 0.0, 1.0), normalize(h), dot(h, h) > 1e-6);
        let right = vec3f(-h.z, 0.0, h.x);
        w = vec4f(world[3].xyz + right * v.position.x * length(world[0].xyz) + vec3f(0.0, v.position.y * length(world[1].xyz), 0.0), 1.0);
    }
    let p = g.view_proj * w;
    var out: VertexOut;
    out.position = p;
    out.uv = v.uv_rect.xy + v.uv * v.uv_rect.zw;
    out.depth = p.z / p.w;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    let a = textureSampleLevel(alpha_texture, alpha_sampler, vec2f(in.uv.x, 1.0 - in.uv.y), 0.0).a;
    if (caster.flags.x > 0.5 && a < 0.5) {
        discard;
    }
    return vec4f(in.depth, 0.0, 0.0, 1.0);
}
