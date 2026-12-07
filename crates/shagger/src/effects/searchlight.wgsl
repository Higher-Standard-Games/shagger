// SHAG's searchlight beams (MIT): Searchlights' vertex and fragment
// shaders. The cones come in world space (moved on the CPU).

struct Searchlights {
    view_proj: mat4x4f,
    eye: vec4f,
    // rgb beam colour, w intensity
    color: vec4f,
};

@group(0) @binding(0) var<uniform> lights: Searchlights;

struct BeamIn {
    @location(0) position: vec3f,
    // mat3(world) * normal
    @location(1) normal: vec3f,
    // uv.y: 0 at the far end, 1 at the lamp
    @location(2) along: f32,
};

struct BeamOut {
    @builtin(position) position: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) along: f32,
};

@vertex
fn vs_searchlight(in: BeamIn) -> BeamOut {
    var out: BeamOut;
    out.world = in.position;
    out.normal = normalize(in.normal);
    out.along = in.along;
    out.position = lights.view_proj * vec4f(in.position, 1.0);
    return out;
}

@fragment
fn fs_searchlight(in: BeamOut) -> @location(0) vec4f {
    let v = normalize(lights.eye.xyz - in.world);
    // Thick through the middle of the cone, thin at its edge
    let edge = pow(abs(dot(normalize(in.normal), v)), 1.5);
    let along = pow(clamp(in.along, 0.0, 1.0), 1.6);
    let a = edge * along * lights.color.w;
    return vec4f(lights.color.rgb * a, a);
}
