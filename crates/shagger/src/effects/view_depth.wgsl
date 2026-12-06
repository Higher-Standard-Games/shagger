// Stands in for Babylon's DepthRenderer with storeCameraSpaceZ, as SHAG's
// diorama and ink passes make it: the scene's depth buffer turned into
// camera-space Z, 0 where nothing was drawn (the clear value; sky).
//
// The projection is SHAGGER's (glam's left-handed DirectX perspective,
// depth 0 at near and 1 at far): d = far (z - near) / (z (far - near)).

struct Uniforms {
    // x near, y far
    planes: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var scene_depth: texture_depth_2d;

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

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    let d = textureLoad(scene_depth, vec2i(in.position.xy), 0);
    if (d >= 1.0) {
        return vec4f(0.0);
    }
    let near = u.planes.x;
    let far = u.planes.y;
    return vec4f(near * far / (far - d * (far - near)), 0.0, 0.0, 1.0);
}
