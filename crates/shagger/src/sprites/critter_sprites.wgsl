// SHAG's critters (MIT): CritterSprites' vertex shader and
// FRAME_SHEET_FRAGMENT. Each critter is a quad of one sheet frame standing
// at its feet and turned about the vertical axis to face the camera.

struct Critters {
    view_proj: mat4x4f,
    // xyz: cameraRightFlat, w: exposure.
    right_exposure: vec4f,
};

@group(0) @binding(0) var<uniform> critters: Critters;
@group(1) @binding(0) var sheet: texture_2d<f32>;
@group(1) @binding(1) var sheet_nearest: sampler;
@group(1) @binding(2) var sheet_smooth: sampler;

struct CritterIn {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    // The corner's offset: x along the camera's flat right, y up.
    @location(2) corner: vec2f,
    @location(3) light: vec3f,
};

struct CritterOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) light: vec3f,
};

@vertex
fn vs_critter(in: CritterIn) -> CritterOut {
    let p = in.position + critters.right_exposure.xyz * in.corner.x + vec3f(0.0, in.corner.y, 0.0);
    var out: CritterOut;
    out.position = critters.view_proj * vec4f(p, 1.0);
    out.uv = in.uv;
    out.light = in.light;
    return out;
}

// FRAME_SHEET_FRAGMENT: the frame's texel, cut out at half alpha, times the
// vertex light and exposure. The sheet is uploaded top row first and the
// UVs count from the bottom (Babylon's invertY), so v is flipped here.
@fragment
fn fs_critter(in: CritterOut) -> @location(0) vec4f {
    let texel = textureSample(sheet, sheet_nearest, vec2f(in.uv.x, 1.0 - in.uv.y));
    if texel.a < 0.5 {
        discard;
    }
    return vec4f(texel.rgb * in.light * critters.right_exposure.w, 1.0);
}
