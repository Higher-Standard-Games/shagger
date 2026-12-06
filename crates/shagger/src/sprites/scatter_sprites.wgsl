// SHAG's ground scatter (MIT): ScatterSprites' vertex shader and
// FRAME_SHEET_FRAGMENT. Upright items turn about the vertical axis to face
// the camera and sway in the wind; flat items lie on the ground.

struct Scatter {
    view_proj: mat4x4f,
    // xyz: cameraRightFlat, w: exposure.
    right_exposure: vec4f,
    // x: time, y: wind.
    time_wind: vec4f,
};

@group(0) @binding(0) var<uniform> scatter: Scatter;
@group(1) @binding(0) var sheet: texture_2d<f32>;
@group(1) @binding(1) var sheet_nearest: sampler;
@group(1) @binding(2) var sheet_smooth: sampler;

struct ScatterIn {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
    // x, y: the corner's offset (world units); z: 1 for a flat item (x, y
    // are then ground x, z).
    @location(2) corner: vec3f,
    @location(3) light: vec3f,
};

struct ScatterOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) light: vec3f,
};

@vertex
fn vs_scatter(in: ScatterIn) -> ScatterOut {
    var p = in.position;
    let corner = in.corner;
    if corner.z > 0.5 {
        p += vec3f(corner.x, 0.6, corner.y);
    } else {
        // Sway: the top corners move, the foot stays; each item out of step
        // with its neighbours.
        let time = scatter.time_wind.x;
        let wind = scatter.time_wind.y;
        let phase = in.position.x * 0.05 + in.position.z * 0.07;
        let speed = 0.5 + 2.5 * wind;
        var gust = 1.0;
        if wind > 0.0 {
            gust = 0.6 + 0.4 * sin(time * 0.4 + in.position.x * 0.0015 - in.position.z * 0.001);
        }
        let lean = (0.05 + 0.3 * wind) * gust * sin(time * speed + phase) + 0.03 * sin(time * speed * 2.7 + phase * 1.9);
        p += scatter.right_exposure.xyz * (corner.x + lean * corner.y) + vec3f(0.0, corner.y, 0.0);
    }
    var out: ScatterOut;
    out.position = scatter.view_proj * vec4f(p, 1.0);
    out.uv = in.uv;
    out.light = in.light;
    return out;
}

// FRAME_SHEET_FRAGMENT: the frame's texel, cut out at half alpha, times the
// vertex light and exposure.
@fragment
fn fs_scatter(in: ScatterOut) -> @location(0) vec4f {
    let texel = textureSample(sheet, sheet_nearest, vec2f(in.uv.x, 1.0 - in.uv.y));
    if texel.a < 0.5 {
        discard;
    }
    return vec4f(texel.rgb * in.light * scatter.right_exposure.w, 1.0);
}
