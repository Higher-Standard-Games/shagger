// One depth-tested world view: static (immediate or retained) and GPU-skinned geometry share the
// instance layout, the view uniform, the palette storage buffer and the textured fragment stage.
//
// Lit shading (when the scene sets `Lighting`) is a standard microfacet model written from the
// published formulas: GGX/Trowbridge-Reitz distribution, Schlick-GGX geometry (k = (r+1)^2/8,
// Karis 2013, "Real Shading in Unreal Engine 4") and Schlick's Fresnel approximation, with the
// windowed inverse-square point-light falloff from the same notes. Reference reviewed first:
// Bevy at ae6152152d6fb8308ad6038314b48ef295e80fbc, crates/bevy_pbr/src/render/
// pbr_lighting.wesl and shadow_sampling.wesl (MIT/Apache-2.0). No Bevy code is copied; this
// path is deliberately simpler (separable Schlick-GGX instead of Bevy's height-correlated
// Smith visibility, Lambert instead of Burley diffuse, a fixed 12-tap Poisson PCF instead of
// its Castano/Jimenez/PCSS filters, 1/(d^2+1) instead of 1/d^2 so a light never blows up at
// its own position). Normal maps use a cotangent frame from screen-space derivatives
// (Christian Schüler, "Normal Mapping Without Precomputed Tangents", 2013), and the tone curve
// is Krzysztof Narkowicz's ACES filmic fit (2015).
struct View {
    matrix: mat4x4<f32>,
    // Logical viewport size: outline widths are measured against it.
    viewport: vec2<f32>,
    // Twice the mirror texture's size: main-pass fragment positions map onto it.
    target_size: vec2<f32>,
    // xyz: where the view is taken from; w: 1 when lit.
    eye: vec4<f32>,
    // x: mirror plane height; y: clearance; z: 1 in the mirror pass (clip below the plane);
    // w: 1 when the main pass has a mirror view to sample.
    mirror: vec4<f32>,
};
struct Point { position: vec4<f32>, color: vec4<f32>, };
struct Lights {
    // rgb sky ambient, w exposure.
    sky: vec4<f32>,
    // rgb ground ambient, w point light count.
    ground: vec4<f32>,
    // xyz towards the sun, w shadow-map texel size in world units (0 = no shadow).
    sun_direction: vec4<f32>,
    // rgb sun colour, w penumbra radius in shadow texels.
    sun_color: vec4<f32>,
    shadow: mat4x4<f32>,
    points: array<Point, 32>,
};
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> palettes: array<mat4x4<f32>>;
@group(0) @binding(2) var<uniform> lights: Lights;
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
@group(0) @binding(5) var mirror_view: texture_2d<f32>;
@group(0) @binding(6) var mirror_sampler: sampler;
@group(1) @binding(0) var albedo: texture_2d<f32>;
@group(1) @binding(1) var albedo_sampler: sampler;
@group(1) @binding(2) var normal_map: texture_2d<f32>;

const PI: f32 = 3.14159265;

struct Instance {
    @location(5) model0: vec4<f32>,
    @location(6) model1: vec4<f32>,
    @location(7) model2: vec4<f32>,
    @location(8) model3: vec4<f32>,
    @location(9) tint: vec4<f32>,
    @location(10) uv_offset: vec2<f32>,
    @location(11) palette: vec2<u32>,
    // roughness, specular reflectance, mirror reflection, emissive.
    @location(13) surface: vec4<f32>,
};
struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world: vec3<f32>,
    @location(4) surface: vec4<f32>,
};

fn shade(model: mat4x4<f32>, position: vec3<f32>, normal: vec3<f32>, color: vec4<f32>, uv: vec2<f32>, inst: Instance) -> Output {
    var out: Output;
    let world = model * vec4<f32>(position, 1.0);
    out.position = view.matrix * world;
    out.world = world.xyz;
    let m3 = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    out.normal = normalize(m3 * normal);
    out.color = color * inst.tint;
    out.uv = uv + inst.uv_offset;
    out.surface = inst.surface;
    return out;
}

@vertex fn vs_static(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    inst: Instance,
) -> Output {
    let model = mat4x4<f32>(inst.model0, inst.model1, inst.model2, inst.model3);
    return shade(model, position, normal, color, uv, inst);
}

@vertex fn vs_skinned(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(12) weights: vec4<f32>,
    inst: Instance,
) -> Output {
    let base = inst.palette.x;
    let skin = palettes[base + joints.x] * weights.x
        + palettes[base + joints.y] * weights.y
        + palettes[base + joints.z] * weights.z
        + palettes[base + joints.w] * weights.w;
    let model = mat4x4<f32>(inst.model0, inst.model1, inst.model2, inst.model3) * skin;
    return shade(model, position, normal, color, uv, inst);
}

// The tangent frame of the interpolated surface from its screen-space derivatives; a surface
// whose UVs do not vary keeps its own normal.
fn cotangent_frame(n: vec3<f32>, dp1: vec3<f32>, dp2: vec3<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> mat3x3<f32> {
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let size = max(dot(t, t), dot(b, b));
    if (size < 1e-24) {
        return mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), n);
    }
    let s = inverseSqrt(size);
    return mat3x3<f32>(t * s, b * s, n);
}

// Light reflected towards the eye from one light arriving along `l`, per unit of its colour.
fn brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, base: vec3<f32>, rough: f32, f0: f32) -> vec3<f32> {
    let nl = dot(n, l);
    if (nl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let nh = max(dot(n, h), 0.0);
    let nv = max(dot(n, v), 1e-3);
    let vh = max(dot(v, h), 0.0);
    let a = rough * rough;
    let a2 = a * a;
    let q = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * q * q);
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let g = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
    let f = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    let specular = d * g * f / (4.0 * nv * nl + 1e-4);
    // A white diffuse surface facing a light of colour c reflects c.
    return (base * (1.0 - f) + vec3<f32>(PI * specular)) * nl;
}

// Fraction of the sun reaching `world`, from the shadow map with a 12-tap Poisson filter.
fn sun_visibility(world: vec3<f32>, n: vec3<f32>) -> f32 {
    let texel = lights.sun_direction.w;
    if (texel <= 0.0) {
        return 1.0;
    }
    let softness = max(lights.sun_color.w, 0.5);
    let p = lights.shadow * vec4<f32>(world + n * texel * (1.5 + softness * 0.5), 1.0);
    let ndc = p.xyz / p.w;
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 || ndc.z < 0.0) {
        return 1.0;
    }
    var taps = array<vec2<f32>, 12>(
        vec2<f32>(-0.326, -0.406), vec2<f32>(-0.840, -0.074), vec2<f32>(-0.696, 0.457),
        vec2<f32>(-0.203, 0.621), vec2<f32>(0.962, -0.195), vec2<f32>(0.473, -0.480),
        vec2<f32>(0.519, 0.767), vec2<f32>(0.185, -0.893), vec2<f32>(0.507, 0.064),
        vec2<f32>(0.896, 0.412), vec2<f32>(-0.322, -0.933), vec2<f32>(-0.792, -0.598),
    );
    let size = vec2<f32>(textureDimensions(shadow_map));
    var lit = 0.0;
    for (var i = 0; i < 12; i++) {
        lit += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + taps[i] * softness / size, ndc.z);
    }
    return lit / 12.0;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment fn fs_main(in: Output) -> @location(0) vec4<f32> {
    // Everything that needs uniform control flow first.
    let albedo = textureSample(albedo, albedo_sampler, in.uv) * in.color;
    // Normal maps are stored the way Blender bakes them (OpenGL, +Y up); atlas V runs down.
    let surface_map = textureSample(normal_map, albedo_sampler, in.uv);
    let mapped = (surface_map.xyz * 2.0 - 1.0) * vec3<f32>(1.0, -1.0, 1.0);
    // The map's alpha is baked ambient occlusion: all of the ambient light, half the direct.
    let occlusion = surface_map.a;
    let direct_occlusion = mix(1.0, occlusion, 0.5);
    let dp1 = dpdx(in.world);
    let dp2 = dpdy(in.world);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    if (view.mirror.z > 0.5 && in.world.y < view.mirror.x + view.mirror.y) {
        discard;
    }
    if (view.eye.w < 0.5) {
        let n = normalize(in.normal);
        let diffuse = 0.48 + 0.52 * abs(dot(n, normalize(vec3<f32>(-0.3, 0.9, 0.2))));
        return vec4<f32>(albedo.rgb * diffuse, albedo.a);
    }
    let v = normalize(view.eye.xyz - in.world);
    // Two-sided: a face seen from behind is lit as its other side.
    var geometric = normalize(in.normal);
    if (dot(geometric, v) < 0.0) {
        geometric = -geometric;
    }
    let frame = cotangent_frame(geometric, dp1, dp2, duv1, duv2);
    var n = geometric;
    if (dot(frame[0], frame[0]) > 0.0) {
        n = normalize(frame * mapped);
    }
    let rough = clamp(in.surface.x, 0.02, 1.0);
    let f0 = in.surface.y;
    let nv = max(dot(n, v), 1e-3);
    // Ambient: the hemisphere for diffuse, its colour in the reflected direction for specular.
    let fresnel = f0 + (max(1.0 - rough, f0) - f0) * pow(1.0 - nv, 5.0);
    let hemisphere = mix(lights.ground.rgb, lights.sky.rgb, n.y * 0.5 + 0.5);
    let r = reflect(-v, n);
    let environment = mix(lights.ground.rgb, lights.sky.rgb, r.y * 0.5 + 0.5);
    var color = (albedo.rgb * hemisphere * (1.0 - fresnel) + environment * fresnel * (1.0 - 0.7 * rough)) * occlusion;
    let sun = normalize(lights.sun_direction.xyz);
    color += brdf(n, v, sun, albedo.rgb, rough, f0) * lights.sun_color.rgb * sun_visibility(in.world, geometric) * direct_occlusion;
    let count = u32(lights.ground.w);
    for (var i = 0u; i < count; i++) {
        let light = lights.points[i];
        let to_light = light.position.xyz - in.world;
        let dist2 = dot(to_light, to_light);
        let range = max(light.position.w, 1e-3);
        let window = clamp(1.0 - (dist2 * dist2) / (range * range * range * range), 0.0, 1.0);
        let falloff = window * window / (dist2 + 1.0);
        if (falloff > 0.0) {
            color += brdf(n, v, to_light * inverseSqrt(max(dist2, 1e-8)), albedo.rgb, rough, f0) * light.color.rgb * falloff * direct_occlusion;
        }
    }
    color += albedo.rgb * in.surface.w;
    // The mirror view: blurred by roughness, nudged by the normal map, stronger at grazing angles.
    if (view.mirror.w > 0.5 && in.surface.z > 0.0) {
        let uv = in.position.xy / view.target_size + (n.xz - geometric.xz) * 0.04;
        let blur = rough * 0.03 + 0.0015;
        var reflected = vec4<f32>(0.0);
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                reflected += textureSampleLevel(mirror_view, mirror_sampler, uv + vec2<f32>(f32(x), f32(y)) * blur, 0.0);
            }
        }
        reflected /= 9.0;
        let strength = in.surface.z * (0.35 + 0.65 * pow(1.0 - nv, 3.0));
        color = mix(color, reflected.rgb, clamp(strength * reflected.a, 0.0, 1.0));
    }
    // The mirror pass stores linear light; the main pass applies exposure and the tone curve.
    if (view.mirror.z > 0.5) {
        return vec4<f32>(color, 1.0);
    }
    return vec4<f32>(aces(color * lights.sky.w), albedo.a);
}

// Ink outline: the inverted hull. The vertex moves out along its normal in clip space by the
// draw's outline width in logical viewport pixels (so the line keeps its width at any distance
// and scales with the window), and only the back faces of this hull survive the front-face
// cull, drawing a rim around the mesh.
fn hull(out: Output, model: mat4x4<f32>, normal: vec3<f32>, inst: Instance) -> Output {
    var pushed = out;
    let width = bitcast<f32>(inst.palette.y);
    let m3 = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    let n = view.matrix * vec4<f32>(normalize(m3 * normal), 0.0);
    let dir = normalize(n.xy + vec2<f32>(1e-6, 0.0));
    let scale = 2.0 * width * out.position.w / max(view.viewport.y, 1.0);
    pushed.position = vec4<f32>(out.position.xy + dir * scale, out.position.zw);
    return pushed;
}

@vertex fn vs_static_outline(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    inst: Instance,
) -> Output {
    let model = mat4x4<f32>(inst.model0, inst.model1, inst.model2, inst.model3);
    return hull(shade(model, position, normal, color, uv, inst), model, normal, inst);
}

@vertex fn vs_skinned_outline(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(12) weights: vec4<f32>,
    inst: Instance,
) -> Output {
    let base = inst.palette.x;
    let skin = palettes[base + joints.x] * weights.x
        + palettes[base + joints.y] * weights.y
        + palettes[base + joints.z] * weights.z
        + palettes[base + joints.w] * weights.w;
    let model = mat4x4<f32>(inst.model0, inst.model1, inst.model2, inst.model3) * skin;
    return hull(shade(model, position, normal, color, uv, inst), model, normal, inst);
}

@fragment fn fs_outline(in: Output) -> @location(0) vec4<f32> {
    return vec4<f32>(0.03, 0.03, 0.04, 1.0);
}
