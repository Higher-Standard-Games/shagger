// Models: glTF meshes drawn as Babylon's PBRMaterial draws them with no
// environment texture (MIT; written from Babylon's pbr shader includes, not
// copied). Base colour is sampled in display space and taken to linear with
// toLinearSpace (pow 2.2); each scene light adds its diffuse share:
//   hemispheric: mix(ground, diffuse, dot(N, L) * 0.5 + 0.5)
//   directional: diffuse * NdotL * the diffuse BRDF
// and its GGX specular share (computeSpecularLighting: Schlick fresnel from
// F0 = mix(0.04, albedo, metallic) to 1, Trowbridge-Reitz distribution and
// height-correlated Smith visibility, times NdotL and the light colour;
// hemispheric lights use their half-Lambert NdotL there too).
// The cluster's dynamic point lights add theirs with an inverse-square
// falloff. The sum times the albedo stays linear, clamped to 30, for the HDR
// target and its image processing. Unlit materials skip the lights.
//
// A skinned draw (a player) moves each vertex by its four weighted joints
// from the frame's joint palette, as Babylon's bonesVertex include does. A
// draw's tint replaces the material's albedo colour (SHAG's
// `applyVisualStyle`).
//
// Not Babylon's, both opt-in: a skin material (SkinShading) takes its
// diffuse light per colour channel from normals blurred toward the smooth
// one and wrapped past the terminator, adds light through thin edges and a
// second specular lobe, over a tiled micro-normal; and one directional
// light may be shadowed by the renderer's shadow map (ModelShadow), filtered
// over a Poisson disc of comparison taps. Outlines are Babylon's OutlineRenderer: the mesh
// pushed out along its normals in bind space by the outline width, in one
// flat colour.

// The normal map's tangent and bitangent signs (see cotangent_frame).
const NORMAL_MAP_SIGNS: vec2f = vec2f(1.0, -1.0);

struct Light {
    // x: 0 none, 1 hemispheric, 2 directional
    kind: vec4f,
    // Hemispheric: the normalized up direction. Directional: the direction
    // the light travels.
    direction: vec4f,
    // Colour times intensity.
    diffuse: vec4f,
    // Hemispheric ground colour times intensity.
    ground: vec4f,
    // Specular colour times intensity (StandardMaterial only).
    specular: vec4f,
};

// The dynamic point lights (rendering::dynamic_lights): per light, position
// and range, diffuse, specular.
struct DynamicLights {
    count: vec4u,
    lights: array<vec4f, 48>,
};

struct LocalBox {
    position: vec4f, // w is intensity, zero when unused
    lo: vec4f,       // w is maximum roughness mip
    hi: vec4f,
};

struct Globals {
    view_proj: mat4x4f,
    eye: vec4f,
    // x: specular probe intensity, y: max roughness mip, z: diffuse model, w: material inspection
    image: vec4f,
    lights: array<Light, 4>,
    fog: Fog,
    dynamic: DynamicLights,
    probe_position: vec4f,
    probe_min: vec4f,
    probe_max: vec4f,
    // The opt-in shadow map (ModelShadow): the light's view and projection;
    // x: the shadowed light's index plus one (0 none), y: one texel, z: the
    // receiver's normal offset, w: the filter's reach in texels.
    shadow_view_proj: mat4x4f,
    shadow: vec4f,
    // The opt-in target size (ModelRenderer::set_target_size): x, y one
    // pixel's share of it (0 unset); z: 1 when a mirror view is bound.
    screen: vec4f,
    // World plane (normal, offset), zero outside a mirror view.
    clip: vec4f,
    // The opt-in environment (ModelRenderer::set_environment): x 1 on, y its
    // diffuse intensity, z its light through skin.
    environment: vec4f,
    // Its irradiance over pi: nine spherical-harmonic coefficients (rgb).
    irradiance: array<vec4f, 9>,
    // Contact-hardening shadows (ModelShadow::light_angle): x the light's
    // angular radius's tangent (0 off), y the map's depth range and z one
    // texel, in world units.
    shadow_soft: vec4f,
    // How far each group of lightmap texels is toward the other atlas
    // (ModelRenderer::set_lightmap_blend), four groups to a row.
    lightmap_blend: array<vec4f, 8>,
    local_boxes: array<LocalBox, 5>,
};

struct Draw {
    world: mat4x4f,
    // rgb replaces the albedo colour when w is 1.
    tint: vec4f,
    // rgb: outline colour, w: outline width in bind space.
    outline: vec4f,
    // x: the draw's first joint in the palette, y: the dynamic lights that
    // can reach the draw, one bit each; z: its first cloth offset plus one
    // (0: no cloth), w: its first vertex's cloth binding.
    skin: vec4u,
    // Emissive: a StandardMaterial's override, added to a lit material's
    // light. Texture matrix applies to material UV0, with level used by StandardMaterial.
    emissive: vec4f,
    uv_rows: vec4f,
    uv_origin: vec4f,
    // The reflection fill: rgb its colour, w environmentIntensity (0 none).
    reflection: vec4f,
    // A hemispheric light of the draw's own: xyz its direction, w its
    // intensity (0 none); white above, black below.
    key_light: vec4f,
    // The pole ripple (EmpCorePlugin): radius, pole z, strength (0 none),
    // time; rgb tint and w warp; ring frequency and speed.
    ripple_shape: vec4f,
    ripple_tint: vec4f,
    ripple_rings: vec4f,
    // x: the planar mirror's strength (0 none); y: 1 when the outline's
    // width is in target pixels; z enables local reflections; w masks slab edges.
    mirror: vec4f,
};

struct Material {
    base_color: vec4f,
    // x: metallic, y: roughness, z: 1 unlit, w: alpha
    params: vec4f,
    // x: 1 with a normal map, y: 1 with two-sided lighting, z: lightmap range (0 off),
    // w: occlusion strength in the metallic-roughness map's red (0 none).
    maps: vec4f,
    // rgb: emissiveColor, w: 1 with an emissive texture.
    emissive: vec4f,
    // Skin shading (SkinShading), all zero for other materials.
    // A cartoon (ToonShading, x 3 or 4) and an eye (x 2) keep their own settings in
    // these four; see toon_shade and eye_iris_uv.
    // x: 1 skin (1.25 with painted creases), y: micro-normal tiling, z: its strength, w: second lobe's share.
    skin: vec4f,
    // rgb: how far each channel's diffuse normal blurs, w: first lobe's roughness scale.
    skin_scatter: vec4f,
    // rgb: each channel's wrap past the terminator, w: second lobe's roughness scale.
    skin_wrap: vec4f,
    // rgb: light through thin edges, w: specular reflectance.
    skin_transmission: vec4f,
    // x: base colour map, y: metallic-roughness map. Absent maps bind white.
    textures: vec4u,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var specular_probe: texture_cube<f32>;
@group(0) @binding(2) var probe_sampler: sampler;
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
// The opt-in planar mirror's view (ModelRenderer::set_mirror_texture),
// drawn flipped left to right ([`mirror_view_projection`]).
@group(0) @binding(5) var mirror_texture: texture_2d<f32>;
@group(0) @binding(6) var local_probe_a: texture_cube<f32>;
@group(0) @binding(7) var local_probe_b: texture_cube<f32>;
@group(0) @binding(8) var local_probe_c: texture_cube<f32>;
@group(0) @binding(9) var local_probe_d: texture_cube<f32>;
@group(0) @binding(10) var local_probe_e: texture_cube<f32>;

fn inside_probe(volume: LocalBox, at: vec3f) -> bool {
    return volume.position.w > 0.0 && all(at > volume.lo.xyz) && all(at < volume.hi.xyz);
}

fn local_radiance(probe: texture_cube<f32>, volume: LocalBox, at: vec3f, r: vec3f, roughness: f32) -> vec3f {
    let wall = select(volume.lo.xyz, volume.hi.xyz, r >= vec3f(0.0));
    let distances = abs(wall - at) / max(abs(r), vec3f(1e-5));
    let distance = min(distances.x, min(distances.y, distances.z));
    let ray = at + r * distance - volume.position.xyz;
    return textureSampleLevel(probe, probe_sampler, ray, clamp(roughness, 0.0, 1.0) * volume.lo.w).rgb * volume.position.w;
}

// How much of the shadowed light reaches `p` (1 lit, 0 shadowed): the map
// compared over a disc of taps, each filtered bilinearly. Outside the map,
// lit. With contact hardening on (globals.shadow_soft.x), the disc turns
// per pixel and widens with the receiver's distance past the casters the
// first taps find.
fn shadow_visibility(p: vec3f, n: vec3f, pixel: vec2f) -> f32 {
    let clip = globals.shadow_view_proj * vec4f(p + n * globals.shadow.z, 1.0);
    let uv = vec2f(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let depth = clip.z;
    let texel = globals.shadow.y;
    var reach = globals.shadow.w;
    // A 12-tap Poisson disc.
    var taps = array<vec2f, 12>(
        vec2f(-0.326, -0.406), vec2f(-0.840, -0.074), vec2f(-0.696, 0.457),
        vec2f(-0.203, 0.621), vec2f(0.962, -0.195), vec2f(0.473, -0.480),
        vec2f(0.519, 0.767), vec2f(0.185, -0.893), vec2f(0.507, 0.064),
        vec2f(0.896, 0.412), vec2f(-0.322, -0.933), vec2f(-0.792, -0.598),
    );
    var turn = mat2x2f(1.0, 0.0, 0.0, 1.0);
    let inside = all(uv > vec2f(0.0)) && all(uv < vec2f(1.0)) && depth < 1.0;
    if globals.shadow_soft.x > 0.0 && inside {
        // Interleaved gradient noise (Jimenez 2014) turns the disc.
        let angle = 6.2831853 * fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
        turn = mat2x2f(cos(angle), sin(angle), -sin(angle), cos(angle));
        // The casters' mean depth over a wide disc (up to 32 texels).
        let size = vec2f(textureDimensions(shadow_map));
        let search = 32.0;
        var blockers = 0.0;
        var sum = 0.0;
        for (var i = 0; i < 12; i++) {
            let at = vec2i((uv + turn * taps[i] * texel * search) * size);
            let d = textureLoad(shadow_map, clamp(at, vec2i(0), vec2i(size) - 1), 0);
            if d < depth {
                sum += d;
                blockers += 1.0;
            }
        }
        if blockers < 0.5 {
            return 1.0;
        }
        let gap = (depth - sum / blockers) * globals.shadow_soft.y;
        let penumbra = gap * globals.shadow_soft.x / max(globals.shadow_soft.z, 1e-6);
        reach = clamp(max(reach, penumbra), 1.0, search);
    }
    var lit = 0.0;
    for (var i = 0; i < 12; i++) {
        lit += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + turn * taps[i] * texel * reach, depth);
    }
    return select(1.0, lit / 12.0, inside);
}

// The environment's irradiance over pi along `d` (bands 0 to 2).
fn environment_irradiance(d: vec3f) -> vec3f {
    let c = globals.irradiance;
    return max(
        c[0].rgb * 0.282095
            + c[1].rgb * (0.488603 * d.y)
            + c[2].rgb * (0.488603 * d.z)
            + c[3].rgb * (0.488603 * d.x)
            + c[4].rgb * (1.092548 * d.x * d.y)
            + c[5].rgb * (1.092548 * d.y * d.z)
            + c[6].rgb * (0.315392 * (3.0 * d.z * d.z - 1.0))
            + c[7].rgb * (1.092548 * d.x * d.z)
            + c[8].rgb * (0.546274 * (d.x * d.x - d.y * d.y)),
        vec3f(0.0),
    );
}
@group(1) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(1) var<storage, read> joints: array<mat4x4f>;
// Cloth (ModelRenderer::set_cloth_buffers): per bound vertex two offset
// indices and their weights' bits; per offset xyz in the skin's space.
@group(1) @binding(2) var<storage, read> cloth_bindings: array<vec4u>;
@group(1) @binding(3) var<storage, read> cloth_offsets: array<vec4f>;
@group(2) @binding(0) var base_texture: texture_2d<f32>;
@group(2) @binding(1) var base_sampler: sampler;
@group(2) @binding(2) var<uniform> material: Material;
@group(2) @binding(3) var normal_texture: texture_2d<f32>;
@group(2) @binding(4) var metallic_roughness_texture: texture_2d<f32>;
@group(2) @binding(5) var emissive_texture: texture_2d<f32>;
@group(2) @binding(6) var lightmap_texture: texture_2d<f32>;
@group(2) @binding(7) var skin_detail_texture: texture_2d<f32>;
// The opt-in second atlas, and the groups of each texel
// (LightmapBlend::texel; 0: never blended).
@group(2) @binding(8) var lightmap_other_texture: texture_2d<f32>;
@group(2) @binding(9) var lightmap_group_texture: texture_2d<u32>;

// How far the lightmap at `uv` is toward the other atlas.
fn lightmap_share(uv: vec2f) -> f32 {
    let size = vec2f(textureDimensions(lightmap_group_texture));
    let texel = vec2i(clamp(uv * size, vec2f(0.0), size - 1.0));
    let packed = textureLoad(lightmap_group_texture, texel, 0).r;
    if packed == 0u {
        return 0.0;
    }
    let groups = (vec3u(packed) >> vec3u(0u, 5u, 10u)) & vec3u(31u);
    let first = f32((packed >> 15u) & 255u) / 255.0;
    let second = f32((packed >> 23u) & 255u) / 255.0;
    let weights = vec3f(first, second, max(1.0 - first - second, 0.0));
    return dot(weights, vec3f(
        globals.lightmap_blend[groups.x / 4u][groups.x % 4u],
        globals.lightmap_blend[groups.y / 4u][groups.y % 4u],
        globals.lightmap_blend[groups.z / 4u][groups.z % 4u],
    ));
}

// Skin shading's diffuse normals, one column per colour channel (red,
// green, blue), and the smooth vertex normal; set by fs_main for a skin
// material.
var<private> skin_normals: mat3x3f;
var<private> skin_smooth: vec3f;

// Each channel's diffuse cosine to `l`, wrapped past the terminator and
// normalized so the channel takes no more light in all than Lambert's
// (Green's (c + w) / (1 + w)^2): a wide wrap moves red light from the lit
// side into the terminator rather than adding it everywhere, which tinted
// broad lit skin orange against an offline render of the same light.
fn skin_cosines(l: vec3f) -> vec3f {
    let c = vec3f(dot(skin_normals[0], l), dot(skin_normals[1], l), dot(skin_normals[2], l));
    let w = material.skin_wrap.rgb;
    return clamp((c + w) / ((vec3f(1.0) + w) * (vec3f(1.0) + w)), vec3f(1e-6), vec3f(1.0));
}

// A hemispheric light's half-Lambert blend, per channel.
fn skin_half_cosines(up: vec3f) -> vec3f {
    let c = vec3f(dot(skin_normals[0], up), dot(skin_normals[1], up), dot(skin_normals[2], up));
    return clamp(c * 0.5 + 0.5, vec3f(1e-6), vec3f(1.0));
}

// Two GGX lobes at scaled roughness, mixed (skin's oily sheen over its
// rougher layer).
fn skin_specular(n: vec3f, v: vec3f, l: vec3f, n_dot_l: f32, n_dot_v: f32, roughness: f32, f0: vec3f) -> vec3f {
    let first = specular_brdf(n, v, l, n_dot_l, n_dot_v, clamp(roughness * material.skin_scatter.w, 0.02, 1.0), f0);
    let second = specular_brdf(n, v, l, n_dot_l, n_dot_v, clamp(roughness * material.skin_wrap.w, 0.02, 1.0), f0);
    return mix(first, second, material.skin.w);
}

// Light from behind coming through toward the eye, strongest at the
// silhouette where the flesh is thinnest (ears, fingers, nostrils).
fn skin_transmission(v: vec3f, l: vec3f) -> vec3f {
    let n = skin_smooth;
    let through = pow(clamp(dot(v, -normalize(l + n * 0.35)), 0.0, 1.0), 6.0);
    let edge = 1.0 - clamp(dot(n, v), 0.0, 1.0);
    return material.skin_transmission.rgb * through * (0.25 + 0.75 * edge);
}

// Babylon's cotangent_frame (bumpFragmentFunctions): the tangent frame from
// the screen-space derivatives of the position and the texture coordinates.
// WebGPU's y runs down the screen where WebGL's runs up, which turns both
// tangent and bitangent; `signs` puts them back with glTF's
// invertNormalMapX for a left-handed scene.
fn cotangent_frame(normal: vec3f, p: vec3f, uv: vec2f, signs: vec2f) -> mat3x3f {
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, normal);
    let dp1perp = cross(normal, dp1);
    let tangent = (dp2perp * duv1.x + dp1perp * duv2.x) * signs.x;
    let bitangent = (dp2perp * duv1.y + dp1perp * duv2.y) * signs.y;
    let det = max(dot(tangent, tangent), dot(bitangent, bitangent));
    let invmax = select(0.0, inverseSqrt(det), det > 0.0);
    return mat3x3f(tangent * invmax, bitangent * invmax, normal);
}

struct VertexIn {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(5) lightmap_uv: vec2f,
    @builtin(vertex_index) vertex: u32,
};

// A cloth offset's turn (w): 0 for none, else a rotation vector (sine of
// the angle along the axis) in 8 bits a component, as an exact integer:
// x + 256 y + 65536 z, each component 128 + 127 times its value.
fn cloth_turn(w: f32) -> vec3f {
    let code = u32(max(w, 0.0));
    if code == 0u {
        return vec3f(0.0);
    }
    let q = vec3f(f32(code & 255u), f32((code >> 8u) & 255u), f32((code >> 16u) & 255u));
    return (q - 128.0) / 127.0;
}

// A skinning matrix moved by the vertex's cloth offset, if the draw has
// cloth, and turned about the moved vertex by the cloth's turn there, so
// folds shade as they lie. `position` is the vertex in bind space.
fn with_cloth(m: mat4x4f, vertex: u32, position: vec3f) -> mat4x4f {
    if draw.skin.z == 0u {
        return m;
    }
    let binding = cloth_bindings[draw.skin.w + vertex];
    let base = draw.skin.z - 1u;
    let a = cloth_offsets[base + binding.x];
    let b = cloth_offsets[base + binding.y];
    let wa = bitcast<f32>(binding.z);
    let wb = bitcast<f32>(binding.w);
    let offset = a.xyz * wa + b.xyz * wb;
    let turn = cloth_turn(a.w) * wa + cloth_turn(b.w) * wb;
    var moved = m;
    let s = min(length(turn), 1.0);
    if s > 1e-4 {
        // Rodrigues: turn the matrix's axes by angle asin(s) about `axis`.
        let axis = turn / length(turn);
        let c = sqrt(1.0 - s * s);
        let k = mat3x3f(
            vec3f(0.0, axis.z, -axis.y),
            vec3f(-axis.z, 0.0, axis.x),
            vec3f(axis.y, -axis.x, 0.0),
        );
        let r = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0))
            + k * s + k * k * (1.0 - c);
        let skinned = (m * vec4f(position, 1.0)).xyz;
        let axes = r * mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz);
        moved[0] = vec4f(axes[0], m[0].w);
        moved[1] = vec4f(axes[1], m[1].w);
        moved[2] = vec4f(axes[2], m[2].w);
        // Keep the vertex where skinning put it: turn about it.
        moved[3] = vec4f(skinned - axes * position, m[3].w);
    }
    moved[3] = moved[3] + vec4f(offset, 0.0);
    return moved;
}

struct VertexOut {
    // Invariant: the depth pass and the colour pass must agree to the bit.
    @invariant @builtin(position) clip: vec4f,
    @location(0) world_position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    // The vertex as the model stores it, before skin and world
    // (Babylon's positionUpdated).
    @location(3) model_position: vec3f,
    @location(4) lightmap_uv: vec2f,
    // Multiplies the albedo and alpha: a mesh's own vertex colours
    // (ModelRenderer::upload_mesh), white for every other draw.
    @location(5) color: vec4f,
};

struct ColorIn {
    @location(9) color: vec4f,
};

struct SkinIn {
    @location(3) joints: vec4u,
    @location(4) weights: vec4f,
};

struct SecondarySkinIn {
    @location(6) joints: vec4u,
    @location(7) weights: vec4f,
};

fn secondary_skin_matrix(skin: SecondarySkinIn) -> mat4x4f {
    let base = draw.skin.x;
    return joints[base + skin.joints.x] * skin.weights.x
        + joints[base + skin.joints.y] * skin.weights.y
        + joints[base + skin.joints.z] * skin.weights.z
        + joints[base + skin.joints.w] * skin.weights.w;
}

fn skin_matrix(skin: SkinIn) -> mat4x4f {
    let base = draw.skin.x;
    return joints[base + skin.joints.x] * skin.weights.x
        + joints[base + skin.joints.y] * skin.weights.y
        + joints[base + skin.joints.z] * skin.weights.z
        + joints[base + skin.joints.w] * skin.weights.w;
}

fn shade_vertex(in: VertexIn, model: mat4x4f) -> VertexOut {
    var out: VertexOut;
    let world = model * vec4f(in.position, 1.0);
    out.clip = globals.view_proj * world;
    out.world_position = world.xyz;
    // The world matrices here scale uniformly or mirror an axis, and the
    // joints barely scale, so the upper 3x3 turns normals as the inverse
    // transpose would.
    out.normal = (model * vec4f(in.normal, 0.0)).xyz;
    out.uv = in.uv;
    out.lightmap_uv = in.lightmap_uv;
    out.model_position = in.position;
    out.color = vec4f(1.0);
    return out;
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    return shade_vertex(in, draw.world);
}

// The world matrix at the front of each Draw, as a per-instance vertex stream.
@vertex
fn vs_instanced(in: VertexIn, @location(3) x: vec4f, @location(4) y: vec4f,
                @location(6) z: vec4f, @location(7) w: vec4f) -> VertexOut {
    return shade_vertex(in, mat4x4f(x, y, z, w));
}

@vertex
fn vs_colored(in: VertexIn, color: ColorIn) -> VertexOut {
    var out = shade_vertex(in, draw.world);
    out.color = color.color;
    return out;
}

@vertex
fn vs_skinned(in: VertexIn, skin: SkinIn) -> VertexOut {
    return shade_vertex(in, draw.world * with_cloth(skin_matrix(skin), in.vertex, in.position));
}

@vertex
fn vs_skinned_extended(in: VertexIn, skin: SkinIn, extra: SecondarySkinIn) -> VertexOut {
    return shade_vertex(in, draw.world * with_cloth(skin_matrix(skin) + secondary_skin_matrix(extra), in.vertex, in.position));
}

struct CenterIn {
    @location(8) center: vec3f,
};

// A joint matrix's rotation as a unit quaternion (xyz, w), its columns
// normalised first so a little scale does not skew it.
fn joint_rotation(m: mat4x4f) -> vec4f {
    let x = normalize(m[0].xyz);
    let y = normalize(m[1].xyz);
    let z = normalize(m[2].xyz);
    let trace = x.x + y.y + z.z;
    var q: vec4f;
    if trace > 0.0 {
        let s = sqrt(trace + 1.0) * 2.0;
        q = vec4f((y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25 * s);
    } else if x.x > y.y && x.x > z.z {
        let s = sqrt(1.0 + x.x - y.y - z.z) * 2.0;
        q = vec4f(0.25 * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s);
    } else if y.y > z.z {
        let s = sqrt(1.0 + y.y - x.x - z.z) * 2.0;
        q = vec4f((y.x + x.y) / s, 0.25 * s, (z.y + y.z) / s, (z.x - x.z) / s);
    } else {
        let s = sqrt(1.0 + z.z - x.x - y.y) * 2.0;
        q = vec4f((z.x + x.z) / s, (z.y + y.z) / s, 0.25 * s, (x.y - y.x) / s);
    }
    return normalize(q);
}

fn rotation_matrix(q: vec4f) -> mat3x3f {
    let x2 = q.x + q.x;
    let y2 = q.y + q.y;
    let z2 = q.z + q.z;
    let xx = q.x * x2;
    let xy = q.x * y2;
    let xz = q.x * z2;
    let yy = q.y * y2;
    let yz = q.y * z2;
    let zz = q.z * z2;
    let wx = q.w * x2;
    let wy = q.w * y2;
    let wz = q.w * z2;
    return mat3x3f(
        vec3f(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3f(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3f(xz + wy, yz - wx, 1.0 - (xx + yy)),
    );
}

// The weighted sum of the joints' quaternions, each turned to the first's
// hemisphere.
fn blend_rotation(skin: SkinIn, extra: SecondarySkinIn) -> vec4f {
    let base = draw.skin.x;
    let first = joint_rotation(joints[base + skin.joints.x]);
    var q = first * skin.weights.x;
    for (var i = 1; i < 4; i++) {
        let r = joint_rotation(joints[base + skin.joints[i]]);
        q += select(r, -r, dot(r, first) < 0.0) * skin.weights[i];
    }
    for (var i = 0; i < 4; i++) {
        if extra.weights[i] > 0.0 {
            let r = joint_rotation(joints[base + extra.joints[i]]);
            q += select(r, -r, dot(r, first) < 0.0) * extra.weights[i];
        }
    }
    return normalize(q);
}

// Centre-of-rotation skinning (Le and Hodgins 2016): the vertex turns by
// the blended rotation about its centre, which moves as linear blending
// moves it. The world matrix follows.
@vertex
fn vs_skinned_centers(in: VertexIn, skin: SkinIn, extra: SecondarySkinIn, center: CenterIn) -> VertexOut {
    let blended = skin_matrix(skin) + secondary_skin_matrix(extra);
    let r = rotation_matrix(blend_rotation(skin, extra));
    let moved_center = (blended * vec4f(center.center, 1.0)).xyz;
    let t = moved_center - r * center.center;
    let model = mat4x4f(vec4f(r[0], 0.0), vec4f(r[1], 0.0), vec4f(r[2], 0.0), vec4f(t, 1.0));
    return shade_vertex(in, draw.world * with_cloth(model, in.vertex, in.position));
}

fn outline_vertex(in: VertexIn, model: mat4x4f) -> VertexOut {
    if draw.mirror.y > 0.5 && globals.screen.x > 0.0 {
        // The width in target pixels: the vertex moved on screen the way its
        // normal points there.
        var out = shade_vertex(in, model);
        let normal = normalize((model * vec4f(in.normal, 0.0)).xyz);
        let ahead = globals.view_proj * vec4f(out.world_position + normal * 0.01, 1.0);
        let half_size = 0.5 / globals.screen.xy;
        let step = (ahead.xy / ahead.w - out.clip.xy / out.clip.w) * half_size;
        if ahead.w > 0.0 && out.clip.w > 0.0 && dot(step, step) > 1e-12 {
            out.clip = vec4f(out.clip.xy + normalize(step) * draw.outline.w / half_size * out.clip.w, out.clip.zw);
        }
        return out;
    }
    var pushed = in;
    pushed.position = in.position + in.normal * draw.outline.w;
    return shade_vertex(pushed, model);
}

@vertex
fn vs_outline(in: VertexIn) -> VertexOut {
    return outline_vertex(in, draw.world);
}

@vertex
fn vs_outline_skinned(in: VertexIn, skin: SkinIn) -> VertexOut {
    return outline_vertex(in, draw.world * with_cloth(skin_matrix(skin), in.vertex, in.position));
}

@vertex
fn vs_outline_skinned_extended(in: VertexIn, skin: SkinIn, extra: SecondarySkinIn) -> VertexOut {
    return outline_vertex(in, draw.world * with_cloth(skin_matrix(skin) + secondary_skin_matrix(extra), in.vertex, in.position));
}

// 1 where `p` is inside a dynamic light's range, else 0.
fn light_reaches(light: vec4f, p: vec3f) -> u32 {
    let offset = light.xyz - p;
    return select(0u, 1u, dot(offset, offset) < light.w * light.w);
}

// `draw_opaque_depth`: the depth is all that is kept.
@fragment
fn fs_depth() -> @location(0) vec4f {
    return vec4f(0.0);
}

@fragment
fn fs_outline() -> @location(0) vec4f {
    return vec4f(draw.outline.rgb, material.base_color.a * material.params.w);
}

const PI: f32 = 3.141592653589793;

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn diffuse_brdf(n_dot_l: f32, n_dot_v: f32, v_dot_h: f32, roughness: f32) -> f32 {
    if globals.image.z < 0.5 {
        return 1.0 / PI;
    }
    // diffuseBRDF_Burley
    let fresnel90 = 0.5 + 2.0 * v_dot_h * v_dot_h * roughness;
    let fl = 1.0 + (fresnel90 - 1.0) * pow5(clamp(1.0 - n_dot_v, 1e-6, 1.0));
    let fv = 1.0 + (fresnel90 - 1.0) * pow5(clamp(1.0 - n_dot_l, 1e-6, 1.0));
    return fl * fv / PI;
}

// computeSpecularLighting, with convertRoughnessToAverageSlope's
// minimum variance.
fn specular_brdf(n: vec3f, v: vec3f, l: vec3f, n_dot_l: f32, n_dot_v: f32, roughness: f32, f0: vec3f) -> vec3f {
    let h = normalize(v + l);
    let n_dot_h = clamp(dot(n, h), 1e-6, 1.0);
    let v_dot_h = clamp(dot(v, h), 0.0, 1.0);
    let alpha_g = roughness * roughness + 0.0005;
    let a2 = alpha_g * alpha_g;
    let fresnel = f0 + (vec3f(1.0) - f0) * pow5(1.0 - v_dot_h);
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let distribution = a2 / (PI * d * d);
    let ggx_v = n_dot_l * sqrt(n_dot_v * (n_dot_v - a2 * n_dot_v) + a2);
    let ggx_l = n_dot_v * sqrt(n_dot_l * (n_dot_l - a2 * n_dot_l) + a2);
    let visibility = 0.5 / (ggx_v + ggx_l);
    return fresnel * distribution * visibility * n_dot_l;
}

// SHAG BladeEnvironment's 16-pixel cube: a grey brighter toward up,
// round(255 * (0.2 + 0.4 * (up * 0.5 + 0.5))), read as linear (gammaSpace
// false). Its mips blur it: with linearSpecularLOD the level is
// log2(16) * roughness, so a rough surface sees the faces' averages, about
// 0.4 plus a little toward up; mixing by roughness stands in for them.
fn reflection_fill(r: vec3f, roughness: f32) -> f32 {
    let up = r.y / max(length(r), 1e-6);
    let sharp = round(255.0 * (0.2 + 0.4 * (up * 0.5 + 0.5))) / 255.0;
    return mix(sharp, 0.4 + 0.1 * up, clamp(roughness, 0.0, 1.0));
}

// The split-sum environment BRDF (Karis's analytic fit), standing in for
// Babylon's BRDF lookup texture: scale and bias on F0.
fn environment_brdf(n_dot_v: f32, roughness: f32) -> vec2f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    return vec2f(-1.04, 1.04) * a004 + r.zw;
}

// wash-fps EmpCorePlugin's CUSTOM_FRAGMENT_BEFORE_FOG: the base texture
// again at a rippling offset, as light on the pole discs. Sampled outside
// any branch (uniform control flow); a draw without one adds nothing.
fn pole_ripple(in: VertexOut) -> vec3f {
    let shape = draw.ripple_shape;
    if SKIP_UNUSED_SHADING && (shape.z <= 0.0 || shape.x <= 0.0) {
        return vec3f(0.0);
    }
    let p = in.model_position;
    let r = length(p.xy);
    // smoothstep is undefined with equal edges, as an unset shape has.
    let disc = (1.0 - smoothstep(shape.x * 0.55, shape.x, r)) * smoothstep(shape.y, shape.y + 0.05, abs(p.z));
    let on = select(0.0, disc, shape.z > 0.0 && shape.x > 0.0);
    let angle = atan2(p.y, p.x);
    let t = shape.w;
    let warp = vec2f(sin(r * 55.0 - t * 4.0 + angle * 3.0), cos(r * 40.0 - t * 3.1 - angle * 2.0))
        * (draw.ripple_tint.w * on);
    let texel = textureSample(base_texture, base_sampler, in.uv + warp).rgb;
    let ring = 0.5 + 0.5 * sin(r * draw.ripple_rings.x - t * draw.ripple_rings.y);
    let flicker = 0.85 + 0.15 * sin(t * 23.0 + angle * 5.0);
    return texel * draw.ripple_tint.rgb * (shape.z * (0.35 + 0.9 * ring * ring) * flicker * on);
}

// An eye's catchlight (EyeShading's catchlight): a soft round reflection
// on the cornea, placed in the iris's own UV a little up and toward the
// viewer's right of the pupil, as the eye sees the room's upper light.
fn eye_catchlight(in: VertexOut, uv: vec2f) -> f32 {
    let a = material.skin_scatter;
    let b = material.skin_wrap;
    let da = distance(uv, a.xy) / max(a.z, 1e-4);
    let db = distance(uv, b.xy) / max(b.z, 1e-4);
    let iris = select(b, a, da < db);
    let n = normalize(in.normal);
    let p = in.world_position;
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let gu = dp2perp * duv1.x + dp1perp * duv2.x;
    let gv = dp2perp * duv1.y + dp1perp * duv2.y;
    let area = dot(n, cross(dp1, dp2));
    let v = normalize(globals.eye.xyz - p);
    let up = vec3f(0.0, 1.0, 0.0);
    let right = normalize(cross(up, v) + vec3f(1e-5, 0.0, 0.0));
    // World directions, as UV directions on this surface.
    var up_uv = vec2f(dot(gu, up), dot(gv, up)) * sign(area);
    var right_uv = vec2f(dot(gu, right), dot(gv, right)) * sign(area);
    up_uv = up_uv / max(length(up_uv), 1e-12);
    right_uv = right_uv / max(length(right_uv), 1e-12);
    let center = iris.xy + (up_uv * 0.2 - right_uv * 0.3) * iris.z;
    let spot = distance(uv, center) / (0.11 * iris.z);
    return 1.0 - smoothstep(0.6, 1.0, spot);
}

// How far an eye's cornea turns its normal past the eyeball's
// (EyeShading's bulge): the cornea is a smaller sphere, so its normal
// tilts away from the iris centre faster than the eyeball's does.
fn eye_cornea_bulge(in: VertexOut, uv: vec2f) -> vec3f {
    let a = material.skin_scatter;
    let b = material.skin_wrap;
    let da = distance(uv, a.xy) / max(a.z, 1e-4);
    let db = distance(uv, b.xy) / max(b.z, 1e-4);
    let iris = select(b, a, da < db);
    let d = min(da, db);
    let dp1 = dpdx(in.world_position);
    let dp2 = dpdy(in.world_position);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let det = duv1.x * duv2.y - duv2.x * duv1.y;
    if abs(det) < 1e-14 {
        return vec3f(0.0);
    }
    // The surface's change per unit of UV.
    let dpdu = (dp1 * duv2.y - dp2 * duv1.y) / det;
    let dpdv = (dp2 * duv1.x - dp1 * duv2.x) / det;
    let offset = uv - iris.xy;
    let outward = offset.x * dpdu + offset.y * dpdv;
    let inside = 1.0 - smoothstep(0.95, 1.2, d);
    return outward * material.skin_transmission.w * inside;
}

// An eye's iris, seen through its cornea (EyeShading): the UV the view
// ray reaches on the iris plane `iris_depth` behind the surface after
// refracting, and how far the surface point is from the nearer iris's
// centre in iris radii.
fn eye_iris_uv(in: VertexOut, uv: vec2f) -> vec3f {
    let a = material.skin_scatter;
    let b = material.skin_wrap;
    let da = distance(uv, a.xy) / max(a.z, 1e-4);
    let db = distance(uv, b.xy) / max(b.z, 1e-4);
    let d = min(da, db);
    let radius = select(b.z, a.z, da < db);
    let n = normalize(in.normal);
    let p = in.world_position;
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    // UV's gradients over the surface.
    let area = dot(n, cross(dp1, dp2));
    let gu = dp2perp * duv1.x + dp1perp * duv2.x;
    let gv = dp2perp * duv1.y + dp1perp * duv2.y;
    let v = normalize(globals.eye.xyz - p);
    let into = refract(-v, n, 1.0 / max(material.skin.z, 1.0));
    let lateral = into - n * dot(into, n);
    let reach = lateral / max(-dot(into, n), 0.25) * material.skin.y;
    var shift = select(vec2f(0.0), vec2f(dot(gu, reach), dot(gv, reach)) / area, abs(area) > 1e-12);
    let most = radius * 0.6;
    shift *= min(1.0, most / max(length(shift), 1e-6));
    let inside = 1.0 - smoothstep(0.9, 1.1, d);
    return vec3f(uv + shift * inside, d);
}

override SKIP_UNUSED_SHADING: bool = false;
// Set only for Lit, LitTwoSided and Glass. Mesh animation and material
// choice are independent, including when a draw overrides its material.
override PLAIN_PBR: bool = false;
override SIMPLE_SURFACE: bool = false;

// A cartoon's picture (ToonShading) of a surface in `flat_light`, light that
// has no side: one lit tone and one shaded, a hard-edged shine and a rim.
// `reached` is how much of the shadowed light arrives.
fn toon_shade(albedo: vec3f, n: vec3f, v: vec3f, flat_light: vec3f, reached: f32) -> vec3f {
    // The key stands by the viewer, not in the scene: to their right, above.
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), v) + vec3f(1e-5, 0.0, 0.0));
    let up = cross(v, right);
    let side = material.skin_transmission.xy;
    let key = normalize(right * side.x + up * side.y + v * sqrt(max(1.0 - dot(side, side), 0.0)));
    let edge = max(material.skin.z, 1e-3);
    // An edge no thinner than a pixel, or it crawls.
    let facing = dot(n, key);
    let soft = max(edge, fwidth(facing) * 0.75);
    let lit = smoothstep(material.skin.y - soft, material.skin.y + soft, facing)
        * mix(1.0, smoothstep(0.3, 0.7, reached), material.skin.w);
    var color = albedo * flat_light * mix(material.skin_scatter.rgb, vec3f(1.0), lit);
    let shine = dot(n, normalize(key + v));
    let shine_soft = max(0.006, fwidth(shine) * 0.75);
    let size = material.skin_transmission.w;
    color += flat_light * material.skin_transmission.z * lit * smoothstep(size - shine_soft, size + shine_soft, shine);
    // The rim is light from above and behind: none under a chin or an arm.
    let grazing = 1.0 - clamp(dot(n, v), 0.0, 1.0);
    let width = material.skin_wrap.w;
    let rim = smoothstep(1.0 - width, 1.0 - width * 0.6, grazing) * smoothstep(-0.2, 0.3, n.y);
    return color + (albedo * 0.7 + vec3f(0.3)) * flat_light * material.skin_wrap.rgb * rim;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let mapped_uv = in.uv.x * draw.uv_rows.xy + in.uv.y * draw.uv_rows.zw + draw.uv_origin.xy;
    // Eyes (EyeShading): the iris seen through the refracting cornea.
    let eye = !PLAIN_PBR && material.skin.x > 1.5 && material.skin.x < 2.5 && material.params.z < 0.5;
    let toon = !PLAIN_PBR && material.skin.x > 2.5 && material.params.z < 0.5;
    var uv = mapped_uv;
    var iris_distance = 4.0;
    var cornea_bulge = vec3f(0.0);
    var catchlight = 0.0;
    if eye {
        let looked = eye_iris_uv(in, mapped_uv);
        uv = looked.xy;
        iris_distance = looked.z;
        cornea_bulge = eye_cornea_bulge(in, mapped_uv);
        catchlight = eye_catchlight(in, mapped_uv);
    }
    var texel = vec4f(1.0);
    if !PLAIN_PBR || material.textures.x != 0u {
        texel = textureSample(base_texture, base_sampler, uv);
    }
    // Material uniforms keep implicit derivatives in uniform control flow.
    let skin = !PLAIN_PBR && material.skin.x > 0.5 && material.skin.x < 1.5 && material.params.z < 0.5;
    var bump = vec3f(0.0, 0.0, 1.0);
    if !SIMPLE_SURFACE && (!SKIP_UNUSED_SHADING || material.maps.x > 0.5) {
        bump = textureSample(normal_texture, base_sampler, uv).xyz * 2.0 - 1.0;
        if material.maps.x > 1.5 {
            bump.z = sqrt(max(0.0, 1.0 - dot(bump.xy, bump.xy)));
        }
    }
    var metal_rough = vec4f(1.0);
    if !SIMPLE_SURFACE && (!PLAIN_PBR || material.textures.y != 0u) {
        metal_rough = textureSample(metallic_roughness_texture, base_sampler, uv);
    }
    var emissive_texel = vec3f(1.0);
    if !SIMPLE_SURFACE && (!SKIP_UNUSED_SHADING || material.emissive.w > 0.5) {
        emissive_texel = textureSample(emissive_texture, base_sampler, uv).rgb;
    }
    var skin_detail = vec3f(0.0, 0.0, 1.0);
    if !SKIP_UNUSED_SHADING || skin {
        skin_detail = textureSample(skin_detail_texture, base_sampler, uv * material.skin.y).xyz * 2.0 - 1.0;
    }
    let lm_dx = dpdx(in.lightmap_uv);
    let lm_dy = dpdy(in.lightmap_uv);
    let ripple = pole_ripple(in);
    let frame = cotangent_frame(normalize(in.normal), in.world_position, uv, NORMAL_MAP_SIGNS);
    let albedo_color = select(material.base_color.rgb, draw.tint.rgb, draw.tint.w > 0.5);
    var albedo = pow(texel.rgb, vec3f(2.2)) * albedo_color * in.color.rgb;
    // ToonShading.decal.
    if toon && material.skin.x > 3.5 && texel.a < 0.5 {
        discard;
    }
    // The eye's lids and socket shade it away from the iris, and a dark
    // limbal ring closes the iris.
    var eye_shade = 1.0;
    if eye {
        if texel.a < 0.5 {
            discard;
        }
        let ring = smoothstep(0.78, 0.98, iris_distance) * (1.0 - smoothstep(1.0, 1.2, iris_distance));
        eye_shade = 1.0 - material.skin_transmission.x * smoothstep(1.15, 2.6, iris_distance);
        // The upper lid shades the top of the eyeball.
        eye_shade *= 1.0 - material.skin_transmission.z * smoothstep(-0.05, 0.35, normalize(in.normal).y);
        albedo *= (1.0 - material.skin_transmission.y * ring) * eye_shade;
    }
    // A draw's alpha override (a fade) is stored plus one in uv_origin.w;
    // the material must already blend.
    let alpha = select(material.base_color.a * material.params.w, draw.uv_origin.w - 1.0, draw.uv_origin.w > 0.5) * in.color.a;
    // ModelMaterialInspection discriminants.
    let inspection = u32(globals.image.w);
    let face_sign = select(1.0, -1.0, !front && material.maps.y > 0.5);
    let geometric_normal = normalize(in.normal) * face_sign;
    var n = geometric_normal;
    if !SIMPLE_SURFACE && material.maps.x > 0.5 && inspection != 6u && inspection != 8u {
        n = normalize(frame * bump) * face_sign;
    }
    if skin && inspection != 6u && inspection != 8u {
        // The micro-normal over the material's own, by whiteout blending in
        // tangent space.
        let base = select(vec3f(0.0, 0.0, 1.0), bump, material.maps.x > 0.5);
        // A packed skin map's blue keeps less of the micro-normal where it
        // is brighter (lids, lips); old bakes leave it black.
        let strength = material.skin.z * select(1.0, 1.0 - metal_rough.b, material.maps.w > 0.0);
        let tilted = vec3f(base.xy + skin_detail.xy * strength, base.z * mix(1.0, skin_detail.z, strength));
        n = normalize(frame * normalize(tilted)) * face_sign;
    }
    if eye {
        n = normalize(n + cornea_bulge * face_sign);
    }
    if skin {
        skin_smooth = geometric_normal;
        let blur = material.skin_scatter.rgb;
        skin_normals = mat3x3f(
            normalize(mix(n, geometric_normal, blur.r)),
            normalize(mix(n, geometric_normal, blur.g)),
            normalize(mix(n, geometric_normal, blur.b)),
        );
    }
    // glTF's metallicRoughnessTexture stores roughness in green.
    let material_roughness = material.params.y * metal_rough.g;
    let has_irradiance = material.maps.z > 0.0 && all(in.lightmap_uv >= vec2f(0.0));
    var irradiance = vec3f(0.0);
    if has_irradiance && inspection < 7u {
        // The probe sampler stays linear at 1x, regardless of material filtering.
        let encoded = textureSampleGrad(lightmap_texture, probe_sampler, in.lightmap_uv, lm_dx, lm_dy).rgb;
        irradiance = pow(encoded, vec3f(2.2)) * material.maps.z;
        let share = lightmap_share(in.lightmap_uv);
        if share > 0.0 {
            let other = textureSampleGrad(lightmap_other_texture, probe_sampler, in.lightmap_uv, lm_dx, lm_dy).rgb;
            irradiance = mix(irradiance, pow(other, vec3f(2.2)) * material.maps.z, share);
        }
    }
    // Keep the half-space facing the mirror normal.
    if dot(globals.clip, vec4f(in.world_position, 1.0)) < 0.0 {
        discard;
    }
    switch inspection {
        case 1u: { return vec4f(albedo, alpha); }
        case 2u: { return vec4f(geometric_normal * 0.5 + 0.5, alpha); }
        case 3u: { return vec4f(n * 0.5 + 0.5, alpha); }
        case 4u: { return vec4f(vec3f(material_roughness), alpha); }
        case 5u: { return vec4f(irradiance, alpha); }
        default: {}
    }
    var color: vec3f;
    if !PLAIN_PBR && material.params.z > 0.5 {
        color = albedo;
    } else {
        var roughness = material_roughness;
        if eye {
            // A glassy cornea over the iris, a wet sclera round it.
            let cornea = 1.0 - smoothstep(0.95, 1.15, iris_distance);
            roughness = mix(material.skin_wrap.w, material.skin_scatter.w, cornea);
        }
        if !SIMPLE_SURFACE && globals.eye.w > 0.5 && material.maps.x > 0.5 && inspection != 6u && inspection != 8u {
            // Linear normal mips retain unresolved variation as vector shortening.
            let variance = max(0.0, 1.0 - length(bump));
            roughness = sqrt(min(1.0, roughness * roughness + variance));
        }
        let v = normalize(globals.eye.xyz - in.world_position);
        let n_dot_v = clamp(abs(dot(n, v)), 1e-6, 1.0);
        var diffuse = vec3f(0.0);
        var specular = vec3f(0.0);
        let metallic = select(material.params.x * metal_rough.b, 0.0, skin);
        var f0 = mix(vec3f(0.04), albedo, metallic);
        if skin {
            f0 = vec3f(material.skin_transmission.w);
        }
        if eye {
            f0 = vec3f(0.025);
        }
        // Ambient occlusion (glTF's occlusionTexture packed in the
        // metallic-roughness map's red): it darkens the sky's light and
        // the reflections, which reach into creases only in part.
        let open = (1.0 - material.maps.w * (1.0 - metal_rough.r)) * eye_shade;
        // SkinShading::painted_creases: the base colour is dark there already.
        let painted = skin && material.skin.x > 1.125;
        let occlusion = select(open, 1.0, painted);
        // ToonShading: the light with no side to it, and the shadow cast here.
        var flat_light = vec3f(0.0);
        var reached = 1.0;
        for (var i = 0; i < 4; i++) {
            let light = globals.lights[i];
            if light.kind.x == 1.0 {
                let ndl = clamp(dot(n, light.direction.xyz) * 0.5 + 0.5, 1e-6, 1.0);
                let l = normalize(light.direction.xyz);
                if toon {
                    flat_light += (light.ground.rgb + light.diffuse.rgb) * 0.5 * occlusion;
                } else if skin {
                    diffuse += mix(light.ground.rgb, light.diffuse.rgb, skin_half_cosines(light.direction.xyz))
                        * occlusion;
                    specular += skin_specular(n, v, l, ndl, n_dot_v, roughness, f0) * light.diffuse.rgb * occlusion;
                } else {
                    diffuse += mix(light.ground.rgb, light.diffuse.rgb, ndl) * occlusion;
                    specular += specular_brdf(n, v, l, ndl, n_dot_v, roughness, f0) * light.diffuse.rgb * occlusion;
                }
            } else if light.kind.x == 2.0 {
                let l = normalize(-light.direction.xyz);
                let h = normalize(v + l);
                let ndl = clamp(dot(n, l), 1e-6, 1.0);
                let vdh = clamp(dot(v, h), 0.0, 1.0);
                var visible = 1.0;
                if globals.shadow.x == f32(i + 1) {
                    visible = shadow_visibility(in.world_position, geometric_normal, in.clip.xy);
                }
                if toon {
                    reached = min(reached, visible);
                    // What a ball turned every way takes of it on its lit half.
                    flat_light += light.diffuse.rgb * (0.5 / PI);
                } else if skin {
                    // Scattered light reaches a little way into the shadow:
                    // its penumbra turns red before it falls dark.
                    let penumbra = visible * (1.0 - visible) * 4.0;
                    let scattered = vec3f(visible) + penumbra * material.skin_wrap.rgb * vec3f(1.2, 0.5, 0.3);
                    diffuse += light.diffuse.rgb * (skin_cosines(l) * diffuse_brdf(ndl, n_dot_v, vdh, roughness) * min(scattered, vec3f(1.0))
                        + skin_transmission(v, l) / PI);
                    specular += skin_specular(n, v, l, ndl, n_dot_v, roughness, f0) * light.diffuse.rgb * visible;
                } else {
                    diffuse += light.diffuse.rgb * ndl * diffuse_brdf(ndl, n_dot_v, vdh, roughness) * visible;
                    specular += specular_brdf(n, v, l, ndl, n_dot_v, roughness, f0) * light.diffuse.rgb * visible;
                }
            }
        }
        if draw.key_light.w > 0.0 && toon {
            flat_light += vec3f(draw.key_light.w * 0.5) * occlusion;
        } else if draw.key_light.w > 0.0 {
            let ndl = clamp(dot(n, draw.key_light.xyz) * 0.5 + 0.5, 1e-6, 1.0);
            let light = vec3f(draw.key_light.w);
            if skin {
                diffuse += light * skin_half_cosines(draw.key_light.xyz) * occlusion;
                specular += skin_specular(n, v, draw.key_light.xyz, ndl, n_dot_v, roughness, f0) * light * occlusion;
            } else {
                diffuse += light * ndl * occlusion;
                specular += specular_brdf(n, v, draw.key_light.xyz, ndl, n_dot_v, roughness, f0) * light * occlusion;
            }
        }
        // The cluster's point lights: physical (inverse square) falloff,
        // inside the range the cluster culls them to. Only those whose range
        // touches the draw's box are looked at.
        // Constant indices: looking lights up one by one costs more than the
        // lights that reach here do.
        // A single candidate already has its exact range test in the
        // loop below. Avoid testing the other fifteen lights first.
        var reach = draw.skin.y;
        if !SKIP_UNUSED_SHADING || countOneBits(draw.skin.y) > 1u {
            reach = 0u;
            reach |= light_reaches(globals.dynamic.lights[0u], in.world_position) << 0u;
            reach |= light_reaches(globals.dynamic.lights[3u], in.world_position) << 1u;
            reach |= light_reaches(globals.dynamic.lights[6u], in.world_position) << 2u;
            reach |= light_reaches(globals.dynamic.lights[9u], in.world_position) << 3u;
            reach |= light_reaches(globals.dynamic.lights[12u], in.world_position) << 4u;
            reach |= light_reaches(globals.dynamic.lights[15u], in.world_position) << 5u;
            reach |= light_reaches(globals.dynamic.lights[18u], in.world_position) << 6u;
            reach |= light_reaches(globals.dynamic.lights[21u], in.world_position) << 7u;
            reach |= light_reaches(globals.dynamic.lights[24u], in.world_position) << 8u;
            reach |= light_reaches(globals.dynamic.lights[27u], in.world_position) << 9u;
            reach |= light_reaches(globals.dynamic.lights[30u], in.world_position) << 10u;
            reach |= light_reaches(globals.dynamic.lights[33u], in.world_position) << 11u;
            reach |= light_reaches(globals.dynamic.lights[36u], in.world_position) << 12u;
            reach |= light_reaches(globals.dynamic.lights[39u], in.world_position) << 13u;
            reach |= light_reaches(globals.dynamic.lights[42u], in.world_position) << 14u;
            reach |= light_reaches(globals.dynamic.lights[45u], in.world_position) << 15u;
        }
        for (var near = draw.skin.y & reach; near != 0u; near &= near - 1u) {
            let i = firstTrailingBit(near);
            let data = globals.dynamic.lights[3u * i];
            let offset = data.xyz - in.world_position;
            let distance_squared = dot(offset, offset);
            if !(distance_squared < data.w * data.w) {
                continue;
            }
            let l = normalize(offset);
            let h = normalize(v + l);
            let ndl = clamp(dot(n, l), 1e-6, 1.0);
            let vdh = clamp(dot(v, h), 0.0, 1.0);
            let attenuation = 1.0 / max(distance_squared, 1e-6);
            let light_color = globals.dynamic.lights[3u * i + 1u].rgb * attenuation;
            if toon {
                flat_light += light_color * (smoothstep(-0.1, 0.2, dot(n, l)) * 0.6 / PI);
            } else if skin {
                diffuse += light_color * (skin_cosines(l) * diffuse_brdf(ndl, n_dot_v, vdh, roughness)
                    + skin_transmission(v, l) / PI);
                specular += skin_specular(n, v, l, ndl, n_dot_v, roughness, f0) * light_color;
            } else {
                diffuse += light_color * ndl * diffuse_brdf(ndl, n_dot_v, vdh, roughness);
                specular += specular_brdf(n, v, l, ndl, n_dot_v, roughness, f0) * light_color;
            }
        }
        // The opt-in environment's diffuse light: skin per channel along
        // its blurred normals, wrapped toward the mean as its lights wrap
        // past the terminator, plus the light behind coming through where
        // the flesh is thin. With no thickness to go by, that is only near
        // the silhouette: a broad surface seen face on (a thigh, a back)
        // lets none through, as an offline random walk with skin's few
        // millimetres of scattering shows.
        // Baked diffuse replaces the entire ambient term below. The
        // specular probes are still evaluated on baked surfaces.
        if globals.environment.x > 0.5 && !(has_irradiance && inspection < 7u) {
            var ambient: vec3f;
            if toon {
                // The mean of what arrives from everywhere, and as much of its
                // direction as the material keeps.
                ambient = mix(environment_irradiance(n), globals.irradiance[0].rgb * 0.282095, material.skin_scatter.w);
                flat_light += ambient * globals.environment.y * occlusion;
            } else if skin {
                let w = material.skin_wrap.rgb;
                let along = vec3f(
                    environment_irradiance(skin_normals[0]).r,
                    environment_irradiance(skin_normals[1]).g,
                    environment_irradiance(skin_normals[2]).b,
                );
                ambient = (along + w * globals.irradiance[0].rgb * 0.282095) / (vec3f(1.0) + w);
                let edge = 1.0 - clamp(dot(skin_smooth, v), 0.0, 1.0);
                ambient += environment_irradiance(-skin_smooth) * material.skin_transmission.rgb
                    * pow(edge, 4.0) * globals.environment.z;
            } else {
                ambient = environment_irradiance(n);
            }
            diffuse += ambient * globals.environment.y * occlusion;
        }
        if toon && has_irradiance && inspection < 7u {
            flat_light = irradiance;
        }
        if painted {
            specular *= open;
        }
        // MS_BRDF_ENERGY_CONSERVATION: the default BRDF lookup is always
        // bound, so direct specular and radiance gain back the energy a
        // single scattering loses (getEnergyConservationFactor; Babylon's
        // lookup y is the fit's scale plus bias).
        let lookup = environment_brdf(n_dot_v, roughness);
        let energy = vec3f(1.0) + f0 * (1.0 / max(lookup.x + lookup.y, 1e-3) - 1.0);
        // A static bake replaces diffuse only; never apply the same direct
        // lighting twice. Unmapped primitives follow the original path.
        if has_irradiance && inspection < 7u {
            diffuse = irradiance;
        }
        if eye {
            // The eye light: a soft source above and beside the viewer
            // whose reflection sits on the cornea, up and across from the
            // pupil whichever way the eye turns.
            specular += vec3f(catchlight * material.skin.w * eye_shade);
        }
        color = diffuse * albedo * (1.0 - metallic) + specular * energy;
        if toon {
            color = toon_shade(albedo, n, v, flat_light, reached);
        }
        // A reflection texture with no irradiance (its spherical polynomial
        // is empty): specular only, the fill along the reflected view ray,
        // times reflectionColor and environmentIntensity.
        let local = draw.mirror.z > 0.5 && !toon;
        if local && inside_probe(globals.local_boxes[0], in.world_position) {
            let rad = local_radiance(local_probe_a, globals.local_boxes[0], in.world_position, reflect(-v, n), roughness);
            color += rad * (f0 * lookup.x + vec3f(lookup.y)) * energy * open;
        } else if local && inside_probe(globals.local_boxes[1], in.world_position) {
            let rad = local_radiance(local_probe_b, globals.local_boxes[1], in.world_position, reflect(-v, n), roughness);
            color += rad * (f0 * lookup.x + vec3f(lookup.y)) * energy * open;
        } else if local && inside_probe(globals.local_boxes[2], in.world_position) {
            let rad = local_radiance(local_probe_c, globals.local_boxes[2], in.world_position, reflect(-v, n), roughness);
            color += rad * (f0 * lookup.x + vec3f(lookup.y)) * energy * open;
        } else if local && inside_probe(globals.local_boxes[3], in.world_position) {
            let rad = local_radiance(local_probe_d, globals.local_boxes[3], in.world_position, reflect(-v, n), roughness);
            color += rad * (f0 * lookup.x + vec3f(lookup.y)) * energy * open;
        } else if local && inside_probe(globals.local_boxes[4], in.world_position) {
            let rad = local_radiance(local_probe_e, globals.local_boxes[4], in.world_position, reflect(-v, n), roughness);
            color += rad * (f0 * lookup.x + vec3f(lookup.y)) * energy * open;
        } else if draw.reflection.w > 0.0 && !toon {
            let r = reflect(-v, n);
            let reflectance = f0 * lookup.x + vec3f(lookup.y);
            color += reflection_fill(r, roughness) * draw.reflection.rgb * reflectance * draw.reflection.w * energy * open;
        } else if globals.image.x > 0.0 && !toon {
            // The supplied mip chain is prefiltered in linear light with
            // perceptual roughness spaced uniformly from zero to one.
            var r = reflect(-v, n);
            if globals.probe_position.w > 0.0 && all(in.world_position > globals.probe_min.xyz) &&
                all(in.world_position < globals.probe_max.xyz) {
                let wall = select(globals.probe_min.xyz, globals.probe_max.xyz, r >= vec3f(0.0));
                let distances = abs(wall - in.world_position) / max(abs(r), vec3f(1e-5));
                let distance = min(distances.x, min(distances.y, distances.z));
                r = in.world_position + r * distance - globals.probe_position.xyz;
            }
            let radiance = textureSampleLevel(specular_probe, probe_sampler, r, clamp(roughness, 0.0, 1.0) * globals.image.y).rgb;
            let reflectance = f0 * lookup.x + vec3f(lookup.y);
            color += radiance * reflectance * globals.image.x * energy * open;
        }
    }
    // The opt-in planar mirror (ModelDraw::mirror): the mirror view at this
    // pixel, blurred by roughness, nudged by the normal map, stronger at
    // grazing angles. Lit materials only.
    if draw.mirror.x > 0.0 && globals.screen.z > 0.5 && material.params.z < 0.5 {
        let size = vec2i(textureDimensions(mirror_texture));
        let screen_uv = in.clip.xy * globals.screen.xy;
        let nudge = (n.xz - geometric_normal.xz) * 0.04;
        let uv = vec2f(1.0 - screen_uv.x, screen_uv.y) + nudge;
        let blur = clamp(material.params.y, 0.0, 1.0) * 0.03 + 0.0015;
        var reflected = vec4f(0.0);
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let at = vec2i((uv + vec2f(f32(x), f32(y)) * blur) * vec2f(size));
                reflected += textureLoad(mirror_texture, clamp(at, vec2i(0), size - 1), 0);
            }
        }
        reflected /= 9.0;
        let facing = clamp(abs(dot(n, normalize(globals.eye.xyz - in.world_position))), 0.0, 1.0);
        // Limit the horizontal projection to the polished face of a slab.
        let planar = select(1.0, smoothstep(0.55, 0.96, abs(geometric_normal.y)), draw.mirror.w > 0.5);
        let strength = draw.mirror.x * planar * (0.35 + 0.65 * pow(1.0 - facing, 3.0));
        color = mix(color, reflected.rgb, clamp(strength * reflected.a, 0.0, 1.0));
    }
    // The material's emissive: emissiveColor times its texture, which
    // glTF stores in gamma space (GAMMAEMISSIVE).
    var material_emissive = material.emissive.rgb;
    if !SIMPLE_SURFACE && material.emissive.w > 0.5 {
        material_emissive *= pow(emissive_texel, vec3f(2.2));
    }
    color += material_emissive;
    color += ripple;
    // A draw's emissive (a powerup glow), added as PBR adds its own.
    if draw.emissive.w > 0.5 {
        color += draw.emissive.rgb;
    }
    // Image processing runs as a post-process (`applyByPostProcess`), so the
    // output stays linear: pbr.fragment's clamp to 30 for the HDR target.
    color = clamp(color, vec3f(0.0), vec3f(30.0));
    // World fog (AtmosphericFogPlugin), by the pipeline's blend.
    color = atm_fog_apply(globals.fog, color, in.world_position, globals.eye.xyz, FOG_KIND, false);
    return vec4f(color, alpha);
}
