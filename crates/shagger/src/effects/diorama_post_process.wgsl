// Port of SHAG src/engine/effects/DioramaPostProcess.ts's GLSL: the HD-2D
// diorama pass (tilt-shift depth of field, mist, height haze, grade, mood
// grade with lookup tables, vignette, spotlight, shade field, grain) and,
// appended from lighting/pixel_cone_light.wgsl, the cone light.
//
// The GLSL works in Babylon's post-process UV (origin bottom left, v up);
// so does this, and `tex` / `depth_at` flip v where they sample a wgpu
// target (origin top left). The lookup tables and the shade field are raw
// uploads (Babylon loads them without flipping): sampled without a flip.
// `gl_FragCoord.xy` is `frag_of` (origin bottom left).
//
// The depth is camera-space Z, 0 where nothing is drawn, as SHAG's
// DepthRenderer writes it (see view_depth.wgsl).

struct Uniforms {
    // xy texelSize, z maxBlur, w dofTaps
    texel: vec4f,
    // x: focus distance, y: half width of the sharp band, z: falloff to full blur, w: far clamp
    focus: vec4f,
    // rgb mistColor, w skyMist
    mist_color: vec4f,
    // x: density per focus distance, y: start (distance), z: maximum amount; w useExtraDepth
    mist: vec4f,
    // x: saturation, y: split-tone strength (grade); z: contrast, w: near blur scale (shape)
    grade: vec4f,
    // rgb shadowTint, w aspect
    shadow_tint: vec4f,
    // rgb highlightTint, w edgeBlur
    highlight_tint: vec4f,
    // Height haze. x: amount, y: base height, z: height falloff, w: distance per focus distance
    haze: vec4f,
    // rgb hazeColor, w sharpen
    haze_color: vec4f,
    // xyz: direction towards the sun (world), w: glow strength
    sun_glow: vec4f,
    // xy: tan of half the field of view, x and y; z grain amount, w frame seed
    view_scale: vec4f,
    // Mood grade (GradeProfiles): matrix rows, lift, 1/gamma, gain, tint
    grade_r: vec4f,
    grade_g: vec4f,
    grade_b: vec4f,
    grade_lift: vec4f,
    grade_gamma_inv: vec4f,
    grade_gain: vec4f,
    grade_tint: vec4f,
    // x: saturation, y: contrast, z: exposure multiplier
    grade_shape: vec4f,
    // Vignette. x: amount, y: inner radius, z: outer radius, w: roundness (1 = circle)
    vignette: vec4f,
    // Multiplies the picture at full vignette
    vignette_color: vec4f,
    // xy lutAmounts, z the target's height in pixels
    lut_amounts: vec4f,
    // Spotlight. spot: x amount (0 = off). spotBox: xy centre (world x, z), zw half size.
    // spotEdge: x soft edge, y top, z height softness.
    // spotLook: x brightness kept outside, y saturation outside, z extra blur outside, w inside gain
    spot: vec4f,
    spot_box: vec4f,
    spot_edge: vec4f,
    spot_look: vec4f,
    spot_tint: vec4f,
    // Shade field. shade: x amount (0 = off), y top (world height), z brightness kept in the dark, w brightness kept unseen.
    // shadeBox: xy the field's corner (world x, z), zw its size. shadeTint: rgb the dark's tint, w saturation kept unseen.
    shade: vec4f,
    shade_box: vec4f,
    shade_tint: vec4f,
    // Cone light (pixel_cone_light.wgsl)
    cone_lamp: vec4f,
    cone_dir: vec4f,
    cone_shape: vec4f,
    cone_core: vec4f,
    cone_edge: vec4f,
    cone_look: vec4f,
    cone_spill: vec4f,
    cone_extra: vec4f,
    inv_view: mat4x4f,
    cone_view: mat4x4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// Babylon's textureSampler: the pass's input.
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var depth_map: texture_2d<f32>;
// Extra depth to merge (a pixel layer's models), camera-space Z, 0 = empty; used when mist.w > 0.5
@group(0) @binding(3) var extra_depth_map: texture_2d<f32>;
@group(0) @binding(4) var lut_a: texture_2d<f32>;
@group(0) @binding(5) var lut_b: texture_2d<f32>;
@group(0) @binding(6) var shade_map: texture_2d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var depth_sampler: sampler;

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

// vUV at this fragment.
fn uv_of(position: vec4f) -> vec2f {
    let uv = position.xy * u.texel.xy;
    return vec2f(uv.x, 1.0 - uv.y);
}

// gl_FragCoord.xy at this fragment.
fn frag_of(position: vec4f) -> vec2f {
    return vec2f(position.x, u.lut_amounts.z - position.y);
}

fn tex(uv: vec2f) -> vec3f {
    return textureSampleLevel(source, linear_sampler, vec2f(uv.x, 1.0 - uv.y), 0.0).rgb;
}

// 0 inside the vignette's inner radius, 1 past its outer radius
fn edge_of(uv: vec2f) -> f32 {
    var q = (uv - 0.5) * 2.0;
    q.x *= mix(1.0, u.shadow_tint.w, u.vignette.w);
    return smoothstep(u.vignette.y, u.vignette.z, length(q));
}

// A 16x16x16 lookup table laid out as a 256x16 strip (blue slices left to right).
// The two slices' coordinates (xy, zw); the blend between them in w of the second.
struct LutCoords {
    a: vec2f,
    b: vec2f,
    t: f32,
};

fn lut_coords(c_in: vec3f) -> LutCoords {
    let c = clamp(c_in, vec3f(0.0), vec3f(1.0));
    let b = c.b * 15.0;
    let s0 = floor(b);
    let s1 = min(s0 + 1.0, 15.0);
    let y = (c.g * 15.0 + 0.5) / 16.0;
    return LutCoords(
        vec2f((s0 * 16.0 + c.r * 15.0 + 0.5) / 256.0, y),
        vec2f((s1 * 16.0 + c.r * 15.0 + 0.5) / 256.0, y),
        b - s0,
    );
}

fn depth_at(t: texture_2d<f32>, uv: vec2f) -> f32 {
    return textureSampleLevel(t, depth_sampler, vec2f(uv.x, 1.0 - uv.y), 0.0).r;
}

fn scene_depth(uv: vec2f) -> f32 {
    var z = depth_at(depth_map, uv);
    if (u.mist.w > 0.5) {
        let e = depth_at(extra_depth_map, uv);
        if (e > 0.0 && (z <= 0.0 || e < z)) {
            z = e;
        }
    }
    // 0 is the clear value: nothing drawn (sky)
    return select(min(z, u.focus.w), u.focus.w, z <= 0.0);
}

fn blur_of(z: f32) -> f32 {
    // Nearer than focus blurs faster: the soft foreground of a miniature photo
    let d = select(z - u.focus.x, (u.focus.x - z) * u.grade.w, z < u.focus.x) - u.focus.y;
    return clamp(d / u.focus.z, 0.0, 1.0) * u.texel.z;
}

fn view_ray(uv: vec2f) -> vec3f {
    return vec3f((uv.x * 2.0 - 1.0) * u.view_scale.x, (uv.y * 2.0 - 1.0) * u.view_scale.y, 1.0);
}

// How far outside the spotlight's box a pixel is: 0 inside, 1 past the soft edge (and the sky)
fn spot_outside(uv: vec2f, z: f32) -> f32 {
    if (z >= u.focus.w) {
        return 1.0;
    }
    let world = (u.inv_view * vec4f(view_ray(uv) * z, 1.0)).xyz;
    let q = abs(world.xz - u.spot_box.xy) - u.spot_box.zw;
    let d = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
    let side = smoothstep(0.0, max(1.0, u.spot_edge.x), d);
    let up = smoothstep(u.spot_edge.y, u.spot_edge.y + max(1.0, u.spot_edge.z), world.y);
    return max(side, up);
}

const LUMA: vec3f = vec3f(0.2126, 0.7152, 0.0722);

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    let uv = uv_of(in.position);
    let frag = frag_of(in.position);
    let texel = u.texel.xy;
    let max_blur = u.texel.z;
    let z = scene_depth(uv);
    let edge = edge_of(uv);
    let spot_out = select(0.0, spot_outside(uv, z) * u.spot.x, u.spot.x > 0.0);
    let radius = max(max(blur_of(z), edge * u.highlight_tint.w * max_blur), spot_out * u.spot_look.z * max_blur);
    var color = tex(uv);

    let sharpen = u.haze_color.w;
    if (sharpen > 0.0) {
        // Unsharp mask: push each pixel away from its surroundings. Bright shapes
        // gain a soft dark rim against darker ground, the crisp look of a sharpened
        // photo. Fades out as depth of field takes over.
        let o = texel * 1.5;
        let around = (tex(uv + vec2f(o.x, o.y)) + tex(uv + vec2f(-o.x, o.y)) + tex(uv + vec2f(o.x, -o.y)) + tex(uv - o)) * 0.25;
        color = max(vec3f(0.0), color + (color - around) * sharpen * (1.0 - clamp(radius / 2.0, 0.0, 1.0)));
    }

    if (radius > 0.5) {
        var sum = color;
        var weight = 1.0;
        let taps = clamp(u.texel.w, 4.0, 32.0);
        for (var i = 0; i < 32; i++) {
            if (f32(i) >= taps) {
                break;
            }
            let fi = f32(i) + 0.5;
            let r = sqrt(fi / taps) * radius;
            let a = fi * 2.39996323;
            let suv = uv + vec2f(cos(a), sin(a)) * r * texel;
            let zs = scene_depth(suv);
            // Behind us: always part of our blur. In front: only if its own blur reaches us.
            let w = select(smoothstep(r - 1.0, r + 1.0, blur_of(zs)), 1.0, zs >= z - 1.0);
            sum += tex(suv) * w;
            weight += w;
        }
        color = sum / weight;
    }

    // A hand-held lamp (off unless its strength is set): lit before mist and grade, as a real light would be
    color = cone_lit(color, z, uv, frag);

    let behind = max(0.0, z - u.mist.y);
    var fog = (1.0 - exp(-behind * u.mist.x / u.focus.x)) * u.mist.z;
    if (z >= u.focus.w) {
        fog = u.mist.z * u.mist_color.w;
    }
    color = mix(color, u.mist_color.rgb, fog);

    if (u.haze.x > 0.0) {
        let ray = view_ray(uv);
        let world = (u.inv_view * vec4f(ray * z, 1.0)).xyz;
        let dir = normalize((u.inv_view * vec4f(ray, 0.0)).xyz);
        let low = select(exp(-max(0.0, world.y - u.haze.y) / max(1.0, u.haze.z)), 0.0, z >= u.focus.w);
        // Builds behind the focus, so what the camera looks at stays clear
        let far = 1.0 - exp(-max(0.0, z - u.focus.x * 0.8) * u.haze.w / u.focus.x);
        let glow = pow(max(0.0, dot(dir, u.sun_glow.xyz)), 5.0) * u.sun_glow.w;
        let h = clamp(u.haze.x * low * far * (1.0 + glow), 0.0, 1.0);
        color = mix(color, u.haze_color.rgb * (1.0 + glow), h);
    }

    let luma = dot(color, LUMA);
    color = max(vec3f(0.0), mix(vec3f(luma), color, u.grade.x));
    let tone = mix(u.shadow_tint.rgb, u.highlight_tint.rgb, smoothstep(0.05, 0.6, luma));
    color *= mix(vec3f(1.0), tone, u.grade.y);
    // Photographic contrast in linear light: a power curve pivoting on mid grey
    color = 0.18 * pow(max(color, vec3f(0.0)) / 0.18, vec3f(u.grade.z));

    // Mood grade
    color = vec3f(dot(u.grade_r.rgb, color), dot(u.grade_g.rgb, color), dot(u.grade_b.rgb, color)) * u.grade_shape.z;
    color = max(color * u.grade_gain.rgb + u.grade_lift.rgb * (1.0 - clamp(color, vec3f(0.0), vec3f(1.0))), vec3f(0.0));
    color = pow(color, u.grade_gamma_inv.rgb);
    let gl = dot(color, LUMA);
    color = max(vec3f(0.0), mix(vec3f(gl), color, u.grade_shape.x)) * u.grade_tint.rgb;
    color = 0.18 * pow(max(color, vec3f(0.0)) / 0.18, vec3f(u.grade_shape.y));
    if (u.lut_amounts.x > 0.0) {
        let lc = lut_coords(color);
        let looked = mix(textureSampleLevel(lut_a, linear_sampler, lc.a, 0.0).rgb, textureSampleLevel(lut_a, linear_sampler, lc.b, 0.0).rgb, lc.t);
        color = mix(color, looked, u.lut_amounts.x);
    }
    if (u.lut_amounts.y > 0.0) {
        let lc = lut_coords(color);
        let looked = mix(textureSampleLevel(lut_b, linear_sampler, lc.a, 0.0).rgb, textureSampleLevel(lut_b, linear_sampler, lc.b, 0.0).rgb, lc.t);
        color = mix(color, looked, u.lut_amounts.y);
    }

    if (u.vignette.x > 0.0) {
        color = mix(color, color * u.vignette_color.rgb, clamp(edge * u.vignette.x, 0.0, 1.0));
    }

    if (u.spot.x > 0.0) {
        let sl = dot(color, LUMA);
        let outside = mix(vec3f(sl), color, u.spot_look.y) * u.spot_look.x * u.spot_tint.rgb;
        let inside = color * mix(1.0, u.spot_look.w, u.spot.x);
        color = mix(inside, outside, clamp(spot_out, 0.0, 1.0));
    }

    // Sampled outside any branch; the field's texel centres are the cells'
    let shade_world = (u.inv_view * vec4f(view_ray(uv) * z, 1.0)).xyz;
    let shade_uv = (shade_world.xz - u.shade_box.xy) / max(vec2f(1.0), u.shade_box.zw);
    let field = textureSampleLevel(shade_map, linear_sampler, clamp(shade_uv, vec2f(0.0), vec2f(1.0)), 0.0);
    let in_field = step(0.0, shade_uv.x) * step(shade_uv.x, 1.0) * step(0.0, shade_uv.y) * step(shade_uv.y, 1.0)
        * step(shade_world.y, u.shade.y) * step(z, u.focus.w - 1.0);
    let shade_on = clamp(u.shade.x, 0.0, 1.0) * in_field;
    if (shade_on > 0.0) {
        color = mix(color, color * u.shade_tint.rgb * u.shade.z, field.r * shade_on);
        let fl = dot(color, LUMA);
        color = mix(color, mix(vec3f(fl), color, u.shade_tint.w) * u.shade.w, field.g * shade_on);
    }

    let grain = u.view_scale.zw;
    if (grain.x > 0.0) {
        // Per-pixel, per-frame noise, strongest in the midtones and gone in the highlights
        let n = fract(sin(dot(floor(frag) + grain.y * vec2f(17.31, 41.13), vec2f(12.9898, 78.233))) * 43758.5453);
        let l = dot(color, LUMA);
        color *= 1.0 + (n - 0.5) * grain.x * (1.0 - smoothstep(0.35, 1.4, l));
    }

    return vec4f(color, 1.0);
}
