// SHAG's pixel sprites (MIT): the lit cut-out with the edge plugin
// (SpriteMaterials.cutoutMaterial, SpriteEdgePlugin), its planar shadow
// (SpriteMaterials.shadowMaterial) and the soft glow (SpriteGlow).
//
// UVs are Babylon's: textures load with invertY, so v grows upwards from the
// image's bottom row. `sheet_uv` turns them into wgpu's, row 0 at the top.

struct Globals {
    view_proj: mat4x4f,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var sheet: texture_2d<f32>;
// TEXTURE_NEAREST_NEAREST_MIPLINEAR (usePixelSampling).
@group(1) @binding(1) var sheet_nearest: sampler;
// TEXTURE_TRILINEAR_SAMPLINGMODE (pixel-art anti-aliasing).
@group(1) @binding(2) var sheet_smooth: sampler;

fn sheet_uv(uv: vec2f) -> vec2f {
    return vec2f(uv.x, 1.0 - uv.y);
}

// One texel at level 0, through the sampler the sheet uses now.
fn tap(uv: vec2f, smooth_: bool) -> vec4f {
    let a = textureSampleLevel(sheet, sheet_nearest, sheet_uv(uv), 0.0);
    let b = textureSampleLevel(sheet, sheet_smooth, sheet_uv(uv), 0.0);
    return select(a, b, smooth_);
}

// The quad's corner, (0, 0) bottom left to (1, 1) top right.
fn corner_of(rect: vec4f, corner: vec2f) -> vec2f {
    return vec2f(mix(rect.x, rect.z, corner.x), mix(rect.y, rect.w, corner.y));
}

// --- sprite

struct SpriteIn {
    @location(0) corner: vec2f,
    @location(1) m0: vec4f,
    @location(2) m1: vec4f,
    @location(3) m2: vec4f,
    @location(4) m3: vec4f,
    // rgb: the light (emissiveColor, or the instance colour on white).
    @location(5) color: vec4f,
    // spriteEdgeParams: outline, texel u, texel v, anti-aliasing.
    @location(6) params: vec4f,
    // spriteRim (rgb).
    @location(7) rim: vec4f,
    // spriteRimDir (xy, in UV).
    @location(8) rim_dir: vec4f,
    @location(9) uv_rect: vec4f,
    @location(10) rect: vec4f,
};

struct SpriteOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) color: vec4f,
    @location(2) @interpolate(flat) params: vec4f,
    @location(3) @interpolate(flat) rim: vec4f,
    @location(4) @interpolate(flat) rim_dir: vec4f,
};

@vertex
fn vs_sprite(in: SpriteIn) -> SpriteOut {
    var out: SpriteOut;
    let world = mat4x4f(in.m0, in.m1, in.m2, in.m3);
    let local = corner_of(in.rect, in.corner);
    out.position = globals.view_proj * (world * vec4f(local, 0.0, 1.0));
    out.uv = corner_of(in.uv_rect, in.corner);
    out.color = in.color;
    out.params = in.params;
    out.rim = in.rim;
    out.rim_dir = in.rim_dir;
    return out;
}

// spPixelUV: sharp bilinear. The coordinate sits in the middle of its texel
// except within one screen pixel of a texel's border.
fn pixel_uv(uv: vec2f, params: vec4f) -> vec2f {
    let size = 1.0 / max(params.yz, vec2f(1e-9));
    let t = uv * size;
    let seam = floor(t + 0.5);
    let aa = (seam + clamp((t - seam) / max(fwidth(t), vec2f(1e-4)), vec2f(-0.5), vec2f(0.5))) / size;
    return select(uv, aa, params.w >= 0.5);
}

@fragment
fn fs_sprite(in: SpriteOut) -> @location(0) vec4f {
    let p = in.params;
    let smooth_ = p.w >= 0.5;
    let uv = pixel_uv(in.uv, p);
    let near = textureSample(sheet, sheet_nearest, sheet_uv(uv));
    let soft = textureSample(sheet, sheet_smooth, sheet_uv(uv));
    let base = select(near, soft, smooth_);
    // alphaCutOff 0.5.
    if base.a < 0.5 {
        discard;
    }
    // finalDiffuse = clamp(emissive, 0, 1) * baseColor (diffuse, ambient and
    // specular black, lighting off).
    var color = clamp(in.color.rgb, vec3f(0.0), vec3f(1.0)) * base.rgb;
    // CUSTOM_FRAGMENT_BEFORE_FOG: the outline and the rim light.
    let se_t = p.yz;
    if se_t.x > 0.0 && se_t.y > 0.0 {
        let se_uv = (floor(in.uv / se_t) + 0.5) * se_t;
        let se_a = tap(se_uv, smooth_);
        let se_min = min(
            min(tap(se_uv + vec2f(se_t.x, 0.0), smooth_).a, tap(se_uv - vec2f(se_t.x, 0.0), smooth_).a),
            min(tap(se_uv + vec2f(0.0, se_t.y), smooth_).a, tap(se_uv - vec2f(0.0, se_t.y), smooth_).a),
        );
        let se_edge = select(0.0, 1.0, se_min < 0.5);
        let se_d = in.rim_dir.xy;
        let se_rim_color = in.rim.rgb;
        let se_rim = select(0.0, 1.0, tap(se_uv + se_d, smooth_).a < 0.5)
            + select(0.0, 0.5, tap(se_uv + se_d * 2.0, smooth_).a < 0.5);
        let se_lit = select(0.0, min(1.0, se_rim), dot(se_rim_color, vec3f(1.0)) > 0.0);
        color *= 1.0 - p.x * se_edge * (1.0 - se_lit);
        color += se_rim_color * mix(se_a.rgb, vec3f(1.0), 0.35) * min(1.0, se_rim);
    }
    return vec4f(color, 1.0);
}

// --- shadow

struct ShadowIn {
    @location(0) corner: vec2f,
    // xyz: a corner in world space; c0.w the opacity, c1.w 1 for bilinear.
    @location(1) c0: vec4f,
    @location(2) c1: vec4f,
    @location(3) c2: vec4f,
    @location(4) c3: vec4f,
    @location(5) uv_rect: vec4f,
};

struct ShadowOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) alpha_smooth: vec2f,
};

@vertex
fn vs_shadow(in: ShadowIn) -> ShadowOut {
    var out: ShadowOut;
    let x = in.corner.x;
    let bottom = mix(in.c0.xyz, in.c1.xyz, x);
    let top = mix(in.c3.xyz, in.c2.xyz, x);
    out.position = globals.view_proj * vec4f(mix(bottom, top, in.corner.y), 1.0);
    out.uv = corner_of(in.uv_rect, in.corner);
    out.alpha_smooth = vec2f(in.c0.w, in.c1.w);
    return out;
}

@fragment
fn fs_shadow(in: ShadowOut) -> @location(0) vec4f {
    let near = textureSample(sheet, sheet_nearest, sheet_uv(in.uv));
    let soft = textureSample(sheet, sheet_smooth, sheet_uv(in.uv));
    let base = select(near, soft, in.alpha_smooth.y >= 0.5);
    if base.a < 0.5 {
        discard;
    }
    // Black, alpha = the texture's times the material's (or the instance's).
    return vec4f(0.0, 0.0, 0.0, base.a * in.alpha_smooth.x);
}

// --- glow

struct GlowIn {
    @location(0) corner: vec2f,
    @location(1) m0: vec4f,
    @location(2) m1: vec4f,
    @location(3) m2: vec4f,
    @location(4) m3: vec4f,
    // The quad: x0, y0, x1, y1 on the sprite's plane.
    @location(5) rect: vec4f,
    @location(6) uv_rect: vec4f,
    // x: depth behind the sprite, yz: one texel in UV, w: 1 for bilinear.
    @location(7) extra: vec4f,
    // The frame in UV: u0, v0, u1, v1.
    @location(8) frame: vec4f,
    @location(9) color: vec4f,
    // x: opacity now, y: size, z: blur, w: reach (texels).
    @location(10) glow: vec4f,
};

struct GlowOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) extra: vec4f,
    @location(2) @interpolate(flat) frame: vec4f,
    @location(3) @interpolate(flat) color: vec4f,
    @location(4) @interpolate(flat) glow: vec4f,
};

@vertex
fn vs_glow(in: GlowIn) -> GlowOut {
    var out: GlowOut;
    let world = mat4x4f(in.m0, in.m1, in.m2, in.m3);
    let local = corner_of(in.rect, in.corner);
    out.position = globals.view_proj * (world * vec4f(local, in.extra.x, 1.0));
    out.uv = corner_of(in.uv_rect, in.corner);
    out.extra = in.extra;
    out.frame = in.frame;
    out.color = in.color;
    out.glow = in.glow;
    return out;
}

fn solid(uv: vec2f, frame: vec4f, smooth_: bool) -> f32 {
    if uv.x < frame.x || uv.y < frame.y || uv.x > frame.z || uv.y > frame.w {
        return 0.0;
    }
    return step(0.5, tap(uv, smooth_).a);
}

// SPRITE_GLOW_MAX_REACH * 2 rings every half texel, 16 taps each: the first
// ring with an opaque tap gives the distance to the silhouette.
@fragment
fn fs_glow(in: GlowOut) -> @location(0) vec4f {
    let smooth_ = in.extra.w >= 0.5;
    let texel = in.extra.yz;
    let glow = in.glow;
    let reach = glow.w;
    var found = reach + 1.0;
    if solid(in.uv, in.frame, smooth_) > 0.0 {
        found = 0.0;
    } else {
        for (var ring = 1; ring <= 24; ring++) {
            let r = f32(ring) * 0.5;
            if r > reach {
                break;
            }
            var hit = 0.0;
            for (var k = 0; k < 16; k++) {
                let a = f32(k) * 0.39269908 + f32(ring) * 0.19634954;
                hit = max(hit, solid(in.uv + vec2f(cos(a), sin(a)) * r * texel, in.frame, smooth_));
            }
            if hit > 0.0 {
                found = r;
                break;
            }
        }
    }
    let soft = max(glow.z, 0.0) * 0.5 + 0.35;
    let a = glow.x * (1.0 - smoothstep(glow.y - soft, glow.y + soft, found));
    if a < 0.003 {
        discard;
    }
    return vec4f(in.color.rgb, a);
}
