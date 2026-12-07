// SHAG src/engine/sprites/ModelSprite.ts: what runs over a model sprite's
// capture after it is drawn.
//
// fs_merge: the tolerance merge (MERGE_FRAGMENT_WGSL), one pass: each opaque
// pixel becomes the mean of itself and the neighbours within `tolerance`
// of its colour, snapped to `levels` on the last pass.
// fs_mip: one mipmap level from the one above, a box filter as
// generateMipmap makes it.

// A triangle over the whole target.
@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

struct Merge {
    // x: tolerance, y: levels (0 = off).
    settings: vec4f,
}

@group(0) @binding(0) var merge_source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> merge: Merge;

@fragment
fn fs_merge(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let tolerance = merge.settings.x;
    let levels = merge.settings.y;
    let p = vec2i(position.xy);
    let size = vec2i(textureDimensions(merge_source, 0));
    let c = textureLoad(merge_source, p, 0);
    var sum = c.rgb;
    var n = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let s = textureLoad(merge_source, clamp(p + vec2i(x, y), vec2i(0), size - vec2i(1)), 0);
            if (x != 0 || y != 0) && s.a >= 0.5 && distance(s.rgb, c.rgb) <= tolerance {
                sum += s.rgb;
                n += 1.0;
            }
        }
    }
    var m = sum / n;
    if levels > 0.0 {
        m = floor(m * levels + 0.5) / levels;
    }
    return select(vec4f(m, c.a), c, c.a < 0.5);
}

@group(0) @binding(2) var mip_source: texture_2d<f32>;

@fragment
fn fs_mip(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(mip_source, 0)) - vec2i(1);
    let p = vec2i(position.xy) * 2;
    return (textureLoad(mip_source, min(p, size), 0)
        + textureLoad(mip_source, min(p + vec2i(1, 0), size), 0)
        + textureLoad(mip_source, min(p + vec2i(0, 1), size), 0)
        + textureLoad(mip_source, min(p + vec2i(1, 1), size), 0)) * 0.25;
}
