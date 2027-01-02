// The camera's last touches on a lit scene: see scene_finish.rs.

struct Frame {
    // Reprojects this frame's clip position to the last frame's.
    reproject: mat4x4f,
    // xy: 1 / the projection's scale; zw: its depth terms (clip z = z * a + b).
    lens: vec4f,
    // xy: the jitter in clip space; z: frame number; w: weight of this frame.
    jitter: vec4f,
    // x: radius in metres; y: strength; z: directions; w: steps.
    occlusion: vec4f,
    // x: glow; y: sharpness; z: dither; w: unused.
    finish: vec4f,
    // x: exposure, or 0 to leave the light as it is; y: contrast; z: colour;
    // w: the share of the colour that is left in the dark.
    grade: vec4f,
    temporal_weights: array<vec4f, 3>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var other: texture_2d<f32>;
@group(0) @binding(4) var smooth_clamp: sampler;

const PI: f32 = 3.14159265;

struct Corner {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> Corner {
    let ndc = vec2f(f32((index << 1u) & 2u) * 2.0 - 1.0, f32(index & 2u) * 2.0 - 1.0);
    return Corner(vec4f(ndc, 0.0, 1.0), ndc * vec2f(0.5, -0.5) + 0.5);
}

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn linear_depth(d: f32) -> f32 {
    return frame.lens.w / (d - frame.lens.z);
}

// ---- Ambient occlusion (Jimenez et al., Practical Realtime Strategies for
// Accurate Indirect Occlusion), at half size from the depth alone. ----

fn reconstruct(at: vec2i, size: vec2i, z: f32) -> vec3f {
    let ndc = (vec2f(at) + 0.5) / vec2f(size) * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    return vec3f((ndc - frame.jitter.xy) * frame.lens.xy * z, z);
}

fn view_position(pixel: vec2i, size: vec2i) -> vec3f {
    let at = clamp(pixel, vec2i(0), size - 1);
    return reconstruct(at, size, linear_depth(textureLoad(depth, at, 0)));
}

// The shorter side at an outline, so that a normal never spans two surfaces.
fn nearer(a: vec3f, b: vec3f) -> vec3f {
    return select(b, a, abs(a.z) < abs(b.z));
}

// Every value of 0..16 once in each 4x4 block, which the blur then averages.
fn block_noise(p: vec2u) -> f32 {
    let x = p.x & 3u;
    let y = p.y & 3u;
    let a = x ^ y;
    return f32(((a & 1u) << 3u) | ((y & 1u) << 2u) | (a & 2u) | ((y & 2u) >> 1u)) / 16.0;
}

@fragment
fn occlusion_main(@builtin(position) screen: vec4f) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(depth));
    let pixel = vec2i(screen.xy) * 2;
    let d = textureLoad(depth, min(pixel, size - 1), 0);
    if d >= 1.0 {
        return vec4f(1.0, 65000.0, 0.0, 0.0);
    }
    let p = reconstruct(min(pixel, size - 1), size, linear_depth(d));
    let radius = frame.occlusion.x;
    let wide = min(radius / (frame.lens.y * p.z) * 0.5 * f32(size.y), 0.22 * f32(size.y));
    if wide < 1.5 {
        return vec4f(1.0, p.z, 0.0, 0.0);
    }
    let dx = nearer(view_position(pixel + vec2i(1, 0), size) - p, p - view_position(pixel - vec2i(1, 0), size));
    let dy = nearer(view_position(pixel - vec2i(0, 1), size) - p, p - view_position(pixel + vec2i(0, 1), size));
    let v = normalize(-p);
    var n = normalize(cross(dy, dx) + vec3f(0.0, 0.0, -1e-9));
    n = select(-n, n, dot(n, v) > 0.0);
    let noise = fract(block_noise(vec2u(screen.xy)) + frame.jitter.z * 0.61803399);
    let along = fract(block_noise(vec2u(screen.yx) + vec2u(1u, 2u)) + frame.jitter.z * 0.75487767);
    let slices = i32(frame.occlusion.z);
    let steps = i32(frame.occlusion.w);
    var open = 0.0;
    for (var slice = 0; slice < slices; slice++) {
        let angle = (f32(slice) + noise) * PI / f32(slices);
        let dir = vec2f(cos(angle), sin(angle));
        let flat_dir = vec3f(dir, 0.0);
        let ortho = flat_dir - dot(flat_dir, v) * v;
        let axis = normalize(cross(ortho, v));
        let in_slice = n - axis * dot(n, axis);
        let len = max(length(in_slice), 1e-5);
        let cos_n = clamp(dot(in_slice, v) / len, 0.0, 1.0);
        let lean = sign(dot(ortho, in_slice)) * acos(cos_n);
        let low = vec2f(cos(lean + 0.5 * PI), cos(lean - 0.5 * PI));
        var horizon = low;
        for (var i = 0; i < steps; i++) {
            let t = (f32(i) + along) / f32(steps);
            let reach = max(t * t * wide, 1.0 + f32(i));
            let offset = vec2i(round(dir * vec2f(1.0, -1.0) * reach));
            let a = view_position(pixel + offset, size) - p;
            let b = view_position(pixel - offset, size) - p;
            let far = vec2f(length(a), length(b));
            let cosines = vec2f(dot(a, v), dot(b, v)) / max(far, vec2f(1e-5));
            let fade = saturate(vec2f(1.0) - far * far / (radius * radius));
            horizon = max(horizon, mix(low, cosines, fade));
        }
        let h0 = -acos(clamp(horizon.y, -1.0, 1.0));
        let h1 = acos(clamp(horizon.x, -1.0, 1.0));
        let arc0 = cos_n + 2.0 * h0 * sin(lean) - cos(2.0 * h0 - lean);
        let arc1 = cos_n + 2.0 * h1 * sin(lean) - cos(2.0 * h1 - lean);
        open += len * 0.25 * (arc0 + arc1);
    }
    return vec4f(saturate(open / f32(slices)), p.z, 0.0, 0.0);
}

// Multiplied over the scene: the 4x4 noise block averaged on this surface.
@fragment
fn occlude_main(@builtin(position) screen: vec4f) -> @location(0) vec4f {
    let d = textureLoad(depth, vec2i(screen.xy), 0);
    if d >= 1.0 {
        return vec4f(1.0);
    }
    let z = linear_depth(d);
    if z >= 60.0 {
        return vec4f(1.0);
    }
    let size = vec2f(textureDimensions(other));
    let corner = vec2i(floor(screen.xy * 0.5 - 0.5)) - 1;
    var sum = 0.0;
    var weight = 1e-4;
    // Read two rows of the RG half-resolution target at once. Each gather
    // returns the lower pair then the upper pair in reverse. Keep the
    // original row-major sum and the clamp sampler's repeated edge pixels.
    for (var y = 0; y < 4; y += 2) {
        let left = vec2f(corner + vec2i(1, y + 1)) / size;
        let right = vec2f(corner + vec2i(3, y + 1)) / size;
        let a = textureGather(0, other, smooth_clamp, left);
        let b = textureGather(0, other, smooth_clamp, right);
        let da = textureGather(1, other, smooth_clamp, left);
        let db = textureGather(1, other, smooth_clamp, right);
        for (var row = 0; row < 2; row++) {
            let values = select(vec4f(a.wz, b.wz), vec4f(a.xy, b.xy), row == 1);
            let depths = select(vec4f(da.wz, db.wz), vec4f(da.xy, db.xy), row == 1);
            let w = max(vec4f(0.0), 1.0 - abs(depths - z) / (0.03 * z + 0.01)) + 1e-4;
            for (var x = 0; x < 4; x++) {
                sum += values[x] * w[x];
                weight += w[x];
            }
        }
    }
    let raw = mix(1.0, sum / weight, frame.occlusion.y * (1.0 - smoothstep(35.0, 60.0, z)));
    // Light that bounces back out of a corner, for a mid grey.
    let bounced = ((raw * 0.42 - 0.62) * raw + 1.2) * raw;
    return vec4f(vec3f(max(raw, bounced)), 1.0);
}

// ---- Temporal anti-aliasing: jittered frames averaged where they belong. ----

fn to_ycocg(c: vec3f) -> vec3f {
    return vec3f(
        dot(c, vec3f(0.25, 0.5, 0.25)),
        dot(c, vec3f(0.5, 0.0, -0.5)),
        dot(c, vec3f(-0.25, 0.5, -0.25)),
    );
}

fn from_ycocg(c: vec3f) -> vec3f {
    let t = c.x - c.z;
    return vec3f(t + c.y, c.x + c.z, t - c.y);
}

// Bright pixels count less, or one lamp's edge would flicker.
fn squeeze(c: vec3f) -> vec3f {
    let safe = clamp(c, vec3f(0.0), vec3f(60000.0));
    return safe / (1.0 + luma(safe));
}

fn unsqueeze(c: vec3f) -> vec3f {
    return c / max(1.0 - luma(c), 1.0 / 60000.0);
}

// Catmull-Rom in five bilinear taps, so that the history stays sharp.
fn history_at(uv: vec2f, size: vec2f) -> vec3f {
    let at = uv * size;
    let base = floor(at - 0.5) + 0.5;
    let f = at - base;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let p0 = (base - 1.0) / size;
    let p3 = (base + 2.0) / size;
    let p12 = (base + w2 / w12) / size;
    var sum = vec4f(0.0);
    sum += vec4f(textureSampleLevel(other, smooth_clamp, vec2f(p12.x, p0.y), 0.0).rgb, 1.0) * w12.x * w0.y;
    sum += vec4f(textureSampleLevel(other, smooth_clamp, vec2f(p0.x, p12.y), 0.0).rgb, 1.0) * w0.x * w12.y;
    sum += vec4f(textureSampleLevel(other, smooth_clamp, p12, 0.0).rgb, 1.0) * w12.x * w12.y;
    sum += vec4f(textureSampleLevel(other, smooth_clamp, vec2f(p3.x, p12.y), 0.0).rgb, 1.0) * w3.x * w12.y;
    sum += vec4f(textureSampleLevel(other, smooth_clamp, vec2f(p12.x, p3.y), 0.0).rgb, 1.0) * w12.x * w3.y;
    return max(sum.rgb / sum.a, vec3f(0.0));
}

@fragment
fn temporal_main(@builtin(position) screen: vec4f) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(source));
    let size = vec2f(dims);
    let pixel = vec2i(screen.xy);
    var near = 1.0;
    var near_at = vec2i(0);
    var sum = vec3f(0.0);
    var weight = 0.0;
    var mean = vec3f(0.0);
    var square = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = clamp(pixel + vec2i(x, y), vec2i(0), dims - 1);
            let d = textureLoad(depth, at, 0);
            if d < near {
                near = d;
                near_at = vec2i(x, y);
            }
            let c = to_ycocg(squeeze(textureLoad(source, at, 0).rgb));
            let w = frame.temporal_weights[y + 1][x + 1];
            sum += c * w;
            weight += w;
            mean += c;
            square += c * c;
        }
    }
    let now = sum / weight;
    mean /= 9.0;
    let spread = sqrt(max(square / 9.0 - mean * mean, vec3f(0.0)));
    let uv = screen.xy / size;
    let ndc = (screen.xy + vec2f(near_at)) / size * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0) - frame.jitter.xy;
    let before = frame.reproject * vec4f(ndc, near, 1.0);
    let was = uv + (before.xy / before.w - ndc) * vec2f(0.5, -0.5);
    var fresh = frame.jitter.w;
    if before.w <= 0.0 || any(was < vec2f(0.0)) || any(was > vec2f(1.0)) {
        fresh = 1.0;
    }
    if fresh >= 1.0 {
        return vec4f(unsqueeze(from_ycocg(now)), 1.0);
    }
    var old = to_ycocg(squeeze(history_at(was, size)));
    // What this neighbourhood could not show is another surface's colour.
    let extent = spread * 1.25 + 1e-4;
    let away = old - mean;
    let over = max(abs(away.x) / extent.x, max(abs(away.y) / extent.y, abs(away.z) / extent.z));
    if over > 1.0 {
        old = mean + away / over;
    }
    return vec4f(unsqueeze(max(from_ycocg(mix(old, now, fresh)), vec3f(0.0))), 1.0);
}

// ---- Glow: the lens scatters a little of every light (Jimenez 2014). ----

fn tap(uv: vec2f) -> vec3f {
    return min(textureSampleLevel(source, smooth_clamp, uv, 0.0).rgb, vec3f(200.0));
}

fn calm(c: vec3f) -> vec4f {
    return vec4f(c, 1.0) / (1.0 + luma(c));
}

fn shrink(uv: vec2f, steady: bool) -> vec3f {
    let texel = 1.0 / vec2f(textureDimensions(source));
    let a = tap(uv + texel * vec2f(-2.0, -2.0));
    let b = tap(uv + texel * vec2f(0.0, -2.0));
    let c = tap(uv + texel * vec2f(2.0, -2.0));
    let d = tap(uv + texel * vec2f(-2.0, 0.0));
    let e = tap(uv);
    let f = tap(uv + texel * vec2f(2.0, 0.0));
    let g = tap(uv + texel * vec2f(-2.0, 2.0));
    let h = tap(uv + texel * vec2f(0.0, 2.0));
    let i = tap(uv + texel * vec2f(2.0, 2.0));
    let j = tap(uv + texel * vec2f(-1.0, -1.0));
    let k = tap(uv + texel * vec2f(1.0, -1.0));
    let l = tap(uv + texel * vec2f(-1.0, 1.0));
    let m = tap(uv + texel * vec2f(1.0, 1.0));
    let inner = (j + k + l + m) * 0.25;
    let nw = (a + b + d + e) * 0.25;
    let ne = (b + c + e + f) * 0.25;
    let sw = (d + e + g + h) * 0.25;
    let se = (e + f + h + i) * 0.25;
    if steady {
        let s = calm(inner) * 0.5 + (calm(nw) + calm(ne) + calm(sw) + calm(se)) * 0.125;
        return s.rgb / s.a;
    }
    return inner * 0.5 + (nw + ne + sw + se) * 0.125;
}

@fragment
fn first_shrink_main(corner: Corner) -> @location(0) vec4f {
    return vec4f(shrink(corner.uv, true), 1.0);
}

@fragment
fn shrink_main(corner: Corner) -> @location(0) vec4f {
    return vec4f(shrink(corner.uv, false), 1.0);
}

fn tent(image: texture_2d<f32>, uv: vec2f) -> vec3f {
    let t = 1.0 / vec2f(textureDimensions(image));
    var c = textureSampleLevel(image, smooth_clamp, uv, 0.0).rgb * 4.0;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(-1.0, 0.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(1.0, 0.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(0.0, -1.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(0.0, 1.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(-1.0, -1.0), 0.0).rgb;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(1.0, -1.0), 0.0).rgb;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(-1.0, 1.0), 0.0).rgb;
    c += textureSampleLevel(image, smooth_clamp, uv + t * vec2f(1.0, 1.0), 0.0).rgb;
    return c / 16.0;
}

// Blended over the next larger size.
@fragment
fn grow_main(corner: Corner) -> @location(0) vec4f {
    return vec4f(tent(source, corner.uv), 0.6);
}

// AgX, a film-like curve on slightly mixed channels, so that bright colours
// pale instead of turning to another hue. After Troy Sobotka's AgX, with
// Benjamin Wrensch's fit of its curve (MIT).
fn film(light: vec3f) -> vec3f {
    let inset = mat3x3f(
        vec3f(0.842479062, 0.0423282422, 0.0423756549),
        vec3f(0.0784335999, 0.878468636, 0.0784336),
        vec3f(0.0792237451, 0.0791661274, 0.879142973),
    );
    let outset = mat3x3f(
        vec3f(1.19687900, -0.0528968517, -0.0529716355),
        vec3f(-0.0980208811, 1.15190312, -0.0980434501),
        vec3f(-0.0990297440, -0.0989611768, 1.15107367),
    );
    let stops = log2(max(inset * light * frame.grade.x, vec3f(1e-10)));
    let x = saturate((stops + 12.47393) / 16.499999);
    var v = ((((15.5 * x - 40.14) * x + 31.96) * x - 6.868) * x + 0.4298) * x * x + 0.1191 * x - 0.00232;
    v = pow(max(v, vec3f(0.0)), vec3f(frame.grade.y));
    let grey = luma(v);
    v = grey + (v - grey) * frame.grade.z * mix(frame.grade.w, 1.0, smoothstep(0.0, 0.35, grey));
    return pow(saturate(outset * v), vec3f(2.2));
}

fn finish_pixel(screen: vec4f) -> vec4f {
    let dims = vec2i(textureDimensions(source));
    let pixel = vec2i(screen.xy);
    var c = textureLoad(source, pixel, 0).rgb;
    if frame.finish.y > 0.0 {
        let n = squeeze(textureLoad(source, max(pixel - vec2i(0, 1), vec2i(0)), 0).rgb);
        let s = squeeze(textureLoad(source, min(pixel + vec2i(0, 1), dims - 1), 0).rgb);
        let w = squeeze(textureLoad(source, max(pixel - vec2i(1, 0), vec2i(0)), 0).rgb);
        let e = squeeze(textureLoad(source, min(pixel + vec2i(1, 0), dims - 1), 0).rgb);
        let m = squeeze(c);
        let sharp = m + (m * 4.0 - n - s - w - e) * 0.25 * frame.finish.y;
        // Never past the neighbours, so that outlines get no halo.
        let low = min(m, min(min(n, s), min(w, e)));
        let high = max(m, max(max(n, s), max(w, e)));
        c = unsqueeze(clamp(sharp, low, high));
    }
    if frame.finish.x > 0.0 {
        c = mix(c, tent(other, screen.xy / vec2f(dims)), frame.finish.x);
    }
    if frame.grade.x > 0.0 {
        c = film(c);
    }
    // About one step of an 8 bit picture, against bands in the night sky.
    let grain = fract(52.9829189 * fract(dot(screen.xy + 5.588238 * (frame.jitter.z % 64.0), vec2f(0.06711056, 0.00583715)))) - 0.5;
    c += grain * frame.finish.z * 2.2 / 255.0 * pow(max(c, vec3f(1e-5)), vec3f(0.5454));
    return vec4f(max(c, vec3f(0.0)), 1.0);
}

@fragment
fn finish_main(@builtin(position) screen: vec4f) -> @location(0) vec4f {
    return finish_pixel(screen);
}

@fragment
fn display_main(@builtin(position) screen: vec4f) -> @location(0) vec4f {
    // Keep the intermediate RGBA16F rounding before the default gamma encode.
    let c = quantizeToF16(finish_pixel(screen).rgb);
    return vec4f(saturate(pow(c, vec3f(1.0 / 2.2))), 1.0);
}
