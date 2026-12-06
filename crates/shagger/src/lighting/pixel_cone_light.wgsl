// Port of SHAG src/engine/lighting/PixelConeLight.ts's CONE_LIGHT_GLSL: a
// hand-held cone light drawn as pixel art in a full-screen pass. Appended to
// a pass's shader (the diorama's), which must provide what the GLSL asks
// for: `scene_depth(uv)`, `u.view_scale.xy`, `u.inv_view`, `u.focus.w` (the
// far clamp), `u.texel.xy` (texelSize) and the `u.cone_*` uniforms.
// `gl_FragCoord.xy` arrives as `frag` (origin bottom left, as GL's).
//
// coneLamp: xyz head (world), w strength (0 = off).
// coneDir: xyz direction, w cos(outer). coneShape: x range, y cos(inner), z bands, w texel (world units).
// coneLook: x gain, y lift, z bright, w shadow. coneSpill: x radius, y strength, z thickness, w flare (px).
// coneExtra: x debug view (1 light level, 2 facing, 3 shadow; 0 = off), y clearance round the lamp (world units).

fn cone_world_at(uv: vec2f, z: f32) -> vec3f {
    let ray = vec3f((uv.x * 2.0 - 1.0) * u.view_scale.x, (uv.y * 2.0 - 1.0) * u.view_scale.y, 1.0);
    return (u.inv_view * vec4f(ray * z, 1.0)).xyz;
}

// Screen position (xy) and camera-space depth (z) of a world point
fn cone_project(p: vec3f) -> vec3f {
    let c = u.cone_view * vec4f(p, 1.0);
    let d = max(c.z, 0.001);
    return vec3f(c.xy / (d * u.view_scale.xy) * 0.5 + 0.5, c.z);
}

fn cone_bayer2(a_in: vec2f) -> f32 {
    let a = floor(a_in);
    return fract(a.x * 0.5 + a.y * a.y * 0.75);
}

fn cone_bayer4(a: vec2f) -> f32 {
    return cone_bayer2(0.5 * a) * 0.25 + cone_bayer2(a);
}

fn cone_lit(color: vec3f, z: f32, uv: vec2f, frag: vec2f) -> vec3f {
    if (u.cone_lamp.w <= 0.0 || z >= u.focus.w) {
        return color;
    }
    let world = cone_world_at(uv, z);

    // Facing from the nearer of the two neighbours each way, so an edge does not bend the normal
    let tx = vec2f(u.texel.x, 0.0);
    let ty = vec2f(0.0, u.texel.y);
    let xa = cone_world_at(uv + tx, scene_depth(uv + tx)) - world;
    let xb = world - cone_world_at(uv - tx, scene_depth(uv - tx));
    let ya = cone_world_at(uv + ty, scene_depth(uv + ty)) - world;
    let yb = world - cone_world_at(uv - ty, scene_depth(uv - ty));
    let dx = select(xb, xa, dot(xa, xa) < dot(xb, xb));
    let dy = select(yb, ya, dot(ya, ya) < dot(yb, yb));
    var n = normalize(cross(dy, dx));
    let eye = (u.inv_view * vec4f(0.0, 0.0, 0.0, 1.0)).xyz;
    if (dot(n, eye - world) < 0.0) {
        n = -n;
    }

    // Snap to the surface's texel grid: the two axes across the surface, not the one along its normal
    let an = abs(n);
    let up = an.y >= an.x && an.y >= an.z;
    let across = select(select(vec3f(1.0, 1.0, 0.0), vec3f(0.0, 1.0, 1.0), an.x >= an.z), vec3f(1.0, 0.0, 1.0), up);
    let px = max(u.cone_shape.w, 0.001);
    let snapped = select(world, mix(world, (floor(world / px) + 0.5) * px, across), u.cone_shape.w > 0.0);
    var cell = select(select(snapped.xy, snapped.zy, an.x >= an.z), snapped.xz, up);
    cell = select(floor(frag), floor(cell / px), u.cone_shape.w > 0.0);

    let to_lamp = u.cone_lamp.xyz - snapped;
    let dist = length(to_lamp);
    let l = to_lamp / max(dist, 0.001);
    let cd = dot(-l, normalize(u.cone_dir.xyz));
    let cone = smoothstep(u.cone_dir.w, u.cone_shape.y, cd);
    var fall = clamp(1.0 - dist / max(u.cone_shape.x, 1.0), 0.0, 1.0);
    fall = fall * (2.0 - fall);
    // Facing, kept broad: a lamp at chest height meets the street at a grazing angle, and plain
    // Lambert would leave the floor at a third of the walls. Turned away still goes dark.
    let nl = dot(n, l);
    let facing = select(clamp(0.65 + 2.0 * nl, 0.0, 1.0), 0.65 + 0.35 * nl, nl > 0.0);
    let spill = (1.0 - smoothstep(0.0, max(u.cone_spill.x, 1.0), dist)) * u.cone_spill.y;
    var light = (cone * fall + spill) * facing;

    // Shadow: march from the texel towards the lamp through the depth map (fixed count, no break)
    var blocked = 0.0;
    if (u.cone_look.w > 0.0 && light > 0.0) {
        let start = snapped + n * 1.5;
        let steps = 12;
        // Stop short of the head: the holder's own figure stands there and must not shade the beam
        let reach = clamp(1.0 - u.cone_extra.y / max(dist, 1.0), 0.0, 1.0);
        for (var i = 1; i <= steps; i++) {
            let t = f32(i) / f32(steps) * reach;
            let q = cone_project(mix(start, u.cone_lamp.xyz, t));
            let quv = clamp(q.xy, vec2f(0.0), vec2f(1.0));
            let zs = scene_depth(quv);
            let on_screen = step(0.0, q.x) * step(q.x, 1.0) * step(0.0, q.y) * step(q.y, 1.0);
            let front = q.z - zs;
            blocked = max(blocked, on_screen * step(2.0, front) * step(front, u.cone_spill.z));
        }
    }
    light *= 1.0 - blocked * clamp(u.cone_look.w, 0.0, 1.0);
    light *= u.cone_lamp.w;

    // Bands with an ordered dither on the texel grid
    let bands = u.cone_shape.z;
    light = sqrt(clamp(light, 0.0, 1.0));
    var level = light;
    if (bands > 0.5) {
        let b = cone_bayer4(cell);
        level = clamp(floor(light * bands + b) / bands, 0.0, 1.0);
    }
    let tint = mix(u.cone_edge.rgb, u.cone_core.rgb, smoothstep(0.2, 0.9, level));
    let luma = dot(color, vec3f(0.2126, 0.7152, 0.0722));
    let dark = mix(0.12, 1.0, 1.0 - smoothstep(u.cone_look.z * 0.3, u.cone_look.z, luma));
    // What it hits, brightened: the pixel's own colour scaled up (its texture and paint show), held
    // under a ceiling so a lit window does not blow out, and a floor so black still shows the beam
    var lit = color + (min(color * u.cone_look.x, vec3f(1.2)) + u.cone_look.y) * tint * level * dark;

    // The lamp's head: a small hard-edged glow where the lamp is in view
    if (u.cone_spill.w > 0.0) {
        let h = cone_project(u.cone_lamp.xyz);
        let d = (uv - h.xy) / u.texel.xy;
        let r = length(floor(d / 2.0) * 2.0);
        let seen = step(h.z - 6.0, scene_depth(clamp(h.xy, vec2f(0.0), vec2f(1.0))));
        let glow = (1.0 - smoothstep(u.cone_spill.w * 0.4, u.cone_spill.w, r)) * seen * u.cone_lamp.w;
        lit += u.cone_core.rgb * glow * 1.5;
    }
    if (u.cone_extra.x > 0.5) {
        if (u.cone_extra.x < 1.5) {
            return vec3f(level, light, cone * fall);
        }
        if (u.cone_extra.x < 2.5) {
            return n * 0.5 + 0.5;
        }
        return vec3f(blocked, cone * fall, 0.0);
    }
    return lit;
}
