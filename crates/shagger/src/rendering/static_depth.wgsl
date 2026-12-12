@group(0) @binding(0) var<uniform> vp: mat4x4f;
@vertex fn vs(@location(0) p: vec3f) -> @builtin(position) vec4f {
    return vp * vec4f(p, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    return vec4f(0.0);
}
