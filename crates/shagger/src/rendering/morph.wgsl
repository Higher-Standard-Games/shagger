// One work item per vertex. The packed layout matches ModelVertex:
// position xyz, normal xyz, UV xy, lightmap UV xy.
@group(0) @binding(0) var<storage, read> base_vertices: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<f32>;
// vertex count, active count, then pairs (target index, weight bits).
@group(0) @binding(2) var<storage, read> params: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_vertices: array<f32>;

@compute @workgroup_size(64)
fn deform(@builtin(global_invocation_id) id: vec3u) {
    let vertex = id.x;
    let count = params[0];
    if vertex >= count {
        return;
    }
    let base = vertex * 10u;
    var position = vec3f(base_vertices[base], base_vertices[base + 1u], base_vertices[base + 2u]);
    var normal = vec3f(base_vertices[base + 3u], base_vertices[base + 4u], base_vertices[base + 5u]);
    for (var i = 0u; i < params[1]; i += 1u) {
        let target_index = params[2u + i * 2u];
        let weight = bitcast<f32>(params[3u + i * 2u]);
        let delta = (target_index * count + vertex) * 6u;
        position += vec3f(deltas[delta], deltas[delta + 1u], deltas[delta + 2u]) * weight;
        normal += vec3f(deltas[delta + 3u], deltas[delta + 4u], deltas[delta + 5u]) * weight;
    }
    let length2 = dot(normal, normal);
    if length2 > 0.0 {
        normal *= inverseSqrt(length2);
    }
    output_vertices[base] = position.x;
    output_vertices[base + 1u] = position.y;
    output_vertices[base + 2u] = position.z;
    output_vertices[base + 3u] = normal.x;
    output_vertices[base + 4u] = normal.y;
    output_vertices[base + 5u] = normal.z;
    for (var i = 6u; i < 10u; i += 1u) {
        output_vertices[base + i] = base_vertices[base + i];
    }
}
