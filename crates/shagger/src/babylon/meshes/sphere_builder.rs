// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.31.2, Copyright Babylon.js contributors, licensed
// under the Apache License 2.0 (see ../LICENSE):
// packages/dev/core/src/Meshes/Builders/sphereBuilder.ts
// (CreateSphereVertexData) and Maths/math.vector.ts (Matrix.RotationY,
// Matrix.RotationZ).
//
// Changes: the options SHAG's sky backdrop and window views pass
// (diameter, segments and the side); one diameter on every axis, arc and
// slice 1, no top and bottom dedup, front or back side
// (VertexData._ComputeSides, mesh.vertexData.ts), UVs with `useOpenGLOrientationForUV` false. `Math.sin` and
// `Math.cos` are V8's (`js_sin`, `js_cos`), so the vertices are Babylon's
// bit for bit; the arithmetic runs in f64 and is stored in f32 as
// Babylon's vertex buffers store it.

//! Babylon's `CreateSphere`.

use shagger_shared::js::{js_cos, js_sin};

use super::vertex_data::VertexData;
use crate::babylon::maths::math_vector::{Matrix, Vector3, from_values, transform_coordinates};

/// `Matrix.RotationY(angle)`.
#[must_use]
pub fn rotation_y(angle: f64) -> Matrix {
    let (s, c) = (js_sin(angle), js_cos(angle));
    from_values([c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0])
}

/// `Matrix.RotationZ(angle)`.
#[must_use]
pub fn rotation_z(angle: f64) -> Matrix {
    let (s, c) = (js_sin(angle), js_cos(angle));
    from_values([c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
}

/// The sphere's arrays as the JavaScript arrays Babylon builds the mesh
/// from hold them (f64): what `getVerticesData` gives back for a mesh that
/// was not made updatable.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SphereVertexData {
    pub positions: Vec<f64>,
    pub normals: Vec<f64>,
    pub uvs: Vec<f64>,
    pub indices: Vec<u32>,
}

impl SphereVertexData {
    /// The arrays in f32, as the vertex buffers store them.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_vertex_data(&self) -> VertexData {
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect();
        VertexData {
            positions: f32s(&self.positions),
            normals: f32s(&self.normals),
            uvs: f32s(&self.uvs),
            indices: self.indices.clone(),
        }
    }
}

/// `CreateSphereVertexData({ diameter, segments, sideOrientation })`, the
/// front side or (`back_side`, `Mesh.BACKSIDE`) the back: its triangles
/// turned and its normals pointing in. A diameter of 0 (or NaN) counts as 1
/// and 0 segments as 32 (Babylon's `||`).
#[must_use]
pub fn create_sphere_vertex_data(diameter: f64, segments: u32, back_side: bool) -> SphereVertexData {
    let segments = if segments == 0 { 32 } else { segments };
    let d = if diameter == 0.0 || diameter.is_nan() {
        1.0
    } else {
        diameter
    };
    let radius = Vector3::new(d / 2.0, d / 2.0, d / 2.0);
    let total_z = 2 + segments;
    let total_y = 2 * total_z;
    let mut out = SphereVertexData::default();
    for z_step in 0..=total_z {
        let normalized_z = f64::from(z_step) / f64::from(total_z);
        let angle_z = normalized_z * std::f64::consts::PI * 1.0;
        for y_step in 0..=total_y {
            let normalized_y = f64::from(y_step) / f64::from(total_y);
            let angle_y = normalized_y * std::f64::consts::PI * 2.0 * 1.0;
            let after_z = transform_coordinates(Vector3::new(0.0, 1.0, 0.0), &rotation_z(-angle_z));
            let complete = transform_coordinates(after_z, &rotation_y(angle_y));
            let vertex = Vector3::new(complete.x * radius.x, complete.y * radius.y, complete.z * radius.z);
            let normal = Vector3::new(complete.x / radius.x, complete.y / radius.y, complete.z / radius.z).normalize();
            out.positions.extend_from_slice(&[vertex.x, vertex.y, vertex.z]);
            out.normals.extend_from_slice(&[normal.x, normal.y, normal.z]);
            out.uvs.extend_from_slice(&[normalized_y, normalized_z]);
        }
        if z_step > 0 {
            let count = out.positions.len() / 3;
            let row = total_y as usize;
            let mut first = count - 2 * (row + 1);
            while first + row + 2 < count {
                #[allow(clippy::cast_possible_truncation)]
                let f = first as u32;
                let r = total_y;
                out.indices
                    .extend_from_slice(&[f, f + 1, f + r + 1, f + r + 1, f + 1, f + r + 2]);
                first += 1;
            }
        }
    }
    if back_side {
        for face in out.indices.as_chunks_mut::<3>().0.iter_mut() {
            face.swap(0, 2);
        }
        for n in &mut out.normals {
            *n = -*n;
        }
    }
    out
}

/// `CreateSphereVertexData({ diameter, segments })` in f32.
#[must_use]
pub fn create_sphere(diameter: f64, segments: u32) -> VertexData {
    create_sphere_vertex_data(diameter, segments, false).to_vertex_data()
}

/// `CreateSphereVertexData({ diameter, segments, sideOrientation:
/// Mesh.BACKSIDE })` in f32: the sphere seen from inside.
#[must_use]
pub fn create_sphere_back_side(diameter: f64, segments: u32) -> VertexData {
    create_sphere_vertex_data(diameter, segments, true).to_vertex_data()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sphere_has_its_rows_and_radius() {
        let s = create_sphere(10.0, 4);
        // (2 + 4 + 1) rows of (12 + 1) vertices
        assert_eq!(s.vertex_count(), 7 * 13);
        assert_eq!(&s.positions[0..3], &[0.0, 5.0, 0.0]);
        for p in s.positions.as_chunks::<3>().0 {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - 5.0).abs() < 1e-4);
        }
        assert_eq!(s.indices.len(), 6 * 12 * 6);
        let back = create_sphere_back_side(10.0, 4);
        assert_eq!(back.positions, s.positions);
        assert_eq!(&back.indices[0..3], &[s.indices[2], s.indices[1], s.indices[0]]);
        assert_eq!(back.normals[1], -s.normals[1]);
    }
}
