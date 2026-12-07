// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.31.2, Copyright Babylon.js contributors, licensed
// under the Apache License 2.0 (see ../LICENSE):
// packages/dev/core/src/Meshes/Builders/cylinderBuilder.ts
// (CreateCylinderVertexData).
//
// Changes: the options SHAG's effects pass (diameters, tessellation and
// the cap), one subdivision, no rings, arc or enclose, default face UVs,
// front side. `Math.cos` and `Math.sin` are V8's (`js_cos`, `js_sin`), so
// the vertices are Babylon's bit for bit. The arrays are kept in f64, as
// the JavaScript arrays Babylon builds a mesh from hold them, so that
// Mesh.bakeTransformIntoVertices (packages/dev/core/src/Meshes/mesh.ts,
// translation-free normals only) can work on them as Babylon does before
// they go to f32.

//! Babylon's `CreateCylinder` with its `cap` option (`mesh_builder`'s
//! cylinder is always capped).

use shagger_shared::js::{js_cos, js_sin};

use super::super::maths::math_vector::{Matrix, Vector3, transform_coordinates, transform_normal};
use super::vertex_data::VertexData;

/// `Mesh.NO_CAP`, `CAP_START`, `CAP_END`, `CAP_ALL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CylinderCap {
    None,
    Start,
    End,
    All,
}

fn push3(out: &mut Vec<f64>, v: Vector3) {
    out.extend_from_slice(&[v.x, v.y, v.z]);
}

/// A cylinder's arrays as Babylon's builder makes them, in f64.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CylinderVertexData {
    pub positions: Vec<f64>,
    pub normals: Vec<f64>,
    pub uvs: Vec<f64>,
    pub indices: Vec<u32>,
}

impl CylinderVertexData {
    /// The arrays in f32, as a mesh's vertex buffers hold them.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_vertex_data(&self) -> VertexData {
        let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect();
        VertexData {
            positions: f(&self.positions),
            normals: f(&self.normals),
            uvs: f(&self.uvs),
            indices: self.indices.clone(),
        }
    }

    /// `Mesh.bakeTransformIntoVertices(transform)`: positions through the
    /// matrix, normals through it as directions and normalized, the faces
    /// flipped when it mirrors.
    #[must_use]
    pub fn bake(mut self, transform: &Matrix) -> Self {
        let at = |v: &[f64], i: usize| Vector3::new(v[i], v[i + 1], v[i + 2]);
        for i in (0..self.positions.len()).step_by(3) {
            let p = transform_coordinates(at(&self.positions, i), transform);
            self.positions[i..i + 3].copy_from_slice(&[p.x, p.y, p.z]);
        }
        for i in (0..self.normals.len()).step_by(3) {
            let n = transform_normal(at(&self.normals, i), transform).normalize();
            self.normals[i..i + 3].copy_from_slice(&[n.x, n.y, n.z]);
        }
        let m = transform.map(f64::from);
        let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
            + m[2] * (m[4] * m[9] - m[5] * m[8]);
        if det < 0.0 {
            for face in self.indices.chunks_mut(3) {
                face.swap(0, 2);
            }
        }
        self
    }
}

/// `CreateCylinderVertexData({ height, diameterTop, diameterBottom,
/// tessellation, cap })`, in f32. A tessellation of 0 is Babylon's
/// default, 24.
#[must_use]
pub fn create_cylinder(
    height: f64,
    diameter_top: f64,
    diameter_bottom: f64,
    tessellation: u32,
    cap: CylinderCap,
) -> VertexData {
    create_cylinder_vertex_data(height, diameter_top, diameter_bottom, tessellation, cap).to_vertex_data()
}

/// [`create_cylinder`]'s arrays in f64, as Babylon's builder leaves them.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
pub fn create_cylinder_vertex_data(
    height: f64,
    diameter_top: f64,
    diameter_bottom: f64,
    tessellation: u32,
    cap: CylinderCap,
) -> CylinderVertexData {
    let top = if diameter_top == 0.0 { 0.00001 } else { diameter_top };
    let bottom = if diameter_bottom == 0.0 {
        0.00001
    } else {
        diameter_bottom
    };
    let tessellation = if tessellation == 0 { 24 } else { tessellation };
    let t = f64::from(tessellation);
    let angle_step = std::f64::consts::PI * 2.0 / t;
    let tan = (bottom - top) / 2.0 / height;
    let mut out = CylinderVertexData::default();
    for i in 0..=1u32 {
        let h = f64::from(i);
        let radius = (h * (top - bottom) + bottom) / 2.0;
        for j in 0..=tessellation {
            let angle = f64::from(j) * angle_step;
            let vertex = Vector3::new(
                js_cos(-angle) * radius,
                -height / 2.0 + h * height,
                js_sin(-angle) * radius,
            );
            let normal = Vector3::new(
                vertex.x,
                (vertex.x * vertex.x + vertex.z * vertex.z).sqrt() * tan,
                vertex.z,
            )
            .normalize();
            push3(&mut out.positions, vertex);
            push3(&mut out.normals, normal);
            out.uvs.extend_from_slice(&[f64::from(j) / t, h]);
        }
    }
    let e = tessellation;
    for j in 0..tessellation {
        let i0 = j;
        let i1 = (e + 1) + j;
        let i2 = j + 1;
        let i3 = (e + 1) + j + 1;
        out.indices.extend_from_slice(&[i0, i1, i2, i3, i2, i1]);
    }
    let mut cap_at = |is_top: bool| {
        let radius = if is_top { top / 2.0 } else { bottom / 2.0 };
        let base = (out.positions.len() / 3) as u32;
        let offset = if is_top { height / 2.0 } else { -height / 2.0 };
        let ny = if is_top { 1.0 } else { -1.0 };
        push3(&mut out.positions, Vector3::new(0.0, offset, 0.0));
        out.normals.extend_from_slice(&[0.0, ny, 0.0]);
        out.uvs.extend_from_slice(&[0.5, 0.5]);
        for i in 0..=tessellation {
            let angle = (std::f64::consts::PI * 2.0 * f64::from(i)) / t;
            let (cos, sin) = (js_cos(-angle), js_sin(-angle));
            push3(&mut out.positions, Vector3::new(cos * radius, offset, sin * radius));
            out.normals.extend_from_slice(&[0.0, ny, 0.0]);
            out.uvs.extend_from_slice(&[cos * 0.5 + 0.5, sin * 0.5 + 0.5]);
        }
        for i in 0..tessellation {
            if is_top {
                out.indices.extend_from_slice(&[base, base + i + 2, base + i + 1]);
            } else {
                out.indices.extend_from_slice(&[base, base + i + 1, base + i + 2]);
            }
        }
    };
    if matches!(cap, CylinderCap::Start | CylinderCap::All) {
        cap_at(false);
    }
    if matches!(cap, CylinderCap::End | CylinderCap::All) {
        cap_at(true);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_open_tube_has_no_caps() {
        let c = create_cylinder(10.0, 2.0, 4.0, 8, CylinderCap::None);
        assert_eq!((c.vertex_count(), c.indices.len()), (18, 48));
        let all = create_cylinder(10.0, 2.0, 4.0, 8, CylinderCap::All);
        assert_eq!(all.vertex_count(), 18 + 20);
        assert_eq!(&c.positions[..3], &[2.0, -5.0, 0.0]);
    }
}
