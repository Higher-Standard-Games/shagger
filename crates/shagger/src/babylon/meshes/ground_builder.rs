// SPDX-License-Identifier: Apache-2.0
//
// Ported from Babylon.js 9.31.2, Copyright Babylon.js contributors, licensed
// under the Apache License 2.0 (see ../LICENSE):
// packages/dev/core/src/Meshes/Builders/groundBuilder.ts
// (CreateGroundVertexData).
//
// Changes: the arrays are stored in f32, as Babylon's vertex buffers store
// them; UVs follow `useOpenGLOrientationForUV` false.

//! Babylon's `CreateGround`: a flat grid on y 0, facing up.

use super::vertex_data::VertexData;

/// `CreateGroundVertexData({ width, height, subdivisionsX, subdivisionsY })`.
/// A width, height or subdivision count of 0 counts as 1 (Babylon's `||`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn create_ground(width: f64, height: f64, subdivisions_x: u32, subdivisions_y: u32) -> VertexData {
    let or_one = |v: f64| if v == 0.0 || v.is_nan() { 1.0 } else { v };
    let width = or_one(width);
    let height = or_one(height);
    let sx = subdivisions_x.max(1);
    let sy = subdivisions_y.max(1);
    let (fx, fy) = (f64::from(sx), f64::from(sy));
    let mut out = VertexData::default();
    for row in 0..=sy {
        for col in 0..=sx {
            let (r, c) = (f64::from(row), f64::from(col));
            out.positions.extend_from_slice(&[
                ((c * width) / fx - width / 2.0) as f32,
                0.0,
                (((fy - r) * height) / fy - height / 2.0) as f32,
            ]);
            out.normals.extend_from_slice(&[0.0, 1.0, 0.0]);
            out.uvs.extend_from_slice(&[(c / fx) as f32, (1.0 - r / fy) as f32]);
        }
    }
    for row in 0..sy {
        for col in 0..sx {
            out.indices.extend_from_slice(&[
                col + 1 + (row + 1) * (sx + 1),
                col + 1 + row * (sx + 1),
                col + row * (sx + 1),
                col + (row + 1) * (sx + 1),
                col + 1 + (row + 1) * (sx + 1),
                col + row * (sx + 1),
            ]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_quad_from_the_far_left_corner() {
        let g = create_ground(4.0, 2.0, 1, 1);
        assert_eq!(&g.positions[..3], &[-2.0, 0.0, 1.0]);
        assert_eq!(&g.uvs[..2], &[0.0, 1.0]);
        assert_eq!(g.indices, vec![3, 1, 0, 2, 3, 0]);
    }
}
