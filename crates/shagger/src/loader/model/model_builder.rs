//! Models built in code from flat-coloured faces, for the renderer that
//! draws loaded ones ([`crate::rendering::model_renderer`]).
//!
//! No SHAG source: SHAG builds such meshes with Babylon's `MeshBuilder` (see
//! [`crate::babylon::meshes::mesh_builder`] for its shapes).
//! Adapted from SHAGR's `Mesh3d` (Higher Standard Games, MIT). Instead of a
//! vertex colour, which [`ModelPrimitive`] does not carry, each colour (with
//! its image, if any) becomes a material and its faces one primitive, so the
//! model renderer draws it unchanged. Faces wind counter-clockwise from the
//! front, as glTF's do, and their normals are flat.

use std::collections::BTreeMap;

use glam::{Mat4, Vec3};

use super::gltf_model::{AlphaMode, GltfModel, ModelImage, ModelMaterial, ModelPrimitive, Skeleton};

/// Faces sharing a colour and an image.
#[derive(Debug, Clone, Default)]
struct Batch {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

/// A colour (as bits, so it can key a map) and an image index.
type BatchKey = ([u32; 4], Option<usize>);

/// A model under construction.
#[derive(Debug, Clone, Default)]
pub struct ModelBuilder {
    batches: BTreeMap<BatchKey, Batch>,
    images: Vec<ModelImage>,
    order: Vec<BatchKey>,
}

impl ModelBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an image (PNG, JPEG or WebP bytes) for textured faces.
    pub fn image(&mut self, image: ModelImage) -> usize {
        self.images.push(image);
        self.images.len() - 1
    }

    fn batch(&mut self, color: [f32; 4], image: Option<usize>) -> &mut Batch {
        let key = (color.map(f32::to_bits), image);
        if !self.batches.contains_key(&key) {
            self.order.push(key);
        }
        self.batches.entry(key).or_default()
    }

    /// A triangle of one colour.
    pub fn triangle(&mut self, points: [[f32; 3]; 3], color: [f32; 4]) {
        self.face(&points, &[[0.0, 0.0]; 3], &[[0, 1, 2]], color, None);
    }

    /// A quad of one colour, `points` in order around it.
    pub fn quad(&mut self, points: [[f32; 3]; 4], color: [f32; 4]) {
        self.face(&points, &[[0.0, 0.0]; 4], &[[0, 1, 2], [0, 2, 3]], color, None);
    }

    /// A quad showing `image` (from [`ModelBuilder::image`]) tinted by
    /// `color`, with a texture coordinate per corner.
    pub fn quad_uv(&mut self, points: [[f32; 3]; 4], uvs: [[f32; 2]; 4], color: [f32; 4], image: usize) {
        self.face(&points, &uvs, &[[0, 1, 2], [0, 2, 3]], color, Some(image));
    }

    /// An axis-aligned box of one colour.
    pub fn cuboid(&mut self, center: [f32; 3], size: [f32; 3], color: [f32; 4]) {
        let c = Vec3::from(center);
        let h = Vec3::from(size) * 0.5;
        let p = |x: f32, y: f32, z: f32| (c + h * Vec3::new(x, y, z)).to_array();
        // Each face counter-clockwise seen from outside.
        self.quad([p(-1., -1., 1.), p(1., -1., 1.), p(1., 1., 1.), p(-1., 1., 1.)], color);
        self.quad(
            [p(1., -1., -1.), p(-1., -1., -1.), p(-1., 1., -1.), p(1., 1., -1.)],
            color,
        );
        self.quad([p(1., -1., 1.), p(1., -1., -1.), p(1., 1., -1.), p(1., 1., 1.)], color);
        self.quad(
            [p(-1., -1., -1.), p(-1., -1., 1.), p(-1., 1., 1.), p(-1., 1., -1.)],
            color,
        );
        self.quad([p(-1., 1., 1.), p(1., 1., 1.), p(1., 1., -1.), p(-1., 1., -1.)], color);
        self.quad(
            [p(-1., -1., -1.), p(1., -1., -1.), p(1., -1., 1.), p(-1., -1., 1.)],
            color,
        );
    }

    /// Adds every face of `other`, moved by `transform`. Its images come
    /// along after this builder's own.
    pub fn append(&mut self, other: &Self, transform: Mat4) {
        let offset = self.images.len();
        self.images.extend(other.images.iter().cloned());
        let normal_matrix = transform.inverse().transpose();
        let flips = transform.determinant() < 0.0;
        for key in &other.order {
            let source = &other.batches[key];
            let image = key.1.map(|i| i + offset);
            let color = key.0.map(f32::from_bits);
            let batch = self.batch(color, image);
            let base = u32::try_from(batch.positions.len()).unwrap_or(u32::MAX);
            batch.positions.extend(
                source
                    .positions
                    .iter()
                    .map(|&p| transform.transform_point3(p.into()).to_array()),
            );
            batch.normals.extend(
                source
                    .normals
                    .iter()
                    .map(|&n| normal_matrix.transform_vector3(n.into()).normalize_or_zero().to_array()),
            );
            batch.uvs.extend_from_slice(&source.uvs);
            for tri in source.indices.as_chunks::<3>().0 {
                // A mirroring transform turns the winding round.
                let (a, b, c) = if flips {
                    (tri[0], tri[2], tri[1])
                } else {
                    (tri[0], tri[1], tri[2])
                };
                batch.indices.extend([base + a, base + b, base + c]);
            }
        }
    }

    fn face(
        &mut self,
        points: &[[f32; 3]],
        uvs: &[[f32; 2]],
        triangles: &[[u32; 3]],
        color: [f32; 4],
        image: Option<usize>,
    ) {
        let v = |i: usize| Vec3::from(points[i]);
        let normal = (v(1) - v(0)).cross(v(2) - v(0)).normalize_or_zero().to_array();
        let batch = self.batch(color, image);
        let base = u32::try_from(batch.positions.len()).unwrap_or(u32::MAX);
        batch.positions.extend_from_slice(points);
        batch.normals.extend(std::iter::repeat_n(normal, points.len()));
        batch.uvs.extend_from_slice(uvs);
        for t in triangles {
            batch.indices.extend(t.map(|i| base + i));
        }
    }

    /// Triangles so far.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.batches.values().map(|b| b.indices.len() / 3).sum()
    }

    /// The model: a matte material and a primitive per colour and image,
    /// in the order each was first used. A colour with alpha below 1
    /// blends.
    #[must_use]
    pub fn build(&self, name: &str) -> GltfModel {
        let mut materials = Vec::new();
        let mut primitives = Vec::new();
        for (i, key) in self.order.iter().enumerate() {
            let batch = &self.batches[key];
            let color = key.0.map(f32::from_bits);
            materials.push(ModelMaterial {
                name: format!("{name}_material{i}"),
                base_color: color,
                base_color_image: key.1,
                metallic: 0.0,
                roughness: 1.0,
                metallic_roughness_image: None,
                normal_image: None,
                occlusion_image: None,
                occlusion_strength: 1.0,
                emissive: [0.0; 3],
                emissive_image: None,
                alpha_mode: if color[3] < 1.0 {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                alpha_cutoff: 0.5,
                double_sided: false,
            });
            let (min, max) = batch.positions.iter().fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(lo, hi), &p| (lo.min(p.into()), hi.max(p.into())),
            );
            primitives.push(ModelPrimitive {
                name: format!("{name}_primitive{i}"),
                node: 0,
                node_scale: Vec3::ONE,
                node_matrix: Mat4::IDENTITY,
                positions: batch.positions.clone(),
                normals: batch.normals.clone(),
                uvs: batch.uvs.clone(),
                indices: batch.indices.clone(),
                material: Some(i),
                bounds_center: if batch.positions.is_empty() {
                    Vec3::ZERO
                } else {
                    (min + max) * 0.5
                },
                creation_order: i,
                skin: None,
            });
        }
        GltfModel {
            primitives,
            materials,
            images: self.images.clone(),
            attachment_points: BTreeMap::new(),
            skeleton: Skeleton::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const GLASS: [f32; 4] = [0.5, 0.8, 1.0, 0.4];

    #[test]
    fn each_colour_is_a_material_and_a_primitive() {
        let mut b = ModelBuilder::new();
        b.cuboid([0.0; 3], [2.0, 2.0, 2.0], RED);
        b.quad([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], GLASS);
        b.triangle([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], RED);
        assert_eq!(b.triangle_count(), 12 + 2 + 1);
        let model = b.build("test");
        assert_eq!(model.primitives.len(), 2);
        assert_eq!(model.materials[0].base_color, RED);
        assert_eq!(model.materials[0].alpha_mode, AlphaMode::Opaque);
        assert_eq!(model.materials[1].alpha_mode, AlphaMode::Blend);
        assert_eq!(model.primitives[0].indices.len(), 13 * 3);
        assert_eq!(model.primitives[0].positions.len(), model.primitives[0].normals.len());
        assert_eq!(model.primitives[0].positions.len(), model.primitives[0].uvs.len());
    }

    #[test]
    fn a_cuboid_faces_outward() {
        let mut b = ModelBuilder::new();
        b.cuboid([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], RED);
        let p = &b.build("box").primitives[0];
        for tri in p.indices.as_chunks::<3>().0 {
            let v = |i: u32| Vec3::from(p.positions[i as usize]);
            let (a, bb, c) = (v(tri[0]), v(tri[1]), v(tri[2]));
            let centre = (a + bb + c) / 3.0 - Vec3::new(1.0, 2.0, 3.0);
            let normal = (bb - a).cross(c - a);
            assert!(normal.dot(centre) > 0.0, "a face winds inward");
            assert!(Vec3::from(p.normals[tri[0] as usize]).dot(centre) > 0.0);
        }
        assert_eq!(p.bounds_center, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn append_moves_faces_and_a_mirror_keeps_them_outward() {
        let mut part = ModelBuilder::new();
        part.cuboid([0.0; 3], [1.0; 3], RED);
        let mut whole = ModelBuilder::new();
        whole.append(&part, Mat4::from_translation(Vec3::X * 10.0));
        whole.append(&part, Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)));
        let p = &whole.build("pair").primitives[0];
        assert_eq!(p.indices.len(), 2 * 36);
        let mirrored = p.indices.len() / 2;
        for tri in p.indices[mirrored..].as_chunks::<3>().0 {
            let v = |i: u32| Vec3::from(p.positions[i as usize]);
            let (a, b, c) = (v(tri[0]), v(tri[1]), v(tri[2]));
            assert!((b - a).cross(c - a).dot((a + b + c) / 3.0) > 0.0);
        }
        assert!(p.positions[..24].iter().all(|v| v[0] > 9.0));
    }

    #[test]
    fn the_model_renderer_draws_each_colour_where_it_was_built() {
        use crate::rendering::gpu::Gpu;
        use crate::rendering::model_renderer::{ModelDraw, ModelMaterialMode, ModelRenderer};
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};

        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut b = ModelBuilder::new();
        b.quad([[-1., -1., 0.5], [0., -1., 0.5], [0., 1., 0.5], [-1., 1., 0.5]], RED);
        b.quad(
            [[0., -1., 0.5], [1., -1., 0.5], [1., 1., 0.5], [0., 1., 0.5]],
            [0.0, 0.0, 1.0, 1.0],
        );
        let model = b.build("halves");
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        // Unlit, so the picture is the base colours themselves.
        let handle = renderer.upload(&gpu, &model, |_| ModelMaterialMode::AddedLight);
        let draws: Vec<ModelDraw> = (0..model.primitives.len())
            .map(|i| {
                let mut d = ModelDraw::new(handle, i, Mat4::IDENTITY);
                d.cull = false;
                d
            })
            .collect();
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::new(0.0, 0.0, -2.0), &draws, &[]);
        let rgba = render_to_rgba(&gpu, 32, 32, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
            renderer.draw_blended(pass);
        });
        let at = |x: usize, y: usize| &rgba[(y * 32 + x) * 4..(y * 32 + x) * 4 + 3];
        let (left, right) = (at(8, 16), at(24, 16));
        assert!(left[0] > 200 && left[2] < 40, "left half {left:?}");
        assert!(right[2] > 200 && right[0] < 40, "right half {right:?}");
    }
}
