//! Model import from binary glTF 2.0 (GLB): the node hierarchy and skin become a `Skeleton`
//! with the authored inverse bind matrices, mesh primitives become `Mesh3d` geometry (plus
//! `VertexWeights` when skinned), materials keep their base colour and embedded PNG texture,
//! animations come through `gltf_clips`, and `extras` pass through as JSON. Written from the
//! Khronos glTF 2.0 specification; no loader code is copied or adapted.
//!
//! Scope and limits: one skin per file; TRIANGLES primitives; POSITION, NORMAL, TEXCOORD_0,
//! COLOR_0, JOINTS_0 and WEIGHTS_0 attributes; images embedded as PNG in the binary chunk
//! (decoded with `image`); the skinned mesh node's own transform is assumed to be the identity, as
//! DCC exporters produce; static primitives are baked into model space.
use crate::animation::rig::{AnimationClip, AnimationError, Joint, JointTransform, Skeleton, TransformMatrix};
use crate::animation::rig_glb::{index, parse_glb, read_accessor, read_animations};
use crate::immediate::resources::{Filter, ResourceError, Sampling, Texture, Wrap};
use crate::immediate::scene::{Mesh3d, VertexWeights};
use glam::{Mat4, Quat, Vec3};
use serde_json::Value;

pub struct Model {
    /// From the file's skin, joints ordered parents before children, names kept.
    pub skeleton: Option<Skeleton>,
    pub primitives: Vec<Primitive>,
    pub materials: Vec<ModelMaterial>,
    /// Decoded embedded images, indexed by `ModelMaterial::image`.
    pub images: Vec<Texture>,
    pub clips: Vec<(String, AnimationClip)>,
    /// The document's top-level `extras`, or `Value::Null`.
    pub extras: Value,
}
pub struct Primitive {
    /// The glTF mesh name.
    pub name: String,
    /// Model space for static primitives; bind space for skinned ones.
    pub mesh: Mesh3d,
    /// Present when the primitive's node has the skin; joints index `Model::skeleton`.
    pub weights: Option<Vec<VertexWeights>>,
    pub material: Option<usize>,
    /// The glTF mesh `extras`, or `Value::Null`.
    pub extras: Value,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ModelMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub image: Option<usize>,
    pub sampling: Sampling,
}

fn error(message: impl Into<String>) -> ResourceError {
    ResourceError(message.into())
}
fn lift(e: AnimationError) -> ResourceError {
    ResourceError(e.0)
}
fn floats<const N: usize>(value: &Value, default: [f32; N]) -> [f32; N] {
    let Some(array) = value.as_array() else {
        return default;
    };
    let mut out = default;
    for (slot, v) in out.iter_mut().zip(array) {
        if let Some(f) = v.as_f64() {
            *slot = f as f32;
        }
    }
    out
}
/// A node's local matrix from `matrix` or its TRS properties.
fn local_matrix(node: &Value) -> Mat4 {
    if let Some(m) = node["matrix"].as_array()
        && m.len() == 16
    {
        let cols: Vec<f32> = m.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
        return Mat4::from_cols_slice(&cols);
    }
    Mat4::from_scale_rotation_translation(
        Vec3::from_array(floats(&node["scale"], [1.0; 3])),
        Quat::from_array(floats(&node["rotation"], [0.0, 0.0, 0.0, 1.0])).normalize(),
        Vec3::from_array(floats(&node["translation"], [0.0; 3])),
    )
}
fn transform(matrix: Mat4) -> JointTransform {
    let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
    JointTransform {
        translation: translation.to_array(),
        rotation: rotation.normalize().to_array(),
        scale: scale.to_array(),
    }
}

pub(crate) fn decode_png(bytes: &[u8]) -> Result<Texture, ResourceError> {
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .map_err(|e| error(format!("PNG: {e}")))?
        .into_rgba8();
    let (width, height) = image.dimensions();
    Texture::rgba8(width, height, image.into_raw())
}

/// Reads a GLB model. See the module documentation for the supported subset.
pub fn read_model(bytes: &[u8]) -> Result<Model, ResourceError> {
    let (document, bin) = parse_glb(bytes).map_err(lift)?;
    let nodes = document["nodes"].as_array().cloned().unwrap_or_default();
    // Parents and depth-first order from the scene roots (every node reachable from a root).
    let mut parent = vec![None; nodes.len()];
    for (p, node) in nodes.iter().enumerate() {
        for child in node["children"].as_array().into_iter().flatten() {
            let c = child.as_u64().ok_or_else(|| error("Bad child index"))? as usize;
            if c >= nodes.len() || parent[c].is_some() {
                return Err(error("Invalid glTF node hierarchy"));
            }
            parent[c] = Some(p);
        }
    }
    let scene = index(&document, "scene").unwrap_or(0);
    let roots: Vec<usize> = document["scenes"][scene]["nodes"]
        .as_array()
        .map(|r| r.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect())
        .unwrap_or_else(|| (0..nodes.len()).filter(|n| parent[*n].is_none()).collect());
    let mut order = Vec::with_capacity(nodes.len());
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    while let Some(n) = stack.pop() {
        if n >= nodes.len() || order.contains(&n) {
            return Err(error("Invalid glTF scene graph"));
        }
        order.push(n);
        let children: Vec<usize> = nodes[n]["children"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_u64())
            .map(|v| v as usize)
            .collect();
        stack.extend(children.into_iter().rev());
    }
    let mut global = vec![Mat4::IDENTITY; nodes.len()];
    for &n in &order {
        let local = local_matrix(&nodes[n]);
        global[n] = parent[n].map_or(local, |p| global[p] * local);
    }
    // Skin: joints in traversal order, each parented to its nearest joint ancestor; a root joint
    // keeps its global rest transform so non-joint ancestors (an armature node) are honoured.
    let skins = document["skins"].as_array().cloned().unwrap_or_default();
    if skins.len() > 1 {
        return Err(error("Only one skin per model is supported"));
    }
    let mut joint_of_node: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut skin_slot_to_joint = Vec::new();
    let mut skeleton = None;
    if let Some(skin) = skins.first() {
        let slots: Vec<usize> = skin["joints"]
            .as_array()
            .ok_or_else(|| error("Skin without joints"))?
            .iter()
            .map(|v| v.as_u64().map(|v| v as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| error("Bad skin joint index"))?;
        if slots.iter().any(|s| *s >= nodes.len()) {
            return Err(error("Skin joint outside the node list"));
        }
        let mut joints = Vec::new();
        for &n in &order {
            if !slots.contains(&n) {
                continue;
            }
            let mut ancestor = parent[n];
            while let Some(a) = ancestor
                && joint_of_node[a].is_none()
            {
                ancestor = parent[a];
            }
            let rest = match ancestor {
                Some(a) => transform(global[a].inverse() * global[n]),
                None => transform(global[n]),
            };
            joint_of_node[n] = Some(joints.len());
            joints.push(Joint {
                name: nodes[n]["name"]
                    .as_str()
                    .map_or_else(|| format!("node_{n}"), str::to_owned),
                parent: ancestor.and_then(|a| joint_of_node[a]),
                rest,
            });
        }
        skin_slot_to_joint = slots
            .iter()
            .map(|n| joint_of_node[*n].expect("every skin joint was visited"))
            .collect();
        let built = match skin["inverseBindMatrices"].as_u64() {
            Some(accessor) => {
                let rows = read_accessor(&document, bin, accessor as usize).map_err(lift)?;
                if rows.len() != slots.len() || rows.iter().any(|r| r.len() != 16) {
                    return Err(error("Inverse bind matrices do not match the skin joints"));
                }
                let mut inverse_bind = vec![TransformMatrix::IDENTITY; joints.len()];
                for (slot, row) in rows.iter().enumerate() {
                    inverse_bind[skin_slot_to_joint[slot]] = TransformMatrix(Mat4::from_cols_slice(row));
                }
                Skeleton::with_inverse_bind(joints, inverse_bind)
            }
            None => Skeleton::new(joints),
        };
        skeleton = Some(built.map_err(lift)?);
    }
    // Images and materials.
    let mut images = Vec::new();
    for image in document["images"].as_array().into_iter().flatten() {
        let Some(view) = image["bufferView"].as_u64() else {
            return Err(error("Only images embedded in the GLB buffer are supported"));
        };
        if image["mimeType"].as_str() != Some("image/png") {
            return Err(error("Only PNG images are supported"));
        }
        let view = &document["bufferViews"][view as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
        let data = bin
            .get(start..start + len)
            .ok_or_else(|| error("Truncated image data"))?;
        images.push(decode_png(data)?);
    }
    let textures = document["textures"].as_array().cloned().unwrap_or_default();
    let samplers = document["samplers"].as_array().cloned().unwrap_or_default();
    let mut materials = Vec::new();
    for (m, material) in document["materials"].as_array().into_iter().flatten().enumerate() {
        let pbr = &material["pbrMetallicRoughness"];
        let mut image = None;
        let mut sampling = Sampling {
            wrap: Wrap::Repeat,
            filter: Filter::Linear,
        };
        if let Some(t) = pbr["baseColorTexture"]["index"].as_u64() {
            let texture = textures
                .get(t as usize)
                .ok_or_else(|| error("Material texture index out of range"))?;
            let source = index(texture, "source").map_err(lift)?;
            if source >= images.len() {
                return Err(error("Texture image index out of range"));
            }
            image = Some(source);
            if let Some(s) = texture["sampler"].as_u64()
                && let Some(sampler) = samplers.get(s as usize)
            {
                if sampler["wrapS"].as_u64() == Some(33071) {
                    sampling.wrap = Wrap::Clamp;
                }
                if sampler["magFilter"].as_u64() == Some(9728) {
                    sampling.filter = Filter::Nearest;
                }
            }
        }
        materials.push(ModelMaterial {
            name: material["name"]
                .as_str()
                .map_or_else(|| format!("material_{m}"), str::to_owned),
            base_color: floats(&pbr["baseColorFactor"], [1.0; 4]),
            image,
            sampling,
        });
    }
    // Primitives: baked into model space, or in bind space with remapped joints when skinned.
    let meshes = document["meshes"].as_array().cloned().unwrap_or_default();
    let mut primitives = Vec::new();
    for &n in &order {
        let Some(mesh_index) = nodes[n]["mesh"].as_u64() else {
            continue;
        };
        let mesh = meshes
            .get(mesh_index as usize)
            .ok_or_else(|| error("Node mesh index out of range"))?;
        let skinned = match nodes[n]["skin"].as_u64() {
            Some(0) if skeleton.is_some() => true,
            Some(_) => return Err(error("Node refers to a skin the model does not define")),
            None => false,
        };
        let name = mesh["name"]
            .as_str()
            .map_or_else(|| format!("mesh_{mesh_index}"), str::to_owned);
        for primitive in mesh["primitives"].as_array().into_iter().flatten() {
            if primitive["mode"].as_u64().is_some_and(|mode| mode != 4) {
                return Err(error("Only TRIANGLES primitives are supported"));
            }
            let attributes = &primitive["attributes"];
            let attribute = |key: &str| -> Result<Option<Vec<Vec<f32>>>, ResourceError> {
                attributes[key]
                    .as_u64()
                    .map(|a| read_accessor(&document, bin, a as usize).map_err(lift))
                    .transpose()
            };
            let positions = attribute("POSITION")?.ok_or_else(|| error("Primitive without POSITION"))?;
            let count = positions.len();
            let check = |rows: &Vec<Vec<f32>>, width: usize, what: &str| {
                if rows.len() != count || rows.iter().any(|r| r.len() < width) {
                    Err(error(format!("{what} does not match POSITION")))
                } else {
                    Ok(())
                }
            };
            check(&positions, 3, "POSITION")?;
            let indices: Vec<u32> = match primitive["indices"].as_u64() {
                Some(a) => read_accessor(&document, bin, a as usize)
                    .map_err(lift)?
                    .iter()
                    .map(|r| r[0] as u32)
                    .collect(),
                None => (0..count as u32).collect(),
            };
            let mut positions: Vec<[f32; 3]> = positions.iter().map(|r| [r[0], r[1], r[2]]).collect();
            let mut normals: Vec<[f32; 3]> = match attribute("NORMAL")? {
                Some(rows) => {
                    check(&rows, 3, "NORMAL")?;
                    rows.iter().map(|r| [r[0], r[1], r[2]]).collect()
                }
                None => smooth_normals(&positions, &indices),
            };
            let uvs: Vec<[f32; 2]> = match attribute("TEXCOORD_0")? {
                Some(rows) => {
                    check(&rows, 2, "TEXCOORD_0")?;
                    rows.iter().map(|r| [r[0], r[1]]).collect()
                }
                None => vec![[0.0; 2]; count],
            };
            let colors: Vec<[f32; 4]> = match attribute("COLOR_0")? {
                Some(rows) => {
                    check(&rows, 3, "COLOR_0")?;
                    rows.iter()
                        .map(|r| [r[0], r[1], r[2], r.get(3).copied().unwrap_or(1.0)])
                        .collect()
                }
                None => Vec::new(),
            };
            let weights = if skinned {
                let joints = attribute("JOINTS_0")?.ok_or_else(|| error("Skinned primitive without JOINTS_0"))?;
                let weights = attribute("WEIGHTS_0")?.ok_or_else(|| error("Skinned primitive without WEIGHTS_0"))?;
                check(&joints, 4, "JOINTS_0")?;
                check(&weights, 4, "WEIGHTS_0")?;
                let mut out = Vec::with_capacity(count);
                for (j, w) in joints.iter().zip(&weights) {
                    let mut slots = [0usize; 4];
                    for (slot, value) in slots.iter_mut().zip(j) {
                        let skin_slot = *value as usize;
                        *slot = *skin_slot_to_joint
                            .get(skin_slot)
                            .ok_or_else(|| error("JOINTS_0 outside the skin"))?;
                    }
                    let mut values = [w[0], w[1], w[2], w[3]];
                    let sum: f32 = values.iter().sum();
                    if sum <= 1e-6 {
                        // An unweighted vertex follows the root joint rather than vanishing.
                        values = [1.0, 0.0, 0.0, 0.0];
                        slots = [0; 4];
                    } else {
                        for v in &mut values {
                            *v /= sum;
                        }
                    }
                    out.push(VertexWeights {
                        joints: slots,
                        weights: values,
                    });
                }
                Some(out)
            } else {
                // Static geometry is baked into model space.
                let matrix = global[n];
                let normal_matrix = matrix.inverse().transpose();
                for p in &mut positions {
                    *p = matrix.transform_point3(Vec3::from_array(*p)).to_array();
                }
                for v in &mut normals {
                    *v = normal_matrix
                        .transform_vector3(Vec3::from_array(*v))
                        .normalize_or_zero()
                        .to_array();
                }
                None
            };
            primitives.push(Primitive {
                name: name.clone(),
                mesh: Mesh3d::from_parts(&positions, &normals, &uvs, &colors, &indices)?,
                weights,
                material: primitive["material"].as_u64().map(|m| m as usize),
                extras: mesh["extras"].clone(),
            });
        }
    }
    let clips = match &skeleton {
        Some(s) => read_animations(&document, bin, s).map_err(lift)?,
        None => Vec::new(),
    };
    Ok(Model {
        skeleton,
        primitives,
        materials,
        images,
        clips,
        extras: document["extras"].clone(),
    })
}

/// Area-weighted vertex normals for primitives that ship without any.
fn smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut sums = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks(3) {
        if tri.len() < 3 || tri.iter().any(|i| *i as usize >= positions.len()) {
            continue;
        }
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from_array(positions[tri[k] as usize]));
        let n = (b - a).cross(c - a);
        for i in tri {
            sums[*i as usize] += n;
        }
    }
    sums.into_iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Y).to_array())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::rig::Playback;
    use crate::animation::rig_glb::pack_glb;
    use crate::immediate::scene::SkinnedMesh3d;
    use serde_json::json;

    /// Appends `bytes` as a buffer view and returns its index.
    fn view(views: &mut Vec<Value>, bin: &mut Vec<u8>, bytes: &[u8]) -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
        bin.extend_from_slice(bytes);
        views.len() - 1
    }
    #[allow(clippy::too_many_arguments)]
    fn accessor(
        views: &mut Vec<Value>,
        accessors: &mut Vec<Value>,
        bin: &mut Vec<u8>,
        bytes: &[u8],
        component: u64,
        kind: &str,
        count: usize,
        normalized: bool,
    ) -> usize {
        let v = view(views, bin, bytes);
        let mut a = json!({"bufferView": v, "componentType": component, "count": count, "type": kind});
        if normalized {
            a["normalized"] = json!(true);
        }
        accessors.push(a);
        accessors.len() - 1
    }
    fn f32s(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn png_2x2() -> Vec<u8> {
        let rgb = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let mut out = std::io::Cursor::new(Vec::new());
        image::write_buffer_with_format(
            &mut out,
            &rgb,
            2,
            2,
            image::ExtendedColorType::Rgb8,
            image::ImageFormat::Png,
        )
        .unwrap();
        out.into_inner()
    }

    /// A hand-built model: an armature node above two joints (listed child-first in the skin),
    /// a skinned quad with normalized u8 colours, a textured material, a static triangle under
    /// a scaled node without normals or indices, one animation and extras.
    fn model() -> Vec<u8> {
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut bin = Vec::new();
        let base_global = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
        let tip_global = Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0));
        let ibm: Vec<f32> = [tip_global, base_global]
            .iter()
            .flat_map(|m| m.inverse().to_cols_array())
            .collect();
        let ibm = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&ibm),
            5126,
            "MAT4",
            2,
            false,
        );
        let positions = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]),
            5126,
            "VEC3",
            4,
            false,
        );
        let normals = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&[0.0, 0.0, 1.0].repeat(4)),
            5126,
            "VEC3",
            4,
            false,
        );
        let uvs = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]),
            5126,
            "VEC2",
            4,
            false,
        );
        let colors = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 51],
            5121,
            "VEC4",
            4,
            true,
        );
        // Skin slots: 0 = tip node, 1 = base node. Bottom vertices follow base, top ones tip.
        let joints = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &[1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
            5121,
            "VEC4",
            4,
            false,
        );
        let weights = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&[
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]),
            5126,
            "VEC4",
            4,
            false,
        );
        let indices = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &[0, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0],
            5123,
            "SCALAR",
            6,
            false,
        );
        let triangle = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
            5126,
            "VEC3",
            3,
            false,
        );
        let times = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&[0.0, 1.0]),
            5126,
            "SCALAR",
            2,
            false,
        );
        let q = Quat::from_rotation_z(0.5).to_array();
        let rotations = accessor(
            &mut views,
            &mut accessors,
            &mut bin,
            &f32s(&[0.0, 0.0, 0.0, 1.0, q[0], q[1], q[2], q[3]]),
            5126,
            "VEC4",
            2,
            false,
        );
        let image = view(&mut views, &mut bin, &png_2x2());
        let document = json!({
            "asset": {"version": "2.0"},
            "extras": {"note": "hand-built"},
            "scene": 0,
            "scenes": [{"nodes": [0, 4]}],
            "nodes": [
                {"name": "Armature", "translation": [0.0, 1.0, 0.0], "children": [1, 3]},
                {"name": "base", "children": [2]},
                {"name": "tip", "translation": [0.0, 1.0, 0.0]},
                {"name": "Body", "mesh": 0, "skin": 0},
                {"name": "Crate", "mesh": 1, "translation": [2.0, 0.0, 0.0], "scale": [2.0, 2.0, 2.0]},
            ],
            "skins": [{"joints": [2, 1], "inverseBindMatrices": ibm}],
            "meshes": [
                {"name": "body", "extras": {"plate": [0.1, 0.2, 0.3, 0.4]}, "primitives": [{
                    "attributes": {"POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uvs, "COLOR_0": colors, "JOINTS_0": joints, "WEIGHTS_0": weights},
                    "indices": indices, "material": 0
                }]},
                {"name": "crate", "primitives": [{"attributes": {"POSITION": triangle}}]},
            ],
            "materials": [{"name": "kit", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 1.0, 1.0, 1.0], "baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0, "sampler": 0}],
            "samplers": [{"wrapS": 10497, "wrapT": 10497, "magFilter": 9728}],
            "images": [{"mimeType": "image/png", "bufferView": image}],
            "animations": [{"name": "sway", "samplers": [{"input": times, "output": rotations, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}], "extras": {"duration": 1.5}}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": views,
            "accessors": accessors,
        });
        pack_glb(&document, bin).unwrap()
    }

    #[test]
    fn a_hand_built_model_imports_skeleton_skinned_and_static_geometry_materials_and_clips() {
        let model = read_model(&model()).unwrap();
        let skeleton = model.skeleton.as_ref().unwrap();
        let names: Vec<&str> = skeleton.joints().iter().map(|j| j.name.as_str()).collect();
        assert_eq!(names, ["base", "tip"], "parents first regardless of skin order");
        assert_eq!(skeleton.joints()[1].parent, Some(0));
        assert_eq!(
            skeleton.joints()[0].rest.translation,
            [0.0, 1.0, 0.0],
            "armature offset kept"
        );
        // Authored inverse bind matrices put the rest pose at the identity palette.
        let palette = skeleton.skin_palette(&skeleton.rest_pose()).unwrap();
        for m in palette.matrices() {
            let cols = m.to_cols_array();
            for (i, v) in cols.iter().enumerate() {
                let expected = if i % 5 == 0 { 1.0 } else { 0.0 };
                assert!((v - expected).abs() < 1e-5, "palette {cols:?}");
            }
        }
        assert_eq!(model.primitives.len(), 2);
        let body = &model.primitives[0];
        assert_eq!(body.name, "body");
        assert_eq!(body.mesh.vertex_count(), 4);
        assert_eq!(body.mesh.triangle_count(), 2);
        assert_eq!(body.material, Some(0));
        assert_eq!(body.extras["plate"][2], json!(0.3));
        let weights = body.weights.as_ref().unwrap();
        assert_eq!(weights[0].joints[0], 0, "bottom follows base");
        assert_eq!(weights[2].joints[0], 1, "top follows tip");
        assert_eq!(weights[2].joints[1], 0);
        assert_eq!(
            weights[3].weights,
            [1.0, 0.0, 0.0, 0.0],
            "unweighted vertex follows the root"
        );
        assert_eq!(weights[3].joints, [0; 4]);
        assert!(
            (body.mesh.vertices[3].color[3] - 0.2).abs() < 0.001,
            "u8 colour normalized"
        );
        assert_eq!(body.mesh.vertices[1].uv, [1.0, 0.0]);
        let skin = SkinnedMesh3d::new(body.mesh.clone(), weights.clone(), skeleton).unwrap();
        let (name, clip) = &model.clips[0];
        assert_eq!(name, "sway");
        assert_eq!(clip.duration(), 1.5);
        let pose = clip.sample(skeleton, 1.0, Playback::Clamp).unwrap();
        let bent = skin.deform(&skeleton.skin_palette(&pose).unwrap()).unwrap();
        // Vertex 2 sits below the tip joint, so a +z rotation swings it toward +x, half-weighted.
        assert!(
            (bent.vertices[2].position[0] - 1.18).abs() < 0.01,
            "top vertex swung by the tip joint: {:?}",
            bent.vertices[2].position
        );
        assert!((bent.vertices[0].position[0]).abs() < 1e-5, "bottom vertex stays");
        let crate_mesh = &model.primitives[1];
        assert!(crate_mesh.weights.is_none());
        assert_eq!(crate_mesh.mesh.triangle_count(), 1, "unindexed triangle");
        assert_eq!(
            crate_mesh.mesh.vertices[1].position,
            [4.0, 0.0, 0.0],
            "baked scale and offset"
        );
        assert!(
            (crate_mesh.mesh.vertices[1].normal[1] - 1.0).abs() < 1e-5,
            "generated normal"
        );
        assert_eq!(
            model.materials,
            [ModelMaterial {
                name: "kit".into(),
                base_color: [0.5, 1.0, 1.0, 1.0],
                image: Some(0),
                sampling: Sampling {
                    wrap: Wrap::Repeat,
                    filter: Filter::Nearest
                },
            }]
        );
        assert_eq!(model.images[0].width(), 2);
        assert_eq!(model.images[0].texel(0, 0), [255, 0, 0, 255]);
        assert_eq!(model.images[0].texel(1, 1), [255, 255, 0, 255]);
        assert_eq!(model.extras["note"], json!("hand-built"));
    }

    /// `tools/blender/make_column.py` exported this file from Blender 5.2.1: a real DCC GLB
    /// with an armature node above the joints, child-first skin order, authored inverse bind
    /// matrices, a packed PNG texture, custom properties as extras and a sampled action.
    #[test]
    fn a_blender_exported_column_imports_with_its_skin_texture_extras_and_clip() {
        const COLUMN: &[u8] = include_bytes!("../../tests/assets/immediate/blender_column.glb");
        let model = read_model(COLUMN).unwrap();
        let skeleton = model.skeleton.as_ref().unwrap();
        let names: Vec<&str> = skeleton.joints().iter().map(|j| j.name.as_str()).collect();
        assert_eq!(names, ["base", "tip"]);
        assert!(
            (skeleton.joints()[1].rest.translation[1] - 1.0).abs() < 1e-5,
            "tip sits one metre up the base bone, Y-up after export"
        );
        // Blender's inverse bind matrices agree with its rest pose: the rest palette is identity.
        let palette = skeleton.skin_palette(&skeleton.rest_pose()).unwrap();
        for m in palette.matrices() {
            for (i, v) in m.to_cols_array().iter().enumerate() {
                let expected = if i % 5 == 0 { 1.0 } else { 0.0 };
                assert!((v - expected).abs() < 1e-4, "rest palette {:?}", m.to_cols_array());
            }
        }
        assert_eq!(model.primitives.len(), 1);
        let body = &model.primitives[0];
        assert_eq!(body.mesh.vertex_count(), 1552);
        assert_eq!(
            body.extras["plate"][3],
            json!(0.4),
            "custom property travelled as extras"
        );
        let weights = body.weights.as_ref().unwrap();
        assert!(
            weights
                .iter()
                .all(|w| (w.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3)
        );
        let skin = SkinnedMesh3d::new(body.mesh.clone(), weights.clone(), skeleton).unwrap();
        let material = &model.materials[body.material.unwrap()];
        assert_eq!(material.name, "ColumnKit");
        assert_eq!(material.image, Some(0));
        assert_eq!(
            material.sampling,
            Sampling {
                wrap: Wrap::Repeat,
                filter: Filter::Linear
            }
        );
        let image = &model.images[0];
        assert_eq!((image.width(), image.height()), (64, 64));
        let near = |t: [u8; 4], c: [u8; 3]| t[..3].iter().zip(c).all(|(a, b)| a.abs_diff(b) <= 8);
        let texels: Vec<[u8; 4]> = (0..64)
            .flat_map(|y| (0..64).map(move |x| (x, y)))
            .map(|(x, y)| image.texel(x, y))
            .collect();
        assert!(
            texels.iter().any(|t| near(*t, [250, 240, 120])),
            "stripe colour decoded"
        );
        assert!(texels.iter().any(|t| near(*t, [61, 140, 209])), "check colour decoded");
        let (name, clip) = &model.clips[0];
        assert_eq!(name, "sway");
        assert_eq!(clip.duration(), 1.0, "action property became the duration");
        let pose = clip.sample(skeleton, 0.5, Playback::Clamp).unwrap();
        let bent = skin.deform(&skeleton.skin_palette(&pose).unwrap()).unwrap();
        let reach = bent.vertices.iter().map(|v| v.position[2].abs()).fold(0.0, f32::max);
        assert!(reach > 0.5, "the tip bone sways the top ring sideways: {reach}");
    }

    #[test]
    fn unsupported_or_broken_models_are_rejected() {
        assert!(read_model(b"nope").is_err());
        let bytes = model();
        let (mut document, bin) = parse_glb(&bytes).unwrap();
        let bin = bin.to_vec();
        document["images"][0]["mimeType"] = json!("image/jpeg");
        assert!(read_model(&pack_glb(&document, bin.clone()).unwrap()).is_err());
        let (mut document, _) = parse_glb(&bytes).unwrap();
        document["nodes"][3]["skin"] = json!(1);
        assert!(read_model(&pack_glb(&document, bin.clone()).unwrap()).is_err());
        let (mut document, _) = parse_glb(&bytes).unwrap();
        document["accessors"][1]["sparse"] = json!({"count": 1});
        assert!(read_model(&pack_glb(&document, bin.clone()).unwrap()).is_err());
        let (mut document, _) = parse_glb(&bytes).unwrap();
        document["meshes"][0]["primitives"][0]["mode"] = json!(1);
        assert!(read_model(&pack_glb(&document, bin).unwrap()).is_err());
    }
}
