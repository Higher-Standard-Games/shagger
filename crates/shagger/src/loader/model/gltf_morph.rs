//! Opt-in glTF morph targets and weight animation. Immutable asset data is
//! separate from instance weights; the CPU reference deforms before skinning.
use std::collections::BTreeMap;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use serde::Deserialize;

use super::glb::{Glb, GlbError};
use super::gltf_model::{ExtendedSkinStreams, GltfModel};

fn error(message: &str) -> GlbError {
    GlbError(message.into())
}

#[derive(Deserialize, Default)]
struct MorphNode {
    weights: Option<Vec<f32>>,
}

#[derive(Deserialize, Default)]
struct MorphPrimitiveDoc {
    #[serde(default)]
    targets: Vec<BTreeMap<String, usize>>,
}

#[derive(Deserialize, Default)]
struct MorphMesh {
    #[serde(default)]
    primitives: Vec<MorphPrimitiveDoc>,
    weights: Option<Vec<f32>>,
    // Extras are arbitrary JSON, including non-object values.
    extras: Option<serde_json::Value>,
}

#[derive(Deserialize, Default)]
struct MorphDocument {
    #[serde(default)]
    nodes: Vec<MorphNode>,
    #[serde(default)]
    meshes: Vec<MorphMesh>,
}

/// Deltas, not absolute vertex attributes. Missing streams contribute zero.
#[derive(Clone, Debug)]
pub struct MorphTarget {
    pub positions: Option<Vec<[f32; 3]>>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub tangents: Option<Vec<[f32; 3]>>,
}

/// Targets in glTF order. Defaults are the node override, mesh weights, or zeros.
#[derive(Clone, Debug)]
pub struct PrimitiveMorphs {
    pub targets: Arc<[MorphTarget]>,
    pub names: Vec<String>,
    pub default_weights: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightInterpolation {
    Step,
    Linear,
    CubicSpline,
}

/// A glTF animation channel targeting a node's morph weights.
#[derive(Clone, Debug)]
pub struct WeightChannel {
    pub node: usize,
    pub interpolation: WeightInterpolation,
    times: Vec<f32>,
    values: Vec<f32>,
    target_count: usize,
}

impl WeightChannel {
    /// Sample seconds, clamped to the first/last key. No clamping of weights.
    pub fn sample(&self, time: f32) -> Vec<f32> {
        let n = self.target_count;
        let stride = if self.interpolation == WeightInterpolation::CubicSpline {
            n * 3
        } else {
            n
        };
        let offset = if self.interpolation == WeightInterpolation::CubicSpline {
            n
        } else {
            0
        };
        let value = |key: usize| &self.values[key * stride + offset..key * stride + offset + n];
        let right = self.times.partition_point(|&t| t <= time);
        if right == 0 {
            return value(0).to_vec();
        }
        if right == self.times.len() || self.interpolation == WeightInterpolation::Step {
            return value(right - 1).to_vec();
        }
        let left = right - 1;
        let dt = self.times[right] - self.times[left];
        let t = (time - self.times[left]) / dt;
        if self.interpolation == WeightInterpolation::Linear {
            return value(left)
                .iter()
                .zip(value(right))
                .map(|(&a, &b)| a + (b - a) * t)
                .collect();
        }
        let t2 = t * t;
        let t3 = t2 * t;
        (0..n)
            .map(|i| {
                let a = value(left)[i];
                let b = value(right)[i];
                let out = self.values[left * stride + 2 * n + i] * dt;
                let incoming = self.values[right * stride + i] * dt;
                (2.0 * t3 - 3.0 * t2 + 1.0) * a
                    + (t3 - 2.0 * t2 + t) * out
                    + (-2.0 * t3 + 3.0 * t2) * b
                    + (t3 - t2) * incoming
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct MorphClip {
    pub name: String,
    pub channels: Vec<WeightChannel>,
}

/// A model with the opt-in skin and morph sidecars in primitive order.
#[derive(Clone, Debug)]
pub struct MorphModel {
    pub model: GltfModel,
    pub secondary_skin: ExtendedSkinStreams,
    pub morphs: Vec<Option<PrimitiveMorphs>>,
    pub clips: Vec<MorphClip>,
}

#[derive(Clone, Debug)]
pub struct DeformedVertices {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
}

fn checked_floats(glb: &Glb, index: usize, kind: &str, count: usize) -> Result<Vec<f32>, GlbError> {
    let accessor = glb
        .document
        .accessors
        .get(index)
        .ok_or_else(|| error("morph accessor out of range"))?;
    if accessor.kind != kind || accessor.component_type != 5126 || accessor.normalized || accessor.count != count {
        return Err(error("invalid morph accessor type or count"));
    }
    let width = if kind == "VEC3" { 3 } else { 1 };
    if count.checked_mul(width).is_none_or(|n| n > (1 << 24)) {
        return Err(error("morph accessor too large"));
    }
    if accessor.sparse.is_some() {
        return Err(error("sparse morph accessors are not supported"));
    }
    if let Some(view_index) = accessor.buffer_view {
        let view = glb
            .document
            .buffer_views
            .get(view_index)
            .ok_or_else(|| error("missing morph buffer view"))?;
        let stride = view.byte_stride.unwrap_or(width * 4);
        let end = count
            .saturating_sub(1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(accessor.byte_offset))
            .and_then(|n| n.checked_add(width * 4));
        if stride < width * 4 || (count > 0 && end.is_none_or(|n| n > view.byte_length)) {
            return Err(error("morph accessor past its view"));
        }
        glb.view_bytes(view_index)?;
    }
    let (_, values) = glb.read_floats(index)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite morph accessor values"));
    }
    Ok(values)
}

fn stream(
    glb: &Glb,
    target: &BTreeMap<String, usize>,
    semantic: &str,
    count: usize,
) -> Result<Option<Vec<[f32; 3]>>, GlbError> {
    target
        .get(semantic)
        .map(|&index| checked_floats(glb, index, "VEC3", count).map(|v| v.as_chunks::<3>().0.to_vec()))
        .transpose()
}

fn defaults(weights: Option<&Vec<f32>>, count: usize) -> Result<Vec<f32>, GlbError> {
    match weights {
        Some(w) if w.len() == count && w.iter().all(|v| v.is_finite()) => Ok(w.clone()),
        Some(_) => Err(error("morph weight count or value invalid")),
        None => Ok(vec![0.0; count]),
    }
}

impl MorphModel {
    pub fn from_glb(bytes: &[u8]) -> Result<Self, GlbError> {
        let (glb, json) = Glb::parse_with_json(bytes)?;
        let doc: MorphDocument = serde_json::from_slice(json).map_err(|e| GlbError(format!("morph JSON: {e}")))?;
        let (model, secondary_skin) = GltfModel::from_parsed_glb_rigged_extended(&glb)?;
        let mut mesh_counts = Vec::new();
        let mut mesh_names = Vec::new();
        for mesh in &doc.meshes {
            let count = mesh.primitives.first().map_or(0, |p| p.targets.len());
            if mesh.primitives.iter().any(|p| p.targets.len() != count) {
                return Err(error("inconsistent morph target counts across mesh primitives"));
            }
            defaults(mesh.weights.as_ref(), count)?;
            let extras = mesh
                .extras
                .as_ref()
                .and_then(|v| v.as_object())
                .and_then(|v| v.get("targetNames"));
            let names = match extras {
                Some(v) => {
                    let names: Vec<String> =
                        serde_json::from_value(v.clone()).map_err(|_| error("invalid targetNames"))?;
                    if names.len() != count {
                        return Err(error("morph targetNames count mismatch"));
                    }
                    names
                }
                None => (0..count).map(|i| format!("target{i}")).collect(),
            };
            mesh_counts.push(count);
            mesh_names.push(names);
        }
        let mut node_counts = Vec::new();
        for (i, node) in glb.document.nodes.iter().enumerate() {
            let count = node.mesh.and_then(|m| mesh_counts.get(m).copied()).unwrap_or(0);
            defaults(doc.nodes[i].weights.as_ref(), count)?;
            node_counts.push(count);
        }
        let mut morphs = Vec::with_capacity(model.primitives.len());
        let mut target_cache: BTreeMap<(usize, usize), Arc<[MorphTarget]>> = BTreeMap::new();
        for primitive in &model.primitives {
            let node = &glb.document.nodes[primitive.node];
            let mesh_idx = node.mesh.ok_or_else(|| error("missing morph mesh"))?;
            let mesh = &doc.meshes[mesh_idx];
            let count = mesh_counts[mesh_idx];
            if count == 0 {
                morphs.push(None);
                continue;
            }
            // The core importer can omit non-triangle or invalid primitives.
            // Match the exact name it assigns, scoped by the source node.
            let node_name = node.name.clone().unwrap_or_else(|| format!("node{}", primitive.node));
            let index = if mesh.primitives.len() == 1 {
                0
            } else {
                primitive
                    .name
                    .strip_prefix(&format!("{node_name}_primitive"))
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| error("morph primitive mapping failed"))?
            };
            let source = mesh
                .primitives
                .get(index)
                .ok_or_else(|| error("morph primitive index out of range"))?;
            let vertex_count = primitive.positions.len();
            let targets = if let Some(targets) = target_cache.get(&(mesh_idx, index)) {
                Arc::clone(targets)
            } else {
                let mut targets = Vec::with_capacity(count);
                for target in &source.targets {
                    if target.is_empty()
                        || target
                            .keys()
                            .any(|k| !matches!(k.as_str(), "POSITION" | "NORMAL" | "TANGENT"))
                    {
                        return Err(error("invalid morph target semantic"));
                    }
                    targets.push(MorphTarget {
                        positions: stream(&glb, target, "POSITION", vertex_count)?,
                        normals: stream(&glb, target, "NORMAL", vertex_count)?,
                        tangents: stream(&glb, target, "TANGENT", vertex_count)?,
                    });
                }
                let targets: Arc<[MorphTarget]> = targets.into();
                target_cache.insert((mesh_idx, index), Arc::clone(&targets));
                targets
            };
            morphs.push(Some(PrimitiveMorphs {
                targets,
                names: mesh_names[mesh_idx].clone(),
                default_weights: defaults(
                    doc.nodes[primitive.node].weights.as_ref().or(mesh.weights.as_ref()),
                    count,
                )?,
            }));
        }
        let mut clips = Vec::new();
        for (i, animation) in glb.document.animations.iter().enumerate() {
            let mut channels = Vec::new();
            for channel in animation.channels.iter().filter(|c| c.target.path == "weights") {
                let node = channel
                    .target
                    .node
                    .ok_or_else(|| error("missing weight animation node"))?;
                let n = *node_counts
                    .get(node)
                    .filter(|&&n| n > 0)
                    .ok_or_else(|| error("weight animation targets non-morph node"))?;
                if channels.iter().any(|c: &WeightChannel| c.node == node) {
                    return Err(error("duplicate weight animation channel"));
                }
                let sampler = animation
                    .samplers
                    .get(channel.sampler)
                    .ok_or_else(|| error("missing weight animation sampler"))?;
                let interpolation = match sampler.interpolation.as_deref().unwrap_or("LINEAR") {
                    "STEP" => WeightInterpolation::Step,
                    "LINEAR" => WeightInterpolation::Linear,
                    "CUBICSPLINE" => WeightInterpolation::CubicSpline,
                    _ => return Err(error("unknown weight interpolation")),
                };
                let key_count = glb
                    .document
                    .accessors
                    .get(sampler.input)
                    .ok_or_else(|| error("missing weight animation input"))?
                    .count;
                let times = checked_floats(&glb, sampler.input, "SCALAR", key_count)?;
                if times.is_empty() || times[0] < 0.0 || times.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(error("weight animation times must be increasing and nonnegative"));
                }
                let count = key_count
                    .checked_mul(n)
                    .and_then(|x| {
                        x.checked_mul(if interpolation == WeightInterpolation::CubicSpline {
                            3
                        } else {
                            1
                        })
                    })
                    .ok_or_else(|| error("weight animation too large"))?;
                let values = checked_floats(&glb, sampler.output, "SCALAR", count)?;
                channels.push(WeightChannel {
                    node,
                    interpolation,
                    times,
                    values,
                    target_count: n,
                });
            }
            clips.push(MorphClip {
                name: animation.name.clone().unwrap_or_else(|| format!("animation{i}")),
                channels,
            });
        }
        Ok(Self {
            model,
            secondary_skin,
            morphs,
            clips,
        })
    }

    /// CPU reference, in local bind space for unskinned primitives; in model
    /// space when a skin palette (for this primitive's skin) is supplied.
    pub fn deform_primitive(
        &self,
        index: usize,
        weights: &[f32],
        joints: Option<&[Mat4]>,
    ) -> Result<DeformedVertices, GlbError> {
        let p = self
            .model
            .primitives
            .get(index)
            .ok_or_else(|| error("morph primitive out of range"))?;
        let morph = self
            .morphs
            .get(index)
            .ok_or_else(|| error("missing morph sidecar"))?
            .as_ref();
        if weights.len() != morph.map_or(0, |m| m.targets.len()) || weights.iter().any(|v| !v.is_finite()) {
            return Err(error("invalid instance morph weights"));
        }
        let mut positions = p.positions.clone();
        let mut normals = p.normals.clone();
        if let Some(m) = morph {
            for (&w, t) in weights.iter().zip(m.targets.iter()) {
                if w == 0.0 {
                    continue;
                }
                for (out, delta) in [
                    (positions.as_mut_slice(), t.positions.as_deref()),
                    (normals.as_mut_slice(), t.normals.as_deref()),
                ] {
                    if let Some(delta) = delta {
                        if out.len() != delta.len() {
                            return Err(error("morph stream length mismatch"));
                        }
                        for (v, d) in out.iter_mut().zip(delta) {
                            *v = (Vec3::from(*v) + Vec3::from(*d) * w).to_array();
                        }
                    }
                }
            }
        }
        if let Some(joints) = joints {
            let primary = p
                .skin
                .as_ref()
                .ok_or_else(|| error("palette supplied for unskinned primitive"))?;
            let secondary = self.secondary_skin.get(index).and_then(Option::as_ref);
            for (i, (pos, normal)) in positions.iter_mut().zip(&mut normals).enumerate() {
                let mut matrix = Mat4::ZERO;
                let mut total = 0.0;
                for skin in std::iter::once(primary).chain(secondary) {
                    let ids = skin.joints.get(i).ok_or_else(|| error("missing skin joints"))?;
                    let weights = skin.weights.get(i).ok_or_else(|| error("missing skin weights"))?;
                    for (&j, &w) in ids.iter().zip(weights) {
                        if !w.is_finite() || w < 0.0 {
                            return Err(error("invalid skin weight"));
                        }
                        if w > 0.0 {
                            matrix += *joints
                                .get(j as usize)
                                .ok_or_else(|| error("skin joint out of palette"))?
                                * w;
                            total += w;
                        }
                    }
                }
                if total <= 0.0 || !total.is_finite() {
                    return Err(error("invalid skin sum"));
                }
                matrix *= 1.0 / total;
                *pos = matrix.transform_point3(Vec3::from(*pos)).to_array();
                *normal = matrix.transform_vector3(Vec3::from(*normal)).to_array();
            }
        }
        for n in &mut normals {
            *n = Vec3::from(*n).normalize_or_zero().to_array();
        }
        if positions.iter().chain(&normals).flatten().any(|v| !v.is_finite()) {
            return Err(error("nonfinite deformed vertices"));
        }
        Ok(DeformedVertices { positions, normals })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::{Value, json};

    pub(crate) fn fixture(mut edit: impl FnMut(&mut Value)) -> Vec<u8> {
        let mut bin = Vec::new();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut floats = |values: &[f32], kind: &str, width: usize| {
            let offset = bin.len();
            for value in values {
                bin.extend_from_slice(&value.to_le_bytes());
            }
            let index = views.len();
            views.push(json!({"buffer":0, "byteOffset":offset, "byteLength":values.len()*4}));
            accessors.push(json!({"bufferView":index, "type":kind, "componentType":5126, "count":values.len()/width}));
            index
        };
        let pos = floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3", 3);
        let normal = floats(&[0., 0., 1.].repeat(3), "VEC3", 3);
        let dx = floats(&[1., 0., 0.].repeat(3), "VEC3", 3);
        let dy = floats(&[0., 1., 0.].repeat(3), "VEC3", 3);
        let dn = floats(&[0., 0.5, 0.].repeat(3), "VEC3", 3);
        let weights = floats(&[1., 0., 0., 0.].repeat(3), "VEC4", 4);
        let times = floats(&[0., 1.], "SCALAR", 1);
        let linear = floats(&[0., 0., 1., 0.5], "SCALAR", 1);
        let cubic = floats(&[0., 0., 0., 0., 0., 0., 0., 0., 1., 0.5, 0., 0.], "SCALAR", 1);
        let joints = views.len();
        views.push(json!({"buffer":0,"byteOffset":bin.len(),"byteLength":12}));
        accessors.push(json!({"bufferView":joints,"type":"VEC4","componentType":5121,"count":3}));
        bin.extend_from_slice(&[0; 12]);
        let second_joints = views.len();
        views.push(json!({"buffer":0,"byteOffset":bin.len(),"byteLength":12}));
        accessors.push(json!({"bufferView":second_joints,"type":"VEC4","componentType":5121,"count":3}));
        bin.extend_from_slice(&[1, 0, 0, 0].repeat(3));
        let primitive = json!({"attributes":{"POSITION":pos,"NORMAL":normal},
            "targets":[{"POSITION":dx,"NORMAL":dn},{"POSITION":dy}]});
        let mut skinned = primitive.clone();
        skinned["attributes"]["JOINTS_0"] = json!(joints);
        skinned["attributes"]["WEIGHTS_0"] = json!(weights);
        let anim = |name: &str, interpolation: &str, output: usize| {
            json!({
                "name":name, "channels":[{"sampler":0,"target":{"node":0,"path":"weights"}}],
                "samplers":[{"input":times,"output":output,"interpolation":interpolation}]
            })
        };
        let mut doc = json!({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1,2,3]}],
            "nodes":[{"mesh":0},{"mesh":0,"weights":[0.,0.5],"translation":[3,0,0]},
                {"mesh":1,"skin":0,"weights":[1.,0.]},{"name":"Joint"}],
            "meshes":[{"primitives":[primitive],"weights":[0.25,0.],"extras":{"targetNames":["ShiftX","ShiftY"]}},
                {"primitives":[skinned]}],
            "skins":[{"joints":[3]}],
            "animations":[anim("Linear","LINEAR",linear),anim("Step","STEP",linear),anim("Cubic","CUBICSPLINE",cubic)],
            "buffers":[{"byteLength":bin.len()}],"bufferViews":views,"accessors":accessors
        });
        edit(&mut doc);
        let mut json = serde_json::to_vec(&doc).unwrap();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let mut bytes = b"glTF".to_vec();
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&((28 + json.len() + bin.len()) as u32).to_le_bytes());
        bytes.extend_from_slice(&(json.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"JSON");
        bytes.extend_from_slice(&json);
        bytes.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"BIN\0");
        bytes.extend_from_slice(&bin);
        bytes
    }

    #[test]
    fn morph_defaults_names_and_instances() {
        let bytes = fixture(|_| {});
        let asset = MorphModel::from_glb(&bytes).unwrap();
        let a = asset.morphs[0].as_ref().unwrap();
        let b = asset.morphs[1].as_ref().unwrap();
        assert_eq!(a.names, ["ShiftX", "ShiftY"]);
        assert_eq!(a.default_weights, [0.25, 0.]);
        assert_eq!(b.default_weights, [0., 0.5]);
        assert!(Arc::ptr_eq(&a.targets, &b.targets));
        let first = asset.deform_primitive(0, &a.default_weights, None).unwrap();
        assert_eq!(first.positions[0], [0.25, 0., 0.]);
        assert_eq!(
            asset.deform_primitive(1, &b.default_weights, None).unwrap().positions[0],
            [0., 0.5, 0.]
        );
        assert_eq!(
            asset.deform_primitive(0, &[-1., 2.], None).unwrap().positions[0],
            [-1., 2., 0.]
        );
        assert!((Vec3::from(first.normals[0]) - Vec3::new(0., 0.125, 1.).normalize()).length() < 1e-6);
        assert_eq!(asset.model.primitives[0].positions[0], [0.; 3]);
        assert_eq!(
            GltfModel::from_glb_rigged(&bytes).unwrap().primitives[0].positions,
            asset.model.primitives[0].positions
        );
    }

    #[test]
    fn morph_animation_interpolation_and_endpoints() {
        let asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        let linear = &asset.clips[0].channels[0];
        let step = &asset.clips[1].channels[0];
        let cubic = &asset.clips[2].channels[0];
        assert_eq!(linear.sample(0.25), [0.25, 0.125]);
        assert_eq!(linear.sample(-1.), [0., 0.]);
        assert_eq!(linear.sample(2.), [1., 0.5]);
        assert_eq!(step.sample(0.5), [0., 0.]);
        assert_eq!(step.sample(1.), [1., 0.5]);
        assert_eq!(cubic.sample(0.25), [0.15625, 0.078125]);
        assert_eq!(cubic.sample(0.5), [0.5, 0.25]);
        let nonzero_tangents = WeightChannel {
            node: 0,
            interpolation: WeightInterpolation::CubicSpline,
            times: vec![1., 3.],
            values: vec![0., 0., 1., 0., 1., 0.],
            target_count: 1,
        };
        assert_eq!(nonzero_tangents.sample(2.), [0.75]);
    }

    #[test]
    fn morph_before_skinning() {
        let asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        let pose = [Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2)];
        let deformed = asset.deform_primitive(2, &[1., 0.], Some(&pose)).unwrap();
        assert!((Vec3::from(deformed.positions[0]) - Vec3::Y).length() < 1e-6);
        assert!(asset.deform_primitive(2, &[1., 0.], Some(&[])).is_err());
    }

    #[test]
    fn morph_rejects_malformed_inputs() {
        for bytes in [
            fixture(|d| d["nodes"][0]["weights"] = json!([1.])),
            fixture(|d| d["meshes"][0]["primitives"][0]["targets"][0]["POSITION"] = json!(999)),
            fixture(|d| d["animations"][0]["samplers"][0]["output"] = json!(6)),
            fixture(|d| d["accessors"][2]["count"] = json!(2)),
            fixture(|d| d["accessors"][2]["sparse"] = json!({"count":1})),
        ] {
            assert!(MorphModel::from_glb(&bytes).is_err());
        }
        let asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        assert!(asset.deform_primitive(0, &[1.], None).is_err());
        assert!(asset.deform_primitive(0, &[f32::NAN, 0.], None).is_err());
    }
}
