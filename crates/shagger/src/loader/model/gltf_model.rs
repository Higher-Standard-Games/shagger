//! A glTF model as SHAG's pickup cache hands it out (SHAG
//! `src/engine/loader/AssetPreloader.ts` `preloadPickupModels` and
//! `cloneCachedModel`, over Babylon's glTF loader).
//!
//! Babylon imports a `.glb` under a `__root__` mesh that turns glTF's
//! right-handed space into its left-handed one (scaling (1, 1, -1), a half
//! turn about Y). The pickup cache keeps only the meshes with vertices,
//! in the loader's order (by glTF node, a multi-primitive node's primitives
//! in turn), and a clone sits under a fresh root: the node tree and
//! `__root__` are gone. So each primitive is its vertex data as the file
//! stores it, posed by its skin, and the caller places it.
//!
//! The pose is the first frame of the model's animations, which
//! `settleConstantSourceAnimations` applies to the one-key weapon clips;
//! where a node has no channel it keeps its rest transform. A skinned
//! primitive is skinned once here, with that pose (Babylon skins on the GPU
//! every frame, to the same result while the pose holds). The authored
//! `tag_*` nodes are kept as attachment points
//! (`collectModelAttachmentPoints`), with the posed transforms.

use std::collections::BTreeMap;

use glam::{Mat4, Quat, Vec3};

use super::glb::{Glb, GlbError};

/// glTF `alphaMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
}

/// A material as Babylon's glTF loader builds its `PBRMaterial`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMaterial {
    pub name: String,
    /// `albedoColor` and `alpha`.
    pub base_color: [f32; 4],
    /// The image index of `albedoTexture`.
    pub base_color_image: Option<usize>,
    /// glTF defaults both to 1.
    pub metallic: f32,
    pub roughness: f32,
    pub metallic_roughness_image: Option<usize>,
    pub normal_image: Option<usize>,
    /// The image of `occlusionTexture` (its red channel) and its
    /// `strength`. Drawn only when it is the metallic-roughness image too
    /// (glTF's packed occlusion-roughness-metallic map).
    pub occlusion_image: Option<usize>,
    pub occlusion_strength: f32,
    pub emissive: [f32; 3],
    pub emissive_image: Option<usize>,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

/// glTF's defaults for a material that names nothing: white, fully metallic
/// and rough, no images, opaque, one-sided. Build a material with
/// `ModelMaterial { name, ..Default::default() }` so a field added here
/// later does not break the code that builds one.
impl Default for ModelMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color: [1.0; 4],
            base_color_image: None,
            metallic: 1.0,
            roughness: 1.0,
            metallic_roughness_image: None,
            normal_image: None,
            occlusion_image: None,
            occlusion_strength: 1.0,
            emissive: [0.0; 3],
            emissive_image: None,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        }
    }
}

/// An image as the file stores it (WebP, PNG or JPEG bytes).
#[derive(Debug, Clone)]
pub struct ModelImage {
    pub name: String,
    pub mime_type: Option<String>,
    pub bytes: Vec<u8>,
}

/// One Babylon mesh of the model: a glTF primitive, skinned to the pose.
#[derive(Debug, Clone)]
pub struct ModelPrimitive {
    /// Babylon's mesh name: the node's name, or `node<i>`, with
    /// `_primitive<j>` when the glTF mesh has more than one primitive.
    pub name: String,
    pub node: usize,
    /// The node's own scaling, which a flattened clone keeps.
    pub node_scale: Vec3,
    /// Where the node puts the primitive in glTF scene space, for a model
    /// kept whole (a barrel): the node's posed global transform, or identity
    /// for a skinned primitive, which its skin already placed.
    pub node_matrix: Mat4,
    /// glTF space.
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub material: Option<usize>,
    /// The centre of the box around the primitive's vertices, skinned:
    /// Babylon's bounding sphere centre for its one global sub-mesh (the
    /// glTF loader refreshes a skinned mesh's bounds with its skeleton
    /// applied), which orders transparent draws. Babylon takes the
    /// skeleton's pose at load; the weapons' poses are their rest poses.
    /// Primitives sharing one vertex accessor share this centre.
    pub bounds_center: Vec3,
    /// When Babylon created this mesh: its place in a depth-first walk of
    /// the scene's nodes, which breaks ties in the transparent sort.
    pub creation_order: usize,
    /// The skin to pose this primitive with, when loaded rigged
    /// ([`GltfModel::from_glb_rigged`]); `None` once skinned at load.
    pub skin: Option<PrimitiveSkin>,
}

/// A `tag_*` node (`ModelAttachmentPoint`): its local position and rotation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttachmentPoint {
    pub position: Vec3,
    /// The glTF node's rotation, as Babylon's `rotationQuaternion` holds it.
    pub rotation: Quat,
}

#[derive(Debug, Clone)]
pub struct GltfModel {
    /// Renderable meshes in the loader's order; the first is the leader.
    pub primitives: Vec<ModelPrimitive>,
    pub materials: Vec<ModelMaterial>,
    pub images: Vec<ModelImage>,
    pub attachment_points: BTreeMap<String, AttachmentPoint>,
    pub skeleton: Skeleton,
}

/// Optional second UV stream per imported primitive, in model draw order.
pub type LightmapUvs = Vec<Option<Vec<[f32; 2]>>>;

/// Optional second joint/weight stream in primitive order. The legacy
/// four-influence model and its public struct layouts remain unchanged.
pub type ExtendedSkinStreams = Vec<Option<PrimitiveSkin>>;

/// A node's local translation, rotation and scaling, as Babylon's
/// `TransformNode` holds a glTF node's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeTransform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl NodeTransform {
    #[must_use]
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// Every node's local transform: its rest transform, posed at the first
/// frame of the model's animations when `pose` is set.
fn node_transforms(glb: &Glb, pose: bool) -> Result<Vec<NodeTransform>, GlbError> {
    let doc = &glb.document;
    let mut nodes: Vec<NodeTransform> = doc
        .nodes
        .iter()
        .map(|n| {
            if let Some(m) = n.matrix {
                let (scale, rotation, translation) = Mat4::from_cols_array(&m).to_scale_rotation_translation();
                NodeTransform {
                    translation,
                    rotation,
                    scale,
                }
            } else {
                NodeTransform {
                    translation: n.translation.map_or(Vec3::ZERO, Vec3::from),
                    rotation: n.rotation.map_or(Quat::IDENTITY, Quat::from_array),
                    scale: n.scale.map_or(Vec3::ONE, Vec3::from),
                }
            }
        })
        .collect();
    if !pose {
        return Ok(nodes);
    }
    for animation in &doc.animations {
        for channel in &animation.channels {
            let Some(node) = channel.target.node.and_then(|n| nodes.get_mut(n)) else {
                continue;
            };
            let Some(sampler) = animation.samplers.get(channel.sampler) else {
                continue;
            };
            let (components, values) = glb.read_floats(sampler.output)?;
            // A cubic spline key stores in-tangent, value, out-tangent.
            let first = if sampler.interpolation.as_deref() == Some("CUBICSPLINE") {
                components
            } else {
                0
            };
            let Some(v) = values.get(first..first + components) else {
                continue;
            };
            match (channel.target.path.as_str(), components) {
                ("translation", 3) => node.translation = Vec3::new(v[0], v[1], v[2]),
                ("rotation", 4) => node.rotation = Quat::from_xyzw(v[0], v[1], v[2], v[3]),
                ("scale", 3) => node.scale = Vec3::new(v[0], v[1], v[2]),
                _ => {}
            }
        }
    }
    Ok(nodes)
}

/// A glTF node in the model's hierarchy.
#[derive(Debug, Clone, PartialEq)]
pub struct SkeletonNode {
    pub name: String,
    pub parent: Option<usize>,
    /// The node's own transform in the file.
    pub rest: NodeTransform,
}

/// A glTF skin: its joint nodes and their inverse bind matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinBinding {
    pub joints: Vec<usize>,
    pub inverse_binds: Vec<Mat4>,
}

/// The model's node hierarchy and skins, for posing it at run time.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Skeleton {
    /// Every glTF node, by index; a parent always comes from the file's
    /// `children` lists.
    pub nodes: Vec<SkeletonNode>,
    pub skins: Vec<SkinBinding>,
}

impl Skeleton {
    /// A file's node hierarchy at rest, without its skins: an animation
    /// clip's own rig, which retargeting measures.
    pub fn nodes_of(glb: &Glb) -> Result<Self, GlbError> {
        let doc = &glb.document;
        let rest = node_transforms(glb, false)?;
        let mut parents = vec![None; doc.nodes.len()];
        for (i, n) in doc.nodes.iter().enumerate() {
            for &c in &n.children {
                if let Some(p) = parents.get_mut(c) {
                    *p = Some(i);
                }
            }
        }
        Ok(Self {
            nodes: doc
                .nodes
                .iter()
                .enumerate()
                .map(|(i, n)| SkeletonNode {
                    name: n.name.clone().unwrap_or_else(|| format!("node{i}")),
                    parent: parents[i],
                    rest: rest[i],
                })
                .collect(),
            skins: Vec::new(),
        })
    }

    /// The rest transforms of every node.
    #[must_use]
    pub fn rest(&self) -> Vec<NodeTransform> {
        self.nodes.iter().map(|n| n.rest).collect()
    }

    /// A node by name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.name == name)
    }

    /// Each node's transform in glTF scene space, from local transforms.
    #[must_use]
    pub fn global_matrices(&self, locals: &[NodeTransform]) -> Vec<Mat4> {
        let mut out: Vec<Option<Mat4>> = vec![None; self.nodes.len()];
        for i in 0..self.nodes.len() {
            self.global_into(i, locals, &mut out, 0);
        }
        out.into_iter().map(|m| m.unwrap_or(Mat4::IDENTITY)).collect()
    }

    fn global_into(&self, i: usize, locals: &[NodeTransform], out: &mut [Option<Mat4>], depth: usize) -> Mat4 {
        if let Some(m) = out[i] {
            return m;
        }
        let local = locals.get(i).map_or(Mat4::IDENTITY, NodeTransform::matrix);
        let m = match self.nodes[i].parent {
            Some(p) if depth <= self.nodes.len() => self.global_into(p, locals, out, depth + 1) * local,
            _ => local,
        };
        out[i] = Some(m);
        m
    }

    /// A skin's joint matrices (joint global times inverse bind), in glTF
    /// scene space, for the given global node matrices.
    #[must_use]
    pub fn joint_matrices(&self, skin: usize, globals: &[Mat4]) -> Vec<Mat4> {
        let Some(skin) = self.skins.get(skin) else {
            return Vec::new();
        };
        skin.joints
            .iter()
            .enumerate()
            .map(|(j, &node)| {
                globals.get(node).copied().unwrap_or(Mat4::IDENTITY)
                    * skin.inverse_binds.get(j).copied().unwrap_or(Mat4::IDENTITY)
            })
            .collect()
    }
}

/// A primitive's skin, kept when the model is loaded rigged.
#[derive(Debug, Clone, PartialEq)]
pub struct PrimitiveSkin {
    /// Index into [`Skeleton::skins`].
    pub skin: usize,
    pub joints: Vec<[u32; 4]>,
    pub weights: Vec<[f32; 4]>,
}

fn vec3s(values: &[f32]) -> Vec<[f32; 3]> {
    values.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect()
}

impl GltfModel {
    /// Loads a `.glb` posed at its first animation frame, skinned once.
    pub fn from_glb(bytes: &[u8]) -> Result<Self, GlbError> {
        Self::load(bytes, true, None, None)
    }

    /// Loads a static model and its optional TEXCOORD_1 streams in primitive order.
    /// Existing model types and ordinary loading remain unchanged.
    pub fn from_glb_with_lightmap_uvs(bytes: &[u8]) -> Result<(Self, LightmapUvs), GlbError> {
        let mut uvs = Vec::new();
        let model = Self::load(bytes, true, Some(&mut uvs), None)?;
        Ok((model, uvs))
    }

    /// Loads a `.glb` at rest with its skins kept for posing at run time
    /// (a player model): vertices stay in bind space and each skinned
    /// primitive carries [`ModelPrimitive::skin`].
    pub fn from_glb_rigged(bytes: &[u8]) -> Result<Self, GlbError> {
        Self::load(bytes, false, None, None)
    }

    /// Opt-in rigged loading with up to eight influences per vertex. The
    /// returned stream must accompany the model when uploaded for rendering.
    pub fn from_glb_rigged_extended(bytes: &[u8]) -> Result<(Self, ExtendedSkinStreams), GlbError> {
        Self::from_parsed_glb_rigged_extended(&Glb::parse(bytes)?)
    }

    pub(super) fn from_parsed_glb_rigged_extended(glb: &Glb) -> Result<(Self, ExtendedSkinStreams), GlbError> {
        let mut streams = Vec::new();
        let model = Self::load_parsed(glb, false, None, Some(&mut streams))?;
        Ok((model, streams))
    }

    /// Opt-in CPU posing of a GLB using both influence sets.
    pub fn from_glb_extended(bytes: &[u8]) -> Result<Self, GlbError> {
        Self::load(bytes, true, None, Some(&mut Vec::new()))
    }

    fn load(
        bytes: &[u8],
        pose: bool,
        lightmap_uvs: Option<&mut LightmapUvs>,
        extended: Option<&mut ExtendedSkinStreams>,
    ) -> Result<Self, GlbError> {
        Self::load_parsed(&Glb::parse(bytes)?, pose, lightmap_uvs, extended)
    }

    fn load_parsed(
        glb: &Glb,
        pose: bool,
        mut lightmap_uvs: Option<&mut LightmapUvs>,
        mut extended: Option<&mut ExtendedSkinStreams>,
    ) -> Result<Self, GlbError> {
        let doc = &glb.document;
        let locals = node_transforms(glb, pose)?;
        let rest = node_transforms(glb, false)?;

        let mut parents = vec![None; doc.nodes.len()];
        for (i, n) in doc.nodes.iter().enumerate() {
            for &c in &n.children {
                if let Some(p) = parents.get_mut(c) {
                    *p = Some(i);
                }
            }
        }
        let mut skeleton = Skeleton {
            nodes: doc
                .nodes
                .iter()
                .enumerate()
                .map(|(i, n)| SkeletonNode {
                    name: n.name.clone().unwrap_or_else(|| format!("node{i}")),
                    parent: parents[i],
                    rest: rest[i],
                })
                .collect(),
            skins: Vec::new(),
        };
        for skin in &doc.skins {
            let inverse_binds = match skin.inverse_bind_matrices {
                Some(a) => glb
                    .read_floats(a)?
                    .1
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(Mat4::from_cols_array)
                    .collect(),
                None => vec![Mat4::IDENTITY; skin.joints.len()],
            };
            skeleton.skins.push(SkinBinding {
                joints: skin.joints.clone(),
                inverse_binds,
            });
        }
        let globals = skeleton.global_matrices(&locals);
        let skins: Vec<Vec<Mat4>> = (0..skeleton.skins.len())
            .map(|s| skeleton.joint_matrices(s, &globals))
            .collect();

        // Babylon loads the scene's nodes depth first, in the scene's order.
        let mut creation = vec![usize::MAX; doc.nodes.len()];
        let roots = doc
            .scene
            .and_then(|s| doc.scenes.get(s))
            .or(doc.scenes.first())
            .map(|s| s.nodes.clone())
            .unwrap_or_default();
        let mut stack: Vec<usize> = roots.into_iter().rev().collect();
        let mut next = 0;
        while let Some(n) = stack.pop() {
            let Some(slot) = creation.get_mut(n) else { continue };
            if *slot != usize::MAX {
                continue;
            }
            *slot = next;
            next += 1;
            stack.extend(doc.nodes[n].children.iter().rev());
        }

        let mut primitives = Vec::new();
        for (node_index, node) in doc.nodes.iter().enumerate() {
            let Some(mesh) = node.mesh.and_then(|m| doc.meshes.get(m)) else {
                continue;
            };
            let node_name = node.name.clone().unwrap_or_else(|| format!("node{node_index}"));
            let several = mesh.primitives.len() > 1;
            for (p, primitive) in mesh.primitives.iter().enumerate() {
                if primitive.mode.unwrap_or(4) != 4 {
                    continue;
                }
                if extended.is_some()
                    && primitive.attributes.keys().any(|name| {
                        name.strip_prefix("JOINTS_")
                            .or_else(|| name.strip_prefix("WEIGHTS_"))
                            .and_then(|index| index.parse::<u32>().ok())
                            .is_some_and(|index| index > 1)
                    })
                {
                    return Err(GlbError("more than eight skin influences are not supported".into()));
                }
                let draco = glb.decode_draco(primitive)?;
                let read = |name: &str| -> Result<Option<(usize, Vec<f32>)>, GlbError> {
                    if let Some(d) = &draco
                        && let Some(a) = d.attributes.get(name)
                    {
                        return Ok(Some(a.clone()));
                    }
                    match primitive.attributes.get(name) {
                        Some(&a) => glb.read_floats(a).map(Some),
                        None => Ok(None),
                    }
                };
                let Some((_, position)) = read("POSITION")? else {
                    continue;
                };
                let mut positions = vec3s(&position);
                if positions.is_empty() {
                    continue;
                }
                let mut normals = match read("NORMAL")? {
                    Some((_, v)) => vec3s(&v),
                    None => vec![[0.0, 1.0, 0.0]; positions.len()],
                };
                let uvs = match read("TEXCOORD_0")? {
                    Some((_, v)) => v.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect(),
                    None => vec![[0.0, 0.0]; positions.len()],
                };
                let indices = match (&draco, primitive.indices) {
                    (Some(d), _) => d.indices.clone(),
                    (None, Some(a)) => glb.read_uints(a)?,
                    (None, None) => (0..positions.len() as u32).collect(),
                };
                // A truncated or odd file: an index past the vertices would
                // draw garbage (or panic in anything that reads them back),
                // so the primitive is left out.
                if indices.iter().any(|&i| i as usize >= positions.len()) || normals.len() != positions.len() {
                    continue;
                }
                let mut node_matrix = globals[node_index];
                let mut kept_skin = None;
                let mut secondary = None;
                if let (Some(skin_index), Some((4, joint_ids)), Some((4, weights))) =
                    (node.skin, read("JOINTS_0")?, read("WEIGHTS_0")?)
                    && let Some(joints) = skins.get(skin_index)
                {
                    node_matrix = Mat4::IDENTITY;
                    let mut weights = weights;
                    if extended.is_some() {
                        match (read("JOINTS_1")?, read("WEIGHTS_1")?) {
                            (None, None) => {}
                            (Some((4, ids)), Some((4, mut additional))) => {
                                let count = positions.len() * 4;
                                if [joint_ids.len(), weights.len(), ids.len(), additional.len()]
                                    .iter()
                                    .any(|&n| n != count)
                                    || joint_ids.iter().chain(&ids).any(|&j| {
                                        !j.is_finite() || j < 0.0 || j.fract() != 0.0 || j as usize >= joints.len()
                                    })
                                    || weights.iter().chain(&additional).any(|&w| !w.is_finite() || w < 0.0)
                                {
                                    return Err(GlbError("invalid extended skin attributes".into()));
                                }
                                for (a, b) in weights
                                    .as_chunks_mut::<4>()
                                    .0
                                    .iter_mut()
                                    .zip(additional.as_chunks_mut::<4>().0)
                                {
                                    let total = a.iter().chain(b.iter()).sum::<f32>();
                                    if total <= 0.0 || !total.is_finite() {
                                        return Err(GlbError("invalid extended skin weight sum".into()));
                                    }
                                    for weight in a.iter_mut().chain(b.iter_mut()) {
                                        *weight /= total;
                                    }
                                }
                                secondary = Some(PrimitiveSkin {
                                    skin: skin_index,
                                    joints: ids.as_chunks::<4>().0.iter().map(|j| j.map(|x| x as u32)).collect(),
                                    weights: additional.as_chunks::<4>().0.to_vec(),
                                });
                            }
                            _ => return Err(GlbError("incomplete or invalid extended skin attributes".into())),
                        }
                    }
                    if pose {
                        for (v, (pos, nor)) in positions.iter_mut().zip(normals.iter_mut()).enumerate() {
                            let mut skin = Mat4::ZERO;
                            let mut total = 0.0;
                            for k in 0..4 {
                                let w = weights.get(v * 4 + k).copied().unwrap_or(0.0);
                                if w == 0.0 {
                                    continue;
                                }
                                let j = joint_ids.get(v * 4 + k).copied().unwrap_or(0.0) as usize;
                                skin += joints.get(j).copied().unwrap_or(Mat4::IDENTITY) * w;
                                total += w;
                            }
                            if let Some(extra) = &secondary {
                                for k in 0..4 {
                                    let w = extra.weights[v][k];
                                    if w != 0.0 {
                                        skin += joints[extra.joints[v][k] as usize] * w;
                                        total += w;
                                    }
                                }
                            }
                            // Babylon skins on the GPU and keeps the weighted
                            // matrix's w, which the perspective divide then
                            // takes out: weights that do not sum to one (the
                            // Electrobolt's sight carries 1/255) place the
                            // vertex as if they did.
                            if total > 0.0 && total != 1.0 {
                                skin *= 1.0 / total;
                            }
                            let p = skin.transform_point3(Vec3::from(*pos));
                            let n = skin.transform_vector3(Vec3::from(*nor)).normalize_or_zero();
                            *pos = p.into();
                            *nor = n.into();
                        }
                    } else {
                        kept_skin = Some(PrimitiveSkin {
                            skin: skin_index,
                            // A joint past the skin's reads as its root.
                            joints: joint_ids
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| c.map(|j| if (j as usize) < joints.len() { j as u32 } else { 0 }))
                                .collect(),
                            weights: weights
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| [c[0], c[1], c[2], c[3]])
                                .collect(),
                        });
                    }
                }
                if extended.is_some()
                    && secondary.is_none()
                    && (read("JOINTS_1")?.is_some() || read("WEIGHTS_1")?.is_some())
                {
                    return Err(GlbError("extended skin requires valid primary skin attributes".into()));
                }
                let bounds_center = {
                    let mut min = Vec3::splat(f32::INFINITY);
                    let mut max = Vec3::splat(f32::NEG_INFINITY);
                    for &p in &positions {
                        min = min.min(Vec3::from(p));
                        max = max.max(Vec3::from(p));
                    }
                    if min.x.is_finite() {
                        (min + max) * 0.5
                    } else {
                        Vec3::ZERO
                    }
                };
                if let Some(streams) = lightmap_uvs.as_deref_mut() {
                    let uv = match read("TEXCOORD_1")? {
                        Some((2, v))
                            if node.skin.is_none()
                                && v.len() == positions.len() * 2
                                && v.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)) =>
                        {
                            Some(v.as_chunks::<2>().0.to_vec())
                        }
                        _ => None,
                    };
                    streams.push(uv);
                }
                if let Some(streams) = extended.as_deref_mut() {
                    streams.push(secondary);
                }
                primitives.push(ModelPrimitive {
                    name: if several {
                        format!("{node_name}_primitive{p}")
                    } else {
                        node_name.clone()
                    },
                    node: node_index,
                    node_scale: locals[node_index].scale,
                    node_matrix,
                    positions,
                    normals,
                    uvs,
                    indices,
                    material: primitive.material,
                    bounds_center,
                    creation_order: creation[node_index].saturating_mul(64).saturating_add(p),
                    skin: kept_skin,
                });
            }
        }

        let image_of = |info: &Option<super::glb::TextureInfo>| {
            info.as_ref()
                .and_then(|t| doc.textures.get(t.index))
                .and_then(super::glb::Texture::image)
        };
        let materials = doc
            .materials
            .iter()
            .map(|m| {
                let pbr = m.pbr_metallic_roughness.clone().unwrap_or_default();
                ModelMaterial {
                    name: m.name.clone().unwrap_or_default(),
                    base_color: pbr.base_color_factor.unwrap_or([1.0; 4]),
                    base_color_image: image_of(&pbr.base_color_texture),
                    metallic: pbr.metallic_factor.unwrap_or(1.0),
                    roughness: pbr.roughness_factor.unwrap_or(1.0),
                    metallic_roughness_image: image_of(&pbr.metallic_roughness_texture),
                    normal_image: image_of(&m.normal_texture),
                    occlusion_image: m
                        .occlusion_texture
                        .as_ref()
                        .and_then(|t| doc.textures.get(t.index))
                        .and_then(super::glb::Texture::image),
                    occlusion_strength: m.occlusion_texture.as_ref().and_then(|t| t.strength).unwrap_or(1.0),
                    // KHR_materials_emissive_strength scales the factor,
                    // as Babylon's extension scales `emissiveColor`.
                    emissive: {
                        let strength = m
                            .extensions
                            .as_ref()
                            .and_then(|e| e.get("KHR_materials_emissive_strength"))
                            .and_then(|e| e.get("emissiveStrength"))
                            .and_then(serde_json::Value::as_f64)
                            .map_or(1.0, |v| v as f32);
                        m.emissive_factor.unwrap_or([0.0; 3]).map(|c| c * strength)
                    },
                    emissive_image: image_of(&m.emissive_texture),
                    alpha_mode: match m.alpha_mode.as_deref() {
                        Some("MASK") => AlphaMode::Mask,
                        Some("BLEND") => AlphaMode::Blend,
                        _ => AlphaMode::Opaque,
                    },
                    alpha_cutoff: m.alpha_cutoff.unwrap_or(0.5),
                    double_sided: m.double_sided,
                }
            })
            .collect();

        let mut images = Vec::new();
        for (i, image) in doc.images.iter().enumerate() {
            let bytes = match image.buffer_view {
                Some(view) => glb.view_bytes(view)?.to_vec(),
                None => Vec::new(),
            };
            images.push(ModelImage {
                name: image.name.clone().unwrap_or_else(|| format!("image{i}")),
                mime_type: image.mime_type.clone(),
                bytes,
            });
        }

        let mut attachment_points = BTreeMap::new();
        for (i, node) in doc.nodes.iter().enumerate() {
            let Some(name) = node.name.as_deref() else { continue };
            if !name.starts_with("tag_") {
                continue;
            }
            attachment_points.insert(
                name.to_owned(),
                AttachmentPoint {
                    position: locals[i].translation,
                    rotation: locals[i].rotation,
                },
            );
        }

        Ok(Self {
            primitives,
            materials,
            images,
            attachment_points,
            skeleton,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-triangle skinned model: joint 0 at rest (+1 on X) with an
    /// animation keyed to +3 on X, its inverse bind undoing the rest; a
    /// `tag_barrel` child; a WebP-only texture.
    fn glb() -> Vec<u8> {
        glb_weighted(1.0)
    }

    fn extended_glb(second_count: usize, second_joint: u8, include_weights: bool) -> Vec<u8> {
        let mut bin = Vec::new();
        for x in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&x.to_le_bytes());
        }
        bin.extend_from_slice(&[0, 1, 2, 3].repeat(3));
        bin.extend_from_slice(&[4, 5, 6, second_joint].repeat(3));
        for _ in 0..24 {
            bin.extend_from_slice(&0.125_f32.to_le_bytes());
        }
        let mut nodes: Vec<_> = (0..8).map(|i| serde_json::json!({"translation":[i,0,0]})).collect();
        nodes.push(serde_json::json!({"mesh":0,"skin":0}));
        let mut doc = serde_json::json!({
            "asset":{"version":"2.0"},
            "scene":0, "scenes":[{"nodes":[0,1,2,3,4,5,6,7,8]}],
            "nodes":nodes, "skins":[{"joints":[0,1,2,3,4,5,6,7]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"JOINTS_1":2,"WEIGHTS_0":3,"WEIGHTS_1":4}}]}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[
                {"buffer":0,"byteOffset":0,"byteLength":36},
                {"buffer":0,"byteOffset":36,"byteLength":12},
                {"buffer":0,"byteOffset":48,"byteLength":12},
                {"buffer":0,"byteOffset":60,"byteLength":48},
                {"buffer":0,"byteOffset":108,"byteLength":48}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},
                {"bufferView":2,"componentType":5121,"count":second_count,"type":"VEC4"},
                {"bufferView":3,"componentType":5126,"count":3,"type":"VEC4"},
                {"bufferView":4,"componentType":5126,"count":3,"type":"VEC4"}
            ]
        });
        if !include_weights {
            doc["meshes"][0]["primitives"][0]["attributes"]
                .as_object_mut()
                .unwrap()
                .remove("WEIGHTS_1");
        }
        let mut json = serde_json::to_vec(&doc).unwrap();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let mut out = b"glTF".to_vec();
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((28 + json.len() + bin.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn extended_skin_is_opt_in_and_poses_all_eight_joints() {
        let bytes = extended_glb(3, 7, true);
        let legacy = GltfModel::from_glb(&bytes).unwrap();
        let posed = GltfModel::from_glb_extended(&bytes).unwrap();
        assert_eq!(legacy.primitives[0].positions[0], [1.5, 0.0, 0.0]);
        assert_eq!(posed.primitives[0].positions[0], [3.5, 0.0, 0.0]);
        let (rigged, streams) = GltfModel::from_glb_rigged_extended(&bytes).unwrap();
        assert_eq!(rigged.primitives[0].skin.as_ref().unwrap().weights[0], [0.125; 4]);
        let secondary = streams[0].as_ref().unwrap();
        assert_eq!(secondary.joints[0], [4, 5, 6, 7]);
        assert_eq!(secondary.weights[0], [0.125; 4]);
    }

    #[test]
    fn extended_skin_preserves_four_weight_models_and_rejects_bad_streams() {
        let bytes = glb();
        let (model, streams) = GltfModel::from_glb_rigged_extended(&bytes).unwrap();
        assert_eq!(streams, vec![None]);
        assert_eq!(
            model.primitives[0].skin,
            GltfModel::from_glb_rigged(&bytes).unwrap().primitives[0].skin
        );
        for bytes in [
            extended_glb(2, 7, true),
            extended_glb(3, 8, true),
            extended_glb(3, 7, false),
        ] {
            assert!(GltfModel::from_glb_rigged_extended(&bytes).is_err());
        }
    }

    #[test]
    fn extended_skin_gpu_matches_cpu_pose() {
        use crate::rendering::gpu::Gpu;
        use crate::rendering::model_renderer::{ModelDraw, ModelMaterialMode, ModelRenderer};
        use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};

        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let bytes = extended_glb(3, 7, true);
        let (rigged, streams) = GltfModel::from_glb_rigged_extended(&bytes).unwrap();
        let posed = GltfModel::from_glb_extended(&bytes).unwrap();
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        // Compile the lit, outlined and StandardMaterial variants as well
        // as the unlit pass used for the numerical image comparison.
        renderer
            .upload_extended_skin(&gpu, &rigged, |_| ModelMaterialMode::Lit, &streams)
            .unwrap();
        renderer
            .upload_extended_skin(
                &gpu,
                &rigged,
                |_| ModelMaterialMode::Standard(Default::default()),
                &streams,
            )
            .unwrap();
        let mode = |_: &ModelMaterial| ModelMaterialMode::AddedLight;
        let extended = renderer.upload_extended_skin(&gpu, &rigged, mode, &streams).unwrap();
        let reference = renderer.upload(&gpu, &posed, mode);
        assert!(renderer.precompile(&gpu) > 0);
        let world =
            Mat4::from_scale_rotation_translation(Vec3::splat(0.25), Quat::IDENTITY, Vec3::new(-0.875, 0.0, 0.5));
        let mut draw = ModelDraw::new(extended, 0, world);
        draw.skin = Some(0);
        draw.cull = false;
        let globals = rigged.skeleton.global_matrices(&rigged.skeleton.rest());
        let joints = rigged.skeleton.joint_matrices(0, &globals);
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::new(0.0, 0.0, -2.0), &[draw], &joints);
        let actual = render_to_rgba(&gpu, 64, 64, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
            renderer.draw_blended(pass);
        });
        draw = ModelDraw::new(reference, 0, world);
        draw.cull = false;
        renderer.prepare(&gpu, Mat4::IDENTITY, Vec3::new(0.0, 0.0, -2.0), &[draw], &[]);
        let expected = render_to_rgba(&gpu, 64, 64, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
            renderer.draw_blended(pass);
        });
        assert!(
            expected
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
        );
        assert_eq!(actual, expected);
    }

    /// [`glb`] with every vertex's one weight `w`.
    fn glb_weighted(w: f32) -> Vec<u8> {
        let mut bin: Vec<u8> = Vec::new();
        let f = |bin: &mut Vec<u8>, values: &[f32]| {
            for v in values {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        };
        // 0: positions (3 x VEC3) at 0
        f(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        // 1: normals at 36
        f(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        // 2: weights at 72 (3 x VEC4)
        f(&mut bin, &[w, 0.0, 0.0, 0.0, w, 0.0, 0.0, 0.0, w, 0.0, 0.0, 0.0]);
        // 3: inverse bind (MAT4) at 120: translate -1 on X
        f(
            &mut bin,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0,
            ],
        );
        // 4: key time at 184, 5: key translation at 188
        f(&mut bin, &[0.0]);
        f(&mut bin, &[3.0, 0.0, 0.0]);
        // 6: joints (u8 VEC4) at 200, 7: indices (u16) at 212
        bin.extend_from_slice(&[0u8; 12]);
        for i in [0u16, 1, 2, 0] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        // 8: image bytes at 220
        bin.extend_from_slice(b"RIFF\0\0\0\0WEBP");
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [2, 0]}],
            "nodes": [
                {"name": "joint", "translation": [1, 0, 0], "children": [1]},
                {"name": "tag_barrel", "translation": [0, 2, 0], "rotation": [0, 0, 0.7071068, 0.7071068]},
                {"mesh": 0, "skin": 0, "translation": [100, 0, 0]}
            ],
            "meshes": [{"name": "m", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "WEIGHTS_0": 2, "JOINTS_0": 6}, "indices": 7, "material": 0}]}],
            "skins": [{"joints": [0], "inverseBindMatrices": 3}],
            "animations": [{"channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                            "samplers": [{"input": 4, "output": 5}]}],
            "materials": [{"name": "models/x/x_glow", "pbrMetallicRoughness": {"metallicFactor": 0, "baseColorTexture": {"index": 0}}}],
            "textures": [{"sampler": 0, "extensions": {"EXT_texture_webp": {"source": 0}}}],
            "images": [{"name": "x", "bufferView": 8, "mimeType": "image/webp"}],
            "samplers": [{}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5126, "count": 1, "type": "MAT4"},
                {"bufferView": 4, "componentType": 5126, "count": 1, "type": "SCALAR"},
                {"bufferView": 5, "componentType": 5126, "count": 1, "type": "VEC3"},
                {"bufferView": 6, "componentType": 5121, "count": 3, "type": "VEC4"},
                {"bufferView": 7, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 48},
                {"buffer": 0, "byteOffset": 120, "byteLength": 64},
                {"buffer": 0, "byteOffset": 184, "byteLength": 4},
                {"buffer": 0, "byteOffset": 188, "byteLength": 12},
                {"buffer": 0, "byteOffset": 200, "byteLength": 12},
                {"buffer": 0, "byteOffset": 212, "byteLength": 6},
                {"buffer": 0, "byteOffset": 220, "byteLength": 12}
            ],
            "buffers": [{"byteLength": BIN}]
        }"#
        .replace("BIN", &bin.len().to_string());
        let mut json = json.into_bytes();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    /// Fuzzing: an accessor naming a buffer view the file does not have is
    /// an error, not a panic.
    #[test]
    fn an_accessor_past_the_buffer_views_is_refused() {
        let file = glb();
        let from = br#"{"bufferView": 7, "componentType": 5123"#;
        let at = file.windows(from.len()).position(|w| w == from).unwrap();
        let mut file = file;
        file[at + 15] = b'9';
        assert!(GltfModel::from_glb(&file).is_err());
    }

    #[test]
    fn skins_to_the_first_animation_frame() {
        let model = GltfModel::from_glb(&glb()).unwrap();
        assert_eq!(model.primitives.len(), 1);
        let p = &model.primitives[0];
        assert_eq!(p.name, "node2");
        assert_eq!(p.indices, vec![0, 1, 2]);
        // The joint moved from +1 to +3: the skin moves every vertex +2.
        assert_eq!(p.positions, vec![[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]);
        assert_eq!(p.normals[0], [0.0, 0.0, 1.0]);
        // A skinned primitive ignores its node's transform.
        assert_eq!(p.node_matrix, Mat4::IDENTITY);
        assert_eq!(p.bounds_center, Vec3::new(2.5, 0.5, 0.0));
        // Scene order [2, 0]: the mesh node is created first.
        assert_eq!(p.creation_order, 0);
    }

    #[test]
    fn weights_short_of_one_place_the_vertex_as_babylon_does() {
        // Babylon's skinned position keeps the weighted w, which the
        // perspective divide takes out: 1/255 draws where 1 does.
        let whole = GltfModel::from_glb(&glb()).unwrap();
        let faint = GltfModel::from_glb(&glb_weighted(1.0 / 255.0)).unwrap();
        for (a, b) in whole.primitives[0].positions.iter().zip(&faint.primitives[0].positions) {
            assert!((Vec3::from(*a) - Vec3::from(*b)).length() < 1e-4, "{a:?} {b:?}");
        }
    }

    #[test]
    fn keeps_tags_materials_and_webp_images() {
        let model = GltfModel::from_glb(&glb()).unwrap();
        let tag = model.attachment_points["tag_barrel"];
        assert_eq!(tag.position, Vec3::new(0.0, 2.0, 0.0));
        assert!((tag.rotation * Vec3::X - Vec3::Y).length() < 1e-6);
        let m = &model.materials[0];
        assert_eq!(m.name, "models/x/x_glow");
        assert_eq!(m.base_color_image, Some(0));
        assert_eq!(m.metallic, 0.0);
        assert_eq!(m.roughness, 1.0);
        assert_eq!(model.images[0].bytes, b"RIFF\0\0\0\0WEBP");
        // What the file leaves out reads as the default material.
        let expected = ModelMaterial {
            name: "models/x/x_glow".to_owned(),
            base_color_image: Some(0),
            metallic: 0.0,
            ..Default::default()
        };
        assert_eq!(*m, expected);
    }

    #[test]
    fn rigged_keeps_the_bind_pose_and_the_skin() {
        let model = GltfModel::from_glb_rigged(&glb()).unwrap();
        let p = &model.primitives[0];
        assert_eq!(p.positions, vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let skin = p.skin.as_ref().unwrap();
        assert_eq!(skin.skin, 0);
        assert_eq!(skin.joints[0], [0, 0, 0, 0]);
        assert_eq!(skin.weights[0], [1.0, 0.0, 0.0, 0.0]);
        let skeleton = &model.skeleton;
        assert_eq!(skeleton.find("tag_barrel"), Some(1));
        assert_eq!(skeleton.nodes[1].parent, Some(0));
        // At rest the joint is where its inverse bind expects it.
        assert_eq!(skeleton.nodes[0].rest.translation, Vec3::X);
        let globals = skeleton.global_matrices(&skeleton.rest());
        assert_eq!(skeleton.joint_matrices(0, &globals), vec![Mat4::IDENTITY]);
        assert_eq!(globals[1].transform_point3(Vec3::ZERO), Vec3::new(1.0, 2.0, 0.0));
    }

    #[test]
    fn opt_in_loader_preserves_legacy_models_without_uv1() {
        let bytes = glb();
        let ordinary = GltfModel::from_glb(&bytes).unwrap();
        let (lightmapped, streams) = GltfModel::from_glb_with_lightmap_uvs(&bytes).unwrap();
        assert_eq!(streams, vec![None]);
        assert_eq!(ordinary.primitives[0].positions, lightmapped.primitives[0].positions);
        assert_eq!(ordinary.primitives[0].uvs, lightmapped.primitives[0].uvs);
        assert_eq!(ordinary.materials, lightmapped.materials);
    }

    #[test]
    fn reads_independent_lightmap_coordinates_in_primitive_order() {
        let mut bin = Vec::new();
        for v in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.25, 0.25, 0.75, 0.25,
            0.25, 0.75,
        ] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let mut json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"TEXCOORD_1":2}},{"attributes":{"POSITION":0,"TEXCOORD_0":1}}]}],"buffers":[{"byteLength":84}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24},{"buffer":0,"byteOffset":60,"byteLength":24}],"accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3},{"bufferView":1,"componentType":5126,"type":"VEC2","count":3},{"bufferView":2,"componentType":5126,"type":"VEC2","count":3}]}"#.to_vec();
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
        let (model, uv) = GltfModel::from_glb_with_lightmap_uvs(&bytes).unwrap();
        assert_eq!(model.primitives[0].uvs, vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        assert_eq!(uv, vec![Some(vec![[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]]), None]);
    }

    #[test]
    fn refuses_what_is_not_a_glb() {
        assert!(GltfModel::from_glb(b"not a glb at all").is_err());
    }
}
