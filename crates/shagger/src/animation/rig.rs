//! Skeletons, poses and clips evaluated on the CPU, for rigs built in code
//! or read from GLB clips ([`super::rig_glb`]), skinned by the model
//! renderer from [`SkinPalette::mat4s`].
//!
//! No SHAG source: SHAG animates with Babylon's skeletons, and SHAGGER's
//! player model ([`super::player_model_manager`]) ports that. Moved from
//! SHAGR's `animation` (Higher Standard Games, MIT, at 1778cc4), unchanged
//! but for this header, the module paths and the glam accessors. Its own
//! note follows.
//!
//! Generic, CPU-owned skeletal poses and clip sampling; no application state or GPU access.
//! Bevy was inspected first (2026-10-29): examples/animation/custom_skinned_mesh.rs,
//! crates/bevy_mesh/src/skinning.rs and crates/bevy_animation/src/lib.rs.
//! Independent implementation of TRS interpolation and linear blend skinning; no Bevy code reused.
use glam::{Mat4, Quat, Vec3};
use std::{
    collections::HashSet,
    fmt,
    hash::{Hash, Hasher},
    ops::Mul,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimationError(pub String);
impl fmt::Display for AnimationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl std::error::Error for AnimationError {}
fn error(message: &str) -> AnimationError {
    AnimationError(message.into())
}

/// Column-major affine matrix. Composition is `parent * local`.
#[derive(Clone, Copy, Debug)]
pub struct TransformMatrix(pub(crate) Mat4);
impl TransformMatrix {
    pub const IDENTITY: Self = Self(Mat4::IDENTITY);
    /// A transform from a glam matrix (a game's own geometry, an imported
    /// inverse bind).
    #[must_use]
    pub const fn from_mat4(matrix: Mat4) -> Self {
        Self(matrix)
    }
    /// The matrix as glam holds it (SHAGGER's renderers take glam).
    #[must_use]
    pub fn mat4(self) -> Mat4 {
        self.0
    }
    pub fn to_cols_array(self) -> [f32; 16] {
        self.0.to_cols_array()
    }
    pub fn transform_point(self, p: [f32; 3]) -> [f32; 3] {
        self.0.transform_point3(Vec3::from_array(p)).to_array()
    }
    pub fn inverse_transform_point(self, p: [f32; 3]) -> [f32; 3] {
        self.0.inverse().transform_point3(Vec3::from_array(p)).to_array()
    }
}
impl Mul for TransformMatrix {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

/// Local joint TRS. Quaternion components are x/y/z/w, units are application-defined.
#[derive(Clone, Copy, Debug)]
pub struct JointTransform {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}
impl Default for JointTransform {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}
impl JointTransform {
    pub fn translated(translation: [f32; 3]) -> Self {
        Self {
            translation,
            ..Self::default()
        }
    }
    pub fn rotated_xyz(rotation: [f32; 3]) -> Self {
        Self {
            rotation: Quat::from_euler(glam::EulerRot::XYZ, rotation[0], rotation[1], rotation[2]).to_array(),
            ..Self::default()
        }
    }
    fn valid(self) -> bool {
        self.translation
            .iter()
            .chain(self.rotation.iter())
            .chain(self.scale.iter())
            .all(|v| v.is_finite())
            && self.scale.iter().all(|v| *v > 0.000001)
            && Quat::from_array(self.rotation).length_squared().is_finite()
            && Quat::from_array(self.rotation).length_squared() > 0.000001
    }
    pub fn matrix(self) -> Result<TransformMatrix, AnimationError> {
        if !self.valid() {
            return Err(error("Invalid joint TRS"));
        }
        Ok(TransformMatrix(Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale),
            Quat::from_array(self.rotation).normalize(),
            Vec3::from_array(self.translation),
        )))
    }
    fn interpolate(self, other: Self, t: f32) -> Self {
        Self {
            translation: Vec3::from_array(self.translation)
                .lerp(Vec3::from_array(other.translation), t)
                .to_array(),
            scale: Vec3::from_array(self.scale)
                .lerp(Vec3::from_array(other.scale), t)
                .to_array(),
            rotation: Quat::from_array(self.rotation)
                .normalize()
                .slerp(Quat::from_array(other.rotation).normalize(), t)
                .normalize()
                .to_array(),
        }
    }
}
#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    /// Parent must precede its children; cycles and forward references are rejected.
    pub parent: Option<usize>,
    pub rest: JointTransform,
}
pub struct Skeleton {
    joints: Vec<Joint>,
    inverse_bind: Vec<Mat4>,
    pub(crate) signature: u64,
}
pub struct SkinPalette {
    pub(crate) matrices: Vec<TransformMatrix>,
    pub(crate) signature: u64,
}
impl SkinPalette {
    pub fn matrices(&self) -> &[TransformMatrix] {
        &self.matrices
    }
    /// The [`Skeleton::signature`] of the skeleton that made the palette.
    #[must_use]
    pub fn signature(&self) -> u64 {
        self.signature
    }
    /// Whether the palette was made by `skeleton`, so a mesh skinned for
    /// one rig is never drawn with another's joints.
    #[must_use]
    pub fn belongs_to(&self, skeleton: &Skeleton) -> bool {
        self.signature == skeleton.signature
    }
    /// The palette as glam matrices, for a model renderer's joint buffer
    /// ([`crate::rendering::model_renderer::ModelRenderer::prepare`]).
    #[must_use]
    pub fn mat4s(&self) -> Vec<Mat4> {
        self.matrices.iter().map(|m| m.0).collect()
    }
}
impl Skeleton {
    /// A hash of the joints (names, parents, rests): equal for the same
    /// skeleton definition, so meshes and palettes made for one can be
    /// matched to it ([`SkinPalette::belongs_to`]).
    #[must_use]
    pub fn signature(&self) -> u64 {
        self.signature
    }
    pub fn new(joints: Vec<Joint>) -> Result<Self, AnimationError> {
        if joints.is_empty() {
            return Err(error("Skeleton is empty"));
        }
        let mut names = HashSet::new();
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        let mut globals: Vec<Mat4> = Vec::with_capacity(joints.len());
        for (index, joint) in joints.iter().enumerate() {
            if joint.name.is_empty() || !names.insert(&joint.name) || joint.parent.is_some_and(|p| p >= index) {
                return Err(error("Duplicate/empty joint name or invalid parent ordering"));
            }
            joint.name.hash(&mut hash);
            joint.parent.hash(&mut hash);
            let local = joint.rest.matrix()?.0;
            for value in local.to_cols_array() {
                value.to_bits().hash(&mut hash);
            }
            let global = joint.parent.map(|p| globals[p]).unwrap_or(Mat4::IDENTITY) * local;
            if !global.is_finite() || !global.inverse().is_finite() {
                return Err(error("Non-invertible bind transform"));
            }
            globals.push(global);
        }
        Ok(Self {
            joints,
            inverse_bind: globals.into_iter().map(|g| g.inverse()).collect(),
            signature: hash.finish(),
        })
    }
    /// A skeleton whose inverse bind matrices come from the asset (model space to joint space,
    /// one per joint in order) instead of being derived from the rest pose. An importer uses
    /// this when the authored bind pose differs from the node rest transforms.
    pub fn with_inverse_bind(joints: Vec<Joint>, inverse_bind: Vec<TransformMatrix>) -> Result<Self, AnimationError> {
        let mut skeleton = Self::new(joints)?;
        if inverse_bind.len() != skeleton.joints.len()
            || inverse_bind
                .iter()
                .any(|m| !m.0.is_finite() || !m.0.inverse().is_finite())
        {
            return Err(error("Inverse bind matrices must be one invertible matrix per joint"));
        }
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        skeleton.signature.hash(&mut hash);
        for m in &inverse_bind {
            for value in m.0.to_cols_array() {
                value.to_bits().hash(&mut hash);
            }
        }
        skeleton.signature = hash.finish();
        skeleton.inverse_bind = inverse_bind.into_iter().map(|m| m.0).collect();
        Ok(skeleton)
    }
    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }
    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }
    pub fn rest_pose(&self) -> Pose {
        Pose {
            locals: self.joints.iter().map(|j| j.rest).collect(),
            signature: self.signature,
        }
    }
    fn check_pose(&self, pose: &Pose) -> Result<(), AnimationError> {
        if pose.signature != self.signature || pose.locals.len() != self.joints.len() {
            return Err(error("Pose belongs to a different skeleton"));
        }
        Ok(())
    }
    pub fn global_matrices(&self, pose: &Pose) -> Result<Vec<TransformMatrix>, AnimationError> {
        self.check_pose(pose)?;
        let mut result: Vec<TransformMatrix> = Vec::with_capacity(self.joints.len());
        for (joint, local) in self.joints.iter().zip(&pose.locals) {
            let parent = joint.parent.map(|p| result[p]).unwrap_or(TransformMatrix::IDENTITY);
            let global = parent * local.matrix()?;
            if !global.0.is_finite() || !global.0.inverse().is_finite() {
                return Err(error("Invalid global pose transform"));
            }
            result.push(global);
        }
        Ok(result)
    }
    /// Model-space joint globals multiplied by inverse model-space bind globals.
    pub fn skin_palette(&self, pose: &Pose) -> Result<SkinPalette, AnimationError> {
        let matrices: Vec<_> = self
            .global_matrices(pose)?
            .into_iter()
            .zip(&self.inverse_bind)
            .map(|(g, b)| TransformMatrix(g.0 * *b))
            .collect();
        if matrices.iter().any(|m| !m.0.is_finite() || !m.0.inverse().is_finite()) {
            return Err(error("Invalid skin palette transform"));
        }
        Ok(SkinPalette {
            matrices,
            signature: self.signature,
        })
    }
    /// Name/parent based rotation retargeting. Preserve target bind lengths/translations;
    /// source and target local axes must be authored consistently. No arbitrary humanoid solver.
    pub fn retarget_rotations(&self, source: &Self, pose: &Pose) -> Result<Pose, AnimationError> {
        source.check_pose(pose)?;
        let mut target = self.rest_pose();
        for (index, joint) in self.joints.iter().enumerate() {
            let from = source
                .joint_index(&joint.name)
                .ok_or_else(|| error("Missing retarget joint"))?;
            let source_joint = &source.joints[from];
            if joint.parent.map(|p| self.joints[p].name.as_str())
                != source_joint.parent.map(|p| source.joints[p].name.as_str())
            {
                return Err(error("Retarget hierarchy differs"));
            }
            let delta = Quat::from_array(source_joint.rest.rotation).normalize().inverse()
                * Quat::from_array(pose.locals[from].rotation).normalize();
            target.locals[index].rotation = (Quat::from_array(joint.rest.rotation).normalize() * delta)
                .normalize()
                .to_array();
        }
        Ok(target)
    }
}
#[derive(Clone)]
pub struct Pose {
    locals: Vec<JointTransform>,
    signature: u64,
}
impl Pose {
    pub fn local(&self, index: usize) -> Option<JointTransform> {
        self.locals.get(index).copied()
    }
    pub fn set_local(&mut self, index: usize, transform: JointTransform) -> Result<(), AnimationError> {
        if !transform.valid() {
            return Err(error("Invalid pose TRS"));
        }
        *self
            .locals
            .get_mut(index)
            .ok_or_else(|| error("Pose joint out of range"))? = transform;
        Ok(())
    }
    pub fn blend_masked(&mut self, other: &Self, weight: f32, joints: &[usize]) -> Result<(), AnimationError> {
        if self.signature != other.signature
            || !weight.is_finite()
            || !(0.0..=1.0).contains(&weight)
            || joints.iter().any(|j| *j >= self.locals.len())
            || joints.iter().collect::<HashSet<_>>().len() != joints.len()
        {
            return Err(error("Invalid pose blend or joint mask"));
        }
        for &j in joints {
            self.locals[j] = self.locals[j].interpolate(other.locals[j], weight);
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Keyframe {
    pub time: f32,
    pub transform: JointTransform,
}
pub struct JointTrack {
    pub joint: usize,
    pub keys: Vec<Keyframe>,
}
pub struct AnimationClip {
    duration: f32,
    tracks: Vec<JointTrack>,
    signature: u64,
}
#[derive(Clone, Copy)]
pub enum Playback {
    Clamp,
    Repeat,
}
impl AnimationClip {
    pub fn new(skeleton: &Skeleton, duration: f32, tracks: Vec<JointTrack>) -> Result<Self, AnimationError> {
        if !duration.is_finite() || duration <= 0.0 {
            return Err(error("Invalid clip duration"));
        }
        let mut joints = HashSet::new();
        for track in &tracks {
            if track.joint >= skeleton.joints.len() || !joints.insert(track.joint) || track.keys.is_empty() {
                return Err(error("Invalid/duplicate clip track"));
            }
            let mut previous = -1.0;
            for key in &track.keys {
                if !key.time.is_finite()
                    || key.time < 0.0
                    || key.time > duration
                    || key.time <= previous
                    || !key.transform.valid()
                {
                    return Err(error("Invalid or unordered clip key"));
                }
                previous = key.time;
            }
        }
        Ok(Self {
            duration,
            tracks,
            signature: skeleton.signature,
        })
    }
    pub fn duration(&self) -> f32 {
        self.duration
    }
    pub fn tracks(&self) -> &[JointTrack] {
        &self.tracks
    }
    pub fn sample(&self, skeleton: &Skeleton, time: f32, playback: Playback) -> Result<Pose, AnimationError> {
        if self.signature != skeleton.signature || !time.is_finite() {
            return Err(error("Invalid clip sampling skeleton/time"));
        }
        let t = match playback {
            Playback::Clamp => time.clamp(0.0, self.duration),
            Playback::Repeat => time.rem_euclid(self.duration),
        };
        let mut pose = skeleton.rest_pose();
        for track in &self.tracks {
            let first = track.keys[0];
            let last = *track.keys.last().unwrap();
            let value = if t <= first.time {
                first.transform
            } else if t >= last.time {
                last.transform
            } else {
                let pair = track
                    .keys
                    .windows(2)
                    .find(|pair| t >= pair[0].time && t < pair[1].time)
                    .unwrap();
                pair[0]
                    .transform
                    .interpolate(pair[1].transform, (t - pair[0].time) / (pair[1].time - pair[0].time))
            };
            pose.locals[track.joint] = value;
        }
        Ok(pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_and_signatures_are_public_to_games() {
        let m = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(TransformMatrix::from_mat4(m).mat4(), m);
        let skeleton = Skeleton::new(vec![Joint {
            name: "root".into(),
            parent: None,
            rest: JointTransform::default(),
        }])
        .unwrap();
        let palette = skeleton.skin_palette(&skeleton.rest_pose()).unwrap();
        assert_eq!(palette.signature(), skeleton.signature());
    }
    fn chain(length: f32) -> Skeleton {
        Skeleton::new(vec![
            Joint {
                name: "base".into(),
                parent: None,
                rest: JointTransform::default(),
            },
            Joint {
                name: "tip".into(),
                parent: Some(0),
                rest: JointTransform::translated([0.0, length, 0.0]),
            },
        ])
        .unwrap()
    }
    #[test]
    fn hierarchy_bind_palette_and_attachment_transform_agree() {
        let s = chain(1.0);
        let mut pose = s.rest_pose();
        for m in s.skin_palette(&pose).unwrap().matrices() {
            assert!(
                m.transform_point([2.0, 3.0, 4.0])
                    .iter()
                    .zip([2.0, 3.0, 4.0])
                    .all(|(a, b)| (*a - b).abs() < 0.0001)
            );
        }
        pose.set_local(0, JointTransform::rotated_xyz([0.0, 0.0, std::f32::consts::FRAC_PI_2]))
            .unwrap();
        let at = s.global_matrices(&pose).unwrap()[1].transform_point([0.0, 1.0, 0.0]);
        assert!((at[0] + 2.0).abs() < 0.0001 && at[1].abs() < 0.0001);
    }
    #[test]
    fn clips_loop_clamp_and_mask_blend_without_touching_other_joints() {
        let s = chain(1.0);
        let clip = AnimationClip::new(
            &s,
            1.0,
            vec![JointTrack {
                joint: 1,
                keys: vec![
                    Keyframe {
                        time: 0.0,
                        transform: s.joints()[1].rest,
                    },
                    Keyframe {
                        time: 1.0,
                        transform: JointTransform {
                            translation: [2.0, 1.0, 0.0],
                            ..JointTransform::rotated_xyz([0.0, 0.0, 1.0])
                        },
                    },
                ],
            }],
        )
        .unwrap();
        let sample = clip.sample(&s, 1.5, Playback::Repeat).unwrap();
        assert!((sample.local(1).unwrap().translation[0] - 1.0).abs() < 0.0001);
        assert!(
            (clip
                .sample(&s, -0.5, Playback::Repeat)
                .unwrap()
                .local(1)
                .unwrap()
                .translation[0]
                - 1.0)
                .abs()
                < 0.0001
        );
        assert_eq!(
            clip.sample(&s, 2.0, Playback::Clamp)
                .unwrap()
                .local(1)
                .unwrap()
                .translation[0],
            2.0
        );
        let mut pose = s.rest_pose();
        pose.blend_masked(&sample, 0.5, &[1]).unwrap();
        assert_eq!(pose.local(0).unwrap().translation, [0.0; 3]);
        assert!((pose.local(1).unwrap().translation[0] - 0.5).abs() < 0.0001);
        assert!((Quat::from_array(pose.local(1).unwrap().rotation).length() - 1.0).abs() < 0.0001);
        assert!(pose.blend_masked(&sample, 0.5, &[1, 1]).is_err());
    }
    #[test]
    fn retargeting_preserves_target_lengths_and_rejects_wrong_pose() {
        let source = chain(1.0);
        let target = chain(2.0);
        let mut pose = source.rest_pose();
        pose.set_local(0, JointTransform::rotated_xyz([0.0, 0.0, std::f32::consts::FRAC_PI_2]))
            .unwrap();
        assert!(target.global_matrices(&pose).is_err());
        let mapped = target.retarget_rotations(&source, &pose).unwrap();
        assert_eq!(mapped.local(1).unwrap().translation, [0.0, 2.0, 0.0]);
        let tip = target.global_matrices(&mapped).unwrap()[1].transform_point([0.0; 3]);
        assert!((tip[0] + 2.0).abs() < 0.0001);
    }
    #[test]
    fn malformed_skeletons_keys_and_samples_return_errors() {
        let s = chain(1.0);
        assert!(
            Skeleton::new(vec![Joint {
                name: "loop".into(),
                parent: Some(0),
                rest: JointTransform::default()
            }])
            .is_err()
        );
        let bad = JointTransform {
            rotation: [0.0; 4],
            ..Default::default()
        };
        assert!(bad.matrix().is_err());
        let keys = vec![
            Keyframe {
                time: 0.5,
                transform: JointTransform::default()
            };
            2
        ];
        assert!(AnimationClip::new(&s, 1.0, vec![JointTrack { joint: 0, keys }]).is_err());
        let clip = AnimationClip::new(&s, 1.0, vec![]).unwrap();
        assert!(clip.sample(&s, f32::NAN, Playback::Clamp).is_err());
        assert!(s.rest_pose().set_local(99, JointTransform::default()).is_err());
    }
    #[test]
    fn opposite_quaternion_signs_interpolate_the_same_orientation() {
        let s = chain(1.0);
        let q = JointTransform::rotated_xyz([0.0, 0.8, 0.0]);
        let opposite = JointTransform {
            rotation: q.rotation.map(|v| -v),
            ..q
        };
        let clip = AnimationClip::new(
            &s,
            1.0,
            vec![JointTrack {
                joint: 0,
                keys: vec![
                    Keyframe {
                        time: 0.0,
                        transform: q,
                    },
                    Keyframe {
                        time: 1.0,
                        transform: opposite,
                    },
                ],
            }],
        )
        .unwrap();
        let pose = clip.sample(&s, 0.5, Playback::Clamp).unwrap();
        let point = s.global_matrices(&pose).unwrap()[0].transform_point([0.0, 0.0, 1.0]);
        let expected = q.matrix().unwrap().transform_point([0.0, 0.0, 1.0]);
        assert!(Vec3::from_array(point).distance(Vec3::from_array(expected)) < 0.0001);
    }
}
