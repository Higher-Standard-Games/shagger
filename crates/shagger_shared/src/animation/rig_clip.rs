//! Port of SHAG `src/engine/animation/RigClip.ts`: a skeleton clip read
//! straight from a glTF binary (GLB): the node hierarchy and one animation,
//! sampled into world-space joint positions and rotations. No meshes, no
//! scene: a pose is plain numbers, so the same clip drives sprites in the
//! game and pictures in command-line tools.
//!
//! Made for Mixamo clips exported without a skin (one node per bone, named
//! `mixamorig:<Bone>`), but any GLB whose animation targets nodes works.
//! Joints are found by name with or without a `prefix:`.
//!
//! Space: the clip's own (glTF: Y up, the character faces +Z, metres for
//! Mixamo). `in_place` removes the hips' travel across the ground, so a walk
//! stays on the spot and the game moves the character.
//!
//! What changed:
//! - Errors (the TypeScript's throws, and a read past the binary chunk,
//!   where a `DataView` throws) are [`RigClipError`]s.
//! - Poses are `f32`, as the TypeScript's `Float32Array`s, and every value
//!   is computed in `f64` and stored as the typed arrays store it, so a pose
//!   matches V8's bit for bit. The scratch arrays are made per call, so
//!   sampling takes `&self`.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::json::{self, Value};

/// `Vec3`.
pub type Vec3 = [f64; 3];
/// `Quat`: x, y, z, w.
pub type Quat = [f64; 4];

/// `RigPose`: one sampled pose, per joint a world position (xyz) and
/// rotation (xyzw).
#[derive(Debug, Clone, PartialEq)]
pub struct RigPose {
    pub positions: Vec<f32>,
    pub rotations: Vec<f32>,
}

/// What reading a clip can fail with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigClipError(pub String);

impl std::fmt::Display for RigClipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RigClipError {}

fn error(message: impl Into<String>) -> RigClipError {
    RigClipError(message.into())
}

/// Which animation to read: by index or by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigAnimation<'a> {
    Index(usize),
    Name(&'a str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelPath {
    Translation,
    Rotation,
    /// `scale`, and any other path (the TypeScript writes those to the
    /// scales too).
    Scale,
}

#[derive(Debug, Clone)]
struct Channel {
    node: usize,
    path: ChannelPath,
    times: Vec<f32>,
    values: Vec<f32>,
    step: bool,
}

/// `RigClip`.
#[derive(Debug, Clone)]
pub struct RigClip {
    /// Joint (node) names, as in the file.
    pub names: Vec<String>,
    pub duration: f64,
    /// Remove the hips' horizontal travel (a walk stays on the spot).
    pub in_place: bool,
    parents: Vec<i64>,
    /// Nodes in an order where every parent comes before its children.
    order: Vec<usize>,
    rest_t: Vec<f32>,
    rest_r: Vec<f32>,
    rest_s: Vec<f32>,
    channels: Vec<Channel>,
    by_name: HashMap<String, usize>,
    hips: i64,
    /// `RigPoseTools`' joints, looked up once per clip (its `WeakMap`).
    pub(crate) relax: OnceLock<Option<crate::animation::rig_pose_tools::RelaxJoints>>,
}

fn numbers(v: Option<&Value>) -> Option<Vec<f64>> {
    v.and_then(Value::as_array)
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn index(v: Option<&Value>) -> Option<usize> {
    v.and_then(Value::as_f64).map(|x| x as usize)
}

/// `Float32Array.set(values, at)` from JavaScript numbers.
#[allow(clippy::cast_possible_truncation)]
fn set_f32(out: &mut [f32], values: &[f64], at: usize) {
    for (k, v) in values.iter().enumerate() {
        out[at + k] = *v as f32;
    }
}

impl RigClip {
    /// `RigClip.animationNames`: the animation names in a GLB, in file
    /// order.
    ///
    /// # Errors
    /// Not a GLB, or one without its JSON or binary chunk.
    pub fn animation_names(bytes: &[u8]) -> Result<Vec<String>, RigClipError> {
        let (json, _) = read_glb(bytes)?;
        Ok(json
            .get("animations")
            .and_then(Value::as_array)
            .unwrap_or(&[])
            .iter()
            .enumerate()
            .map(|(i, a)| {
                a.get("name")
                    .and_then(Value::as_str)
                    .map_or_else(|| format!("animation{i}"), str::to_owned)
            })
            .collect())
    }

    /// `new RigClip(bytes, animation)`.
    ///
    /// # Errors
    /// Not a GLB, no such animation, or an accessor reading past the binary
    /// chunk.
    #[allow(clippy::too_many_lines, clippy::cast_possible_wrap)]
    pub fn new(bytes: &[u8], animation: RigAnimation<'_>) -> Result<Self, RigClipError> {
        let (json, bin) = read_glb(bytes)?;
        let nodes = json.get("nodes").and_then(Value::as_array).unwrap_or(&[]);
        let n = nodes.len();
        let names: Vec<String> = nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                node.get("name")
                    .and_then(Value::as_str)
                    .map_or_else(|| format!("node{i}"), str::to_owned)
            })
            .collect();
        let children: Vec<Vec<usize>> = nodes
            .iter()
            .map(|node| {
                node.get("children")
                    .and_then(Value::as_array)
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|c| index(Some(c)))
                    .collect()
            })
            .collect();
        let mut parents = vec![-1i64; n];
        for (i, list) in children.iter().enumerate() {
            for &child in list {
                if child < n {
                    parents[child] = i as i64;
                }
            }
        }
        let mut order = Vec::new();
        fn visit(i: usize, children: &[Vec<usize>], order: &mut Vec<usize>) {
            order.push(i);
            for &child in &children[i] {
                if child < children.len() {
                    visit(child, children, order);
                }
            }
        }
        for (i, parent) in parents.iter().enumerate() {
            if *parent < 0 {
                visit(i, &children, &mut order);
            }
        }
        let mut rest_t = vec![0.0f32; n * 3];
        let mut rest_r = vec![0.0f32; n * 4];
        let mut rest_s = vec![1.0f32; n * 3];
        for (i, node) in nodes.iter().enumerate() {
            set_f32(
                &mut rest_t,
                &numbers(node.get("translation")).unwrap_or_else(|| vec![0.0, 0.0, 0.0]),
                i * 3,
            );
            set_f32(
                &mut rest_r,
                &numbers(node.get("rotation")).unwrap_or_else(|| vec![0.0, 0.0, 0.0, 1.0]),
                i * 4,
            );
            set_f32(
                &mut rest_s,
                &numbers(node.get("scale")).unwrap_or_else(|| vec![1.0, 1.0, 1.0]),
                i * 3,
            );
        }
        let mut by_name = HashMap::new();
        for (i, name) in names.iter().enumerate() {
            by_name.insert(name.clone(), i);
            let bare = name.rfind(':').map_or(name.as_str(), |at| &name[at + 1..]);
            by_name.entry(bare.to_owned()).or_insert(i);
        }
        let animations = json.get("animations").and_then(Value::as_array).unwrap_or(&[]);
        let anim = match animation {
            RigAnimation::Index(i) => animations.get(i),
            RigAnimation::Name(name) => animations
                .iter()
                .find(|a| a.get("name").and_then(Value::as_str) == Some(name)),
        };
        let Some(anim) = anim else {
            let what = match animation {
                RigAnimation::Index(i) => i.to_string(),
                RigAnimation::Name(name) => name.to_owned(),
            };
            return Err(error(format!("RigClip: no animation {what} in the file")));
        };
        let accessors = json.get("accessors").and_then(Value::as_array).unwrap_or(&[]);
        let views = json.get("bufferViews").and_then(Value::as_array).unwrap_or(&[]);
        let samplers = anim.get("samplers").and_then(Value::as_array).unwrap_or(&[]);
        let mut channels = Vec::new();
        for c in anim.get("channels").and_then(Value::as_array).unwrap_or(&[]) {
            let target = c.get("target");
            let node = index(target.and_then(|t| t.get("node")));
            let path = target.and_then(|t| t.get("path")).and_then(Value::as_str).unwrap_or("");
            let Some(node) = node else { continue };
            if path == "weights" {
                continue;
            }
            let sampler = index(c.get("sampler"))
                .and_then(|i| samplers.get(i))
                .ok_or_else(|| error("RigClip: a channel without its sampler"))?;
            let accessor = |key: &str| {
                index(sampler.get(key))
                    .and_then(|i| accessors.get(i))
                    .ok_or_else(|| error("RigClip: a sampler without its accessor"))
            };
            let times = read_floats(bin, accessor("input")?, views)?;
            let mut values = read_floats(bin, accessor("output")?, views)?;
            let path = match path {
                "translation" => ChannelPath::Translation,
                "rotation" => ChannelPath::Rotation,
                _ => ChannelPath::Scale,
            };
            let width = if path == ChannelPath::Rotation { 4 } else { 3 };
            let interpolation = sampler.get("interpolation").and_then(Value::as_str);
            if interpolation == Some("CUBICSPLINE") {
                // Keep the values, drop the tangents (in, value, out per key).
                let mut kept = vec![0.0f32; times.len() * width];
                for k in 0..times.len() {
                    let from = (k * 3 + 1) * width;
                    for j in 0..width {
                        kept[k * width + j] = values.get(from + j).copied().unwrap_or(0.0);
                    }
                }
                values = kept;
            }
            channels.push(Channel {
                node,
                path,
                times,
                values,
                step: interpolation == Some("STEP"),
            });
        }
        let mut duration = 1e-3;
        for c in &channels {
            let last = c.times.last().map_or(0.0, |&t| f64::from(t));
            duration = crate::js::js_max(duration, last);
        }
        let mut clip = Self {
            names,
            duration,
            in_place: true,
            parents,
            order,
            rest_t,
            rest_r,
            rest_s,
            channels,
            by_name,
            hips: -1,
            relax: OnceLock::new(),
        };
        clip.hips = clip.joint("Hips");
        Ok(clip)
    }

    /// `jointCount`.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.names.len()
    }

    /// `joint`: a joint's index by name (`Hips` finds `mixamorig:Hips`), or
    /// -1.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn joint(&self, name: &str) -> i64 {
        self.by_name.get(name).map_or(-1, |&i| i as i64)
    }

    /// `parent`: a joint's parent, or -1.
    #[must_use]
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    pub fn parent(&self, joint: i64) -> i64 {
        if joint >= 0 {
            self.parents.get(joint as usize).copied().unwrap_or(-1)
        } else {
            -1
        }
    }

    /// `subtree`: a joint and everything below it.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn subtree(&self, joint: i64) -> Vec<usize> {
        let mut out = Vec::new();
        if joint < 0 {
            return out;
        }
        let mut in_tree = vec![false; self.names.len()];
        for &i in &self.order {
            let parent = self.parents[i];
            if i as i64 == joint || (parent >= 0 && in_tree[parent as usize]) {
                in_tree[i] = true;
                out.push(i);
            }
        }
        out
    }

    /// `createPose`: a new, empty pose for this clip.
    #[must_use]
    pub fn create_pose(&self) -> RigPose {
        RigPose {
            positions: vec![0.0; self.joint_count() * 3],
            rotations: vec![0.0; self.joint_count() * 4],
        }
    }

    /// `sample`: the pose at `time` seconds (wrapped to the clip's length)
    /// into `out`.
    pub fn sample(&self, time: f64, out: &mut RigPose) {
        self.evaluate(time, true, out);
    }

    /// `rest`: the skeleton's rest pose (the file's node transforms, no
    /// animation).
    pub fn rest(&self, out: &mut RigPose) {
        self.evaluate(0.0, false, out);
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn evaluate(&self, time: f64, animate: bool, out: &mut RigPose) {
        let t = ((time % self.duration) + self.duration) % self.duration;
        let mut lt = self.rest_t.clone();
        let mut lr = self.rest_r.clone();
        let mut ls = self.rest_s.clone();
        if animate {
            for c in &self.channels {
                let width = if c.path == ChannelPath::Rotation { 4 } else { 3 };
                let target = match c.path {
                    ChannelPath::Translation => &mut lt,
                    ChannelPath::Rotation => &mut lr,
                    ChannelPath::Scale => &mut ls,
                };
                // Writes past a typed array's end are dropped.
                if (c.node + 1) * width <= target.len() {
                    sample_channel(c, t, width, target, c.node * width);
                }
            }
        }
        let p_out = &mut out.positions;
        let r_out = &mut out.rotations;
        let mut s = vec![0.0f32; self.names.len() * 3];
        let mut v: Vec3 = [0.0; 3];
        for &i in &self.order {
            let p = self.parents[i];
            if p < 0 {
                p_out[i * 3..i * 3 + 3].copy_from_slice(&lt[i * 3..i * 3 + 3]);
                r_out[i * 4..i * 4 + 4].copy_from_slice(&lr[i * 4..i * 4 + 4]);
                s[i * 3..i * 3 + 3].copy_from_slice(&ls[i * 3..i * 3 + 3]);
                continue;
            }
            let p = p as usize;
            // World = parent * local (translation scaled and rotated by the
            // parent).
            v[0] = f64::from(lt[i * 3]) * f64::from(s[p * 3]);
            v[1] = f64::from(lt[i * 3 + 1]) * f64::from(s[p * 3 + 1]);
            v[2] = f64::from(lt[i * 3 + 2]) * f64::from(s[p * 3 + 2]);
            let q: Quat = std::array::from_fn(|k| f64::from(r_out[p * 4 + k]));
            v = rotate(&q, &v);
            for k in 0..3 {
                p_out[i * 3 + k] = (f64::from(p_out[p * 3 + k]) + v[k]) as f32;
            }
            let local: Quat = std::array::from_fn(|k| f64::from(lr[i * 4 + k]));
            let m = multiply(&q, &local);
            for k in 0..4 {
                r_out[i * 4 + k] = m[k] as f32;
            }
            for k in 0..3 {
                s[i * 3 + k] = (f64::from(s[p * 3 + k]) * f64::from(ls[i * 3 + k])) as f32;
            }
        }
        if self.in_place && self.hips >= 0 {
            let hips = self.hips as usize;
            let dx = f64::from(p_out[hips * 3]);
            let dz = f64::from(p_out[hips * 3 + 2]);
            for i in 0..self.joint_count() {
                p_out[i * 3] = (f64::from(p_out[i * 3]) - dx) as f32;
                p_out[i * 3 + 2] = (f64::from(p_out[i * 3 + 2]) - dz) as f32;
            }
        }
    }
}

/// `rotate`: `v` turned by the unit quaternion `q`.
#[must_use]
pub fn rotate(q: &[f64], v: &[f64]) -> Vec3 {
    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    let (vx, vy, vz) = (v[0], v[1], v[2]);
    // t = 2 * cross(q.xyz, v); v' = v + w t + cross(q.xyz, t)
    let tx = 2.0 * (qy * vz - qz * vy);
    let ty = 2.0 * (qz * vx - qx * vz);
    let tz = 2.0 * (qx * vy - qy * vx);
    [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]
}

/// `rotate` with `q` read from an `f32` pose.
#[must_use]
pub fn rotate32(q: &[f32], v: &[f64]) -> Vec3 {
    rotate(&[f64::from(q[0]), f64::from(q[1]), f64::from(q[2]), f64::from(q[3])], v)
}

/// `multiply`: the quaternion product `a * b`.
#[must_use]
pub fn multiply(a: &[f64], b: &[f64]) -> Quat {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[allow(clippy::cast_possible_truncation)]
fn sample_channel(c: &Channel, t: f64, width: usize, out: &mut [f32], at: usize) {
    let (times, values) = (&c.times, &c.values);
    // A typed array read past its end is undefined: NaN once stored.
    let value = |i: usize| values.get(i).map_or(f64::NAN, |&v| f64::from(v));
    let Some(last) = times.len().checked_sub(1) else {
        return;
    };
    if t <= f64::from(times[0]) || last == 0 {
        for k in 0..width {
            out[at + k] = value(k) as f32;
        }
        return;
    }
    if t >= f64::from(times[last]) {
        for k in 0..width {
            out[at + k] = value(last * width + k) as f32;
        }
        return;
    }
    let mut lo = 0;
    let mut hi = last;
    while hi - lo > 1 {
        let mid = (lo + hi) >> 1;
        if f64::from(times[mid]) <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let f = if c.step {
        0.0
    } else {
        (t - f64::from(times[lo])) / crate::js::js_max(1e-6, f64::from(times[hi]) - f64::from(times[lo]))
    };
    let a = lo * width;
    let b = hi * width;
    if width == 4 {
        // Normalised lerp along the shorter arc: close enough to slerp
        // between keys.
        let dot = value(a) * value(b)
            + value(a + 1) * value(b + 1)
            + value(a + 2) * value(b + 2)
            + value(a + 3) * value(b + 3);
        let s = if dot < 0.0 { -1.0 } else { 1.0 };
        let mut len = 0.0;
        for k in 0..4 {
            let x = value(a + k) * (1.0 - f) + value(b + k) * f * s;
            out[at + k] = x as f32;
            len += x * x;
        }
        len = len.sqrt();
        if len == 0.0 || len.is_nan() {
            len = 1.0;
        }
        for k in 0..4 {
            out[at + k] = (f64::from(out[at + k]) / len) as f32;
        }
    } else {
        for k in 0..width {
            out[at + k] = (value(a + k) * (1.0 - f) + value(b + k) * f) as f32;
        }
    }
}

/// `COMPONENTS`.
fn components(kind: &str) -> usize {
    match kind {
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => 1,
    }
}

fn read_glb(bytes: &[u8]) -> Result<(Value, &[u8]), RigClipError> {
    let u32_at = |at: usize| -> Option<u32> {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    if u32_at(0) != Some(0x4654_6c67) {
        return Err(error("RigClip: not a GLB file"));
    }
    let mut offset = 12;
    let mut json = None;
    let mut bin = None;
    while offset + 8 <= bytes.len() {
        let length = u32_at(offset).unwrap_or(0) as usize;
        let kind = u32_at(offset + 4).unwrap_or(0);
        let start = offset + 8;
        let chunk = bytes
            .get(start..start + length)
            .ok_or_else(|| error("RigClip: a chunk past the end of the file"))?;
        if kind == 0x4e4f_534a {
            let text = String::from_utf8_lossy(chunk);
            json = Some(json::parse(&text).map_err(|e| error(format!("RigClip: bad JSON: {}", e.message)))?);
        } else if kind == 0x004e_4942 {
            bin = Some(chunk);
        }
        offset = start + length;
    }
    match (json, bin) {
        (Some(json), Some(bin)) => Ok((json, bin)),
        _ => Err(error("RigClip: GLB without JSON or binary chunk")),
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn read_floats(bin: &[u8], accessor: &Value, views: &[Value]) -> Result<Vec<f32>, RigClipError> {
    let width = components(accessor.get("type").and_then(Value::as_str).unwrap_or(""));
    let count = index(accessor.get("count")).unwrap_or(0);
    let mut out = vec![0.0f32; count * width];
    let Some(view) = index(accessor.get("bufferView")) else {
        return Ok(out);
    };
    let bv = views.get(view).ok_or_else(|| error("RigClip: no such buffer view"))?;
    let base = index(bv.get("byteOffset")).unwrap_or(0) + index(accessor.get("byteOffset")).unwrap_or(0);
    let kind = accessor.get("componentType").and_then(Value::as_f64).unwrap_or(0.0);
    let size = if kind == 5126.0 {
        4
    } else if kind == 5123.0 || kind == 5122.0 {
        2
    } else {
        1
    };
    let stride = index(bv.get("byteStride")).unwrap_or(width * size);
    let past = || error("RigClip: an accessor reads past the binary chunk");
    for i in 0..count {
        for k in 0..width {
            let at = base + i * stride + k * size;
            let b = bin.get(at..at + size).ok_or_else(past)?;
            let x = if kind == 5126.0 {
                f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            } else if kind == 5123.0 {
                f64::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0
            } else if kind == 5122.0 {
                crate::js::js_max(-1.0, f64::from(i16::from_le_bytes([b[0], b[1]])) / 32767.0)
            } else if kind == 5121.0 {
                f64::from(b[0]) / 255.0
            } else {
                crate::js::js_max(-1.0, f64::from(b[0] as i8) / 127.0)
            };
            out[i * width + k] = x as f32;
        }
    }
    Ok(out)
}
