//! Rig clips to and from binary glTF, for [`super::rig`].
//!
//! No SHAG source. Moved from SHAGR's `gltf_clips` (Higher Standard Games,
//! MIT, at 1778cc4), unchanged but for this header and the module paths.
//! Its own note follows.
//!
//! Skeletal clip interchange through binary glTF 2.0 (GLB), so clips authored in a DCC tool can
//! replace code-built ones. Written from the Khronos glTF 2.0 specification; no third-party
//! loader code is copied or adapted.
//!
//! Scope: one node per joint (matched by name), translation/rotation/scale channels with float
//! accessors, LINEAR and STEP samplers (CUBICSPLINE keeps the value element and plays linearly).
//! The writer stores each clip's duration in the animation `extras` because glTF has none; the
//! reader falls back to the last key time. Meshes, materials and morph targets are ignored.
use super::rig::{AnimationClip, AnimationError, JointTrack, JointTransform, Keyframe, Skeleton};
use glam::{Mat4, Quat, Vec3};
use serde_json::{Value, json};

const GLB_MAGIC: u32 = 0x4654_6C67;
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;
const FLOAT: u64 = 5126;

fn error(message: impl Into<String>) -> AnimationError {
    AnimationError(message.into())
}

/// Binary buffer under construction: each accessor gets its own 4-byte aligned buffer view.
#[derive(Default)]
struct Buffers {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}
impl Buffers {
    /// Pushes `values` grouped in `width` floats as one accessor and returns its index.
    fn floats(&mut self, values: &[f32], width: usize, kind: &str, bounds: bool) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        for v in values {
            self.bin.extend_from_slice(&v.to_le_bytes());
        }
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": values.len() * 4,
        }));
        let mut accessor = json!({
            "bufferView": self.views.len() - 1,
            "componentType": FLOAT,
            "count": values.len() / width,
            "type": kind,
        });
        if bounds {
            let (min, max) = values
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
            accessor["min"] = json!([min]);
            accessor["max"] = json!([max]);
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }
}

/// Writes `skeleton` (as a node hierarchy and skin) and `clips` (as named animations) to GLB.
/// Every track keys translation and rotation, plus scale when any key is not unit scale.
pub fn write_glb(skeleton: &Skeleton, clips: &[(&str, &AnimationClip)]) -> Result<Vec<u8>, AnimationError> {
    let joints = skeleton.joints();
    let mut nodes: Vec<Value> = joints
        .iter()
        .map(|j| {
            json!({
                "name": j.name,
                "translation": j.rest.translation,
                "rotation": j.rest.rotation,
                "scale": j.rest.scale,
            })
        })
        .collect();
    for (index, joint) in joints.iter().enumerate() {
        if let Some(parent) = joint.parent {
            let children = nodes[parent]
                .as_object_mut()
                .unwrap()
                .entry("children")
                .or_insert_with(|| json!([]));
            children.as_array_mut().unwrap().push(json!(index));
        }
    }
    let roots: Vec<usize> = (0..joints.len()).filter(|i| joints[*i].parent.is_none()).collect();
    let mut buffers = Buffers::default();
    // Inverse bind matrices from the rest pose, column-major as glTF expects.
    let mut globals: Vec<Mat4> = Vec::with_capacity(joints.len());
    let mut inverse_bind = Vec::with_capacity(joints.len() * 16);
    for joint in joints {
        let local = Mat4::from_scale_rotation_translation(
            Vec3::from_array(joint.rest.scale),
            Quat::from_array(joint.rest.rotation).normalize(),
            Vec3::from_array(joint.rest.translation),
        );
        let global = joint.parent.map_or(local, |p| globals[p] * local);
        globals.push(global);
        inverse_bind.extend_from_slice(&global.inverse().to_cols_array());
    }
    let bind = buffers.floats(&inverse_bind, 16, "MAT4", false);
    let mut animations = Vec::new();
    for (name, clip) in clips {
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        for track in clip.tracks() {
            if track.joint >= joints.len() {
                return Err(error("Clip track outside the skeleton"));
            }
            let times: Vec<f32> = track.keys.iter().map(|k| k.time).collect();
            let input = buffers.floats(&times, 1, "SCALAR", true);
            let scaled = track.keys.iter().any(|k| k.transform.scale != [1.0; 3]);
            let mut paths = vec!["translation", "rotation"];
            if scaled {
                paths.push("scale");
            }
            for path in paths {
                let (values, width, kind): (Vec<f32>, usize, &str) = match path {
                    "translation" => (
                        track.keys.iter().flat_map(|k| k.transform.translation).collect(),
                        3,
                        "VEC3",
                    ),
                    "rotation" => (
                        track.keys.iter().flat_map(|k| k.transform.rotation).collect(),
                        4,
                        "VEC4",
                    ),
                    _ => (track.keys.iter().flat_map(|k| k.transform.scale).collect(), 3, "VEC3"),
                };
                let output = buffers.floats(&values, width, kind, false);
                samplers.push(json!({"input": input, "output": output, "interpolation": "LINEAR"}));
                channels.push(json!({
                    "sampler": samplers.len() - 1,
                    "target": {"node": track.joint, "path": path},
                }));
            }
        }
        animations.push(json!({
            "name": name,
            "samplers": samplers,
            "channels": channels,
            "extras": {"duration": clip.duration()},
        }));
    }
    let document = json!({
        "asset": {"version": "2.0", "generator": "SHAGR gltf_clips"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": nodes,
        "skins": [{"joints": (0..joints.len()).collect::<Vec<_>>(), "inverseBindMatrices": bind}],
        "animations": animations,
        "buffers": [{"byteLength": buffers.bin.len()}],
        "bufferViews": buffers.views,
        "accessors": buffers.accessors,
    });
    pack_glb(&document, buffers.bin)
}

/// Packs a glTF JSON document and its binary buffer into a GLB container.
pub fn pack_glb(document: &Value, mut bin: Vec<u8>) -> Result<Vec<u8>, AnimationError> {
    let mut text = serde_json::to_vec(document).map_err(|e| error(e.to_string()))?;
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    for word in [GLB_MAGIC, 2, total as u32, text.len() as u32, CHUNK_JSON] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.extend_from_slice(&text);
    for word in [bin.len() as u32, CHUNK_BIN] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.extend_from_slice(&bin);
    Ok(out)
}

fn word(bytes: &[u8], at: usize) -> Result<u32, AnimationError> {
    bytes
        .get(at..at + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| error("Truncated GLB"))
}
/// A glTF index field of `value` (`"mesh"`, `"skin"`), or an error naming it.
pub fn index(value: &Value, key: &str) -> Result<usize, AnimationError> {
    value[key]
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| error(format!("Missing glTF index {key}")))
}
/// The JSON document and binary chunk of a GLB container.
pub fn parse_glb(bytes: &[u8]) -> Result<(Value, &[u8]), AnimationError> {
    if word(bytes, 0)? != GLB_MAGIC || word(bytes, 4)? != 2 {
        return Err(error("Not a glTF 2.0 binary"));
    }
    let json_len = word(bytes, 12)? as usize;
    if word(bytes, 16)? != CHUNK_JSON {
        return Err(error("GLB must start with a JSON chunk"));
    }
    let text = bytes
        .get(20..20 + json_len)
        .ok_or_else(|| error("Truncated GLB JSON"))?;
    let document: Value = serde_json::from_slice(text).map_err(|e| error(e.to_string()))?;
    let bin_at = 20 + json_len;
    let bin = if bytes.len() >= bin_at + 8 && word(bytes, bin_at + 4)? == CHUNK_BIN {
        let len = word(bytes, bin_at)? as usize;
        bytes
            .get(bin_at + 8..bin_at + 8 + len)
            .ok_or_else(|| error("Truncated GLB BIN"))?
    } else {
        &[][..]
    };
    Ok((document, bin))
}
/// Reads any dense accessor as rows of floats: integer components are converted, and
/// normalized ones mapped to 0..1 (or -1..1) as the specification defines. Sparse accessors,
/// external buffers and unknown element types are rejected.
pub fn read_accessor(document: &Value, bin: &[u8], accessor: usize) -> Result<Vec<Vec<f32>>, AnimationError> {
    let a = &document["accessors"][accessor];
    if a.is_null() {
        return Err(error(format!("Missing glTF accessor {accessor}")));
    }
    if !a["sparse"].is_null() {
        return Err(error("Sparse glTF accessors are not supported"));
    }
    let width = match a["type"].as_str().unwrap_or_default() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" | "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        other => return Err(error(format!("Unknown glTF accessor type {other}"))),
    };
    let component = a["componentType"].as_u64().unwrap_or(0);
    let (size, normalized) = (
        match component {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(error(format!("Unknown glTF component type {other}"))),
        },
        a["normalized"].as_bool().unwrap_or(false),
    );
    let count = index(a, "count")?;
    let Some(view_index) = a["bufferView"].as_u64() else {
        return Ok(vec![vec![0.0; width]; count]);
    };
    let view = &document["bufferViews"][view_index as usize];
    if view["buffer"].as_u64().unwrap_or(0) != 0 {
        return Err(error("Only the GLB binary buffer is supported"));
    }
    let start = view["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"].as_u64().map_or(width * size, |s| s as usize);
    let read = |at: usize| -> Result<f32, AnimationError> {
        let bytes = bin
            .get(at..at + size)
            .ok_or_else(|| error("Truncated GLB accessor data"))?;
        Ok(match component {
            5120 => {
                let v = f32::from(bytes[0] as i8);
                if normalized { (v / 127.0).max(-1.0) } else { v }
            }
            5121 => {
                let v = f32::from(bytes[0]);
                if normalized { v / 255.0 } else { v }
            }
            5122 => {
                let v = f32::from(i16::from_le_bytes([bytes[0], bytes[1]]));
                if normalized { (v / 32767.0).max(-1.0) } else { v }
            }
            5123 => {
                let v = f32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
                if normalized { v / 65535.0 } else { v }
            }
            5125 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
            _ => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        })
    };
    (0..count)
        .map(|row| (0..width).map(|c| read(start + row * stride + c * size)).collect())
        .collect()
}
/// Reads a float accessor as rows of `width` floats (animation samplers).
fn read_floats(document: &Value, bin: &[u8], accessor: usize, width: usize) -> Result<Vec<Vec<f32>>, AnimationError> {
    if document["accessors"][accessor]["componentType"].as_u64() != Some(FLOAT) {
        return Err(error("Only float glTF animation accessors are supported"));
    }
    let rows = read_accessor(document, bin, accessor)?;
    if rows.iter().any(|r| r.len() != width) {
        return Err(error("glTF animation accessor has the wrong element type"));
    }
    Ok(rows)
}
/// Value of one channel at `time` by linear (or step) interpolation of its keys.
fn channel_at(times: &[f32], values: &[Vec<f32>], step: bool, rotation: bool, time: f32) -> Vec<f32> {
    if time <= times[0] {
        return values[0].clone();
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return values[last].clone();
    }
    let i = times.windows(2).position(|w| time >= w[0] && time < w[1]).unwrap_or(0);
    if step {
        return values[i].clone();
    }
    let t = (time - times[i]) / (times[i + 1] - times[i]);
    if rotation {
        let a = Quat::from_slice(&values[i]).normalize();
        let b = Quat::from_slice(&values[i + 1]).normalize();
        a.slerp(b, t).normalize().to_array().to_vec()
    } else {
        values[i]
            .iter()
            .zip(&values[i + 1])
            .map(|(a, b)| a + (b - a) * t)
            .collect()
    }
}
struct Channel {
    path: String,
    times: Vec<f32>,
    values: Vec<Vec<f32>>,
    step: bool,
}

/// Reads every animation in a GLB as a clip for `skeleton`, matching glTF nodes to joints by
/// name. Channels on unknown nodes are skipped; a joint's channels are merged into full TRS keys
/// at the union of their times, with the rest transform for missing paths.
pub fn read_glb(bytes: &[u8], skeleton: &Skeleton) -> Result<Vec<(String, AnimationClip)>, AnimationError> {
    let (document, bin) = parse_glb(bytes)?;
    read_animations(&document, bin, skeleton)
}
/// Every animation of an already parsed document as clips for `skeleton` (see `read_glb`).
pub fn read_animations(
    document: &Value,
    bin: &[u8],
    skeleton: &Skeleton,
) -> Result<Vec<(String, AnimationClip)>, AnimationError> {
    let nodes = document["nodes"].as_array().cloned().unwrap_or_default();
    let mut clips = Vec::new();
    for (number, animation) in document["animations"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        let name = animation["name"]
            .as_str()
            .map_or_else(|| format!("animation_{number}"), str::to_owned);
        let samplers = animation["samplers"].as_array().cloned().unwrap_or_default();
        let mut by_joint: Vec<Vec<Channel>> = (0..skeleton.joints().len()).map(|_| Vec::new()).collect();
        for channel in animation["channels"].as_array().cloned().unwrap_or_default() {
            let target = &channel["target"];
            let Some(node) = target["node"].as_u64().and_then(|n| nodes.get(n as usize)) else {
                continue;
            };
            let Some(joint) = node["name"].as_str().and_then(|n| skeleton.joint_index(n)) else {
                continue;
            };
            let path = target["path"].as_str().unwrap_or_default().to_owned();
            let width = match path.as_str() {
                "translation" | "scale" => 3,
                "rotation" => 4,
                _ => continue,
            };
            let sampler = samplers
                .get(index(&channel, "sampler")?)
                .ok_or_else(|| error("Missing glTF sampler"))?;
            let times: Vec<f32> = read_floats(document, bin, index(sampler, "input")?, 1)?
                .into_iter()
                .map(|row| row[0])
                .collect();
            let mut values = read_floats(document, bin, index(sampler, "output")?, width)?;
            let interpolation = sampler["interpolation"].as_str().unwrap_or("LINEAR");
            if interpolation == "CUBICSPLINE" {
                // In-tangent, value, out-tangent per key: keep the value.
                values = values.chunks(3).filter_map(|c| c.get(1).cloned()).collect();
            }
            if times.is_empty() || times.len() != values.len() {
                return Err(error("glTF sampler input/output mismatch"));
            }
            by_joint[joint].push(Channel {
                path,
                times,
                values,
                step: interpolation == "STEP",
            });
        }
        let mut tracks = Vec::new();
        let mut last_time: f32 = 0.0;
        for (joint, channels) in by_joint.iter().enumerate() {
            if channels.is_empty() {
                continue;
            }
            let mut times: Vec<f32> = channels.iter().flat_map(|c| c.times.iter().copied()).collect();
            // A step holds its value until just before the next key.
            for c in channels.iter().filter(|c| c.step) {
                times.extend(c.times.windows(2).map(|w| w[1] - (w[1] - w[0]) * 0.001));
            }
            times.sort_by(f32::total_cmp);
            times.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            let rest = skeleton.joints()[joint].rest;
            let keys = times
                .iter()
                .map(|&time| {
                    let mut transform = JointTransform { ..rest };
                    for c in channels {
                        let v = channel_at(&c.times, &c.values, c.step, c.path == "rotation", time);
                        match c.path.as_str() {
                            "translation" => transform.translation = [v[0], v[1], v[2]],
                            "rotation" => transform.rotation = [v[0], v[1], v[2], v[3]],
                            _ => transform.scale = [v[0], v[1], v[2]],
                        }
                    }
                    Keyframe { time, transform }
                })
                .collect();
            last_time = last_time.max(*times.last().unwrap());
            tracks.push(JointTrack { joint, keys });
        }
        let stored = animation["extras"]["duration"].as_f64().map(|d| d as f32);
        let duration = stored
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(last_time)
            .max(last_time);
        let duration = if duration > 0.0 { duration } else { 1.0 };
        clips.push((name, AnimationClip::new(skeleton, duration, tracks)?));
    }
    Ok(clips)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::rig::{Joint, Playback};

    /// A neutral three-joint arm: root, upper arm and hand.
    fn arm() -> Skeleton {
        Skeleton::new(vec![
            Joint {
                name: "root".into(),
                parent: None,
                rest: JointTransform::default(),
            },
            Joint {
                name: "upper".into(),
                parent: Some(0),
                rest: JointTransform::translated([0.0, 1.0, 0.0]),
            },
            Joint {
                name: "hand".into(),
                parent: Some(1),
                rest: JointTransform::translated([0.0, 0.5, 0.0]),
            },
        ])
        .unwrap()
    }
    fn key(time: f32, angle: f32, lift: f32) -> Keyframe {
        Keyframe {
            time,
            transform: JointTransform {
                translation: [0.0, 1.0 + lift, 0.0],
                ..JointTransform::rotated_xyz([angle, 0.0, 0.3 * angle])
            },
        }
    }
    fn wave(s: &Skeleton) -> AnimationClip {
        AnimationClip::new(
            s,
            2.0,
            vec![
                JointTrack {
                    joint: 1,
                    keys: vec![key(0.0, 0.0, 0.0), key(0.5, 1.2, 0.1), key(1.5, -0.4, 0.0)],
                },
                JointTrack {
                    joint: 2,
                    keys: vec![Keyframe {
                        time: 0.0,
                        transform: JointTransform {
                            scale: [1.0, 1.5, 1.0],
                            ..JointTransform::translated([0.0, 0.5, 0.0])
                        },
                    }],
                },
            ],
        )
        .unwrap()
    }
    fn close(a: &Skeleton, pa: &crate::animation::rig::Pose, pb: &crate::animation::rig::Pose) -> f32 {
        let ga = a.global_matrices(pa).unwrap();
        let gb = a.global_matrices(pb).unwrap();
        ga.iter()
            .zip(&gb)
            .flat_map(|(x, y)| {
                x.to_cols_array()
                    .into_iter()
                    .zip(y.to_cols_array())
                    .map(|(p, q)| (p - q).abs())
            })
            .fold(0.0, f32::max)
    }

    #[test]
    fn written_clips_read_back_with_names_durations_and_matching_poses() {
        let s = arm();
        let clip = wave(&s);
        let still = AnimationClip::new(
            &s,
            1.0,
            vec![JointTrack {
                joint: 1,
                keys: vec![key(0.0, 0.7, 0.0)],
            }],
        )
        .unwrap();
        let bytes = write_glb(&s, &[("wave", &clip), ("still", &still)]).unwrap();
        assert_eq!(&bytes[0..4], b"glTF");
        assert!(bytes.len().is_multiple_of(4));
        let read = read_glb(&bytes, &s).unwrap();
        assert_eq!(
            read.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
            ["wave", "still"]
        );
        assert_eq!(read[0].1.duration(), 2.0);
        assert_eq!(read[1].1.duration(), 1.0, "single-key clips keep their stored duration");
        for t in [0.0, 0.2, 0.5, 0.9, 1.5, 1.9] {
            let a = clip.sample(&s, t, Playback::Clamp).unwrap();
            let b = read[0].1.sample(&s, t, Playback::Clamp).unwrap();
            assert!(close(&s, &a, &b) < 1e-4, "time {t}");
        }
    }

    #[test]
    fn nodes_match_joints_by_name_so_another_skeleton_order_reads_the_same_clip() {
        let s = arm();
        let bytes = write_glb(&s, &[("wave", &wave(&s))]).unwrap();
        // Same names, different order and an extra joint the file never mentions.
        let other = Skeleton::new(vec![
            Joint {
                name: "root".into(),
                parent: None,
                rest: JointTransform::default(),
            },
            Joint {
                name: "tail".into(),
                parent: Some(0),
                rest: JointTransform::translated([0.0, -1.0, 0.0]),
            },
            Joint {
                name: "upper".into(),
                parent: Some(0),
                rest: JointTransform::translated([0.0, 1.0, 0.0]),
            },
            Joint {
                name: "hand".into(),
                parent: Some(2),
                rest: JointTransform::translated([0.0, 0.5, 0.0]),
            },
        ])
        .unwrap();
        let (_, clip) = read_glb(&bytes, &other).unwrap().remove(0);
        let joints: Vec<usize> = clip.tracks().iter().map(|t| t.joint).collect();
        assert_eq!(joints, [2, 3]);
        let pose = clip.sample(&other, 0.5, Playback::Clamp).unwrap();
        let expected = JointTransform::rotated_xyz([1.2, 0.0, 0.36]).rotation;
        let got = pose.local(2).unwrap().rotation;
        assert!(got.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4));
    }

    #[test]
    fn step_samplers_hold_and_bad_files_are_rejected() {
        let s = arm();
        let mut bytes = write_glb(&s, &[("wave", &wave(&s))]).unwrap();
        // Rewrite the JSON chunk to make every sampler STEP (same length: pad with spaces).
        let len = word(&bytes, 12).unwrap() as usize;
        let text = String::from_utf8(bytes[20..20 + len].to_vec()).unwrap();
        let stepped = text.replace("\"LINEAR\"", "\"STEP\"  ");
        assert_eq!(stepped.len(), text.len());
        bytes[20..20 + len].copy_from_slice(stepped.as_bytes());
        let (_, clip) = read_glb(&bytes, &s).unwrap().remove(0);
        let held = clip.sample(&s, 0.45, Playback::Clamp).unwrap().local(1).unwrap();
        let first = JointTransform::rotated_xyz([0.0; 3]).rotation;
        assert!(
            held.rotation.iter().zip(first).all(|(a, b)| (a - b).abs() < 1e-4),
            "held until the next key"
        );
        assert!(read_glb(b"not a glb at all", &s).is_err());
        assert!(read_glb(&bytes[..30], &s).is_err());
    }
}
