//! Port of SHAG `src/engine/animation/RigPoseTools.ts`: edits on a sampled
//! [`RigPose`], for re-using clips made for another body language. Mixamo
//! rifle clips (a soldier's walk) become a civilian's walk with
//! [`relax_upper_body`]: the chest turned back to face the way the legs
//! walk, the head level, and the arms hanging and swinging against the
//! legs.
//!
//! What changed: the joints `relax_upper_body` needs are kept on the clip
//! (the TypeScript's `WeakMap` cache). A joint the clip lacks (-1) reads as
//! NaN, as a typed array read before the start does; writing one, where
//! the TypeScript's `Float32Array.set` throws, does nothing.

use std::f64::consts::PI;

use super::rig_clip::{Quat, RigClip, RigPose, Vec3, multiply, rotate};
use crate::js::{js_atan2, js_cos, js_hypot, js_max, js_min, js_sin};

/// `RelaxOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RelaxOptions {
    /// How far the arms swing, as a share of the thighs' swing (0 = hang
    /// still); 0.9 when left out.
    pub swing: Option<f64>,
    /// Extra forward bend at the elbows, radians; 0.3 when left out.
    pub elbow: Option<f64>,
    /// How far out from the body the arms hang, radians; 0.12 when left out.
    pub spread: Option<f64>,
    /// Stand up out of a crouched clip: the hips rise by this share of the
    /// way back to their rest height (as far as the legs reach), the feet
    /// stay put and the knees bend less (0 = keep the clip's crouch); 0.6
    /// when left out.
    pub straighten: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RelaxArm {
    side: f64,
    arm: i64,
    fore: i64,
    hand: i64,
    up_leg: i64,
    knee: i64,
    tree: Vec<usize>,
}

/// `RelaxJoints`: joint indices `relax_upper_body` needs, looked up once
/// per clip.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RelaxJoints {
    hips: i64,
    spine: i64,
    chest: i64,
    head: i64,
    head_top: i64,
    upper_body: Vec<usize>,
    legs: [[i64; 3]; 2],
    /// The hips' height in the rest pose.
    rest_hips: f64,
    arms: Vec<RelaxArm>,
}

#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn joints(clip: &RigClip) -> Option<&RelaxJoints> {
    clip.relax
        .get_or_init(|| {
            let j = |name: &str| clip.joint(name);
            let need = [
                "Hips",
                "Spine",
                "Spine2",
                "Head",
                "LeftArm",
                "RightArm",
                "LeftUpLeg",
                "RightUpLeg",
            ];
            if !need.iter().all(|name| j(name) >= 0) {
                return None;
            }
            let mut rest = clip.create_pose();
            clip.rest(&mut rest);
            Some(RelaxJoints {
                hips: j("Hips"),
                spine: j("Spine"),
                chest: j("Spine2"),
                head: j("Head"),
                head_top: j("HeadTop_End"),
                upper_body: clip.subtree(j("Spine")),
                legs: [
                    [j("LeftUpLeg"), j("LeftLeg"), j("LeftFoot")],
                    [j("RightUpLeg"), j("RightLeg"), j("RightFoot")],
                ],
                rest_hips: f64::from(rest.positions[j("Hips") as usize * 3 + 1]),
                arms: ["Left", "Right"]
                    .into_iter()
                    .map(|side| RelaxArm {
                        side: if side == "Left" { 1.0 } else { -1.0 },
                        arm: j(&format!("{side}Arm")),
                        fore: j(&format!("{side}ForeArm")),
                        hand: j(&format!("{side}Hand")),
                        up_leg: j(&format!("{side}UpLeg")),
                        knee: j(&format!("{side}Leg")),
                        tree: clip.subtree(j(&format!("{side}Hand"))),
                    })
                    .collect(),
            })
        })
        .as_ref()
}

/// A joint's position (NaN for -1).
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn at(p: &[f32], i: i64) -> Vec3 {
    if i < 0 {
        return [f64::NAN; 3];
    }
    let i = i as usize * 3;
    [f64::from(p[i]), f64::from(p[i + 1]), f64::from(p[i + 2])]
}

#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn put(p: &mut [f32], i: i64, v: Vec3) {
    if i < 0 {
        return;
    }
    let i = i as usize * 3;
    for k in 0..3 {
        p[i + k] = v[k] as f32;
    }
}

#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn rot(r: &[f32], i: i64) -> Quat {
    if i < 0 {
        return [f64::NAN; 4];
    }
    let i = i as usize * 4;
    [
        f64::from(r[i]),
        f64::from(r[i + 1]),
        f64::from(r[i + 2]),
        f64::from(r[i + 3]),
    ]
}

#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn set_rot(r: &mut [f32], i: i64, q: Quat) {
    if i < 0 {
        return;
    }
    let i = i as usize * 4;
    for k in 0..4 {
        r[i + k] = q[k] as f32;
    }
}

/// `relaxUpperBody`: turn a rifle stance into a relaxed walk or stand (in
/// place, on `pose`).
#[allow(clippy::too_many_lines, clippy::cast_possible_wrap)]
pub fn relax_upper_body(clip: &RigClip, pose: &mut RigPose, options: &RelaxOptions) {
    let Some(j) = joints(clip) else {
        return;
    };
    let RigPose {
        positions: p,
        rotations: r,
    } = pose;

    // 1. Untwist: the chest and the pelvis face +Z (the way the legs walk).
    let chest_fwd = rotate(&rot(r, j.chest), &[0.0, 0.0, 1.0]);
    let chest_yaw = js_atan2(chest_fwd[0], chest_fwd[2]);
    let spine = at(p, j.spine);
    turn_about(p, r, j.upper_body.iter().map(|&i| i as i64), spine, -chest_yaw);
    let hips_fwd = rotate(&rot(r, j.hips), &[0.0, 0.0, 1.0]);
    let hips_yaw = js_atan2(hips_fwd[0], hips_fwd[2]);
    let hips = at(p, j.hips);
    turn_about(p, r, [j.hips, j.legs[0][0], j.legs[1][0]].into_iter(), hips, -hips_yaw);

    // 2. Stand taller: raise everything above the knees, re-bend the knees
    // to keep the feet.
    let straighten = options.straighten.unwrap_or(0.6);
    if straighten > 0.0 {
        let mut rise = (j.rest_hips - at(p, j.hips)[1]) * straighten;
        let mut reach = Vec::new();
        for [hip, knee, foot] in j.legs {
            let a = dist(at(p, hip), at(p, knee));
            let b = dist(at(p, knee), at(p, foot));
            reach.push((a, b));
            // The highest the hip may go with the foot where it is.
            let h = at(p, hip);
            let f = at(p, foot);
            let flat = js_hypot(&[h[0] - f[0], h[2] - f[2]]);
            let max = js_max(0.0, (a + b) * 0.995 * ((a + b) * 0.995) - flat * flat).sqrt() - (h[1] - f[1]);
            rise = js_min(rise, max);
        }
        if rise > 0.0 {
            let raised = std::iter::once(j.hips)
                .chain(j.upper_body.iter().map(|&i| i as i64))
                .chain([j.legs[0][0], j.legs[1][0]]);
            for i in raised {
                let mut v = at(p, i);
                v[1] += rise;
                if i >= 0 {
                    // Only y changes: the others are stored back as read.
                    put(p, i, v);
                }
            }
            for (n, [hip, knee, foot]) in j.legs.into_iter().enumerate() {
                let (a, b) = reach[n];
                let h = at(p, hip);
                let f = at(p, foot);
                let k = at(p, knee);
                let axis: Vec3 = [f[0] - h[0], f[1] - h[1], f[2] - h[2]];
                let d = js_max(1e-4, js_hypot(&axis));
                let dir: Vec3 = [axis[0] / d, axis[1] / d, axis[2] / d];
                let x = (a * a - b * b + d * d) / (2.0 * d);
                let y = js_max(0.0, a * a - x * x).sqrt();
                // Bend the way the knee already pointed.
                let kh: Vec3 = [k[0] - h[0], k[1] - h[1] + rise, k[2] - h[2]];
                let along = kh[0] * dir[0] + kh[1] * dir[1] + kh[2] * dir[2];
                let bend = norm([
                    kh[0] - dir[0] * along,
                    kh[1] - dir[1] * along,
                    kh[2] - dir[2] * along + 1e-4,
                ]);
                put(
                    p,
                    knee,
                    [
                        h[0] + dir[0] * x + bend[0] * y,
                        h[1] + dir[1] * x + bend[1] * y,
                        h[2] + dir[2] * x + bend[2] * y,
                    ],
                );
            }
        }
    }

    // 3. Head level, facing ahead, on top of the neck.
    if j.head_top >= 0 {
        let h = at(p, j.head);
        let top = at(p, j.head_top);
        let length = js_hypot(&[top[0] - h[0], top[1] - h[1], top[2] - h[2]]);
        put(p, j.head_top, [h[0], h[1] + length, h[2]]);
    }
    set_rot(r, j.head, [0.0, 0.0, 0.0, 1.0]);

    // 4. Arms hang, and swing against the thigh on the same side.
    let swing = options.swing.unwrap_or(0.9);
    let elbow = options.elbow.unwrap_or(0.3);
    let spread = options.spread.unwrap_or(0.12);
    for arm in &j.arms {
        if arm.arm < 0 || arm.fore < 0 || arm.hand < 0 {
            continue;
        }
        let shoulder = at(p, arm.arm);
        let upper_length = dist(shoulder, at(p, arm.fore));
        let fore_length = dist(at(p, arm.fore), at(p, arm.hand));
        let hip = at(p, arm.up_leg);
        let knee = at(p, arm.knee);
        let thigh = js_atan2(knee[2] - hip[2], hip[1] - knee[1]);
        let s = -thigh * swing;
        let upper = norm([arm.side * js_sin(spread), -js_cos(s), js_sin(s)]);
        let f = s + elbow + js_max(0.0, s) * 0.5;
        let fore = norm([arm.side * js_sin(spread) * 0.5, -js_cos(f), js_sin(f)]);
        let e: Vec3 = [
            shoulder[0] + upper[0] * upper_length,
            shoulder[1] + upper[1] * upper_length,
            shoulder[2] + upper[2] * upper_length,
        ];
        let h: Vec3 = [
            e[0] + fore[0] * fore_length,
            e[1] + fore[1] * fore_length,
            e[2] + fore[2] * fore_length,
        ];
        put(p, arm.fore, e);
        // The hand and its fingers move with the wrist, turned to the
        // forearm.
        let old_hand = at(p, arm.hand);
        let turn = between(rotate(&rot(r, arm.hand), &[0.0, 1.0, 0.0]), fore);
        for &i in &arm.tree {
            let i = i as i64;
            let q = at(p, i);
            let local = rotate(&turn, &[q[0] - old_hand[0], q[1] - old_hand[1], q[2] - old_hand[2]]);
            put(p, i, [h[0] + local[0], h[1] + local[1], h[2] + local[2]]);
            let turned = multiply(&turn, &rot(r, i));
            set_rot(r, i, turned);
        }
        set_rot(r, arm.arm, between([0.0, 1.0, 0.0], upper));
        set_rot(r, arm.fore, between([0.0, 1.0, 0.0], fore));
    }
}

/// `turnAbout`: turn joints about the vertical axis through `centre` by
/// `angle`.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn turn_about(p: &mut [f32], r: &mut [f32], list: impl Iterator<Item = i64>, centre: Vec3, angle: f64) {
    let q: Quat = [0.0, js_sin(angle / 2.0), 0.0, js_cos(angle / 2.0)];
    let c = js_cos(angle);
    let s = js_sin(angle);
    for i in list {
        if i < 0 {
            continue;
        }
        let at = i as usize;
        let x = f64::from(p[at * 3]) - centre[0];
        let z = f64::from(p[at * 3 + 2]) - centre[2];
        p[at * 3] = (centre[0] + x * c + z * s) as f32;
        p[at * 3 + 2] = (centre[2] - x * s + z * c) as f32;
        let turned = multiply(&q, &rot(r, i));
        set_rot(r, i, turned);
    }
}

/// `between`: the shortest rotation taking unit vector a to unit vector b.
fn between(a: Vec3, b: Vec3) -> Quat {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if d < -0.9999 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let c: Vec3 = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let q: Quat = [c[0], c[1], c[2], 1.0 + d];
    let l = js_hypot(&q);
    [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
}

fn dist(a: Vec3, b: Vec3) -> f64 {
    js_hypot(&[a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn norm(v: Vec3) -> Vec3 {
    let l = js_hypot(&v);
    let l = if l == 0.0 || l.is_nan() { 1.0 } else { l };
    [v[0] / l, v[1] / l, v[2] / l]
}

/// `bendJoint`: turn a joint and everything below it by `angle` radians
/// about `axis` (unit, clip space) through the joint, on a sampled pose.
/// Positive angles about +X lean a forward-facing (+Z) chest forward. For
/// quick moves laid over a clip: a recoil, a flinch.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
pub fn bend_joint(clip: &RigClip, pose: &mut RigPose, joint: i64, axis: Vec3, angle: f64) {
    if joint < 0 || angle == 0.0 {
        return;
    }
    let RigPose {
        positions: p,
        rotations: r,
    } = pose;
    let half = angle / 2.0;
    let s = js_sin(half);
    let q: Quat = [axis[0] * s, axis[1] * s, axis[2] * s, js_cos(half)];
    let [cx, cy, cz] = at(p, joint);
    for i in clip.subtree(joint) {
        let v = [
            f64::from(p[i * 3]) - cx,
            f64::from(p[i * 3 + 1]) - cy,
            f64::from(p[i * 3 + 2]) - cz,
        ];
        let out = rotate(&q, &v);
        p[i * 3] = (cx + out[0]) as f32;
        p[i * 3 + 1] = (cy + out[1]) as f32;
        p[i * 3 + 2] = (cz + out[2]) as f32;
        let m = multiply(&q, &rot(r, i as i64));
        for k in 0..4 {
            r[i * 4 + k] = m[k] as f32;
        }
    }
}

/// `SeatOptions`: how a seated pose is made from a standing one.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SeatOptions {
    /// Forward lean of the upper body, radians (0 sits upright); 0.12 when
    /// left out.
    pub lean: Option<f64>,
    /// Forearms brought forward from the elbows, radians (hands on the lap
    /// or a table); 0.9 when left out.
    pub forearms: Option<f64>,
    /// How far the knees open from straight forward, radians (a lounging
    /// sprawl); 0.12 when left out.
    pub spread: Option<f64>,
}

/// `seatPose`: sit a standing pose down on a seat at about knee height: the
/// thighs swing forward to level, the shins hang straight down from the
/// knees, and the whole body drops by the thighs' length so the feet stay
/// on the floor. The figure faces +Z with Y up (Mixamo's frame). Joints the
/// clip lacks are skipped, so a pose that cannot sit is left standing.
#[allow(clippy::cast_possible_truncation)]
pub fn seat_pose(clip: &RigClip, pose: &mut RigPose, options: &SeatOptions) {
    let j = |name: &str| clip.joint(name);
    let legs = [[j("LeftUpLeg"), j("LeftLeg")], [j("RightUpLeg"), j("RightLeg")]];
    let hips = j("Hips");
    if hips < 0 || legs.iter().any(|[a, b]| *a < 0 || *b < 0) {
        return;
    }
    let thigh = dist(at(&pose.positions, legs[0][0]), at(&pose.positions, legs[0][1]));
    let spread = options.spread.unwrap_or(0.12);
    for (k, [up_leg, leg]) in legs.into_iter().enumerate() {
        bend_joint(clip, pose, up_leg, [1.0, 0.0, 0.0], -PI / 2.0);
        bend_joint(clip, pose, leg, [1.0, 0.0, 0.0], PI / 2.0);
        if spread != 0.0 && !spread.is_nan() {
            bend_joint(
                clip,
                pose,
                up_leg,
                [0.0, 1.0, 0.0],
                if k == 0 { 1.0 } else { -1.0 } * spread,
            );
        }
    }
    bend_joint(clip, pose, j("Spine"), [1.0, 0.0, 0.0], options.lean.unwrap_or(0.12));
    let forearms = options.forearms.unwrap_or(0.9);
    for name in ["LeftForeArm", "RightForeArm"] {
        bend_joint(clip, pose, j(name), [1.0, 0.0, 0.0], -forearms);
    }
    for y in pose.positions.iter_mut().skip(1).step_by(3) {
        *y = (f64::from(*y) - thigh) as f32;
    }
}
