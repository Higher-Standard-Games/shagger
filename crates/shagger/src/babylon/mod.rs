// SPDX-License-Identifier: Apache-2.0
//
// Code in this folder is ported from Babylon.js (https://github.com/BabylonJS/Babylon.js),
// Copyright Babylon.js contributors, licensed under the Apache License 2.0
// (see LICENSE in this folder). NOTICE lists each ported file and its source.

//! Code ported from Babylon.js, under the Apache License 2.0.
//!
//! The rule (RUST.md 21.1): anything ported or copied from Babylon.js goes in
//! this folder and nowhere else, starts with an Apache-2.0 header naming the
//! Babylon file and version it came from, and is listed in `NOTICE`. The rest
//! of SHAGGER may call into it but never copies from it.
//!
//! So far: the `Vector3` arithmetic the collision code runs through, whose
//! operation order the simulation must reproduce bit for bit, and the
//! texture matrix shader animation moves UVs with. The renderer
//! milestone adds StandardMaterial's lighting terms, EXP fog and image
//! processing (RUST.md 21.9).

pub mod animations;
pub mod cameras;
pub mod materials;
pub mod maths;
pub mod meshes;
pub mod particles;
pub mod physics;
pub mod post_processes;
