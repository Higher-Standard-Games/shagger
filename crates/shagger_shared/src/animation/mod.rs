//! The headless part of SHAG `src/engine/animation`: skeleton clips read
//! from GLB files and the pose edits laid over them, shared by the engine's
//! sprites and offline tools. `shagger::animation` re-exports each at its
//! engine path.

pub mod rig_clip;
pub mod rig_pose_tools;
