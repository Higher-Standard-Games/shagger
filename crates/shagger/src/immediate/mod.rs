//! Immediate drawing: a game describes every frame from scratch, a 3D scene
//! plus a 2D overlay of shapes, images and text, and [`ImmediateRenderer`]
//! draws it into the surface view [`crate::host`] hands over. Textures and
//! meshes that last are created once through [`Resources`] and drawn by
//! handle.
//!
//! No SHAG source: SHAG draws through Babylon's scene graph, which
//! [`crate::babylon`] and the model renderer port. This is SHAGR's renderer
//! (Higher Standard Games, MIT, at 1778cc4), moved over for games built on
//! it, such as Brutal Beer Hockey. The modules keep their own notes,
//! including what Bevy was reviewed for; no Bevy code is copied.
//!
//! The 3D scene: depth-tested static and GPU-skinned meshes with vertex
//! colours, tinted and scrolled textures, normal maps, a microfacet lit path
//! with a directional light and point lights, a shadow map, a planar mirror
//! and filmic tone mapping. The overlay: flat triangles, rounded panels with
//! borders and shadows, images, and distance-field text with outlines.

pub mod draw;
pub mod glb_model;
pub mod renderer;
pub mod resources;
pub mod scene;
mod scene_renderer;
pub mod text;

pub use draw::{Align, Color, Frame, PanelStyle, Rect, Shadow, TextStyle};
pub use renderer::ImmediateRenderer;
pub use resources::{
    Filter, MeshHandle, ResourceError, Resources, Sampling, SkinnedMeshHandle, Texture, TextureHandle, Wrap,
};
pub use scene::{
    Camera3d, DirectionalLight, Lighting, Material, Mesh3d, Mirror, PointLight, Scene3d, ShadowVolume, SkinnedMesh3d,
    Transform3d, VertexAttributes, VertexWeights,
};
pub use text::{Font, FontError};
