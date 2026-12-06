//! Port of SHAG `src/engine/rendering/PixelLayer.ts`, the parts that need no
//! GPU: [`PixelLayerSettings`], the layer's size in cells and the composite's
//! uniforms ([`pixel_layer_uniforms`]). The layer is the engine's
//! `rendering::pixel_layer`.

use crate::js::{js_max, js_min, js_round, js_tan};

/// `[r, g, b]`, linear.
pub type Rgb = [f64; 3];

/// `PixelLayerSettings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelLayerSettings {
    /// Screen pixels per layer pixel; 0 turns the layer off (models draw normally).
    pub pixel_size: f64,
    /// Outline opacity round silhouettes, 0..1.
    pub outline: f64,
    pub outline_color: Rgb,
    /// Snap each colour channel to this many levels (0 = off).
    pub levels: f64,
    /// Depth tolerance against the scene, as a share of the depth (hides seams where a model meets the ground).
    pub depth_tolerance: f64,
    /// Inner edge lines (depth steps and creases inside the silhouette), 0..1.
    pub edges: f64,
    /// A depth step larger than this share of the depth draws an edge.
    pub edge_depth: f64,
    /// A crease whose normals differ by more than this (1 - |cos|) draws an edge.
    pub edge_normal: f64,
    /// Kuwahara cleanup radius in cells, 0 = off (1 or 2): flat cartoon patches instead of noisy pixels.
    pub clean: f64,
}

/// The settings a `PixelLayer` starts with.
pub const DEFAULT_PIXEL_LAYER: PixelLayerSettings = PixelLayerSettings {
    pixel_size: 0.0,
    outline: 0.85,
    outline_color: [0.0; 3],
    clean: 0.0,
    levels: 0.0,
    depth_tolerance: 0.004,
    edges: 0.6,
    edge_depth: 0.1,
    edge_normal: 0.3,
};

impl Default for PixelLayerSettings {
    fn default() -> Self {
        DEFAULT_PIXEL_LAYER
    }
}

/// `update`'s size: the pixel size the layer is built for, or `None` (off)
/// below 2.
#[must_use]
pub fn layer_pixel_size(s: &PixelLayerSettings) -> Option<u32> {
    let size = js_max(0.0, js_round(s.pixel_size));
    if size < 2.0 { None } else { Some(size as u32) }
}

/// `cells`: the layer's size in cells for a render size.
#[must_use]
pub fn layer_cells(width: f64, height: f64, size: u32) -> (f64, f64) {
    let size = f64::from(size);
    (js_max(1.0, (width / size).ceil()), js_max(1.0, (height / size).ceil()))
}

/// The composite's uniforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelLayerUniforms {
    /// Layer size in cells, and its inverse.
    pub layer_size: [f64; 4],
    /// x outline strength, y colour levels (0 = off), z depth tolerance, w use scene depth.
    pub params: [f64; 4],
    pub outline_color: Rgb,
    /// x strength, y depth threshold (relative), z normal threshold, w world size of a cell per unit of depth.
    pub edges: [f64; 4],
    /// Kuwahara radius in cells (0 = off).
    pub clean: f64,
}

/// `composite.onApply`'s numbers: `cells` is the layer's size, `fov` the
/// camera's (radians; `None` for a camera without one), `scene_depth`
/// whether a scene depth is bound.
#[must_use]
pub fn pixel_layer_uniforms(
    s: &PixelLayerSettings,
    cells: (f64, f64),
    fov: Option<f64>,
    scene_depth: bool,
) -> PixelLayerUniforms {
    let (w, h) = cells;
    let fov = fov.unwrap_or(0.8);
    PixelLayerUniforms {
        layer_size: [w, h, 1.0 / w, 1.0 / h],
        params: [
            js_max(0.0, s.outline),
            js_max(0.0, js_round(s.levels)),
            s.depth_tolerance,
            if scene_depth { 1.0 } else { 0.0 },
        ],
        outline_color: s.outline_color,
        edges: [
            js_max(0.0, s.edges),
            s.edge_depth,
            s.edge_normal,
            (2.0 * js_tan(fov / 2.0)) / h,
        ],
        clean: js_max(0.0, js_min(3.0, js_round(s.clean))),
    }
}
