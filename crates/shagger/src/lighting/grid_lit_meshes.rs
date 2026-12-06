//! Port of SHAG `src/engine/lighting/GridLitMeshes.ts`: light static meshes
//! from the map's light grid, per vertex, the way Quake 3 lights models
//! (ambient plus directional times N·L), so a model placed at run time
//! follows the baked light: darker in a building's shadow, warm by a lamp,
//! and, with a mixed grid (day/night lightmap sets), the clock.
//!
//! The colours are recomputed when [`GridLitMeshes::update`] finds the light
//! at the probes changed, so a slow clock costs a few thousand grid samples
//! now and then, not every frame.
//!
//! Off unless a game creates one: SHAG lights models with scene lights.
//!
//! What changed: SHAG takes Babylon meshes, sets their vertex colours and
//! turns their materials' lighting off (`unlit`, `disableLighting`), and
//! `restore` undoes it. Here [`GridLitMeshes::add`] takes a mesh's local
//! positions and normals and its world matrix and returns an index;
//! [`GridLitMeshes::colors`] are the RGBA vertex colours to draw it with
//! (`ModelRenderer::upload_mesh` or `update_vertices`, with an unlit
//! material), and `update` says when they changed. The grid sampler is an
//! argument of `update` (Babylon axes in, the map's light out).

use crate::babylon::maths::math_vector::{Matrix, Vector3, invert, transform_coordinates, transform_normal, transpose};
use crate::loader::bsp::light_grid_sampling::LightSample;
use shagger_shared::js::{js_cos, js_max, js_sin};

struct LitMesh {
    /// World positions and normals, flat xyz.
    positions: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
}

/// `GridLitMeshes`.
pub struct GridLitMeshes {
    meshes: Vec<LitMesh>,
    signature: String,
    age: f64,
    /// Grid bytes to light (Q3 grids are 0..255).
    pub grid_scale: f64,
    /// Multiplies the light.
    pub exposure: f64,
    /// Light reaching round the terminator, 0 (Lambert) to 1 (flat).
    pub wrap: f64,
    /// Light when the grid has nothing at a vertex.
    pub fallback: [f64; 3],
    /// Seconds between checks for a change of light.
    pub interval: f64,
}

impl Default for GridLitMeshes {
    fn default() -> Self {
        Self::new()
    }
}

/// The light grid at a point (Babylon axes), or `None` where it has none.
pub type GridSampler<'a> = &'a mut dyn FnMut(Vector3) -> Option<LightSample>;

#[allow(clippy::cast_possible_truncation)]
fn f32s(v: Vector3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

impl GridLitMeshes {
    #[must_use]
    pub fn new() -> Self {
        Self {
            meshes: Vec::new(),
            signature: String::new(),
            age: f64::INFINITY,
            grid_scale: 2.0 / 255.0,
            exposure: 1.0,
            wrap: 0.2,
            fallback: [1.0, 1.0, 1.0],
            interval: 0.25,
        }
    }

    /// `active`: whether it holds any meshes.
    #[must_use]
    pub fn is_active(&self) -> bool {
        !self.meshes.is_empty()
    }

    /// `add`, for one mesh: takes over its lighting. `positions` and
    /// `normals` are its local vertex data (flat xyz; f64 as Babylon may hold
    /// them, `f64::from` an f32 mesh's), `world` its final world matrix. The colours start white until the next `update`. Returns the
    /// mesh's index, or `None` for a mesh without vertices or normals.
    pub fn add(&mut self, positions: &[f64], normals: &[f64], world: &Matrix) -> Option<usize> {
        if positions.is_empty() || normals.len() < positions.len() {
            return None;
        }
        let normal_matrix = transpose(&invert(world));
        let count = positions.len() / 3;
        let mut world_positions = Vec::with_capacity(count * 3);
        let mut world_normals = Vec::with_capacity(count * 3);
        for i in 0..count {
            let at = |a: &[f64]| Vector3::new(a[i * 3], a[i * 3 + 1], a[i * 3 + 2]);
            world_positions.extend(f32s(transform_coordinates(at(positions), world)));
            world_normals.extend(f32s(transform_normal(at(normals), &normal_matrix).normalize()));
        }
        self.meshes.push(LitMesh {
            positions: world_positions,
            normals: world_normals,
            colors: vec![1.0; count * 4],
        });
        self.signature.clear();
        self.age = f64::INFINITY;
        Some(self.meshes.len() - 1)
    }

    /// Mesh `index`'s world positions and normals (flat xyz), as lit.
    #[must_use]
    pub fn world_vertices(&self, index: usize) -> (&[f32], &[f32]) {
        (&self.meshes[index].positions, &self.meshes[index].normals)
    }

    /// The RGBA vertex colours of mesh `index` (flat, four per vertex).
    #[must_use]
    pub fn colors(&self, index: usize) -> &[f32] {
        &self.meshes[index].colors
    }

    /// `update`, once a frame: re-light when the light changed. `sampler` is
    /// the light grid (`None` while the map has none). Returns true when the
    /// colours changed and need uploading.
    pub fn update(&mut self, dt: f64, mut sampler: Option<GridSampler<'_>>) -> bool {
        if self.meshes.is_empty() {
            return false;
        }
        self.age += dt;
        if self.age < self.interval {
            return false;
        }
        self.age = 0.0;
        // A cheap fingerprint: the light at each mesh's first vertex, and the settings
        let mut signature = format!("{:.3} {:.3} {}", self.exposure, self.wrap, sampler.is_some());
        for entry in &self.meshes {
            let p = &entry.positions;
            let point = Vector3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
            if let Some(grid) = sampler.as_mut().and_then(|s| s(point)) {
                use std::fmt::Write;
                let _ = write!(
                    signature,
                    " {:?} {:?} {:?}",
                    grid.ambient.map(f64::to_bits),
                    grid.directional.map(f64::to_bits),
                    grid.direction
                );
            }
        }
        if signature == self.signature {
            return false;
        }
        self.signature = signature;
        let settings = (self.grid_scale, self.exposure, self.wrap, self.fallback);
        for entry in &mut self.meshes {
            light(entry, settings, sampler.as_mut());
        }
        true
    }

    /// `restore`: hand the meshes back (forget them).
    pub fn restore(&mut self) {
        self.meshes.clear();
        self.signature.clear();
    }
}

#[allow(clippy::cast_possible_truncation)]
fn light(entry: &mut LitMesh, settings: (f64, f64, f64, [f64; 3]), mut sampler: Option<&mut GridSampler<'_>>) {
    let (s, k, wrap, fallback) = settings;
    let LitMesh {
        positions,
        normals,
        colors,
    } = entry;
    for i in 0..positions.len() / 3 {
        let at = |a: &[f32], j: usize| f64::from(a[i * 3 + j]);
        let point = Vector3::new(at(positions, 0), at(positions, 1), at(positions, 2));
        let grid = sampler.as_mut().and_then(|s| s(point));
        let [mut r, mut g, mut b] = fallback;
        if let Some(grid) = grid {
            // Q3 direction bytes: longitude from +Z, latitude round Z; Q3 (x, y, z) is Babylon (x, z, y)
            let longitude = (f64::from(grid.direction[0]) / 256.0) * std::f64::consts::PI * 2.0;
            let latitude = (f64::from(grid.direction[1]) / 256.0) * std::f64::consts::PI * 2.0;
            let sin_longitude = js_sin(longitude);
            let to_light = [
                js_cos(latitude) * sin_longitude,
                js_cos(longitude),
                js_sin(latitude) * sin_longitude,
            ];
            let cos = at(normals, 0) * to_light[0] + at(normals, 1) * to_light[1] + at(normals, 2) * to_light[2];
            let direct = js_max(0.0, cos * (1.0 - wrap) + wrap);
            r = (grid.ambient[0] + grid.directional[0] * direct) * s;
            g = (grid.ambient[1] + grid.directional[1] * direct) * s;
            b = (grid.ambient[2] + grid.directional[2] * direct) * s;
        }
        colors[i * 4] = (r * k) as f32;
        colors[i * 4 + 1] = (g * k) as f32;
        colors[i * 4 + 2] = (b * k) as f32;
        colors[i * 4 + 3] = 1.0;
    }
}
