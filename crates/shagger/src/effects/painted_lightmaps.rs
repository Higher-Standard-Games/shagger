//! Port of SHAG `src/engine/effects/PaintedLightmaps.ts` (and
//! `WatercolorPaintWorker.ts`): the texture-space watercolour
//! (`r_watercolor_mode 1`). The BSP world's lightmaps are painted once, at
//! map load or when the mode is switched on, and the painted copies replace
//! them. The light is flattened into three tones with world-fixed ragged
//! borders, laid down as brush dabs, run through a short wet-paper
//! simulation (pooled edges at the borders of light and shadow) and
//! granulated (`watercolor_texture_painter`). The paint is part of the
//! surfaces, so nothing slides over the world when the camera turns, and
//! drawing costs what it did.
//!
//! What changed:
//! - SHAG paints every 2D lightmap a Standard or PBR material reads through
//!   UV2, grouped by lightmap, and leaves layered lightmaps (FBSP) alone.
//!   SHAGGER keeps a map's pages as the layers of one array; a Q3 map's
//!   pages are painted layer by layer (each with the surfaces on it), and an
//!   FBSP map, whose pages SHAG keeps layered too, keeps its own.
//! - The worker is a thread (none on the web, where it paints in place);
//!   [`PaintedLightmaps::poll`] swaps the paint in once it is done
//!   ([`WorldRenderer::set_lightmap_layers`]).
//! - The inputs are read from the map when it loads ([`PaintedLightmaps::new`])
//!   rather than back from the GPU.

use std::sync::mpsc::{Receiver, TryRecvError, channel};

use crate::loader::bsp::bsp_loader::BspFile;
use crate::loader::bsp::mesh::lightmaps::bsp_lightmap_rgba;
use crate::rendering::gpu::Gpu;
use crate::rendering::world_geometry::WorldGeometry;
use crate::rendering::world_renderer::WorldRenderer;
use shagger_shared::effects::watercolor_texture_painter::{
    LightmapPaintInput, LightmapPaintSettings, LightmapSurface, paint_lightmap,
};

/// What [`PaintedLightmaps::paint`] hands back: the paint for every layer,
/// its side, and the paint it answers.
type Painted = (u64, usize, Vec<u8>);

/// `PaintedLightmaps`: one map's lightmaps and their paint.
pub struct PaintedLightmaps {
    /// One per layer, without `scale` (set per paint).
    inputs: Vec<LightmapPaintInput>,
    generation: u64,
    job: Option<Receiver<Painted>>,
    painted: bool,
}

impl PaintedLightmaps {
    /// The paint inputs of a map's lightmaps: each page's bytes as uploaded
    /// and the lightmapped triangles on it, in world positions with their
    /// page UVs. `level` is the light a byte of 255 gives
    /// ([`WorldRenderer::lightmap_level`]). An FBSP map, or one without
    /// lightmaps, has nothing to paint.
    #[must_use]
    pub fn new(bsp: &BspFile, geometry: &WorldGeometry, level: f64) -> Self {
        let size = bsp.lightmap_size as usize;
        let stride = geometry.lightmap_stride.max(1);
        let mut inputs: Vec<LightmapPaintInput> = Vec::new();
        if !bsp.common.header.is_fbsp && size > 0 {
            inputs = bsp
                .lightmaps
                .iter()
                .step_by(stride)
                .map(|rgb| LightmapPaintInput {
                    size,
                    pixels: bsp_lightmap_rgba(rgb, size, false, false),
                    level,
                    scale: 1.0,
                    surfaces: Vec::new(),
                })
                .collect();
            let mut surfaces: Vec<LightmapSurface> = vec![LightmapSurface::default(); inputs.len()];
            for tri in geometry.indices.chunks_exact(3) {
                let v = [tri[0], tri[1], tri[2]].map(|i| &geometry.vertices[i as usize]);
                if v.iter().any(|v| v.lightmapped < 0.5) {
                    continue;
                }
                let layer = (v[0].uv2[0] * 0.5).floor();
                let Some(surface) = surfaces.get_mut(layer as usize).filter(|_| layer >= 0.0) else {
                    continue;
                };
                for vertex in v {
                    surface.indices.push((surface.positions.len() / 3) as u32);
                    surface.positions.extend_from_slice(&vertex.position);
                    surface.uvs.push(vertex.uv2[0] - layer * 2.0);
                    surface.uvs.push(vertex.uv2[1]);
                }
            }
            for (input, surface) in inputs.iter_mut().zip(surfaces) {
                input.surfaces = vec![surface];
            }
        }
        Self {
            inputs,
            generation: 0,
            job: None,
            painted: false,
        }
    }

    /// Lightmaps painted and swapped in now (`count`).
    #[must_use]
    pub fn count(&self) -> usize {
        if self.painted { self.inputs.len() } else { 0 }
    }

    /// Lightmaps the map has to paint.
    #[must_use]
    pub fn paintable(&self) -> usize {
        self.inputs.len()
    }

    /// Whether a paint is under way.
    #[must_use]
    pub fn painting(&self) -> bool {
        self.job.is_some()
    }

    /// `paint`: paint every lightmap; [`PaintedLightmaps::poll`] swaps the
    /// paint in when it is done. A call made while one runs supersedes it.
    /// `scale` is paint texels per lightmap texel (1-4).
    pub fn paint(&mut self, settings: LightmapPaintSettings, scale: f64) {
        self.generation += 1;
        if self.inputs.is_empty() {
            self.job = None;
            return;
        }
        let generation = self.generation;
        let inputs: Vec<LightmapPaintInput> = self
            .inputs
            .iter()
            .map(|input| LightmapPaintInput { scale, ..input.clone() })
            .collect();
        let (send, receive) = channel();
        let work = move || {
            let mut side = 0;
            let mut rgba = Vec::new();
            for input in &inputs {
                let pixels = paint_lightmap(input, &settings);
                side = (pixels.len() as f64 / 4.0).sqrt().round() as usize;
                rgba.extend_from_slice(&pixels);
            }
            // The receiver is gone when a newer paint or the map replaced this one.
            let _ = send.send((generation, side, rgba));
        };
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::spawn(work);
        #[cfg(target_arch = "wasm32")]
        work();
        self.job = Some(receive);
    }

    /// Swaps the paint in once it is done; true on the frame it does.
    pub fn poll(&mut self, gpu: &Gpu, world: &mut WorldRenderer) -> bool {
        let Some(job) = &self.job else { return false };
        match job.try_recv() {
            Ok((generation, side, rgba)) if generation == self.generation => {
                self.job = None;
                world.set_lightmap_layers(gpu, Some((side as u32, &rgba)));
                self.painted = true;
                true
            }
            Ok(_) | Err(TryRecvError::Disconnected) => {
                self.job = None;
                false
            }
            Err(TryRecvError::Empty) => false,
        }
    }

    /// `restore`: put the original lightmaps back and drop the painted ones.
    pub fn restore(&mut self, gpu: &Gpu, world: &mut WorldRenderer) {
        if self.painted {
            world.set_lightmap_layers(gpu, None);
            self.painted = false;
        }
    }

    /// `dispose`: stop any paint in progress and restore.
    pub fn dispose(&mut self, gpu: &Gpu, world: &mut WorldRenderer) {
        self.generation += 1;
        self.job = None;
        self.restore(gpu, world);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shagger_shared::effects::wash_tones_plugin::DEFAULT_WASH_TONES;
    use shagger_shared::effects::watercolor_texture_painter::DEFAULT_PAINT;

    fn settings() -> LightmapPaintSettings {
        let t = DEFAULT_WASH_TONES;
        LightmapPaintSettings {
            tones: t.tones,
            cuts: t.cuts,
            full_light: t.full_light,
            softness: t.softness,
            uneven: t.uneven,
            blotch: t.blotch,
            paint: DEFAULT_PAINT,
        }
    }

    #[test]
    fn a_paint_runs_off_the_thread_and_a_newer_one_supersedes_it() {
        let page = |shade| LightmapPaintInput {
            size: 4,
            pixels: vec![shade; 64],
            level: 2.0,
            scale: 1.0,
            surfaces: vec![LightmapSurface {
                positions: vec![0.0, 0.0, 0.0, 64.0, 0.0, 0.0, 0.0, 64.0, 0.0],
                uvs: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                indices: vec![0, 1, 2],
            }],
        };
        let mut lightmaps = PaintedLightmaps {
            inputs: vec![page(40), page(200)],
            generation: 0,
            job: None,
            painted: false,
        };
        lightmaps.paint(settings(), 1.0);
        let first = lightmaps.job.take().expect("a job");
        lightmaps.paint(settings(), 2.0);
        let (generation, side, rgba) = lightmaps.job.take().expect("a job").recv().expect("painted");
        assert_eq!((generation, side, rgba.len()), (2, 8, 2 * 8 * 8 * 4));
        // The superseded paint still answers, with its own generation.
        assert_eq!(first.recv().expect("painted").0, 1);
        let one = paint_lightmap(&LightmapPaintInput { scale: 2.0, ..page(40) }, &settings());
        assert_eq!(&rgba[..one.len()], one.as_slice());
    }
}
