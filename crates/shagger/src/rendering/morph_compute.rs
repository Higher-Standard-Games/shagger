//! Opt-in GPU pre-deformation. Immutable base vertices and target deltas are
//! shared; each instance has its own output vertex stream and active weights.
//! Existing render pipelines apply skeletal skinning to that stream as usual.
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::gpu::Gpu;
use super::model_renderer::{ModelHandle, ModelMaterialMode, ModelRenderer, ModelVertex, position_bounds};
use super::player_outline_smoothing::{smooth_outline_normals, smooth_player_outline_normals};
use crate::loader::model::{gltf_model::ModelMaterial, gltf_morph::MorphModel};

const WORKGROUP: u32 = 64;
/// Bytes of a buffer that instances share for their weights.
const PAGE: u64 = 64 * 1024;
/// Changed weights this near each other (bytes) go up in one write, along
/// with what lies between them.
const NEAR: u64 = 4 * 1024;

/// Weights of many instances in one buffer, so that a frame's changes take a
/// few writes and not one for each instance.
struct Page {
    buffer: wgpu::Buffer,
    /// What the buffer holds, in words.
    words: Mutex<Vec<u32>>,
}

/// Where an instance's weights are in its page, in bytes. A page goes once
/// all of its instances have.
struct Slot {
    page: Arc<Page>,
    range: Range<u64>,
}

impl Slot {
    fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.page.buffer,
            offset: self.range.start,
            size: std::num::NonZeroU64::new(self.range.end - self.range.start),
        })
    }

    /// Notes `words` for `upload`, and returns the bytes they take.
    fn set(&self, words: &[u32]) -> Range<u64> {
        let start = self.range.start as usize / 4;
        let mut all = self.page.words.lock().unwrap_or_else(PoisonError::into_inner);
        all[start..start + words.len()].copy_from_slice(words);
        self.range.start..self.range.start + words.len() as u64 * 4
    }
}

/// Sends what `Slot::set` noted, in as few writes as is sensible.
fn upload(gpu: &Gpu, mut noted: Vec<(&Arc<Page>, Range<u64>)>) {
    noted.sort_by_key(|(page, range)| (Arc::as_ptr(page) as usize, range.start));
    let mut runs: Vec<(&Arc<Page>, Range<u64>)> = Vec::new();
    for (page, range) in noted {
        match runs.last_mut() {
            Some((last, run)) if Arc::ptr_eq(last, page) && range.start <= run.end + NEAR => {
                run.end = run.end.max(range.end);
            }
            _ => runs.push((page, range)),
        }
    }
    for (page, run) in runs {
        let words = page.words.lock().unwrap_or_else(PoisonError::into_inner);
        let part = &words[run.start as usize / 4..run.end as usize / 4];
        gpu.queue
            .write_buffer(&page.buffer, run.start, bytemuck::cast_slice(part));
    }
}

struct Primitive {
    base: wgpu::Buffer,
    outline_base: Option<wgpu::Buffer>,
    deltas: Arc<DeltaData>,
    vertex_count: u32,
    defaults: Vec<f32>,
    base_bounds: (Vec3, Vec3),
}

struct DeltaData {
    buffer: wgpu::Buffer,
    bounds: Vec<(Vec3, Vec3)>,
    /// Whether each target moves any vertex or normal of this primitive.
    moves: Vec<bool>,
}

/// GPU resources for an uploaded model. Create separate instances for actors.
pub struct GpuMorphModel {
    model: ModelHandle,
    primitives: Vec<Option<Arc<Primitive>>>,
    serial: u64,
    renderer_id: u64,
}

impl GpuMorphModel {
    pub fn model(&self) -> ModelHandle {
        self.model
    }
}

/// Persistent output and weight buffers for a particular model primitive.
/// Drop this when the actor is removed; no renderer-side instance cache grows.
pub struct MorphInstance {
    source: Arc<Primitive>,
    compute_id: u64,
    pub(super) model: ModelHandle,
    pub(super) primitive: usize,
    pub(super) serial: u64,
    pub(super) renderer_id: u64,
    pub(super) vertex: wgpu::Buffer,
    pub(super) outline: Option<wgpu::Buffer>,
    pub(super) bounds: (Vec3, Vec3),
    pub(super) ready: bool,
    params: Slot,
    bind: wgpu::BindGroup,
    outline_bind: Option<wgpu::BindGroup>,
    weights: Vec<f32>,
}

impl MorphInstance {
    pub fn default_weights(&self) -> &[f32] {
        &self.source.defaults
    }
}

pub struct MorphUpdate<'a> {
    pub instance: &'a mut MorphInstance,
    pub weights: &'a [f32],
}

/// Owns the compute pipeline, built only if explicitly requested.
pub struct MorphCompute {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    serial: u64,
    identity: u64,
    /// The page that new instances go in, and how far it is taken.
    page: Mutex<Option<(Arc<Page>, u64)>>,
}

static NEXT_COMPUTE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn storage(gpu: &Gpu, label: &str, data: &[u8]) -> wgpu::Buffer {
    gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn buffer(gpu: &Gpu, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn fits(gpu: &Gpu, size: u64) -> bool {
    let limits = gpu.device.limits();
    size > 0 && size <= limits.max_buffer_size && size <= limits.max_storage_buffer_binding_size
}

impl MorphCompute {
    pub fn new(gpu: &Gpu) -> Self {
        let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("morph compute"),
            source: wgpu::ShaderSource::Wgsl(include_str!("morph.wgsl").into()),
        });
        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("morph compute"),
            layout: None,
            module: &shader,
            entry_point: Some("deform"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        Self {
            pipeline,
            layout,
            serial: gpu.serial(),
            identity: NEXT_COMPUTE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            page: Mutex::new(None),
        }
    }

    /// Room for `size` bytes of weights.
    fn slot(&self, gpu: &Gpu, size: u64) -> Slot {
        let step = u64::from(gpu.device.limits().min_storage_buffer_offset_alignment).max(4);
        let mut current = self.page.lock().unwrap_or_else(PoisonError::into_inner);
        let (page, start) = match current.take() {
            Some((page, taken)) if taken + size <= page.buffer.size() => (page, taken),
            _ => {
                let bytes = size.max(PAGE);
                let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                let page = Page {
                    buffer: buffer(gpu, "morph weights", bytes, usage),
                    words: Mutex::new(vec![0; bytes as usize / 4]),
                };
                (Arc::new(page), 0)
            }
        };
        let range = start..start + size;
        *current = Some((page.clone(), range.end.next_multiple_of(step)));
        Slot { page, range }
    }

    /// Upload immutable data once. Only primitives with targets allocate
    /// compute resources. The ordinary model upload stays unchanged.
    pub fn upload(
        &self,
        gpu: &Gpu,
        renderer: &mut ModelRenderer,
        asset: &MorphModel,
        mode: impl Fn(&ModelMaterial) -> ModelMaterialMode,
    ) -> Result<GpuMorphModel, &'static str> {
        if self.serial != gpu.serial()
            || renderer.gpu_serial() != self.serial
            || asset.morphs.len() != asset.model.primitives.len()
        {
            return Err("invalid morph asset or GPU");
        }
        let mut primitives = Vec::with_capacity(asset.morphs.len());
        let mut delta_cache: BTreeMap<(usize, usize), Arc<DeltaData>> = BTreeMap::new();
        for (i, morph) in asset.morphs.iter().enumerate() {
            let Some(morph) = morph else {
                primitives.push(None);
                continue;
            };
            let p = &asset.model.primitives[i];
            let n = p.positions.len();
            let targets = morph.targets.len();
            let vertices = u32::try_from(n).map_err(|_| "too many morph vertices")?;
            let delta_len = n
                .checked_mul(targets)
                .and_then(|v| v.checked_mul(6))
                .ok_or("morph delta size overflow")?;
            let vertex_bytes = (n as u64)
                .checked_mul(std::mem::size_of::<ModelVertex>() as u64)
                .ok_or("morph vertex size overflow")?;
            if targets == 0
                || morph.default_weights.len() != targets
                || morph.default_weights.iter().any(|w| !w.is_finite())
                || p.normals.len() != n
                || p.positions.iter().chain(&p.normals).flatten().any(|x| !x.is_finite())
                || delta_len > u32::MAX as usize
                || !fits(gpu, delta_len as u64 * 4)
                || !fits(gpu, vertex_bytes)
                || !fits(gpu, 8 + targets as u64 * 8)
                || vertices.div_ceil(WORKGROUP) > gpu.device.limits().max_compute_workgroups_per_dimension
            {
                return Err("invalid morph data or GPU storage limit exceeded");
            }
            let key = (morph.targets.as_ptr() as usize, n);
            let deltas = if let Some(data) = delta_cache.get(&key) {
                Arc::clone(data)
            } else {
                let mut deltas = Vec::with_capacity(delta_len);
                let mut delta_bounds = Vec::with_capacity(targets);
                let mut moves = Vec::with_capacity(targets);
                for target in morph.targets.iter() {
                    for values in [&target.positions, &target.normals].into_iter().flatten() {
                        if values.len() != n || values.iter().flatten().any(|x| !x.is_finite()) {
                            return Err("invalid morph delta stream");
                        }
                    }
                    moves.push(
                        [&target.positions, &target.normals]
                            .into_iter()
                            .flatten()
                            .any(|values| values.iter().flatten().any(|&x| x != 0.0)),
                    );
                    delta_bounds.push(
                        target
                            .positions
                            .as_deref()
                            .map_or((Vec3::ZERO, Vec3::ZERO), position_bounds),
                    );
                    for v in 0..n {
                        deltas.extend_from_slice(&target.positions.as_ref().map_or([0.; 3], |a| a[v]));
                        deltas.extend_from_slice(&target.normals.as_ref().map_or([0.; 3], |a| a[v]));
                    }
                }
                let data = Arc::new(DeltaData {
                    buffer: storage(gpu, "morph deltas", bytemuck::cast_slice(&deltas)),
                    bounds: delta_bounds,
                    moves,
                });
                delta_cache.insert(key, Arc::clone(&data));
                data
            };
            let vertices_data: Vec<ModelVertex> = p
                .positions
                .iter()
                .enumerate()
                .map(|(v, &position)| ModelVertex {
                    position,
                    normal: p.normals[v],
                    uv: p.uvs.get(v).copied().unwrap_or([0.; 2]),
                    lightmap_uv: [-1.; 2],
                })
                .collect();
            let outlined = p.skin.as_ref().filter(|_| renderer.outline_normals());
            let outline_normals = outlined.and_then(|skin| {
                if let Some(extra) = asset.secondary_skin.get(i).and_then(Option::as_ref) {
                    let joints: Vec<[u32; 8]> = skin
                        .joints
                        .iter()
                        .zip(&extra.joints)
                        .map(|(a, b)| std::array::from_fn(|j| if j < 4 { a[j] } else { b[j - 4] }))
                        .collect();
                    let weights: Vec<[f32; 8]> = skin
                        .weights
                        .iter()
                        .zip(&extra.weights)
                        .map(|(a, b)| std::array::from_fn(|j| if j < 4 { a[j] } else { b[j - 4] }))
                        .collect();
                    smooth_outline_normals(&p.positions, &p.normals, &joints, &weights)
                } else {
                    smooth_player_outline_normals(&p.positions, &p.normals, &skin.joints, &skin.weights)
                }
            });
            let outline_base = outline_normals.map(|normals| {
                let data: Vec<ModelVertex> = vertices_data
                    .iter()
                    .zip(normals)
                    .map(|(v, normal)| ModelVertex { normal, ..*v })
                    .collect();
                storage(gpu, "morph outline base", bytemuck::cast_slice(&data))
            });
            primitives.push(Some(Arc::new(Primitive {
                base: storage(gpu, "morph base", bytemuck::cast_slice(&vertices_data)),
                outline_base,
                deltas,
                vertex_count: vertices,
                defaults: morph.default_weights.clone(),
                base_bounds: position_bounds(&p.positions),
            })));
        }
        let model = renderer.upload_extended_skin(gpu, &asset.model, mode, &asset.secondary_skin)?;
        Ok(GpuMorphModel {
            model,
            primitives,
            serial: self.serial,
            renderer_id: renderer.identity(),
        })
    }

    /// Create a persistent per-primitive instance, initialized to defaults.
    pub fn create_instance(
        &self,
        gpu: &Gpu,
        model: &GpuMorphModel,
        primitive: usize,
    ) -> Result<MorphInstance, &'static str> {
        if self.serial != gpu.serial() || model.serial != self.serial {
            return Err("wrong morph GPU");
        }
        let source = model
            .primitives
            .get(primitive)
            .and_then(Option::as_ref)
            .ok_or("primitive has no morphs")?
            .clone();
        let size = u64::from(source.vertex_count) * std::mem::size_of::<ModelVertex>() as u64;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC;
        let vertex = buffer(gpu, "morph instance vertices", size, usage);
        let outline = source
            .outline_base
            .as_ref()
            .map(|_| buffer(gpu, "morph instance outline", size, usage));
        let params = self.slot(gpu, 8 + source.defaults.len() as u64 * 8);
        let bind = |base: &wgpu::Buffer, output: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("morph compute instance"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: base.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: source.deltas.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output.as_entire_binding(),
                    },
                ],
            })
        };
        let primary_bind = bind(&source.base, &vertex);
        let outline_bind = source
            .outline_base
            .as_ref()
            .zip(outline.as_ref())
            .map(|(base, out)| bind(base, out));
        let defaults = source.defaults.clone();
        let mut instance = MorphInstance {
            bounds: source.base_bounds,
            source,
            compute_id: self.identity,
            model: model.model,
            primitive,
            serial: self.serial,
            renderer_id: model.renderer_id,
            vertex,
            outline,
            ready: false,
            params,
            bind: primary_bind,
            outline_bind,
            weights: Vec::new(),
        };
        self.update(
            gpu,
            &mut [MorphUpdate {
                instance: &mut instance,
                weights: &defaults,
            }],
        )?;
        Ok(instance)
    }

    /// Batch changed instances into one compute submission. Unchanged weights,
    /// and those of targets that move nothing in the primitive, skip uploads
    /// and dispatches. Returns number of updated instances.
    pub fn update(&self, gpu: &Gpu, updates: &mut [MorphUpdate<'_>]) -> Result<usize, &'static str> {
        if self.serial != gpu.serial() {
            return Err("wrong morph GPU");
        }
        // All are checked before any is changed.
        let mut changed = Vec::new();
        for (index, update) in updates.iter().enumerate() {
            let i = &update.instance;
            if i.serial != self.serial
                || i.compute_id != self.identity
                || update.weights.len() != i.source.defaults.len()
            {
                return Err("invalid instance morph weights or GPU");
            }
            // The very weights it has were checked when it got them.
            if i.ready && i.weights == update.weights {
                continue;
            }
            if update.weights.iter().any(|w| !w.is_finite()) {
                return Err("invalid instance morph weights or GPU");
            }
            let moves = &i.source.deltas.moves;
            let same = |((a, b), &moves): ((&f32, &f32), &bool)| a == b || !moves;
            if i.ready && i.weights.iter().zip(update.weights).zip(moves).all(same) {
                continue;
            }
            let (mut lo, mut hi) = i.source.base_bounds;
            for (&w, &(a, b)) in update.weights.iter().zip(&i.source.deltas.bounds) {
                let a = a * w;
                let b = b * w;
                lo += a.min(b);
                hi += a.max(b);
            }
            if !lo.is_finite() || !hi.is_finite() {
                return Err("nonfinite morph bounds");
            }
            changed.push((index, (lo, hi)));
        }
        if changed.is_empty() {
            return Ok(0);
        }
        let mut words = Vec::new();
        let mut noted = Vec::with_capacity(changed.len());
        for &(index, bounds) in &changed {
            let update = &mut updates[index];
            let i = &mut *update.instance;
            words.clear();
            words.extend_from_slice(&[i.source.vertex_count, 0]);
            for (target, &weight) in update.weights.iter().enumerate() {
                if weight != 0.0 && i.source.deltas.moves[target] {
                    words.extend_from_slice(&[target as u32, weight.to_bits()]);
                    words[1] += 1;
                }
            }
            noted.push(i.params.set(&words));
            i.weights.clear();
            i.weights.extend_from_slice(update.weights);
            i.bounds = bounds;
            i.ready = true;
        }
        let pages = changed.iter().map(|&(index, _)| &updates[index].instance.params.page);
        upload(gpu, pages.zip(noted).collect());
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("morph compute"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("morph instances"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            for &(index, _) in &changed {
                let i = &updates[index].instance;
                pass.set_bind_group(0, &i.bind, &[]);
                pass.dispatch_workgroups(i.source.vertex_count.div_ceil(WORKGROUP), 1, 1);
                if let Some(bind) = &i.outline_bind {
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(i.source.vertex_count.div_ceil(WORKGROUP), 1, 1);
                }
            }
        }
        gpu.queue.submit([encoder.finish()]);
        Ok(changed.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::model::gltf_morph::tests::fixture;
    use crate::rendering::model_renderer::ModelDraw;
    use crate::rendering::offscreen::{OFFSCREEN_FORMAT, render_to_rgba};
    use glam::{Mat4, Quat, Vec4};

    fn read_vertices(gpu: &Gpu, instance: &MorphInstance) -> Vec<ModelVertex> {
        let out = buffer(
            gpu,
            "morph test readback",
            instance.vertex.size(),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("morph readback"),
        });
        encoder.copy_buffer_to_buffer(&instance.vertex, 0, &out, 0, instance.vertex.size());
        gpu.queue.submit([encoder.finish()]);
        let slice = out.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = slice.get_mapped_range().unwrap();
        bytemuck::cast_slice::<u8, ModelVertex>(&data).to_vec()
    }

    #[test]
    fn morph_compute_shader_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(include_str!("morph.wgsl")).unwrap();
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(std::mem::size_of::<ModelVertex>(), 40);
    }

    #[test]
    fn targets_that_move_nothing_do_not_update() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let mut asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        let morph = asset.morphs[0].as_mut().unwrap();
        let mut targets = morph.targets.to_vec();
        let still = &mut targets[1];
        for values in [&mut still.positions, &mut still.normals].into_iter().flatten() {
            values.fill([0.; 3]);
        }
        morph.targets = targets.into();
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let compute = MorphCompute::new(&gpu);
        let model = compute
            .upload(&gpu, &mut renderer, &asset, |_| ModelMaterialMode::Lit)
            .unwrap();
        let mut instance = compute.create_instance(&gpu, &model, 0).unwrap();
        for (weights, updated) in [([0.5, 0.], 1), ([0.5, 0.8], 0), ([0.7, 0.8], 1)] {
            let instance = &mut instance;
            let mut updates = [MorphUpdate {
                instance,
                weights: &weights,
            }];
            assert_eq!(compute.update(&gpu, &mut updates).unwrap(), updated);
        }
        let expected = asset.deform_primitive(0, &[0.7, 0.8], None).unwrap();
        for (vertex, position) in read_vertices(&gpu, &instance).iter().zip(&expected.positions) {
            assert!((Vec3::from(vertex.position) - Vec3::from(*position)).length() < 1e-5);
        }
    }

    #[test]
    fn weights_stay_apart_over_several_pages() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let compute = MorphCompute::new(&gpu);
        let model = compute
            .upload(&gpu, &mut renderer, &asset, |_| ModelMaterialMode::Lit)
            .unwrap();
        let step = u64::from(gpu.device.limits().min_storage_buffer_offset_alignment);
        let count = (PAGE / step.max(24)) as usize + 8;
        let mut instances: Vec<_> = (0..count)
            .map(|_| compute.create_instance(&gpu, &model, 0).unwrap())
            .collect();
        assert!(!Arc::ptr_eq(
            &instances[0].params.page,
            &instances[count - 1].params.page
        ));
        // Neighbours, one far off and one in the other page.
        for (turn, picked) in [vec![0, 1, 40, count - 1], vec![1], vec![2, count - 2]]
            .into_iter()
            .enumerate()
        {
            for (n, index) in picked.into_iter().enumerate() {
                let weights = [0.1 + n as f32 * 0.2 + turn as f32, -0.25];
                let instance = &mut instances[index];
                let update = MorphUpdate {
                    instance,
                    weights: &weights,
                };
                assert_eq!(compute.update(&gpu, &mut [update]).unwrap(), 1);
            }
        }
        let weights: Vec<_> = (0..count).map(|i| [i as f32 * 0.01, 0.5]).collect();
        let mut updates: Vec<_> = instances
            .iter_mut()
            .zip(&weights)
            .step_by(3)
            .map(|(instance, weights)| MorphUpdate { instance, weights })
            .collect();
        compute.update(&gpu, &mut updates).unwrap();
        for index in [0, 1, 2, 3, count - 2, count - 1] {
            let expected = asset.deform_primitive(0, &instances[index].weights, None).unwrap();
            let actual = read_vertices(&gpu, &instances[index]);
            for (vertex, position) in actual.iter().zip(&expected.positions) {
                assert!((Vec3::from(vertex.position) - Vec3::from(*position)).length() < 1e-5);
            }
        }
    }

    #[test]
    fn gpu_morph_matches_cpu_for_independent_instances() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let compute = MorphCompute::new(&gpu);
        let model = compute
            .upload(&gpu, &mut renderer, &asset, |_| ModelMaterialMode::Lit)
            .unwrap();
        assert!(Arc::ptr_eq(
            &model.primitives[0].as_ref().unwrap().deltas,
            &model.primitives[1].as_ref().unwrap().deltas,
        ));
        let mut instances: Vec<_> = (0..16)
            .map(|_| compute.create_instance(&gpu, &model, 0).unwrap())
            .collect();
        let first = read_vertices(&gpu, &instances[0]);
        assert_eq!(first[0].position, [0.25, 0., 0.]);
        assert!(Arc::ptr_eq(&instances[0].source, &instances[15].source));
        let weights: Vec<_> = (0..16).map(|i| [i as f32 * 0.125, -0.25]).collect();
        for count in [1, 4, 8, 16] {
            let mut updates: Vec<_> = instances[..count]
                .iter_mut()
                .zip(&weights)
                .map(|(instance, weights)| MorphUpdate { instance, weights })
                .collect();
            compute.update(&gpu, &mut updates).unwrap();
            assert_eq!(compute.update(&gpu, &mut updates).unwrap(), 0);
            for i in [0, count - 1] {
                let expected = asset.deform_primitive(0, &weights[i], None).unwrap();
                let actual = read_vertices(&gpu, &instances[i]);
                for (j, vertex) in actual.iter().enumerate() {
                    assert!((Vec3::from(vertex.position) - Vec3::from(expected.positions[j])).length() < 1e-5);
                    assert!((Vec3::from(vertex.normal) - Vec3::from(expected.normals[j])).length() < 1e-5);
                    assert_eq!(vertex.uv, asset.model.primitives[0].uvs[j]);
                }
            }
        }
        assert!(
            compute
                .update(
                    &gpu,
                    &mut [MorphUpdate {
                        instance: &mut instances[0],
                        weights: &[f32::NAN, 0.]
                    }]
                )
                .is_err()
        );
        let other_compute = MorphCompute::new(&gpu);
        assert!(
            other_compute
                .update(
                    &gpu,
                    &mut [MorphUpdate {
                        instance: &mut instances[0],
                        weights: &[0., 0.]
                    }]
                )
                .is_err()
        );
    }

    #[test]
    fn gpu_morph_draws_match_cpu_and_skinning() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        for extended in [false, true] {
            let asset = MorphModel::from_glb(&fixture(|doc| {
                if extended {
                    use serde_json::json;
                    doc["meshes"][1]["primitives"][0]["attributes"]["JOINTS_1"] = json!(10);
                    doc["meshes"][1]["primitives"][0]["attributes"]["WEIGHTS_1"] = json!(5);
                    doc["nodes"].as_array_mut().unwrap().push(json!({"name":"Joint2"}));
                    doc["scenes"][0]["nodes"].as_array_mut().unwrap().push(json!(4));
                    doc["skins"][0]["joints"] = json!([3, 4]);
                }
            }))
            .unwrap();
            compare_draws(&gpu, &asset);
        }
    }

    fn compare_draws(gpu: &Gpu, asset: &MorphModel) {
        let compute = MorphCompute::new(gpu);
        let mut renderer = ModelRenderer::new(gpu, OFFSCREEN_FORMAT);
        let mode = |_: &ModelMaterial| ModelMaterialMode::AddedLight;
        let model = compute.upload(gpu, &mut renderer, asset, mode).unwrap();
        let mut a = compute.create_instance(gpu, &model, 0).unwrap();
        let mut b = compute.create_instance(gpu, &model, 0).unwrap();
        let mut c = compute.create_instance(gpu, &model, 2).unwrap();
        let weights = [[12., 0.], [0.5, 0.25], [1., 0.], [0., 0.]];
        compute
            .update(
                gpu,
                &mut [
                    MorphUpdate {
                        instance: &mut a,
                        weights: &weights[0],
                    },
                    MorphUpdate {
                        instance: &mut b,
                        weights: &weights[1],
                    },
                    MorphUpdate {
                        instance: &mut c,
                        weights: &weights[2],
                    },
                ],
            )
            .unwrap();
        let world =
            |x, y| Mat4::from_scale_rotation_translation(Vec3::splat(0.25), Quat::IDENTITY, Vec3::new(x, y, 0.5));
        let mut draws = [
            // The original bind bounds are outside the frustum; the
            // conservative morphed bounds must bring this draw back.
            ModelDraw::new(model.model, 0, world(-3.75, -0.5)),
            ModelDraw::new(model.model, 0, world(0., -0.5)),
            ModelDraw::new(model.model, 2, world(0.25, 0.)),
            ModelDraw::new(model.model, 0, world(-0.75, 0.1)),
        ];
        draws[2].skin = Some(0);
        let joints = [
            Mat4::from_cols(Vec4::Y, -Vec4::X, Vec4::Z, Vec4::W),
            Mat4::from_translation(Vec3::Y * 0.5),
        ];
        let eye = Vec3::new(0., 0., -2.);
        renderer
            .prepare_with_morphs(
                gpu,
                Mat4::IDENTITY,
                eye,
                &draws,
                &joints,
                &[Some(&a), Some(&b), Some(&c), None],
            )
            .unwrap();
        let actual = render_to_rgba(gpu, 64, 64, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
            renderer.draw_blended(pass);
        });
        // CPU morph-before-skin reference as static meshes.
        let mut reference = Vec::new();
        for (i, draw) in draws.iter().enumerate() {
            let mut model = asset.model.clone();
            let vertices = asset
                .deform_primitive(draw.primitive, &weights[i], (i == 2).then_some(joints.as_slice()))
                .unwrap();
            let p = &mut model.primitives[draw.primitive];
            p.positions = vertices.positions;
            p.normals = vertices.normals;
            p.skin = None;
            let handle = renderer.upload(gpu, &model, mode);
            let mut draw = ModelDraw::new(handle, draw.primitive, draw.world);
            draw.cull = false;
            reference.push(draw);
        }
        renderer.prepare(gpu, Mat4::IDENTITY, eye, &reference, &[]);
        let expected = render_to_rgba(gpu, 64, 64, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque(pass);
            renderer.draw_blended(pass);
        });
        assert!(expected.as_chunks::<4>().0.iter().any(|p| p[0] != 0));
        assert_eq!(
            actual.iter().zip(&expected).filter(|(a, b)| a != b).count(),
            0,
            "GPU and CPU image differ"
        );
        assert!(
            renderer
                .prepare_with_morphs(
                    gpu,
                    Mat4::IDENTITY,
                    eye,
                    &draws,
                    &joints,
                    &[Some(&c), Some(&b), Some(&a), None]
                )
                .is_err()
        );
    }

    #[test]
    fn bundled_morphs_follow_the_bound_instance_and_its_updates() {
        let Ok(gpu) = Gpu::headless() else { return };
        let asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        let compute = MorphCompute::new(&gpu);
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        let model = compute
            .upload(&gpu, &mut renderer, &asset, |_| ModelMaterialMode::LitTwoSided)
            .unwrap();
        let mut a = compute.create_instance(&gpu, &model, 0).unwrap();
        let mut b = compute.create_instance(&gpu, &model, 0).unwrap();
        let update = |instance: &mut MorphInstance, weights: &[f32]| {
            compute.update(&gpu, &mut [MorphUpdate { instance, weights }]).unwrap();
        };
        update(&mut a, &[0., 0.]);
        update(&mut b, &[0.5, 0.25]);
        let world = Mat4::from_scale_rotation_translation(Vec3::splat(0.5), Quat::IDENTITY, Vec3::new(-0.5, -0.5, 0.5));
        let mut draw = ModelDraw::new(model.model(), 0, world);
        draw.emissive = Some(Vec3::splat(0.4));
        let render = |renderer: &mut ModelRenderer, instance: &MorphInstance| {
            renderer
                .prepare_with_morphs(&gpu, Mat4::IDENTITY, -Vec3::Z, &[draw; 4], &[], &[Some(instance); 4])
                .unwrap();
            render_to_rgba(&gpu, 64, 64, wgpu::Color::BLACK, |pass| {
                renderer.draw_opaque_depth(pass);
                renderer.draw_opaque(pass);
            })
        };
        let left = render(&mut renderer, &a);
        let right = render(&mut renderer, &b);
        assert_ne!(left, right);
        renderer.set_opaque_bundles(true);
        for _ in 0..3 {
            assert_eq!(render(&mut renderer, &a), left);
        }
        assert_eq!(renderer.bundled_draw_count(), 4);
        update(&mut a, &[0.5, 0.25]);
        assert_eq!(render(&mut renderer, &a), right);
        assert_eq!(renderer.bundled_draw_count(), 4);
        update(&mut b, &[0., 0.]);
        assert_eq!(render(&mut renderer, &b), left);
        assert_eq!(renderer.bundled_draw_count(), 0);
    }

    #[test]
    fn gpu_morph_opaque_outline_and_second_view() {
        use crate::rendering::model_renderer::{ModelLight, Outline};
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let asset = MorphModel::from_glb(&fixture(|_| {})).unwrap();
        let compute = MorphCompute::new(&gpu);
        let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
        renderer.set_lights(vec![ModelLight::Hemispheric {
            direction: Vec3::Z,
            diffuse: Vec3::ONE,
            specular: Vec3::ZERO,
            ground: Vec3::ONE,
            intensity: 1.0,
        }]);
        let mode = |_: &ModelMaterial| ModelMaterialMode::LitTwoSided;
        let model = compute.upload(&gpu, &mut renderer, &asset, mode).unwrap();
        let mut instance = compute.create_instance(&gpu, &model, 0).unwrap();
        let weights = [0.5, 0.25];
        compute
            .update(
                &gpu,
                &mut [MorphUpdate {
                    instance: &mut instance,
                    weights: &weights,
                }],
            )
            .unwrap();
        let world = Mat4::from_scale_rotation_translation(Vec3::splat(0.5), Quat::IDENTITY, Vec3::new(-0.5, -0.5, 0.5));
        let mut draw = ModelDraw::new(model.model(), 0, world);
        draw.emissive = Some(Vec3::splat(0.4));
        draw.outline = Some(Outline {
            color: Vec3::X,
            width: 0.1,
        });
        let eye = Vec3::new(0., 0., -2.);
        renderer
            .prepare_with_morphs(&gpu, Mat4::IDENTITY, eye, &[draw], &[], &[Some(&instance)])
            .unwrap();
        let actual = render_to_rgba(&gpu, 64, 64, wgpu::Color::BLACK, |pass| renderer.draw_opaque(pass));
        renderer.set_second_view(&gpu, Mat4::IDENTITY, eye);
        let second = render_to_rgba(&gpu, 64, 64, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque_view(pass, &|_| true)
        });
        let mut posed = asset.model.clone();
        let expected = asset.deform_primitive(0, &weights, None).unwrap();
        posed.primitives[0].positions = expected.positions;
        posed.primitives[0].normals = expected.normals;
        draw.model = renderer.upload(&gpu, &posed, mode);
        renderer.prepare(&gpu, Mat4::IDENTITY, eye, &[draw], &[]);
        let expected = render_to_rgba(&gpu, 64, 64, wgpu::Color::BLACK, |pass| renderer.draw_opaque(pass));
        renderer.set_second_view(&gpu, Mat4::IDENTITY, eye);
        let expected_second = render_to_rgba(&gpu, 64, 64, wgpu::Color::BLACK, |pass| {
            renderer.draw_opaque_view(pass, &|_| true)
        });
        assert!(expected.as_chunks::<4>().0.iter().any(|p| p[0] != 0));
        // Floating-point normal normalization can change a lit pixel by one
        // quantization step. The silhouette and shading must still match.
        assert!(actual.iter().zip(&expected).all(|(&a, &b)| a.abs_diff(b) <= 1));
        assert!(second.iter().zip(&expected_second).all(|(&a, &b)| a.abs_diff(b) <= 1));
    }
}
