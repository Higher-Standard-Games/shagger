//! Synthetic compute-only morph benchmark; wall time includes submission
//! and GPU completion, not a full scene or a timestamp-only GPU measurement.
use std::time::Instant;

use glam::{Mat4, Vec3};
use shagger::loader::model::{
    gltf_model::{GltfModel, ModelPrimitive, Skeleton},
    gltf_morph::{MorphModel, MorphTarget, PrimitiveMorphs},
};
use shagger::rendering::{
    gpu::Gpu,
    model_renderer::{ModelMaterialMode, ModelRenderer},
    morph_compute::{MorphCompute, MorphUpdate},
    offscreen::OFFSCREEN_FORMAT,
    wgpu,
};

const VERTICES: usize = 30_000;
const TARGETS: usize = 52;
const ACTIVE: usize = 8;
const FRAMES: usize = 30;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::headless()?;
    println!("{}", gpu.describe());
    let positions = (0..VERTICES)
        .map(|i| [(i % 200) as f32 * 0.005, (i / 200) as f32 * 0.005, 0.])
        .collect();
    let primitive = ModelPrimitive {
        name: "Synthetic morph benchmark".into(),
        node: 0,
        node_scale: Vec3::ONE,
        node_matrix: Mat4::IDENTITY,
        positions,
        normals: vec![[0., 0., 1.]; VERTICES],
        uvs: vec![[0.; 2]; VERTICES],
        indices: (0..VERTICES as u32).collect(),
        material: None,
        bounds_center: Vec3::ZERO,
        creation_order: 0,
        skin: None,
    };
    let targets: Vec<_> = (0..TARGETS)
        .map(|i| MorphTarget {
            positions: Some(vec![[0.001 * i as f32, 0.002, 0.]; VERTICES]),
            normals: Some(vec![[0.001, 0.002, 0.]; VERTICES]),
            tangents: None,
        })
        .collect();
    let asset = MorphModel {
        model: GltfModel {
            primitives: vec![primitive],
            materials: vec![],
            images: vec![],
            attachment_points: Default::default(),
            skeleton: Skeleton {
                nodes: vec![],
                skins: vec![],
            },
        },
        secondary_skin: vec![None],
        morphs: vec![Some(PrimitiveMorphs {
            targets: targets.into(),
            names: (0..TARGETS).map(|i| format!("Target{i}")).collect(),
            default_weights: vec![0.; TARGETS],
        })],
        clips: vec![],
    };
    let mut renderer = ModelRenderer::new(&gpu, OFFSCREEN_FORMAT);
    let compute = MorphCompute::new(&gpu);
    let model = compute.upload(&gpu, &mut renderer, &asset, |_| ModelMaterialMode::Lit)?;
    let mut instances = (0..16)
        .map(|_| compute.create_instance(&gpu, &model, 0))
        .collect::<Result<Vec<_>, _>>()?;
    let mut weights = [[0.; TARGETS]; 16];
    gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
    println!(
        "{VERTICES} vertices, {TARGETS} targets, {ACTIVE} active; {} MiB shared delta storage",
        (VERTICES * TARGETS * 24) as f64 / 1048576.
    );
    for count in [1, 4, 8, 16] {
        let start = Instant::now();
        for frame in 0..FRAMES {
            for (i, weights) in weights[..count].iter_mut().enumerate() {
                for (j, weight) in weights[..ACTIVE].iter_mut().enumerate() {
                    *weight = 0.5 + 0.4 * ((frame + i + j) as f32 * 0.2).sin();
                }
            }
            let mut updates: Vec<_> = instances[..count]
                .iter_mut()
                .zip(&weights)
                .map(|(instance, weights)| MorphUpdate { instance, weights })
                .collect();
            compute.update(&gpu, &mut updates)?;
            gpu.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        println!(
            "{count:>2} instances: {:.3} ms/frame (submit + wait)",
            start.elapsed().as_secs_f64() * 1000. / FRAMES as f64
        );
    }
    Ok(())
}
