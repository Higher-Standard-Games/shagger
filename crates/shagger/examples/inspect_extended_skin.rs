//! Inspect the influence counts in a GLB using the extended importer.
use shagger::loader::model::gltf_model::GltfModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: inspect_extended_skin <model.glb>")?;
    let bytes = std::fs::read(path)?;
    let (model, secondary) = GltfModel::from_glb_rigged_extended(&bytes)?;
    let posed = GltfModel::from_glb_extended(&bytes)?;
    let mut extended_primitives = 0;
    let mut vertices_over_four = 0;
    let mut max_influences = 0;
    for (primitive, extra) in model.primitives.iter().zip(&secondary) {
        let Some(skin) = &primitive.skin else { continue };
        extended_primitives += usize::from(extra.is_some());
        for (i, weights) in skin.weights.iter().enumerate() {
            let count = weights.iter().filter(|&&w| w > 0.0).count()
                + extra
                    .as_ref()
                    .map_or(0, |s| s.weights[i].iter().filter(|&&w| w > 0.0).count());
            vertices_over_four += usize::from(count > 4);
            max_influences = max_influences.max(count);
        }
    }
    if posed
        .primitives
        .iter()
        .any(|p| p.positions.iter().chain(&p.normals).flatten().any(|x| !x.is_finite()))
    {
        return Err("nonfinite CPU posed geometry".into());
    }
    println!(
        "{} skins, {} primitives, {extended_primitives} extended primitives, {vertices_over_four} vertices with >4 influences, {max_influences} maximum influences",
        model.skeleton.skins.len(),
        model.primitives.len(),
    );
    Ok(())
}
