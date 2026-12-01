//! Inspect the morph targets and default CPU-deformed mesh in a GLB.
use shagger::loader::model::gltf_morph::MorphModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("usage: inspect_morph <model.glb>")?;
    let asset = MorphModel::from_glb(&std::fs::read(path)?)?;
    for (i, morph) in asset.morphs.iter().enumerate() {
        let Some(morph) = morph else { continue };
        let vertices = asset.deform_primitive(i, &morph.default_weights, None)?;
        println!(
            "{}: {} vertices, {} targets, defaults {:?}, first position {:?}",
            asset.model.primitives[i].name,
            vertices.positions.len(),
            morph.targets.len(),
            morph.default_weights,
            vertices.positions.first(),
        );
        println!("  {:?}", morph.names);
    }
    for clip in &asset.clips {
        for channel in &clip.channels {
            println!("{} node {} at 0.5s: {:?}", clip.name, channel.node, channel.sample(0.5));
        }
    }
    Ok(())
}
