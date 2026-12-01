# Extended glTF skinning (opt-in)

The existing `GltfModel::from_glb_rigged` and `ModelRenderer::upload`
continue to load and draw four influences per vertex. Models, structure
literals, palettes, first vertex stream and existing shaders remain compatible.

For an asset exported with `JOINTS_1` and `WEIGHTS_1`:

```rust,ignore
let (model, secondary) = GltfModel::from_glb_rigged_extended(&bytes)?;
let handle = renderer.upload_extended_skin(
    gpu, &model, |_| ModelMaterialMode::Lit, &secondary,
)?;
```

Set `ModelDraw::skin` and supply the joint palette exactly as before.
Keep the secondary data alongside the model, including when rebuilding
GPU resources after device loss. The second stream is optional per
primitive; primitives without it use the original four-weight pipeline.
Do not pass the extracted extended model to the ordinary upload API
without its secondary stream, as the primary four weights alone are
not the complete skin.

The importer normalizes both weight sets together, validates the paired
streams and joint indices, and keeps the original bind mesh. The
secondary stream adds 32 bytes per GPU vertex on extended primitives
only. Lit, outline, outline depth and StandardMaterial variants use
both streams, and outline normal smoothing considers both sets.
The opt-in importer rejects additional indexed influence sets beyond eight.

`GltfModel::from_glb_extended` supplies CPU-posed geometry using both
sets at the first keyframe, for numerical validation or static posing.
The existing Washoi-specific player fitting/retargeting helpers still
consume the original four-weight API; general extended characters
should use the opt-in renderer and authored rig transforms.

Tests use a triangle with eight equally weighted joints translated
from zero to seven units. The expected displacement is 3.5 units
(the legacy first four alone yield 1.5). The test suite also validates
bad stream counts, missing paired streams and out-of-range joints,
checks the four-weight import path, and compares an offscreen GPU draw
with the CPU-posed geometry when a GPU adapter is available.

The generic inspection example can validate real exports without any
dependency on project-specific assets:

```text
cargo run -p shagger --example inspect_extended_skin -- path/to/model.glb
```
