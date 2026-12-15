# Rendering

> Behaviour: SHAG's [Render variables](https://shag.dev/manual/guides/render-variables.html), [Lighting system](https://shag.dev/manual/guides/lighting-system.html) and [Shader system](https://shag.dev/manual/guides/shader-system.html). The goal is the browser's picture (RUST.md 8 and 21).

Source: `crates/shagger/src/rendering/`, `lighting/`, `effects/`, `babylon/`.

SHAG draws with Babylon.js on WebGL2 or WebGPU. SHAGGER draws with wgpu, which runs on Vulkan, Metal, DirectX 12 and OpenGL, and ports the parts of Babylon the picture depends on into `babylon/`. Shaders are WGSL, kept beside the renderers that use them (`world.wgsl`, `model.wgsl`, `sky.wgsl`, `fog.wgsl`, `water/unified_water.wgsl`, `effect_quad.wgsl`, `hud_2d.wgsl`).

## The device

`rendering::gpu::Gpu` holds wgpu's instance, adapter, device and queue.

- `Gpu::new(instance, Some(&surface))` makes a device that can present to a window's surface.
- `Gpu::headless()` makes one with no surface, for tests, screenshots and machines without a display. It finds a software adapter (llvmpipe, WARP) when there is no GPU.
- `Gpu::with_options(instance, surface, &options)` and `Gpu::headless_with_options(&options)` take a `GpuOptions`: the power preference, wgpu's memory hints, and whether to ask for timestamps and BC textures. `GpuOptions::default()` is what `Gpu::new` asks for (the fast GPU, `MemoryHints::Performance`, both features where the GPU has them). `GpuOptions::lean()` is for programs that only draw 2D: `MemoryHints::MemoryUsage` allocates GPU memory in 4 and 8 MB blocks instead of 64 and 128 MB, and neither feature is asked for.
- `Gpu::describe()` names the adapter and backend, for logs.

`Gpu`, `offscreen`'s 2D helpers, `hud_2d_renderer` and the `ui` 2D batch and fonts live in the `shagger_2d` crate, re-exported here at the same paths.

wgpu's backends are `shagger`'s features `dx12`, `vulkan`, `metal`, `gles` and `webgpu`, all on by default (each also turns on `shagger_2d`'s). A program that needs fewer turns `default-features` off and names the ones it wants; a backend left out costs no binary size (its driver bindings, its shader language in naga) and is never tried.

The window and its event loop belong to the game (wash-fps-rust's `window.rs`), which owns winit and the surface.

## What draws what

| Renderer | Draws | SHAG |
| --- | --- | --- |
| `world_geometry::WorldGeometry` | the map's faces as vertex and index buffers, batched as `BspMeshBuilder.buildAll` batches them | `loader/bsp/BspMeshBuilder.ts` |
| `world_renderer::WorldRenderer` | the world's material passes with their blend, alpha test, cull and depth state; animated stages; lightmaps and deluxe maps; normal, gloss and glow maps; authored cubemaps; movers; soft particles | Babylon materials and SHAG's material plugins |
| `world_culling`, `frustum` | PVS and frustum culling | `loader/bsp/PvsCuller.ts` |
| `sky_renderer::SkyRenderer` | the far box, first, unlit and without depth | `SkyboxLoader.ts`, `BspMeshBuilder.applySkybox` |
| `model_renderer::ModelRenderer` | glTF models lit as Babylon's `PBRMaterial` with the scene's hemispheric and directional lights, skinned or not, with outlines | Babylon's glTF loader and PBR material |
| `water::*` | every liquid surface through one material, with disturbances, probes, reflections of players and lighting | `rendering/water/` |
| `world_fog_controller` | the world fog's uniforms from the map's fog and the `r_fog` cvars, as Warfork's `r_main.c` decides | `WorldFogController.ts`, `AtmosphericFogShader.ts` |
| `dynamic_lights` | point lights from the weapon's `PointLightPool`, each stopping at its range | `DynamicLightCluster` |
| `effect_quad_batch`, `weapon::*` | particles, trails, beams, explosions, muzzle flashes, sparks and marks | `src/engine/weapon` |
| `lighting::*` | the sky lights and emissive map surfaces | `src/engine/lighting` |

Babylon culls dynamic lights by screen tile and depth slice. Since every light still stops at its range, each surface here loops over all of them.

A lightmap byte of 255 gives the map's lightmap intensity, as SHAG's `MapLoader` sets it (`lightmap_intensity_for`): 3 for a Quake 3 (IBSP) map, the authored `_lightingintensity` (2 by default) for a Warsow (FBSP) one, times `r_lightmapscale`, read when the world is built. `WorldRenderer::lightmap_level` returns it.

## The frame

As SHAG's `DefaultRenderingPipeline` with `hdr: true` does, the scene renders into `hdr_target::HdrTarget` (half floats with depth), then image processing (`babylon::post_processes::image_processing_post_process`: exposure, contrast and the vignette) writes the output, and FXAA (`fxaa_post_process`) smooths its edges. `effects::color_correction_post_process` adds the colour-blindness correction. The 2D HUD and egui draw over the result ([UI](./ui.md)).

## Watercolour

`r_watercolor 1` paints the frame as a watercolour on paper, as SHAG's `WatercolorPostProcess`, `WashTonesPlugin` and `PaintedLightmaps` do (SHAG `staging`, synced at `563fd11`). It has three parts, all driven by the `r_watercolor_*` cvars (`effects::watercolor_cvars`, registered with the render variables):

| Part | Module | What it does |
| --- | --- | --- |
| The pass | `effects::watercolor_post_process` | over the HDR target, before image processing: the scene's colour turned into pigment density, blurred, then edges, colour bleeding, granulation into the paper, a wobbling ink outline from depth, and the paper with its relief |
| Flat tones | `rendering/world.wgsl`, `WorldRenderer::set_wash_tones` | the light a world surface gets flattened into three tones (deep, shade, lit), with ragged borders that stay on the surface (`r_watercolor_tones`) |
| Painted lightmaps | `effects::painted_lightmaps` | `r_watercolor_mode 1`: a Q3 map's lightmaps painted once, on a thread, with brush dabs and a wet-paper simulation, so nothing slides over the world when the camera turns |

A game owns its frame, so it wires the style with `effects::post_processing_manager::Watercolor`:

```rust
// When a map loads (and set_map(None) before it unloads):
watercolor.set_map(Some(PaintedLightmaps::new(&bsp, &geometry, f64::from(world.lightmap_level()))));
// Each frame, before WorldRenderer::prepare:
with_cvars(|cvars| watercolor.update(cvars, &gpu, Some(&mut world), dt));
// After the scene, instead of hdr.resolve:
let config = watercolor.image_processing(&config); // no vignette on bare paper
let painted = watercolor.apply(&gpu, &mut encoder, &hdr, &camera);
hdr.resolve_through(&gpu, &mut encoder, &post, &config, painted, &output);
```

With `r_watercolor 0` (the default) `apply` returns `None`, the tones stay off and the frame is what it was. The paper and the painter are CPU code in `shagger_shared::effects`, checked byte for byte against SHAG's TypeScript (`tests/watercolor_golden.rs`).

Differences from SHAG: the pass reads the scene's own depth buffer (Babylon renders a separate depth map that leaves out blended meshes; here those never wrote depth either). The tones are on the world's StandardMaterial surfaces; SHAGGER's models draw as PBR, which SHAG's tones leave alone too. An FBSP map keeps its layered lightmaps, as in SHAG.

## Sprites and nearest texels

HD-2D pixel sprites (`sprites`) draw with their own pipelines over the scene's depth: the cut-out sprites with the opaque world, their planar shadows and glows with the blended surfaces. [Game modules](./game-modules.md#drawing-sprites) covers the API. `WorldRenderer::set_image_sampling(ImageSampling::NearestTexels)` (`rendering::texture_sampling`, SHAG's `TextureSampling`) samples the world's image textures nearest, for the picmipped pixel look; lightmaps keep their filtering.

## HD-2D passes

SHAG's diorama (tilt-shift depth of field, mist, height haze, grade, mood grade with lookup tables, vignette, spotlight, shade field, grain and the pixel cone light), Kuwahara and ink passes are `effects::diorama_post_process`, `effects::kuwahara_post_process` and `effects::ink_post_process`. They run between the scene and image processing, as the watercolour does; [Game modules](./game-modules.md#full-screen-passes) shows the chain. Their depth is `effects::view_depth::ViewDepth`: the scene's depth buffer turned into camera-space Z (0 where nothing was drawn) in a full-float target, which stands in for the Babylon `DepthRenderer` SHAG renders. Surfaces that do not write depth are left out of it, as SHAG leaves blended meshes out.

### Pixel layer and see-through

SHAG's pixel layer is `rendering::pixel_layer`: the game draws chosen models into the layer's own small target (screen size over `pixel_size`) and leaves them out of the scene, and the layer's composite, first in the pass chain, puts them back as big square pixels where they are nearer than the scene, with outlines, inner edges, Kuwahara cleanup and colour levels. Its depth (`depth_map()`) goes to the diorama and ink as their extra depth.

SHAG's see-through is `rendering::see_through`. The cut is part of the world's shader (`world.wgsl`, `WorldRenderer::set_see_through`): every world fragment inside the circle round the target, nearer the camera than the target and above its feet, is discarded with an ordered dither on the rim, or only inside the blocker boxes when the game gives them. Because cut fragments never write depth, the depth every later pass reads already has the cut taken out, which SHAG does with `cutDepth`. A ghost pass draws the same cut fragments' distance and rim into a small float target, and the ink pass outlines them over the scene. Models are not cut, and the `cap` setting (painting the insides the cut lays bare in one colour) is not drawn yet: it needs the world's back faces drawn while the cut is on.

### Lights over baked light

SHAG's lamps over a baked map are `lighting::flicker_lights` (fire and torch flicker) and `lighting::switched_lights` (lamps the game turns on and off, warming up and cooling down). Both give `DynamicLight`s for `WorldRenderer::set_dynamic_lights`, which light the lightmapped surfaces as SHAG's point lights do; at most `MAX_DYNAMIC_LIGHTS` (16) reach the shader.

`lighting::caster_shadow_map` is the sun shadow of moving things only (sprites, props): the static shadows are in the lightmaps. Each frame it draws its casters' depth along the sun into an `R32Float` target from an orthographic view round a point, and the world's lightmapped surfaces darken where they are behind a caster (`WorldRenderer::set_caster_shadow` and `set_caster_shadow_map`, SHAG's `BspCasterShadowPlugin`), with soft edges, optional drifting cloud shadow, relief from the bump and a pixel grid. The darkening is applied after the world's own shading and before fog. Models are not receivers.

`lighting::grid_lit_meshes` lights meshes that have no lightmap from the map's light grid, as vertex colours.

`lighting::reflection_volumes` gives up to four boxes of a map wet, reflecting surfaces (SHAG's `ReflectionVolumes` and `BspReflectionPlugin`). Each volume captures one 256-pixel cube of the static world and sky, with mipmaps, from a point inside it, and every lightmapped surface inside the box adds the cube's reflection, box-projected round the volume, over a slightly darkened colour; puddles make flat mirror pools where world noise says water stands. The capture draws the world six times with its own camera, so call `capture` outside a frame and `prepare` the world again after it; while it runs the surfaces bind blank cubes, since a texture cannot be read while it is drawn into. The reflection is added after the caster shadows and before fog.

### Day and night

SHAG's mixed lightmaps are `lighting::lightmap_mixer`: a map's light baked once per light source (sky, lamps, the sun at several hours, the moon) by the block map compiler, in a sidecar next to the BSP, and mixed live. `LightmapMixer::attach` uploads every set of every page as one texture array (group 0 of the world's shader, beside the lightmap pages), and the world's shader swaps each lightmapped surface's baked light for up to four sets, each times its tint; with direction pages each set lights by N·L with its own direction. `lighting::day_cycle` gives the tints for an hour (`day_cycle_mix`, with cloud cover and lightning) and the sun's direction (`sun_direction_at`), and `sample_grid` the mixed light grid for sprites and models. A map whose sets would pass the device's `max_texture_array_layers` keeps its single bake; SHAG splits such maps into runs of pages, which one array per world cannot.

`loader::bsp::tile_neighbours` draws the tiles of a world cut into maps on a grid round the loaded one, each its own `WorldRenderer` over geometry moved by its offset.

## Offscreen frames

`rendering::offscreen` renders into an `Rgba8Unorm` image and reads it back, for screenshots, the visual parity harness (RUST.md 8.3) and tests. `render_to_rgba` takes a closure that records into the main pass; the `render_hdr_*` variants run the HDR target and image processing, with an overlay or a UI pass on top. `begin_main_pass`, `begin_overlay_pass` and `begin_ui_pass` give a windowed frame the same passes.

`rendering::model_stage` is the native side of SHAG's preview scenes (wash-fps `WeaponPreview.ts`, `PlayerTeamPreview.ts`): a few models drawn into an image that an egui panel shows.

## Optional static model lightmaps (native extension)

Existing `GltfModel::from_glb` and `ModelRenderer::upload` remain the default path. An application that has baked static lighting may instead use `GltfModel::from_glb_with_lightmap_uvs` to read `TEXCOORD_1` in primitive order, and `ModelRenderer::upload_lightmapped` with the resulting streams, a shared `Rgba8Image` atlas and positive intensity range. No fields in the existing public model structs are changed.

Supply diffuse direct + indirect irradiance without receiver albedo, encoded per RGB channel as `pow(clamp(irradiance / range, 0, 1), 1/2.2)`. The texture must be treated as data rather than automatically sRGB-decoded. UV0 still controls the original base-color, normal and material maps. Where UV1 exists on an opaque lit primitive, the bake replaces runtime diffuse illumination; runtime specular and emissive remain. Missing UV1 and transparent/unlit/StandardMaterial draws retain ordinary lighting. This is for fixed geometry, not animated or streamed meshes. The bake is uploaded uncompressed at one mip level to avoid atlas-island bleeding; island-aware mip filtering and directional irradiance are future work.

A lightmap can have a second state, such as with the doors shut. `ModelRenderer::upload_lightmapped_blend` takes a `LightmapBlend`: another atlas of the same size, encoding and range, and for each texel the up to three groups that change it, with their weights (`LightmapBlend::texel`). `ModelRenderer::set_lightmap_blend` sets how far each group is toward the other atlas, so the light through one door changes without the others. Texels of group 0 always show the first atlas; there are 31 more groups. The blend is in linear light. Where groups meet, fade their weights from texel to texel, or the edge shows.

This path is independent of BSP lighting and requires explicit opt-in by the caller. A model without a lightmap needs no asset or application changes.

## Optional specular environment probe

`rendering::reflection_probe::SpecularProbe` contains a prefiltered cubemap in engine coordinates. Supply linear RGB floats for faces `+X, -X, +Y, -Y, +Z, -Z`, top-down rows, with a power-of-two base face and descending mip sizes. The first level is sharp and the final level represents roughness one; intermediate perceptual roughness levels are evenly spaced. SHAGGER uploads the data as linear RGBA16Float, so a cubemap sample and its mip interpolation operate in radiance space instead of display color space.

Call `ModelRenderer::set_specular_probe(gpu, Some(&probe))` before `prepare` to enable environment specular on lit PBR models. `None` disables it. This is one global, distant probe per model renderer; it is not a local parallax-corrected reflection, nor does it provide diffuse irradiance. It complements baked diffuse lightmaps. Legacy per-draw `ReflectionFill` takes precedence, and StandardMaterial, BSP, movement and simulation are unchanged. The default remains disabled.

## Render variables

`render_vars::register_render_vars(cvars)` registers SHAG's `r_*` variables with their defaults, ranges and words, plus the ones SHAG's `PostProcessingManager.ts` owns (`r_cel_outlines`, `r_colorcorrection`, `r_colorcorrection_strength`, `r_colorsimulation`). The settings screen and the console read and write them as in the browser. `render_toggles` ports `RenderToggles.ts`, the frame-cost switches (`r_dynamiclight`, `r_marks`, `r_gibs`, `r_teleport_ghost`) that the video page's presets turn off.

## BC7 texture compression

Native only. Map and model textures are compressed to BC7 on the GPU as they upload, by `block_compression`'s WGSL port of Intel's ISPC texture compressor. SHAG's browser build uploads RGBA8, four bytes a texel; BC7 takes one, so a map's textures need a quarter of the memory.

`r_texture_compression` chooses:

| Value | Effect |
| --- | --- |
| 0 | off: every texture uploads as RGBA8 |
| 1 (default) | on a hardware GPU |
| 2 | on a software renderer and on Direct3D 12 too |

A software renderer decodes BC7 on every sample and has no video memory to save, so it keeps RGBA8 unless the value is 2. So does Direct3D 12 on Windows: wgpu compiles the compressor's shaders there with FXC, which takes minutes on the BC7 kernels and would hang the window as the first map loads. Textures whose size is not a multiple of the 4×4 block, and devices without BC support, upload uncompressed. BC7 is lossy: the picture differs from the browser's by the compression error, which `r_texture_compression 0` removes.

## The Babylon folder

`crates/shagger/src/babylon/` holds the code ported from Babylon.js, under Apache-2.0: the `Vector3` arithmetic whose operation order the collision code must reproduce, `Quaternion.RotationYawPitchRoll` and `Matrix.Compose` for the sprites' matrices, the texture matrix, `StandardMaterial`'s lighting terms, mesh builders, image processing and FXAA, `AnimatorAvatar`'s retargeting and the ragdoll helper. Babylon code goes in that folder and nowhere else ([Contributing](../contributing/index.md#licences)).

## Not drawn as SHAG draws yet

The module comments say where the port is short of SHAG. At the time of writing, `world_renderer` leaves out `$cubemap` reflection passes, and `skybox_loader` the cloud layers and the sky sphere, which no shipped map uses.
