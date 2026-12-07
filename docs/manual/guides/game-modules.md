# Game modules

> Behaviour: SHAG's [Game Modules](https://shag.dev/guides/game-modules.html) guide. These are the optional modules that came to SHAG from its research game (an isometric HD-2D game) so other games can share them. Each does nothing until a game makes one; Washoi uses none.

SHAGGER ports them wave by wave. This page lists what is ported, where it lives and where the Rust differs. Synced with SHAG `staging` at `563fd11` (changelog v1.0.7).

## Ported

| SHAG module | SHAGGER | Notes |
| --- | --- | --- |
| `core/Random.ts` | `shagger_shared::core::random` | `SeededRandom` (Mulberry32), `hash01`, `place_hash01`. Bit for bit with V8. |
| `core/Color.ts` | `shagger_shared::core::color` | `Rgb` is `[f64; 3]`, so a NaN carries through as in JavaScript. |
| `core/GameClock.ts` | `shagger_shared::core::game_clock` | No singleton: a game owns its `GameClock`. Events are a `ClockEvent` (its `name()` is SHAG's string); `on` returns the id `off` takes. Days, hours and minutes are `f64`. Bit for bit with V8. |
| `core/CvarTable.ts` | `core::cvar_table` | No `onChange`: read the values, and `Cvars::serial` says when any changed. |
| `core/CvarConfig.ts` | `core::cvar_config` | `exec` takes the command registry and its context, and runs synchronously. |
| `loader/bsp/EntityKeys.ts` | `loader::bsp::entity_keys` | Positions are `shagger_shared` `Vec3` in Babylon axes. |
| `physics/TiledCollision.ts` | `shagger_shared::physics::tiled_collision` | `GroundCollision` is a trait, implemented for the sweep backend, `&mut`, `Box` and `Rc<RefCell<_>>`. |
| `movement/GroundPath.ts` | `shagger_shared::movement::ground_path` | The search owns its probe (`paths.probe`). Bit for bit with V8. |
| `movement/GroundWalker.ts` | `shagger_shared::movement::ground_walker` | The walker owns its collision through the probe; no `onLoadedMap` (no global collision manager), pass the map's backend to `GroundWalker::new`. Bit for bit with V8. |
| `movement/SideWalk.ts` | `shagger_shared::movement::side_walk` | A walker does not keep the map and lifts: `go_to`, `steer`, `nearby_link` and `update` take them. "No floor" is `None` where SHAG writes -1. Bit for bit with V8. |
| `movement/ArcadeCar.ts` | `shagger_shared::movement::arcade_car` | Bit for bit with V8. |
| `camera/IsometricCamera.ts` | `camera::isometric_camera` | Drives a `babylon::cameras::ArcRotateCamera` passed to each call. |
| `camera/SideViewCamera.ts` | `camera::side_view_camera` | As above; `update` takes the view's aspect and `pick` the view's size in render pixels. |
| `sprites/LitSprite.ts` | `sprites::lit_sprite` | `LitSprite.keepHue`, `gridSource`, `occlusion`, the frame time and `Math.random` come in a `SpriteLightContext`; `bsp_light_grid(bsp)` is `BspManager.getLightingInto`. `set_glow` takes a closure that changes the settings; `clear_glow` is `setGlow(null)`. Bit for bit with V8. |
| `sprites/LitSpriteBatch.ts` | `sprites::lit_sprite_batch` | Keeps the thin-instance buffers per frame kind; the GPU draws every kind in one call. Bit for bit with V8. |
| `sprites/SpriteEdgePlugin.ts` | `sprites::sprite_edge_plugin`, `sprite.wgsl` | Part of the sprite shader, its state per instance. |
| `sprites/SpriteGlow.ts` | `sprites::sprite_glow`, `sprite.wgsl` | Bit for bit with V8 on the CPU side. |
| `sprites/ScatterSprites.ts` | `sprites::scatter_sprites`, `scatter_sprites.wgsl` | No observer: call `before_render(light_at)` once a frame and `prepare(.., time)` with the clock. Never culled. Bit for bit with V8 on the CPU side. |
| `sprites/VoxelGrid.ts` | `shagger_shared::sprites::voxel_grid` (re-exported at `sprites::voxel_grid`) | Throws are `VoxelGridError`s; a paint is a `Paint` (`Index` or `Each`); `box` is `box_`. Colours are numbers as in JavaScript, stored as a `Uint8Array` stores them. Grids and bakes bit for bit with V8. |
| `sprites/StackedSprite.ts` | `sprites::stacked_sprite`, `stacked_sprite.wgsl` | The root is the sprite's `position`, `rotation` and `scaling`; `update` takes a `SpriteLightContext`. `instance`, `paint_instance` and `shadow_instance` hand it to the GPU: `StackPipelines` draws a `StackMesh` (the slices) with a `StackDraw` (a frame's copies) over a sheet from `stack_texture`; the shadow goes to a `SpriteDrawList`'s `shadows`. `paint` is a flag; the paint sheet is the game's. Geometry, light, paint, root matrix and shadow bit for bit with V8. |
| `sprites/StackBatch.ts` | `sprites::stack_batch` | `build` and `update` take the seconds since the batch was made (for the bob) and a `SpriteLightContext`; `glow` and `glow_layers` say how many glow sheets there are. `instances` and `glow_instances(k)` go to `StackPipelines::draw_slices` and `draw_glow`. Matrices, light and glow buffers bit for bit with V8. |
| `animation/RigClip.ts` | `shagger_shared::animation::rig_clip` (re-exported at `animation::rig_clip`) | `RigClip::new(bytes, RigAnimation::Index(0) or Name(..))`; errors (and an accessor reading past the binary chunk, where a `DataView` throws) are `RigClipError`s. `sample` and `rest` take the pose to fill. Poses bit for bit with V8. |
| `animation/RigPoseTools.ts` | `shagger_shared::animation::rig_pose_tools` (re-exported at `animation::rig_pose_tools`) | Joints are `i64` (-1 for none, read as NaN); the joints `relax_upper_body` needs are kept on the clip. Bit for bit with V8. |
| `sprites/rig/RigFigure.ts` | `shagger_shared::sprites::rig::rig_figure` (re-exported at `sprites::rig::rig_figure`) | A `Part` holds the shared fields and its `PartShape` (`Tube` or `Ball`); a paint returns `None` for the part's own slot. Indices, depths, parts and colours bit for bit with V8. |
| `sprites/RigSprite.ts` | `sprites::rig_sprite` | The picture goes to a `RigSpriteTexture` (`upload` takes the GPU). SHAGGER's `LitSprite` has no vertical scale, so the stretch is `RigSprite::scale_y`: draw `RigSprite::instance` and `glow_instance`, and the sprite's own `shadow_instance`. Placement and matrix bit for bit with V8. |
| `sprites/WalkMask.ts` | `shagger_shared::sprites::walk_mask` (re-exported at `sprites::walk_mask`) | Points are `Vec3`s; the options are whole (`..WalkMaskOptions::default()` for SHAG's partial ones). Answers and solid tests bit for bit with V8. |
| `sprites/CritterSprites.ts` | `sprites::critter_sprites` | The game calls `before_render(now, view, light_at)` once a frame with the clock in seconds and the camera's view matrix (`None`: no camera), and passes the light source to it and to `build`; `CritterKind.move` is `moving`. Drawn with a `CritterPipelines` made over the `SpritePipelines`. States, timers and vertex buffers bit for bit with V8. |
| `sprites/ModelSprite.ts` | `sprites::model_sprite`, `model_sprite.wgsl`, `model_sprite_merge.wgsl` (the camera: `babylon::cameras::target_camera`) | The model is a list of meshes, each with its `SourceMaterial` (or none), given to `ModelSprite::new`; `update(pose_key, &root, eye)` takes the root's place and turn (`ModelRoot`) and the view camera's position. `body`, `bandCount`, `flatLevels` and `colorLevels` are `set_body`, `set_band_count`, `set_flat_levels` and `set_color_levels`; the layer masks are `mesh_layer_mask` and `sprite_layer_mask`, and `isModelSpriteQuad` and `isModelSpritePart` are not needed. The game uploads each mesh to a `ModelSpritePipelines` (`upload_mesh`) and calls `ModelSpriteCapture::capture` each frame, which draws, merges and makes mipmaps only when `needs_capture` (SHAG's refresh counter); the sprite draws over the capture's `sheet` with `instance` and `glow_instance` (stretched by `scale_y`, as `RigSprite`'s) and its own `shadow_instance`. The body draws with a `ModelSpriteBody`. Image processing is taken as the identity, as for the other sprites. Camera, snapping, capture key, settings and band uniforms bit for bit with V8. |
| `sprites/SpriteMaterials.ts` | `sprites::sprite_materials` | One set of wgpu pipelines (`SpritePipelines`) for sprites, shadows, glows and scatter; `SpriteSheetTexture` and `SpriteDrawList`. |
| `effects/DioramaPostProcess.ts` | `effects::diorama_post_process` (numbers: `shagger_shared::effects::diorama_post_process`) | `apply` runs over a `PassInput` and returns its colour; `focusDistance` and `extraDepth` are `apply` arguments; `lut_textures` and `shade_map` are fields. Depth comes from `ViewDepth` (the scene's depth buffer as camera-space Z). `refresh` is not needed. Uniforms bit for bit with V8. |
| `effects/GradeProfiles.ts` | `shagger_shared::effects::grade_profiles` | `GradeMixer` (`define`, `push`, `pop`, `set_zones`, `update`), `blend`, `lut_strip`. Bit for bit with V8, including a SHAG quirk: a profile's lift, gamma, gain and tint lerp the running result rather than adding to neutral (the neutral and the result share one array there). |
| `effects/LowMist.ts` | `effects::low_mist`, `low_mist.wgsl` | No observer: `before_render(now)` with the clock in seconds, then `prepare` and `draw` with the blended surfaces. Every layer is one mesh and one draw (the seed per vertex). `mistColor` holds the mist's own colour once set, as Babylon keeps the reference (`mist_color(i)`). Layers and uniforms bit for bit with V8. |
| `effects/SmokePlumes.ts` | `effects::smoke_plumes`, `smoke_plumes.wgsl` | `before_render(delta_ms, view)` with the frame's milliseconds and the active camera's view matrix (`None`: no camera); `uniforms()` returns what the observer set (wind and colours follow their fields once set, as Babylon's references do). Mesh and uniforms bit for bit with V8. |
| `effects/LightShafts.ts` | `effects::light_shafts`, `light_shafts.wgsl` | `before_render(delta_ms, eye)` with the camera's position. Mesh and uniforms bit for bit with V8. |
| `effects/Searchlight.ts` | `effects::searchlight`, `searchlight.wgsl` (the cone: `babylon::meshes::cylinder_builder`) | `before_render(now, eye)`; each beam keeps its lamp node's turn, and `world_matrix()` is the cone's world matrix (cone, arm, lamp) as Babylon computes it. The cones are moved to the world on the CPU and drawn as one mesh. Cones, turns, world matrices and uniforms bit for bit with V8. |
| `effects/GlowMarker.ts` | `effects::glow_marker`, `glow_marker.wgsl` (the meshes: `babylon::meshes::ground_builder`, `cylinder_builder`) | `new(name, options, random)` takes the `Math.random()` that starts its clock; `update(dt)` as in SHAG, then `prepare` and `draw` (ring, then column). The column is baked from the builder's f64 arrays, as Babylon bakes them. `pow(x, 2.0)` is `x * x` in WGSL, where `pow` is undefined below 0. Meshes, world matrices and uniforms bit for bit with V8. |
| `lighting/PixelConeLight.ts` | `lighting::pixel_cone_light` (numbers: `shagger_shared::lighting::pixel_cone_light`) | `CONE_LIGHT_WGSL` is appended to the diorama shader; the diorama's `settings_mut().cone` is the lamp. Uniforms bit for bit with V8. |
| `effects/KuwaharaPostProcess.ts` | `effects::kuwahara_post_process` | No attach and detach: `apply` returns `None` while the settings leave it off. |
| `effects/InkPostProcess.ts` | `effects::ink_post_process` (numbers: `shagger_shared::effects::ink_post_process`) | The depths come in `InkDepths` (usually the diorama's `depth_map()`); the marked meshes' depth is a texture the game draws, not a mesh filter. Uniforms bit for bit with V8. |
| `rendering/PixelLayer.ts` | `rendering::pixel_layer`, `pixel_layer.wgsl` (numbers: `shagger_shared::rendering::pixel_layer`) | The game draws the layer's models into `target()` (cleared by `begin`) instead of the scene: there are no `add`, `remove` or `includeIn`. `update(gpu, screen)` builds, resizes and tears down; `apply` is the composite, first in the chain. Uniforms bit for bit with V8. |
| `rendering/SeeThrough.ts` | `rendering::see_through`, `see_through.wgsl`, the cut in `world.wgsl` (numbers: `shagger_shared::rendering::see_through`) | The cut is in the world's shader for every world surface (`WorldRenderer::set_see_through`); models are not cut. `before_render(&SeeView)` is the per-frame observer; `apply` draws the ghost (through a closure, usually `WorldRenderer::draw_geometry`) and the ink. `cutDepth` is not needed and `cap` is not drawn yet (see [Rendering](./rendering.md#hd-2d-passes)). Cut state, `cuts` and ink uniforms bit for bit with V8. |
| `rendering/SeeThroughBlockers.ts` | `shagger_shared::rendering::see_through_blockers` | The BSP comes as a `BrushSource` (`BrushSource::from(&bsp.common)`); boxes are `[f64; 3]` pairs. Bit for bit with V8. |
| `lighting/FlickerLights.ts` | `lighting::flicker_lights` (numbers: `shagger_shared::lighting::flicker_lights`) | `update(delta_ms)` with the frame's milliseconds; the lamps are `DynamicLight`s from `dynamic_lights(&lights)`, given to `WorldRenderer::set_dynamic_lights` each frame. Intensities bit for bit with V8. |
| `lighting/SwitchedLights.ts` | `lighting::switched_lights` (numbers: `shagger_shared::lighting::switched_lights`) | `build` and `update` take the game's `is_on(key)` closure; `dynamic_lights` returns the lamps that are on. Intensities bit for bit with V8. |
| `lighting/GridLitMeshes.ts` | `lighting::grid_lit_meshes` | `add` takes the mesh's positions, normals and world matrix (not a Babylon mesh) and `update` the light grid sampler; the game uploads `colors(i)` as the mesh's vertex colours when `update` returns true. World vertices and colours bit for bit with V8. |
| `lighting/CasterShadowMap.ts` | `lighting::caster_shadow_map`, `caster_shadow_map.wgsl` | A caster is a mesh handed over once (`add_mesh`, `add_caster`) and drawn with world matrices each frame (`set_instances`), each with an image rectangle for sprite frames. `render` draws the map each frame. The view is SHAGGER's own left-handed orthographic camera, used by both the map and its receiver. |
| `loader/bsp/BspCasterShadowPlugin.ts` | `loader::bsp::bsp_caster_shadow_plugin`, the receiver in `world.wgsl` (numbers: `shagger_shared::lighting::bsp_caster_shadow_plugin`) | Part of the world's shader for every lightmapped surface: `world.set_caster_shadow(Some(&caster_shadow_receiver(&map, &settings)))` each frame and `world.set_caster_shadow_map(&gpu, Some(map.view()))` once. Uniforms bit for bit with V8. |
| `lighting/ReflectionVolumes.ts` | `lighting::reflection_volumes` (numbers: `shagger_shared::lighting::reflection_volumes`) | `build(gpu, specs)` makes the cubes; the game calls `capture(gpu, &mut world, sky, mask, near, far)` once the world is built (the mask is SHAG's `include`), and again after `recapture`. `receiver()` goes to `WorldRenderer::set_reflections` each frame. The cubes hold linear light and need no flip. Volumes bit for bit with V8. |
| `loader/bsp/BspReflectionPlugin.ts` | `loader::bsp::bsp_reflection_plugin`, the shading in `world.wgsl` (numbers: `shagger_shared::lighting::bsp_reflection_plugin`) | Part of the world's shader for every lightmapped surface, after the caster shadows. Surfaces whose colour Babylon keeps in display space blend the reflection there. Uniforms bit for bit with V8. |
| `lighting/LightmapMixer.ts` | `lighting::lightmap_mixer`, the mix in `world.wgsl` (numbers: `shagger_shared::lighting::lightmap_mixer`) | `parse_lightmap_sets` reads the sidecar; `LightmapMixer::attach(gpu, &mut world)` uploads one array of every set of every page (kept off when it would pass the device's `max_texture_array_layers`), and `receiver()` goes to `WorldRenderer::set_lightmap_mix` each frame. The mix is part of the world's shader for every lightmapped surface, glow surfaces included. `sample_grid` skips a slot whose set is past the sets, where SHAG throws. Mix, revision and mixed light grid bit for bit with V8. |
| `lighting/DayCycle.ts` | `lighting::day_cycle` (in `shagger_shared::lighting::day_cycle`) | Curves are `Vec<[f64; 4]>`; `DayCycleCurves::default()` is `DEFAULT_DAY_CURVES`. Bit for bit with V8. |
| `lighting/GlowSurfaceArrays.ts` | not needed | SHAG merges the glow surfaces that its mixer turned into separate materials back into few draws. SHAGGER's glow surfaces keep their own material and read the mix in the world's shader. |
| `loader/bsp/TileNeighbours.ts` | `loader::bsp::tile_neighbours` (names and grid: `shagger_shared::bsp::tile_neighbours`) | The game reads each tile's BSP and builds what draws it from closures (usually a `WorldGeometry` moved by `offset_world_geometry` and its own `WorldRenderer`), nearest ring first; loading is synchronous. The atlas, merge and freeze options are Babylon draw savings and are left out. Names and grid bit for bit with V8. |
| `rendering/TextureSampling.ts` | `rendering::texture_sampling` | The world's image textures only: `WorldRenderer::set_image_sampling` swaps between two bind groups per surface. |

`babylon::cameras::arc_rotate_camera` is the part of Babylon's `ArcRotateCamera` the rigs need: the angles, limits, `setTarget`, the view and a picking ray. `to_camera()` hands it to the renderer's `Camera`.

### Drawing sprites

A game makes one `SpritePipelines` for its HDR format, one `SpriteSheetTexture` per sheet image (sampled nearest, as `usePixelSampling` sets, or trilinear for sprites with pixel-art anti-aliasing) and one `SpriteDrawList` per sheet. Each frame it updates the sprites (`update_lighting`, `update`), fills the list (`push_lit_sprite`, `push_batch`), calls `upload` and `SpritePipelines::prepare` with the view-projection, then draws `draw_opaque` with the world's opaque surfaces and `draw_blended` (planar shadows, then glows) with the blended ones. `ScatterSprites` draws itself with the same pipelines.

Sprite stacks draw with a `StackPipelines` made over the `SpritePipelines` (it shares their sheet layout). A game uploads each stack sheet with `stack_texture` (nearest, clamped, no mipmaps, v from the top as SHAG's `stackTexture` makes it) and each model's slices once as a `StackMesh`. Each frame it updates the stacks, uploads their instances into a `StackDraw` per mesh and sheet (`StackedSprite::instance`, `StackBatch::instances`), calls `StackPipelines::prepare` and draws `draw_slices` with the opaque surfaces and `draw_glow` (a batch's `glow_instances` over its glow sheet) with the blended ones. A stack's planar shadow is a sprite shadow: push `shadow_instance` into a `SpriteDrawList`'s `shadows` and draw it over the stack's sheet.

The sprite shader is Babylon's `StandardMaterial` with lighting off as the sprites use it: the art cut out at half alpha, times the sprite's light clamped to 0..1. Scene fog is not applied to sprites. `FilteredRenderList` (a Babylon render-list workaround) and `WorldVertex` (a vertex shader for water, ground light and the see-through ghost) come with the passes that use them.

### Drawing mesh effects

The mesh effects (mist, smoke, light shafts, searchlights, glow markers) each come with a pipelines type made once for the HDR format (`LowMistPipelines::new(&gpu, format)` and so on), built on `rendering::effect_mesh`, SHAGGER's stand-in for the Babylon `ShaderMaterial` they use: one buffer per vertex attribute, one uniform block, the material's blending (`ALPHA_COMBINE`, `ALPHA_ADD`, `ALPHA_ONEONE`), no depth write and both sides. Each frame the game steps the effect (`before_render` or `update`), calls its `prepare(&gpu, &pipelines, view_proj)` and draws it with the blended surfaces, after the opaque world, in a pass that keeps the world's depth.

### Full-screen passes

The HD-2D passes run over the HDR scene before image processing, each taking the previous one's colour. A game chains them in SHAG's order and hands the last colour to `resolve_through`:

```rust
let input = PassInput::scene(&hdr, &camera);
// The pixel layer first, so the models get mist, blur and grading too
let layered = pixel_layer.apply(&gpu, &mut encoder, input, None);
let input = input.with_source(layered.unwrap_or(&hdr.color));
let mut colour = diorama.apply(&gpu, &mut encoder, input, focus_distance, pixel_layer.depth_map());
if let Some(c) = kuwahara.apply(&gpu, &mut encoder, input.with_source(colour.unwrap_or(&hdr.color))) {
    colour = Some(c);
}
let depths = InkDepths { depth: diorama.depth_map(), ..InkDepths::default() };
if let Some(c) = ink.apply(&gpu, &mut encoder, input.with_source(colour.unwrap_or(&hdr.color)), depths) {
    colour = Some(c);
}
if let Some(c) = see_through.apply(&gpu, &mut encoder, input.with_source(colour.unwrap_or(&hdr.color)), |pass| {
    world.draw_geometry(pass, &visible)
}) {
    colour = Some(c);
}
hdr.resolve_through(&gpu, &mut encoder, &post, &config, colour, &output);
```

The see-through also needs, each frame before the world's `prepare`, `see_through.before_render(&view)` and `world.set_see_through(see_through.cut_uniforms().as_ref())`. With `SeeThroughBlockers`, set `see_through.blockers` from `blockers.update(eye, &points, dt)` first.

Each pass owns its target, so the colours stay borrowed from the passes until the frame is encoded. The mood grade is `GradeMixer::update` each frame, put into the diorama's `settings_mut().grade`.

The modules that a headless simulation may run (random numbers, colours, walking, tiles, cars) live in `shagger_shared` and are re-exported by `shagger` at their engine paths, as the collision sweep is.

## Golden vectors

`tools/golden/diorama.mjs` runs SHAG's `GradeMixer` over scripted pushes, pops, zones and fades, `blend`, `lutStrip`, and the `onApply` of the diorama (with the cone light), Kuwahara and ink passes on a NullEngine with a recording effect, and `crates/shagger_shared/tests/diorama_golden.rs` checks every grade and uniform bit for bit (and `Math.tan`, now `js_tan`). GPU tests in the three pass modules check the shaders validate and draw on a real adapter.

`tools/golden/see_through.mjs` runs SHAG's `SeeThroughBlockers` over synthetic brush maps (streets, terraces, roof parts, fences, bridges, a hilly floor), its `SeeThrough` before each frame and `cuts` over random views and blocker lists, and the ink and `PixelLayer` composite `onApply`, on a NullEngine; `crates/shagger/tests/see_through_golden.rs` checks every building, blocker box, fade, cut state and uniform bit for bit. GPU tests in `rendering::see_through` and `rendering::pixel_layer` check the shaders and draw the composite on a real adapter.

`tools/golden/lights.mjs` runs SHAG's `FlickerLights` and `SwitchedLights` over scripted frames, `GridLitMeshes` over Babylon meshes and a scripted light grid, `BspCasterShadowPlugin`'s uniforms over random settings, and `ReflectionVolumes.build` with `BspReflectionPlugin`'s uniforms over random volumes and globals, on a NullEngine; `crates/shagger/tests/lights_golden.rs` checks every intensity, world vertex, colour, volume and uniform bit for bit. GPU tests in `lighting::caster_shadow_map` check the shader and that a caster writes its depth, and those in `lighting::reflection_volumes` that a cube's mipmaps average each face.

`tools/golden/day_night.mjs` runs SHAG's `curveAt`, `dayCycleMix` and `sunDirectionAt` over the default and random curves, sets and weather, `parseLightmapSets` over synthetic sidecars, `LightmapMixer`'s `setMix` and `sampleGrid` over synthetic set grids, `TileNeighbours`' names and grid, and `Math.acos`; `crates/shagger/tests/day_night_golden.rs` checks every tint, direction, byte, mix, sample and name bit for bit.

`tools/golden/sprites.mjs` runs SHAG's `fitSpriteLight`, `LitSprite`, `LitSpriteBatch` and `ScatterSprites` on a Babylon NullEngine, with scripted light grid, occlusion and `Math.random` answers, and `crates/shagger/tests/sprites_golden.rs` checks every light, matrix, edge value, shadow corner, glow quad and buffer, bit for bit. GPU tests in `sprites::sprite_materials` draw the sprites, shadows, glows, batches and scatter on a real adapter.

`tools/golden/game_clock.mjs` runs SHAG's `GameClock` through scripted runs of every call (updates, set times and days, scheduled events, pauses, speed changes, resets and saves), and `crates/shagger_shared/tests/game_clock_golden.rs` checks every event, callback and reading bit for bit.

`tools/golden/sprite_stacks.mjs` runs SHAG's `VoxelGrid` and `bakeStack` over scripted grids, `fillFor`, `stackGeometry`, `StackedSprite` and `StackBatch` on a NullEngine with scripted light grid answers and clock, and `crates/shagger/tests/sprite_stacks_golden.rs` checks every voxel, atlas byte, part, vertex, light, matrix and glow buffer bit for bit. GPU tests in `sprites::stacked_sprite` draw a stack, its planar shadow and a batch with its glow on a real adapter.

`tools/golden/rig_figures.mjs` makes Mixamo-style GLB clips (every interpolation and accessor component type, an armature at 1/100 scale) and runs SHAG's `RigClip`, `relaxUpperBody`, `bendJoint`, `seatPose`, `rasterizeFigure` and `colorizeFigure` over scripted figures and views, `WalkMask` over a synthetic world and `RigSprite.place` on a NullEngine; `crates/shagger/tests/rig_figures_golden.rs` checks every pose, pixel index, depth, part, colour, answer and matrix bit for bit. A GPU test in `sprites::rig_sprite` draws a figure's picture on its stretched sprite.

`tools/golden/critter_sprites.mjs` builds SHAG's `CritterSprites` on a NullEngine and steps it through its before-render observer with scripted clocks, cameras, threats, wind, walk masks and light, and `crates/shagger/tests/critter_sprites_golden.rs` checks every state, flip, timer, light probe and vertex buffer bit for bit. A GPU test in `sprites::critter_sprites` draws lit critters.

`tools/golden/model_sprite.mjs` builds SHAG's `ModelSprite` on a NullEngine over roots of meshes with PBR and standard materials, and runs its settings (body, look, bands, levels, merge, directions, snapping) and `update` over scripted roots, turns and cameras, and `Math.asin` and `Number.prototype.toFixed` (the capture camera's Euler angles and the capture key); `crates/shagger/tests/model_sprite_golden.rs` checks every flat material, band uniform, layer mask, merge setting, ortho box, camera place, up vector, rotation, view and projection (depth -1..1 and 0..1), sprite place, stretch, world matrix, capture key and recapture bit for bit. A GPU test in `sprites::model_sprite` captures a model, merges it and shows it upright on its sprite.

`tools/golden/light_effects.mjs` runs Babylon's `CreateGroundVertexData` and `CreateCylinderVertexData` (every cap) over random sizes, and steps SHAG's `LowMist`, `SmokePlumes`, `LightShafts`, `Searchlights` and `GlowMarker` on a NullEngine through their before-render observers (or `update`) with scripted clocks, frame times, cameras, suns and settings; `crates/shagger/tests/light_effects_golden.rs` checks every vertex, layer, seed, phase, lamp turn, world matrix and uniform bit for bit. GPU tests in each module draw the effect on a real adapter.

`tools/golden/game_modules.mjs` runs SHAG's own `Random`, `Color`, `ArcadeCar`, `SideWalk`, `GroundPath` (over a synthetic probe) and `GroundWalker` with `TiledCollision` (over synthetic maps through `SweepCollisionBackend`), and `crates/shagger_shared/tests/game_modules_golden.rs` checks the Rust against every number, bit for bit.

## Not ported yet

The other effects (`PixelParticles`, `WindSystem`, `Flutter`, `SnowCover`, `StylizedWater`, `DebrisEffect`, `PixelBeams`, `PixelSnow`, `RainEffect`, `ThunderEffect` and the rest), `InteriorRooms`, `WindowViews`, `GroundLight` and `SkyBackdrop`, the pixel UI pieces, and generated sound and music. SHAG's command-line tools (`pixelgen`, `blockmap`, `paint`) stay in TypeScript: they make assets offline.
