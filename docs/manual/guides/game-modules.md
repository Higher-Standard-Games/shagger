# Game modules

> Behaviour: SHAG's [Game Modules](https://shag.dev/guides/game-modules.html) guide. These are the optional modules that came to SHAG from its research game (an isometric HD-2D game) so other games can share them. Each does nothing until a game makes one; Washoi uses none.

SHAGGER ports them wave by wave. This page lists what is ported, where it lives and where the Rust differs. Synced with SHAG `staging` at `563fd11` (changelog v1.0.7).

## Ported

| SHAG module | SHAGGER | Notes |
| --- | --- | --- |
| `core/Random.ts` | `shagger_shared::core::random` | `SeededRandom` (Mulberry32), `hash01`, `place_hash01`. Bit for bit with V8. |
| `core/Color.ts` | `shagger_shared::core::color` | `Rgb` is `[f64; 3]`, so a NaN carries through as in JavaScript. |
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

`babylon::cameras::arc_rotate_camera` is the part of Babylon's `ArcRotateCamera` the rigs need: the angles, limits, `setTarget`, the view and a picking ray. `to_camera()` hands it to the renderer's `Camera`.

The modules that a headless simulation may run (random numbers, colours, walking, tiles, cars) live in `shagger_shared` and are re-exported by `shagger` at their engine paths, as the collision sweep is.

## Golden vectors

`tools/golden/game_modules.mjs` runs SHAG's own `Random`, `Color`, `ArcadeCar`, `SideWalk`, `GroundPath` (over a synthetic probe) and `GroundWalker` with `TiledCollision` (over synthetic maps through `SweepCollisionBackend`), and `crates/shagger_shared/tests/game_modules_golden.rs` checks the Rust against every number, bit for bit.

## Not ported yet

The HD-2D look (sprites, full-screen passes, lights over baked light), day and night lighting, the effects, sprite stacks and rig figures, the pixel UI pieces, and generated sound and music. SHAG's command-line tools (`pixelgen`, `blockmap`, `paint`) stay in TypeScript: they make assets offline.
