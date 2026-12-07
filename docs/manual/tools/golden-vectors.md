# Golden vectors

Golden vectors are results computed by V8 and by SHAG's own TypeScript, checked into the repository, which the Rust tests must reproduce bit for bit (RUST.md 18.6). They are how a port is proven: a ported function is done when its golden test passes on vectors from the TypeScript it ports.

## Regenerating

```sh
node tools/golden/generate.mjs <path to a SHAG checkout> [<path to wash-fps-rust>]
cargo test --workspace
```

- **Node 24**, as SHAG pins it (`.nvmrc`); type stripping needs 22.18 or later, and `**` differs before 24. The scripts import SHAG's `.ts` files directly through `tools/golden/ts-register.mjs`.
- **The SHAG checkout needs its dependencies** (`npm ci` in it): the collision and player model scripts import Babylon from SHAG's `node_modules`.
- **wash-fps-rust** receives Washoi's own vectors (its snapshot events and movement). It defaults to `../wash-fps-rust` next to the shagger checkout. The movement vectors run wash-fps's own simulation, so wash-fps must be checked out at `<shag>/src/games/fps`, as SHAG's submodule.
- **`WASHOI_MAPS`**, when set to a folder of the shipped BSPs, also regenerates the vectors taken from the shipped maps and packages (movement on the maps, rendering, shaders, KTX, stage evaluation, autosprites, skyboxes, PVS, pickups). wash-fps-rust's `tools/fetch_maps.sh` fills such a folder from the published data. Without it, those files are left as they are.

The generator is deterministic: a rerun on the same SHAG commit writes the same files. Each file names the SHAG commit and the Node version it was made with. Commit regenerated vectors together with the Rust change they test, and say in the commit which SHAG commit they came from.

## What is checked where

Values are written as IEEE 754 bit patterns in hex, so a test compares exact bits, not decimal approximations.

| Script | Writes | Checked by |
| --- | --- | --- |
| `generate.mjs` itself | `js_math.txt`, `js_trig.txt`, `js_atan2.txt`, `js_string_number.txt` | `shagger_shared/tests/js_*_golden.rs` |
| `generate.mjs` itself | `pk3_index_hash.txt`, `water_noise.txt` | `shagger/tests/pk3_index_hash_golden.rs`, `water_noise_golden.rs` |
| `protocol.mjs` | `commands.json`, `messages.json`, `snapshots.json`, `snapshot_envelopes.json`, `strings.json`, `demos.json`, and Washoi's event vectors | `shagger_shared/tests/protocol_golden.rs`, `demo_golden.rs`; wash-fps-rust |
| `highlights.mjs` | `highlights.json` | `shagger_shared/tests/highlights_golden.rs` |
| `bsp.mjs` | `bsp_loader.json` | `shagger/tests/bsp_loader_golden.rs` |
| `collision.mjs` | `collision.json` | `shagger/tests/collision_golden.rs` |
| `movement.mjs`, `movement_maps.mjs` | Washoi's movement vectors | wash-fps-rust |
| `render_maps.mjs`, `shaders.mjs`, `shader_materials.mjs`, `ktx.mjs`, `stage_evaluation.mjs`, `autosprites.mjs`, `skybox.mjs`, `pvs.mjs`, `pickups.mjs` | vectors from the shipped maps | wash-fps-rust |
| `game_modules.mjs` | `game_modules.json` | `shagger_shared/tests/game_modules_golden.rs` |
| `game_clock.mjs` | `game_clock.json` | `shagger_shared/tests/game_clock_golden.rs` |
| `watercolor.mjs` | `watercolor.json` | `shagger_shared/tests/watercolor_golden.rs` |
| `diorama.mjs` | `diorama.json` | `shagger_shared/tests/diorama_golden.rs` |
| `see_through.mjs` | `see_through.json` | `shagger/tests/see_through_golden.rs` |
| `lights.mjs` | `lights.json` | `shagger/tests/lights_golden.rs` |
| `day_night.mjs` | `day_night.json` | `shagger/tests/day_night_golden.rs` |
| `sprites.mjs` | `sprites.json` (needs `jszip` and `pngjs` in SHAG's `node_modules`) | `shagger/tests/sprites_golden.rs` |
| `sprite_stacks.mjs` | `sprite_stacks.json` | `shagger/tests/sprite_stacks_golden.rs` |
| `rig_figures.mjs` | `rig_figures.json` | `shagger/tests/rig_figures_golden.rs` |
| `critter_sprites.mjs` | `critter_sprites.json` | `shagger/tests/critter_sprites_golden.rs` |
| `model_sprite.mjs` | `model_sprite.json` | `shagger/tests/model_sprite_golden.rs` |
| `light_effects.mjs` | `light_effects.json` | `shagger/tests/light_effects_golden.rs` |
| `weather_effects.mjs` | `weather_effects.json` | `shagger/tests/weather_effects_golden.rs` |
| `room_views.mjs` | `room_views.json` | `shagger/tests/room_views_golden.rs` |
| `debris_effect.mjs` | `debris_effect.json` | `shagger/tests/debris_effect_golden.rs` |
| `pixel_ui.mjs` | `pixel_ui.json` (needs `jsdom` in SHAG's `node_modules`) | `shagger/tests/pixel_ui_golden.rs` |
| `ui_cards.mjs` | `ui_cards.json` (needs `jsdom`) | `shagger/tests/ui_cards_golden.rs` |
| `ui_maps.mjs` | `ui_maps.json` (needs `jsdom`) | `shagger/tests/ui_maps_golden.rs` |
| `retro_audio.mjs` | `retro_audio.json` | `shagger/tests/retro_audio_golden.rs` |
| `web_audio.mjs` (needs Playwright) | `web_audio.json` (reference renders, compared within tolerances) | `shagger/tests/web_audio_reference.rs` |
| `player_model.mts`, `player_model_layers.mts` | `player_model_retarget.json`, `player_model_retarget_skew.json`, `player_model_layers.json` | `shagger/tests/player_model_golden.rs` |

`canvas_recorder.mjs` is the recording Canvas 2D context the pixel UI scripts run SHAG's drawing code against (Node has no canvas, and jsdom's `getContext` returns null): it keeps every call and property set with numbers as bit patterns, names images by size and image data by an FNV-1a hash, reads one pixel back as the last fill colour, and measures text as its length times the font's pixel size times 0.55. `ui::canvas2d::Canvas2d` keeps the same log when recording, and the tests measure text with the same sum, so a module's drawing is checked call for call. The pixels themselves are not compared with a browser's.

`maps.mjs` builds the synthetic IBSP maps the collision and movement vectors run on, record by record from a seeded random source. `movement_run.mjs` is the shared runner of the movement scripts.

The two player model scripts are not run by `generate.mjs`. They need the player model package unpacked:

```sh
cd tools/golden
node --experimental-transform-types --no-warnings --import ./ts-register.mjs \
    player_model.mts <shag> <washoi_player_model.pk3 unpacked> ../../crates/shagger/tests/golden
```

## Sound: reference renders

Audio rendered by a browser is not bit for bit with anything, so the generated sound is checked twice. `retro_audio.mjs` runs SHAG's `RetroSfx` and `RetroAmbience` on a fake `AudioContext` that records every call, and the Rust replays the same calls bit for bit. `web_audio.mjs` renders the sound itself in Chromium's `OfflineAudioContext`, driven headless through Playwright: small node graphs written as op lists both sides replay (every oscillator type and pitch range, ramps, a param driven by a node, gain automation, every biquad type, looping buffers at another rate, panning, the quantiser, channel mixing), SHAG's own sounds (bundled from the TypeScript with SHAG's esbuild, `Math.random` scripted), and two ambience scenes ticked at suspend points. Samples are stored as base64 float32.

`web_audio_reference.rs` compares per render, on the largest difference of any sample and the RMS of the difference over the reference's RMS:

| Renders | Largest difference | Relative RMS | Seen (Chromium 158) |
| --- | --- | --- | --- |
| Node graphs | 5e-4 | 2e-4 | up to 2.7e-4 and 1.4e-4 (a fast sweep's phase drifting by float32 roundings); filters, buffers and panners 1e-5 or less, many exact |
| `RetroSfx` sounds | 2e-4 | 2e-3 | up to 5.6e-5 and 1.1e-3 |
| `RetroAmbience` scenes | 4.5/64 | 3e-2 | 1/16 and 2.3e-2: the ambience ends in a 1/64-step quantiser, so a difference of 1e-6 at a step's edge is a whole step; at most 2% (seen 0.9%) of samples may be more than 1e-3 apart |

`generate.mjs` runs `web_audio.mjs` when Playwright loads (`NODE_PATH` at a `node_modules` that has `playwright`, `PLAYWRIGHT_BROWSERS_PATH` at its browsers) and keeps the checked-in file otherwise.

```sh
cd tools/golden
NODE_PATH=/opt/node22/lib/node_modules PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers \
    node web_audio.mjs <shag> ../../crates/shagger/tests/golden "$(git -C <shag> rev-parse HEAD)"
```

## Running one script

Each script can be run on its own, from `tools/golden`, with the arguments `generate.mjs` gives it: the SHAG checkout, the output folder and the SHAG commit, plus a maps folder for the ones that read the shipped maps.

```sh
cd tools/golden
node --experimental-transform-types --no-warnings --import ./ts-register.mjs \
    highlights.mjs <shag> ../../crates/shagger_shared/tests/golden "$(git -C <shag> rev-parse HEAD)"
```

## Writing a new one

1. Build the inputs in the script from a seeded generator, so a rerun gives the same file, and include the edge cases (zeros, ties, empty input, damaged input).
2. Call SHAG's own function on them. Do not reimplement it in the script.
3. Write the outputs as bit patterns, with a header naming the generator and the SHAG commit.
4. Add the script to `generate.mjs`, and a test under `crates/*/tests/` that reads the file and compares every value.
