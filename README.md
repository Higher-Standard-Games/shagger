# SHAGGER

The Rust counterpart of the [SHAG](https://github.com/Higher-Standard-Games/shag)
engine. [wash-fps-rust](https://github.com/Higher-Standard-Games/wash-fps-rust),
the native Washoi client, is built on it, as wash-fps is built on SHAG.

The plan, its findings and the milestones are in wash-fps-rust's
`docs/research/RUST.md`. Section numbers below refer to it.

The manual is in [`docs/manual/`](docs/manual/index.md), published at
[shagger.shag.dev/manual](https://shagger.shag.dev/manual/): building and testing,
the crates and their API, the native backends and where the port differs from
SHAG. What the engine does is documented once, in SHAG's own manual ([shag.dev/manual](https://shag.dev/manual/)), and each
SHAGGER guide links to the SHAG page it ports. `npm install && npm run docs:dev`
serves it locally with VitePress.

## Crates

| Crate | SHAG counterpart | Rule |
| --- | --- | --- |
| `shagger_shared` | `src/shared` | no GPU, no window, no async |
| `shagger_2d` | `src/engine/rendering` device and 2D renderer, `src/engine/ui` 2D batch and fonts | wgpu, no game code; for programs that only draw 2D |
| `shagger` | `src/engine` (minus editor and server), `src/lobby` client | depends on `shagger_shared` and `shagger_2d` only; re-exports `shagger_2d`'s modules at their old paths |

Folder names follow SHAG's, so `src/engine/loader/pk3/PK3PublishedIndex.ts`
lives at `crates/shagger/src/loader/pk3/published_index.rs`. Port the
TypeScript as directly as Rust allows, and say in a comment where and why the
Rust differs.

## Licenses

- Everything is MIT (`LICENSE`), except:
- `crates/shagger/src/babylon/`: code ported or copied from Babylon.js, under
  the Apache License 2.0 (`LICENSE` and `NOTICE` in that folder). Babylon code
  goes in that folder and nowhere else, each file with an Apache header naming
  its Babylon source (21.1).
- `crates/shagger_shared/src/fdlibm.rs`: V8's `Math.sin` and `Math.cos`,
  ported from Sun's fdlibm, under fdlibm's permissive notice (kept at the top
  of the file).
- `cargo deny check` enforces the dependency license allow-list in CI.

## Parity with the TypeScript

The Rust has to give the same results as SHAG, bit for bit where the
simulation and the wire format are concerned. Results computed by V8 and by
SHAG's own code are checked in as golden vectors:

```sh
node tools/golden/generate.mjs ../shag    # Node 22.18+, a SHAG checkout
cargo test
```

Each golden file names the SHAG commit it was made from. Regenerate them when
the TypeScript changes, and commit them with the Rust change they test.

## WebAssembly

`shagger` also builds for the browser:

```sh
cargo clippy -p shagger --target wasm32-unknown-unknown
```

There is no feature to turn on or off. For wasm32, what a page cannot have is
left out by target: the lobby and game server connections (tokio, rustls),
HTTP downloads, the package store and streamed music (minimp3 is C). Native
builds are unchanged. Not everything that builds for wasm32 runs there yet:
audio still opens its device and probes on threads, and the files under
`core/` write to a disk the browser does not have. `host` opens a window or a
browser canvas with its device and runs the frame loop on both. The manual's
[native runtime](docs/manual/guides/native-runtime.md#webassembly) guide lists
what is left out.

## Checks

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo clippy -p shagger --target wasm32-unknown-unknown -- -D warnings
cargo deny check
```
