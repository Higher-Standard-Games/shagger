# Host

A window, its GPU and the frame loop, the same on the desktop and in a browser.

Source: `crates/shagger/src/host/`, `crates/shagger/examples/host_clear.rs`.

SHAG has no counterpart: in the browser its page and Babylon's engine host the game. wash-fps-rust owns its window (`window.rs`) and does not use this module. It is for games that want one entry point on both targets. It is adapted from SHAGR's application host.

## Running a game

Implement `host::HostApp` and call `host::run(config, app)`:

| Method | When |
| --- | --- |
| `ready(gpu, window, format)` | once, when the device is ready: make renderers for `format` here |
| `window_event(window, event)` | every winit event, before the host acts on it |
| `focus_changed(focused)` | the window gains or loses focus; a hidden browser tab counts as losing it |
| `frame(frame)` | each frame: record passes into `frame.view` and submit them; the host presents |
| `should_exit()` | after each frame; `true` closes the window |
| `failed(error)` | the window, surface or device could not be made; no frame follows |

`Frame` carries the `Gpu`, the window, the surface view and format, the size in physical pixels and `dt`, the seconds since the previous frame. After focus returns `dt` counts from then, so a game that was in the background does not take one huge step.

`HostConfig` names the title, the desktop window's logical size, the browser element the canvas goes into (`canvas_parent`), the present mode and whether to prefer an sRGB format. SHAGGER's renderers write display-space colours, as Babylon does, so the default is a plain format.

The host reads no input: the game reads winit's events itself, and `input::key_codes` names keys as the browser does.

## Desktop and browser

On the desktop `run` blocks until the window closes and returns the failure, if any. The device is made with `Gpu::new`.

In a browser `run` returns at once and the page's event loop drives the frames. The canvas fills its parent element, so the page's CSS sizes it, and it takes keyboard focus. The device arrives asynchronously through `Gpu::new_async`, since a page cannot block on it, and `ready` is called when it has. The tab's `visibilitychange` reaches `focus_changed`.

A lost surface is made again for the same window; an outdated one is configured again.

## Canvas layout

`host::canvas::CanvasFit` lays a game's logical canvas out in a surface of another shape: `Letterbox` scales it to fit with bands around it, and `Extend` keeps the logical size as a safe area and shows more around it. `to_logical` turns a cursor position into logical units.

## The example

`cargo run -p shagger --example host_clear` clears the window to a drifting colour; `SHAGGER_HOST_FRAMES=n` closes it after n frames. The same file runs in a WebGPU browser when built for `wasm32-unknown-unknown` and loaded from a page through `wasm-bindgen --target web`.

## Fixed steps

`core::fixed_clock::FixedClock` turns frame times into a number of fixed simulation steps, so the simulation runs at the same rate whatever the display does. It counts at most `DEFAULT_MAX_FRAME` (0.1 s, or `with_max_frame`) of any one frame, so a stall does not run minutes of simulation at once. `alpha` gives how far into the next step the leftover time is, for drawing between two states. It has no SHAG source and comes from SHAGR.
