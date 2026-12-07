# UI

> Behaviour: SHAG's `src/engine/ui` and its CSS (`styles/*.css`). Sizes, colours and fonts follow the browser's, so the native menus and HUD look like the web client's.

Source: `crates/shagger/src/ui/`, `crates/shagger/src/rendering/hud_2d_renderer.rs`.

The browser builds its HUD and menus from HTML and CSS over the canvas. SHAGGER draws them in two layers (RUST.md 11):

| Layer | For | Module |
| --- | --- | --- |
| `Hud2d` | the HUD: text in the game's fonts, filled and gradient shapes, outlines, in CSS pixels | `ui::hud_2d`, drawn by `rendering::hud_2d_renderer` |
| egui | menus, the lobby, settings and the console: what the browser builds from HTML forms | `ui::egui_layer` |

## The HUD batch

`ui::hud_2d::Hud2d` collects a frame's 2D shapes and text as vertices over one glyph atlas. Coordinates are CSS pixels from the top left, and `scale` maps them to the target's pixels, as the browser's `devicePixelRatio` does. Colours are straight (not premultiplied) RGBA from 0 to 1, in the display's gamma, as CSS colours are; `hud_2d::hex("#f4ead5", 1.0)` reads a CSS hex colour.

```rust
use shagger::ui::{font::Font, hud_2d::{Hud2d, TextStyle, hex}};

let mut hud = Hud2d::new();
let rajdhani = hud.add_font(Font::from_bytes(font_bytes)?);

// Each frame:
hud.begin(width_px, height_px, scale); // the target's size in pixels, and CSS pixels to target pixels
hud.rect(16.0, 16.0, 200.0, 40.0, hex("#1a1426", 0.8));
hud.text(24.0, 44.0, "100", &TextStyle::new(rajdhani, 28.0, hex("#f4ead5", 1.0)));
renderer.prepare(&gpu, &mut hud);
renderer.draw(&mut pass);
```

`Hud2d::with_atlas(size)` makes the batch with a glyph atlas of another size (`Hud2d::new` uses 1024). A vertex is 20 bytes: position as `f32`s, uv as 16-bit normalized, colour as half floats (`HudVertex::new`, `uv()`, `color()`).

The renderer uploads only the atlas rows that changed since its last upload (shelves only grow down, `GlyphAtlas::rows_since`). Code that writes `GlyphAtlas::pixels` itself calls `touch_all()` so the next upload is whole. A frame drawn in pieces (layers, images between runs of shapes) can use `draw_range(pass, indices)` instead of `draw`, and a second renderer for another batch from the same `Hud2d` can sample the first one's atlas texture instead of a copy of its own: `Hud2dRenderer::sharing_atlas(&gpu, format, &first)`.

`ui::font` reads TrueType and OpenType fonts with `swash`. The game ships its own (Orbitron, Rajdhani), as the browser loads them with `@font-face`. `Font::from_bytes` takes a `Vec<u8>` or an `Arc<[u8]>`, and `Font::bytes()` hands the shared bytes on, so several fonts from one file keep one copy.

## The egui layer

`ui::egui_layer::EguiLayer` runs egui over the game's own wgpu device. One layer serves one window: feed it winit's events with `on_window_event`, build a frame with `run(window, |ui| ...)`, then `paint` it into a render pass over whatever the game drew. `EguiLayer::offscreen` and `run_input` do the same without a window, for tests and screenshots (`tests/egui_offscreen.rs`).

A widget that needs the GPU while it is laid out, such as a model preview, queues a job with `queue_gpu_job(ctx, job)`. The job runs in the next `paint`, before egui draws, with the frame's encoder and the layer's images (`NativeTextures`), and `rendering::model_stage` uses it to draw models into an image a panel shows.

## Canvas 2D

`ui::canvas2d::Canvas2d` stands in for a canvas and its `CanvasRenderingContext2D`, for the pixel UI pieces SHAG draws with Canvas 2D (cursors, guide cards, speech bubbles, the minimap, the map screen, cutscenes, backdrops). Its calls are the context's in snake_case: `save`, `restore`, `translate`, `rotate`, `scale`, `set_transform`; `begin_path`, `move_to`, `line_to`, `quadratic_curve_to`, `bezier_curve_to`, `arc`, `ellipse`, `rect`, `round_rect`, `close_path`, `fill`, `stroke`, `clip`; `fill_rect`, `stroke_rect`, `clear_rect`; `fill_text`, `stroke_text`, `measure_text`; `draw_image` and `draw_image_scaled`; `create_image_data`, `get_image_data`, `put_image_data`; `create_linear_gradient` and `create_radial_gradient`. Properties are setters: `set_fill_style` and `set_stroke_style` (CSS colours) or `set_fill_gradient`, `set_line_width`, `set_line_cap`, `set_line_join`, `set_line_dash`, `set_global_alpha`, `set_global_composite_operation`, `set_image_smoothing_enabled`, `set_font` (a CSS font string), `set_text_align`, `set_text_baseline` and the shadow's.

```rust
use shagger::ui::canvas2d::{Canvas2d, CanvasFont};

let mut canvas = Canvas2d::new(64, 64);
canvas.fonts.add(CanvasFont::from_bytes("pixelify sans", 400, font_bytes)?);
canvas.set_image_smoothing_enabled(false);
canvas.set_fill_style("#e0c060");
canvas.fill_rect(4.0, 4.0, 8.0, 8.0);
canvas.set_font("400 12px Pixelify Sans, monospace");
canvas.fill_text("N", 20.0, 16.0);
let rgba = canvas.to_rgba(); // straight RGBA, for a texture or a cursor image
```

Paths, fills, strokes, clips, gradients and images are drawn by `tiny-skia` (BSD-3-Clause), anti-aliased as a browser draws them; points go through the transform as they are added, and a stroke's width follows the transform when it is drawn. With image smoothing off, a scaled image is sampled nearest, so pixel art stays hard, and a fill on whole pixels covers whole pixels. Text is drawn from the glyph outlines (`swash`) of the fonts added to the canvas's `FontBook`, picked by family and nearest weight from the `font` string; there are no system fonts, kerning or shaping. Compositing modes act only where the shape covers, and a shadow is drawn only for `draw_image`.

The pixels are tiny-skia's, not a browser's: tests draw known shapes and count pixels. What a module draws where is checked against SHAG's own code instead: `record(true)` keeps a log of every call with its numbers as bit patterns, which the golden tests compare with what SHAG asks of a recording context in V8 ([Golden vectors](../tools/golden-vectors.md)); `set_text_measure` replaces the fonts' widths with the tests' stand-in.

## Pixel UI pieces

The modules SHAG keeps in `src/engine/ui` for pixel-art games are ported to `ui::pixel_font`, `ui::fog_of_war`, `ui::pixel_switch`, `ui::cutscene`, `ui::parallax_backdrop` (with `effects::pixel_beams` and `effects::pixel_snow`), `ui::cursor_set`, `ui::guide_card`, `ui::speech_bubbles`, `ui::minimap` and `ui::map_overlay`. Where SHAG builds DOM elements, the Rust keeps their state and CSS boxes and draws them into a `Hud2d` or hands the game a `Canvas2d` to show as a texture. `Canvas2d::draw_to_hud` draws a canvas into a `Hud2d` as hard pixels (a rectangle per run of equal pixels), since the HUD's images are sampled linearly. `CursorSet::cursor_art` feeds `ui::cursor_theme`. See [Game modules](./game-modules.md#drawing-the-pixel-ui) for what changed in each.

## Shared components

`ui::components` ports SHAG's `src/engine/ui/components` and their CSS: the connecting overlay (the match handoff), the lobby twin (the rail and stage backdrop), the match lobby room view, the raised 3D key, the text field, and outline-only text for the menus' backdrop words. `ui::transfer_loading_view` is the map loading screen and `ui::hud::damage_overlay` the damage vignette.

Washoi's own screens and HUD widgets are built from these in wash-fps-rust.
