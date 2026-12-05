# Immediate drawing

`shagger::immediate` draws a frame a game describes from scratch every time: a 3D scene, then a 2D overlay on top. It is the renderer Brutal Beer Hockey was built on, moved from SHAGR, the engine that game started on. It has no SHAG source: SHAG draws through Babylon's scene graph, which `babylon` and the model renderer port, and Washoi uses that path.

## The frame

A `Frame` holds the overlay and a `Scene3d`. Each frame, call `reset`, set the visible logical rectangle with `set_bounds(renderer.bounds(size))`, describe everything, then hand it to the renderer.

- **Overlay**, in logical pixels: `triangle`, `rect`, `line`, `circle`, `ring`, `image`, `panel` (rounded, bordered, with a soft drop shadow) and `label` (distance-field text from a TTF/OTF `Font`, with outline, shadow and alignment). `text` draws an 8x8 bitmap font that needs no font file.
- **Scene**: `camera` (`Camera3d::perspective` or `orthographic`, WebGPU 0..1 depth), `viewport` (a logical rectangle), and draws. `draw` copies a `Mesh3d` into the frame's own geometry. `draw_mesh` and `draw_skinned` draw meshes uploaded once, with a `Material`: texture, tint, scrolled UVs, normal map, roughness, specular, mirror reflection, emission, an ink outline (an inverted hull) and whether it casts a shadow. Skinned draws take a `SkinPalette` from `animation::rig` and skin on the GPU.
- **Lighting** (optional, `Scene3d::lighting`): hemisphere ambient, a sun, up to 32 point lights, a soft shadow map over a `ShadowVolume`, and exposure before a filmic tone curve. Without it the scene keeps a fixed diffuse.
- **Mirror** (optional, `Scene3d::mirror`): a horizontal plane the scene is also drawn reflected through, at half resolution. Materials with `reflection` show it.

## Resources

`Resources` queues textures (`Texture` RGBA8 with a generated mip chain and `Sampling`), meshes and skinned meshes, and gives back handles at once. The renderer creates them before the next frame it draws, so a handle can be drawn in the frame it was made. Releasing a handle a frame still draws skips that draw.

`glb_model::read_model` reads a GLB into a skeleton with its inverse bind matrices, skinned and static primitives, materials with embedded PNG images, clips and extras. See its module notes for the subset it reads.

## The renderer

`ImmediateRenderer::new(gpu, format, logical_size, layout)` draws for one surface format. `CanvasLayout` (from `host::canvas`) says how the logical canvas meets a window of another shape: `Letterbox` keeps bands around it, and `Extend` keeps drawing past it. It writes linear colour for an sRGB surface to encode, as SHAGR did, so ask the host for one (`HostConfig::srgb`); a browser canvas has no sRGB format, and colours show unencoded there as they did on SHAGR. `render(gpu, view, size, &frame, &mut resources)` draws and submits; `record` does the same into an encoder of yours. On `shagger::host`, make the renderer in `HostApp::ready` and render in `HostApp::frame`:

```rust
fn frame(&mut self, frame: host::Frame<'_>) {
    let renderer = self.renderer.as_mut().unwrap();
    self.frame.reset();
    self.frame.set_bounds(renderer.bounds(frame.size));
    // ... describe the scene and overlay ...
    renderer.render(frame.gpu, frame.view, frame.size, &self.frame, &mut self.resources);
}
```

`examples/immediate_scene.rs` is a whole one: a lit scene with shadows, point lights and a mirror floor, a Blender-authored skinned column playing its clip, and an overlay card. It runs on the desktop and in the browser.
