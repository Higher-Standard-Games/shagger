//! Immediate drawing on `shagger::host`: a lit scene with a shadowing sun,
//! two point lights and a mirror floor, a Blender-authored skinned column
//! playing its own clip with an ink outline, and an overlay card with
//! distance-field text.
//!
//! Desktop: `cargo run -p shagger --example immediate_scene`. With
//! `SHAGGER_HOST_FRAMES=n` it closes after n frames, for a smoke test.
//!
//! Browser: build it for `wasm32-unknown-unknown` like `host_clear`.

use std::sync::Arc;

use shagger::animation::rig::{AnimationClip, Playback, Skeleton};
use shagger::host::canvas::CanvasLayout;
use shagger::host::{self, Frame as HostFrame, HostApp, HostConfig};
use shagger::immediate::glb_model::read_model;
use shagger::immediate::{
    Camera3d, DirectionalLight, Font, Frame, ImmediateRenderer, Lighting, Material, Mesh3d, Mirror, PanelStyle,
    PointLight, Rect, Resources, Sampling, Shadow, ShadowVolume, SkinnedMesh3d, SkinnedMeshHandle, TextStyle, Texture,
    TextureHandle, Transform3d,
};
use shagger::rendering::gpu::Gpu;
use winit::window::Window;

const CANVAS: [f32; 2] = [1280.0, 800.0];

struct Column {
    skeleton: Skeleton,
    clip: AnimationClip,
    skin: SkinnedMesh3d,
    image: Texture,
    sampling: Sampling,
    handles: Option<(SkinnedMeshHandle, TextureHandle)>,
}

impl Column {
    fn load() -> Result<Self, String> {
        let model = read_model(include_bytes!("../tests/assets/immediate/blender_column.glb")).map_err(|e| e.0)?;
        let skeleton = model.skeleton.ok_or("the column has no skeleton")?;
        let body = model
            .primitives
            .into_iter()
            .next()
            .ok_or("the column has no geometry")?;
        let weights = body.weights.ok_or("the column is not skinned")?;
        let skin = SkinnedMesh3d::new(body.mesh, weights, &skeleton).map_err(|e| e.0)?;
        let material = body
            .material
            .and_then(|m| model.materials.get(m))
            .ok_or("the column has no material")?;
        let image = material
            .image
            .and_then(|i| model.images.get(i))
            .cloned()
            .ok_or("the column has no texture")?;
        let (_, clip) = model.clips.into_iter().next().ok_or("the column has no clip")?;
        Ok(Self {
            skeleton,
            clip,
            skin,
            image,
            sampling: material.sampling,
            handles: None,
        })
    }
}

struct Demo {
    renderer: Option<ImmediateRenderer>,
    resources: Resources,
    frame: Frame,
    font: Font,
    column: Column,
    time: f32,
    frames: u64,
    stop_after: Option<u64>,
}

impl Demo {
    fn draw(&mut self, size: [u32; 2]) {
        let Some(renderer) = &self.renderer else { return };
        let f = &mut self.frame;
        f.reset();
        f.set_bounds(renderer.bounds(size));
        let bounds = f.bounds();
        f.scene.viewport = bounds;
        f.scene.camera = Camera3d::perspective([6.0, 5.0, 9.0], [0.0; 3], 0.72, bounds.w / bounds.h, [0.1, 100.0]);
        f.scene.lighting = Some(Lighting {
            sun: DirectionalLight {
                direction: [-0.4, 0.9, 0.3],
                color: [2.4, 2.3, 2.1],
            },
            points: vec![
                PointLight {
                    position: [-3.0, 1.0, 2.0],
                    color: [3.0, 0.8, 0.3],
                    range: 6.0,
                },
                PointLight {
                    position: [3.0, 1.0, -1.0],
                    color: [0.3, 0.9, 3.0],
                    range: 6.0,
                },
            ],
            shadow: Some(ShadowVolume {
                center: [0.0; 3],
                radius: 7.0,
                depth: 12.0,
                softness: 1.5,
            }),
            ..Lighting::default()
        });
        f.scene.mirror = Some(Mirror {
            height: -1.1,
            clearance: 0.01,
        });
        let mut ground = Mesh3d::default();
        ground.cuboid([0.0, -1.2, 0.0], [12.0, 0.2, 9.0], [0.25, 0.32, 0.42, 1.0]);
        f.scene.draw(&ground, Transform3d::default());
        let mut cube = Mesh3d::default();
        cube.cuboid([0.0; 3], [1.6; 3], [0.2, 0.8, 0.65, 1.0]);
        f.scene.draw(
            &cube,
            Transform3d {
                translation: [1.8, -0.3, 0.0],
                rotation: [0.0, self.time * 0.6, 0.0],
                ..Transform3d::default()
            },
        );
        if let Some((mesh, texture)) = self.column.handles {
            let column = &self.column;
            let pose = column.clip.sample(&column.skeleton, self.time, Playback::Repeat);
            if let Ok(palette) = pose.and_then(|p| column.skeleton.skin_palette(&p)) {
                let at = Transform3d {
                    translation: [-1.8, -1.1, 0.5],
                    ..Transform3d::default()
                };
                let _ = f.scene.draw_skinned(
                    mesh,
                    at.to_matrix(),
                    &palette,
                    Material::textured(texture).outlined(2.0),
                );
            }
        }
        let ink = [0.05, 0.06, 0.09, 1.0];
        let shadow = Shadow {
            offset: [0.0, 4.0],
            blur: 10.0,
            color: [0.0, 0.0, 0.0, 0.5],
        };
        let card = Rect::new(bounds.x + 32.0, bounds.y + 32.0, 460.0, 120.0);
        f.panel(
            card,
            &PanelStyle::new([0.97, 0.94, 0.86, 0.94], 18.0)
                .bordered(4.0, ink)
                .shadowed(shadow),
        );
        f.label(
            &self.font,
            [card.x + 24.0, card.y + 14.0],
            "Immediate drawing",
            &TextStyle::new(40.0, [1.0, 0.75, 0.2, 1.0])
                .outlined(4.0, ink)
                .shadowed(shadow),
        );
        f.label(
            &self.font,
            [card.x + 24.0, card.y + 70.0],
            &format!("frame {}", self.frames),
            &TextStyle::new(26.0, ink),
        );
    }
}

impl HostApp for Demo {
    fn ready(&mut self, gpu: &Gpu, _window: &Arc<Window>, format: wgpu::TextureFormat) {
        self.renderer = Some(ImmediateRenderer::new(gpu, format, CANVAS, CanvasLayout::Extend));
        self.font.upload(&mut self.resources);
        let c = &mut self.column;
        c.handles = Some((
            self.resources.upload_skinned_mesh(&c.skin),
            self.resources.upload_texture(c.image.clone(), c.sampling),
        ));
    }

    fn frame(&mut self, frame: HostFrame<'_>) {
        self.time += frame.dt;
        self.frames += 1;
        self.draw(frame.size);
        if let Some(renderer) = &mut self.renderer {
            renderer.render(frame.gpu, frame.view, frame.size, &self.frame, &mut self.resources);
        }
    }

    fn should_exit(&self) -> bool {
        self.stop_after.is_some_and(|n| self.frames >= n)
    }
}

fn log(line: &str) {
    #[cfg(target_arch = "wasm32")]
    web_sys::console::log_1(&line.into());
    #[cfg(not(target_arch = "wasm32"))]
    println!("{line}");
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    let stop_after = std::env::var("SHAGGER_HOST_FRAMES").ok().and_then(|n| n.parse().ok());
    #[cfg(target_arch = "wasm32")]
    let stop_after = None;
    let column = match Column::load() {
        Ok(column) => column,
        Err(e) => {
            log(&format!("immediate_scene: {e}"));
            std::process::exit(1);
        }
    };
    let font = match Font::from_bytes(
        include_bytes!("../tests/assets/immediate/LilitaOne-Regular.ttf").to_vec(),
        None,
    ) {
        Ok(font) => font,
        Err(e) => {
            log(&format!("immediate_scene: {}", e.0));
            std::process::exit(1);
        }
    };
    let app = Demo {
        renderer: None,
        resources: Resources::default(),
        frame: Frame::new(CANVAS),
        font,
        column,
        time: 0.0,
        frames: 0,
        stop_after,
    };
    let config = HostConfig {
        title: "immediate_scene".into(),
        canvas_parent: Some("game".into()),
        // Immediate drawing writes linear colours, as SHAGR did, for an sRGB
        // surface to encode (a browser canvas has none and shows them as is).
        srgb: true,
        ..HostConfig::default()
    };
    if let Err(e) = host::run(config, app) {
        log(&format!("immediate_scene: {e}"));
        std::process::exit(1);
    }
}
