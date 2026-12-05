//! The smallest game on `shagger::host`: a window, or a browser canvas,
//! cleared to a colour that drifts with time, and the frame count.
//!
//! Desktop: `cargo run -p shagger --example host_clear`. With
//! `SHAGGER_HOST_FRAMES=n` it closes after n frames, for a smoke test.
//!
//! Browser: build it for `wasm32-unknown-unknown`, run `wasm-bindgen
//! --target web` on the `.wasm`, and load it from a page with a WebGPU
//! browser. The canvas goes into the element with id `game` when the page
//! has one, otherwise into `<body>`.

use std::sync::Arc;

use shagger::host::{self, Frame, HostApp, HostConfig};
use shagger::rendering::gpu::Gpu;
use winit::window::Window;

struct Clear {
    time: f32,
    frames: u64,
    stop_after: Option<u64>,
}

impl HostApp for Clear {
    fn ready(&mut self, gpu: &Gpu, _window: &Arc<Window>, format: wgpu::TextureFormat) {
        log(&format!("host_clear: {} drawing to {format:?}", gpu.describe()));
    }

    fn focus_changed(&mut self, focused: bool) {
        log(&format!("host_clear: focus {focused}"));
    }

    fn frame(&mut self, frame: Frame<'_>) {
        self.time += frame.dt;
        self.frames += 1;
        let t = f64::from(self.time);
        let colour = wgpu::Color {
            r: 0.1 + 0.1 * t.sin().abs(),
            g: 0.2,
            b: 0.35 + 0.15 * (t * 0.7).cos().abs(),
            a: 1.0,
        };
        let mut encoder = frame
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("host_clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: frame.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(colour),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        }));
        frame.gpu.queue.submit([encoder.finish()]);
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
    let config = HostConfig {
        title: "host_clear".into(),
        canvas_parent: Some("game".into()),
        ..HostConfig::default()
    };
    let app = Clear {
        time: 0.0,
        frames: 0,
        stop_after,
    };
    if let Err(e) = host::run(config, app) {
        log(&format!("host_clear: {e}"));
        std::process::exit(1);
    }
    #[cfg(not(target_arch = "wasm32"))]
    println!("host_clear: closed");
}
