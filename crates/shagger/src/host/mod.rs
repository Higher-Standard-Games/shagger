//! A window, its GPU and the frame loop, the same on the desktop and in a
//! browser.
//!
//! No SHAG source: in the browser, SHAG's page and Babylon's engine host the
//! game. wash-fps-rust owns its own window (`window.rs`) and does not use
//! this module; it is for games that want one entry point on both. Adapted
//! from SHAGR's `app` host (Higher Standard Games, MIT), without its 2D frame
//! and input: the game draws with SHAGGER's renderers and reads winit's
//! events itself ([`crate::input::key_codes`] names keys as the browser does).
//!
//! On the desktop [`run`] blocks until the window closes. In a browser it
//! returns at once and the page's event loop drives the frames: the canvas
//! goes into the element named by [`HostConfig::canvas_parent`], sized by the
//! page's CSS, and the device arrives asynchronously ([`Gpu::new_async`]).
//! [`HostApp::ready`] is called once it has.

pub mod canvas;

use std::sync::Arc;

use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

use crate::rendering::gpu::Gpu;

/// The window [`run`] opens.
#[derive(Clone, Debug)]
pub struct HostConfig {
    /// The window's title; in a browser, the canvas's `aria-label`.
    pub title: String,
    /// The desktop window's inner size in logical pixels. A browser canvas
    /// takes its parent's size instead.
    pub size: [u32; 2],
    /// Browser only: the id of the element the canvas goes into. Without
    /// one, or when no element has it, the canvas goes into `<body>`.
    pub canvas_parent: Option<String>,
    /// How frames are presented.
    pub present_mode: wgpu::PresentMode,
    /// An sRGB surface format when the adapter offers one. SHAGGER's
    /// renderers write display-space colours, as Babylon does, and want a
    /// plain one (the default, `false`).
    pub srgb: bool,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            title: "SHAGGER".into(),
            size: [1280, 720],
            canvas_parent: None,
            present_mode: wgpu::PresentMode::AutoVsync,
            srgb: false,
        }
    }
}

/// One frame to draw.
pub struct Frame<'a> {
    pub gpu: &'a Gpu,
    pub window: &'a Window,
    /// The surface texture's view: record passes into it and submit them
    /// before returning. The host presents it afterwards.
    pub view: &'a wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    /// The surface size in physical pixels.
    pub size: [u32; 2],
    /// Seconds since the previous frame. After focus returns, or the first
    /// frame, it counts from then rather than from the frame before.
    pub dt: f32,
}

/// A game run by [`run`].
pub trait HostApp: 'static {
    /// The device is ready: make renderers for `format` here.
    fn ready(&mut self, _gpu: &Gpu, _window: &Arc<Window>, _format: wgpu::TextureFormat) {}
    /// Every window event, as winit gives it, before the host acts on it.
    fn window_event(&mut self, _window: &Window, _event: &WindowEvent) {}
    /// The window gained or lost focus. In a browser, a hidden tab counts as
    /// losing it, so held keys can be released.
    fn focus_changed(&mut self, _focused: bool) {}
    /// Draw a frame into [`Frame::view`].
    fn frame(&mut self, frame: Frame<'_>);
    /// Asked after each frame; `true` closes the window (desktop) or stops
    /// drawing (browser).
    fn should_exit(&self) -> bool {
        false
    }
    /// The window, surface or device could not be made, or the surface
    /// failed for good. No frame follows.
    fn failed(&mut self, error: &str) {
        report(error);
    }
}

/// What arrives on the event loop from outside it.
enum HostEvent {
    Ready(Box<Presenter>),
    Failed(String),
    #[cfg(target_arch = "wasm32")]
    VisibilityChanged,
}

/// The device and the surface it presents to.
struct Presenter {
    gpu: Gpu,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

struct Host<A: HostApp> {
    app: A,
    config: HostConfig,
    window: Option<Arc<Window>>,
    presenter: Option<Presenter>,
    #[cfg(target_arch = "wasm32")]
    proxy: winit::event_loop::EventLoopProxy<HostEvent>,
    #[cfg(target_arch = "wasm32")]
    _visibility: Option<web::VisibilityListener>,
    last: Option<Instant>,
    done: bool,
    error: Option<String>,
}

/// Opens a window (desktop) or a canvas (browser) and runs `app` in it.
///
/// # Errors
/// Desktop: when the event loop cannot start, or the window, surface or
/// device could not be made (after [`HostApp::failed`]). Browser: only when
/// the event loop cannot start; later failures go to [`HostApp::failed`].
pub fn run<A: HostApp>(config: HostConfig, app: A) -> Result<(), String> {
    let event_loop = EventLoop::<HostEvent>::with_user_event()
        .build()
        .map_err(|e| e.to_string())?;
    let host = Host {
        app,
        config,
        window: None,
        presenter: None,
        #[cfg(target_arch = "wasm32")]
        proxy: event_loop.create_proxy(),
        #[cfg(target_arch = "wasm32")]
        _visibility: web::VisibilityListener::new(event_loop.create_proxy()),
        last: None,
        done: false,
        error: None,
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut host = host;
        event_loop.run_app(&mut host).map_err(|e| e.to_string())?;
        host.error.map_or(Ok(()), Err)
    }
    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::EventLoopExtWebSys;
        event_loop.spawn_app(host);
        Ok(())
    }
}

/// An error where it can be seen: standard error, or the browser console.
fn report(error: &str) {
    #[cfg(target_arch = "wasm32")]
    web_sys::console::error_1(&error.into());
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("host: {error}");
}

/// The surface's configuration for `gpu` at `size`.
fn surface_config(
    surface: &wgpu::Surface<'_>,
    gpu: &Gpu,
    size: [u32; 2],
    host: &HostConfig,
) -> Result<wgpu::SurfaceConfiguration, String> {
    let mut config = surface
        .get_default_config(&gpu.adapter, size[0].max(1), size[1].max(1))
        .ok_or("the surface does not fit this adapter")?;
    let formats = surface.get_capabilities(&gpu.adapter).formats;
    if let Some(&format) = formats.iter().find(|f| f.is_srgb() == host.srgb) {
        config.format = format;
    }
    config.present_mode = host.present_mode;
    Ok(config)
}

/// The device and a configured surface on `window`.
async fn presenter(
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    size: [u32; 2],
    host: HostConfig,
) -> Result<Presenter, String> {
    let gpu = Gpu::new_async(instance, Some(&surface))
        .await
        .map_err(|e| e.to_string())?;
    let config = surface_config(&surface, &gpu, size, &host)?;
    surface.configure(&gpu.device, &config);
    Ok(Presenter { gpu, surface, config })
}

impl<A: HostApp> Host<A> {
    fn fail(&mut self, event_loop: &ActiveEventLoop, error: String) {
        self.app.failed(&error);
        self.error = Some(error);
        self.done = true;
        event_loop.exit();
    }

    fn draw(&mut self, event_loop: &ActiveEventLoop) {
        let (Some(window), Some(presenter)) = (&self.window, &mut self.presenter) else {
            return;
        };
        if presenter.config.width == 0 || presenter.config.height == 0 {
            return;
        }
        let texture = match presenter.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Outdated => {
                presenter.surface.configure(&presenter.gpu.device, &presenter.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                // Configuring a lost surface again does not bring it back; a
                // new one for the same window does.
                match presenter.gpu.instance.create_surface(window.clone()) {
                    Ok(surface) => {
                        surface.configure(&presenter.gpu.device, &presenter.config);
                        presenter.surface = surface;
                    }
                    Err(e) => self.fail(event_loop, format!("surface lost: {e}")),
                }
                return;
            }
            other => {
                self.fail(event_loop, format!("surface: {other:?}"));
                return;
            }
        };
        let now = Instant::now();
        let dt = self.last.map_or(0.0, |last| (now - last).as_secs_f32());
        self.last = Some(now);
        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.app.frame(Frame {
            gpu: &presenter.gpu,
            window,
            view: &view,
            format: presenter.config.format,
            size: [presenter.config.width, presenter.config.height],
            dt,
        });
        window.pre_present_notify();
        presenter.gpu.queue.present(texture);
        if self.app.should_exit() {
            self.done = true;
            event_loop.exit();
        }
    }
}

impl<A: HostApp> ApplicationHandler<HostEvent> for Host<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            self.last = None;
            return;
        }
        let attributes = Window::default_attributes().with_title(self.config.title.clone());
        #[cfg(not(target_arch = "wasm32"))]
        let attributes =
            attributes.with_inner_size(winit::dpi::LogicalSize::new(self.config.size[0], self.config.size[1]));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(e) => return self.fail(event_loop, format!("window: {e}")),
        };
        #[cfg(target_arch = "wasm32")]
        web::place_canvas(&window, &self.config);
        self.window = Some(window.clone());
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(
            event_loop.owned_display_handle(),
        )));
        let surface = match instance.create_surface(window.clone()) {
            Ok(surface) => surface,
            Err(e) => return self.fail(event_loop, format!("surface: {e}")),
        };
        let size = window.inner_size();
        let future = presenter(instance, surface, [size.width, size.height], self.config.clone());
        #[cfg(not(target_arch = "wasm32"))]
        {
            let event = match pollster::block_on(future) {
                Ok(presenter) => HostEvent::Ready(Box::new(presenter)),
                Err(e) => HostEvent::Failed(e),
            };
            self.user_event(event_loop, event);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let proxy = self.proxy.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let event = match future.await {
                    Ok(presenter) => HostEvent::Ready(Box::new(presenter)),
                    Err(e) => HostEvent::Failed(e),
                };
                let _ = proxy.send_event(event);
            });
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: HostEvent) {
        match event {
            HostEvent::Ready(presenter) => {
                let Some(window) = &self.window else { return };
                // The canvas may have been resized while the device was on
                // its way.
                let mut presenter = *presenter;
                let size = window.inner_size();
                if [size.width, size.height] != [presenter.config.width, presenter.config.height] {
                    presenter.config.width = size.width;
                    presenter.config.height = size.height;
                    if size.width > 0 && size.height > 0 {
                        presenter.surface.configure(&presenter.gpu.device, &presenter.config);
                    }
                }
                self.app.ready(&presenter.gpu, window, presenter.config.format);
                self.presenter = Some(presenter);
                self.last = None;
                window.request_redraw();
            }
            HostEvent::Failed(e) => self.fail(event_loop, e),
            #[cfg(target_arch = "wasm32")]
            HostEvent::VisibilityChanged => {
                let hidden = web_sys::window().and_then(|w| w.document()).is_some_and(|d| d.hidden());
                self.last = None;
                self.app.focus_changed(!hidden);
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if self.done {
            return;
        }
        if let Some(window) = &self.window {
            self.app.window_event(window, &event);
        }
        match event {
            WindowEvent::CloseRequested => {
                self.done = true;
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(presenter) = &mut self.presenter {
                    presenter.config.width = size.width;
                    presenter.config.height = size.height;
                    if size.width > 0 && size.height > 0 {
                        presenter.surface.configure(&presenter.gpu.device, &presenter.config);
                    }
                }
            }
            WindowEvent::Focused(focused) => {
                self.last = None;
                self.app.focus_changed(focused);
            }
            WindowEvent::RedrawRequested => self.draw(event_loop),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if !self.done
            && self.presenter.is_some()
            && let Some(window) = &self.window
        {
            window.request_redraw();
        }
    }
}

/// The page around the canvas.
#[cfg(target_arch = "wasm32")]
mod web {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;
    use winit::platform::web::WindowExtWebSys;
    use winit::window::Window;

    use super::{HostConfig, HostEvent};

    /// Puts the canvas into its parent, filling it, and lets it take keys.
    pub(super) fn place_canvas(window: &Window, config: &HostConfig) {
        let Some(document) = web_sys::window().and_then(|w| w.document()) else {
            return;
        };
        let Some(canvas) = window.canvas() else { return };
        let _ = canvas.set_attribute("tabindex", "0");
        let _ = canvas.set_attribute("aria-label", &config.title);
        let _ = canvas.set_attribute("style", "display:block;width:100%;height:100%;outline:none");
        let parent = config
            .canvas_parent
            .as_deref()
            .and_then(|id| document.get_element_by_id(id))
            .or_else(|| document.body().map(Into::into));
        if let Some(parent) = parent {
            let _ = parent.append_child(&canvas);
        }
        let _ = canvas.focus();
    }

    /// Tells the event loop when the tab is hidden or shown.
    pub(super) struct VisibilityListener {
        document: web_sys::Document,
        callback: Closure<dyn FnMut()>,
    }

    impl VisibilityListener {
        pub(super) fn new(proxy: winit::event_loop::EventLoopProxy<HostEvent>) -> Option<Self> {
            let document = web_sys::window()?.document()?;
            let callback = Closure::wrap(Box::new(move || {
                let _ = proxy.send_event(HostEvent::VisibilityChanged);
            }) as Box<dyn FnMut()>);
            document
                .add_event_listener_with_callback("visibilitychange", callback.as_ref().unchecked_ref())
                .ok()?;
            Some(Self { document, callback })
        }
    }

    impl Drop for VisibilityListener {
        fn drop(&mut self) {
            let _ = self
                .document
                .remove_event_listener_with_callback("visibilitychange", self.callback.as_ref().unchecked_ref());
        }
    }
}
