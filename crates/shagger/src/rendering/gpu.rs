//! The wgpu device. A window brings a surface; without one the device renders
//! offscreen (tests, screenshots, machines without a display).

/// Why no device could be made.
#[derive(Debug)]
pub struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// The BC7 compressor, made with the first texture it compresses.
    pub(crate) compressor: super::texture_compression::Compressor,
    /// This device among the process's ([`Gpu::serial`]).
    serial: u64,
}

/// The next [`Gpu::serial`].
static NEXT_SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl Gpu {
    /// A device for `instance`, able to present to `surface` when given.
    ///
    /// # Errors
    /// When no adapter or device is available.
    pub fn new(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async(instance, surface))
    }

    /// [`Gpu::new`] without blocking, for a browser, which cannot wait on
    /// the adapter and device: run it with `wasm_bindgen_futures::spawn_local`
    /// ([`crate::host`] does).
    ///
    /// # Errors
    /// When no adapter or device is available.
    pub async fn new_async(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self, GpuError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: surface,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| GpuError(format!("no GPU adapter: {e}")))?;
        // Timestamps where the GPU has them, for measuring its passes
        // (`washoi bench`); nothing else asks for them.
        let timing = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        // BC textures where the GPU samples them (every desktop GPU, Apple
        // silicon included), for `texture_compression`.
        let wanted = timing | wgpu::Features::TEXTURE_COMPRESSION_BC;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("shagger"),
                required_features: adapter.features() & wanted,
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError(format!("no GPU device: {e}")))?;
        // wgpu's default panics on any validation error; one bad resource
        // from a package should cost that resource, not the game.
        // The first few in full; one that repeats every frame would bury
        // the log, so after that only a count every thousand.
        let errors = std::sync::atomic::AtomicU64::new(0);
        device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
            let n = errors.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 20 {
                eprintln!("gpu: {e}");
            } else if n.is_multiple_of(1000) {
                eprintln!("gpu: {n} errors so far; the latest: {e}");
            }
        }));
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            compressor: super::texture_compression::Compressor::default(),
            serial: NEXT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        })
    }

    /// Tells this device from every other the process has made. wgpu's own
    /// ids do not: each window's screen makes its own instance, and ids
    /// count from the start again in each, so the second window's device
    /// can carry the first one's id.
    #[must_use]
    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// A device with no surface, for offscreen rendering.
    ///
    /// # Errors
    /// When no adapter or device is available.
    pub fn headless() -> Result<Self, GpuError> {
        Self::new(
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env()),
            None,
        )
    }

    /// The adapter's name and backend, for logs.
    #[must_use]
    pub fn describe(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?})", info.name, info.backend)
    }
}
