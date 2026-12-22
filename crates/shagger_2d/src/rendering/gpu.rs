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
    /// State other crates keep with the device ([`Gpu::extension`]), such
    /// as `shagger`'s BC7 compressor, so this crate need not know its type.
    extensions: std::sync::Mutex<Vec<std::sync::Arc<dyn std::any::Any + Send + Sync>>>,
    /// This device among the process's ([`Gpu::serial`]).
    serial: u64,
}

/// What [`Gpu::with_options`] asks of the adapter and device. The default
/// is what a game wants (and what [`Gpu::new`] uses): the fast GPU, big
/// memory blocks, timestamps and BC textures where the GPU has them. A
/// program that only draws 2D, such as a browser, asks for less. Not SHAG's.
#[derive(Debug, Clone)]
pub struct GpuOptions {
    pub power_preference: wgpu::PowerPreference,
    /// How wgpu sizes its memory blocks. `Performance` (the default)
    /// allocates 64 MB of system memory at a time for uploads and 128 MB for
    /// device memory, which is system memory too on an integrated GPU;
    /// `MemoryUsage` allocates 4 and 8 MB.
    pub memory_hints: wgpu::MemoryHints,
    /// `TIMESTAMP_QUERY` where the GPU has it, for timing passes (`washoi bench`).
    pub timestamps: bool,
    /// `TEXTURE_COMPRESSION_BC` where the GPU has it, for `texture_compression`.
    pub compressed_textures: bool,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            memory_hints: wgpu::MemoryHints::Performance,
            timestamps: true,
            compressed_textures: true,
        }
    }
}

impl GpuOptions {
    /// For a 2D program that keeps its memory small: small memory blocks, no
    /// timestamps or BC textures. Still the fast GPU, whose driver costs
    /// less memory than an integrated one's on the machines measured; set
    /// `power_preference` for laptops.
    #[must_use]
    pub fn lean() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            timestamps: false,
            compressed_textures: false,
        }
    }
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
    /// (`shagger::host` does).
    ///
    /// # Errors
    /// When no adapter or device is available.
    pub async fn new_async(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self, GpuError> {
        Self::with_options_async(instance, surface, &GpuOptions::default()).await
    }

    /// [`Gpu::new`] with [`GpuOptions`] other than the game's. Not SHAG's.
    ///
    /// # Errors
    /// When no adapter or device is available.
    pub fn with_options(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
        options: &GpuOptions,
    ) -> Result<Self, GpuError> {
        pollster::block_on(Self::with_options_async(instance, surface, options))
    }

    /// [`Gpu::with_options`] without blocking.
    ///
    /// # Errors
    /// When no adapter or device is available.
    pub async fn with_options_async(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
        options: &GpuOptions,
    ) -> Result<Self, GpuError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: options.power_preference,
                force_fallback_adapter: false,
                compatible_surface: surface,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| GpuError(format!("no GPU adapter: {e}")))?;
        // Timestamps where the GPU has them, for measuring its passes
        // (`washoi bench`); nothing else asks for them.
        let mut wanted = wgpu::Features::empty();
        if options.timestamps {
            wanted |= wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        }
        // BC textures where the GPU samples them (every desktop GPU, Apple
        // silicon included), for `texture_compression`.
        if options.compressed_textures {
            wanted |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("shagger"),
                required_features: adapter.features() & wanted,
                required_limits: wgpu::Limits {
                    // Dense morph deltas (vertices x targets) outgrow the
                    // 128 MiB default on a full body with many targets;
                    // ask for what the GPU has.
                    max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
                    max_buffer_size: adapter.limits().max_buffer_size,
                    ..wgpu::Limits::default().using_resolution(adapter.limits())
                },
                memory_hints: options.memory_hints.clone(),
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
        Ok(Self::from_device(instance, adapter, device, queue))
    }

    /// The device of a program that has one already, so that what is drawn
    /// here can go into its frames. Its limits are to be no less than
    /// `wgpu::Limits::default()`, and errors go where the program sends them.
    /// Not SHAG's.
    #[must_use]
    pub fn from_device(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        Self {
            instance,
            adapter,
            device,
            queue,
            extensions: std::sync::Mutex::new(Vec::new()),
            serial: NEXT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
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
        Self::headless_with_options(&GpuOptions::default())
    }

    /// [`Gpu::headless`] with [`GpuOptions`] other than the game's. Not SHAG's.
    ///
    /// # Errors
    /// When no adapter or device is available.
    pub fn headless_with_options(options: &GpuOptions) -> Result<Self, GpuError> {
        Self::with_options(
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env()),
            None,
            options,
        )
    }

    /// This device's `T`, made with `T::default()` the first time it is
    /// asked for: per-device state of a crate built on this one (`shagger`
    /// keeps its BC7 compressor here). Not SHAG's.
    #[must_use]
    pub fn extension<T: std::any::Any + Send + Sync + Default>(&self) -> std::sync::Arc<T> {
        let mut list = self
            .extensions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(found) = list.iter().find_map(|e| std::sync::Arc::clone(e).downcast::<T>().ok()) {
            return found;
        }
        let made = std::sync::Arc::new(T::default());
        list.push(made.clone());
        made
    }

    /// The adapter's name and backend, for logs.
    #[must_use]
    pub fn describe(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?})", info.name, info.backend)
    }
}
