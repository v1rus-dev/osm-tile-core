use osm_core::TileId;
use osm_loader::TileFormat;

use super::budget::{
    RASTER_TILE_APPROX_BYTES, TILE_ARRAY_LAYER_CAP, TILE_ARRAY_MIN_LAYERS, TILE_ARRAY_TILE_SIZE_PX,
    TileCacheLimits,
};
use super::cache::TileArrayCache;
#[cfg(feature = "vector")]
use super::cache::SizedLruCache;
use super::geometry::{TILE_UNIT_QUAD, TileInstanceRaw, TileQuadVertex, bytes_of};
#[cfg(feature = "vector")]
use super::geometry::{UploadedVectorTile, create_vector_transform_bind_group};
use super::logging::{log_error, log_info, log_warn};
use super::shaders::{
    TILE_INSTANCE_ATTRIBUTES, TILE_QUAD_VERTEX_ATTRIBUTES, TILE_SHADER, srgb_encode_prelude,
};
#[cfg(feature = "vector")]
use super::shaders::{TILE_TRANSFORM_SIZE, VECTOR_SHADER, VECTOR_VERTEX_ATTRIBUTES};
use super::surface_handle::SurfaceSource;

mod render;
mod upload;

/// A per-frame overlay composited on top of the map content. Implemented by the
/// out-of-crate desktop harness (e.g. an egui HUD); the engine only exposes the
/// plain `wgpu` seam and never depends on egui. Invoked inside `GpuSurface::render`
/// after the map passes and before the single `queue.submit(..)` + `present()`,
/// so it draws into the same swapchain frame using the same encoder.
#[cfg(not(target_os = "android"))]
pub trait FrameOverlay: Send {
    fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        config: &wgpu::SurfaceConfiguration,
    );
}

pub(crate) struct GpuSurface {
    surface: wgpu::Surface<'static>,
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    quad_pipeline: wgpu::RenderPipeline,
    // The static unit-quad vertex buffer (6 verts), shared by every tile instance.
    tile_unit_quad_buffer: wgpu::Buffer,
    // Per-frame instance buffer (one `TileInstanceRaw` per drawn quad), grown on
    // demand — mirrors the old per-tile vertex buffer's grow-on-demand pattern.
    tile_instance_buffer: wgpu::Buffer,
    tile_instance_buffer_capacity_bytes: u64,
    // The shared texture-2d-array backing all raster tiles, its bound view, and the
    // single (view + sampler) bind group. Created once; tiles occupy layers.
    tile_array_texture: wgpu::Texture,
    tile_array_bind_group: wgpu::BindGroup,
    pub(crate) uploaded_tiles: TileArrayCache,
    #[cfg(feature = "vector")]
    vector_pipeline: wgpu::RenderPipeline,
    #[cfg(feature = "vector")]
    vector_transform_layout: wgpu::BindGroupLayout,
    // Persistent per-tile transform uniform buffer + its dynamic-offset bind
    // group, grown (recreated) only when the drawn-tile count outgrows capacity
    // — mirrors the raster `tile_instance_buffer` to avoid per-frame allocation.
    #[cfg(feature = "vector")]
    vector_transform_buffer: wgpu::Buffer,
    #[cfg(feature = "vector")]
    vector_transform_buffer_capacity_bytes: u64,
    #[cfg(feature = "vector")]
    vector_transform_bind_group: wgpu::BindGroup,
    #[cfg(feature = "vector")]
    pub(crate) uploaded_vector_tiles: SizedLruCache<UploadedVectorTile>,
    // Instanced marker pass (Phase 0 SDF default points). Its instance buffer is
    // rebuilt only when `markers_dirty` (AC-25); the per-frame camera uniform is
    // written every frame from the shared `ViewRotation` terms.
    #[cfg(feature = "marker-render")]
    markers: crate::marker_render::MarkerPipeline,
    // Floating-origin reference `R` (z0 world pixels) the uploaded instance buffer
    // was built against; set alongside each upload so the per-frame uniform can
    // carry `R − camera_center` (see MarkerUniform::origin_minus_center).
    #[cfg(feature = "marker-render")]
    marker_origin_z0: (f64, f64),
    config: Option<wgpu::SurfaceConfiguration>,
    // The surface format the pipelines were built against (sRGB-preferring; see
    // `new`). `configure` forces the swapchain `config.format` to this SAME value so
    // the swapchain texture format and every pipeline's `ColorTargetState.format`
    // can never diverge (`get_default_config` would otherwise pick `formats[0]`).
    surface_format: wgpu::TextureFormat,
    // Whether the swapchain surface format is sRGB (desktop). When false (Android
    // GL), the shaders apply the sRGB OETF and the clear color is pre-encoded, since
    // the hardware performs no linear->sRGB encode on a non-sRGB target.
    surface_is_srgb: bool,
    // Optional per-frame overlay composited into the map frame (desktop HUD).
    #[cfg(not(target_os = "android"))]
    pub(crate) overlay: Option<Box<dyn FrameOverlay>>,
    // Keeps the window/display source alive for as long as the surface exists
    // (create_surface_unsafe borrows it; Drop releases NativeWindow on Android).
    _surface_source: SurfaceSource,
}

impl GpuSurface {
    pub(crate) fn new(source: SurfaceSource, runtime: &tokio::runtime::Runtime) -> Result<Self, String> {
        // `mut` is only needed on Android, where the backend is overridden below.
        #[cfg_attr(not(target_os = "android"), allow(unused_mut))]
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        // Android forces the GL backend (kept from the original renderer — the
        // emulator's Vulkan path was unreliable). Off-Android use wgpu's default
        // backend selection (Vulkan/Metal/DX12). This is a target split, not a
        // feature split: a Linux `android-renderer` smoke build must not force GL.
        #[cfg(target_os = "android")]
        {
            instance_descriptor.backends = wgpu::Backends::GL;
        }
        let instance = wgpu::Instance::new(instance_descriptor);
        let surface = match &source {
            #[cfg(target_os = "android")]
            SurfaceSource::Android(native_window) => {
                log_info("using OpenGL backend for Android wgpu surface");
                let raw_window_handle =
                    wgpu::rwh::AndroidNdkWindowHandle::new(native_window.raw_handle()).into();
                let raw_display_handle = wgpu::rwh::AndroidDisplayHandle::new().into();
                unsafe {
                    instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                        raw_display_handle: Some(raw_display_handle),
                        raw_window_handle,
                    })
                }
                .map_err(|error| error.to_string())?
            }
            #[cfg(not(target_os = "android"))]
            SurfaceSource::Desktop(window) => {
                // Same unsafe RawHandle path as Android so the surface is
                // 'static and the window is kept alive via `_surface_source`.
                // The concrete desktop window is supplied by the T-2 harness.
                let raw_window_handle = window
                    .window_handle()
                    .map_err(|error| error.to_string())?
                    .as_raw();
                let raw_display_handle = window
                    .display_handle()
                    .map_err(|error| error.to_string())?
                    .as_raw();
                unsafe {
                    instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                        raw_display_handle: Some(raw_display_handle),
                        raw_window_handle,
                    })
                }
                .map_err(|error| error.to_string())?
            }
        };
        let adapter = runtime
            .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                // wgpu 30 added limit bucketing (a fingerprinting mitigation for
                // untrusted/web content); `false` keeps the native renderer's
                // pre-30 behavior of exposing the adapter's real limits.
                apply_limit_buckets: false,
            }))
            .map_err(|error| error.to_string())?;
        let adapter_limits = adapter.limits();
        let mut required_limits =
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
        // The engine uses no compute pipelines and no storage buffers/textures, but
        // downlevel_defaults() still requests compute limits (e.g.
        // max_compute_workgroups_per_dimension = 65535) and storage limits (e.g.
        // max_storage_buffer_binding_size = 128 MiB) that the Android emulator's GLES
        // adapter does not grant (it reports these as low as 0), which fails request_device
        // and leaves the map black. Clamp these (unused) limits down to what the adapter
        // actually reports; real devices already meet or exceed what the renderer needs.
        required_limits.max_compute_workgroups_per_dimension = required_limits
            .max_compute_workgroups_per_dimension
            .min(adapter_limits.max_compute_workgroups_per_dimension);
        required_limits.max_compute_invocations_per_workgroup = required_limits
            .max_compute_invocations_per_workgroup
            .min(adapter_limits.max_compute_invocations_per_workgroup);
        required_limits.max_compute_workgroup_size_x = required_limits
            .max_compute_workgroup_size_x
            .min(adapter_limits.max_compute_workgroup_size_x);
        required_limits.max_compute_workgroup_size_y = required_limits
            .max_compute_workgroup_size_y
            .min(adapter_limits.max_compute_workgroup_size_y);
        required_limits.max_compute_workgroup_size_z = required_limits
            .max_compute_workgroup_size_z
            .min(adapter_limits.max_compute_workgroup_size_z);
        required_limits.max_compute_workgroup_storage_size = required_limits
            .max_compute_workgroup_storage_size
            .min(adapter_limits.max_compute_workgroup_storage_size);
        required_limits.max_storage_buffer_binding_size = required_limits
            .max_storage_buffer_binding_size
            .min(adapter_limits.max_storage_buffer_binding_size);
        required_limits.max_storage_buffers_per_shader_stage = required_limits
            .max_storage_buffers_per_shader_stage
            .min(adapter_limits.max_storage_buffers_per_shader_stage);
        required_limits.max_storage_textures_per_shader_stage = required_limits
            .max_storage_textures_per_shader_stage
            .min(adapter_limits.max_storage_textures_per_shader_stage);
        required_limits.max_dynamic_storage_buffers_per_pipeline_layout = required_limits
            .max_dynamic_storage_buffers_per_pipeline_layout
            .min(adapter_limits.max_dynamic_storage_buffers_per_pipeline_layout);
        // Raster-tile texture-array capacity: the target layer count clamped to what
        // the adapter grants (GLES3 guarantees ≥256). `downlevel_defaults()` already
        // requests 256 array layers, so `max` below only raises the requested limit
        // when the clamped capacity exceeds 256 — and never above the adapter's max,
        // keeping request_device valid. No artificial floor is applied: if an adapter
        // reports fewer than the safe working-set minimum we clamp to what it grants
        // and warn, rather than requesting more layers than it supports.
        let adapter_max_layers = adapter_limits.max_texture_array_layers;
        let tile_array_capacity = TILE_ARRAY_LAYER_CAP.min(adapter_max_layers);
        if adapter_max_layers < TILE_ARRAY_MIN_LAYERS {
            log_warn(format!(
                "adapter max_texture_array_layers={} is below the safe raster-tile \
                 working set ({}); the tile array may churn near capacity",
                adapter_max_layers, TILE_ARRAY_MIN_LAYERS
            ));
        }
        required_limits.max_texture_array_layers = required_limits
            .max_texture_array_layers
            .max(tile_array_capacity);
        // One-time GPU-capability log: the adapter's array-layer limit and the CAP
        // the raster tile array is created with (useful when diagnosing per-device
        // texture-array limits on real hardware).
        log_info(format!(
            "tile texture array: adapter max_texture_array_layers={}, using CAP={}",
            adapter_limits.max_texture_array_layers, tile_array_capacity
        ));
        let (device, queue) = runtime
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("osm-map-renderer-device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
            .map_err(|error| error.to_string())?;
        // The swapchain surface config format. Prefer an sRGB format when the backend
        // exposes one: desktop (Vulkan/Metal) does (e.g. Bgra8UnormSrgb), which makes
        // the render target hardware-encode linear->sRGB — the correct reference path.
        // The Android GL backend exposes ONLY non-sRGB swapchain formats (empirically
        // [Rgba8Unorm, Bgra8Unorm, Rgba16Float]) and does not support
        // SURFACE_VIEW_FORMATS, so neither an sRGB surface nor an sRGB view of it is
        // possible; `find` returns None and we keep `formats.first()`. On that
        // non-sRGB path the shaders apply the sRGB OETF themselves (see `encode_srgb`).
        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|format| format.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface reported no supported formats".to_owned())?;
        // When the render target is NOT an sRGB format the hardware does no linear->
        // sRGB encode on store, so the fragment shaders must apply it manually to
        // match the desktop sRGB-target reference. On an sRGB target this is `false`
        // and the injected `encode_srgb` is the identity (no double encode).
        let surface_is_srgb = surface_format.is_srgb();
        let tile_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("osm-map-renderer-tile-bind-group-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            // The raster pass samples ONE texture-2d-array (all tiles
                            // as layers) so the whole pass binds a single texture.
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("osm-map-renderer-tile-pipeline-layout"),
            bind_group_layouts: &[Some(&tile_bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("osm-map-renderer-tile-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}{}", srgb_encode_prelude(surface_is_srgb), TILE_SHADER).into(),
            ),
        });
        let tile_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("osm-map-renderer-tile-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let quad_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("osm-map-renderer-tile-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    // Slot 0: the static unit quad (per-vertex).
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TileQuadVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &TILE_QUAD_VERTEX_ATTRIBUTES,
                    }),
                    // Slot 1: per-instance tile placement + uv_rect + layer.
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TileInstanceRaw>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &TILE_INSTANCE_ATTRIBUTES,
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // Static unit-quad vertex buffer, uploaded once (shared by every instance).
        let tile_unit_quad_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-map-renderer-tile-unit-quad-buffer"),
            size: std::mem::size_of_val(&TILE_UNIT_QUAD) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tile_unit_quad_buffer, 0, bytes_of(&TILE_UNIT_QUAD));
        // Per-frame instance buffer, grown on demand in the raster pass.
        let tile_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-map-renderer-tile-instance-buffer"),
            size: 1,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The shared raster texture array: TILE×TILE×CAP, `Rgba8UnormSrgb` (same
        // format as the old per-tile textures), one bind group over its full-array
        // view + the sampler. Created once; `upload_tile` writes tiles into layers.
        let tile_array_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("osm-map-renderer-tile-array-texture"),
            size: wgpu::Extent3d {
                width: TILE_ARRAY_TILE_SIZE_PX,
                height: TILE_ARRAY_TILE_SIZE_PX,
                depth_or_array_layers: tile_array_capacity,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let tile_array_view = tile_array_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("osm-map-renderer-tile-array-view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let tile_array_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("osm-map-renderer-tile-array-bind-group"),
            layout: &tile_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tile_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&tile_sampler),
                },
            ],
        });

        // Vector render path: a position+color pipeline whose per-tile transform
        // (normalized tile-local -> clip space) is a dynamic-offset uniform.
        #[cfg(feature = "vector")]
        let vector_transform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("osm-map-renderer-vector-transform-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(TILE_TRANSFORM_SIZE),
                    },
                    count: None,
                }],
            });
        #[cfg(feature = "vector")]
        let vector_pipeline = {
            let vector_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("osm-map-renderer-vector-pipeline-layout"),
                    bind_group_layouts: &[Some(&vector_transform_layout)],
                    immediate_size: 0,
                });
            let vector_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("osm-map-renderer-vector-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    format!("{}{}", srgb_encode_prelude(surface_is_srgb), VECTOR_SHADER).into(),
                ),
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("osm-map-renderer-vector-pipeline"),
                layout: Some(&vector_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &vector_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<crate::vector_mesh::VectorVertex>()
                            as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &VECTOR_VERTEX_ATTRIBUTES,
                    })],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &vector_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // Persistent transform uniform buffer, sized for one tile initially and
        // grown on demand in `render_vector`.
        #[cfg(feature = "vector")]
        let vector_transform_buffer_capacity_bytes = device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(TILE_TRANSFORM_SIZE as u32)
            as u64;
        #[cfg(feature = "vector")]
        let vector_transform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-map-renderer-vector-transform-buffer"),
            size: vector_transform_buffer_capacity_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        #[cfg(feature = "vector")]
        let vector_transform_bind_group = create_vector_transform_bind_group(
            &device,
            &vector_transform_layout,
            &vector_transform_buffer,
        );

        // The instanced marker pipeline shares the swapchain format so its pass
        // composites over the tile/vector passes with `LoadOp::Load`. It derives the
        // same in-shader sRGB-encode decision from that format (see `encode_srgb`).
        #[cfg(feature = "marker-render")]
        let markers = crate::marker_render::MarkerPipeline::new(&device, surface_format);

        Ok(Self {
            surface,
            _instance: instance,
            adapter,
            device,
            queue,
            quad_pipeline,
            tile_unit_quad_buffer,
            tile_instance_buffer,
            tile_instance_buffer_capacity_bytes: 1,
            tile_array_texture,
            tile_array_bind_group,
            // The raster GPU cache holds up to CAP tiles, one per array layer. Its
            // byte limit is the smaller of the configured GPU budget and what the
            // array can physically hold (CAP × one-tile-bytes), so the byte-based
            // eviction in `enforce_cache_limits` keeps the resident count within the
            // array's layer capacity (each layer is a fixed 256×256×4 slot). With the
            // 512-layer CAP this is 128 MiB (512 tiles) — equal to the 128 MiB budget
            // and several times the largest realistic working set.
            uploaded_tiles: TileArrayCache::new(
                tile_array_capacity,
                (tile_array_capacity as usize * RASTER_TILE_APPROX_BYTES)
                    .min(TileCacheLimits::default().gpu_bytes),
            ),
            #[cfg(feature = "vector")]
            vector_pipeline,
            #[cfg(feature = "vector")]
            vector_transform_layout,
            #[cfg(feature = "vector")]
            vector_transform_buffer,
            #[cfg(feature = "vector")]
            vector_transform_buffer_capacity_bytes,
            #[cfg(feature = "vector")]
            vector_transform_bind_group,
            #[cfg(feature = "vector")]
            uploaded_vector_tiles: SizedLruCache::new(TileCacheLimits::default().gpu_bytes),
            #[cfg(feature = "marker-render")]
            markers,
            #[cfg(feature = "marker-render")]
            marker_origin_z0: (0.0, 0.0),
            config: None,
            surface_format,
            surface_is_srgb,
            #[cfg(not(target_os = "android"))]
            overlay: None,
            _surface_source: source,
        })
    }

    pub(crate) fn configure(&mut self, width_px: u32, height_px: u32) {
        if width_px == 0 || height_px == 0 {
            return;
        }

        let Some(mut config) = self
            .surface
            .get_default_config(&self.adapter, width_px, height_px)
        else {
            log_error("failed to choose Android wgpu surface configuration");
            return;
        };

        // `get_default_config` picks `caps.formats[0]`, which has NO sRGB preference,
        // whereas the pipelines were built for the sRGB-preferring `surface_format`
        // resolved in `new` (see there). Force the swapchain to that SAME format so
        // the swapchain texture format and the pipelines' `ColorTargetState.format`
        // cannot diverge on any backend/driver that orders formats differently — a
        // mismatch is a wgpu validation error at render. `surface_format` was chosen
        // from `caps.formats`, so it is always a valid surface format.
        config.format = self.surface_format;

        // The desktop egui overlay renders into a non-sRGB view of the swapchain
        // to avoid double gamma correction (see `render`); the map path keeps
        // rendering into the sRGB `config.format` view unchanged. Whitelist the
        // stripped format so that non-sRGB view is allowed. Harmless on Android
        // (no overlay), but gated to keep the Android surface config untouched.
        //
        // Android note: the GL backend does NOT support the SURFACE_VIEW_FORMATS
        // downlevel flag, so a `view_formats` whitelist here would fail
        // `Surface::configure` outright. The Android sRGB correction is therefore
        // done in-shader (see `encode_srgb`), not via a swapchain view.
        #[cfg(not(target_os = "android"))]
        if config.format.is_srgb() {
            config.view_formats = vec![config.format.remove_srgb_suffix()];
        }

        self.surface.configure(&self.device, &config);
        self.config = Some(config);
    }

    /// Whether the tile is already in the GPU cache for the given instance
    /// format. Vector mode must consult `uploaded_vector_tiles`, not the raster
    /// `uploaded_tiles` (which stays empty in vector mode), or the upload-gating
    /// loop treats every vector tile as perpetually not-yet-uploaded.
    pub(crate) fn tile_uploaded(&self, tile_id: &TileId, format: TileFormat) -> bool {
        match format {
            TileFormat::Raster => self.uploaded_tiles.contains_key(tile_id),
            #[cfg(feature = "vector")]
            TileFormat::Vector => self.uploaded_vector_tiles.contains_key(tile_id),
            #[cfg(not(feature = "vector"))]
            TileFormat::Vector => false,
        }
    }

    /// (bytes, entry count) of the GPU cache active for the instance format —
    /// raster `uploaded_tiles` or, under `vector`, `uploaded_vector_tiles`. The
    /// inactive cache stays empty, so only the active one is reported.
    pub(crate) fn active_cache_usage(&self, format: TileFormat) -> (usize, usize) {
        match format {
            TileFormat::Raster => (
                self.uploaded_tiles.current_size_bytes,
                self.uploaded_tiles.entries.len(),
            ),
            #[cfg(feature = "vector")]
            TileFormat::Vector => (
                self.uploaded_vector_tiles.current_size_bytes,
                self.uploaded_vector_tiles.entries.len(),
            ),
            #[cfg(not(feature = "vector"))]
            TileFormat::Vector => (0, 0),
        }
    }
}
