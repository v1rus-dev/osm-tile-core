//! Linux desktop harness for the raster/vector tile renderer, with an egui
//! debug overlay (HUD + control buttons + simulations).
//!
//! Opens a winit window (X11) and drives the shared GPU renderer through the
//! public desktop facade (`AndroidMapRenderer::{new, surface_created, resize,
//! set_camera, set_overlay, latest_stats, clear_cache, set_prefetch_enabled,
//! set_simulated_latency_ms}`). Renders raster/vector tiles from a local server
//! with mouse-drag pan and scroll zoom, and composites an egui HUD on top.
//!
//! Threading model (research Option A): the winit event loop + egui UI run on
//! the MAIN thread (which owns the `AndroidMapRenderer` handle, so control
//! callbacks call the facade directly); the map renders on the engine's WORKER
//! thread. Each frame the main thread tessellates egui and ships an `EguiPaint`
//! (Send) over an mpsc channel to the `EguiOverlay` (which lives on the worker
//! thread and owns the `wgpu`-side `EguiPaintRenderer` — an in-house renderer for
//! egui's tessellated output, so the overlay tracks the engine's wgpu with no
//! `egui-wgpu` dependency).
//!
//! Run with:
//!   cargo run -p osm-tile-engine --example desktop --features desktop

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use osm_renderer::{
    ClusterOptions, ClusterRadius, DefaultPointStyle, GeoPoint, LayerId, Marker, MarkerFilter,
    MarkerIcon, MarkerId, MarkerLayer, MarkerOptions, MarkerShape, RgbaColor,
};
use osm_renderer::{CameraAnimation, RenderViewport, screen_to_geo};
use osm_tile_engine::HitTarget;
use osm_tile_engine::MapCamera;
use osm_tile_engine::android_renderer::{
    AndroidMapRenderer, FrameOverlay, TelemetrySnapshot, TileEvent, TileFormat, TilePipelineStage,
};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

// Default local raster tile server (overridable via the TILE_URL env var).
const TILE_URL_TEMPLATE: &str = "http://localhost:8080/tile/{z}/{x}/{y}.png";
// Default local vector (MVT) tile server, used when TILE_FORMAT=vector and no
// TILE_URL is given.
const VECTOR_TILE_URL_TEMPLATE: &str = "http://localhost:3000/planet_osm_line/{z}/{x}/{y}";
// Web-Mercator tile size; world width/height in px is TILE_SIZE * 2^zoom.
const TILE_SIZE_PX: f64 = 256.0;
// Web-Mercator latitude limit — beyond this the projection is undefined.
const MAX_MERCATOR_LAT: f64 = 85.051_128_78;
// Demo zoom range (the local OSM server typically serves up to z19).
const MIN_ZOOM: f64 = 1.0;
const MAX_ZOOM: f64 = 19.0;

// HUD redraw cadence (~60 fps). The main thread wakes on this interval, reruns
// egui, and nudges the worker to render so the HUD stays live even when the
// camera is idle — a bounded wait, not a busy-spin, so it never pins a core.
const HUD_FRAME_INTERVAL: Duration = Duration::from_millis(16);
// Auto-pan drift per frame, in degrees of longitude.
const AUTO_PAN_STEP_DEG: f64 = 0.15;
// Default zoom used by "Reset view" (matches the initial camera in `new`).
const DEFAULT_ZOOM: f64 = 2.0;
// Degrees of bearing per pixel of horizontal drag when rotating (Shift/Ctrl + drag).
const ROTATE_SENSITIVITY_DEG: f64 = 0.3;
// A left press+release that never moved more than this many physical px is a tap
// (hit-test), not a drag (pan). Above it, the gesture is a pan and taps are ignored.
const TAP_MAX_MOVE_PX: f64 = 6.0;
// A left press held (without moving past TAP_MAX_MOVE_PX) at least this long fires a
// long-press: it hands the client the map coordinate under the cursor + what's on it.
const LONG_PRESS_MS: u64 = 500;
// Zoom levels a cluster tap adds in one step toward the tapped point (instant
// fallback when camera animation is off / mid-animation / no dissolve target).
const CLUSTER_TAP_ZOOM_STEP: f64 = 1.0;
// Duration of the animated cluster dissolve-zoom (cursor-anchored ZoomAbout).
const CLUSTER_DISSOLVE_MS: u64 = 400;
// Duration of an animated fly-to (teleport presets / Reset view).
const CAMERA_FLYTO_MS: u64 = 600;

// Smoothstep easing (ease-in-out) for the camera-animation driver, on already-clamped
// `t ∈ [0, 1]`. Matches the shape of `Easing::EaseInOut` without importing it.
fn ease_smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

// Bearing step (degrees) for the HUD rotate-left / rotate-right buttons.
const ROTATE_BUTTON_STEP_DEG: f64 = 15.0;
// HUD right-panel width in logical points (egui works in points). The physical
// width is this times the surface density; it drives both the panel size and the
// content inset so the map centers/rotates in the area left of the panel.
const HUD_PANEL_WIDTH_LOGICAL: f64 = 320.0;
// Ring-buffer length for the FPS / frame-time sparklines (~2 s at 60 fps).
const HISTORY_CAP: usize = 120;
// Cache-usage ProgressBar denominators. These MIRROR the engine's private
// `DEFAULT_RAM_TILE_CACHE_LIMIT_BYTES` / `DEFAULT_GPU_TILE_CACHE_LIMIT_BYTES`
// (android_renderer.rs) — kept in sync manually; the facade exposes only usage,
// not the limits.
const RAM_CACHE_BUDGET_BYTES: u64 = 96 * 1024 * 1024;
const GPU_CACHE_BUDGET_BYTES: u64 = 128 * 1024 * 1024;

// Zoom preset buttons.
const ZOOM_PRESETS: &[f64] = &[0.0, 2.0, 5.0, 8.0, 11.0, 14.0, 17.0];
// Named teleport presets (label, lat, lon). Coordinates are approximate.
const TELEPORTS: &[(&str, f64, f64)] = &[
    ("0, 0", 0.0, 0.0),
    ("London", 51.50, -0.12),
    ("New York", 40.71, -74.01),
    ("Tokyo", 35.68, 139.69),
];

// --- Cross-thread egui paint payload -------------------------------------
// Produced on the main thread, consumed on the worker thread. Everything here
// is `Send` (egui's tessellated output + texture deltas are plain data), so it
// crosses the mpsc channel cleanly.
struct EguiPaint {
    primitives: Vec<egui::ClippedPrimitive>,
    textures_delta: egui::TexturesDelta,
    pixels_per_point: f32,
}

// --- Worker-thread overlay ------------------------------------------------
// Implements the engine's `FrameOverlay` seam. Created on the MAIN thread with
// only a `Receiver` + `None` renderer (so it is trivially `Send` when moved to
// the worker via `set_overlay`); the `EguiPaintRenderer` is built lazily on
// the first `paint` call, on the worker thread, where the `wgpu::Device` lives.
struct EguiOverlay {
    rx: Receiver<EguiPaint>,
    renderer: Option<EguiPaintRenderer>,
    // Most-recent tessellated primitives + scale, retained so the HUD is
    // redrawn even on frames where the map re-rendered without a new paint.
    primitives: Vec<egui::ClippedPrimitive>,
    pixels_per_point: f32,
}

impl EguiOverlay {
    fn new(rx: Receiver<EguiPaint>) -> Self {
        Self {
            rx,
            renderer: None,
            primitives: Vec::new(),
            pixels_per_point: 1.0,
        }
    }
}

impl FrameOverlay for EguiOverlay {
    fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        config: &wgpu::SurfaceConfiguration,
    ) {
        // Lazy construction on the worker thread. The renderer is single-sampled
        // with no depth (egui needs none), matching the LoadOp::Load pass below.
        // The color target uses the non-sRGB (stripped) format because the engine
        // composites the overlay into a non-sRGB view of the swapchain to avoid
        // double gamma correction; `remove_srgb_suffix` is a no-op on an already-
        // non-sRGB format, so this is correct for both surface kinds. The renderer
        // selects the gamma-vs-linear fragment path from `is_srgb()` on this format
        // exactly as egui-wgpu did, so a non-sRGB target gets the gamma path.
        let renderer = self.renderer.get_or_insert_with(|| {
            EguiPaintRenderer::new(device, config.format.remove_srgb_suffix())
        });

        // Drain ALL pending paints, preserving egui's per-frame set→(render)→free
        // atomicity across the batched drain rather than accumulating every
        // message's frees to the end. Each message's `free`s are held in
        // `pending_frees` and applied lazily, just BEFORE the NEXT message's `set`s
        // — so if a later message re-`set`s a `TextureId` that an earlier message
        // freed (egui's `TextureManager` recycles freed Managed ids), that set wins
        // and the stale free never destroys the recreated texture. The LAST drained
        // message's frees stay in `pending_frees` and are applied AFTER rendering
        // below, so no texture referenced by the drawn frame is freed mid-pass.
        // Primitives are only ever overwritten, never dropped (dropping one would
        // lose incremental egui texture deltas and corrupt the atlas).
        let mut pending_frees: Vec<egui::TextureId> = Vec::new();
        while let Ok(paint) = self.rx.try_recv() {
            for id in pending_frees.drain(..) {
                renderer.free_texture(&id);
            }
            for (id, delta) in &paint.textures_delta.set {
                renderer.update_texture(device, queue, *id, delta);
            }
            pending_frees = paint.textures_delta.free;
            self.primitives = paint.primitives;
            self.pixels_per_point = paint.pixels_per_point;
        }

        if self.primitives.is_empty() {
            // Flush the last message's deferred frees before bailing out so they
            // are not leaked to the next paint.
            for id in &pending_frees {
                renderer.free_texture(id);
            }
            return;
        }

        let screen = ScreenDescriptor {
            size_in_pixels: [config.width, config.height],
            pixels_per_point: self.pixels_per_point,
        };

        // Upload vertex/index/uniform data via `queue.write_buffer`, which the
        // wgpu queue orders ahead of the engine's own `queue.submit(encoder)` that
        // follows this call — so the overlay pass reads fresh data. (Our renderer
        // emits no callbacks, hence no separate command buffers to submit.)
        renderer.update_buffers(device, queue, &self.primitives, &screen);

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    // LoadOp::Load composites over the map frame already drawn into
                    // this swapchain view (egui uses premultiplied alpha).
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.render(&mut pass.forget_lifetime(), &self.primitives, &screen);
        }

        // Apply the rendered frame's frees only now — after the pass — so no
        // texture the draw referenced is destroyed mid-pipeline.
        for id in &pending_frees {
            renderer.free_texture(id);
        }
    }
}

// --- In-house egui renderer (replaces egui-wgpu) --------------------------
// A faithful port of the subset of egui-wgpu 0.35's `Renderer` (matching our
// pinned egui) that the HUD needs, running on the ENGINE's own wgpu so the
// overlay never pins a wgpu version of its own. Covers mesh primitives with
// scissor clipping and egui-managed textures (font atlas + partial updates).
// Deliberate omissions vs egui-wgpu, all safe because the HUD never exercises
// them: `Primitive::Callback` (skipped, not panicked on — the HUD emits only
// meshes); user/native textures (the HUD uses only egui-managed textures); and
// the dithering / predictable-texture-filtering shader paths (both are always
// off here). sRGB/gamma handling and premultiplied-alpha blending are preserved
// exactly.

// egui vertex/fragment WGSL, ported from egui-wgpu 0.35's `egui.wgsl`. The vertex
// stage maps a position in points → NDC via the `screen_size` uniform and unpacks
// the packed-u32 gamma-space color. Two fragment entry points mirror egui: the
// gamma-framebuffer one (selected for a NON-sRGB target, our case) writes gamma
// colors straight out; the linear-framebuffer one (sRGB target) converts gamma →
// linear so the target's sRGB OETF cancels it back. Premultiplied alpha is done
// by the pipeline blend state, not the shader.
const EGUI_SHADER: &str = r#"
struct VertexOutput {
    @location(0) tex_coord: vec2<f32>,
    @location(1) color: vec4<f32>, // gamma 0-1, premultiplied
    @builtin(position) position: vec4<f32>,
};

struct Locals {
    screen_size: vec2<f32>, // in points
    _padding: vec2<u32>,    // pad to 16 bytes (uniform layout)
};
@group(0) @binding(0) var<uniform> r_locals: Locals;

// 0-1 linear from 0-1 sRGB gamma.
fn linear_from_gamma_rgb(srgb: vec3<f32>) -> vec3<f32> {
    let cutoff = srgb < vec3<f32>(0.04045);
    let lower = srgb / vec3<f32>(12.92);
    let higher = pow((srgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    return select(higher, lower, cutoff);
}

// [u8; 4] sRGB packed as u32 -> [r, g, b, a] in 0..1.
fn unpack_color(color: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(color & 255u),
        f32((color >> 8u) & 255u),
        f32((color >> 16u) & 255u),
        f32((color >> 24u) & 255u),
    ) / 255.0;
}

fn position_from_screen(screen_pos: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(
        2.0 * screen_pos.x / r_locals.screen_size.x - 1.0,
        1.0 - 2.0 * screen_pos.y / r_locals.screen_size.y,
        0.0,
        1.0,
    );
}

@vertex
fn vs_main(
    @location(0) a_pos: vec2<f32>,
    @location(1) a_tex_coord: vec2<f32>,
    @location(2) a_color: u32,
) -> VertexOutput {
    var out: VertexOutput;
    out.tex_coord = a_tex_coord;
    out.color = unpack_color(a_color);
    out.position = position_from_screen(a_pos);
    return out;
}

@group(1) @binding(0) var r_tex_color: texture_2d<f32>;
@group(1) @binding(1) var r_tex_sampler: sampler;

// sRGB (linear-aware) target: convert gamma -> linear.
@fragment
fn fs_main_linear_framebuffer(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_gamma = textureSample(r_tex_color, r_tex_sampler, in.tex_coord);
    let out_color_gamma = in.color * tex_gamma;
    let out_color_linear = linear_from_gamma_rgb(out_color_gamma.rgb);
    return vec4<f32>(out_color_linear, out_color_gamma.a);
}

// Non-sRGB ("gamma") target: write gamma colors directly (egui's preferred path).
@fragment
fn fs_main_gamma_framebuffer(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_gamma = textureSample(r_tex_color, r_tex_sampler, in.tex_coord);
    return in.color * tex_gamma;
}
"#;

// Matches egui-wgpu's initial dynamic-buffer sizes (1024 verts, 1024 triangles).
const VERTEX_BUFFER_START_CAPACITY: u64 =
    (std::mem::size_of::<egui::epaint::Vertex>() * 1024) as u64;
const INDEX_BUFFER_START_CAPACITY: u64 = (std::mem::size_of::<u32>() * 1024 * 3) as u64;

/// Screen geometry for a frame — mirrors egui-wgpu's `ScreenDescriptor`.
struct ScreenDescriptor {
    /// Framebuffer size in physical pixels.
    size_in_pixels: [u32; 2],
    /// High-DPI scale factor (physical pixels per logical point).
    pixels_per_point: f32,
}

impl ScreenDescriptor {
    fn screen_size_in_points(&self) -> [f32; 2] {
        [
            self.size_in_pixels[0] as f32 / self.pixels_per_point,
            self.size_in_pixels[1] as f32 / self.pixels_per_point,
        ]
    }
}

/// A GPU texture + its bind group, keyed by `egui::TextureId`. Only egui-managed
/// textures are stored (the HUD registers no native/user textures), so both
/// fields are always present.
struct TextureEntry {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    options: egui::epaint::textures::TextureOptions,
}

struct EguiPaintRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    textures: HashMap<egui::TextureId, TextureEntry>,
    samplers: HashMap<egui::epaint::textures::TextureOptions, wgpu::Sampler>,

    vertex_buffer: wgpu::Buffer,
    vertex_capacity: u64,
    index_buffer: wgpu::Buffer,
    index_capacity: u64,
    // Reused per-frame scratch: concatenated vertex/index bytes plus the per-mesh
    // byte sub-ranges into each buffer (kept so `render` can bind slices).
    vertex_scratch: Vec<u8>,
    index_scratch: Vec<u8>,
    vertex_slices: Vec<Range<usize>>,
    index_slices: Vec<Range<usize>>,
    // Last uploaded screen size, to skip redundant uniform writes (egui does this).
    prev_screen_size: [f32; 2],
}

impl EguiPaintRenderer {
    fn new(device: &wgpu::Device, output_color_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("egui"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(EGUI_SHADER)),
        });

        // Uniform buffer is 16 bytes (vec2<f32> screen_size + 8 bytes padding),
        // zero-initialized (wgpu zeroes new buffers, matching the shader default).
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui_uniform_buffer"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("egui_uniform_bind_group_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                        ty: wgpu::BufferBindingType::Uniform,
                    },
                    count: None,
                }],
            });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("egui_uniform_bind_group"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: None,
                }),
            }],
        });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("egui_texture_bind_group_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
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
            label: Some("egui_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&texture_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("egui_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    // 2xf32 pos, 2xf32 uv, 4xu8 unorm color packed as u32 = 20 bytes.
                    array_stride: 5 * 4,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Uint32],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::default(),
                // egui is not winding-consistent, so backface culling stays off.
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::default(),
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if output_color_format.is_srgb() {
                    "fs_main_linear_framebuffer"
                } else {
                    "fs_main_gamma_framebuffer"
                }),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_color_format,
                    // Premultiplied-alpha blend, identical to egui-wgpu.
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_buffer,
            uniform_bind_group,
            texture_bind_group_layout,
            textures: HashMap::new(),
            samplers: HashMap::new(),
            vertex_buffer: create_vertex_buffer(device, VERTEX_BUFFER_START_CAPACITY),
            vertex_capacity: VERTEX_BUFFER_START_CAPACITY,
            index_buffer: create_index_buffer(device, INDEX_BUFFER_START_CAPACITY),
            index_capacity: INDEX_BUFFER_START_CAPACITY,
            vertex_scratch: Vec::new(),
            index_scratch: Vec::new(),
            vertex_slices: Vec::new(),
            index_slices: Vec::new(),
            // Buffers start zeroed, so the "previous" size is [0, 0] — the first
            // real frame differs and triggers the initial uniform write.
            prev_screen_size: [0.0, 0.0],
        }
    }

    /// Apply one egui texture delta (font atlas at `TextureId::Managed(0)` or a
    /// partial `pos` patch). Mirrors egui-wgpu's `Renderer::update_texture`.
    fn update_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: egui::TextureId,
        delta: &egui::epaint::ImageDelta,
    ) {
        let width = delta.image.width() as u32;
        let height = delta.image.height() as u32;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let pixels = match &delta.image {
            egui::epaint::ImageData::Color(image) => &image.pixels,
        };
        // SAFETY: `Color32` is `#[repr(C)]` over `[u8; 4]` (POD, every bit pattern
        // valid), so viewing a `&[Color32]` as raw bytes is sound. Native-endian
        // matches the GPU on this (little-endian) desktop target, as egui's own
        // bytemuck cast also assumes.
        let data: &[u8] = unsafe { pod_bytes(pixels) };

        let (texture, origin, reuse_bind_group) = if let Some(pos) = delta.pos {
            // Partial update: reuse the existing texture; reuse its bind group too
            // unless the sampler options changed.
            let entry = self
                .textures
                .remove(&id)
                .expect("egui overlay: partial update of an unallocated texture");
            let origin = wgpu::Origin3d {
                x: pos[0] as u32,
                y: pos[1] as u32,
                z: 0,
            };
            let reuse = if delta.options == entry.options {
                Some(entry.bind_group)
            } else {
                None
            };
            (entry.texture, origin, reuse)
        } else {
            // Full update: (re)create the texture at exactly the delta's size, or
            // glyph UVs (normalized by the CPU atlas size) would sample wrong rows.
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("egui_texture"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
            });
            (texture, wgpu::Origin3d::ZERO, None)
        };

        let bind_group = reuse_bind_group.unwrap_or_else(|| {
            let sampler = self
                .samplers
                .entry(delta.options)
                .or_insert_with(|| create_sampler(delta.options, device));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("egui_texture_bind_group"),
                layout: &self.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &texture.create_view(&wgpu::TextureViewDescriptor::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            size,
        );

        self.textures.insert(
            id,
            TextureEntry {
                texture,
                bind_group,
                options: delta.options,
            },
        );
    }

    /// Free a texture. Called AFTER rendering (egui's ordering) so a freed texture
    /// is never referenced mid-pipeline.
    fn free_texture(&mut self, id: &egui::TextureId) {
        if let Some(entry) = self.textures.remove(id) {
            entry.texture.destroy();
        }
    }

    /// Upload uniform + vertex + index data. Must be called before `render`.
    /// Uses `queue.write_buffer`, which the queue orders ahead of the caller's
    /// subsequent `submit`, so the overlay pass reads fresh data.
    fn update_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        paint_jobs: &[egui::ClippedPrimitive],
        screen: &ScreenDescriptor,
    ) {
        let screen_size = screen.screen_size_in_points();
        if screen_size != self.prev_screen_size {
            // 16-byte uniform: screen_size (2xf32) then 8 bytes of padding left 0.
            let mut bytes = [0u8; 16];
            bytes[0..4].copy_from_slice(&screen_size[0].to_ne_bytes());
            bytes[4..8].copy_from_slice(&screen_size[1].to_ne_bytes());
            queue.write_buffer(&self.uniform_buffer, 0, &bytes);
            self.prev_screen_size = screen_size;
        }

        self.vertex_scratch.clear();
        self.index_scratch.clear();
        self.vertex_slices.clear();
        self.index_slices.clear();

        for egui::ClippedPrimitive { primitive, .. } in paint_jobs {
            // Only meshes contribute buffer data; callbacks are skipped so the
            // slice iterators in `render` stay aligned with the mesh primitives.
            if let egui::epaint::Primitive::Mesh(mesh) = primitive {
                let v_start = self.vertex_scratch.len();
                // SAFETY: `epaint::Vertex` is `#[repr(C)]` POD (2xPos2 + Color32,
                // 20 bytes, no padding), sound to view as bytes; same native-endian
                // assumption as egui's bytemuck cast.
                self.vertex_scratch
                    .extend_from_slice(unsafe { pod_bytes(&mesh.vertices) });
                self.vertex_slices.push(v_start..self.vertex_scratch.len());

                let i_start = self.index_scratch.len();
                // SAFETY: `&[u32]` -> `&[u8]`, POD, native-endian as above.
                self.index_scratch
                    .extend_from_slice(unsafe { pod_bytes(&mesh.indices) });
                self.index_slices.push(i_start..self.index_scratch.len());
            }
        }

        if !self.index_scratch.is_empty() {
            let needed = self.index_scratch.len() as u64;
            if self.index_capacity < needed {
                // Grow by doubling (min needed), matching egui-wgpu.
                self.index_capacity = (self.index_capacity * 2).max(needed);
                self.index_buffer = create_index_buffer(device, self.index_capacity);
            }
            queue.write_buffer(&self.index_buffer, 0, &self.index_scratch);
        }
        if !self.vertex_scratch.is_empty() {
            let needed = self.vertex_scratch.len() as u64;
            if self.vertex_capacity < needed {
                self.vertex_capacity = (self.vertex_capacity * 2).max(needed);
                self.vertex_buffer = create_vertex_buffer(device, self.vertex_capacity);
            }
            queue.write_buffer(&self.vertex_buffer, 0, &self.vertex_scratch);
        }
    }

    /// Draw the tessellated primitives into an existing render pass. `render_pass`
    /// is `'static` (via `forget_lifetime`); wgpu keeps referenced resources alive.
    /// `update_buffers` MUST have been called first.
    fn render(
        &self,
        render_pass: &mut wgpu::RenderPass<'static>,
        paint_jobs: &[egui::ClippedPrimitive],
        screen: &ScreenDescriptor,
    ) {
        let pixels_per_point = screen.pixels_per_point;
        let size_in_pixels = screen.size_in_pixels;

        let mut index_slices = self.index_slices.iter();
        let mut vertex_slices = self.vertex_slices.iter();
        let mut needs_reset = true;

        for egui::ClippedPrimitive {
            clip_rect,
            primitive,
        } in paint_jobs
        {
            if needs_reset {
                render_pass.set_viewport(
                    0.0,
                    0.0,
                    size_in_pixels[0] as f32,
                    size_in_pixels[1] as f32,
                    0.0,
                    1.0,
                );
                render_pass.set_pipeline(&self.pipeline);
                render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                needs_reset = false;
            }

            match primitive {
                egui::epaint::Primitive::Mesh(mesh) => {
                    // Advance both iterators regardless of scissor, keeping them
                    // aligned with the per-mesh slices recorded in update_buffers.
                    let index_slice = index_slices
                        .next()
                        .expect("egui overlay: update_buffers must run before render");
                    let vertex_slice = vertex_slices
                        .next()
                        .expect("egui overlay: update_buffers must run before render");

                    let rect = ScissorRect::new(clip_rect, pixels_per_point, size_in_pixels);
                    if rect.width == 0 || rect.height == 0 {
                        // Skip zero-sized clip areas (nothing visible).
                        continue;
                    }
                    render_pass.set_scissor_rect(rect.x, rect.y, rect.width, rect.height);

                    if let Some(entry) = self.textures.get(&mesh.texture_id) {
                        render_pass.set_bind_group(1, &entry.bind_group, &[]);
                        render_pass.set_index_buffer(
                            self.index_buffer
                                .slice(index_slice.start as u64..index_slice.end as u64),
                            wgpu::IndexFormat::Uint32,
                        );
                        render_pass.set_vertex_buffer(
                            0,
                            self.vertex_buffer
                                .slice(vertex_slice.start as u64..vertex_slice.end as u64),
                        );
                        render_pass.draw_indexed(0..mesh.indices.len() as u32, 0, 0..1);
                    } else {
                        log::warn!("egui overlay: missing texture {:?}", mesh.texture_id);
                    }
                }
                // The HUD emits no paint callbacks; skip gracefully (no panic).
                egui::epaint::Primitive::Callback(_) => {}
            }
        }

        render_pass.set_scissor_rect(0, 0, size_in_pixels[0], size_in_pixels[1]);
    }
}

/// View a slice of `#[repr(C)]` plain-old-data as raw bytes for GPU upload.
///
/// # Safety
/// `T` must be `#[repr(C)]` POD with no padding and no invalid bit patterns
/// (used here only for `epaint::Vertex`, `Color32`, and `u32`). Byte order is
/// native-endian, matching the little-endian desktop target and egui's own cast.
unsafe fn pod_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

fn create_sampler(
    options: egui::epaint::textures::TextureOptions,
    device: &wgpu::Device,
) -> wgpu::Sampler {
    use egui::epaint::textures::{TextureFilter, TextureWrapMode};
    let convert = |filter: TextureFilter| match filter {
        TextureFilter::Nearest => wgpu::FilterMode::Nearest,
        TextureFilter::Linear => wgpu::FilterMode::Linear,
    };
    let address_mode = match options.wrap_mode {
        TextureWrapMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        TextureWrapMode::Repeat => wgpu::AddressMode::Repeat,
        TextureWrapMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("egui_sampler"),
        mag_filter: convert(options.magnification),
        min_filter: convert(options.minification),
        address_mode_u: address_mode,
        address_mode_v: address_mode,
        ..Default::default()
    })
}

fn create_vertex_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("egui_vertex_buffer"),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        size,
        mapped_at_creation: false,
    })
}

fn create_index_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("egui_index_buffer"),
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        size,
        mapped_at_creation: false,
    })
}

/// A clip rectangle in physical pixels. Ported from egui-wgpu's `ScissorRect`.
struct ScissorRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl ScissorRect {
    fn new(clip_rect: &egui::epaint::Rect, pixels_per_point: f32, target_size: [u32; 2]) -> Self {
        // Scale to physical pixels, round, then clamp to the framebuffer.
        let clip_min_x = (pixels_per_point * clip_rect.min.x).round() as u32;
        let clip_min_y = (pixels_per_point * clip_rect.min.y).round() as u32;
        let clip_max_x = (pixels_per_point * clip_rect.max.x).round() as u32;
        let clip_max_y = (pixels_per_point * clip_rect.max.y).round() as u32;

        let clip_min_x = clip_min_x.clamp(0, target_size[0]);
        let clip_min_y = clip_min_y.clamp(0, target_size[1]);
        let clip_max_x = clip_max_x.clamp(clip_min_x, target_size[0]);
        let clip_max_y = clip_max_y.clamp(clip_min_y, target_size[1]);

        Self {
            x: clip_min_x,
            y: clip_min_y,
            width: clip_max_x - clip_min_x,
            height: clip_max_y - clip_min_y,
        }
    }
}

// Cap on the number of independent marker groups the HUD exposes.
const MARKER_GROUP_CAP: usize = 8;

// Default fill colors cycled per group ordinal so freshly added groups read as
// visually distinct out of the box.
const MARKER_GROUP_COLORS: [[u8; 3]; 4] =
    [[66, 133, 244], [219, 68, 55], [15, 157, 88], [244, 180, 0]];

// Marker default-point size slider bounds (device px).
const MARKER_SIZE_RANGE: std::ops::RangeInclusive<f32> = 4.0..=48.0;
// Marker stroke-width slider bounds (device px).
const MARKER_STROKE_RANGE: std::ops::RangeInclusive<f32> = 0.0..=8.0;
// Per-marker zoom slider bounds (matches the tile pyramid; MarkerOptions accepts
// up to TileId::MAX_ZOOM = 30, but 22 covers every zoom the demo reaches).
const MARKER_ZOOM_MAX: u32 = 22;

// User-pins layer (long-press drop/remove). A dedicated layer + kind kept separate
// from the demo groups: its `ByKind(["pin"])` filter renders exactly the pins, never
// clusters them, and draws them above the group layers.
const PIN_LAYER_ID: &str = "user-pins";
const PIN_KIND: &str = "pin";
// z-index above every group layer (groups use z = ordinal, 1-based) so pins draw on top.
const PIN_LAYER_Z: i32 = 1_000;

/// How demo markers are scattered relative to the camera center.
#[derive(Debug, Clone, Copy, PartialEq)]
enum MarkerDistribution {
    /// A near-square grid (with light jitter) spanning roughly the viewport.
    Spread,
    /// A tight jittered blob around the center.
    Clustered,
}

/// One independent, named batch of demo markers with its own spawn config,
/// render layer, and live marker set. Groups are visually isolated: every marker
/// in a group is tagged `kind = name` and the group's `MarkerLayer` filters
/// `ByKind([name])`, so groups z-order, toggle, and fade independently (this is
/// what now drives the AC-27 z-order and AC-28 ByKind-filter demonstrations,
/// per-group).
#[derive(Debug, Clone)]
struct MarkerGroupConfig {
    /// Auto-assigned ("group-1", "group-2", …). Doubles as the render `LayerId`
    /// and the marker `kind` tag; not user-editable. Uniqueness is guaranteed by
    /// the monotonic ordinal it is minted from.
    name: String,
    // --- spawn config ---
    count: usize,
    distribution: MarkerDistribution,
    shape: MarkerShape,
    // sRGB fill color for the color picker ([r, g, b]); alpha is fixed opaque.
    color: [u8; 3],
    size_px: f32,
    stroke_px: f32,
    min_zoom: u32,
    max_zoom: u32,
    // --- layer config ---
    visible: bool,
    opacity: f32,
    z_index: i32,
    // Clustering (AC-14/AC-16 visual check): when enabled the group's layer carries
    // `cluster: Some(ClusterOptions{ radius_px, .. })`, collapsing nearby markers to
    // one cluster representative; disabled ⇒ `cluster: None` (every marker drawn).
    cluster_enabled: bool,
    cluster_radius_px: f64,
    // --- runtime state ---
    // The group's currently-live markers: the source of truth for its positions
    // and ids. Operations on OTHER groups never recompute these against the
    // current camera, so previously-spawned groups keep their world position and
    // ids intact.
    spawned: Vec<Marker>,
}

impl MarkerGroupConfig {
    // Sensible defaults for a freshly added group; `ordinal` drives the name, the
    // z-index, and the cycled default color.
    fn new(ordinal: usize) -> Self {
        Self {
            name: format!("group-{ordinal}"),
            count: 100,
            distribution: MarkerDistribution::Spread,
            shape: MarkerShape::Circle,
            color: MARKER_GROUP_COLORS[(ordinal - 1) % MARKER_GROUP_COLORS.len()],
            size_px: 16.0,
            stroke_px: 2.0,
            min_zoom: 0,
            max_zoom: MARKER_ZOOM_MAX,
            visible: true,
            opacity: 1.0,
            z_index: ordinal as i32,
            cluster_enabled: false,
            cluster_radius_px: 60.0,
            spawned: Vec::new(),
        }
    }

    // Build this group's render layer. The id is the group name and the filter is
    // `ByKind([name])`, so the layer renders exactly this group's markers (every
    // one is tagged `kind = name`) — visually isolating and independently
    // z-ordering the group.
    fn to_layer(&self) -> Option<MarkerLayer> {
        let layer_id = match LayerId::new(self.name.clone()) {
            Ok(id) => id,
            Err(error) => {
                log::warn!("invalid marker layer id {:?}: {error}", self.name);
                return None;
            }
        };
        let mut layer = MarkerLayer::new(layer_id, self.z_index);
        layer.common.visible = self.visible;
        layer.common.opacity = self.opacity;
        layer.filter = MarkerFilter::ByKind(BTreeSet::from([self.name.clone()]));
        // Clustering toggle (AC-14/AC-16 visual check). `max_zoom` is lifted to the
        // demo's zoom ceiling so the collapse stays visible across the whole range.
        if self.cluster_enabled {
            layer.cluster = Some(ClusterOptions {
                radius: ClusterRadius::Pixels(self.cluster_radius_px as f32),
                max_zoom: MARKER_ZOOM_MAX,
                ..ClusterOptions::default()
            });
        }
        Some(layer)
    }
}

/// A per-group button press, deferred out of the egui `iter_mut` loop so the
/// group vec can be borrowed mutably for the widgets and then mutated by the
/// action handlers afterwards.
enum GroupAction {
    Respawn(usize),
    Spam(usize),
    Clear(usize),
    Remove(usize),
}

struct DesktopMap {
    // Kept alive for the surface lifetime; the renderer also holds a clone.
    window: Option<Arc<Window>>,
    renderer: Option<AndroidMapRenderer>,
    // Camera state, mirrored here so pan/zoom can mutate then re-send it.
    center_lat: f64,
    center_lon: f64,
    zoom: f64,
    // Map rotation away from north, in degrees, normalized to [0, 360).
    bearing: f64,
    // Pointer state for drag-to-pan (physical pixels).
    cursor: PhysicalPosition<f64>,
    dragging: bool,
    // Tap-vs-drag detection: where the current left press started (None when no press
    // is active or egui took it), and whether the pointer has since moved past
    // `TAP_MAX_MOVE_PX`. A press+release with no move past the threshold is a tap.
    press_origin: Option<PhysicalPosition<f64>>,
    moved_since_press: bool,
    // Long-press tracking (shares press_origin/moved_since_press with the tap machine):
    // when the left press started, and whether the long-press already fired this press.
    press_time: Option<Instant>,
    long_press_fired: bool,
    // Last tap hit-test outcome, shown in the HUD ("marker <id>" / "cluster (<n>)").
    last_hit: Option<String>,
    // Last long-press result (map coordinate + what's under it), shown in the HUD.
    last_long_press: Option<String>,
    // Camera-animation driver: when true, cluster taps animate a dissolve-zoom and
    // teleport/reset presets fly-to instead of jumping instantly.
    camera_anim_enabled: bool,
    // Active camera animation: (animation, start instant, duration). Sampled each
    // frame; cleared at completion or on manual input (drag/rotate/wheel).
    camera_anim: Option<(CameraAnimation, Instant, Duration)>,
    // Latest keyboard modifier state; Shift/Ctrl + drag rotates instead of pans.
    modifiers: ModifiersState,
    // Tile source format, shown in the HUD.
    format: TileFormat,
    // egui main-thread state.
    egui_ctx: Option<egui::Context>,
    egui_state: Option<egui_winit::State>,
    egui_paint_tx: Option<Sender<EguiPaint>>,
    // Debug-control UI state.
    prefetch_enabled: bool,
    latency_ms: u64,
    auto_pan: bool,
    // Rolling telemetry history for the HUD sparklines (one sample per HUD frame).
    fps_history: VecDeque<f32>,
    frame_ms_history: VecDeque<f32>,
    // --- Marker-control UI state (the "Markers" HUD section) ---------------
    // Independent named marker groups; each owns its spawn config, render layer,
    // and live marker set.
    marker_groups: Vec<MarkerGroupConfig>,
    // Monotonic global marker-id allocator; every built marker consumes one and
    // ids are never reused.
    next_marker_id: u64,
    // Monotonic ordinal for auto-naming new groups ("group-N").
    next_group_ordinal: usize,
    // User-dropped pins (long-press on empty map), separate from the group sets.
    // Included in `rebuild_all_markers` so a rebuild (zoom/cluster change, group
    // respawn) preserves them; keyed lookups scan this small collection.
    user_pins: Vec<Marker>,
}

impl DesktopMap {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            center_lat: 0.0,
            center_lon: 0.0,
            zoom: 2.0,
            bearing: 0.0,
            cursor: PhysicalPosition::new(0.0, 0.0),
            dragging: false,
            press_origin: None,
            moved_since_press: false,
            press_time: None,
            long_press_fired: false,
            last_hit: None,
            last_long_press: None,
            camera_anim_enabled: true,
            camera_anim: None,
            modifiers: ModifiersState::empty(),
            format: TileFormat::Raster,
            egui_ctx: None,
            egui_state: None,
            egui_paint_tx: None,
            prefetch_enabled: true,
            latency_ms: 0,
            auto_pan: false,
            fps_history: VecDeque::with_capacity(HISTORY_CAP),
            frame_ms_history: VecDeque::with_capacity(HISTORY_CAP),
            // Start with a single group "group-1"; keep the MARKER_COUNT env hook
            // as its initial count (0 = demo off).
            marker_groups: {
                let mut group = MarkerGroupConfig::new(1);
                group.count = marker_demo_count().unwrap_or(0);
                vec![group]
            },
            next_marker_id: 0,
            // "group-1" consumed ordinal 1, so the next added group is "group-2".
            next_group_ordinal: 2,
            user_pins: Vec::new(),
        }
    }

    // Push the current camera state to the renderer (pitch fixed at 0;
    // set_camera coalesces on the worker so per-move sends are cheap).
    fn send_camera(&self) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        renderer.set_camera(self.current_camera());
    }

    // The camera mirrored by the app's scalar fields (pitch fixed at 0).
    fn current_camera(&self) -> MapCamera {
        MapCamera {
            center_lat: self.center_lat,
            center_lon: self.center_lon,
            zoom: self.zoom,
            bearing: self.bearing,
            pitch: 0.0,
        }
    }

    // The render viewport (surface size/density + the HUD content inset) the worker
    // uses each frame — needed to sample a `ZoomAbout` animation's pin. `None` until a
    // surface size is known.
    fn current_viewport(&self) -> Option<RenderViewport> {
        let window = self.window.as_ref()?;
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return None;
        }
        let density = window.scale_factor();
        RenderViewport::new(size.width, size.height, density)
            .and_then(|viewport| {
                viewport.with_content_insets(0.0, 0.0, HUD_PANEL_WIDTH_LOGICAL * density, 0.0)
            })
            .ok()
    }

    // Start a camera animation now (replaces any active one).
    fn start_camera_anim(&mut self, anim: CameraAnimation, duration: Duration) {
        self.camera_anim = Some((anim, Instant::now(), duration));
    }

    // Advance the active camera animation to `now`, writing the sampled camera into the
    // app's scalar fields and pushing it. Cleared when progress reaches 1.0. Runs once
    // per rendered frame (from `run_egui_frame`).
    fn advance_camera_animation(&mut self) {
        let Some((anim, start, duration)) = self.camera_anim else {
            return;
        };
        let Some(viewport) = self.current_viewport() else {
            return;
        };
        let secs = duration.as_secs_f64();
        let t_raw = if secs > 0.0 {
            (start.elapsed().as_secs_f64() / secs).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let t = ease_smoothstep(t_raw);
        match anim.sample(viewport, t) {
            Ok(cam) => {
                self.center_lat = cam.center_lat;
                self.center_lon = cam.center_lon;
                self.zoom = cam.zoom;
                self.bearing = cam.bearing;
                self.send_camera();
            }
            Err(error) => {
                log::warn!("camera animation sample failed: {error}");
                self.camera_anim = None;
                return;
            }
        }
        if t_raw >= 1.0 {
            self.camera_anim = None;
        }
    }

    // Fly-to `to` when camera animation is enabled, else jump instantly. Used by the
    // HUD teleport presets and Reset view (the general fly-to path).
    fn fly_or_jump_to(&mut self, to: MapCamera) {
        if self.camera_anim_enabled {
            let from = self.current_camera();
            self.start_camera_anim(
                CameraAnimation::FlyTo { from, to },
                Duration::from_millis(CAMERA_FLYTO_MS),
            );
        } else {
            // Cancel any in-flight animation so a mid-flight toggle-off + instant
            // jump isn't clobbered by the next frame's advance_camera_animation.
            self.camera_anim = None;
            self.center_lat = to.center_lat;
            self.center_lon = to.center_lon;
            self.zoom = to.zoom;
            self.bearing = to.bearing;
            self.send_camera();
        }
    }

    // I2 instant cursor-anchored single-step zoom toward the cursor (cluster-tap
    // fallback when animation is off / mid-animation / no dissolve target).
    fn cluster_zoom_step_instant(&mut self) {
        let new_zoom = (self.zoom + CLUSTER_TAP_ZOOM_STEP).clamp(MIN_ZOOM, MAX_ZOOM);
        match self.zoomed_camera_about_cursor(new_zoom) {
            Some(camera) => {
                self.center_lat = camera.center_lat;
                self.center_lon = camera.center_lon;
                self.zoom = camera.zoom;
            }
            None => self.zoom = new_zoom,
        }
        self.send_camera();
    }

    // Compute a cursor-anchored zoom to `new_zoom`, keeping the geo point under
    // the pointer fixed. Rebuilds the same camera + viewport (including the HUD
    // content inset) the renderer uses each frame. Returns `None` — so the caller
    // falls back to center-anchored zoom — when the surface isn't ready, the
    // cursor is outside the surface bounds, or the pin math fails.
    fn zoomed_camera_about_cursor(&self, new_zoom: f64) -> Option<MapCamera> {
        let window = self.window.as_ref()?;
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return None;
        }
        // Cursor outside the surface -> fall back to center-anchored zoom.
        if !(0.0..=f64::from(size.width)).contains(&self.cursor.x)
            || !(0.0..=f64::from(size.height)).contains(&self.cursor.y)
        {
            return None;
        }
        let density = window.scale_factor();
        let camera = MapCamera {
            center_lat: self.center_lat,
            center_lon: self.center_lon,
            zoom: self.zoom,
            bearing: self.bearing,
            pitch: 0.0,
        };
        // Same viewport + HUD inset the renderer rebuilds (see set_content_insets).
        let viewport = match RenderViewport::new(size.width, size.height, density).and_then(
            |viewport| {
                viewport.with_content_insets(0.0, 0.0, HUD_PANEL_WIDTH_LOGICAL * density, 0.0)
            },
        ) {
            Ok(viewport) => viewport,
            Err(error) => {
                log::warn!("cursor-anchored zoom: invalid viewport: {error}");
                return None;
            }
        };
        match camera.zoomed_about(viewport, (self.cursor.x, self.cursor.y), new_zoom) {
            Ok(camera) => Some(camera),
            Err(error) => {
                log::warn!("cursor-anchored zoom failed: {error}");
                None
            }
        }
    }

    // Resolve a tap at the current cursor against the rendered markers/clusters:
    // a marker toggles its selection; a cluster zooms one step toward the tapped
    // point; empty space clears the HUD readout. Called only for a genuine tap
    // (see the MouseInput handler's tap-vs-drag gate).
    fn handle_tap(&mut self) {
        let hit = self
            .renderer
            .as_ref()
            .and_then(|renderer| renderer.hit_test_at((self.cursor.x, self.cursor.y)));
        match hit {
            Some(HitTarget::Marker(id)) => {
                if let Some(renderer) = self.renderer.as_ref() {
                    renderer.toggle_marker_selection(id);
                }
                self.last_hit = Some(format!("marker {id}"));
            }
            Some(HitTarget::Cluster { members }) => {
                let count = members.len();
                if self.camera_anim.is_some() {
                    // Mid-animation: ignore cluster taps so a running dissolve/fly-to
                    // isn't interrupted (the user can still drag to cancel it).
                } else if self.camera_anim_enabled {
                    // Fly-to the cluster centroid while zooming to the dissolve zoom —
                    // where the whole layer re-clustered no longer keeps these members
                    // in one group. The camera center anchors at the focal point (the
                    // visible-region center, shifted by the HUD inset), so flying to the
                    // centroid brings the cluster to the middle of the map area, which
                    // is the intent. Fall back to the instant step if unresolvable.
                    match self
                        .renderer
                        .as_ref()
                        .and_then(|renderer| renderer.cluster_focus_target(&members))
                    {
                        // Only animate to a dissolve zoom the camera can actually reach
                        // (demo MAX_ZOOM). The dissolve cap can exceed it (cluster
                        // max_zoom + 1); flying to a clamped, still-clustered zoom would
                        // finish without splitting — so fall back to the instant step.
                        Some((centroid, target_zoom)) if (target_zoom as f64) <= MAX_ZOOM => {
                            let to = MapCamera {
                                center_lat: centroid.lat,
                                center_lon: centroid.lon,
                                zoom: target_zoom as f64,
                                bearing: self.bearing,
                                pitch: 0.0,
                            };
                            self.start_camera_anim(
                                CameraAnimation::FlyTo {
                                    from: self.current_camera(),
                                    to,
                                },
                                Duration::from_millis(CLUSTER_DISSOLVE_MS),
                            );
                        }
                        // No target, or a target above the reachable ceiling → instant
                        // single step (lets the user tap again to keep zooming in).
                        _ => self.cluster_zoom_step_instant(),
                    }
                } else {
                    // Animation disabled: keep the I2 instant single-step behavior.
                    self.cluster_zoom_step_instant();
                }
                self.last_hit = Some(format!("cluster ({count})"));
            }
            None => self.last_hit = None,
        }
    }

    // Fire a long-press once the left button has been held still (movement under
    // TAP_MAX_MOVE_PX) for LONG_PRESS_MS. Runs each frame; `long_press_fired` makes it
    // one-shot, and a drag (moved_since_press) or the release cancels candidacy — so it
    // coexists with the I2 tap/drag state machine (a fired long-press suppresses the
    // release-time tap; a short press still taps; a drag still pans, neither fires).
    fn check_long_press(&mut self) {
        if self.long_press_fired || self.moved_since_press {
            return;
        }
        let (Some(_origin), Some(pressed_at)) = (self.press_origin, self.press_time) else {
            return;
        };
        if pressed_at.elapsed() < Duration::from_millis(LONG_PRESS_MS) {
            return;
        }
        self.long_press_fired = true;

        // Resolve the map coordinate under the cursor + what (if anything) is on it via
        // the existing reusable primitives, then hand both to the client seam. A
        // long-press is a QUERY — it never starts a camera animation, even mid-tween.
        let Some(viewport) = self.current_viewport() else {
            return;
        };
        let camera = self.current_camera();
        let geo = match screen_to_geo(camera, viewport, (self.cursor.x, self.cursor.y)) {
            Ok(geo) => geo,
            Err(error) => {
                log::warn!("long-press screen_to_geo failed: {error}");
                return;
            }
        };
        let hit = self
            .renderer
            .as_ref()
            .and_then(|renderer| renderer.hit_test_at((self.cursor.x, self.cursor.y)));
        self.on_long_press(geo, hit);
    }

    // Client seam: a long-press delivers a MAP COORDINATE (`geo`) plus what is under it
    // (`hit`); the client decides what to do. This demo's client behavior:
    //   - empty map        → drop a user pin at `geo`;
    //   - on a user pin    → remove that pin;
    //   - on a group marker→ report only (no destructive default);
    //   - on a cluster     → report only.
    // Every case is surfaced in the HUD so the delivered coordinate is visible.
    fn on_long_press(&mut self, geo: GeoPoint, hit: Option<HitTarget>) {
        self.last_long_press = Some(match hit {
            None => match self.drop_pin(geo) {
                Some(id) => format!("dropped pin {id} at {:.5}, {:.5}", geo.lat, geo.lon),
                None => format!("{:.5}, {:.5} [empty]", geo.lat, geo.lon),
            },
            Some(HitTarget::Marker(id)) if self.is_user_pin(id) => {
                self.remove_pin(id);
                format!("removed pin {id}")
            }
            Some(HitTarget::Marker(id)) => {
                format!("{:.5}, {:.5} [marker {id}]", geo.lat, geo.lon)
            }
            Some(HitTarget::Cluster { members }) => {
                format!("{:.5}, {:.5} [cluster({})]", geo.lat, geo.lon, members.len())
            }
        });
    }

    // Whether `id` is one of the user-dropped pins (vs a group marker).
    fn is_user_pin(&self, id: MarkerId) -> bool {
        self.user_pins.iter().any(|marker| marker.id == id)
    }

    // Drop a user pin at `geo`: build a distinct-styled `kind = "pin"` marker with a
    // fresh id, upsert it (renders immediately under the pins layer) and track it in
    // `user_pins` (so `rebuild_all_markers` preserves it). Returns the new id, or
    // `None` if the marker fails to build (logged, never panics).
    fn drop_pin(&mut self, geo: GeoPoint) -> Option<MarkerId> {
        let id = self.next_marker_id;
        self.next_marker_id += 1;
        // Distinct look vs the demo groups: a magenta pin with a white stroke.
        let style = DefaultPointStyle {
            shape: MarkerShape::Pin,
            color: RgbaColor([230, 30, 120, 255]),
            size_px: 24.0,
            stroke_width_px: 2.0,
            stroke_color: RgbaColor::WHITE,
        };
        let options = MarkerOptions {
            kind: PIN_KIND.to_owned(),
            icon: MarkerIcon::Default(style),
            min_zoom: 0,
            max_zoom: MARKER_ZOOM_MAX,
            ..MarkerOptions::default()
        };
        let marker = match Marker::new(id, geo, options) {
            Ok(marker) => marker,
            Err(error) => {
                log::warn!("failed to build pin {id}: {error}");
                return None;
            }
        };
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.upsert_markers(vec![marker.clone()]);
        }
        self.user_pins.push(marker);
        Some(id)
    }

    // Remove a user pin by id from both the tracking collection and the store.
    fn remove_pin(&mut self, id: MarkerId) {
        self.user_pins.retain(|marker| marker.id != id);
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.remove_marker(id);
        }
    }

    // Run one egui frame on the main thread: collect input, build the UI (which
    // calls the facade directly for control actions), tessellate, and ship the
    // paint to the overlay. Then nudge the worker to render (it only renders on
    // demand) so the HUD refreshes with live telemetry even when idle.
    fn run_egui_frame(&mut self) {
        let Some(window) = self.window.clone() else {
            return;
        };
        // While minimized the worker's render() early-returns before the overlay
        // drains the channel, so stop producing paints entirely — we must not drop
        // paints (that would lose incremental egui texture deltas and corrupt the
        // atlas), so we throttle production instead to keep the channel bounded.
        if window.is_minimized() == Some(true) {
            return;
        }
        let Some(ctx) = self.egui_ctx.clone() else {
            return;
        };
        // Advance any active camera animation before building the UI, so the HUD shows
        // the tweened camera and the trailing send_camera ships it.
        self.advance_camera_animation();
        // Time-based long-press detection (the left button held still past the
        // threshold) — fires at most once per press.
        self.check_long_press();
        let raw_input = match self.egui_state.as_mut() {
            Some(state) => state.take_egui_input(&window),
            None => return,
        };

        // egui 0.35 unified the entry point: `run_ui` hands the closure a
        // top-level `&mut Ui` (the old `run` + `&Context` closure is gone), and
        // panels are added onto that Ui via the unified `Panel` type.
        let full_output = ctx.run_ui(raw_input, |ui| self.build_ui(ui));

        if let Some(state) = self.egui_state.as_mut() {
            state.handle_platform_output(&window, full_output.platform_output);
        }
        let primitives = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        if let Some(tx) = self.egui_paint_tx.as_ref() {
            // Send failure means the worker/overlay is gone; nothing to recover.
            let _ = tx.send(EguiPaint {
                primitives,
                textures_delta: full_output.textures_delta,
                pixels_per_point: full_output.pixels_per_point,
            });
        }

        // Drive a worker render so the freshly-sent paint is composited and the
        // HUD telemetry stays live; also picks up any camera change build_ui made.
        self.send_camera();
    }

    // Build the debug HUD + controls. Runs inside `Context::run_ui` with
    // exclusive `&mut self`, so control callbacks mutate local state and call the
    // facade (`clear_cache`/`set_prefetch_enabled`/`set_simulated_latency_ms`)
    // directly; camera changes are picked up by the `send_camera` at the end of
    // the frame. Only a right `Panel` is added — the rest of the top-level Ui is
    // left transparent so the map shows through underneath.
    fn build_ui(&mut self, root_ui: &mut egui::Ui) {
        let stats = self
            .renderer
            .as_ref()
            .map(|renderer| renderer.latest_stats())
            .unwrap_or_default();

        // One telemetry sample per HUD frame feeds the sparklines.
        push_capped(&mut self.fps_history, stats.fps);
        push_capped(&mut self.frame_ms_history, stats.avg_frame_ms);

        // Advance the camera each frame while auto-pan is on so FPS-under-load is
        // observable; the end-of-frame send_camera applies it.
        if self.auto_pan {
            self.center_lon += AUTO_PAN_STEP_DEG;
            if self.center_lon > 180.0 {
                self.center_lon -= 360.0;
            }
        }

        egui::Panel::right("debug_hud")
            .resizable(false)
            .default_size(HUD_PANEL_WIDTH_LOGICAL as f32)
            .show(root_ui, |ui| {
                ui.heading("Debug HUD");
                // Scroll so the grouped sections still fit smaller windows.
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.performance_section(ui, &stats);
                    self.pipeline_section(ui, &stats);
                    self.marker_section(ui);
                    self.navigation_section(ui);
                    self.simulation_section(ui);
                    self.cache_section(ui, &stats);
                });
            });
    }

    fn performance_section(&mut self, ui: &mut egui::Ui, stats: &TelemetrySnapshot) {
        egui::CollapsingHeader::new("Performance")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("FPS:");
                    // Color-coded: green healthy, yellow marginal, red stalling.
                    ui.colored_label(fps_color(stats.fps), format!("{:.1}", stats.fps));
                });
                ui.label(format!("frame: {:.2} ms", stats.avg_frame_ms));
                ui.label(format!("render: {:.2} ms", stats.avg_render_ms));

                ui.label(format!("FPS (last {})", self.fps_history.len()));
                // Floor the FPS axis at 60 so a healthy line sits mid-height.
                draw_sparkline(ui, &self.fps_history, 60.0, fps_color(stats.fps));
                ui.label("frame ms");
                // Floor the frame-time axis at 16 ms (the ~60 fps budget).
                draw_sparkline(ui, &self.frame_ms_history, 16.0, egui::Color32::LIGHT_BLUE);

                ui.separator();
                ui.label(format!("fetch: {:.2} ms", stats.avg_fetch_ms));
                ui.label(format!("decode: {:.2} ms", stats.avg_decode_ms));
                ui.label(format!("upload: {:.2} ms", stats.avg_upload_ms));

                ui.separator();
                ui.label(format!(
                    "queued: {} | in flight: {}",
                    stats.tiles_queued, stats.tiles_in_flight
                ));
                ui.label(format!(
                    "uploads: {} done / {} deferred",
                    stats.uploads_completed, stats.uploads_deferred
                ));
            });
    }

    // Pipeline telemetry: current zoom, per-stage counts, and a scrolling log of
    // the loader's recent tile stage transitions (Phase B). Everything is read
    // from the `TelemetrySnapshot` — no extra cross-thread channels.
    fn pipeline_section(&mut self, ui: &mut egui::Ui, stats: &TelemetrySnapshot) {
        egui::CollapsingHeader::new("Pipeline")
            .default_open(true)
            .show(ui, |ui| {
                ui.label(format!("Zoom: {:.2} (z{})", stats.zoom, stats.zoom_level));
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("queued: {}", stats.queued));
                    ui.label("/");
                    ui.label(format!("fetching: {}", stats.fetching));
                    ui.label("/");
                    ui.label(format!("decoding: {}", stats.decode_queue));
                    ui.label("/");
                    ui.label(format!("loaded: {}", stats.loaded));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!(
                        "plan: {} / cap: {}",
                        stats.plan_size, stats.plan_cap
                    ));
                    ui.label("/");
                    // Treadmill canary: red whenever protected-plan tiles are
                    // being evicted from the RAM cache (should stay 0).
                    if stats.protected_evictions > 0 {
                        ui.colored_label(
                            egui::Color32::from_rgb(0xf4, 0x43, 0x36),
                            format!("protected evict: {}", stats.protected_evictions),
                        );
                    } else {
                        ui.label(format!("protected evict: {}", stats.protected_evictions));
                    }
                });
                ui.separator();
                ui.label(format!(
                    "recent events ({})",
                    stats.recent_tile_events.len()
                ));
                // Newest at the bottom; stick there so the latest transitions
                // stay in view as the log fills.
                egui::ScrollArea::vertical()
                    .max_height(160.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for event in &stats.recent_tile_events {
                            pipeline_event_row(ui, event);
                        }
                    });
            });
    }

    // Interactive marker controls. Every control drives the public marker facade
    // (`upsert_markers` / `clear_markers` / `set_marker_layer`) — the same API a
    // consumer uses. Markers are organized into independent named groups: each is
    // its own batch with its own spawn config, render layer, and lifecycle. Spawn
    // config / style / zoom edits take effect on the next Spawn/Respawn (deferred
    // so dragging a slider doesn't churn the store); layer edits (visible / z /
    // opacity) apply immediately.
    fn marker_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Markers")
            .default_open(false)
            .show(ui, |ui| {
                // --- Global actions ----------------------------------------
                let mut add_group = false;
                let mut respawn_all = false;
                let mut clear_all = false;
                ui.horizontal(|ui| {
                    let at_cap = self.marker_groups.len() >= MARKER_GROUP_CAP;
                    add_group = ui
                        .add_enabled(!at_cap, egui::Button::new("+ Add group"))
                        .clicked();
                    respawn_all = ui.button("Respawn all").clicked();
                    clear_all = ui.button("Clear all").clicked();
                });

                // Per-group button presses, deferred so the mutable group-iter
                // borrow below is released before the handlers mutate self.
                let mut actions: Vec<GroupAction> = Vec::new();
                // Any visible/z/opacity edit re-pushes the affected group's layer.
                let mut layers_changed = false;

                for (index, group) in self.marker_groups.iter_mut().enumerate() {
                    ui.group(|ui| {
                        // --- Header: name + live count + remove ------------
                        ui.horizontal(|ui| {
                            ui.label(format!("{} ({} live)", group.name, group.spawned.len()));
                            if ui.button("✕").clicked() {
                                actions.push(GroupAction::Remove(index));
                            }
                        });

                        // --- Layer row (applies immediately) ---------------
                        ui.horizontal(|ui| {
                            layers_changed |= ui.checkbox(&mut group.visible, "visible").changed();
                            layers_changed |= ui
                                .add(egui::DragValue::new(&mut group.z_index).prefix("z "))
                                .changed();
                            layers_changed |= ui
                                .add(
                                    egui::Slider::new(&mut group.opacity, 0.0..=1.0)
                                        .text("opacity"),
                                )
                                .changed();
                        });

                        // --- Clustering (AC-14/AC-16) — applies immediately ----
                        ui.horizontal(|ui| {
                            layers_changed |=
                                ui.checkbox(&mut group.cluster_enabled, "cluster").changed();
                            let radius_changed = ui
                                .add_enabled(
                                    group.cluster_enabled,
                                    egui::Slider::new(&mut group.cluster_radius_px, 8.0..=160.0)
                                        .text("radius px"),
                                )
                                .changed();
                            layers_changed |= radius_changed && group.cluster_enabled;
                        });

                        // --- Count -----------------------------------------
                        ui.add(egui::Slider::new(&mut group.count, 0..=10_000).text("count"));

                        // --- Distribution ----------------------------------
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut group.distribution,
                                MarkerDistribution::Spread,
                                "Spread",
                            );
                            ui.selectable_value(
                                &mut group.distribution,
                                MarkerDistribution::Clustered,
                                "Clustered",
                            );
                        });

                        // --- Default-point style (AC-7) --------------------
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt(format!("shape_{}_{index}", group.name))
                                .selected_text(format!("{:?}", group.shape))
                                .show_ui(ui, |ui| {
                                    for shape in [
                                        MarkerShape::Circle,
                                        MarkerShape::Square,
                                        MarkerShape::Triangle,
                                        MarkerShape::Pin,
                                    ] {
                                        ui.selectable_value(
                                            &mut group.shape,
                                            shape,
                                            format!("{shape:?}"),
                                        );
                                    }
                                });
                            ui.label("color");
                            ui.color_edit_button_srgb(&mut group.color);
                        });
                        ui.add(
                            egui::Slider::new(&mut group.size_px, MARKER_SIZE_RANGE)
                                .text("size px"),
                        );
                        ui.add(
                            egui::Slider::new(&mut group.stroke_px, MARKER_STROKE_RANGE)
                                .text("stroke px"),
                        );

                        // --- Per-marker zoom range (AC-5: shader zoom gating)
                        if ui
                            .add(
                                egui::Slider::new(&mut group.min_zoom, 0..=MARKER_ZOOM_MAX)
                                    .text("min zoom"),
                            )
                            .changed()
                            && group.min_zoom > group.max_zoom
                        {
                            group.max_zoom = group.min_zoom;
                        }
                        if ui
                            .add(
                                egui::Slider::new(&mut group.max_zoom, 0..=MARKER_ZOOM_MAX)
                                    .text("max zoom"),
                            )
                            .changed()
                            && group.max_zoom < group.min_zoom
                        {
                            group.min_zoom = group.max_zoom;
                        }

                        // --- Lifecycle buttons -----------------------------
                        ui.horizontal(|ui| {
                            if ui.button("Spawn / Respawn").clicked() {
                                actions.push(GroupAction::Respawn(index));
                            }
                            if ui.button(format!("Spam +{}", group.count)).clicked() {
                                actions.push(GroupAction::Spam(index));
                            }
                            if ui.button("Clear").clicked() {
                                actions.push(GroupAction::Clear(index));
                            }
                        });
                    });
                }

                // Apply deferred edits now that the group-iter borrow is gone.
                if layers_changed {
                    self.sync_marker_layers();
                }
                if add_group {
                    self.add_group();
                }
                if respawn_all {
                    self.respawn_all_groups();
                }
                if clear_all {
                    self.clear_all_groups();
                }
                // At most one button fires per frame, so there is never more than
                // one action here — indices stay valid even for Remove.
                for action in actions {
                    match action {
                        GroupAction::Respawn(index) => self.respawn_group(index),
                        GroupAction::Spam(index) => self.spam_group(index),
                        GroupAction::Clear(index) => self.clear_group(index),
                        GroupAction::Remove(index) => self.remove_group(index),
                    }
                }
            });
    }

    // Build a batch of `count` markers for group `group_index` at the CURRENT
    // camera center. Fresh ids are allocated from `next_marker_id` (never reused),
    // each marker is tagged `kind = group.name` and carries the group's
    // default-point style and zoom range. Placement reuses the Spread/Clustered
    // math; jitter is seeded from the marker's global id so a given marker always
    // lands in the same spot regardless of which batch built it.
    fn build_group_batch(&mut self, group_index: usize) -> Vec<Marker> {
        // Copy the config out first: the immutable borrow of `self.marker_groups`
        // must end before the loop mutates `self.next_marker_id`.
        let group = &self.marker_groups[group_index];
        let count = group.count;
        if count == 0 {
            return Vec::new();
        }
        let kind = group.name.clone();
        let distribution = group.distribution;
        let [r, g, b] = group.color;
        let style = DefaultPointStyle {
            shape: group.shape,
            color: RgbaColor([r, g, b, 255]),
            size_px: group.size_px,
            stroke_width_px: group.stroke_px,
            stroke_color: RgbaColor::WHITE,
        };
        // The zoom sliders keep min <= max, but clamp defensively so a bad pair
        // never makes Marker::new reject every marker.
        let min_zoom = group.min_zoom.min(group.max_zoom);
        let max_zoom = group.max_zoom.max(group.min_zoom);
        let center_lat = self.center_lat;
        let center_lon = self.center_lon;

        // Half-extent (deg) sized so a grid roughly fills the viewport at the
        // current zoom; the cluster uses a small fraction of it.
        let viewport_half_deg = (720.0 / 2_f64.powf(self.zoom)).clamp(0.01, 80.0);
        let half_deg = match distribution {
            MarkerDistribution::Spread => viewport_half_deg,
            MarkerDistribution::Clustered => viewport_half_deg * 0.05,
        };

        let cols = (count as f64).sqrt().ceil().max(1.0) as usize;
        let rows = count.div_ceil(cols).max(1);
        let mut markers = Vec::with_capacity(count);
        for index in 0..count {
            // Allocate a fresh global id for this marker; seed jitter from it so
            // placement is deterministic per marker across batches.
            let id = self.next_marker_id;
            self.next_marker_id += 1;
            let (fx, fy) = match distribution {
                MarkerDistribution::Spread => {
                    let col = index % cols;
                    let row = index / cols;
                    let base_x = if cols > 1 {
                        col as f64 / (cols - 1) as f64
                    } else {
                        0.5
                    };
                    let base_y = if rows > 1 {
                        row as f64 / (rows - 1) as f64
                    } else {
                        0.5
                    };
                    // Jitter under half a grid cell so overlaps read as a scatter,
                    // not a rigid lattice.
                    let jx = jitter(id * 2) / (2.0 * cols as f64);
                    let jy = jitter(id * 2 + 1) / (2.0 * rows as f64);
                    (base_x + jx, base_y + jy)
                }
                MarkerDistribution::Clustered => {
                    (0.5 + jitter(id * 2) * 0.5, 0.5 + jitter(id * 2 + 1) * 0.5)
                }
            };
            let lon = (center_lon + (fx * 2.0 - 1.0) * half_deg).clamp(-180.0, 180.0);
            let lat = (center_lat + (fy * 2.0 - 1.0) * half_deg)
                .clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
            let point = match GeoPoint::new(lat, lon) {
                Ok(point) => point,
                Err(error) => {
                    log::warn!("skipping marker {id}: {error}");
                    continue;
                }
            };
            let options = MarkerOptions {
                kind: kind.clone(),
                icon: MarkerIcon::Default(style),
                min_zoom,
                max_zoom,
                ..MarkerOptions::default()
            };
            match Marker::new(id, point, options) {
                Ok(marker) => markers.push(marker),
                Err(error) => log::warn!("skipping marker {id}: {error}"),
            }
        }
        markers
    }

    // Clear the store and re-upsert every group's live markers. Required for any
    // operation that removes or shrinks the set: `upsert_markers` only
    // inserts/replaces and can never shrink, so stale ids would linger unless we
    // clear first (the same reason the old single-group respawn cleared first).
    fn rebuild_all_markers(&self) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        renderer.clear_markers();
        // Groups + user pins go through the SAME store, so both must be re-upserted
        // here — otherwise a rebuild (zoom/cluster change, group respawn) would erase
        // the pins. This is the anti-clobber fix for long-press-dropped pins.
        let all: Vec<Marker> = self
            .marker_groups
            .iter()
            .flat_map(|group| group.spawned.iter().cloned())
            .chain(self.user_pins.iter().cloned())
            .collect();
        renderer.upsert_markers(all);
    }

    // Push every group's marker layer plus the user-pins layer to the renderer.
    // `set_marker_layer` is add-or-replace (matched by LayerId), so re-sending is
    // idempotent.
    fn sync_marker_layers(&self) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        for group in &self.marker_groups {
            if let Some(layer) = group.to_layer() {
                renderer.set_marker_layer(layer);
            }
        }
        if let Some(layer) = Self::pins_layer() {
            renderer.set_marker_layer(layer);
        }
    }

    // The dedicated user-pins layer: `ByKind(["pin"])` so it renders exactly the
    // long-press pins, no clustering (pins stay individual), z above the groups. Pins
    // carry their own distinct point style on each Marker (built in `drop_pin`).
    fn pins_layer() -> Option<MarkerLayer> {
        let layer_id = match LayerId::new(PIN_LAYER_ID) {
            Ok(id) => id,
            Err(error) => {
                log::warn!("invalid pins layer id: {error}");
                return None;
            }
        };
        let mut layer = MarkerLayer::new(layer_id, PIN_LAYER_Z);
        layer.filter = MarkerFilter::ByKind(BTreeSet::from([PIN_KIND.to_owned()]));
        // No `layer.cluster` set → pins are never clustered.
        Some(layer)
    }

    // Spawn / respawn one group: a fresh batch at the current camera replaces its
    // live set. Respawn may shrink, so the store must be rebuilt (clear + upsert).
    fn respawn_group(&mut self, group_index: usize) {
        let batch = self.build_group_batch(group_index);
        log::info!(
            "respawning group {:?}: {} marker(s) ({:?})",
            self.marker_groups[group_index].name,
            batch.len(),
            self.marker_groups[group_index].distribution
        );
        self.marker_groups[group_index].spawned = batch;
        self.sync_marker_layers();
        self.rebuild_all_markers();
    }

    // Spam: append another batch of `count` markers at the current camera with
    // fresh ids. Pure add (no clear), so repeated clicks accumulate cheaply.
    fn spam_group(&mut self, group_index: usize) {
        let batch = self.build_group_batch(group_index);
        if batch.is_empty() {
            return;
        }
        log::info!(
            "spamming group {:?}: +{} marker(s)",
            self.marker_groups[group_index].name,
            batch.len()
        );
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.upsert_markers(batch.clone());
        }
        self.marker_groups[group_index].spawned.extend(batch);
    }

    // Clear one group's markers but keep its row and layer so it can be respawned.
    fn clear_group(&mut self, group_index: usize) {
        self.marker_groups[group_index].spawned.clear();
        self.rebuild_all_markers();
    }

    // Remove a group entirely. Its layer lingers in the renderer (the facade has
    // no remove-layer), but it now matches no markers so it renders nothing —
    // acceptable for this debug tool.
    fn remove_group(&mut self, group_index: usize) {
        self.marker_groups.remove(group_index);
        self.rebuild_all_markers();
    }

    // Rebuild every group's batch at the current camera and re-sync layers.
    fn respawn_all_groups(&mut self) {
        for index in 0..self.marker_groups.len() {
            let batch = self.build_group_batch(index);
            self.marker_groups[index].spawned = batch;
        }
        log::info!("respawning all {} group(s)", self.marker_groups.len());
        self.sync_marker_layers();
        self.rebuild_all_markers();
    }

    // Clear every group's markers (keeps the group rows and their layers). User pins
    // are NOT a group, so they survive — rebuild from the (now empty) groups + pins.
    fn clear_all_groups(&mut self) {
        for group in &mut self.marker_groups {
            group.spawned.clear();
        }
        self.rebuild_all_markers();
    }

    // Add a new group with an auto name from `next_group_ordinal` and register
    // its (empty) layer so it is immediately controllable.
    fn add_group(&mut self) {
        let ordinal = self.next_group_ordinal;
        self.next_group_ordinal += 1;
        self.marker_groups.push(MarkerGroupConfig::new(ordinal));
        self.sync_marker_layers();
    }

    fn navigation_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Navigation")
            .default_open(true)
            .show(ui, |ui| {
                ui.label(format!("format: {:?}", self.format));
                ui.label(format!(
                    "center: {:.4}, {:.4}",
                    self.center_lat, self.center_lon
                ));
                ui.label(format!("Bearing: {:.0}°", self.bearing));
                ui.label(format!(
                    "last tap: {}",
                    self.last_hit.as_deref().unwrap_or("—")
                ));
                ui.label(format!(
                    "long-press: {}",
                    self.last_long_press.as_deref().unwrap_or("—")
                ));
                ui.checkbox(&mut self.camera_anim_enabled, "Animate camera");

                ui.label("Rotation");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("⟲ -15°").clicked() {
                        // Manual camera edit cancels any in-flight animation (else the
                        // next frame's advance_camera_animation clobbers this).
                        self.camera_anim = None;
                        self.bearing = (self.bearing - ROTATE_BUTTON_STEP_DEG).rem_euclid(360.0);
                        self.send_camera();
                    }
                    if ui.button("⟳ +15°").clicked() {
                        self.camera_anim = None;
                        self.bearing = (self.bearing + ROTATE_BUTTON_STEP_DEG).rem_euclid(360.0);
                        self.send_camera();
                    }
                    if ui.button("North ⭯").clicked() {
                        self.camera_anim = None;
                        self.bearing = 0.0;
                        self.send_camera();
                    }
                });
                if ui
                    .add(egui::Slider::new(&mut self.bearing, 0.0..=360.0).text("bearing"))
                    .changed()
                {
                    self.camera_anim = None;
                    self.send_camera();
                }

                if ui
                    .add(egui::Slider::new(&mut self.zoom, MIN_ZOOM..=MAX_ZOOM).text("zoom"))
                    .changed()
                {
                    self.camera_anim = None;
                    self.send_camera();
                }

                ui.label("Zoom presets");
                ui.horizontal_wrapped(|ui| {
                    for &z in ZOOM_PRESETS {
                        if ui.button(format!("z{}", z as i32)).clicked() {
                            self.camera_anim = None;
                            self.zoom = z.clamp(MIN_ZOOM, MAX_ZOOM);
                        }
                    }
                });

                ui.label("Teleport");
                ui.horizontal_wrapped(|ui| {
                    for &(name, lat, lon) in TELEPORTS {
                        if ui.button(name).clicked() {
                            // Fly to the preset (center only; keep current zoom/bearing)
                            // when animation is on, else jump instantly.
                            let to = MapCamera {
                                center_lat: lat,
                                center_lon: lon,
                                ..self.current_camera()
                            };
                            self.fly_or_jump_to(to);
                        }
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    if ui.button("Reset view").clicked() {
                        let to = MapCamera {
                            center_lat: 0.0,
                            center_lon: 0.0,
                            zoom: DEFAULT_ZOOM,
                            ..self.current_camera()
                        };
                        self.fly_or_jump_to(to);
                    }
                });
            });
    }

    fn simulation_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Simulation")
            .default_open(false)
            .show(ui, |ui| {
                if ui
                    .checkbox(&mut self.prefetch_enabled, "Prefetch")
                    .changed()
                    && let Some(renderer) = self.renderer.as_ref()
                {
                    renderer.set_prefetch_enabled(self.prefetch_enabled);
                }
                ui.checkbox(&mut self.auto_pan, "Auto-pan");

                ui.label("Network latency (ms)");
                if ui
                    .add(egui::Slider::new(&mut self.latency_ms, 0..=2000))
                    .changed()
                    && let Some(renderer) = self.renderer.as_ref()
                {
                    renderer.set_simulated_latency_ms(self.latency_ms);
                }
            });
    }

    fn cache_section(&mut self, ui: &mut egui::Ui, stats: &TelemetrySnapshot) {
        egui::CollapsingHeader::new("Cache")
            .default_open(true)
            .show(ui, |ui| {
                let ram_frac =
                    (stats.ram_cache_bytes as f32 / RAM_CACHE_BUDGET_BYTES as f32).clamp(0.0, 1.0);
                ui.add(egui::ProgressBar::new(ram_frac).text(format!(
                    "{:.1} / {} MB ({} tiles)",
                    bytes_to_mb(stats.ram_cache_bytes),
                    RAM_CACHE_BUDGET_BYTES / (1024 * 1024),
                    stats.ram_cache_entries
                )));

                let gpu_frac =
                    (stats.gpu_cache_bytes as f32 / GPU_CACHE_BUDGET_BYTES as f32).clamp(0.0, 1.0);
                ui.add(egui::ProgressBar::new(gpu_frac).text(format!(
                    "{:.1} / {} MB ({} tiles)",
                    bytes_to_mb(stats.gpu_cache_bytes),
                    GPU_CACHE_BUDGET_BYTES / (1024 * 1024),
                    stats.gpu_cache_entries
                )));

                ui.label(format!(
                    "tiles: {} visible / {} drawn / {} missing",
                    stats.visible_tiles, stats.drawn_tiles, stats.missing_tiles
                ));

                if ui.button("Clear cache").clicked()
                    && let Some(renderer) = self.renderer.as_ref()
                {
                    renderer.clear_cache();
                }
            });
    }
}

fn bytes_to_mb(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

// Push a sample into a fixed-capacity ring buffer (drop the oldest when full).
fn push_capped(buffer: &mut VecDeque<f32>, value: f32) {
    if buffer.len() == HISTORY_CAP {
        buffer.pop_front();
    }
    buffer.push_back(value);
}

// One row of the pipeline event log: `z/x/y  STAGE  +Nms`, monospace, with the
// stage token colored (Loaded=green, Failed=red, Cancelled/Queued=gray,
// Fetching/Decoding=theme default).
fn pipeline_event_row(ui: &mut egui::Ui, event: &TileEvent) {
    let (label, color) = match event.stage {
        TilePipelineStage::Queued => ("QUEUED", Some(egui::Color32::GRAY)),
        TilePipelineStage::Fetching => ("FETCHING", None),
        TilePipelineStage::Decoding => ("DECODING", None),
        TilePipelineStage::Loaded => ("LOADED", Some(egui::Color32::from_rgb(0x4c, 0xaf, 0x50))),
        TilePipelineStage::Cancelled => ("CANCELLED", Some(egui::Color32::GRAY)),
        TilePipelineStage::Failed => ("FAILED", Some(egui::Color32::from_rgb(0xf4, 0x43, 0x36))),
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.monospace(format!("{}/{}/{}", event.id.z, event.id.x, event.id.y));
        let mut stage = egui::RichText::new(label).monospace();
        if let Some(color) = color {
            stage = stage.color(color);
        }
        ui.label(stage);
        ui.monospace(format!("+{}ms", event.latency_ms));
    });
}

// FPS color band: green healthy (>=50), yellow marginal (25..50), red (<25).
fn fps_color(fps: f32) -> egui::Color32 {
    if fps >= 50.0 {
        egui::Color32::from_rgb(0x4c, 0xaf, 0x50)
    } else if fps >= 25.0 {
        egui::Color32::from_rgb(0xff, 0xc1, 0x07)
    } else {
        egui::Color32::from_rgb(0xf4, 0x43, 0x36)
    }
}

// Cheap manual sparkline: allocate a strip, draw the samples as a polyline of
// line segments. Y autoscales to the buffer max, floored at `min_scale` so a
// steady healthy signal doesn't fill the whole height. No plotting crate.
fn draw_sparkline(
    ui: &mut egui::Ui,
    samples: &VecDeque<f32>,
    min_scale: f32,
    color: egui::Color32,
) {
    let (response, painter) =
        ui.allocate_painter(egui::vec2(ui.available_width(), 32.0), egui::Sense::HOVER);
    let rect = response.rect;
    // Faint backdrop so the strip reads as a chart area against the panel.
    painter.rect_filled(
        rect,
        egui::CornerRadius::ZERO,
        egui::Color32::from_black_alpha(48),
    );

    if samples.len() < 2 {
        return;
    }

    let max = samples.iter().copied().fold(min_scale, f32::max);
    let count = samples.len();
    let step_x = rect.width() / (count as f32 - 1.0);
    let point_at = |index: usize, value: f32| {
        let x = rect.left() + step_x * index as f32;
        let norm = (value / max).clamp(0.0, 1.0);
        let y = rect.bottom() - norm * rect.height();
        egui::pos2(x, y)
    };

    let stroke = egui::Stroke::new(1.0, color);
    for index in 1..count {
        painter.line_segment(
            [
                point_at(index - 1, samples[index - 1]),
                point_at(index, samples[index]),
            ],
            stroke,
        );
    }
}

// --- Approximate screen-delta -> geo mapping (Web Mercator) ---------------
// One screen pixel maps to one world pixel at the current zoom (the renderer
// uses the same 1:1 world/screen scale at integer zoom). Longitude is linear;
// latitude is unprojected through the Mercator y transform. This is an
// approximation good enough for interactive panning, not a precise inverse of
// the renderer's sub-tile fractional-zoom scaling.
fn world_size_px(zoom: f64) -> f64 {
    TILE_SIZE_PX * 2_f64.powf(zoom)
}

// --- Marker demo helpers -------------------------------------------------
// Placement, spawning, and layer wiring live on `DesktopMap` (they read the HUD
// control state); these free helpers are the stateless bits.

// Parse MARKER_COUNT; `None` (unset / invalid / 0) means the demo starts off.
// Used only to seed the initial marker count — the HUD slider takes over after.
fn marker_demo_count() -> Option<usize> {
    std::env::var("MARKER_COUNT")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
}

// Deterministic pseudo-random jitter in [-1.0, 1.0) from a seed — a SplitMix64
// finalizer, so the demo needs no rng dependency and a given index always lands
// in the same spot for a given config.
fn jitter(seed: u64) -> f64 {
    let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Top 32 bits -> [0, 1) -> [-1, 1).
    ((z >> 32) as f64 / (u32::MAX as f64 + 1.0)) * 2.0 - 1.0
}

fn lat_to_world_y(lat: f64, zoom: f64) -> f64 {
    let lat = lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
    let lat_rad = lat.to_radians();
    let y_norm = (1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0;
    y_norm * world_size_px(zoom)
}

fn world_y_to_lat(world_y: f64, zoom: f64) -> f64 {
    let y_norm = world_y / world_size_px(zoom);
    let n = std::f64::consts::PI * (1.0 - 2.0 * y_norm);
    n.sinh().atan().to_degrees()
}

/// Converts an on-screen (displayed-space) drag delta back into the north-up
/// world delta the lon/lat math expects. This MUST be the inverse of the GPU
/// display rotation (`ViewRotation` in osm-tile-engine): the display applies
/// `R(β)`, so undoing it is `R(β)⁻¹ = R(−β)`, which expands to the formula
/// below. The two are coupled — if the display rotation sign is ever flipped,
/// this must flip too.
fn pan_world_delta(dx: f64, dy: f64, bearing_rad: f64) -> (f64, f64) {
    let (sin, cos) = bearing_rad.sin_cos();
    (dx * cos - dy * sin, dx * sin + dy * cos)
}

impl ApplicationHandler for DesktopMap {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // Desktop resumes once; guard against re-entry recreating everything.
        if self.renderer.is_some() {
            return;
        }

        let attributes = Window::default_attributes()
            .with_title("osm-tile-engine — desktop")
            .with_inner_size(LogicalSize::new(1024.0, 768.0));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                log::error!("failed to create window: {error}");
                event_loop.exit();
                return;
            }
        };

        let size = window.inner_size();
        let density = window.scale_factor();

        // Format + URL come from the environment so the same harness drives both
        // paths: TILE_FORMAT=vector selects the MVT path; TILE_URL overrides the
        // per-format default template.
        let format = match std::env::var("TILE_FORMAT").as_deref() {
            Ok("vector") => TileFormat::Vector,
            _ => TileFormat::Raster,
        };
        let default_url = match format {
            TileFormat::Vector => VECTOR_TILE_URL_TEMPLATE,
            TileFormat::Raster => TILE_URL_TEMPLATE,
        };
        let tile_url = std::env::var("TILE_URL").unwrap_or_else(|_| default_url.to_owned());
        log::info!("tile source format={format:?} url={tile_url}");

        // The constructor already adds the default "base" tile layer from this
        // URL template, so no explicit add_tile_layer is needed.
        let cache_dir = std::env::temp_dir().join("osm-tile-engine-desktop-cache");
        let renderer = match AndroidMapRenderer::new(
            tile_url,
            cache_dir.to_string_lossy().into_owned(),
            format,
            // Desktop harness keeps the historical uncapped default (engine ceiling).
            osm_core::MAX_ZOOM,
        ) {
            Ok(renderer) => renderer,
            Err(error) => {
                log::error!("failed to create renderer: {error}");
                event_loop.exit();
                return;
            }
        };

        // Drive sequence mirrors jni_bridge: surface -> resize -> camera.
        renderer.surface_created(Box::new(window.clone()));
        renderer.resize(size.width, size.height, density);
        // Inset the visible region by the HUD panel's physical width so the map
        // centers/rotates in the area left of the panel, not the surface center.
        renderer.set_content_insets(0.0, 0.0, HUD_PANEL_WIDTH_LOGICAL * density, 0.0);

        // egui main-thread setup + overlay wiring. The overlay carries only the
        // channel receiver (Send); its wgpu Renderer is built later on the worker.
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(density as f32),
            None,
            None,
        );
        let (paint_tx, paint_rx) = mpsc::channel::<EguiPaint>();
        renderer.set_overlay(Box::new(EguiOverlay::new(paint_rx)));

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.format = format;
        self.egui_ctx = Some(egui_ctx);
        self.egui_state = Some(egui_state);
        self.egui_paint_tx = Some(paint_tx);
        self.send_camera();

        // Seed each group's layer so the "Markers" HUD section controls a live
        // layer stack from the start, then spawn the initial group if `MARKER_COUNT`
        // requested one. Everything goes through the public marker facade — the
        // same path a consumer would use. Interactive control is in the HUD.
        self.sync_marker_layers();
        if self
            .marker_groups
            .first()
            .is_some_and(|group| group.count > 0)
        {
            self.respawn_group(0);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        // Let egui inspect the event first. When it consumes the event (a click
        // on the HUD, a slider drag, etc.) we must NOT also treat it as a map
        // pan/zoom, so map input handling below is gated on `!consumed`.
        let consumed = match (self.egui_state.as_mut(), self.window.as_ref()) {
            (Some(state), Some(window)) => state.on_window_event(window, &event).consumed,
            _ => false,
        };

        match event {
            WindowEvent::CloseRequested => {
                log::info!("close requested; exiting");
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                let density = self
                    .window
                    .as_ref()
                    .map(|window| window.scale_factor())
                    .unwrap_or(1.0);
                if let Some(renderer) = self.renderer.as_ref() {
                    renderer.resize(size.width, size.height, density);
                    // Insets are physical px, so they scale with density; re-send
                    // after each resize (the worker rebuilds the viewport with the
                    // stored insets, but the panel's physical width changes here).
                    renderer.set_content_insets(0.0, 0.0, HUD_PANEL_WIDTH_LOGICAL * density, 0.0);
                }
            }
            WindowEvent::RedrawRequested => {
                // Produce one egui frame and drive the worker to composite it.
                self.run_egui_frame();
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging && !consumed {
                    // Manual drag-pan / shift-rotate cancels any running camera
                    // animation so the user regains control without fighting the tween.
                    self.camera_anim = None;
                    let dx = position.x - self.cursor.x;
                    let dy = position.y - self.cursor.y;
                    let rotate = self.modifiers.shift_key() || self.modifiers.control_key();
                    if rotate {
                        // Shift/Ctrl + drag rotates the map about its center; drag
                        // right increases the bearing.
                        self.bearing =
                            (self.bearing + dx * ROTATE_SENSITIVITY_DEG).rem_euclid(360.0);
                        self.send_camera();
                    } else {
                        // Pan. The view is rotated by `bearing`, so a screen-space
                        // drag must be rotated back into north-up world space before
                        // converting to lon/lat, otherwise dragging feels off-axis
                        // while rotated.
                        let (world_dx, world_dy) =
                            pan_world_delta(dx, dy, self.bearing.to_radians());
                        let world = world_size_px(self.zoom);
                        // Drag right -> reveal area to the west -> center moves west.
                        self.center_lon -= world_dx / world * 360.0;
                        if self.center_lon > 180.0 {
                            self.center_lon -= 360.0;
                        } else if self.center_lon < -180.0 {
                            self.center_lon += 360.0;
                        }
                        // Drag down -> reveal area to the north -> center moves north.
                        let world_y = lat_to_world_y(self.center_lat, self.zoom) - world_dy;
                        self.center_lat = world_y_to_lat(world_y, self.zoom)
                            .clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
                        self.send_camera();
                    }
                }
                // Tap-vs-drag: once the pointer leaves the press point by more than the
                // threshold, the gesture is a drag and a release will not tap.
                if let Some(origin) = self.press_origin {
                    let dx = position.x - origin.x;
                    let dy = position.y - origin.y;
                    if dx * dx + dy * dy > TAP_MAX_MOVE_PX * TAP_MAX_MOVE_PX {
                        self.moved_since_press = true;
                    }
                }
                self.cursor = position;
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::KeyN),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } if !consumed => {
                // Reset rotation to north. Manual edit → cancel any running animation.
                self.camera_anim = None;
                self.bearing = 0.0;
                self.send_camera();
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    match state {
                        ElementState::Pressed => {
                            // Only start a drag / tap / long-press when egui didn't take
                            // the press (else a click on the HUD would also grab the map).
                            self.dragging = !consumed;
                            self.press_origin = (!consumed).then_some(self.cursor);
                            self.press_time = (!consumed).then(Instant::now);
                            self.moved_since_press = false;
                            self.long_press_fired = false;
                        }
                        ElementState::Released => {
                            // A press that started on the map and never moved past the
                            // threshold is a tap → hit-test. A drag (moved), a press egui
                            // took (press_origin is None), or one that already fired a
                            // long-press is NOT a tap.
                            if self.press_origin.is_some()
                                && !self.moved_since_press
                                && !self.long_press_fired
                            {
                                self.handle_tap();
                            }
                            self.press_origin = None;
                            self.press_time = None;
                            self.dragging = false;
                        }
                    }
                }
            }
            // Gated on `!consumed` so scrolling over the HUD doesn't also zoom.
            WindowEvent::MouseWheel { delta, .. } if !consumed => {
                // Manual wheel-zoom cancels any running camera animation.
                self.camera_anim = None;
                // One wheel notch ~= one quarter zoom level; approximate.
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(pos) => pos.y / 120.0,
                };
                let new_zoom = (self.zoom + steps * 0.25).clamp(MIN_ZOOM, MAX_ZOOM);
                // Anchor the zoom at the cursor so the geo point under the pointer
                // stays put; fall back to center-anchored zoom when the cursor is
                // off-surface or the pin math fails.
                match self.zoomed_camera_about_cursor(new_zoom) {
                    Some(camera) => {
                        self.center_lat = camera.center_lat;
                        self.center_lon = camera.center_lon;
                        self.zoom = camera.zoom;
                    }
                    None => self.zoom = new_zoom,
                }
                self.send_camera();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // Request a redraw and wake again after the HUD frame interval. A bounded
        // WaitUntil (not Poll) drives a ~60 fps HUD without busy-spinning a core.
        // Don't request redraws while minimized (nothing is drawn and paints would
        // pile up); keep re-arming the bounded wait so we notice restore.
        if let Some(window) = self.window.as_ref()
            && window.is_minimized() != Some(true)
        {
            window.request_redraw();
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + HUD_FRAME_INTERVAL));
    }
}

fn main() {
    // Route the renderer's `log` output (and ours) to the terminal.
    env_logger::init();

    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            log::error!("failed to create event loop: {error}");
            return;
        }
    };
    // Redraw-driven: about_to_wait requests a redraw and re-arms a bounded wait
    // each cycle, so the egui HUD animates at ~60 fps.
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = DesktopMap::new();
    if let Err(error) = event_loop.run_app(&mut app) {
        log::error!("event loop terminated with error: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pan_world_delta_is_identity_at_bearing_zero() {
        let (world_dx, world_dy) = pan_world_delta(7.0, -3.0, 0.0);
        assert_eq!(world_dx, 7.0);
        assert_eq!(world_dy, -3.0);
    }

    #[test]
    fn pan_world_delta_inverts_display_rotation_at_ninety_degrees() {
        // At bearing 90° the display rotates north-up world by R(π/2); undoing it
        // must map an on-screen drag of (10, 0) back to (0, 10) in world space.
        let (world_dx, world_dy) = pan_world_delta(10.0, 0.0, std::f64::consts::FRAC_PI_2);
        assert!((world_dx - 0.0).abs() < 1e-9, "world_dx = {world_dx}");
        assert!((world_dy - 10.0).abs() < 1e-9, "world_dy = {world_dy}");
    }
}
