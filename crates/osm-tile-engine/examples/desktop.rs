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
//! thread and owns the `wgpu`-side `egui_wgpu::Renderer`).
//!
//! Run with:
//!   cargo run -p osm-tile-engine --example desktop --features desktop

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use egui_wgpu::wgpu;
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
// the worker via `set_overlay`); the `egui_wgpu::Renderer` is built lazily on
// the first `paint` call, on the worker thread, where the `wgpu::Device` lives.
struct EguiOverlay {
    rx: Receiver<EguiPaint>,
    renderer: Option<egui_wgpu::Renderer>,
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
        // Lazy construction on the worker thread: msaa_samples=1 (the map surface
        // is single-sampled) and no depth (egui needs none) match the LoadOp::Load
        // pass below. The color target uses the non-sRGB (stripped) format because
        // the engine composites the overlay into a non-sRGB view of the swapchain
        // to avoid double gamma correction; `remove_srgb_suffix` is a no-op on an
        // already-non-sRGB format, so this is correct for both surface kinds.
        let renderer = self.renderer.get_or_insert_with(|| {
            egui_wgpu::Renderer::new(
                device,
                config.format.remove_srgb_suffix(),
                egui_wgpu::RendererOptions {
                    msaa_samples: 1,
                    dithering: false,
                    ..Default::default()
                },
            )
        });

        // Drain ALL pending paints, applying every texture-delta `set` in order so
        // no delta is lost (dropping one would corrupt egui's texture atlas), and
        // retaining the newest primitives to actually draw. `free`s are collected
        // and applied AFTER rendering (egui's own ordering) so a freed texture is
        // never referenced mid-pipeline.
        let mut frees: Vec<egui::TextureId> = Vec::new();
        while let Ok(paint) = self.rx.try_recv() {
            for (id, delta) in &paint.textures_delta.set {
                renderer.update_texture(device, queue, *id, delta);
            }
            frees.extend(paint.textures_delta.free.iter().copied());
            self.primitives = paint.primitives;
            self.pixels_per_point = paint.pixels_per_point;
        }

        if self.primitives.is_empty() {
            for id in &frees {
                renderer.free_texture(id);
            }
            return;
        }

        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [config.width, config.height],
            pixels_per_point: self.pixels_per_point,
        };

        // update_buffers may return staging command buffers holding the vertex/
        // index/uniform uploads; they must run before the render pass reads them.
        // Submitting them here (during paint) puts them ahead of the engine's own
        // `queue.submit(encoder)` that follows this call, preserving GPU order.
        let cmd_bufs = renderer.update_buffers(device, queue, encoder, &self.primitives, &screen);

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

        if !cmd_bufs.is_empty() {
            queue.submit(cmd_bufs);
        }
        for id in &frees {
            renderer.free_texture(id);
        }
    }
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
        }
    }

    // Push the current camera state to the renderer (pitch fixed at 0;
    // set_camera coalesces on the worker so per-move sends are cheap).
    fn send_camera(&self) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        renderer.set_camera(MapCamera {
            center_lat: self.center_lat,
            center_lon: self.center_lon,
            zoom: self.zoom,
            bearing: self.bearing,
            pitch: 0.0,
        });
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
                    ui.label(format!("plan: {} / cap: {}", stats.plan_size, stats.plan_cap));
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
                ui.label(format!("recent events ({})", stats.recent_tile_events.len()));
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

                ui.label("Rotation");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("⟲ -15°").clicked() {
                        self.bearing =
                            (self.bearing - ROTATE_BUTTON_STEP_DEG).rem_euclid(360.0);
                        self.send_camera();
                    }
                    if ui.button("⟳ +15°").clicked() {
                        self.bearing =
                            (self.bearing + ROTATE_BUTTON_STEP_DEG).rem_euclid(360.0);
                        self.send_camera();
                    }
                    if ui.button("North ⭯").clicked() {
                        self.bearing = 0.0;
                        self.send_camera();
                    }
                });
                if ui
                    .add(egui::Slider::new(&mut self.bearing, 0.0..=360.0).text("bearing"))
                    .changed()
                {
                    self.send_camera();
                }

                if ui
                    .add(egui::Slider::new(&mut self.zoom, MIN_ZOOM..=MAX_ZOOM).text("zoom"))
                    .changed()
                {
                    self.send_camera();
                }

                ui.label("Zoom presets");
                ui.horizontal_wrapped(|ui| {
                    for &z in ZOOM_PRESETS {
                        if ui.button(format!("z{}", z as i32)).clicked() {
                            self.zoom = z.clamp(MIN_ZOOM, MAX_ZOOM);
                        }
                    }
                });

                ui.label("Teleport");
                ui.horizontal_wrapped(|ui| {
                    for &(name, lat, lon) in TELEPORTS {
                        if ui.button(name).clicked() {
                            self.center_lat = lat;
                            self.center_lon = lon;
                        }
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    if ui.button("Reset view").clicked() {
                        self.center_lat = 0.0;
                        self.center_lon = 0.0;
                        self.zoom = DEFAULT_ZOOM;
                        self.send_camera();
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
fn draw_sparkline(ui: &mut egui::Ui, samples: &VecDeque<f32>, min_scale: f32, color: egui::Color32) {
    let (response, painter) =
        ui.allocate_painter(egui::vec2(ui.available_width(), 32.0), egui::Sense::HOVER);
    let rect = response.rect;
    // Faint backdrop so the strip reads as a chart area against the panel.
    painter.rect_filled(rect, egui::CornerRadius::ZERO, egui::Color32::from_black_alpha(48));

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
            [point_at(index - 1, samples[index - 1]), point_at(index, samples[index])],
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
                    renderer.set_content_insets(
                        0.0,
                        0.0,
                        HUD_PANEL_WIDTH_LOGICAL * density,
                        0.0,
                    );
                }
            }
            WindowEvent::RedrawRequested => {
                // Produce one egui frame and drive the worker to composite it.
                self.run_egui_frame();
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging && !consumed {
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
                // Reset rotation to north.
                self.bearing = 0.0;
                self.send_camera();
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    // Only start a drag when egui didn't take the press (else a
                    // click on the HUD would also grab the map).
                    self.dragging = state == ElementState::Pressed && !consumed;
                }
            }
            // Gated on `!consumed` so scrolling over the HUD doesn't also zoom.
            WindowEvent::MouseWheel { delta, .. } if !consumed => {
                // One wheel notch ~= one quarter zoom level; approximate.
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(pos) => pos.y / 120.0,
                };
                self.zoom = (self.zoom + steps * 0.25).clamp(MIN_ZOOM, MAX_ZOOM);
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
