//! The egui debug HUD: the per-frame main-thread egui pass and the panel
//! sections (performance, pipeline, markers, navigation, simulation, cache).

use std::collections::VecDeque;

use osm_tile_engine::MapCamera;
use osm_tile_engine::android_renderer::{TelemetrySnapshot, TileEvent, TilePipelineStage};
use osm_renderer::MarkerShape;

use crate::app::DesktopMap;
use crate::config::{
    AUTO_PAN_STEP_DEG, DEFAULT_ZOOM, GPU_CACHE_BUDGET_BYTES, HISTORY_CAP, HUD_PANEL_WIDTH_LOGICAL,
    MAX_ZOOM, MIN_ZOOM, RAM_CACHE_BUDGET_BYTES, ROTATE_BUTTON_STEP_DEG, TELEPORTS, ZOOM_PRESETS,
};
use crate::markers::{
    GroupAction, MARKER_GROUP_CAP, MARKER_SIZE_RANGE, MARKER_STROKE_RANGE, MARKER_ZOOM_MAX,
    MarkerDistribution,
};
use crate::overlay::EguiPaint;

impl DesktopMap {
    // Run one egui frame on the main thread: collect input, build the UI (which
    // calls the facade directly for control actions), tessellate, and ship the
    // paint to the overlay. Then nudge the worker to render (it only renders on
    // demand) so the HUD refreshes with live telemetry even when idle.
    pub(crate) fn run_egui_frame(&mut self) {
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
