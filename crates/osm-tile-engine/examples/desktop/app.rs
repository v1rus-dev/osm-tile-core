//! The `DesktopMap` application state and its winit `ApplicationHandler`:
//! window creation, tile-source selection, renderer/egui wiring, and the
//! window-event (pan / rotate / zoom / tap) input handling.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

use osm_renderer::{CameraAnimation, Marker};
use osm_tile_engine::android_renderer::{AndroidMapRenderer, TileFormat};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::camera::{lat_to_world_y, pan_world_delta, world_size_px, world_y_to_lat};
use crate::config::{
    HISTORY_CAP, HUD_FRAME_INTERVAL, HUD_PANEL_WIDTH_LOGICAL, MAX_MERCATOR_LAT, MAX_ZOOM, MIN_ZOOM,
    ROTATE_SENSITIVITY_DEG, TAP_MAX_MOVE_PX, TILE_URL_TEMPLATE, VECTOR_TILE_URL_TEMPLATE,
};
use crate::markers::{MarkerGroupConfig, marker_demo_count};
use crate::overlay::{EguiOverlay, EguiPaint};

pub(crate) struct DesktopMap {
    // Kept alive for the surface lifetime; the renderer also holds a clone.
    pub(crate) window: Option<Arc<Window>>,
    pub(crate) renderer: Option<AndroidMapRenderer>,
    // Camera state, mirrored here so pan/zoom can mutate then re-send it.
    pub(crate) center_lat: f64,
    pub(crate) center_lon: f64,
    pub(crate) zoom: f64,
    // Map rotation away from north, in degrees, normalized to [0, 360).
    pub(crate) bearing: f64,
    // Pointer state for drag-to-pan (physical pixels).
    pub(crate) cursor: PhysicalPosition<f64>,
    dragging: bool,
    // Tap-vs-drag detection: where the current left press started (None when no press
    // is active or egui took it), and whether the pointer has since moved past
    // `TAP_MAX_MOVE_PX`. A press+release with no move past the threshold is a tap.
    pub(crate) press_origin: Option<PhysicalPosition<f64>>,
    pub(crate) moved_since_press: bool,
    // Long-press tracking (shares press_origin/moved_since_press with the tap machine):
    // when the left press started, and whether the long-press already fired this press.
    pub(crate) press_time: Option<Instant>,
    pub(crate) long_press_fired: bool,
    // Last tap hit-test outcome, shown in the HUD ("marker <id>" / "cluster (<n>)").
    pub(crate) last_hit: Option<String>,
    // Last long-press result (map coordinate + what's under it), shown in the HUD.
    pub(crate) last_long_press: Option<String>,
    // Camera-animation driver: when true, cluster taps animate a dissolve-zoom and
    // teleport/reset presets fly-to instead of jumping instantly.
    pub(crate) camera_anim_enabled: bool,
    // Active camera animation: (animation, start instant, duration). Sampled each
    // frame; cleared at completion or on manual input (drag/rotate/wheel).
    pub(crate) camera_anim: Option<(CameraAnimation, Instant, Duration)>,
    // Latest keyboard modifier state; Shift/Ctrl + drag rotates instead of pans.
    modifiers: ModifiersState,
    // Tile source format, shown in the HUD.
    pub(crate) format: TileFormat,
    // egui main-thread state.
    pub(crate) egui_ctx: Option<egui::Context>,
    pub(crate) egui_state: Option<egui_winit::State>,
    pub(crate) egui_paint_tx: Option<Sender<EguiPaint>>,
    // Debug-control UI state.
    pub(crate) prefetch_enabled: bool,
    pub(crate) latency_ms: u64,
    pub(crate) auto_pan: bool,
    // Rolling telemetry history for the HUD sparklines (one sample per HUD frame).
    pub(crate) fps_history: VecDeque<f32>,
    pub(crate) frame_ms_history: VecDeque<f32>,
    // --- Marker-control UI state (the "Markers" HUD section) ---------------
    // Independent named marker groups; each owns its spawn config, render layer,
    // and live marker set.
    pub(crate) marker_groups: Vec<MarkerGroupConfig>,
    // Monotonic global marker-id allocator; every built marker consumes one and
    // ids are never reused.
    pub(crate) next_marker_id: u64,
    // Monotonic ordinal for auto-naming new groups ("group-N").
    pub(crate) next_group_ordinal: usize,
    // User-dropped pins (long-press on empty map), separate from the group sets.
    // Included in `rebuild_all_markers` so a rebuild (zoom/cluster change, group
    // respawn) preserves them; keyed lookups scan this small collection.
    pub(crate) user_pins: Vec<Marker>,
}

impl DesktopMap {
    pub(crate) fn new() -> Self {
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
