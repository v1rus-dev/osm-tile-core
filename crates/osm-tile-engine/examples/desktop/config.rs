//! Tunables for the desktop harness: tile-source templates, zoom/projection
//! limits, HUD cadence and layout, gesture thresholds, and camera-animation
//! durations.

use std::time::Duration;

// Default local raster tile server (overridable via the TILE_URL env var).
pub(crate) const TILE_URL_TEMPLATE: &str = "http://localhost:8080/tile/{z}/{x}/{y}.png";
// Default local vector (MVT) tile server, used when TILE_FORMAT=vector and no
// TILE_URL is given.
pub(crate) const VECTOR_TILE_URL_TEMPLATE: &str = "http://localhost:3000/planet_osm_line/{z}/{x}/{y}";
// Web-Mercator tile size; world width/height in px is TILE_SIZE * 2^zoom.
pub(crate) const TILE_SIZE_PX: f64 = 256.0;
// Web-Mercator latitude limit — beyond this the projection is undefined.
pub(crate) const MAX_MERCATOR_LAT: f64 = 85.051_128_78;
// Demo zoom range (the local OSM server typically serves up to z19).
pub(crate) const MIN_ZOOM: f64 = 1.0;
pub(crate) const MAX_ZOOM: f64 = 19.0;

// HUD redraw cadence (~60 fps). The main thread wakes on this interval, reruns
// egui, and nudges the worker to render so the HUD stays live even when the
// camera is idle — a bounded wait, not a busy-spin, so it never pins a core.
pub(crate) const HUD_FRAME_INTERVAL: Duration = Duration::from_millis(16);
// Auto-pan drift per frame, in degrees of longitude.
pub(crate) const AUTO_PAN_STEP_DEG: f64 = 0.15;
// Default zoom used by "Reset view" (matches the initial camera in `new`).
pub(crate) const DEFAULT_ZOOM: f64 = 2.0;
// Degrees of bearing per pixel of horizontal drag when rotating (Shift/Ctrl + drag).
pub(crate) const ROTATE_SENSITIVITY_DEG: f64 = 0.3;
// A left press+release that never moved more than this many physical px is a tap
// (hit-test), not a drag (pan). Above it, the gesture is a pan and taps are ignored.
pub(crate) const TAP_MAX_MOVE_PX: f64 = 6.0;
// A left press held (without moving past TAP_MAX_MOVE_PX) at least this long fires a
// long-press: it hands the client the map coordinate under the cursor + what's on it.
pub(crate) const LONG_PRESS_MS: u64 = 500;
// Zoom levels a cluster tap adds in one step toward the tapped point (instant
// fallback when camera animation is off / mid-animation / no dissolve target).
pub(crate) const CLUSTER_TAP_ZOOM_STEP: f64 = 1.0;
// Duration of the animated cluster dissolve-zoom (cursor-anchored ZoomAbout).
pub(crate) const CLUSTER_DISSOLVE_MS: u64 = 400;
// Duration of an animated fly-to (teleport presets / Reset view).
pub(crate) const CAMERA_FLYTO_MS: u64 = 600;

// Bearing step (degrees) for the HUD rotate-left / rotate-right buttons.
pub(crate) const ROTATE_BUTTON_STEP_DEG: f64 = 15.0;
// HUD right-panel width in logical points (egui works in points). The physical
// width is this times the surface density; it drives both the panel size and the
// content inset so the map centers/rotates in the area left of the panel.
pub(crate) const HUD_PANEL_WIDTH_LOGICAL: f64 = 320.0;
// Ring-buffer length for the FPS / frame-time sparklines (~2 s at 60 fps).
pub(crate) const HISTORY_CAP: usize = 120;
// Cache-usage ProgressBar denominators. These MIRROR the engine's private
// `DEFAULT_RAM_TILE_CACHE_LIMIT_BYTES` / `DEFAULT_GPU_TILE_CACHE_LIMIT_BYTES`
// (android_renderer.rs) — kept in sync manually; the facade exposes only usage,
// not the limits.
pub(crate) const RAM_CACHE_BUDGET_BYTES: u64 = 96 * 1024 * 1024;
pub(crate) const GPU_CACHE_BUDGET_BYTES: u64 = 128 * 1024 * 1024;

// Zoom preset buttons.
pub(crate) const ZOOM_PRESETS: &[f64] = &[0.0, 2.0, 5.0, 8.0, 11.0, 14.0, 17.0];
// Named teleport presets (label, lat, lon). Coordinates are approximate.
pub(crate) const TELEPORTS: &[(&str, f64, f64)] = &[
    ("0, 0", 0.0, 0.0),
    ("London", 51.50, -0.12),
    ("New York", 40.71, -74.01),
    ("Tokyo", 35.68, 139.69),
];
