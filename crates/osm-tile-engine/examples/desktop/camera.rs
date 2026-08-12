//! Camera state mirroring, cursor-anchored zoom, the camera-animation driver,
//! and the Web-Mercator screen/world helpers the pan math uses.

use std::time::{Duration, Instant};

use osm_renderer::{CameraAnimation, RenderViewport};
use osm_tile_engine::MapCamera;

use crate::app::DesktopMap;
use crate::config::{
    CAMERA_FLYTO_MS, CLUSTER_TAP_ZOOM_STEP, HUD_PANEL_WIDTH_LOGICAL, MAX_MERCATOR_LAT, MAX_ZOOM,
    MIN_ZOOM, TILE_SIZE_PX,
};

// Smoothstep easing (ease-in-out) for the camera-animation driver, on already-clamped
// `t ∈ [0, 1]`. Matches the shape of `Easing::EaseInOut` without importing it.
fn ease_smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

impl DesktopMap {
    // Push the current camera state to the renderer (pitch fixed at 0;
    // set_camera coalesces on the worker so per-move sends are cheap).
    pub(crate) fn send_camera(&self) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        renderer.set_camera(self.current_camera());
    }

    // The camera mirrored by the app's scalar fields (pitch fixed at 0).
    pub(crate) fn current_camera(&self) -> MapCamera {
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
    pub(crate) fn current_viewport(&self) -> Option<RenderViewport> {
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
    pub(crate) fn start_camera_anim(&mut self, anim: CameraAnimation, duration: Duration) {
        self.camera_anim = Some((anim, Instant::now(), duration));
    }

    // Advance the active camera animation to `now`, writing the sampled camera into the
    // app's scalar fields and pushing it. Cleared when progress reaches 1.0. Runs once
    // per rendered frame (from `run_egui_frame`).
    pub(crate) fn advance_camera_animation(&mut self) {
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
    pub(crate) fn fly_or_jump_to(&mut self, to: MapCamera) {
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
    pub(crate) fn cluster_zoom_step_instant(&mut self) {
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
    pub(crate) fn zoomed_camera_about_cursor(&self, new_zoom: f64) -> Option<MapCamera> {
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
}

// --- Approximate screen-delta -> geo mapping (Web Mercator) ---------------
// One screen pixel maps to one world pixel at the current zoom (the renderer
// uses the same 1:1 world/screen scale at integer zoom). Longitude is linear;
// latitude is unprojected through the Mercator y transform. This is an
// approximation good enough for interactive panning, not a precise inverse of
// the renderer's sub-tile fractional-zoom scaling.
pub(crate) fn world_size_px(zoom: f64) -> f64 {
    TILE_SIZE_PX * 2_f64.powf(zoom)
}

pub(crate) fn lat_to_world_y(lat: f64, zoom: f64) -> f64 {
    let lat = lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
    let lat_rad = lat.to_radians();
    let y_norm = (1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0;
    y_norm * world_size_px(zoom)
}

pub(crate) fn world_y_to_lat(world_y: f64, zoom: f64) -> f64 {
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
pub(crate) fn pan_world_delta(dx: f64, dy: f64, bearing_rad: f64) -> (f64, f64) {
    let (sin, cos) = bearing_rad.sin_cos();
    (dx * cos - dy * sin, dx * sin + dy * cos)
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
