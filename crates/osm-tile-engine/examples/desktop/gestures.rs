//! Tap and long-press gesture resolution: hit-testing the rendered
//! markers/clusters and the long-press client seam.

use std::time::Duration;

use osm_renderer::{CameraAnimation, GeoPoint, screen_to_geo};
use osm_tile_engine::HitTarget;
use osm_tile_engine::MapCamera;

use crate::app::DesktopMap;
use crate::config::{CLUSTER_DISSOLVE_MS, LONG_PRESS_MS, MAX_ZOOM};

impl DesktopMap {
    // Resolve a tap at the current cursor against the rendered markers/clusters:
    // a marker toggles its selection; a cluster zooms one step toward the tapped
    // point; empty space clears the HUD readout. Called only for a genuine tap
    // (see the MouseInput handler's tap-vs-drag gate).
    pub(crate) fn handle_tap(&mut self) {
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
    pub(crate) fn check_long_press(&mut self) {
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
}
