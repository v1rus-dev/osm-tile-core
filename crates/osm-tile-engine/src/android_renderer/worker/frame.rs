use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::tile_retention::ancestors_down_to_root;
use osm_renderer::RenderViewport;

use super::super::logging::{log_debug, log_error, log_info, log_warn};
use super::super::surface_handle::SurfaceSource;
use super::super::gpu::GpuSurface;
use super::super::telemetry::{
    MARKER_FRAME_TRACE_BUDGET_MS, RenderStats, TelemetrySnapshot, dur_ms,
};
use super::RendererWorker;

impl RendererWorker {
    pub(super) fn time_until_next_frame(&self) -> Option<Duration> {
        if !self.needs_render || self.render_in_flight {
            return None;
        }

        if let Some(last_frame) = self.frame_timing.last_frame {
            let elapsed = last_frame.elapsed();
            Some(self.frame_timing.frame_interval.saturating_sub(elapsed))
        } else {
            Some(Duration::ZERO)
        }
    }

    pub(super) fn render_if_due(&mut self) {
        if !self.needs_render || self.render_in_flight {
            return;
        }

        // A camera-driven frame (a SetCamera is pending) bypasses the self-pacing
        // interval gate and renders immediately: deferring a freshly-arrived camera
        // up to ~16ms beats against the Choreographer's 16.667ms camera cadence and
        // adds a visible frame of input lag. The gate is kept for non-camera renders
        // (e.g. TileLoaded bursts — commit 1b4f51b added it to avoid a render-storm
        // on tile-arrival bursts). Safe: pending_camera is coalesced to at most one,
        // and GPU present is vsync-locked (default Fifo present mode), so render
        // frequency stays bounded by the SetCamera arrival rate and the swapchain
        // present — bypassing the CPU gate does not cause a render-storm.
        // Counterpart of the greedy command drain in `run`: that loop bounds HOW
        // MANY frames a command burst can cost, this bypass bounds HOW LATE the
        // resulting frame lands. Change either one only while reasoning about both.
        let camera_driven = self.pending_camera.is_some();
        if !camera_driven
            && let Some(last_frame) = self.frame_timing.last_frame
        {
            let elapsed = last_frame.elapsed();
            if elapsed < self.frame_timing.frame_interval {
                return;
            }
        }

        self.render_in_flight = true;
        self.needs_render = false;
        self.apply_pending_camera();
        self.render_frame();
        self.render_in_flight = false;
    }

    pub(crate) fn apply_pending_camera(&mut self) {
        let Some(camera) = self.pending_camera.take() else {
            return;
        };
        // Take (and clear) the receipt stamp regardless of the redundancy guard
        // below, so a skipped redundant camera can't leave a stale stamp behind.
        let received_at = self.pending_camera_received_at.take();

        // The HUD re-sends the camera every frame (~60Hz) even when the view is
        // stationary. A redundant, unchanged camera must not force a new request
        // generation: each bump re-plans and re-emits still-pending prefetch tile
        // loads (see should_refresh_pending_tile), so applying identical cameras
        // would keep the fetch pipeline churning forever with the map at rest.
        // Skip all planning/motion side effects when nothing changed — the
        // per-frame HUD render still runs (render_if_due calls render_frame after
        // this, and the SetCamera command already marked the frame as due), so
        // telemetry keeps refreshing while idle. Velocity/motion hints are updated
        // only past this guard so a redundant send never registers as movement.
        if camera == self.state.camera() {
            return;
        }

        // Input→render latency: receipt of the SetCamera command → the frame that
        // actually applies it. Recorded only for a real (non-redundant) apply.
        if let Some(received_at) = received_at {
            let latency_ms = received_at.elapsed().as_secs_f32() * 1_000.0;
            self.telemetry.record_cam_latency(latency_ms);
        }

        self.update_camera_velocity_hint(camera);
        match self.state.set_camera(camera) {
            Ok(()) => {
                // The request generation is intentionally NOT bumped here. A
                // pinch/pan sends a new camera every frame while staying within one
                // integer zoom level (same integer visible-tile SET); bumping per
                // camera delta re-emitted every still-pending tile each frame (see
                // should_refresh_pending_tile) and thrashed the scheduler. The bump
                // now happens in render_frame only when the integer visible set
                // actually changes.
                self.update_camera_motion(camera);
                self.telemetry.camera_updates_applied += 1;
                // Refresh the published hit transform: a camera-only move performs no
                // rebuild (AC-25), so without this a tap after a pan/zoom would resolve
                // against the stale pre-move camera. Camera/viewport-only — must NOT
                // republish `model`/`transition_active` (see the method doc).
                #[cfg(feature = "marker-render")]
                self.refresh_published_camera_viewport();
            }
            Err(error) => log_warn(format!("failed to set camera: {error}")),
        }
    }

    pub(super) fn create_gpu_surface(&mut self, window: SurfaceSource, runtime: &tokio::runtime::Runtime) {
        // Salvage any overlay off the old surface before dropping it, so a second
        // `surface_created` (surface recreation) doesn't silently lose the HUD —
        // the block below reattaches `pending_overlay` to the new GpuSurface.
        #[cfg(not(target_os = "android"))]
        if let Some(mut old) = self.gpu.take()
            && let Some(overlay) = old.overlay.take()
        {
            self.pending_overlay = Some(overlay);
        }
        self.gpu = None;

        let mut gpu = match GpuSurface::new(window, runtime) {
            Ok(gpu) => gpu,
            Err(error) => {
                log_error(format!("failed to create Android wgpu surface: {error}"));
                return;
            }
        };
        log_info("Android wgpu surface created");

        if self.surface_width_px > 0 && self.surface_height_px > 0 {
            gpu.configure(self.surface_width_px, self.surface_height_px);
        }

        // Adopt any overlay that arrived before the surface existed.
        #[cfg(not(target_os = "android"))]
        if let Some(overlay) = self.pending_overlay.take() {
            gpu.overlay = Some(overlay);
        }

        self.gpu = Some(gpu);

        // The fresh surface has an empty MarkerPipeline. Force a marker resync so
        // the current store repopulates it (mirrors how tiles reactively repopulate
        // a new surface). Without this, a destroy→recreate with an unchanged marker
        // store leaves markers invisible until the next marker command (the
        // generation-delta gate sees no change).
        #[cfg(feature = "marker-render")]
        self.force_marker_resync();
    }

    /// (Re)builds the render viewport from the current surface dims/density plus
    /// the stored content insets, then installs it. Falls back to the full-surface
    /// viewport when the insets don't fit (e.g. a window narrower than the HUD
    /// panel). No-op until a surface size is known. On Android the insets are
    /// always zero, so this yields the plain full-surface viewport.
    pub(super) fn apply_viewport(&mut self) {
        if self.surface_width_px == 0 || self.surface_height_px == 0 {
            return;
        }
        let base = match RenderViewport::new(
            self.surface_width_px,
            self.surface_height_px,
            self.surface_density,
        ) {
            Ok(viewport) => viewport,
            Err(error) => {
                log_warn(format!("invalid render viewport from surface: {error}"));
                return;
            }
        };
        let (left, top, right, bottom) = self.content_insets;
        let viewport = base
            .with_content_insets(left, top, right, bottom)
            .unwrap_or_else(|error| {
                log_warn(format!(
                    "content insets don't fit the surface, using full surface: {error}"
                ));
                base
            });
        match self.state.set_viewport(viewport) {
            Ok(()) => {
                self.mark_needs_render();
                // Refresh so `hit_test_at` maps taps through the current viewport (size +
                // content insets), which the screen-space footprints depend on.
                // Camera/viewport-only — must NOT republish `model`/`transition_active`.
                #[cfg(feature = "marker-render")]
                self.refresh_published_camera_viewport();
            }
            Err(error) => log_warn(format!("failed to set render viewport: {error}")),
        }
    }

    pub(crate) fn render_frame(&mut self) {
        let render_started = Instant::now();
        // Previous frame instant (before overwrite) drives the instantaneous fps.
        let previous_frame = self.frame_timing.last_frame;
        // Capture and reset whether the worker idle-blocked in recv() since the last frame;
        // if so, the gap to `previous_frame` is a user pause and is excluded from the
        // worst-frame stutter metric in `write_stats_snapshot`.
        let spanned_idle_wait = self.idle_wait_since_last_frame;
        self.idle_wait_since_last_frame = false;
        self.frame_timing.last_frame = Some(render_started);
        let visible_tiles = if self.has_visible_tile_layer() {
            match self.state.visible_tiles() {
                Ok(tiles) => Some(tiles),
                Err(error) => {
                    log_warn(format!("failed to calculate visible tiles: {error}"));
                    None
                }
            }
        } else {
            log_debug("render frame skipped tile planning: no visible tile layer");
            None
        };

        let visible_tile_ids = visible_tiles
            .as_ref()
            .map(|tiles| tiles.iter().map(|tile| tile.id).collect::<HashSet<_>>())
            .unwrap_or_default();
        // Bump the request generation only when the INTEGER visible-tile set
        // changes — the single trigger that requires still-pending in-plan tiles to
        // re-emit with a fresh generation (see should_refresh_pending_tile). Using
        // the integer set (not the plan set, which carries velocity look-ahead that
        // jitters every frame) keeps the generation stable within a zoom level, so a
        // continuous pinch/pan no longer restarts every pending request each frame.
        // Must run before build_tile_request_plan/ensure_planned_tiles below read
        // self.request_generation.
        if visible_tile_ids != self.last_plan_visible_ids {
            self.request_generation = self.request_generation.saturating_add(1);
            self.last_plan_visible_ids = visible_tile_ids.clone();
        }
        if let Some(visible_tiles) = visible_tiles.as_ref() {
            let request_plan = self.build_tile_request_plan(visible_tiles);
            self.protected_tile_ids = request_plan.tiles().iter().map(|tile| tile.id).collect();
            self.fallback_keep_ids = ancestors_down_to_root(visible_tiles);
            self.evict_far_zoom_layers(visible_tiles);
            self.ensure_planned_tiles(visible_tiles, &request_plan);
            self.enforce_cache_limits(visible_tiles);
        } else {
            self.protected_tile_ids.clear();
            self.fallback_keep_ids.clear();
        }
        let stale_tiles = self.stale_tiles_for_current_camera(&visible_tile_ids);

        let mut stats = visible_tiles
            .as_ref()
            .map(|tiles| RenderStats {
                visible_tiles: tiles.len(),
                ..Default::default()
            })
            .unwrap_or_default();
        let mode = self.format;
        let camera = self.state.camera();
        let bearing_rad = camera.bearing_radians();
        // Marker per-frame camera inputs: continuous zoom + camera center in the
        // zoom-0 world-pixel space (the space `MarkerInstance::rel_offset_z0` is
        // expressed relative to, via the floating origin R). Computed unconditionally (one projection); the marker pass is
        // the only consumer. Rebuild the instance buffer first, but only if a marker
        // change is pending (AC-25) — a camera-only frame does no marker CPU work.
        #[cfg(feature = "marker-render")]
        {
            let prepare_t = self.marker_trace_enabled.then(Instant::now);
            self.prepare_marker_instances_at(render_started);
            if let Some(t) = prepare_t {
                self.marker_trace.prepare_ms = dur_ms(t.elapsed());
            }
        }
        // Phase-C tween tick (T-5) — STRICTLY AFTER `prepare_marker_instances` so the
        // eased slot-writes are the LAST marker writes before `gpu.render` below,
        // masking any full rebuild that landed this frame. `render_started` is this
        // frame's `now` (absolute-progress model).
        #[cfg(feature = "marker-render")]
        {
            let anim_t = self.marker_trace_enabled.then(Instant::now);
            self.advance_animations(render_started);
            if let Some(t) = anim_t {
                self.marker_trace.anim_ms = dur_ms(t.elapsed());
            }
        }
        let zoom = camera.zoom;
        let center_z0 = osm_renderer::GeoPoint::new(camera.center_lat, camera.center_lon)
            .and_then(|center| {
                osm_renderer::MapProjection::WebMercator.project_to_world_pixels(center, 0)
            })
            .unwrap_or((0.0, 0.0));
        // Focal point in NDC = center of the visible region (surface minus content
        // insets). Rotation pivots here so the map centers/rotates about the
        // visible area, not the full-surface center. `(0, 0)` (surface center) at
        // zero insets, matching the historical behavior.
        let focal_ndc = self
            .state
            .viewport()
            .map(|viewport| {
                let (focal_x, focal_y) = viewport.focal_px();
                (
                    (focal_x / viewport.width_px as f64 * 2.0 - 1.0) as f32,
                    (1.0 - focal_y / viewport.height_px as f64 * 2.0) as f32,
                )
            })
            .unwrap_or((0.0, 0.0));
        #[cfg(feature = "marker-render")]
        let gpu_render_t = self.marker_trace_enabled.then(Instant::now);
        if let Some(gpu) = self.gpu.as_mut()
            && let Some(render_stats) = gpu.render(
                visible_tiles.as_deref(),
                &stale_tiles,
                mode,
                bearing_rad,
                focal_ndc,
                zoom,
                center_z0,
            )
        {
            stats = render_stats;
        }
        #[cfg(feature = "marker-render")]
        {
            let gpu_render_ms = gpu_render_t.map(|t| dur_ms(t.elapsed())).unwrap_or(0.0);
            self.emit_marker_frame_trace(render_started, gpu_render_ms);
        }
        self.remember_drawn_tiles(&stats.drawn_visible_tile_ids);
        let render_counts = (stats.visible_tiles, stats.drawn_tiles, stats.missing_tiles);
        self.telemetry
            .record_render(render_started.elapsed(), stats);
        self.write_stats_snapshot(previous_frame, render_started, render_counts, spanned_idle_wait);
        self.log_telemetry_if_due();
    }

    /// Emit the opt-in (`OSM_MARKER_FRAME_TRACE=1`) per-frame marker-path breakdown to
    /// stderr when a frame overran the ~60 fps budget. One line per slow frame, cheap
    /// to format because it only runs past the budget gate and only when tracing is on.
    /// `gpu_render_ms` is measured in `render_frame` (the pipeline lives on `GpuSurface`,
    /// not the worker) and threaded in; every other substep was accumulated into
    /// `self.marker_trace` during this frame's prepare/advance.
    #[cfg(feature = "marker-render")]
    fn emit_marker_frame_trace(&self, frame_started: Instant, gpu_render_ms: f64) {
        if !self.marker_trace_enabled {
            return;
        }
        let total_ms = dur_ms(frame_started.elapsed());
        if total_ms < MARKER_FRAME_TRACE_BUDGET_MS {
            return;
        }
        let t = &self.marker_trace;
        // stderr, one line: total, marker N, active tweens, whether a full rebuild and
        // a transition-seed happened this frame, whether a transition is still active,
        // then the per-substep millisecond breakdown.
        eprintln!(
            "OSM_MARKER_FRAME_TRACE total={total_ms:.2}ms N={n} tweens={tweens} \
             rebuild={rebuild} seed={seed} transition_active={active} snapped={snapped} \
             clustered={clustered} | prepare={prepare:.2} build={build:.2} \
             seed_diff={seed_diff:.2}(topeq={topeq:.2} involved={involved:.2} diff={diff:.2}) \
             slot_map={slotmap:.2} anim={anim:.2} gpu={gpu:.2}",
            n = self.state.markers().len(),
            tweens = self.active_tweens.len(),
            rebuild = t.rebuild_happened,
            seed = t.seed_happened,
            active = self.transition_active,
            snapped = self.state.camera().lower_tile_zoom(),
            clustered = self.buffer_is_clustered,
            prepare = t.prepare_ms,
            build = t.build_ms,
            seed_diff = t.seed_ms,
            topeq = t.topeq_ms,
            involved = t.involved_ms,
            diff = t.diff_ms,
            slotmap = t.slotmap_ms,
            anim = t.anim_ms,
            gpu = gpu_render_ms,
        );
    }

    /// Publishes the current telemetry into the shared snapshot (last-writer-wins,
    /// once per frame). `fps` / `avg_frame_ms` come from the real frame-to-frame
    /// delta; the averages reflect the frame just recorded.
    fn write_stats_snapshot(
        &mut self,
        previous_frame: Option<Instant>,
        frame_at: Instant,
        render_counts: (usize, usize, usize),
        spanned_idle_wait: bool,
    ) {
        let frame_ms = previous_frame
            .map(|prev| frame_at.saturating_duration_since(prev).as_secs_f32() * 1000.0)
            .unwrap_or(0.0);
        let fps = if frame_ms > 0.0 {
            1000.0 / frame_ms
        } else {
            0.0
        };
        // Count this frame toward the worst-frame (min-fps) metric UNLESS the worker
        // idle-blocked in recv() since the previous rendered frame — that gap is a user
        // pause between gestures (command-driven engine), not a slow render. A frame
        // rendered while work was continuously pending IS counted even if long, so a real
        // freeze/stutter still surfaces. Replaces a former absolute-time cutoff that could
        // silently hide a genuine long render.
        if !spanned_idle_wait {
            self.telemetry.frame_ms_max = self.telemetry.frame_ms_max.max(frame_ms);
        }
        let (visible_tiles, drawn_tiles, missing_tiles) = render_counts;
        let (gpu_cache_bytes, gpu_cache_entries) = self
            .gpu
            .as_ref()
            .map(|gpu| gpu.active_cache_usage(self.format))
            .unwrap_or((0, 0));

        // Pipeline telemetry: zoom from the live camera; stage counts/events from
        // the shared tile-loader telemetry (owned copy of the event ring).
        let camera = self.state.camera();
        let recent_tile_events = self.pipeline.snapshot_events();

        let snapshot = TelemetrySnapshot {
            fps,
            avg_frame_ms: frame_ms,
            max_frame_ms: self.telemetry.frame_ms_max,
            avg_render_ms: self.telemetry.avg_render_ms() as f32,
            avg_fetch_ms: self.telemetry.avg_fetch_ms() as f32,
            avg_decode_ms: self.telemetry.avg_decode_ms() as f32,
            avg_upload_ms: self.telemetry.avg_upload_ms() as f32,
            tiles_queued: self.telemetry.tile_requests_enqueued,
            tiles_in_flight: self.pending_tile_loads.len() as u64,
            uploads_completed: self.telemetry.upload_count,
            uploads_deferred: self.telemetry.gpu_upload_deferred,
            visible_tiles,
            drawn_tiles,
            missing_tiles,
            ram_cache_bytes: self.loaded_tiles.current_size_bytes,
            ram_cache_entries: self.loaded_tiles.entries.len(),
            gpu_cache_bytes,
            gpu_cache_entries,
            zoom: camera.zoom as f32,
            zoom_level: camera.lower_tile_zoom(),
            queued: self.pipeline.queued.load(Ordering::Relaxed),
            fetching: self.pipeline.fetching.load(Ordering::Relaxed),
            decode_queue: self.pipeline.decode_queue.load(Ordering::Relaxed),
            loaded: self.loaded_tiles.entries.len(),
            plan_size: self.last_plan_size,
            plan_cap: self.last_plan_cap,
            protected_evictions: self.telemetry.protected_evictions,
            recent_tile_events,
        };

        if let Ok(mut guard) = self.stats.lock() {
            *guard = snapshot;
        }
    }
}
