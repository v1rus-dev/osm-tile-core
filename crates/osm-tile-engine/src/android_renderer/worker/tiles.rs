use std::collections::HashSet;
use std::time::{Duration, Instant};

use crate::tile_request_queue::{TileLoadRequest, TileRequestLane, TileRequestMetadata};
use crate::tile_retention::should_evict_for_zoom;
use osm_core::TileId;
use osm_loader::TileFormat;
use osm_renderer::{
    MapCamera, MapLayer, TileLoadPlan, TilePlanOptions, TilePlanPriority, plan_tile_loads,
    position_tile,
};

use super::super::budget::{
    CAMERA_IDLE_PREFETCH_DELAY, FALLBACK_SLOT_RESERVE, IDLE_UPLOADS_PER_FRAME,
    MOVING_UPLOADS_PER_FRAME, PLAN_TILE_FLOOR, RASTER_TILE_APPROX_BYTES,
    RECENT_TILE_HISTORY_LIMIT, TELEMETRY_LOG_INTERVAL, split_budget, upload_lanes,
};
use super::super::cache::CpuTile;
use super::super::command::TileLoaderRequest;
use super::super::geometry::{tile_intersects_viewport, viewport_rotation_trig};
use super::super::logging::{log_debug, log_warn};
use super::RendererWorker;

impl RendererWorker {
    /// Whether `tile_id` is decoded in RAM but not yet on the GPU — i.e. it is
    /// waiting for an upload slot this frame. `visible_only` is the prefetch-
    /// disabled gate (`None` = no restriction).
    ///
    /// Single source for the predicate: the Fallback-lane pre-scan and the upload
    /// loop must agree, and when each spelled it out itself a change to one could
    /// silently disarm the lane without failing a test (the tests drive
    /// `upload_lanes` directly).
    fn tile_awaiting_upload(&self, tile_id: TileId, visible_only: Option<&HashSet<TileId>>) -> bool {
        visible_only.map(|ids| ids.contains(&tile_id)).unwrap_or(true)
            && self.loaded_tiles.contains_key(&tile_id)
            && self
                .gpu
                .as_ref()
                .map(|gpu| !gpu.tile_uploaded(&tile_id, self.format))
                .unwrap_or(false)
    }

    pub(super) fn ensure_planned_tiles(
        &mut self,
        visible_tiles: &[osm_renderer::VisibleTile],
        request_plan: &TileLoadPlan,
    ) {
        self.pending_tile_loads
            .retain(|tile_id| request_plan.contains(*tile_id));
        self.pending_tile_priorities
            .retain(|tile_id, _| request_plan.contains(*tile_id));

        let current_zoom = visible_tiles
            .first()
            .map(|tile| tile.id.z)
            .unwrap_or_else(|| self.state.camera().lower_tile_zoom());
        let plan_tile_ids = request_plan
            .tiles()
            .iter()
            .map(|planned| planned.id)
            .collect::<HashSet<_>>();
        if self
            .tile_requests
            .send(TileLoaderRequest::RetainPlan {
                generation: self.request_generation,
                current_zoom,
                tile_ids: plan_tile_ids,
            })
            .is_err()
        {
            log_warn("failed to prune tile loader queue: tile loader is gone");
        }

        // With prefetch disabled, restrict fetches/uploads to the current visible
        // set — periphery / look-ahead / child-prefetch plan entries are skipped.
        // `None` means "no restriction" (prefetch enabled → identical behavior).
        let visible_only: Option<HashSet<TileId>> = if self.prefetch_enabled {
            None
        } else {
            Some(visible_tiles.iter().map(|tile| tile.id).collect())
        };

        let mut ordered_requests = request_plan
            .tiles()
            .iter()
            .filter(|planned| {
                let tile_id = planned.id;
                visible_only
                    .as_ref()
                    .map(|ids| ids.contains(&tile_id))
                    .unwrap_or(true)
                    && !self.loaded_tiles.contains_key(&tile_id)
                    && (!self.pending_tile_loads.contains(&tile_id)
                        || self.should_refresh_pending_tile(tile_id, planned.priority))
            })
            .map(|planned| (planned.id, planned.priority))
            .collect::<Vec<_>>();
        ordered_requests.sort_by_key(|(_, priority)| *priority);

        let max_inflight = self.prefetch_budget();
        let available_slots = max_inflight.saturating_sub(self.pending_tile_loads.len());
        // Slot reserve for Fallback parents, sized by actual demand and applied
        // only while the camera moves: at rest the Visible-first ordering is
        // untouched, and with zero Fallback demand the reserve is zero (the
        // general path then behaves bit-for-bit like the unreserved one).
        let fallback_demand = if self.camera_is_moving() {
            // Only the first FALLBACK_SLOT_RESERVE candidates can matter — the rest
            // are clamped away by `split_budget` anyway.
            ordered_requests
                .iter()
                .filter(|(tile_id, priority)| {
                    *priority == TilePlanPriority::Fallback
                        && !self.pending_tile_loads.contains(tile_id)
                })
                .take(FALLBACK_SLOT_RESERVE)
                .count()
        } else {
            0
        };
        let (general_slots, fallback_reserve) =
            split_budget(available_slots, FALLBACK_SLOT_RESERVE, fallback_demand);
        let mut enqueued = 0_usize;
        let mut new_general_requests = 0_usize;
        let mut new_fallback_requests = 0_usize;
        for (tile_id, priority) in ordered_requests {
            let already_pending = self.pending_tile_loads.contains(&tile_id);
            // A Fallback candidate draws from its reserve first, then competes
            // for the general remainder; every other tier is general-only.
            let use_fallback_reserve = priority == TilePlanPriority::Fallback
                && new_fallback_requests < fallback_reserve;
            if !already_pending && !use_fallback_reserve && new_general_requests >= general_slots {
                continue;
            }

            let metadata = TileRequestMetadata {
                generation: self.request_generation,
            };
            self.pending_tile_loads.insert(tile_id);
            self.pending_tile_priorities.insert(tile_id, priority);
            match self
                .tile_requests
                .send(TileLoaderRequest::Load(TileLoadRequest {
                    id: tile_id,
                    metadata,
                    lane: self.tile_request_lane(tile_id, priority, current_zoom),
                    plan_priority: priority,
                    priority: self.tile_request_priority(tile_id, priority, visible_tiles),
                })) {
                Ok(()) => enqueued += 1,
                Err(_) => log_warn(format!(
                    "failed to enqueue tile z={} x={} y={}: tile loader is gone",
                    tile_id.z, tile_id.x, tile_id.y
                )),
            }
            if !already_pending {
                if use_fallback_reserve {
                    new_fallback_requests += 1;
                } else {
                    new_general_requests += 1;
                }
            }
        }
        self.telemetry.tile_requests_enqueued += enqueued as u64;

        // Tiles that must never have their array layer reclaimed by a forced
        // eviction inside `upload_tile` this frame: the visible set plus the
        // longer-lived protected ids (same set `enforce_cache_limits` protects).
        let protected_ids: HashSet<TileId> = visible_tiles
            .iter()
            .map(|tile| tile.id)
            .chain(self.protected_tile_ids.iter().copied())
            .collect();
        let upload_budget = self.upload_budget_per_frame();
        // Is any parent actually waiting for the GPU this frame? Only then is a
        // slice of the frame ceiling carved out for parents (see `upload_lanes`).
        // Read-only pre-scan — the telemetry counters are the main loop's business.
        // Unlike the fetch reserve above, this lane is NOT gated on
        // `camera_is_moving`: at rest a parent still has to reach the atlas (that is
        // the moment the post-fling backlog is flushed), while a fetch reserve at
        // rest is pointless because the Visible set is no longer a treadmill.
        let fallback_upload_demand = request_plan.tiles().iter().any(|planned| {
            planned.priority == TilePlanPriority::Fallback
                && self.tile_awaiting_upload(planned.id, visible_only.as_ref())
        });
        let (general_cap, fallback_lane) = upload_lanes(upload_budget, fallback_upload_demand);
        // Ceiling for tiers below Fallback (loop invariant — see the lane comment
        // inside the loop).
        let prefetch_tier_cap = general_cap.min(upload_budget);
        let mut general_uploads_this_frame = 0_usize;
        let mut fallback_uploads_this_frame = 0_usize;
        let mut deferred_uploads = 0_usize;
        for planned in request_plan.tiles() {
            let tile_id = planned.id;
            // Prefetch disabled: never upload non-visible plan tiles.
            if let Some(ids) = &visible_only
                && !ids.contains(&tile_id)
            {
                continue;
            }
            // Kept as a local only to drive the decoded_hit/gpu_hit counters below;
            // the upload decision itself goes through `tile_awaiting_upload`.
            let loaded = self.loaded_tiles.contains_key(&tile_id);
            if loaded {
                self.telemetry.decoded_hit += 1;
            }

            // `visible_only` is passed as `None`: the gate was already applied by
            // the `continue` above, so re-checking it here would only cost a lookup.
            let needs_upload = self.tile_awaiting_upload(tile_id, None);
            if !needs_upload {
                if loaded && self.gpu.is_some() {
                    self.telemetry.gpu_hit += 1;
                }
                continue;
            }

            self.telemetry.gpu_miss += 1;
            // Lane selection inside the single frame ceiling `total_cap`:
            //   Fallback   -> its carve-out first, then the general remainder;
            //   Visible    -> the general lane (`general_cap`);
            //   LookAhead+ -> the general lane, additionally capped at
            //                 `upload_budget` so a low-priority tier keeps its old
            //                 idle ceiling of 2 (the urgent branch never covered it).
            // `general_uploads + fallback_uploads <= total_cap` holds by
            // construction, so the frame cost cannot exceed the calibrated 4.
            let use_fallback_lane = planned.priority == TilePlanPriority::Fallback
                && fallback_uploads_this_frame < fallback_lane;
            let tier_cap = if planned.priority <= TilePlanPriority::Fallback {
                general_cap
            } else {
                prefetch_tier_cap
            };
            if !use_fallback_lane && general_uploads_this_frame >= tier_cap {
                deferred_uploads += 1;
                continue;
            }

            let Some(gpu) = self.gpu.as_mut() else {
                continue;
            };
            if gpu.tile_uploaded(&tile_id, self.format) {
                continue;
            }
            let uploaded = self
                .loaded_tiles
                .with_ref_touch(&tile_id, |tile_data| match tile_data {
                    CpuTile::Raster(raster) => {
                        gpu.upload_tile(tile_id, raster, &mut self.telemetry, &protected_ids);
                        true
                    }
                    #[cfg(feature = "vector")]
                    CpuTile::Vector(mesh) => {
                        gpu.upload_vector_tile(tile_id, mesh, &mut self.telemetry);
                        true
                    }
                    #[cfg(not(feature = "vector"))]
                    CpuTile::Vector(_) => false,
                })
                .unwrap_or(false);
            if uploaded {
                if use_fallback_lane {
                    fallback_uploads_this_frame += 1;
                } else {
                    general_uploads_this_frame += 1;
                }
            }
        }

        if deferred_uploads > 0 {
            self.telemetry.gpu_upload_deferred += deferred_uploads as u64;
            self.mark_needs_render();
        }
    }

    pub(super) fn update_camera_motion(&mut self, camera: MapCamera) {
        let now = Instant::now();
        if let (Some(last_camera), Some(last_update)) = (
            self.camera_motion.last_camera,
            self.camera_motion.last_update,
        ) {
            let dt = now.saturating_duration_since(last_update).as_secs_f64();
            if dt > 0.0 {
                let zoom = camera.lower_tile_zoom();
                let prev = osm_core::GeoPoint::new(last_camera.center_lat, last_camera.center_lon);
                let curr = osm_core::GeoPoint::new(camera.center_lat, camera.center_lon);
                if let (Ok(prev), Ok(curr)) = (prev, curr)
                    && let (Ok((px, py)), Ok((cx, cy))) = (
                        osm_core::MapProjection::WebMercator.project_to_world_pixels(prev, zoom),
                        osm_core::MapProjection::WebMercator.project_to_world_pixels(curr, zoom),
                    )
                {
                    let dx_tiles = (cx - px) / osm_core::TILE_SIZE_PX;
                    let dy_tiles = (cy - py) / osm_core::TILE_SIZE_PX;
                    self.camera_motion.velocity_tiles_per_sec = (dx_tiles / dt, dy_tiles / dt);
                }
            }
        }
        self.camera_motion.last_camera = Some(camera);
        self.camera_motion.last_update = Some(now);
    }

    /// Estimates how many tiles the RAM LRU can hold. Prefers a measured average
    /// tile size once the cache is warm (>=8 entries); before that falls back to a
    /// representative raster-tile size. Used to cap the tile plan below capacity.
    fn ram_cache_capacity_tiles(&self) -> usize {
        let per_tile = if self.loaded_tiles.entries.len() >= 8 {
            (self.loaded_tiles.current_size_bytes / self.loaded_tiles.entries.len()).max(1)
        } else {
            RASTER_TILE_APPROX_BYTES
        };
        (self.loaded_tiles.size_limit_bytes / per_tile).max(1)
    }

    pub(super) fn build_tile_request_plan(
        &mut self,
        visible_tiles: &[osm_renderer::VisibleTile],
    ) -> TileLoadPlan {
        // Cap the plan at 85% of cache capacity (floored at PLAN_TILE_FLOOR).
        // The headroom guarantees `enforce_cache_limits` always has an
        // unprotected (leftover) tile to evict, so the protected fallback in
        // `evict_one` never fires — the entire protected plan can never exceed
        // the cache, which is what causes the fetch→evict treadmill.
        let plan_cap = ((self.ram_cache_capacity_tiles() * 85) / 100).max(PLAN_TILE_FLOOR);
        // The capacity estimate is raster-calibrated (`RASTER_TILE_APPROX_BYTES`),
        // so the cap only applies on the raster path. Vector plans are small and
        // their tessellated sizes vary frame-to-frame, which would make the cap
        // jitter — leave them uncapped (out of scope for this cap).
        let max_plan_tiles = match self.format {
            TileFormat::Raster => Some(plan_cap),
            TileFormat::Vector => None,
        };
        let plan = plan_tile_loads(
            visible_tiles,
            TilePlanOptions {
                moving: self.camera_is_moving(),
                velocity_tiles_per_sec: self.camera_motion.velocity_tiles_per_sec,
                zoom_fraction: osm_core::zoom_fraction(self.state.camera().zoom).unwrap_or(0.0),
                max_plan_tiles,
                source_max_zoom: self.visible_source_max_zoom(),
                ..TilePlanOptions::default()
            },
        );
        self.last_plan_size = plan.tiles().len();
        self.last_plan_cap = plan_cap;
        plan
    }

    pub(crate) fn should_refresh_pending_tile(&self, tile_id: TileId, priority: TilePlanPriority) -> bool {
        // Refresh only when the tile's plan priority genuinely improved. The old
        // generation-staleness branch re-emitted every pending tile on each plan
        // bump (4-8/s during a fling), which both thrashed the scheduler and
        // spawned duplicate fetches once the first fetch completed
        // (requeue_best_for_tile replayed the refreshed queue entry).
        if priority > TilePlanPriority::LookAhead {
            return false;
        }
        self.pending_tile_priorities
            .get(&tile_id)
            .map(|pending| priority < *pending)
            .unwrap_or(true)
    }

    pub(crate) fn prefetch_budget(&self) -> usize {
        if self.camera_is_moving() {
            return 12;
        }

        let render_ms = self.telemetry.avg_render_ms();
        let decode_ms = self.telemetry.avg_decode_ms();
        if render_ms > 24.0 || decode_ms > 14.0 {
            8
        } else if render_ms > 16.0 || decode_ms > 8.0 {
            12
        } else {
            20
        }
    }

    fn upload_budget_per_frame(&self) -> usize {
        if self.camera_is_moving() {
            MOVING_UPLOADS_PER_FRAME
        } else {
            IDLE_UPLOADS_PER_FRAME
        }
    }

    pub(crate) fn camera_is_moving(&self) -> bool {
        self.pending_camera.is_some()
            || self
                .camera_motion
                .last_update
                .map(|updated| updated.elapsed() < CAMERA_IDLE_PREFETCH_DELAY)
                .unwrap_or(false)
    }

    pub(super) fn log_telemetry_if_due(&mut self) {
        let now = Instant::now();
        if let Some(last_log) = self.telemetry.last_log
            && now.saturating_duration_since(last_log) < TELEMETRY_LOG_INTERVAL
        {
            return;
        }
        self.telemetry.last_log = Some(now);

        log_debug(format!(
            "renderer telemetry frames={} avg_render={:.1}ms avg_fetch={:.1}ms avg_decode={:.1}ms avg_upload={:.1}ms visible={} drawn={} missing={} uploads={} deferred={} tile_requests={} started={} pruned={} stale_skipped={} active_deferred={} camera_recv={} applied={} coalesced={} load_failures={} worst_cmd_ms={:.1} worst_cmd={} cam_latency_ms={:.1} cam_latency_avg_ms={:.1}",
            self.telemetry.render_count,
            self.telemetry.avg_render_ms(),
            self.telemetry.avg_fetch_ms(),
            self.telemetry.avg_decode_ms(),
            self.telemetry.avg_upload_ms(),
            self.telemetry.render_visible_tiles,
            self.telemetry.render_drawn_tiles,
            self.telemetry.render_missing_tiles,
            self.telemetry.upload_count,
            self.telemetry.gpu_upload_deferred,
            self.telemetry.tile_requests_enqueued,
            self.telemetry.tile_requests_started,
            self.telemetry.queued_pruned,
            self.telemetry.queued_stale_skipped,
            self.telemetry.queued_active_deferred,
            self.telemetry.camera_updates_received,
            self.telemetry.camera_updates_applied,
            self.telemetry.camera_updates_coalesced,
            self.telemetry.tile_load_failures,
            self.telemetry.worst_cmd_ms,
            self.telemetry.worst_cmd_kind,
            self.telemetry.cam_latency_ms_max,
            self.telemetry.avg_cam_latency_ms(),
        ));

        // Reset the per-interval worst-frame accumulator so `max_frame_ms` tracks
        // the current interval only (matches the ~1s log cadence).
        self.telemetry.frame_ms_max = 0.0;
        // Same per-interval cadence for the worst-command tracker; clear the label
        // too so a stale variant name can't outlive its measurement.
        self.telemetry.worst_cmd_ms = 0.0;
        self.telemetry.worst_cmd_kind = "";
        // Per-interval input→render latency accumulators (worst + running avg).
        self.telemetry.cam_latency_ms_max = 0.0;
        self.telemetry.cam_latency_total_ms = 0.0;
        self.telemetry.cam_latency_count = 0;
    }

    fn tile_request_lane(
        &self,
        tile_id: TileId,
        priority: TilePlanPriority,
        current_zoom: u32,
    ) -> TileRequestLane {
        match priority {
            TilePlanPriority::Visible if tile_id.z == current_zoom => {
                TileRequestLane::VisibleCurrentZoom
            }
            TilePlanPriority::Fallback if tile_id.z < current_zoom => {
                TileRequestLane::FallbackParent
            }
            TilePlanPriority::LookAhead => TileRequestLane::LookAheadCurrentZoom,
            TilePlanPriority::Periphery => TileRequestLane::PeripheryCurrentZoom,
            TilePlanPriority::Child => TileRequestLane::ChildPrefetch,
            TilePlanPriority::Visible => TileRequestLane::VisibleCurrentZoom,
            TilePlanPriority::Fallback => TileRequestLane::FallbackParent,
        }
    }

    fn tile_request_priority(
        &self,
        tile_id: TileId,
        priority: TilePlanPriority,
        visible_tiles: &[osm_renderer::VisibleTile],
    ) -> f32 {
        let tier = match priority {
            TilePlanPriority::Visible => 5_000.0,
            TilePlanPriority::Fallback => 4_000.0,
            TilePlanPriority::LookAhead => 3_000.0,
            TilePlanPriority::Periphery => 2_000.0,
            TilePlanPriority::Child => 1_000.0,
        };
        let screen_priority = visible_tiles
            .iter()
            .find(|tile| tile.id == tile_id)
            .map(|tile| self.tile_priority(tile))
            .unwrap_or(0.0);
        tier + screen_priority
    }

    pub(super) fn has_visible_tile_layer(&self) -> bool {
        self.state.layers().layers().iter().any(|layer| {
            matches!(layer, MapLayer::Tile(_))
                && layer.common().visible
                && layer.common().opacity > 0.0
        })
    }

    /// Max zoom across the currently-visible tile layers, used to cap prefetch in
    /// the tile plan (never request past the source's `max_zoom` → permanent
    /// 404s). Falls back to `osm_core::MAX_ZOOM` when no visible tile layer is
    /// present (leaves prefetch effectively uncapped).
    fn visible_source_max_zoom(&self) -> u32 {
        self.state
            .layers()
            .layers()
            .iter()
            .filter_map(|layer| match layer {
                MapLayer::Tile(tile) if tile.common.visible => Some(tile.max_zoom),
                _ => None,
            })
            .max()
            .unwrap_or(osm_core::MAX_ZOOM)
    }

    pub(super) fn update_camera_velocity_hint(&mut self, camera: MapCamera) {
        let current = (camera.center_lat, camera.center_lon);
        if let Some(previous) = self.last_camera_center {
            let dx = (current.1 - previous.1) as f32;
            let dy = (current.0 - previous.0) as f32;
            let magnitude = (dx * dx + dy * dy).sqrt();
            self.camera_velocity_hint = if magnitude > 0.0 {
                (dx / magnitude, dy / magnitude)
            } else {
                (0.0, 0.0)
            };
        }
        self.last_camera_center = Some(current);
    }

    fn tile_priority(&self, visible_tile: &osm_renderer::VisibleTile) -> f32 {
        let viewport_center_x = self.surface_width_px as f32 * 0.5;
        let viewport_center_y = self.surface_height_px as f32 * 0.5;
        let tile_center_x = visible_tile.screen_x_px + visible_tile.size_px * 0.5;
        let tile_center_y = visible_tile.screen_y_px + visible_tile.size_px * 0.5;
        let to_tile_x = tile_center_x - viewport_center_x;
        let to_tile_y = tile_center_y - viewport_center_y;
        let distance = (to_tile_x * to_tile_x + to_tile_y * to_tile_y).sqrt();
        let direction_bonus = (to_tile_x * self.camera_velocity_hint.0
            + to_tile_y * self.camera_velocity_hint.1)
            / visible_tile.size_px.max(1.0);
        -distance + direction_bonus * 32.0
    }

    pub(super) fn enforce_cache_limits(&mut self, visible_tiles: &[osm_renderer::VisibleTile]) {
        let mut visible_ids: HashSet<TileId> = visible_tiles.iter().map(|tile| tile.id).collect();
        visible_ids.extend(self.protected_tile_ids.iter().copied());
        // Spare the ancestor fallback chain from capacity/LRU eviction too, so the
        // coarse upscaled fallback source stays resident on zoom-in (bounded set).
        visible_ids.extend(self.fallback_keep_ids.iter().copied());
        while self.loaded_tiles.current_size_bytes > self.loaded_tiles.size_limit_bytes {
            let Some(evicted) = self.loaded_tiles.evict_one(&visible_ids) else {
                break;
            };
            self.telemetry.decoded_evictions += 1;
            // If the evicted tile was protected (visible or in the plan), the
            // `evict_one` fallback fired: the protected plan no longer fits the
            // cache and we're evicting tiles still in the active plan — the
            // fetch→evict treadmill. The plan cap should keep this at 0.
            if visible_ids.contains(&evicted) {
                self.telemetry.protected_evictions += 1;
            }
        }
        if let Some(gpu) = self.gpu.as_mut() {
            while gpu.uploaded_tiles.current_size_bytes > gpu.uploaded_tiles.size_limit_bytes {
                if gpu.uploaded_tiles.evict_one(&visible_ids).is_none() {
                    break;
                }
                self.telemetry.gpu_evictions += 1;
            }
            #[cfg(feature = "vector")]
            while gpu.uploaded_vector_tiles.current_size_bytes
                > gpu.uploaded_vector_tiles.size_limit_bytes
            {
                if gpu.uploaded_vector_tiles.evict_one(&visible_ids).is_none() {
                    break;
                }
                self.telemetry.gpu_evictions += 1;
            }
        }
    }

    pub(crate) fn evict_far_zoom_layers(&mut self, visible_tiles: &[osm_renderer::VisibleTile]) {
        let Some(current_zoom) = visible_tiles.first().map(|tile| tile.id.z) else {
            return;
        };
        let changed = self
            .last_visible_zoom
            .map(|previous| previous != current_zoom)
            .unwrap_or(false);
        self.last_visible_zoom = Some(current_zoom);
        if !changed {
            return;
        }
        self.last_stable_tile_ids.clear();
        let max_distance = u32::from(self.cache_limits.max_zoom_distance_to_keep);
        // Also spare the ancestor fallback chain from zoom-eviction so a coarse
        // upscaled tile survives a fast zoom-in until the target loads. Built
        // before the mutable cache borrows below.
        let keep: HashSet<TileId> = self
            .protected_tile_ids
            .iter()
            .copied()
            .chain(self.fallback_keep_ids.iter().copied())
            .collect();
        let stale_loaded: Vec<TileId> = self
            .loaded_tiles
            .entries
            .keys()
            .copied()
            .filter(|tile_id| {
                should_evict_for_zoom(
                    *tile_id,
                    current_zoom,
                    max_distance,
                    &keep,
                )
            })
            .collect();
        for tile_id in stale_loaded {
            if self.loaded_tiles.remove(&tile_id).is_some() {
                self.telemetry.decoded_evictions += 1;
            }
        }
        if let Some(gpu) = self.gpu.as_mut() {
            let stale_gpu: Vec<TileId> = gpu
                .uploaded_tiles
                .entries
                .keys()
                .copied()
                .filter(|tile_id| {
                    should_evict_for_zoom(
                        *tile_id,
                        current_zoom,
                        max_distance,
                        &keep,
                    )
                })
                .collect();
            for tile_id in stale_gpu {
                if gpu.uploaded_tiles.remove(&tile_id).is_some() {
                    self.telemetry.gpu_evictions += 1;
                }
            }
            #[cfg(feature = "vector")]
            {
                let stale_vector: Vec<TileId> = gpu
                    .uploaded_vector_tiles
                    .entries
                    .keys()
                    .copied()
                    .filter(|tile_id| {
                        should_evict_for_zoom(
                            *tile_id,
                            current_zoom,
                            max_distance,
                            &keep,
                        )
                    })
                    .collect();
                for tile_id in stale_vector {
                    if gpu.uploaded_vector_tiles.remove(&tile_id).is_some() {
                        self.telemetry.gpu_evictions += 1;
                    }
                }
            }
        }
    }

    pub(crate) fn stale_tiles_for_current_camera(
        &self,
        visible_tile_ids: &HashSet<TileId>,
    ) -> Vec<osm_renderer::VisibleTile> {
        let Some(viewport) = self.state.viewport() else {
            return Vec::new();
        };
        let camera = self.state.camera();
        let rotation = viewport_rotation_trig(camera.bearing_radians());
        self.last_stable_tile_ids
            .iter()
            .filter(|tile_id| !visible_tile_ids.contains(tile_id))
            .filter_map(|tile_id| position_tile(camera, viewport, *tile_id).ok())
            .filter(|tile| tile_intersects_viewport(tile, viewport, rotation))
            .take(RECENT_TILE_HISTORY_LIMIT)
            .collect()
    }

    pub(crate) fn remember_drawn_tiles(&mut self, drawn_tile_ids: &[TileId]) {
        if drawn_tile_ids.is_empty() {
            return;
        }

        let mut seen = HashSet::new();
        let mut next = Vec::with_capacity(
            drawn_tile_ids
                .len()
                .saturating_add(self.last_stable_tile_ids.len())
                .min(RECENT_TILE_HISTORY_LIMIT),
        );

        for tile_id in drawn_tile_ids
            .iter()
            .copied()
            .chain(self.last_stable_tile_ids.iter().copied())
        {
            if seen.insert(tile_id) {
                next.push(tile_id);
            }
            if next.len() >= RECENT_TILE_HISTORY_LIMIT {
                break;
            }
        }

        self.last_stable_tile_ids = next;
    }

    /// Accept one decoded tile result from the loader (body of the `TileLoaded`
    /// command arm, extracted so it can be exercised without a GPU).
    pub(crate) fn handle_tile_loaded(
        &mut self,
        id: TileId,
        tile: Option<CpuTile>,
        error: Option<String>,
        fetch_elapsed: Duration,
        decode_elapsed: Duration,
    ) {
        // Acceptance by presence: a result is wanted iff its tile is still in the
        // pending set (`ensure_planned_tiles` prunes that set to the current plan
        // every frame, so presence == plan membership). The generation the fetch was
        // started under is deliberately not consulted — the old generation-equality
        // check rejected every in-flight result after a plan bump (the fling
        // treadmill).
        let was_pending = self.pending_tile_loads.contains(&id);
        let still_relevant = was_pending || self.should_keep_late_tile(id);
        // Clear pending unconditionally — including for a result the plan no longer
        // wants and for an error result. The loader keeps at most one fetch per
        // tile id (`pop_next` defers a queued duplicate while the tile is in
        // `active_fetches`, and `RetainPlan` only drops that guard for a fetch it
        // actually cancelled), so this arrival means nothing is in flight for the
        // tile. Keeping the entry on a mismatch left a phantom holding a
        // `prefetch_budget` slot forever, which stalled tile loading during a fling.
        self.forget_pending_tile(id);
        if still_relevant {
            self.telemetry.record_fetch(fetch_elapsed);
            self.telemetry.record_decode(decode_elapsed);
            if error.is_some() {
                // Count failures instead of logging per tile: a burst of
                // format!+CString+FFI log calls drained inline here inflates the
                // inter-frame gap. The count surfaces in the ~1s telemetry line.
                self.telemetry.tile_load_failures += 1;
            }
            if let Some(tile) = tile {
                let size_bytes = tile.size_bytes();
                self.loaded_tiles.insert(id, tile, size_bytes);
                self.telemetry.decoded_hit += 1;
            } else {
                self.telemetry.decoded_miss += 1;
            }
            self.mark_needs_render();
        }
    }

    /// Drop every piece of per-tile pending bookkeeping in one place, so a future
    /// field added to that set cannot be forgotten on the removal path (the
    /// `clear` and `retain` paths keep the same fields in step).
    fn forget_pending_tile(&mut self, tile_id: TileId) {
        self.pending_tile_loads.remove(&tile_id);
        self.pending_tile_priorities.remove(&tile_id);
    }

    pub(crate) fn should_keep_late_tile(&self, tile_id: TileId) -> bool {
        if self.protected_tile_ids.contains(&tile_id)
            || self.last_stable_tile_ids.contains(&tile_id)
        {
            return true;
        }

        let Some(viewport) = self.state.viewport() else {
            return false;
        };
        let camera = self.state.camera();
        let current_zoom = camera.lower_tile_zoom();
        if tile_id.z.abs_diff(current_zoom)
            > u32::from(self.cache_limits.max_zoom_distance_to_keep).saturating_add(1)
        {
            return false;
        }

        let rotation = viewport_rotation_trig(camera.bearing_radians());
        position_tile(camera, viewport, tile_id)
            .map(|tile| tile_intersects_viewport(&tile, viewport, rotation))
            .unwrap_or(false)
    }
}
