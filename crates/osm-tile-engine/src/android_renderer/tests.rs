use super::*;

fn tile(z: u32, x: u32, y: u32) -> TileId {
    TileId::new(z, x, y).unwrap()
}

fn request(id: TileId, generation: u64, priority: f32) -> TileLoadRequest {
    TileLoadRequest {
        id,
        metadata: TileRequestMetadata { generation },
        lane: TileRequestLane::VisibleCurrentZoom,
        plan_priority: TilePlanPriority::Visible,
        priority,
    }
}

#[test]
fn lru_cache_touch_does_not_grow_entries() {
    let mut cache = SizedLruCache::new(10);
    let id = tile(4, 8, 8);

    cache.insert(id, "tile", 1);
    cache.get_ref_touch(&id);
    cache.get_ref_touch(&id);

    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.current_size_bytes, 1);
}

#[test]
fn lru_cache_evicts_oldest_unprotected_tile() {
    let mut cache = SizedLruCache::new(2);
    let old = tile(4, 8, 8);
    let protected = tile(4, 9, 8);
    let recent = tile(4, 10, 8);

    cache.insert(old, "old", 1);
    cache.insert(protected, "protected", 1);
    cache.insert(recent, "recent", 1);
    cache.get_ref_touch(&recent);

    assert_eq!(cache.evict_one(&HashSet::from([protected])), Some(old));
    assert!(!cache.contains_key(&old));
    assert!(cache.contains_key(&protected));
    assert!(cache.contains_key(&recent));
}

#[test]
fn srgb_encode_color_matches_oetf() {
    let eps = 1e-9;
    // Endpoints: 0 -> 0, 1 -> 1 (OETF fixes both).
    let black = srgb_encode_color(wgpu::Color::BLACK);
    assert!((black.r - 0.0).abs() < eps);
    let white = srgb_encode_color(wgpu::Color {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    });
    assert!((white.r - 1.0).abs() < eps);

    // Mid value: exact expected from 1.055 * 0.5^(1/2.4) - 0.055.
    let mid = srgb_encode_color(wgpu::Color {
        r: 0.5,
        g: 0.5,
        b: 0.5,
        a: 1.0,
    });
    assert!((mid.r - 0.735_356_983_052_449_5).abs() < eps);

    // Continuity across the piecewise cutoff (0.0031308): the linear branch just
    // below and the power branch just above meet to well within 1e-6.
    let cutoff = 0.003_130_8;
    let below = srgb_encode_color(wgpu::Color {
        r: cutoff - 1e-9,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    });
    let above = srgb_encode_color(wgpu::Color {
        r: cutoff + 1e-9,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    });
    assert!((below.r - above.r).abs() < 1e-6);

    // Alpha passes through unchanged (hardware sRGB targets encode RGB only).
    let alpha = srgb_encode_color(wgpu::Color {
        r: 0.25,
        g: 0.5,
        b: 0.75,
        a: 0.37,
    });
    assert_eq!(alpha.a, 0.37);
}

#[test]
fn remember_drawn_tiles_keeps_recent_partial_history() {
    let (tx, _rx) = mpsc::channel();
    let mut worker = RendererWorker::new(
        RenderState::new(),
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );
    worker.last_stable_tile_ids = vec![tile(4, 9, 8), tile(4, 10, 8)];

    worker.remember_drawn_tiles(&[tile(4, 8, 8), tile(4, 9, 8)]);

    assert_eq!(
        worker.last_stable_tile_ids,
        vec![tile(4, 8, 8), tile(4, 9, 8), tile(4, 10, 8)]
    );
}

#[test]
fn remember_drawn_tiles_limits_recent_history() {
    let (tx, _rx) = mpsc::channel();
    let mut worker = RendererWorker::new(
        RenderState::new(),
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );
    let ids = (0..64).map(|x| tile(6, x, 20)).collect::<Vec<_>>();

    worker.remember_drawn_tiles(&ids);

    assert_eq!(worker.last_stable_tile_ids.len(), RECENT_TILE_HISTORY_LIMIT);
    assert_eq!(worker.last_stable_tile_ids[0], ids[0]);
}

#[test]
fn zoom_change_clears_stale_tile_history() {
    let (tx, _rx) = mpsc::channel();
    let mut worker = RendererWorker::new(
        RenderState::new(),
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );
    worker.last_visible_zoom = Some(4);
    worker.last_stable_tile_ids = vec![tile(4, 8, 8)];
    let visible_tiles = [osm_renderer::VisibleTile {
        id: tile(5, 16, 16),
        screen_x_px: 0.0,
        screen_y_px: 0.0,
        size_px: 256.0,
    }];

    worker.evict_far_zoom_layers(&visible_tiles);

    assert!(worker.last_stable_tile_ids.is_empty());
}

#[test]
fn stale_tiles_skip_current_visible_ids() {
    let (tx, _rx) = mpsc::channel();
    let mut state = RenderState::new();
    state
        .set_viewport(RenderViewport::new(512, 512, 1.0).unwrap())
        .unwrap();
    state
        .set_camera(MapCamera::new(0.0, 0.0, 4.0).unwrap())
        .unwrap();
    let mut worker = RendererWorker::new(
        state,
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );
    let visible = tile(4, 8, 8);
    worker.last_stable_tile_ids = vec![visible];

    let stale_tiles = worker.stale_tiles_for_current_camera(&HashSet::from([visible]));

    assert!(stale_tiles.is_empty());
}

#[test]
fn active_tile_keeps_newer_queued_request_for_later() {
    let id = tile(4, 8, 8);
    let mut scheduler = TileRequestScheduler::new();
    let mut active_fetches = HashSet::new();

    scheduler.retain_plan(4, HashSet::from([id]));
    scheduler.queue(request(id, 1, 4_000.0));
    let first = scheduler.pop_next(&active_fetches).unwrap();
    active_fetches.insert(first.id);

    scheduler.retain_plan(4, HashSet::from([id]));
    scheduler.queue(request(id, 2, 5_000.0));
    assert!(scheduler.pop_next(&active_fetches).is_none());

    active_fetches.remove(&id);
    // The fetch produced no tile, so the deferred duplicate is a real retry.
    scheduler.settle_completed_fetch(id, false);

    assert_eq!(
        scheduler
            .pop_next(&active_fetches)
            .unwrap()
            .metadata
            .generation,
        2
    );
}

#[test]
fn late_tile_is_kept_when_it_still_intersects_current_viewport() {
    let (tx, _rx) = mpsc::channel();
    let mut state = RenderState::new();
    state
        .set_viewport(RenderViewport::new(512, 512, 1.0).unwrap())
        .unwrap();
    state
        .set_camera(MapCamera::new(0.0, 0.0, 4.25).unwrap())
        .unwrap();
    let worker = RendererWorker::new(
        state,
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );

    assert!(worker.should_keep_late_tile(tile(3, 4, 4)));
    assert!(!worker.should_keep_late_tile(tile(8, 0, 0)));
}

// Review gap (headline fix of round 1 had no regression test): the pending
// bookkeeping must be cleared by EVERY arriving result — including one whose
// fetch was started under an older generation, and an error result. Pre-fix
// the three removes were gated on the generation matching, so a result that
// raced a plan bump left a phantom pending entry holding a prefetch_budget
// slot forever (the fling upload freeze).
#[test]
fn arriving_result_always_clears_pending_bookkeeping() {
    let make_worker = || {
        let (tx, _rx) = mpsc::channel();
        let mut state = RenderState::new();
        state
            .set_viewport(RenderViewport::new(512, 512, 1.0).unwrap())
            .unwrap();
        state
            .set_camera(MapCamera::new(0.0, 0.0, 4.0).unwrap())
            .unwrap();
        let mut worker = RendererWorker::new(
            state,
            tx,
            TileFormat::Raster,
            Arc::new(Mutex::new(TelemetrySnapshot::default())),
            PipelineTelemetry::new(),
            None,
        );
        // The tile is pending; the generation has moved on since dispatch.
        worker.pending_tile_loads.insert(tile(4, 8, 8));
        worker
            .pending_tile_priorities
            .insert(tile(4, 8, 8), TilePlanPriority::Visible);
        worker.request_generation = 7;
        worker
    };

    // Successful late result: pending cleared AND the tile kept.
    let id = tile(4, 8, 8);
    let mut ok_worker = make_worker();
    let raster = RasterTile {
        width: 1,
        height: 1,
        rgba: vec![0, 0, 0, 255],
    };
    ok_worker.handle_tile_loaded(
        id,
        Some(CpuTile::Raster(raster)),
        None,
        Duration::from_millis(1),
        Duration::from_millis(1),
    );
    assert!(
        !ok_worker.pending_tile_loads.contains(&id),
        "pending must be cleared regardless of the generation the fetch used"
    );
    assert!(!ok_worker.pending_tile_priorities.contains_key(&id));
    assert!(ok_worker.loaded_tiles.contains_key(&id));

    // Error result: pending cleared, nothing cached.
    let mut err_worker = make_worker();
    err_worker.handle_tile_loaded(
        id,
        None,
        Some("boom".to_string()),
        Duration::from_millis(1),
        Duration::from_millis(1),
    );
    assert!(
        !err_worker.pending_tile_loads.contains(&id),
        "an error result must free the slot too"
    );
    assert!(!err_worker.pending_tile_priorities.contains_key(&id));
    assert!(!err_worker.loaded_tiles.contains_key(&id));
    assert_eq!(err_worker.telemetry.tile_load_failures, 1);
}

// Fix 2 regression (treadmill): a generation bump alone must NOT refresh a
// pending tile (the old generation-stale branch re-emitted every pending
// tile on each bump); a genuine plan-priority improvement still does.
#[test]
fn refresh_ignores_generation_bump() {
    let (tx, _rx) = mpsc::channel();
    let mut worker = RendererWorker::new(
        RenderState::new(),
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );
    let id = tile(4, 8, 8);
    worker.pending_tile_loads.insert(id);
    worker.pending_tile_priorities
        .insert(id, TilePlanPriority::Fallback);
    // Bump the generation past the one the pending request was sent with.
    worker.request_generation = 3;

    assert!(
        !worker.should_refresh_pending_tile(id, TilePlanPriority::Fallback),
        "a generation bump alone must not trigger a refresh"
    );
    assert!(
        worker.should_refresh_pending_tile(id, TilePlanPriority::Visible),
        "an improved plan priority must still trigger a refresh"
    );
}

// Fix 1 regression: the request generation must bump only when the integer
// visible-tile SET changes, not on every camera delta. Pre-fix,
// apply_pending_camera bumped the generation on every camera change, which
// re-emitted every still-pending tile each frame during a continuous
// pinch/pan (scheduler request-storm). Here several distinct sub-tile pans
// that keep the integer visible set fixed must produce NO extra bump, while a
// camera move that changes the visible set must bump exactly once.
#[test]
fn generation_bumps_only_when_integer_visible_set_changes() {
    // Keep the tile-request receiver alive so ensure_planned_tiles' sends
    // during render_frame don't fail on a closed channel.
    let (tx, _rx) = mpsc::channel();
    let mut state = RenderState::new();
    state
        .layers_mut()
        .add_or_replace(MapLayer::Tile(TileLayer::new(
            LayerId::new(DEFAULT_TILE_LAYER_ID).unwrap(),
            "http://example.invalid/{z}/{x}/{y}.png",
            0,
        )))
        .unwrap();
    state
        .set_viewport(RenderViewport::new(512, 512, 1.0).unwrap())
        .unwrap();
    // Center well inside a single z4 tile in both axes (equator/prime-meridian
    // sit on tile boundaries, where a sub-tile pan could legitimately flip the
    // edge set); the tiny pans below stay inside this tile.
    state
        .set_camera(MapCamera::new(40.0, 5.0, 4.0).unwrap())
        .unwrap();
    let mut worker = RendererWorker::new(
        state,
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );

    // First planned frame establishes the baseline visible set → one bump.
    worker.render_frame();
    let gen_after_first = worker.request_generation;
    assert!(
        gen_after_first > 0,
        "first frame with a visible set must bump the generation once"
    );

    // Distinct sub-tile pans at the same integer zoom: the integer visible set
    // is unchanged, so the generation must not move. Pre-fix each of these
    // bumped the generation in apply_pending_camera.
    for (dlat, dlon) in [(0.001, 0.001), (-0.001, 0.002), (0.002, -0.001)] {
        worker.pending_camera = Some(MapCamera::new(40.0 + dlat, 5.0 + dlon, 4.0).unwrap());
        worker.apply_pending_camera();
        worker.render_frame();
    }
    assert_eq!(
        worker.request_generation, gen_after_first,
        "sub-tile pans keep the integer visible set fixed → no extra generation bumps"
    );

    // A camera move to a far region changes the visible set → exactly one bump.
    worker.pending_camera = Some(MapCamera::new(-30.0, 150.0, 4.0).unwrap());
    worker.apply_pending_camera();
    worker.render_frame();
    assert_eq!(
        worker.request_generation,
        gen_after_first + 1,
        "a real visible-set change must bump the generation exactly once"
    );
}

/// A moving worker whose visible set alone (6x6 z6 tiles) far exceeds the
/// moving prefetch budget (12), so the general fetch slots are always
/// oversubscribed and would never reach a Fallback candidate on their own.
/// The just-applied camera marks the worker as moving (camera_motion
/// freshness), which both plans Fallback parents and arms the slot reserve.
fn oversubscribed_moving_worker() -> (RendererWorker, mpsc::Receiver<TileLoaderRequest>) {
    let (tx, rx) = mpsc::channel();
    let mut state = RenderState::new();
    state
        .layers_mut()
        .add_or_replace(MapLayer::Tile(TileLayer::new(
            LayerId::new(DEFAULT_TILE_LAYER_ID).unwrap(),
            "http://example.invalid/{z}/{x}/{y}.png",
            0,
        )))
        .unwrap();
    state
        .set_viewport(RenderViewport::new(1280, 1280, 1.0).unwrap())
        .unwrap();
    state
        .set_camera(MapCamera::new(40.0, 5.0, 6.0).unwrap())
        .unwrap();
    let mut worker = RendererWorker::new(
        state,
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    );
    worker.pending_camera = Some(MapCamera::new(40.2, 5.2, 6.0).unwrap());
    worker.apply_pending_camera();
    assert!(worker.camera_is_moving());
    (worker, rx)
}

// Fix 2 regression (Fallback slot starvation): during motion, with more
// undersupplied Visible tiles than general fetch slots, the reserved
// Fallback quota must still dispatch parent requests — pre-fix the
// Visible-first ordering consumed every slot and parents were never
// requested (1-7 Fallback loads per 20s fling).
#[test]
fn moving_frame_dispatches_fallback_requests() {
    let (mut worker, rx) = oversubscribed_moving_worker();
    worker.render_frame();

    let mut fallback_loads = 0_usize;
    let mut visible_loads = 0_usize;
    while let Ok(request) = rx.try_recv() {
        if let TileLoaderRequest::Load(load) = request {
            match load.plan_priority {
                TilePlanPriority::Fallback => fallback_loads += 1,
                TilePlanPriority::Visible => visible_loads += 1,
                _ => {}
            }
        }
    }
    assert!(
        fallback_loads >= 1,
        "a moving frame must dispatch Fallback parent requests via the reserve, got {fallback_loads}"
    );
    assert!(
        visible_loads >= 1,
        "the general slots must still serve Visible tiles, got {visible_loads}"
    );
}

// Review regression (saturated pipeline): with the pipeline nearly full the
// Fallback reserve must not swallow the last free slot. Pre-fix the reserve
// was clamped by `min(available_slots)`, so at available_slots <= 3 (the
// steady state during a fling) `general_slots` fell to 0 and NO Visible tile
// was requested — the case `moving_frame_dispatches_fallback_requests` misses
// because it starts from an empty pending set (12 free slots).
#[test]
fn saturated_slots_still_serve_visible_tiles() {
    let (mut worker, rx) = oversubscribed_moving_worker();
    // First frame fills the in-flight budget; the visible set (>=36 z6 tiles)
    // far exceeds it, so plenty of Visible candidates stay unrequested.
    worker.render_frame();
    let budget = worker.prefetch_budget();
    assert_eq!(worker.pending_tile_loads.len(), budget);

    // Free exactly one slot: available_slots = 1, the case where the old
    // reserve took everything.
    let pending_before: HashSet<TileId> = worker
        .pending_tile_loads
        .iter()
        .copied()
        .take(budget - 1)
        .collect();
    worker.pending_tile_loads = pending_before.clone();
    worker
        .pending_tile_priorities
        .retain(|tile_id, _| pending_before.contains(tile_id));
    while rx.try_recv().is_ok() {}

    worker.render_frame();

    // Only genuinely new dispatches count; a re-emit for an already-pending
    // tile consumes no slot.
    let mut new_visible = 0_usize;
    let mut new_total = 0_usize;
    while let Ok(request) = rx.try_recv() {
        if let TileLoaderRequest::Load(load) = request
            && !pending_before.contains(&load.id)
        {
            new_total += 1;
            if load.plan_priority == TilePlanPriority::Visible {
                new_visible += 1;
            }
        }
    }
    assert_eq!(
        new_total, 1,
        "the single free slot must dispatch exactly one new request"
    );
    assert_eq!(
        new_visible, 1,
        "the last free slot belongs to the general (Visible) lane, not the Fallback reserve"
    );
}

// Review regression (upload ceiling): the Fallback lane is a carve-out, not
// an addition. Pre-fix the frame could upload 4 general + 2 Fallback = 6
// tiles (~5.4ms), and the general lane at rest silently fell from 4 to 2
// because the urgent floor no longer covered Visible.
#[test]
fn upload_lanes_keep_one_frame_ceiling() {
    for budget in [MOVING_UPLOADS_PER_FRAME, IDLE_UPLOADS_PER_FRAME] {
        let (general, fallback) = upload_lanes(budget, false);
        assert_eq!(
            (general, fallback),
            (URGENT_UPLOADS_PER_FRAME, 0),
            "with no parent waiting the general lane keeps the whole ceiling"
        );

        let (general, fallback) = upload_lanes(budget, true);
        assert_eq!(
            fallback, FALLBACK_UPLOADS_PER_FRAME,
            "a waiting parent must get its guaranteed lane"
        );
        assert!(
            general >= URGENT_UPLOADS_PER_FRAME / 2,
            "the carve-out must never take more than half the ceiling"
        );
        assert_eq!(
            general + fallback,
            URGENT_UPLOADS_PER_FRAME,
            "the frame ceiling must not grow when the lane is armed"
        );
    }
}

// --- Marker commands + `markers_dirty` gate (AC-25) --------------------

#[cfg(feature = "marker-render")]
fn marker_worker() -> RendererWorker {
    // The tile-request receiver is intentionally leaked so the worker's
    // sender stays live for the worker's lifetime; these tests never send
    // tile requests, so nothing is lost by not draining it.
    let (tx, rx) = mpsc::channel();
    std::mem::forget(rx);
    RendererWorker::new(
        RenderState::new(),
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        None,
    )
}

#[cfg(feature = "marker-render")]
fn test_marker(id: MarkerId) -> Marker {
    use osm_core::GeoPoint;
    use osm_renderer::MarkerOptions;
    Marker::new(
        id,
        GeoPoint::new(53.9, 27.56).unwrap(),
        MarkerOptions::default(),
    )
    .unwrap()
}

#[cfg(feature = "marker-render")]
fn test_marker_at(id: MarkerId, lat: f64, lon: f64) -> Marker {
    use osm_core::GeoPoint;
    use osm_renderer::MarkerOptions;
    Marker::new(id, GeoPoint::new(lat, lon).unwrap(), MarkerOptions::default()).unwrap()
}

// z0 world-pixel position of a geo point, for asserting instance offsets.
#[cfg(feature = "marker-render")]
fn z0_of(lat: f64, lon: f64) -> (f64, f64) {
    use osm_renderer::{GeoPoint, MapProjection};
    MapProjection::WebMercator
        .project_to_world_pixels(GeoPoint::new(lat, lon).unwrap(), 0)
        .unwrap()
}

// Test shim: run the full rebuild and take just the ordered instance list, so
// the Phase-B assertions stay unchanged after `build_marker_instances` grew a
// `MarkerBuildOutput` return. Default (enabled) config — the instance output is
// identical regardless of the animation flag.
#[cfg(feature = "marker-render")]
fn build_instances(
    state: &RenderState,
    origin: (f64, f64),
) -> Vec<crate::marker_render::MarkerInstance> {
    crate::marker_render::build_marker_instances(
        state,
        origin,
        &ClusterAnimationConfig::default(),
    )
    .instances
}

#[cfg(feature = "marker-render")]
#[test]
fn upsert_markers_command_arms_dirty_and_bumps_generation() {
    let mut worker = marker_worker();
    assert!(!worker.markers_dirty);
    let gen_before = worker.state.markers().generation();

    worker.apply_upsert_markers(vec![test_marker(1), test_marker(2)]);

    assert!(worker.markers_dirty, "a marker command must arm the gate");
    assert!(
        worker.state.markers().generation() > gen_before,
        "upsert must bump the store generation"
    );
    assert_eq!(worker.state.markers().len(), 2);
}

#[cfg(feature = "marker-render")]
#[test]
fn select_command_arms_markers_dirty() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1)]);
    // Consume the upsert's dirtiness so the select is measured in isolation.
    assert!(worker.take_markers_dirty());
    assert!(!worker.markers_dirty);

    worker.apply_select(1, true);

    assert!(worker.markers_dirty);
    assert!(worker.state.markers().is_selected(1));
}

#[cfg(feature = "marker-render")]
#[test]
fn toggle_marker_selection_flips_store_state_and_arms_dirty() {
    // The command reads the authoritative store and flips it, so a first tap
    // selects and a second deselects; each real change arms the rebuild gate.
    // (The full command→worker channel is exercised manually in the desktop
    // example; this drives the worker's apply method directly.)
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1)]);
    assert!(worker.take_markers_dirty());
    assert!(!worker.state.markers().is_selected(1));

    worker.apply_toggle_marker_selection(1);
    assert!(worker.state.markers().is_selected(1), "first toggle selects");
    assert!(worker.markers_dirty);
    assert!(worker.take_markers_dirty());

    worker.apply_toggle_marker_selection(1);
    assert!(
        !worker.state.markers().is_selected(1),
        "second toggle deselects"
    );
    assert!(worker.markers_dirty);
}

#[cfg(feature = "marker-render")]
#[test]
fn remove_markers_drops_from_store_and_arms_dirty() {
    // `apply_remove_markers` removes the named ids, leaves the rest, and bumps the
    // store generation (arming exactly one rebuild). Unknown ids are skipped.
    // (The command→worker channel is exercised manually in the desktop example.)
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1), test_marker(2), test_marker(3)]);
    assert!(worker.take_markers_dirty());
    let gen_before = worker.state.markers().generation();

    worker.apply_remove_markers(vec![2, 99]); // 99 is unknown → skipped

    assert!(worker.state.markers().get(2).is_none(), "id 2 removed");
    assert!(worker.state.markers().get(1).is_some(), "id 1 kept");
    assert!(worker.state.markers().get(3).is_some(), "id 3 kept");
    assert_eq!(worker.state.markers().len(), 2);
    assert!(
        worker.state.markers().generation() > gen_before,
        "a real removal bumps the store generation"
    );
    assert!(worker.markers_dirty, "removal arms the rebuild gate");
}

// A marker with an explicit per-marker feed-interpolation override.
#[cfg(feature = "marker-render")]
fn test_marker_interp(id: MarkerId, lat: f64, lon: f64, interpolate: Option<bool>) -> Marker {
    use osm_core::GeoPoint;
    use osm_renderer::MarkerOptions;
    Marker::new(
        id,
        GeoPoint::new(lat, lon).unwrap(),
        MarkerOptions {
            interpolate,
            ..MarkerOptions::default()
        },
    )
    .unwrap()
}

#[cfg(feature = "marker-render")]
#[test]
fn feed_interpolation_global_enabled_seeds_tween_and_store_targets() {
    // With the global config enabled, a position update seeds a feed tween from the
    // marker's OLD projected position to the NEW one, and the store holds the target.
    let mut worker = marker_worker();
    worker.marker_interp_config = MarkerInterpolationConfig {
        enabled: true,
        duration_ms: 1000,
    };
    worker.apply_upsert_markers(vec![test_marker_at(1, 10.0, 20.0)]);
    assert!(worker.take_markers_dirty());
    assert!(worker.feed_tweens.is_empty());

    worker.apply_set_marker_position(1, 11.0, 21.0);

    let tween = worker.feed_tweens.get(&1).expect("feed tween seeded");
    assert_eq!(tween.from_z0, z0_of(10.0, 20.0), "from = old projected pos");
    assert_eq!(tween.to_z0, z0_of(11.0, 21.0), "to = new projected pos");
    let marker = worker.state.markers().get(1).unwrap();
    assert_eq!(
        (marker.lat, marker.lon),
        (11.0, 21.0),
        "store is always the target (truth)"
    );
}

#[cfg(feature = "marker-render")]
#[test]
fn feed_interpolation_global_disabled_teleports() {
    // Default config (disabled) → no tween, the store teleports (today's behavior).
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker_at(1, 10.0, 20.0)]);
    assert!(worker.take_markers_dirty());

    worker.apply_set_marker_position(1, 11.0, 21.0);

    assert!(worker.feed_tweens.is_empty(), "disabled → no feed tween");
    let marker = worker.state.markers().get(1).unwrap();
    assert_eq!((marker.lat, marker.lon), (11.0, 21.0));
}

#[cfg(feature = "marker-render")]
#[test]
fn feed_interpolation_per_marker_override_wins_over_global() {
    // Per-marker `Some(false)` suppresses a tween even with the global on;
    // `Some(true)` seeds one even with the global off.
    let mut worker = marker_worker();
    worker.marker_interp_config = MarkerInterpolationConfig {
        enabled: true,
        duration_ms: 1000,
    };
    worker.apply_upsert_markers(vec![test_marker_interp(1, 10.0, 20.0, Some(false))]);
    assert!(worker.take_markers_dirty());
    worker.apply_set_marker_position(1, 11.0, 21.0);
    assert!(
        worker.feed_tweens.is_empty(),
        "per-marker Some(false) overrides global-on"
    );

    // Fresh worker: global OFF, per-marker Some(true) → tween.
    let mut worker = marker_worker();
    assert!(!worker.marker_interp_config.enabled);
    worker.apply_upsert_markers(vec![test_marker_interp(2, 10.0, 20.0, Some(true))]);
    assert!(worker.take_markers_dirty());
    worker.apply_set_marker_position(2, 12.0, 22.0);
    assert!(
        worker.feed_tweens.contains_key(&2),
        "per-marker Some(true) overrides global-off"
    );
}

#[cfg(feature = "marker-render")]
#[test]
fn feed_tweens_dropped_on_remove_and_clear() {
    // Guards the #1 redraw-leak: a feed tween for a removed/cleared marker must not
    // survive (it would ghost the marker AND pump redraws forever).
    let mut worker = marker_worker();
    worker.marker_interp_config = MarkerInterpolationConfig {
        enabled: true,
        duration_ms: 1000,
    };
    worker.apply_upsert_markers(vec![test_marker_at(1, 10.0, 20.0), test_marker_at(2, 30.0, 40.0)]);
    assert!(worker.take_markers_dirty());
    worker.apply_set_marker_positions(vec![(1, 11.0, 21.0), (2, 31.0, 41.0)]);
    assert!(worker.feed_tweens.contains_key(&1) && worker.feed_tweens.contains_key(&2));

    worker.apply_remove_markers(vec![1]);
    assert!(!worker.feed_tweens.contains_key(&1), "removed id's tween dropped");
    assert!(worker.feed_tweens.contains_key(&2), "other tween kept");

    worker.apply_clear_markers();
    assert!(worker.feed_tweens.is_empty(), "clear drops all feed tweens");
}

#[cfg(feature = "marker-render")]
#[test]
fn feed_tween_dropped_on_upsert() {
    // Re-upserting a marker replaces its position immediately, so a live feed glide
    // for that id must be dropped (else it would keep gliding to the stale target and
    // overwrite the upserted position).
    let mut worker = marker_worker();
    worker.marker_interp_config = MarkerInterpolationConfig {
        enabled: true,
        duration_ms: 1000,
    };
    worker.apply_upsert_markers(vec![test_marker_at(1, 10.0, 20.0)]);
    assert!(worker.take_markers_dirty());
    worker.apply_set_marker_position(1, 11.0, 21.0);
    assert!(worker.feed_tweens.contains_key(&1), "glide seeded");

    worker.apply_upsert_markers(vec![test_marker_at(1, 50.0, 60.0)]);

    assert!(
        !worker.feed_tweens.contains_key(&1),
        "upsert drops the stale feed tween"
    );
    let marker = worker.state.markers().get(1).unwrap();
    assert_eq!((marker.lat, marker.lon), (50.0, 60.0), "upsert wins immediately");
}

#[cfg(feature = "marker-render")]
#[test]
fn transition_flag_is_published_and_suppresses_hit_test() {
    // `hit_test_at` declines while `PublishedHitState::transition_active` is set. It
    // is fed by `publish_hit_state` mirroring the worker's flag (raised at a
    // transition seed, cleared by the settle rebuild's commit). Driving a real
    // ~250ms tween in a unit test is impractical (needs a GPU surface + wall clock),
    // so this asserts that publish path directly; the full seed→settle→hit_test_at
    // wiring is exercised manually in the desktop example.
    let hit_state = Arc::new(Mutex::new(PublishedHitState {
        model: Arc::new(HitModelSnapshot::new()),
        camera: MapCamera::new(0.0, 0.0, 2.0).unwrap(),
        viewport: Some(RenderViewport::new(256, 256, 1.0).unwrap()),
        transition_active: false,
    }));
    let (tx, rx) = mpsc::channel();
    std::mem::forget(rx);
    let mut worker = RendererWorker::new(
        RenderState::new(),
        tx,
        TileFormat::Raster,
        Arc::new(Mutex::new(TelemetrySnapshot::default())),
        PipelineTelemetry::new(),
        Some(hit_state.clone()),
    );

    // Seed → the flag is published true (hit_test_at's guard would return None).
    worker.transition_active = true;
    worker.publish_hit_state();
    assert!(
        hit_state.lock().unwrap().transition_active,
        "an active transition must be published so hit_test_at declines"
    );
    let model_at_seed = Arc::as_ptr(&hit_state.lock().unwrap().model);

    // A camera-only refresh mid-tween must NOT clear the flag or swap the model —
    // even though the worker flag might momentarily be false between tween-complete
    // and the settle rebuild. It updates only the transform. (Regression guard for
    // the pre-settle wrong-hit race.)
    worker.transition_active = false; // simulate advance_animations' settle flip
    worker
        .state
        .set_camera(MapCamera::new(1.0, 2.0, 3.0).unwrap())
        .unwrap();
    worker.refresh_published_camera_viewport();
    {
        let published = hit_state.lock().unwrap();
        assert!(
            published.transition_active,
            "camera-only refresh must leave transition_active as last published"
        );
        assert_eq!(
            Arc::as_ptr(&published.model),
            model_at_seed,
            "camera-only refresh must not swap the model"
        );
        assert_eq!(published.camera, MapCamera::new(1.0, 2.0, 3.0).unwrap());
    }

    // Settle rebuild → the flag is published false again, atomically with the model.
    worker.publish_hit_state();
    assert!(!hit_state.lock().unwrap().transition_active);
}

#[cfg(feature = "marker-render")]
#[test]
fn unrelated_camera_change_leaves_markers_clean() {
    let mut worker = marker_worker();

    // A camera update is the archetypal unrelated command: no marker-store
    // mutation, no direct arm — the marker gate must stay clear.
    worker
        .state
        .set_camera(MapCamera::new(0.0, 10.0, 4.0).unwrap())
        .unwrap();

    assert!(!worker.markers_dirty);
    assert!(
        !worker.take_markers_dirty(),
        "an unrelated command must not arm the marker gate"
    );
}

#[cfg(feature = "marker-render")]
#[test]
fn set_marker_layer_command_arms_dirty_without_store_bump() {
    let mut worker = marker_worker();
    let gen_before = worker.state.markers().generation();

    worker.apply_set_marker_layer(MarkerLayer::new(LayerId::new("pins").unwrap(), 0));

    // A layer change does not touch the marker-store generation...
    assert_eq!(worker.state.markers().generation(), gen_before);
    // ...so the direct command-arm arm is what the gate relies on here.
    assert!(worker.markers_dirty);
    assert!(worker.take_markers_dirty());
}

#[cfg(feature = "marker-render")]
#[test]
fn direct_store_mutation_flips_dirty_via_generation_delta() {
    let mut worker = marker_worker();
    assert!(!worker.take_markers_dirty());

    // Bypass the command arms entirely: mutate the store straight through
    // `markers_mut()`. The direct flag is NOT set — only the generation bumps.
    worker.state.markers_mut().upsert(test_marker(1));
    assert!(
        !worker.markers_dirty,
        "a direct mutation does not touch the flag field"
    );

    // The generation-delta derivation catches the bypass...
    assert!(worker.take_markers_dirty());
    // ...and consumes it exactly once — the next unrelated frame is clean.
    assert!(!worker.take_markers_dirty());
}

// AC-25: the marker instance buffer is rebuilt ONLY on a marker change; an
// unrelated frame performs zero rebuilds. Tested at the worker with `gpu: None`
// — the rebuild DECISION (`take_markers_dirty`) is pure and needs no device.
#[cfg(feature = "marker-render")]
#[test]
fn unrelated_frames_cause_zero_marker_rebuilds() {
    let mut worker = marker_worker();

    // N unrelated frames over an empty store: zero rebuilds.
    for _ in 0..8 {
        worker.prepare_marker_instances();
    }
    assert_eq!(worker.marker_rebuild_count, 0);

    // One marker command → exactly one rebuild on the next frame.
    worker.apply_upsert_markers(vec![test_marker(1), test_marker(2)]);
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 1);

    // Further unrelated frames → still one (no camera-driven re-rebuild).
    for _ in 0..8 {
        worker.prepare_marker_instances();
    }
    assert_eq!(worker.marker_rebuild_count, 1);

    // A selection change is a marker change → exactly one more rebuild.
    worker.apply_select(1, true);
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 2);
}

// AC-25 × AC-27: layer-level gating is CPU-side and rebuilds the instance
// buffer, but a camera/zoom-only move never does (per-marker zoom visibility
// is the shader's job). Worker-level, `gpu: None` — the rebuild decision is
// pure.
#[cfg(feature = "marker-render")]
#[test]
fn layer_change_rebuilds_but_camera_zoom_does_not() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1)]);
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 1);

    // Camera/zoom-only changes: zero further rebuilds.
    for zoom in [3.0, 6.0, 9.0] {
        worker
            .state
            .set_camera(MapCamera::new(0.0, 0.0, zoom).unwrap())
            .unwrap();
        worker.prepare_marker_instances();
    }
    assert_eq!(
        worker.marker_rebuild_count, 1,
        "a camera/zoom-only change must not rebuild the instance buffer"
    );

    // A marker-layer change (new filter/visibility) → exactly one rebuild.
    worker.apply_set_marker_layer(MarkerLayer::new(LayerId::new("pins").unwrap(), 0));
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 2,
        "a layer change triggers exactly one rebuild"
    );
}

// --- T-7: AC-25-safe snapped-zoom cluster-recompute trigger ------------
//
// Clustering output depends on the snapped integer zoom (T-6 projects to
// world-px at `lower_tile_zoom()`), so a snapped crossing while a layer
// actually clusters at that zoom must arm exactly one rebuild — and nothing
// else may (AC-25). All worker-level with `gpu: None` (the rebuild DECISION is
// pure). Each test first establishes a baseline rebuild + consumes its
// dirtiness, then measures the zoom/pan crossing in isolation.

// A visible marker layer with clustering enabled. `cluster_max_zoom` sets the
// cluster's own `max_zoom` (the zoom at/above which clustering stops); the
// layer's own range stays full (0..=30) and visible so the gate is driven by
// the cluster `max_zoom` unless a test mutates the returned layer.
#[cfg(feature = "marker-render")]
fn clustering_layer(cluster_max_zoom: u32) -> MarkerLayer {
    let mut layer = MarkerLayer::new(LayerId::new("pins").unwrap(), 0);
    layer.cluster = Some(osm_renderer::ClusterOptions {
        max_zoom: cluster_max_zoom,
        ..osm_renderer::ClusterOptions::default()
    });
    layer
}

// A marker of the given `kind` so a `MarkerFilter::ByKind` layer claims it (used by the
// mixed-direction two-layer test, where each layer owns a distinct marker kind).
#[cfg(feature = "marker-render")]
fn test_marker_kind(id: MarkerId, lat: f64, lon: f64, kind: &str) -> Marker {
    use osm_core::GeoPoint;
    use osm_renderer::MarkerOptions;
    Marker::new(
        id,
        GeoPoint::new(lat, lon).unwrap(),
        MarkerOptions {
            kind: kind.to_owned(),
            ..MarkerOptions::default()
        },
    )
    .unwrap()
}

// A clustering layer with its own id / z_index / `ByKind` filter / cluster `max_zoom`, so
// two of them each own a disjoint marker set (first-match-wins by kind) in one build.
#[cfg(feature = "marker-render")]
fn kind_clustering_layer(id: &str, z_index: i32, kind: &str, cluster_max_zoom: u32) -> MarkerLayer {
    let mut layer = MarkerLayer::new(LayerId::new(id).unwrap(), z_index);
    layer.filter =
        osm_renderer::MarkerFilter::ByKind(std::collections::BTreeSet::from([kind.to_owned()]));
    layer.cluster = Some(osm_renderer::ClusterOptions {
        max_zoom: cluster_max_zoom,
        ..osm_renderer::ClusterOptions::default()
    });
    layer
}

// Set the camera at `zoom` keeping lat/lon fixed at (0,0) so a zoom change
// never moves the z0 origin (no floating-origin rebase interference — its
// budget is 2^21 px and unreachable at these zooms anyway).
#[cfg(feature = "marker-render")]
fn set_zoom(worker: &mut RendererWorker, zoom: f64) {
    worker
        .state
        .set_camera(MapCamera::new(0.0, 0.0, zoom).unwrap())
        .unwrap();
}

// Build a worker with a clustering layer + two markers, camera at zoom 4, and
// one baseline rebuild already consumed (so `last_cluster_zoom == Some(4)` and
// the gate is clean). Returns the worker ready to measure a crossing.
#[cfg(feature = "marker-render")]
fn clustered_baseline_worker(layer: MarkerLayer) -> RendererWorker {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(layer);
    worker.apply_upsert_markers(vec![test_marker(1), test_marker(2)]);
    set_zoom(&mut worker, 4.0);
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 1, "baseline rebuild");
    worker
}

// --- Phase C foundation: slot map + retained grouping (T-1 / T-2) -------

// PC-4: the tweenable slot map is built from `SlotOwner::Marker(..)` entries
// only, so clustered members (which live in a Rep slot) are excluded by
// construction — a member's id never resolves to the rep's slot.
#[cfg(feature = "marker-render")]
#[test]
fn slot_map_excludes_reps() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    // 10 co-located markers → one cluster rep; one far marker → a singleton.
    let mut markers: Vec<Marker> =
        (1..=10).map(|id| test_marker_at(id, 53.9, 27.56)).collect();
    markers.push(test_marker_at(99, 0.0, 0.0));
    worker.apply_upsert_markers(markers);
    set_zoom(&mut worker, 4.0);
    worker.prepare_marker_instances();

    assert!(
        worker.slot_map.contains_key(&99),
        "the far singleton is a real, tween-addressable marker slot"
    );
    for member in 1..=10u64 {
        assert!(
            !worker.slot_map.contains_key(&member),
            "clustered member {member} lives in a Rep slot — never a slot-map key"
        );
    }
    assert_eq!(
        worker.slot_map.len(),
        1,
        "only the singleton is tween-addressable; the rep is excluded"
    );
}

// PC-4: the slot map is re-derived from the new id-order on every full rebuild,
// so a re-sort (a latitude-rank change) never leaves a stale slot index.
#[cfg(feature = "marker-render")]
#[test]
fn slot_map_rederived_after_rebuild() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![
        test_marker_at(1, 10.0, 10.0),
        test_marker_at(2, 60.0, 10.0),
        test_marker_at(3, 35.0, 10.0),
    ]);
    worker.prepare_marker_instances();
    // AC-29 order is ascending Web-Mercator y = descending latitude: 2(60)→slot0,
    // 3(35)→slot1, 1(10)→slot2.
    assert_eq!(worker.slot_map.get(&2), Some(&0));
    assert_eq!(worker.slot_map.get(&3), Some(&1));
    assert_eq!(worker.slot_map.get(&1), Some(&2));

    // Move marker 1 to the highest latitude → it re-sorts to slot 0.
    worker.apply_set_marker_position(1, 80.0, 10.0);
    worker.prepare_marker_instances();
    assert_eq!(
        worker.slot_map.get(&1),
        Some(&0),
        "slot map re-derived from the new id-order after the rebuild"
    );
    assert_eq!(worker.slot_map.len(), 3);
}

// PC-3 foundation: with animations enabled (default), a clustered rebuild retains
// the per-layer multi-member grouping snapshot on the worker (the diff input).
#[cfg(feature = "marker-render")]
#[test]
fn prev_grouping_retained_after_clustered_rebuild() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers(
        (1..=5).map(|id| test_marker_at(id, 53.9, 27.56)).collect(),
    );
    set_zoom(&mut worker, 4.0);
    worker.prepare_marker_instances();

    let grouping = worker
        .prev_grouping
        .as_ref()
        .expect("enabled config retains the grouping snapshot");
    assert_eq!(grouping.len(), 1, "one clustered layer with a multi-member group");
    assert_eq!(grouping[0].groups[0].member_ids.len(), 5);
}

// (a) Pan at a fixed snapped zoom → snapped unchanged → 0 further rebuilds,
// even with clustering active.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_pan_only_causes_zero_rebuilds() {
    let mut worker = clustered_baseline_worker(clustering_layer(16));

    // Pan (change lon) but keep zoom 4.0 → snapped stays 4.
    worker
        .state
        .set_camera(MapCamera::new(0.0, 5.0, 4.0).unwrap())
        .unwrap();
    worker.prepare_marker_instances();

    assert_eq!(
        worker.marker_rebuild_count, 1,
        "a pan at fixed snapped zoom must not re-cluster"
    );
}

// (b) Sub-integer zoom that stays within one integer (4.2, 4.8 → snapped 4) →
// 0 further rebuilds.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_sub_integer_zoom_causes_zero_rebuilds() {
    let mut worker = clustered_baseline_worker(clustering_layer(16));

    for zoom in [4.2, 4.8, 4.999] {
        set_zoom(&mut worker, zoom);
        worker.prepare_marker_instances();
    }

    assert_eq!(
        worker.marker_rebuild_count, 1,
        "sub-integer zoom within one integer must not re-cluster"
    );
}

// (c) Zoom across an integer with NO clustering layer present → 0 rebuilds.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_zoom_crossing_without_clustering_layer_causes_zero_rebuilds() {
    // Plain layer, `cluster: None`.
    let mut worker =
        clustered_baseline_worker(MarkerLayer::new(LayerId::new("pins").unwrap(), 0));

    set_zoom(&mut worker, 5.0);
    worker.prepare_marker_instances();

    assert_eq!(
        worker.marker_rebuild_count, 1,
        "a crossing with no clustering layer must not re-cluster"
    );
}

// (d) Zoom across an integer while the ONLY clustering layer's cluster
// `max_zoom` is below both zooms (snapped > opts.max_zoom at both) → 0.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_zoom_crossing_above_cluster_max_zoom_causes_zero_rebuilds() {
    // cluster max_zoom = 3; crossing 4 → 5 is above it at both ends.
    let mut worker = clustered_baseline_worker(clustering_layer(3));

    set_zoom(&mut worker, 5.0);
    worker.prepare_marker_instances();

    assert_eq!(
        worker.marker_rebuild_count, 1,
        "a crossing above the cluster max_zoom must not re-cluster"
    );
}

// (e) Zoom across an integer while the only clustering layer is hidden
// (`visible=false`), OR snapped is outside the layer's own zoom range → 0.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_zoom_crossing_hidden_or_out_of_range_layer_causes_zero_rebuilds() {
    // Hidden layer.
    let mut hidden = clustering_layer(16);
    hidden.common.visible = false;
    let mut worker = clustered_baseline_worker(hidden);
    set_zoom(&mut worker, 5.0);
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 1,
        "a crossing under a hidden clustering layer must not re-cluster"
    );

    // Layer whose own zoom range (10..=30) excludes the crossed zooms 4 and 5.
    let mut out_of_range = clustering_layer(16);
    out_of_range.min_zoom = 10;
    let mut worker = clustered_baseline_worker(out_of_range);
    set_zoom(&mut worker, 5.0);
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 1,
        "a crossing outside the layer's own zoom range must not re-cluster"
    );
}

// (f) Zoom across an integer with clustering active → exactly 1 rebuild.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_zoom_crossing_with_clustering_active_causes_one_rebuild() {
    let mut worker = clustered_baseline_worker(clustering_layer(16));

    // Cross 4 → 5: clustering is active at snapped 5, and it differs from the
    // recorded `last_cluster_zoom` (4) → exactly one recompute.
    set_zoom(&mut worker, 5.0);
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 2,
        "a snapped crossing with clustering active re-clusters exactly once"
    );

    // A steady frame at the same snapped zoom does not re-cluster again.
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 2,
        "the recorded cluster zoom prevents a double rebuild"
    );
}

// (g) Fast multi-level zoom coalesced into one camera step (4 → 10 in one set)
// with clustering active → exactly 1 rebuild (the compare sees the already
// coalesced camera).
#[cfg(feature = "marker-render")]
#[test]
fn cluster_fast_multi_level_zoom_coalesces_to_one_rebuild() {
    let mut worker = clustered_baseline_worker(clustering_layer(16));

    // Jump multiple integer levels in ONE camera update, then a single frame.
    set_zoom(&mut worker, 10.0);
    worker.prepare_marker_instances();

    assert_eq!(
        worker.marker_rebuild_count, 2,
        "a fast multi-level zoom coalesces to exactly one recompute"
    );
}

// (h) Zoom OUT of the clustering band: a clustered buffer built inside the band
// must be rebuilt (de-clustered) when the snapped zoom crosses ABOVE the
// cluster's `max_zoom`, even though clustering is inactive at the new zoom —
// otherwise stale cluster reps persist above the band (AC-14 regression). The
// `buffer_is_clustered` flag arms this crossing; exactly one de-cluster rebuild,
// then zero further at the new steady zoom.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_zoom_out_of_band_causes_one_decluster_rebuild() {
    // Baseline: clustered buffer at snapped 4, cluster max_zoom 16.
    let mut worker = clustered_baseline_worker(clustering_layer(16));
    assert!(
        worker.buffer_is_clustered,
        "baseline buffer built inside the band is clustered"
    );

    // Cross to snapped 17 — above the cluster's max_zoom 16, so clustering is
    // INACTIVE at the new zoom. The stale clustered buffer must still be rebuilt.
    set_zoom(&mut worker, 17.0);
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 2,
        "zooming out of the clustering band de-clusters exactly once"
    );
    assert!(
        !worker.buffer_is_clustered,
        "the rebuilt buffer above the band is not clustered"
    );

    // A following steady frame at the new zoom → no further rebuild.
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 2,
        "a steady frame above the band must not rebuild again"
    );
}

// --- Phase B: dynamic marker positions (Conservative) ------------------
//
// AC-8/9/10/11/12/14a/16. Conservative reuses the AC-25 gate: a position
// update bumps the store generation exactly like `upsert`, so N updates in
// one frame coalesce to one rebuild; the output is a full rebuild via
// `build_marker_instances`, so it is byte-identical to a fresh build.

// AC-11: N position updates in ONE frame → exactly one rebuild (coalesced by
// the existing `take_markers_dirty` edge gate), single + batch forms.
#[cfg(feature = "marker-render")]
#[test]
fn n_position_updates_in_one_frame_cause_one_rebuild() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1)]);
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 1, "baseline rebuild");

    // Five single-marker moves with NO frame between them.
    for i in 0..5 {
        worker.apply_set_marker_position(1, 53.9 + f64::from(i) * 0.001, 27.56);
    }
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 2,
        "N same-frame single moves coalesce to exactly one rebuild"
    );

    // A batch of moves (incl. a duplicate id) is one store bump → one rebuild.
    worker.apply_set_marker_positions(vec![(1, 54.0, 27.5), (1, 54.1, 27.4)]);
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 3,
        "a batch move is a single coalesced rebuild"
    );
}

// AC-11: a position update does not desync the generation gate — after the
// move's rebuild is consumed, an unrelated frame reports clean (zero rebuild).
#[cfg(feature = "marker-render")]
#[test]
fn position_update_does_not_desync_generation_gate() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1)]);
    assert!(worker.take_markers_dirty()); // consume the upsert

    worker.apply_set_marker_position(1, 40.0, 10.0);
    // Exactly one dirty edge, then clean — the gate is not left desynced.
    assert!(worker.take_markers_dirty());
    assert!(
        !worker.take_markers_dirty(),
        "a consumed position update must not report dirty again"
    );
}

// AC-15 at the command layer: an unknown id is a silent no-op — no store bump,
// no armed rebuild.
#[cfg(feature = "marker-render")]
#[test]
fn set_position_unknown_id_arms_no_rebuild() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1)]);
    assert!(worker.take_markers_dirty()); // consume the upsert
    let gen_before = worker.state.markers().generation();

    worker.apply_set_marker_position(99, 40.0, 10.0);

    assert_eq!(
        worker.state.markers().generation(),
        gen_before,
        "an unknown id must not bump the store generation"
    );
    assert!(
        !worker.take_markers_dirty(),
        "an unknown-id position update arms no rebuild"
    );
}

// AC-9: a non-clustered marker renders at the new projected position next
// frame, byte-identical to a full rebuild from a fresh store (same
// `rel_offset_z0` while the origin `R` is unchanged).
#[cfg(feature = "marker-render")]
#[test]
fn moved_non_clustered_marker_is_byte_identical_to_full_rebuild() {
    let origin = z0_of(53.9, 27.56);

    // Live worker: upsert at the old position, then move.
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker_at(1, 53.9, 27.56)]);
    worker.apply_set_marker_position(1, 54.0, 28.0);
    let moved = build_instances(&worker.state, origin);

    // Reference: a fresh store built directly with the marker at the new pos.
    let mut reference_worker = marker_worker();
    reference_worker.apply_upsert_markers(vec![test_marker_at(1, 54.0, 28.0)]);
    let reference =
        build_instances(&reference_worker.state, origin);

    assert_eq!(
        moved, reference,
        "a moved marker must be byte-identical to a full rebuild at the new pos"
    );
}

// AC-10: a clustered marker moved across the radius de-clusters, and the
// source cluster's count-driven size updates. 10 tightly-grouped markers form
// one rep (count 10 → 44 px bucket); moving one far leaves a rep of 9 (32 px
// bucket) plus a singleton (16 px point) — 1 instance becomes 2.
#[cfg(feature = "marker-render")]
#[test]
fn moved_clustered_marker_declusters_and_updates_count() {
    let origin = z0_of(53.9, 27.56);
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers((1..=10).map(|id| test_marker_at(id, 53.9, 27.56)).collect());
    set_zoom(&mut worker, 4.0);

    let before = build_instances(&worker.state, origin);
    assert_eq!(before.len(), 1, "10 grouped markers form one cluster rep");
    assert_eq!(
        before[0].size_px, 44.0,
        "count 10 selects the medium (>=10) size bucket"
    );

    // Move marker 1 far away (crosses the radius) → de-clusters.
    worker.apply_set_marker_position(1, 0.0, 0.0);
    let after = build_instances(&worker.state, origin);
    assert_eq!(
        after.len(),
        2,
        "the departed marker de-clusters: cluster rep (9) + one singleton"
    );
    assert!(
        after.iter().any(|i| i.size_px == 32.0),
        "the source cluster's count drops to 9 → small (<10) size bucket"
    );
    assert!(
        after.iter().any(|i| i.size_px == 16.0),
        "the departed marker renders as a normal 16 px point"
    );
}

// AC-16: a member moved WITHIN the cluster (no radius crossing) drags the
// representative's centroid — the rep is the mean of member positions, so the
// rep offset shifts by (member delta) / count. Two members at zoom 4 stay
// grouped (60 px radius spans several degrees at z4); move one member and
// assert the rep offset shifts by exactly half the member's z0 delta.
#[cfg(feature = "marker-render")]
#[test]
fn within_cluster_move_drifts_representative_centroid() {
    let origin = z0_of(53.9, 27.5);
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers(vec![
        test_marker_at(1, 53.9, 27.0),
        test_marker_at(2, 53.9, 28.0),
    ]);
    set_zoom(&mut worker, 4.0);

    let before = build_instances(&worker.state, origin);
    assert_eq!(before.len(), 1, "two nearby markers form one cluster rep");
    let rep_before = before[0].rel_offset_z0;

    // Move member 2 by +0.5° lon; 28.5° is still within the radius of member 1
    // (27.0°) at zoom 4, so no radius crossing — the cluster stays formed.
    worker.apply_set_marker_position(2, 53.9, 28.5);
    let after = build_instances(&worker.state, origin);
    assert_eq!(after.len(), 1, "the member stayed within the cluster");
    let rep_after = after[0].rel_offset_z0;

    // Expected: centroid shifts by (member2_new_z0 − member2_old_z0) / 2.
    let (old_x, old_y) = z0_of(53.9, 28.0);
    let (new_x, new_y) = z0_of(53.9, 28.5);
    let expect_dx = ((new_x - old_x) / 2.0) as f32;
    let expect_dy = ((new_y - old_y) / 2.0) as f32;
    let got_dx = rep_after[0] - rep_before[0];
    let got_dy = rep_after[1] - rep_before[1];
    assert!(
        (got_dx - expect_dx).abs() < 1e-4 && (got_dy - expect_dy).abs() < 1e-4,
        "rep centroid must shift by delta/count: got ({got_dx}, {got_dy}), \
         expected ({expect_dx}, {expect_dy})"
    );
}

// AC-14a: the Conservative full rebuild re-sorts (AC-29), so after a move the
// instance order still honors the stacking key. For a single non-clustered
// layer the key reduces to descending latitude = ascending Web-Mercator y, so
// the emitted instances' `rel_offset_z0[1]` must be non-decreasing — before
// AND after a move that changes a marker's latitude rank.
#[cfg(feature = "marker-render")]
#[test]
fn stacking_order_holds_after_move() {
    let origin = z0_of(40.0, 10.0);
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![
        test_marker_at(1, 10.0, 10.0),
        test_marker_at(2, 60.0, 10.0),
        test_marker_at(3, 35.0, 10.0),
    ]);

    let ys_sorted = |instances: &[crate::marker_render::MarkerInstance]| {
        instances
            .windows(2)
            .all(|w| w[0].rel_offset_z0[1] <= w[1].rel_offset_z0[1])
    };

    let before = build_instances(&worker.state, origin);
    assert_eq!(before.len(), 3);
    assert!(
        ys_sorted(&before),
        "AC-29 order: instances ascending in Web-Mercator y (descending latitude)"
    );

    // Move marker 1 to the highest latitude — its stacking rank changes; the
    // re-sort must keep the output ordered.
    worker.apply_set_marker_position(1, 80.0, 10.0);
    let after = build_instances(&worker.state, origin);
    assert_eq!(after.len(), 3);
    assert!(
        ys_sorted(&after),
        "the full rebuild re-sorts, so AC-29 order still holds after the move"
    );
}

// AC-12: a marker jumping far from the origin `R` (past the rebase budget)
// while the camera is stationary arms the origin-rebase / full-rebuild path at
// the O(1) call site (here observed via `force_marker_resync` clearing the
// recorded cluster zoom). A small move leaves the origin state untouched.
#[cfg(feature = "marker-render")]
#[test]
fn far_marker_move_arms_origin_rebase_at_call_site() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker_at(1, 0.0, 0.0)]);
    // High zoom: the rebase budget is in current-zoom SCREEN px (2^21), and the
    // z0 world is only 256 px wide, so a geographic jump only trips the budget at
    // a high zoom where `dz0 · 2^zoom` can exceed 2^21.
    set_zoom(&mut worker, 20.0);
    worker.prepare_marker_instances();
    // A rebuild records the snapped cluster zoom; `R` is the camera center (0,0).
    assert_eq!(worker.last_cluster_zoom, Some(20));

    // A tiny move near `R` must NOT trip the rebase (origin state preserved).
    worker.apply_set_marker_position(1, 0.001, 0.001);
    assert_eq!(
        worker.last_cluster_zoom,
        Some(20),
        "a small move must not arm a rebase"
    );

    // A several-degree jump at zoom 20 is millions of screen px from `R`
    // (> 2^21), so the O(1) call-site check must arm `force_marker_resync`,
    // which resets the recorded cluster zoom to `None`.
    worker.apply_set_marker_position(1, 0.0, 5.0);
    assert_eq!(
        worker.last_cluster_zoom, None,
        "a far jump arms the origin rebase / full rebuild at the call site"
    );
}

// AC-12 + AC-15: a batch carrying a DUPLICATE id must run the call-site rebase
// check against the marker's FINAL persisted position, not a stale earlier
// entry. Here the first (overwritten) entry is a far jump that WOULD trip the
// rebase, but the winning last entry lands back at `R`; the check must see the
// final position and arm NO rebase (guards against the pre-fix double-lookup
// that evaluated the stale coordinate).
#[cfg(feature = "marker-render")]
#[test]
fn batch_duplicate_id_rebase_check_uses_final_position() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker_at(1, 0.0, 0.0)]);
    set_zoom(&mut worker, 20.0);
    worker.prepare_marker_instances();
    assert_eq!(worker.last_cluster_zoom, Some(20));

    // Duplicate id: the stale first entry (0, 5.0) is a far jump that would
    // trip the rebase; the winning last entry (0, 0) is back at `R`. The
    // check must use the FINAL persisted (0, 0) → no rebase armed.
    worker.apply_set_marker_positions(vec![(1, 0.0, 5.0), (1, 0.0, 0.0)]);
    assert_eq!(
        worker.last_cluster_zoom,
        Some(20),
        "the rebase check must evaluate the final persisted position, not the stale duplicate"
    );
}

// The single riskiest coupling (plan risk-table, High): the marker vertex
// shader's world→screen transform (reusing `ViewRotation`) must land on the
// SAME screen pixel as the pure `osm_renderer::project_geo_to_screen`, under a
// non-zero bearing AND non-zero content insets. `project_marker_anchor_px` is
// the CPU mirror of the shader's anchor math; both are built from the same
// scalars (center_z0/scale/focal + the shared `ViewRotation` terms).
#[cfg(feature = "marker-render")]
#[test]
fn marker_transform_matches_project_geo_to_screen() {
    use osm_renderer::{GeoPoint, MapProjection, project_geo_to_screen};

    let camera = MapCamera {
        bearing: 37.0,
        ..MapCamera::new(40.0, -3.0, 5.5).unwrap()
    };
    let viewport = RenderViewport::new(800, 600, 1.0)
        .unwrap()
        .with_content_insets(120.0, 60.0, 0.0, 40.0)
        .unwrap();

    let w = viewport.width_px as f64;
    let h = viewport.height_px as f64;
    let (focal_x, focal_y) = viewport.focal_px();
    let focal_ndc = (focal_x / w * 2.0 - 1.0, 1.0 - focal_y / h * 2.0);

    // Build the SAME ViewRotation the marker uniform is built from.
    let rotation = ViewRotation::new(
        camera.bearing_radians(),
        w as f32,
        h as f32,
        focal_ndc.0 as f32,
        focal_ndc.1 as f32,
    );
    let rot = (
        rotation.a as f64,
        rotation.b as f64,
        rotation.d as f64,
        rotation.e as f64,
    );

    let center = GeoPoint::new(camera.center_lat, camera.center_lon).unwrap();
    let center_z0 = MapProjection::WebMercator
        .project_to_world_pixels(center, 0)
        .unwrap();
    let scale = 2_f64.powf(camera.zoom);
    // Floating origin re-based to the camera center (what a rebuild picks), so
    // `origin_minus_center` is (0,0) and each `rel_offset_z0` = world − center.
    let origin_z0 = center_z0;
    let origin_minus_center = (origin_z0.0 - center_z0.0, origin_z0.1 - center_z0.1);

    for &(lat, lon) in &[
        (41.0, -3.2),
        (39.5, -2.0),
        (45.0, 5.0),
        (20.0, -30.0),
        (0.0, 0.0),
    ] {
        let point = GeoPoint::new(lat, lon).unwrap();
        let expected = project_geo_to_screen(camera, viewport, point).unwrap();
        let world_pos_z0 = MapProjection::WebMercator
            .project_to_world_pixels(point, 0)
            .unwrap();
        let rel_offset_z0 = (world_pos_z0.0 - origin_z0.0, world_pos_z0.1 - origin_z0.1);
        let got = crate::marker_render::project_marker_anchor_px(
            rel_offset_z0,
            origin_minus_center,
            scale,
            (focal_x, focal_y),
            (w, h),
            focal_ndc,
            rot,
        );
        assert!(
            (got.0 - expected.0).abs() <= 1.0 && (got.1 - expected.1).abs() <= 1.0,
            "geo ({lat}, {lon}): marker transform ({:.4}, {:.4}) vs \
             project_geo_to_screen ({:.4}, {:.4})",
            got.0,
            got.1,
            expected.0,
            expected.1
        );
    }
}

// Regression guard for the content-inset anchor bug: markers must respect
// content insets at bearing 0. The uniform is built via the REAL production
// path (`GpuSurface::build_marker_uniform`, what `render_markers` delegates to),
// so it exercises how the engine derives the marker focal — not an inline
// re-derivation. At bearing 0 `ViewRotation::new` returns identity with
// `pivot = (0, 0)`; the old code recovered the focal from that pivot, anchoring
// markers at the full-surface center and offsetting them from their geo point by
// ~half the inset (the HUD panel width). With a non-zero right inset this test
// FAILS on the old code (focal (0, 0) instead of the inset focal) and passes
// once `build_marker_uniform` uses the inset-aware `focal_ndc` it is handed.
// Both bearings are checked: bearing≠0 already stored the focal in the pivot, so
// it was correct before and stays correct.
#[cfg(feature = "marker-render")]
#[test]
fn marker_transform_respects_content_insets() {
    use osm_renderer::{GeoPoint, MapProjection, project_geo_to_screen};

    // Right + bottom insets like the dev HUD panel — the case the old code got
    // wrong at bearing 0 (see examples/desktop.rs right-inset harness).
    let viewport = RenderViewport::new(800, 600, 1.0)
        .unwrap()
        .with_content_insets(0.0, 240.0, 40.0, 0.0)
        .unwrap();
    let w = viewport.width_px as f64;
    let h = viewport.height_px as f64;
    let (focal_x, focal_y) = viewport.focal_px();
    let focal_ndc = (focal_x / w * 2.0 - 1.0, 1.0 - focal_y / h * 2.0);

    for &bearing in &[0.0_f64, 37.0] {
        for &zoom in &[3.0_f64, 12.0] {
            let camera = MapCamera {
                bearing,
                ..MapCamera::new(40.0, -3.0, zoom).unwrap()
            };
            let rotation = ViewRotation::new(
                camera.bearing_radians(),
                w as f32,
                h as f32,
                focal_ndc.0 as f32,
                focal_ndc.1 as f32,
            );
            let center_z0 = MapProjection::WebMercator
                .project_to_world_pixels(
                    GeoPoint::new(camera.center_lat, camera.center_lon).unwrap(),
                    0,
                )
                .unwrap();
            // Floating origin rebased to the camera center (what a rebuild
            // picks): `origin_minus_center` is (0, 0), `rel_offset_z0` = world −
            // center.
            let origin_z0 = center_z0;

            // Build the uniform exactly as `render_markers` does — this is the
            // code path under test. The focal must come from the inset-aware
            // `focal_ndc`, NOT from `rotation.pivot` (which is (0, 0) at bearing
            // 0). Passing the correct focal in and asserting the uniform anchors
            // correctly catches any re-derivation from the pivot.
            let uniform = GpuSurface::build_marker_uniform(
                rotation,
                (focal_ndc.0 as f32, focal_ndc.1 as f32),
                w as f32,
                h as f32,
                (origin_z0.0 - center_z0.0, origin_z0.1 - center_z0.1),
                camera.zoom,
            );

            let u_focal_px = (uniform.focal_px[0] as f64, uniform.focal_px[1] as f64);
            let u_focal_ndc = (uniform.focal_ndc[0] as f64, uniform.focal_ndc[1] as f64);
            let rot = (
                uniform.rot[0] as f64,
                uniform.rot[1] as f64,
                uniform.rot[2] as f64,
                uniform.rot[3] as f64,
            );
            let omc = (
                uniform.origin_minus_center[0] as f64,
                uniform.origin_minus_center[1] as f64,
            );
            let scale = uniform.scale as f64;

            for &(lat, lon) in &[
                (41.0, -3.2),
                (39.5, -2.0),
                (45.0, 5.0),
                (20.0, -30.0),
                (0.0, 0.0),
            ] {
                let point = GeoPoint::new(lat, lon).unwrap();
                let expected = project_geo_to_screen(camera, viewport, point).unwrap();
                let world_pos_z0 = MapProjection::WebMercator
                    .project_to_world_pixels(point, 0)
                    .unwrap();
                let rel_offset_z0 =
                    (world_pos_z0.0 - origin_z0.0, world_pos_z0.1 - origin_z0.1);
                let got = crate::marker_render::project_marker_anchor_px(
                    rel_offset_z0,
                    omc,
                    scale,
                    u_focal_px,
                    (w, h),
                    u_focal_ndc,
                    rot,
                );
                assert!(
                    (got.0 - expected.0).abs() <= 1.0 && (got.1 - expected.1).abs() <= 1.0,
                    "bearing {bearing} z{zoom} geo ({lat}, {lon}): marker transform \
                     ({:.4}, {:.4}) vs project_geo_to_screen ({:.4}, {:.4}) — insets ignored?",
                    got.0,
                    got.1,
                    expected.0,
                    expected.1
                );
            }
        }
    }
}

// Regression guard for the high-zoom f32 precision bug (FIX 1). A CPU **f32**
// mirror of the vertex shader's anchor arithmetic — replicating the exact f32
// casts AND the floating-origin relative math — must land within 1 px of the
// f64 `project_geo_to_screen` at DEEP zoom, across the globe. The original
// design (store the absolute z0 position in f32 and subtract the camera center
// in-shader) fails this by ~4 px @ z18 / ~16 px @ z20: two near-equal
// ~150-magnitude f32 values cancel catastrophically and `· 2^zoom` amplifies
// the lost bits. The f64-at-z5.5 equivalence test above cannot see it; this one
// exercises the f32 path at z18/z20/z22 (incl. worst-case-ish center longitudes
// ~20°/~58°). With the floating origin the drift is ≪ 1 px.
#[cfg(feature = "marker-render")]
#[test]
fn marker_transform_f32_precise_at_high_zoom() {
    use osm_renderer::{GeoPoint, MapProjection, project_geo_to_screen};

    // The vertex shader's anchor math, in f32 — mirrors `vs_main` exactly
    // (including every cast), so it fails iff the real shader would.
    #[allow(clippy::too_many_arguments)]
    fn shader_anchor_px_f32(
        rel_offset_z0: (f32, f32),
        origin_minus_center: (f32, f32),
        scale: f32,
        focal_px: (f32, f32),
        viewport_px: (f32, f32),
        focal_ndc: (f32, f32),
        rot: (f32, f32, f32, f32),
    ) -> (f32, f32) {
        let (w, h) = viewport_px;
        let off_x = (rel_offset_z0.0 + origin_minus_center.0) * scale;
        let off_y = (rel_offset_z0.1 + origin_minus_center.1) * scale;
        let unrot_px = (focal_px.0 + off_x, focal_px.1 + off_y);
        let unrot_ndc = (unrot_px.0 / w * 2.0 - 1.0, 1.0 - unrot_px.1 / h * 2.0);
        let px = unrot_ndc.0 - focal_ndc.0;
        let py = unrot_ndc.1 - focal_ndc.1;
        let (a, b, d, e) = rot;
        let rot_ndc = (a * px + b * py + focal_ndc.0, d * px + e * py + focal_ndc.1);
        ((rot_ndc.0 + 1.0) * 0.5 * w, (1.0 - rot_ndc.1) * 0.5 * h)
    }

    let viewport = RenderViewport::new(1920, 1080, 1.0).unwrap();
    let w = viewport.width_px as f64;
    let h = viewport.height_px as f64;
    let (focal_x, focal_y) = viewport.focal_px();
    let focal_ndc = (focal_x / w * 2.0 - 1.0, 1.0 - focal_y / h * 2.0);

    let center_lat = 41.5;
    let mut worst_drift = 0.0_f64;
    for &center_lon in &[-122.4, -30.0, 0.0, 20.0, 58.0, 139.7] {
        for &zoom in &[18.0_f64, 20.0, 22.0] {
            let camera = MapCamera {
                bearing: 28.0,
                ..MapCamera::new(center_lat, center_lon, zoom).unwrap()
            };
            let rotation = ViewRotation::new(
                camera.bearing_radians(),
                w as f32,
                h as f32,
                focal_ndc.0 as f32,
                focal_ndc.1 as f32,
            );
            let center_z0 = MapProjection::WebMercator
                .project_to_world_pixels(GeoPoint::new(center_lat, center_lon).unwrap(), 0)
                .unwrap();
            // Floating origin re-based to the camera center (a rebuild's choice)
            // → `origin_minus_center` is 0 and `rel_offset_z0` = world − center.
            let origin_z0 = center_z0;
            let omc_f32 = (
                (origin_z0.0 - center_z0.0) as f32,
                (origin_z0.1 - center_z0.1) as f32,
            );
            let scale_f32 = 2.0_f32.powf(zoom as f32);

            // Markers a few hundred px off the center at z22 (on-screen at all
            // three zooms), i.e. tiny lat/lon deltas.
            for &dlat in &[-1.0e-4_f64, 0.0, 7.0e-5] {
                for &dlon in &[-1.2e-4_f64, 0.0, 9.0e-5] {
                    let point = GeoPoint::new(center_lat + dlat, center_lon + dlon).unwrap();
                    let expected = project_geo_to_screen(camera, viewport, point).unwrap();
                    let world_pos_z0 = MapProjection::WebMercator
                        .project_to_world_pixels(point, 0)
                        .unwrap();
                    // f64 subtraction; only the small residual is cast — the fix.
                    let rel_f32 = (
                        (world_pos_z0.0 - origin_z0.0) as f32,
                        (world_pos_z0.1 - origin_z0.1) as f32,
                    );
                    let got = shader_anchor_px_f32(
                        rel_f32,
                        omc_f32,
                        scale_f32,
                        (focal_x as f32, focal_y as f32),
                        (w as f32, h as f32),
                        (focal_ndc.0 as f32, focal_ndc.1 as f32),
                        (rotation.a, rotation.b, rotation.d, rotation.e),
                    );
                    let drift = (got.0 as f64 - expected.0)
                        .abs()
                        .max((got.1 as f64 - expected.1).abs());
                    worst_drift = worst_drift.max(drift);
                    assert!(
                        drift <= 1.0,
                        "z{zoom} lon {center_lon}: f32 marker transform drifted \
                         {drift:.4}px (got {:.3},{:.3} vs {:.3},{:.3})",
                        got.0,
                        got.1,
                        expected.0,
                        expected.1
                    );
                }
            }
        }
    }
    // Floating origin keeps the f32 drift far below the 1 px acceptance bound.
    assert!(
        worst_drift < 0.25,
        "worst high-zoom f32 drift {worst_drift:.5}px"
    );
}

// FIX 2 regression: after a GPU surface destroy→recreate the new
// `MarkerPipeline` is empty, but the marker store's generation is unchanged, so
// the generation-delta gate alone would never repopulate it and markers would
// silently vanish. `create_gpu_surface` calls `force_marker_resync`; this
// asserts that path forces exactly one rebuild (and is one-shot). Worker-level
// with `gpu: None` — the rebuild DECISION is pure and needs no device.
#[cfg(feature = "marker-render")]
#[test]
fn surface_recreate_forces_marker_resync() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker(1)]);
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 1);

    // Steady frame after the buffer is built: no rebuild (AC-25).
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 1);

    // Surface recreate: store unchanged, but the fresh pipeline is empty.
    worker.force_marker_resync();
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, 2,
        "a surface recreate must force exactly one marker resync rebuild"
    );

    // One-shot: the next steady frame does not rebuild again.
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, 2);
}

// --- Phase C: tween runtime + advance + gate + cancel (T-5) -------------

// Seed a tween whose id owns a slot in the given worker (so `advance_animations`
// can address it). The worker's `gpu` is None (headless), matching every other
// worker-level marker test — the write is a no-op there and the assertions target
// state transitions + `eased_z0`, not GPU bytes.
#[cfg(feature = "marker-render")]
fn seed_slotted_tween(worker: &mut RendererWorker, id: MarkerId, tween: MoveTween) {
    worker.apply_upsert_markers(vec![test_marker_at(id, 53.9, 27.56)]);
    worker.prepare_marker_instances();
    assert!(
        worker.slot_map.contains_key(&id),
        "the seeded marker must be a tween-addressable slot"
    );
    // Tweens are keyed by buffer slot (not id); resolve the marker's slot to insert.
    let slot = worker.slot_map[&id];
    worker.active_tweens.insert(slot, tween);
}

// Resolve a marker id to its active MEMBER tween via the slot map (tweens are now
// slot-keyed). Panics if the id has no slot or no active tween.
#[cfg(feature = "marker-render")]
fn member_tween(worker: &RendererWorker, id: MarkerId) -> MoveTween {
    let slot = worker.slot_map[&id];
    worker.active_tweens[&slot]
}

// Resolve a rep's min-id to its active REP tween via the rep slot map.
#[cfg(feature = "marker-render")]
fn rep_tween(worker: &RendererWorker, min_id: MarkerId) -> MoveTween {
    let slot = worker.rep_slot_map[&min_id];
    worker.active_tweens[&slot]
}

// The member ids that currently own an active tween (reverse the member slot map),
// sorted — the id-space view the pre-slot-keying tests asserted on `active_tweens`.
#[cfg(feature = "marker-render")]
fn active_member_ids(worker: &RendererWorker) -> Vec<MarkerId> {
    let mut ids: Vec<MarkerId> = worker
        .slot_map
        .iter()
        .filter(|(_, slot)| worker.active_tweens.contains_key(slot))
        .map(|(&id, _)| id)
        .collect();
    ids.sort_unstable();
    ids
}

// Active MEMBER tweens keyed by marker id (reverse of the slot key) — used by the
// interruption test to snapshot pre-interruption tweens.
#[cfg(feature = "marker-render")]
fn active_member_tweens(worker: &RendererWorker) -> HashMap<MarkerId, MoveTween> {
    worker
        .slot_map
        .iter()
        .filter_map(|(&id, slot)| worker.active_tweens.get(slot).map(|&tw| (id, tw)))
        .collect()
}

// PC-6: the shared eased-position primitive is exact at the endpoints and applies
// the easing curve at the temporal midpoint (absolute elapsed/duration progress).
#[cfg(feature = "marker-render")]
#[test]
fn eased_z0_endpoints_and_midpoint() {
    let start = Instant::now();
    let d = Duration::from_millis(100);
    let tween = MoveTween {
        from_z0: (10.0, -4.0),
        to_z0: (30.0, 6.0),
        start,
        duration: d,
        easing: Easing::EaseOut,
    };

    // t = 0 → exactly `from`.
    assert_eq!(eased_z0(&tween, start), (10.0, -4.0));
    // t ≥ 1 → exactly `to` (clamped).
    assert_eq!(eased_z0(&tween, start + d), (30.0, 6.0));
    assert_eq!(eased_z0(&tween, start + d * 2), (30.0, 6.0));

    // Temporal midpoint t = 0.5 → EaseOut maps to 0.75 progress:
    // x = 10 + 0.75·20 = 25, y = -4 + 0.75·10 = 3.5. Proves the curve is applied
    // (a linear interp would give the 20 / 1 midpoint).
    let mid = eased_z0(&tween, start + d / 2);
    assert!(
        (mid.0 - 25.0).abs() < 1e-6 && (mid.1 - 3.5).abs() < 1e-6,
        "expected eased midpoint (25, 3.5), got {mid:?}"
    );
}

// PC-6: a seeded tween reads active (transition_active set) while in flight, then
// is dropped and clears the gate once its absolute progress reaches completion.
#[cfg(feature = "marker-render")]
#[test]
fn tween_active_then_completes_and_clears() {
    let mut worker = marker_worker();
    let start = Instant::now();
    let d = Duration::from_millis(100);
    seed_slotted_tween(
        &mut worker,
        1,
        MoveTween {
            from_z0: (0.0, 0.0),
            to_z0: (100.0, 50.0),
            start,
            duration: d,
            easing: Easing::Linear,
        },
    );

    // Advance at t = 0 → still active, transition gate set.
    worker.advance_animations(start);
    assert_eq!(worker.active_tweens.len(), 1);
    assert!(worker.transition_active);

    // Advance well past the duration → dropped, gate cleared.
    worker.advance_animations(start + Duration::from_millis(150));
    assert!(worker.active_tweens.is_empty());
    assert!(!worker.transition_active);
}

// PC-6: with no surface the write is skipped (no panic) but the tween still
// advances by absolute time and completes.
#[cfg(feature = "marker-render")]
#[test]
fn advance_skips_gpu_write_when_surface_absent() {
    let mut worker = marker_worker();
    assert!(worker.gpu.is_none(), "worker-level tests are headless");
    let start = Instant::now();
    let d = Duration::from_millis(100);
    seed_slotted_tween(
        &mut worker,
        1,
        MoveTween {
            from_z0: (0.0, 0.0),
            to_z0: (10.0, 10.0),
            start,
            duration: d,
            easing: Easing::EaseOut,
        },
    );

    // No panic despite `gpu == None`; the tween is still live mid-flight.
    worker.advance_animations(start + d / 2);
    assert_eq!(worker.active_tweens.len(), 1);
    assert!(worker.transition_active);

    // And still completes on time.
    worker.advance_animations(start + d + Duration::from_millis(1));
    assert!(worker.active_tweens.is_empty());
    assert!(!worker.transition_active);
}

// PC-6: when the last tween completes, the settle arms `markers_dirty` so the NEXT
// `prepare_marker_instances` rebuilds the canonical static buffer.
#[cfg(feature = "marker-render")]
#[test]
fn completed_tweens_trigger_settle_dirty() {
    let mut worker = marker_worker();
    let start = Instant::now();
    let d = Duration::from_millis(100);
    seed_slotted_tween(
        &mut worker,
        1,
        MoveTween {
            from_z0: (0.0, 0.0),
            to_z0: (5.0, 5.0),
            start,
            duration: d,
            easing: Easing::Linear,
        },
    );
    // The baseline rebuild consumed the gate.
    assert!(!worker.markers_dirty);
    let baseline = worker.marker_rebuild_count;

    // Complete the tween → settle arms the gate but does NOT rebuild inline.
    worker.advance_animations(start + d * 2);
    assert!(worker.active_tweens.is_empty());
    assert!(!worker.transition_active);
    assert!(
        worker.markers_dirty,
        "settle must arm the dirty gate for the next frame's canonical rebuild"
    );
    assert_eq!(worker.marker_rebuild_count, baseline, "no inline rebuild inside advance");

    // The next frame (transition_active == false) performs the settle rebuild.
    worker.prepare_marker_instances();
    assert_eq!(worker.marker_rebuild_count, baseline + 1);
    assert!(!worker.markers_dirty);
}

// PC-6 / arch C-2: while a transition is active, `prepare_marker_instances` DEFERS
// the whole-buffer rebuild — it leaves an unrelated `markers_dirty` SET (never
// consumed), so the deferred update lands on the settle rebuild instead of being
// dropped.
#[cfg(feature = "marker-render")]
#[test]
fn transition_active_defers_rebuild_not_clears() {
    let mut worker = marker_worker();
    worker.apply_upsert_markers(vec![test_marker_at(1, 53.9, 27.56)]);
    worker.prepare_marker_instances();
    let baseline = worker.marker_rebuild_count;

    // In-flight transition + an unrelated update that armed the dirty gate.
    worker.transition_active = true;
    worker.mark_markers_dirty();
    assert!(worker.markers_dirty);

    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count, baseline,
        "an active transition must defer (not run) the whole-buffer rebuild"
    );
    assert!(
        worker.markers_dirty,
        "the deferred dirty state is left SET, never consumed mid-transition"
    );

    // Once the transition ends the deferred update drives exactly one rebuild.
    worker.transition_active = false;
    worker.prepare_marker_instances();
    assert_eq!(
        worker.marker_rebuild_count,
        baseline + 1,
        "the settle rebuild applies the deferred update"
    );
    assert!(!worker.markers_dirty);
}

// PC-6: a structural resync (surface recreate, or a far rebase via
// `arm_marker_rebase_if_far`) cancels any in-flight animation cleanly.
#[cfg(feature = "marker-render")]
#[test]
fn resync_cancels_active_tweens() {
    let mut worker = marker_worker();
    let start = Instant::now();
    seed_slotted_tween(
        &mut worker,
        1,
        MoveTween {
            from_z0: (0.0, 0.0),
            to_z0: (9.0, 9.0),
            start,
            duration: Duration::from_millis(100),
            easing: Easing::Linear,
        },
    );
    worker.transition_active = true;

    worker.force_marker_resync();

    assert!(worker.active_tweens.is_empty(), "resync clears in-flight tweens");
    assert!(!worker.transition_active, "resync settles the transition gate");
}

// Fix 1 (MAJOR): a structural marker-SET mutation mid-animation must cancel the in-flight
// transition. `ClearMarkers` removes every marker, but the AC-25 zoom gate early-returns
// when the snapped zoom did not change — so without an explicit cancel the live tweens
// would keep animating now-deleted markers for up to `duration_ms` (ghost markers). The
// shared `cancel_active_transition` helper (also used by resync / rebase-arm) fixes it.
#[cfg(feature = "marker-render")]
#[test]
fn clear_markers_cancels_active_transition() {
    let mut worker = marker_worker();
    let start = Instant::now();
    seed_slotted_tween(
        &mut worker,
        1,
        MoveTween {
            from_z0: (0.0, 0.0),
            to_z0: (9.0, 9.0),
            start,
            duration: Duration::from_millis(250),
            easing: Easing::Linear,
        },
    );
    worker.transition_active = true;
    assert!(!worker.active_tweens.is_empty(), "precondition: a transition is in flight");

    worker.apply_clear_markers();

    assert!(worker.active_tweens.is_empty(), "ClearMarkers cancels the in-flight tweens");
    assert!(!worker.transition_active, "ClearMarkers settles the transition gate");

    // No ghost animation: with the tween set emptied, the next `advance_animations` is a
    // no-op (early return) — no deleted marker is written after the clear.
    worker.advance_animations(start + Duration::from_millis(100));
    assert!(worker.active_tweens.is_empty(), "no tween resurrected on the next advance");
    assert!(!worker.transition_active, "the gate stays settled after advance");
}

// Fix 2 (MINOR): TWO layers cross in OPPOSITE directions in ONE prepare frame — layer A
// breaks apart while layer B merges. The global `is_break_apart` flag can only pick ONE
// direction (the majority by clustered-membership); the losing-direction layer's
// transitions must be DROPPED by the seedable filter (never written to a wrong slot, never
// corrupt), and its markers/reps still land at their correct final positions via the
// rebuilt buffer. Pins the documented safe-degradation in `try_seed_transition`.
#[cfg(feature = "marker-render")]
#[test]
fn mixed_direction_two_layers_seeds_only_majority_and_drops_minority() {
    use osm_renderer::{GroupSnapshot, LayerGrouping};

    let mut worker = marker_worker();
    // Layer A (z0, kind "a") spread → individual at z17; Layer B (z1, kind "b") tight →
    // one cluster. Both cluster-eligible at z17 (cluster max_zoom 20 ≥ 17).
    worker.apply_set_marker_layer(kind_clustering_layer("a", 0, "a", 20));
    worker.apply_set_marker_layer(kind_clustering_layer("b", 1, "b", 20));
    worker.apply_upsert_markers(vec![
        test_marker_kind(1, 53.90, 27.50, "a"),
        test_marker_kind(2, 53.90, 27.56, "a"),
        test_marker_kind(3, 53.90, 27.62, "a"),
        test_marker_kind(10, 53.90000, 27.70000, "b"),
        test_marker_kind(11, 53.90001, 27.70001, "b"),
    ]);
    set_zoom(&mut worker, 17.0);
    worker.prepare_marker_instances();

    // Real build: layer A's 3 markers are individual (own slots); layer B is ONE cluster.
    for id in [1u64, 2, 3] {
        assert!(worker.slot_map.contains_key(&id), "layer A marker {id} individual at z17");
    }
    let rep_b = 10u64; // min member id of layer B's cluster = its rep key
    assert!(worker.rep_slot_map.contains_key(&rep_b), "layer B is one cluster (rep slot)");
    let b_centroid = centroid_of(&[z0_of(53.90000, 27.70000), z0_of(53.90001, 27.70001)]);

    // Synthesize the OPPOSITE previous frame: layer A (idx 0) was ONE cluster; layer B was
    // individual (no group → simply omitted from prev). Diffing this against the real build
    // gives layer A a break-apart (3 leavers) AND layer B a merge (2 joiners) in one frame.
    let a_centroid =
        centroid_of(&[z0_of(53.90, 27.50), z0_of(53.90, 27.56), z0_of(53.90, 27.62)]);
    let a_members = vec![1u64, 2, 3];
    worker.prev_grouping = Some(vec![LayerGrouping {
        layer_idx: 0,
        groups: vec![GroupSnapshot {
            member_ids: a_members.clone(),
            centroid_z0: a_centroid,
            topology_fingerprint: osm_renderer::topology_fingerprint(&a_members),
        }],
    }]);
    worker.mark_markers_dirty();

    let now = Instant::now();
    worker.prepare_marker_instances_at(now); // must not panic / write a wrong slot

    // Majority direction is break-apart (prev 3 clustered members > new 2): only layer A's
    // 3 members are tweened; layer B's 2 merge members are DROPPED (clustered → no
    // individual slot in the break-apart buffer), never mis-written.
    assert!(worker.transition_active, "the majority-direction transition is seeded");
    assert_eq!(
        active_member_ids(&worker),
        vec![1, 2, 3],
        "only layer A (majority break-apart) is tweened; layer B is dropped"
    );
    for (id, real) in [
        (1u64, z0_of(53.90, 27.50)),
        (2, z0_of(53.90, 27.56)),
        (3, z0_of(53.90, 27.62)),
    ] {
        let tween = member_tween(&worker, id);
        assert!(z0_close(tween.from_z0, a_centroid), "id {id} breaks apart FROM old A centroid");
        assert!(z0_close(tween.to_z0, real), "id {id} lands at its real individual position");
    }

    // Layer B (minority merge) is NOT corrupted: its members own no stray individual slot,
    // and its cluster rep is retained at the correct centroid in the rebuilt buffer (the
    // settle rebuild needs no fixup for it).
    assert!(
        !worker.slot_map.contains_key(&10) && !worker.slot_map.contains_key(&11),
        "layer B members stay clustered — no stray individual slot written"
    );
    assert!(worker.rep_slot_map.contains_key(&rep_b), "layer B rep retained after the mixed frame");
    let b_group = worker
        .prev_grouping
        .as_ref()
        .unwrap()
        .iter()
        .flat_map(|l| l.groups.iter())
        .find(|g| g.member_ids.contains(&10))
        .expect("layer B cluster present in the rebuilt grouping");
    assert!(
        z0_close(b_group.centroid_z0, b_centroid),
        "layer B rep landed at its real centroid, uncorrupted"
    );
}

// --- Phase C: transition interception (T-6) -----------------------------

// Componentwise near-equality for zoom-0 world-pixel positions. `eps` is generous
// vs f64 precision (values are O(100)); it only absorbs summation-order rounding in
// the pipeline's centroid vs the test's own mean.
#[cfg(feature = "marker-render")]
fn z0_close(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6
}

// Mean of the given markers' zoom-0 world positions — the cluster centroid the
// pipeline's shared `cluster_centroid` helper produces (same sum/n formula).
#[cfg(feature = "marker-render")]
fn centroid_of(points: &[(f64, f64)]) -> (f64, f64) {
    let n = points.len() as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |(ax, ay), p| (ax + p.0, ay + p.1));
    (sx / n, sy / n)
}

// Three markers close enough to cluster together at any zoom `<= cluster max_zoom`
// (16), yet at distinct real positions so a break-apart's `from` (centroid) and
// `to` (real pos) differ. The layer clusters below zoom 17 and stops at/above it,
// so a 4↔17 snapped-zoom crossing is a clean full de-cluster / merge.
#[cfg(feature = "marker-render")]
fn three_clusterable_markers() -> Vec<Marker> {
    vec![
        test_marker_at(1, 53.9, 27.56),
        test_marker_at(2, 53.9, 27.60),
        test_marker_at(3, 53.9, 27.52),
    ]
}

// A fresh worker with the 3 clusterable markers already collapsed into one cluster
// at zoom 4 (one initial rebuild, prev_grouping seeded). The full marker set exists
// BEFORE the first cluster rebuild, so no spurious merge transition is armed by
// adding a marker to an existing cluster — the worker is idle, ready to measure a
// crossing in isolation.
#[cfg(feature = "marker-render")]
fn clustered_three_worker() -> RendererWorker {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers(three_clusterable_markers());
    set_zoom(&mut worker, 4.0);
    worker.prepare_marker_instances();
    assert!(
        worker.active_tweens.is_empty(),
        "the initial cluster build arms no transition (prev_grouping was empty)"
    );
    assert_eq!(worker.prev_grouping.as_ref().unwrap()[0].groups[0].member_ids.len(), 3);
    worker
}

// PC-1: a zoom-in that DE-clusters (crossing above the cluster `max_zoom`) seeds a
// break-apart — each leaving member starts at the OLD cluster centroid (t = 0) and
// ends at its real individual position (settle), and the de-clustered buffer is
// rebuilt FIRST so the members have tween-addressable slots.
#[cfg(feature = "marker-render")]
#[test]
fn zoom_in_declusters_seeds_break_apart_from_old_centroid() {
    let mut worker = clustered_three_worker();
    let old_centroid = centroid_of(&[
        z0_of(53.9, 27.56),
        z0_of(53.9, 27.60),
        z0_of(53.9, 27.52),
    ]);
    let rebuilds_before = worker.marker_rebuild_count;

    // Zoom-in past the cluster band (snapped 4 → 17): full de-cluster.
    set_zoom(&mut worker, 17.0);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    assert!(worker.transition_active, "a de-cluster crossing arms a transition");
    assert_eq!(worker.active_tweens.len(), 3, "all 3 members break apart");
    assert!(
        worker.marker_rebuild_count > rebuilds_before,
        "break-apart rebuilds the de-clustered buffer FIRST"
    );
    let duration = Duration::from_millis(250);
    for (id, real) in [
        (1u64, z0_of(53.9, 27.56)),
        (2, z0_of(53.9, 27.60)),
        (3, z0_of(53.9, 27.52)),
    ] {
        let tween = member_tween(&worker, id);
        assert!(
            z0_close(tween.from_z0, old_centroid),
            "id {id} starts at the OLD centroid, got {:?}",
            tween.from_z0
        );
        assert!(
            z0_close(tween.to_z0, real),
            "id {id} ends at its real position, got {:?}",
            tween.to_z0
        );
        // t = 0 → old centroid; settle → real position (via the shared eased fn).
        assert!(z0_close(eased_z0(&tween, now), old_centroid));
        assert!(z0_close(eased_z0(&tween, now + duration), real));
        // The member now owns a slot (de-clustered buffer rebuilt first).
        assert!(worker.slot_map.contains_key(&id), "id {id} gained a slot");
    }
}

// PC-1/PC-2: a partial split (5 → surviving sub-group of 3 + 2 leaving singletons)
// seeds tweens for ONLY the 2 leaving members; the surviving sub-group stays a rep.
#[cfg(feature = "marker-render")]
#[test]
fn partial_split_only_leaving_members_seeded() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    // 1,2,3 tight at the centre (cluster at every tested zoom); 4,5 on opposite
    // sides, close enough to join at zoom 6 but outside the radius at zoom 13.
    worker.apply_upsert_markers(vec![
        test_marker_at(1, 53.9, 27.560),
        test_marker_at(2, 53.9, 27.561),
        test_marker_at(3, 53.9, 27.559),
        test_marker_at(4, 53.9, 27.590),
        test_marker_at(5, 53.9, 27.530),
    ]);
    set_zoom(&mut worker, 6.0);
    worker.prepare_marker_instances();
    // Baseline is one 5-member cluster.
    let g = worker.prev_grouping.as_ref().unwrap();
    assert_eq!(g[0].groups[0].member_ids.len(), 5, "all 5 cluster at zoom 6");
    let old_centroid = centroid_of(&[
        z0_of(53.9, 27.560),
        z0_of(53.9, 27.561),
        z0_of(53.9, 27.559),
        z0_of(53.9, 27.590),
        z0_of(53.9, 27.530),
    ]);

    // Zoom in to 13: 1,2,3 stay clustered; 4,5 leave as singletons.
    set_zoom(&mut worker, 13.0);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    assert!(worker.transition_active);
    assert_eq!(active_member_ids(&worker), vec![4, 5], "only the 2 leaving members are seeded");
    for (id, real) in [(4u64, z0_of(53.9, 27.590)), (5, z0_of(53.9, 27.530))] {
        let tween = member_tween(&worker, id);
        assert!(z0_close(tween.from_z0, old_centroid), "id {id} from old centroid");
        assert!(z0_close(tween.to_z0, real), "id {id} to real position");
    }
}

// PC-2: a zoom-out that RE-clusters seeds a merge — each member starts at its real
// position and ends at the NEW cluster centroid, and the clustered rebuild is
// DEFERRED (the current de-clustered buffer is kept until settle).
#[cfg(feature = "marker-render")]
#[test]
fn zoom_out_clusters_seeds_merge_to_new_centroid() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers(three_clusterable_markers());
    // Baseline ABOVE the cluster band → 3 individuals (de-clustered buffer).
    set_zoom(&mut worker, 17.0);
    worker.prepare_marker_instances();
    assert!(
        worker.prev_grouping.as_ref().unwrap().is_empty(),
        "no clusters above the band"
    );
    for id in 1..=3u64 {
        assert!(worker.slot_map.contains_key(&id), "individual slot for {id}");
    }
    let rebuilds_before = worker.marker_rebuild_count;
    let new_centroid = centroid_of(&[
        z0_of(53.9, 27.56),
        z0_of(53.9, 27.60),
        z0_of(53.9, 27.52),
    ]);

    // Zoom out into the band (snapped 17 → 4): re-cluster.
    set_zoom(&mut worker, 4.0);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    assert!(worker.transition_active, "a merge crossing arms a transition");
    assert_eq!(worker.active_tweens.len(), 3, "all 3 merge inward");
    assert_eq!(
        worker.marker_rebuild_count, rebuilds_before,
        "the clustered rebuild is DEFERRED until settle (no rebuild now)"
    );
    for (id, real) in [
        (1u64, z0_of(53.9, 27.56)),
        (2, z0_of(53.9, 27.60)),
        (3, z0_of(53.9, 27.52)),
    ] {
        let tween = member_tween(&worker, id);
        assert!(z0_close(tween.from_z0, real), "id {id} from = real position");
        assert!(z0_close(tween.to_z0, new_centroid), "id {id} to = new centroid");
        // Members keep their slots (buffer not rebuilt) so the tween can address them.
        assert!(worker.slot_map.contains_key(&id), "id {id} keeps its slot");
    }
}

// PC (arch M-2) / CRITICAL fix: a PURE cross-cluster migration (a marker clustered in
// BOTH frames moves from group A to group B) has NO individual slot in the displayed
// buffer — it is in a Rep before and after. It must NOT be seeded: an unwritable tween
// is dropped on the first `advance_animations` tick, which (if it were the only tween)
// would empty the set the same frame → a spurious settle + an instant rep snap.
// Instead the frame renders as an ORDINARY rebuild (rep counts change, no snap, no
// extra settle frame).
#[cfg(feature = "marker-render")]
#[test]
fn migration_only_frame_does_not_snap_or_spurious_settle() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    // Two tight, well-separated clusters A (~27.50) and B (~27.70) at zoom 10.
    worker.apply_upsert_markers(vec![
        test_marker_at(1, 53.9, 27.500),
        test_marker_at(2, 53.9, 27.501),
        test_marker_at(3, 53.9, 27.499),
        test_marker_at(4, 53.9, 27.700),
        test_marker_at(5, 53.9, 27.701),
        test_marker_at(6, 53.9, 27.699),
    ]);
    set_zoom(&mut worker, 10.0);
    worker.prepare_marker_instances();
    let g = worker.prev_grouping.as_ref().unwrap();
    assert_eq!(g[0].groups.len(), 2, "two clusters A and B at zoom 10");
    // Neither cluster's members are individually addressable (both are Reps).
    for id in 1..=6u64 {
        assert!(!worker.slot_map.contains_key(&id), "id {id} lives in a Rep, no slot");
    }
    let rebuilds_before = worker.marker_rebuild_count;

    // Move marker 3 from A's vicinity into B's vicinity → A' = {1,2}, B' = {3,4,5,6}.
    // Marker 3 is a pure migrant: clustered (in a Rep) in BOTH the prev and new frame.
    worker.apply_set_marker_position(3, 53.9, 27.700);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    // No tween seeded — the migrant has no addressable slot in either buffer.
    assert!(
        worker.active_tweens.is_empty(),
        "a pure migrant is not seeded (unwritable tween)"
    );
    assert!(
        !worker.transition_active,
        "no transition committed for a purely-migration frame"
    );
    // Exactly ONE ordinary rebuild — no defer, no spurious extra settle frame.
    assert_eq!(
        worker.marker_rebuild_count,
        rebuilds_before + 1,
        "the migration frame is a single normal rebuild"
    );
    // The new grouping was recorded consistently by the ordinary rebuild path.
    let g2 = worker.prev_grouping.as_ref().unwrap();
    assert_eq!(g2[0].groups.len(), 2, "still two clusters (A' and B') after the migration");

    // Advancing leaves nothing dangling and never flips the gate on.
    worker.advance_animations(now);
    assert!(worker.active_tweens.is_empty(), "no tween left dangling");
    assert!(!worker.transition_active);
}

// PC (arch M-3, Fix 3 — accepted limitation): a PARTIAL merge INTO an already-existing
// rep animates ONLY the joining members. The pre-existing rep is excluded from tweening
// by construction (reps never own a `slot_map` slot), so it keeps its old centroid and
// pops (position + size bucket) at settle — a deliberately-pinned limitation.
#[cfg(feature = "marker-render")]
#[test]
fn partial_merge_into_existing_rep_animates_only_joiners() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    // 1,2,3 tight (a rep at every tested zoom); 4,5 on opposite sides — singletons at
    // zoom 13, close enough to join {1,2,3} when zoomed out to 6.
    worker.apply_upsert_markers(vec![
        test_marker_at(1, 53.9, 27.560),
        test_marker_at(2, 53.9, 27.561),
        test_marker_at(3, 53.9, 27.559),
        test_marker_at(4, 53.9, 27.590),
        test_marker_at(5, 53.9, 27.530),
    ]);
    // Baseline at zoom 13: {1,2,3} is a rep; 4,5 are individually-visible singletons.
    set_zoom(&mut worker, 13.0);
    worker.prepare_marker_instances();
    let g = worker.prev_grouping.as_ref().unwrap();
    assert_eq!(g[0].groups.len(), 1, "one rep {{1,2,3}} at zoom 13");
    assert_eq!(g[0].groups[0].member_ids.len(), 3);
    for id in [4u64, 5] {
        assert!(worker.slot_map.contains_key(&id), "id {id} is a singleton slot at zoom 13");
    }
    for id in [1u64, 2, 3] {
        assert!(!worker.slot_map.contains_key(&id), "id {id} lives in the rep, no slot");
    }

    let new_centroid = centroid_of(&[
        z0_of(53.9, 27.560),
        z0_of(53.9, 27.561),
        z0_of(53.9, 27.559),
        z0_of(53.9, 27.590),
        z0_of(53.9, 27.530),
    ]);

    // Zoom out to 6: 4,5 merge INTO the existing {1,2,3} rep → {1,2,3,4,5}.
    set_zoom(&mut worker, 6.0);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    assert!(worker.transition_active, "a merge crossing arms a transition");
    assert_eq!(
        active_member_ids(&worker),
        vec![4, 5],
        "ONLY the joining members animate; the existing rep {{1,2,3}} is not tweened"
    );
    for (id, real) in [(4u64, z0_of(53.9, 27.590)), (5, z0_of(53.9, 27.530))] {
        let tween = member_tween(&worker, id);
        assert!(z0_close(tween.from_z0, real), "joiner {id} from = its real position");
        assert!(z0_close(tween.to_z0, new_centroid), "joiner {id} to = the merged centroid");
    }
}

// PC (arch M-2, plan §D): a NEW crossing before settle restarts each affected tween
// from its CURRENT interpolated position, and `insert` OVERWRITES (never accumulates).
#[cfg(feature = "marker-render")]
#[test]
fn interrupted_transition_restarts_from_current_interpolated_position() {
    let mut worker = clustered_three_worker();

    // First crossing: zoom in → break-apart (seed at t0).
    set_zoom(&mut worker, 17.0);
    let t0 = Instant::now();
    worker.prepare_marker_instances_at(t0);
    assert_eq!(worker.active_tweens.len(), 3);
    // Capture the original tweens (by marker id) so we can compute their interpolated
    // midpoints; tweens are slot-keyed, so reverse-map through the slot map.
    let originals: HashMap<MarkerId, MoveTween> = active_member_tweens(&worker);
    let duration = Duration::from_millis(250);
    let mid = t0 + duration / 2;

    // Advance to the temporal midpoint, then a SECOND crossing (zoom back out).
    worker.advance_animations(mid);
    set_zoom(&mut worker, 4.0);
    worker.prepare_marker_instances_at(mid);

    assert_eq!(
        worker.active_tweens.len(),
        3,
        "insert OVERWRITES per slot — no accumulation, no leaked tween"
    );
    for id in 1..=3u64 {
        let expected_from = eased_z0(&originals[&id], mid);
        let restarted = member_tween(&worker, id);
        assert!(
            z0_close(restarted.from_z0, expected_from),
            "id {id} restarts from its current interpolated position {expected_from:?}, got {:?}",
            restarted.from_z0
        );
        assert_eq!(restarted.start, mid, "the restarted tween starts at `now`");
    }
}

// PC-9 (AC-16): a clustered-member move that stays WITHIN the same multi-member
// cluster yields an empty diff → the ordinary full rebuild runs, no tween is seeded.
#[cfg(feature = "marker-render")]
#[test]
fn within_cluster_move_falls_back_to_rebuild() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers(vec![
        test_marker_at(1, 53.9, 27.560),
        test_marker_at(2, 53.9, 27.561),
        test_marker_at(3, 53.9, 27.559),
    ]);
    set_zoom(&mut worker, 8.0);
    worker.prepare_marker_instances();
    let rebuilds_before = worker.marker_rebuild_count;

    // Nudge marker 1 a hair — it stays inside the same {1,2,3} cluster.
    worker.apply_set_marker_position(1, 53.9, 27.5605);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    assert!(worker.active_tweens.is_empty(), "within-cluster move = no animation (AC-16)");
    assert!(!worker.transition_active);
    assert!(
        worker.marker_rebuild_count > rebuilds_before,
        "the ordinary full rebuild still runs"
    );
}

// PC (backward compat): with the config disabled, a de-cluster crossing uses the
// instant swap — no tweens, an immediate rebuild.
#[cfg(feature = "marker-render")]
#[test]
fn disabled_config_uses_instant_swap() {
    let mut worker = clustered_three_worker();
    worker.cluster_anim_config = ClusterAnimationConfig {
        enabled: false,
        ..ClusterAnimationConfig::default()
    };
    let rebuilds_before = worker.marker_rebuild_count;

    set_zoom(&mut worker, 17.0);
    worker.prepare_marker_instances_at(Instant::now());

    assert!(worker.active_tweens.is_empty(), "disabled → no animation");
    assert!(!worker.transition_active);
    assert!(
        worker.marker_rebuild_count > rebuilds_before,
        "disabled → the instant rebuild runs immediately"
    );
}

// AC-25: a pure camera-only change (pan / sub-snapped zoom, no cluster-set change)
// arms no animation AND performs zero marker rebuilds.
#[cfg(feature = "marker-render")]
#[test]
fn camera_only_change_arms_no_animation() {
    let mut worker = clustered_three_worker();
    let rebuilds_before = worker.marker_rebuild_count;

    // A zoom change that does NOT cross the snapped integer (4.0 → 4.4 both floor
    // to 4) and no marker mutation: the AC-25 gate performs zero work.
    set_zoom(&mut worker, 4.4);
    worker.prepare_marker_instances_at(Instant::now());

    assert!(worker.active_tweens.is_empty(), "no cluster-set change → no animation");
    assert!(!worker.transition_active);
    assert_eq!(
        worker.marker_rebuild_count, rebuilds_before,
        "AC-25: a camera-only change rebuilds nothing"
    );
}

// Two tight, well-separated clusters A (~27.50) and B (~27.70): separate at zoom 10,
// one merged cluster at zoom 4. All 6 stay clustered across the crossing.
#[cfg(feature = "marker-render")]
fn two_clusters_markers() -> Vec<Marker> {
    vec![
        test_marker_at(1, 53.9, 27.500),
        test_marker_at(2, 53.9, 27.501),
        test_marker_at(3, 53.9, 27.499),
        test_marker_at(4, 53.9, 27.700),
        test_marker_at(5, 53.9, 27.701),
        test_marker_at(6, 53.9, 27.699),
    ]
}

// PC (rep animation): a zoom-OUT that MERGES two clusters into one seeds a REP tween
// per old cluster — each old rep slides from its own centroid to the combined
// centroid, keyed by its slot (min id). Membership is FLAT (all 6 stay clustered), so
// the group-count fall selects the merge branch: the rebuild is DEFERRED and the
// single merged rep materialises at settle.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_merge_animates_reps_to_combined_centroid() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers(two_clusters_markers());
    set_zoom(&mut worker, 10.0);
    worker.prepare_marker_instances();
    let g = worker.prev_grouping.as_ref().unwrap();
    assert_eq!(g[0].groups.len(), 2, "two separate clusters at zoom 10");
    // The two OLD reps live in the current buffer, keyed by their min ids (1 and 4).
    assert!(worker.rep_slot_map.contains_key(&1), "old rep A (min id 1) has a slot");
    assert!(worker.rep_slot_map.contains_key(&4), "old rep B (min id 4) has a slot");
    let rebuilds_before = worker.marker_rebuild_count;
    let a_centroid = centroid_of(&[z0_of(53.9, 27.500), z0_of(53.9, 27.501), z0_of(53.9, 27.499)]);
    let b_centroid = centroid_of(&[z0_of(53.9, 27.700), z0_of(53.9, 27.701), z0_of(53.9, 27.699)]);
    let merged = centroid_of(&[
        z0_of(53.9, 27.500), z0_of(53.9, 27.501), z0_of(53.9, 27.499),
        z0_of(53.9, 27.700), z0_of(53.9, 27.701), z0_of(53.9, 27.699),
    ]);

    // Zoom out to 4 → A and B collapse into one cluster.
    set_zoom(&mut worker, 4.0);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    assert!(worker.transition_active, "a cluster merge arms a transition");
    assert_eq!(
        worker.marker_rebuild_count, rebuilds_before,
        "a cluster merge DEFERS the clustered rebuild (reps kept until settle)"
    );
    assert_eq!(worker.active_tweens.len(), 2, "exactly the two old reps animate");
    assert!(
        active_member_ids(&worker).is_empty(),
        "no individual member tween — every marker stays clustered"
    );
    let ta = rep_tween(&worker, 1);
    assert!(z0_close(ta.from_z0, a_centroid), "rep A from its own old centroid");
    assert!(z0_close(ta.to_z0, merged), "rep A to the merged centroid");
    let tb = rep_tween(&worker, 4);
    assert!(z0_close(tb.from_z0, b_centroid), "rep B from its own old centroid");
    assert!(z0_close(tb.to_z0, merged), "rep B to the merged centroid");
}

// PC (rep animation): a zoom-IN that SPLITS one cluster into two seeds a REP tween per
// NEW cluster — each new rep emerges from the old centroid to its own new centroid,
// keyed by its slot (min id). Membership is FLAT, group count RISES → break-apart
// branch: the new de-clustered buffer is rebuilt FIRST so the new reps own slots.
#[cfg(feature = "marker-render")]
#[test]
fn cluster_split_animates_reps_from_old_centroid() {
    let mut worker = marker_worker();
    worker.apply_set_marker_layer(clustering_layer(16));
    worker.apply_upsert_markers(two_clusters_markers());
    // Baseline at zoom 4 → a single merged cluster {1..6} (rep keyed by min id 1).
    set_zoom(&mut worker, 4.0);
    worker.prepare_marker_instances();
    let g = worker.prev_grouping.as_ref().unwrap();
    assert_eq!(g[0].groups.len(), 1, "one merged cluster at zoom 4");
    assert_eq!(g[0].groups[0].member_ids.len(), 6);
    assert!(worker.rep_slot_map.contains_key(&1), "the single rep (min id 1) has a slot");
    let rebuilds_before = worker.marker_rebuild_count;
    let old_centroid = centroid_of(&[
        z0_of(53.9, 27.500), z0_of(53.9, 27.501), z0_of(53.9, 27.499),
        z0_of(53.9, 27.700), z0_of(53.9, 27.701), z0_of(53.9, 27.699),
    ]);
    let a_centroid = centroid_of(&[z0_of(53.9, 27.500), z0_of(53.9, 27.501), z0_of(53.9, 27.499)]);
    let b_centroid = centroid_of(&[z0_of(53.9, 27.700), z0_of(53.9, 27.701), z0_of(53.9, 27.699)]);

    // Zoom in to 10 → the cluster splits into A {1,2,3} and B {4,5,6}.
    set_zoom(&mut worker, 10.0);
    let now = Instant::now();
    worker.prepare_marker_instances_at(now);

    assert!(worker.transition_active, "a cluster split arms a transition");
    assert!(
        worker.marker_rebuild_count > rebuilds_before,
        "a cluster split rebuilds the split buffer FIRST (new reps gain slots)"
    );
    assert_eq!(worker.active_tweens.len(), 2, "exactly the two new reps animate");
    assert!(
        active_member_ids(&worker).is_empty(),
        "no individual member tween — every marker stays clustered"
    );
    // New reps addressable in the rebuilt buffer (min ids 1 and 4).
    let ta = rep_tween(&worker, 1);
    assert!(z0_close(ta.from_z0, old_centroid), "new rep A emerges from the OLD centroid");
    assert!(z0_close(ta.to_z0, a_centroid), "new rep A to its own new centroid");
    let tb = rep_tween(&worker, 4);
    assert!(z0_close(tb.from_z0, old_centroid), "new rep B emerges from the OLD centroid");
    assert!(z0_close(tb.to_z0, b_centroid), "new rep B to its own new centroid");
}

// PC (slot-keying): a REP whose min_id numerically equals an animating MEMBER's id
// must not collide — with slot keys they occupy distinct entries and both animate.
// (A natural single-store collision is impossible — a marker is either in a rep or an
// individual, never both — so this pins the KEYING directly: two tweens sharing id 5
// but at different slots. Keyed by id this map would hold one; keyed by slot, two.)
#[cfg(feature = "marker-render")]
#[test]
fn rep_tween_keyed_by_slot_not_id() {
    let mut worker = marker_worker();
    // Simulate a buffer where marker id 5 is an individual at slot 0 and a cluster rep
    // whose min_id is also 5 sits at slot 1.
    worker.slot_map.insert(5, 0);
    worker.rep_slot_map.insert(5, 1);
    let start = Instant::now();
    let d = Duration::from_millis(100);
    let member_slot = worker.slot_map[&5];
    let rep_slot = worker.rep_slot_map[&5];
    assert_ne!(member_slot, rep_slot, "member and rep of the shared id own distinct slots");
    worker.active_tweens.insert(
        member_slot,
        MoveTween { from_z0: (0.0, 0.0), to_z0: (10.0, 0.0), start, duration: d, easing: Easing::Linear },
    );
    worker.active_tweens.insert(
        rep_slot,
        MoveTween { from_z0: (100.0, 0.0), to_z0: (200.0, 0.0), start, duration: d, easing: Easing::Linear },
    );
    assert_eq!(
        worker.active_tweens.len(),
        2,
        "member id 5 and rep min_id 5 coexist — slot keys prevent the collision"
    );

    // Both advance independently to their own eased midpoints.
    worker.advance_animations(start + d / 2);
    assert_eq!(worker.active_tweens.len(), 2, "both still active mid-flight");
    let member = member_tween(&worker, 5);
    let rep = rep_tween(&worker, 5);
    assert_ne!(member.from_z0, rep.from_z0, "the shared id resolves to two distinct tweens");
    assert!(z0_close(eased_z0(&member, start + d / 2), (5.0, 0.0)), "member at its midpoint");
    assert!(z0_close(eased_z0(&rep, start + d / 2), (150.0, 0.0)), "rep at its midpoint");
}

// ==================================================================
// Phase-C live-clustering perf harness (hitch2 debug, gpu = None).
//
// Drives the REAL per-frame marker gate (`prepare_marker_instances_at` +
// `advance_animations`) of a worker with no GPU surface, so every CPU substep
// runs (build/cluster/diff/slot-map/tween) while the GPU upload is skipped —
// exactly the path the isolated `build_marker_instances`/coalesced-tick
// microbenches miss. Reproduces the desktop example's Spread marker layout and
// the steady-states the user hits (still hold, continuous zoom, pan). Run with:
//
//   cargo test -p osm-tile-engine --features desktop \
//       live_clustering_hitch2_harness -- --ignored --nocapture
//
// (debug build, matching the user's `cargo run` scenario). It prints, not
// asserts — a diagnostic, not a gate.
// ==================================================================

// Replicate `desktop.rs::build_group_batch` Spread distribution exactly (same
// grid + id-seeded jitter), so the group counts and cluster topology match what
// the running example produces.
#[cfg(feature = "marker-render")]
fn harness_spread_markers(count: usize, center_lat: f64, center_lon: f64, zoom: f64) -> Vec<Marker> {
    use osm_renderer::{DefaultPointStyle, MarkerIcon, MarkerOptions, MarkerShape, RgbaColor};
    // desktop.rs::jitter — splitmix64 over the marker id, mapped to [-1, 1).
    fn jitter(seed: u64) -> f64 {
        let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 32) as f64 / (u32::MAX as f64 + 1.0)) * 2.0 - 1.0
    }
    let viewport_half_deg = (720.0 / 2_f64.powf(zoom)).clamp(0.01, 80.0);
    let half_deg = viewport_half_deg; // Spread
    let cols = (count as f64).sqrt().ceil().max(1.0) as usize;
    let rows = count.div_ceil(cols).max(1);
    let style = DefaultPointStyle {
        shape: MarkerShape::Circle,
        color: RgbaColor([66, 133, 244, 255]),
        size_px: 16.0,
        stroke_width_px: 2.0,
        stroke_color: RgbaColor::WHITE,
    };
    let mut markers = Vec::with_capacity(count);
    for index in 0..count {
        let id = index as u64;
        let col = index % cols;
        let row = index / cols;
        let base_x = if cols > 1 { col as f64 / (cols - 1) as f64 } else { 0.5 };
        let base_y = if rows > 1 { row as f64 / (rows - 1) as f64 } else { 0.5 };
        let jx = jitter(id * 2) / (2.0 * cols as f64);
        let jy = jitter(id * 2 + 1) / (2.0 * rows as f64);
        let (fx, fy) = (base_x + jx, base_y + jy);
        let lon = (center_lon + (fx * 2.0 - 1.0) * half_deg).clamp(-180.0, 180.0);
        let lat = (center_lat + (fy * 2.0 - 1.0) * half_deg).clamp(-85.05, 85.05);
        let Ok(point) = osm_renderer::GeoPoint::new(lat, lon) else { continue };
        let options = MarkerOptions {
            icon: MarkerIcon::Default(style),
            min_zoom: 0,
            max_zoom: 22,
            ..MarkerOptions::default()
        };
        if let Ok(marker) = Marker::new(id, point, options) {
            markers.push(marker);
        }
    }
    markers
}

// A clustering layer matching the desktop demo: 60px radius, clusters across the
// whole demo zoom range (max_zoom 22), default Radial algorithm, min_points 2.
#[cfg(feature = "marker-render")]
fn harness_clustering_layer() -> MarkerLayer {
    let mut layer = MarkerLayer::new(LayerId::new("pins").unwrap(), 0);
    layer.cluster = Some(osm_renderer::ClusterOptions {
        radius: osm_renderer::ClusterRadius::Pixels(60.0),
        max_zoom: 22,
        ..osm_renderer::ClusterOptions::default()
    });
    layer
}

// Count multi-member groups the build produces at the current camera (validates
// H3: how many clusters G form at a realistic desktop layout).
#[cfg(feature = "marker-render")]
fn harness_group_count(worker: &RendererWorker) -> usize {
    let origin = worker.camera_center_z0();
    let out = crate::marker_render::build_marker_instances(
        &worker.state,
        origin,
        &worker.cluster_anim_config,
    );
    out.groupings
        .as_ref()
        .map(|g| g.iter().map(|l| l.groups.len()).sum())
        .unwrap_or(0)
}

// Drive one frame of the REAL gate at an explicit clock `now`, returning
// (prepare_ms, advance_ms) measured around the actual calls.
#[cfg(feature = "marker-render")]
fn harness_frame(worker: &mut RendererWorker, now: Instant) -> (f64, f64) {
    let p = Instant::now();
    worker.prepare_marker_instances_at(now);
    let prepare_ms = dur_ms(p.elapsed());
    let a = Instant::now();
    worker.advance_animations(now);
    let advance_ms = dur_ms(a.elapsed());
    (prepare_ms, advance_ms)
}

#[cfg(feature = "marker-render")]
fn run_hitch2_scenario(n: usize) {
    let base = Instant::now();
    let clock = |frame: u64| base + Duration::from_millis(16 * frame);

    let mut worker = marker_worker();
    worker.marker_trace_enabled = true;
    worker.apply_set_marker_layer(harness_clustering_layer());
    // Spread the markers at the initial zoom the user would spawn at (z2).
    worker.apply_upsert_markers(harness_spread_markers(n, 0.0, 0.0, 2.0));

    // ---- Baseline: one settled rebuild at z6 (inside the cluster band). ----
    set_zoom(&mut worker, 6.0);
    let (bp, _) = harness_frame(&mut worker, clock(0));
    let g = harness_group_count(&worker);
    eprintln!(
        "\n===== hitch2 harness  N={n}  (debug build) =====\n\
         baseline z6 rebuild: prepare={bp:.2}ms  build={build:.2}ms  groups G={g}  \
         instances(store len)={len}",
        build = worker.marker_trace.build_ms,
        len = worker.state.markers().len(),
    );

    // ---- H1/H2: STILL steady-state hold (camera fixed, in the cluster band). ----
    // No camera or store change for 120 frames: count how many frames still do a
    // full O(N) rebuild or seed a transition. A healthy gate does ZERO.
    let mut still_rebuilds = 0u32;
    let mut still_seeds = 0u32;
    let mut still_prepare_max = 0.0f64;
    for f in 1..=120u64 {
        let (pms, _ams) = harness_frame(&mut worker, clock(f));
        if worker.marker_trace.rebuild_happened {
            still_rebuilds += 1;
        }
        if worker.marker_trace.seed_happened {
            still_seeds += 1;
        }
        still_prepare_max = still_prepare_max.max(pms);
    }
    eprintln!(
        "STILL hold (120 frames, camera fixed z6): rebuilds={still_rebuilds}  seeds={still_seeds}  \
         transition_active={ta}  active_tweens={tw}  max_prepare={still_prepare_max:.2}ms",
        ta = worker.transition_active,
        tw = worker.active_tweens.len(),
    );

    // ---- H1: PAN steady-state (camera translating each frame, zoom fixed). ----
    let mut pan_rebuilds = 0u32;
    let mut pan_prepare_max = 0.0f64;
    for f in 121..=240u64 {
        // ~0.15 deg/frame, the desktop auto-pan step.
        let lon = 0.15 * (f - 120) as f64;
        worker
            .state
            .set_camera(MapCamera::new(0.0, lon, 6.0).unwrap())
            .unwrap();
        let (pms, _ams) = harness_frame(&mut worker, clock(f));
        if worker.marker_trace.rebuild_happened {
            pan_rebuilds += 1;
        }
        pan_prepare_max = pan_prepare_max.max(pms);
    }
    eprintln!(
        "PAN hold (120 frames, 0.15deg/frame z6): rebuilds={pan_rebuilds}  \
         max_prepare={pan_prepare_max:.2}ms"
    );

    // ---- H1/H3/H4: continuous ZOOM sweep (the crossing-heavy path). ----
    // Step the zoom in 0.25 increments z2→z14 and back, one frame each, so many
    // snapped-integer crossings fire. This is the sustained cost while the user
    // scroll-zooms over a clustered layer. Report the worst frame + its dominant
    // substep, and how many frames rebuilt / seeded.
    worker
        .state
        .set_camera(MapCamera::new(0.0, 0.0, 2.0).unwrap())
        .unwrap();
    let mut frame = 241u64;
    let mut zoom_rebuilds = 0u32;
    let mut zoom_seeds = 0u32;
    let mut worst_prepare = 0.0f64;
    let mut worst_line = String::new();
    let mut sum_prepare = 0.0f64;
    let mut sum_advance = 0.0f64;
    let mut count = 0u32;
    let mut zooms: Vec<f64> = Vec::new();
    let mut z = 2.0;
    while z <= 14.0 { zooms.push(z); z += 0.25; }
    z = 14.0;
    while z >= 2.0 { zooms.push(z); z -= 0.25; }
    for &zoom in &zooms {
        worker
            .state
            .set_camera(MapCamera::new(0.0, 0.0, zoom).unwrap())
            .unwrap();
        let (pms, ams) = harness_frame(&mut worker, clock(frame));
        frame += 1;
        count += 1;
        sum_prepare += pms;
        sum_advance += ams;
        if worker.marker_trace.rebuild_happened {
            zoom_rebuilds += 1;
        }
        if worker.marker_trace.seed_happened {
            zoom_seeds += 1;
        }
        if pms + ams > worst_prepare {
            worst_prepare = pms + ams;
            let t = &worker.marker_trace;
            worst_line = format!(
                "zoom={zoom:.2} snapped={snapped} prepare={pms:.2} advance={ams:.2} \
                 build={build:.2} seed_diff={seed:.2}(topeq={topeq:.2} involved={involved:.2} \
                 diff={diff:.2}) slot_map={slot:.2} tweens={tw} rebuild={rb} seeded={sd}",
                snapped = worker.state.camera().lower_tile_zoom(),
                build = t.build_ms,
                seed = t.seed_ms,
                topeq = t.topeq_ms,
                involved = t.involved_ms,
                diff = t.diff_ms,
                slot = t.slotmap_ms,
                tw = worker.active_tweens.len(),
                rb = t.rebuild_happened,
                sd = t.seed_happened,
            );
        }
    }
    eprintln!(
        "ZOOM sweep ({count} frames z2↔z14 @0.25): rebuilds={zoom_rebuilds}  seeds={zoom_seeds}  \
         avg_prepare={avgp:.2}ms  avg_advance={avga:.2}ms",
        avgp = sum_prepare / count as f64,
        avga = sum_advance / count as f64,
    );
    eprintln!("ZOOM worst frame ({worst_prepare:.2}ms total marker CPU): {worst_line}");

    // ---- Isolated single build cost at this N (what the microbench measures). ----
    set_zoom(&mut worker, 6.0);
    worker.mark_markers_dirty();
    worker.transition_active = false;
    worker.active_tweens.clear();
    let b = Instant::now();
    let _ = crate::marker_render::build_marker_instances(
        &worker.state,
        worker.camera_center_z0(),
        &worker.cluster_anim_config,
    );
    eprintln!("isolated build_marker_instances at N={n} z6: {:.2}ms", dur_ms(b.elapsed()));
}

#[cfg(feature = "marker-render")]
#[test]
#[ignore = "perf diagnostic harness; run explicitly with --ignored --nocapture"]
fn live_clustering_hitch2_harness() {
    run_hitch2_scenario(1700);
    run_hitch2_scenario(10_000);
}
