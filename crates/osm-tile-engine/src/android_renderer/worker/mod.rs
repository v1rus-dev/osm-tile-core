use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::marker_render::HitModelSnapshot;
use osm_core::TileId;
use osm_loader::TileFormat;
use osm_renderer::{LayerId, MapCamera, MapLayer, RenderState, TileLayer, TilePlanPriority};
#[cfg(feature = "marker-render")]
use osm_renderer::{
    ClusterAnimationConfig, LayerGrouping, MarkerId, MarkerInterpolationConfig,
};

use super::budget::{MAX_COMMANDS_PER_FRAME, TARGET_FRAME_INTERVAL, TileCacheLimits};
use super::cache::{CpuTile, SizedLruCache};
use super::command::{RenderCommand, TileLoaderRequest};
use super::facade::PublishedHitState;
use super::gpu::GpuSurface;
#[cfg(not(target_os = "android"))]
use super::gpu::FrameOverlay;
use super::logging::{log_error, log_info, log_warn};
use super::telemetry::{
    CameraMotion, FrameTiming, MarkerFrameTrace, PipelineTelemetry, TelemetrySnapshot,
    TileTelemetry,
};
pub(crate) use self::transitions::{MoveTween, eased_z0};

mod frame;
mod markers;
mod tiles;
mod transitions;

pub(crate) struct RendererWorker {
    pub(crate) state: RenderState,
    surface_width_px: u32,
    surface_height_px: u32,
    // Latest surface density, retained so content insets can rebuild the viewport
    // without another resize (desktop HUD). Defaults to 1.0.
    surface_density: f64,
    // Content insets (physical px: left, top, right, bottom) applied when building
    // the render viewport. Zero on Android (never set), so the viewport is the
    // full surface there.
    content_insets: (f64, f64, f64, f64),
    pub(crate) loaded_tiles: SizedLruCache<CpuTile>,
    format: TileFormat,
    pub(crate) pending_tile_loads: HashSet<TileId>,
    /// Monotonic sequence tag for correlation and heap tie-breaking only — see
    /// `TileRequestMetadata::generation`. It is NOT a validity token: nothing may
    /// accept or reject a tile by comparing generations.
    pub(crate) request_generation: u64,
    last_camera_center: Option<(f64, f64)>,
    camera_velocity_hint: (f32, f32),
    pub(crate) pending_tile_priorities: HashMap<TileId, TilePlanPriority>,
    tile_requests: Sender<TileLoaderRequest>,
    pub(crate) gpu: Option<GpuSurface>,
    camera_motion: CameraMotion,
    frame_timing: FrameTiming,
    pub(crate) telemetry: TileTelemetry,
    cache_limits: TileCacheLimits,
    pub(crate) last_visible_zoom: Option<u32>,
    // Integer visible-tile set from the previous planned frame. The request
    // generation is bumped only when this set changes (in `render_frame`), not on
    // every camera delta — a continuous pinch/pan within one integer zoom level
    // keeps the set fixed, so still-pending tiles are not re-emitted every frame
    // (avoids the scheduler request-storm). See the bump site in `render_frame`.
    last_plan_visible_ids: HashSet<TileId>,
    // Plan size / cap from the most recent `build_tile_request_plan`, published
    // into each telemetry snapshot for the HUD.
    last_plan_size: usize,
    last_plan_cap: usize,
    protected_tile_ids: HashSet<TileId>,
    // Ancestor chain of the current visible tiles, kept resident so
    // `resolve_tile_draw` always has an upscaled fallback on zoom-in; protected
    // from both zoom- and capacity-eviction. Dedicated set — kept out of
    // `protected_tile_ids` so ancestors never leak into the request/prune pipeline.
    fallback_keep_ids: HashSet<TileId>,
    pub(crate) last_stable_tile_ids: Vec<TileId>,
    pub(crate) pending_camera: Option<MapCamera>,
    // Receipt instant of the un-applied camera in `pending_camera`, used to
    // measure input→render latency (see TileTelemetry cam_latency). When a newer
    // SetCamera coalesces over an un-applied one, the EARLIEST receipt is kept so
    // the metric reflects worst-case staleness. Cleared when the camera is taken
    // in `apply_pending_camera`.
    pending_camera_received_at: Option<Instant>,
    needs_render: bool,
    render_in_flight: bool,
    // Tracks whether the worker idle-blocked in recv() since the last rendered frame, so the
    // resulting inter-frame gap can be excluded from the worst-frame stutter metric (a user
    // pause, not a slow render).
    idle_wait_since_last_frame: bool,
    // Marker instance-buffer idle-cost gate (AC-25), distinct from `needs_render`:
    // it decides whether the marker instance buffer must be rebuilt, not whether a
    // frame is drawn. Armed two ways — (1) a marker command arm sets it directly
    // for immediacy, and (2) `take_markers_dirty` re-derives it from the marker
    // store's `generation()` delta, so a mutation made straight through
    // `markers_mut()` (bypassing the command path) still triggers exactly one
    // rebuild. T-9 consumes it in the render path (rebuild + record generation +
    // clear); an unrelated frame leaves it clear → zero marker work.
    #[cfg(feature = "marker-render")]
    pub(crate) markers_dirty: bool,
    // Marker-store `generation()` last consumed by a marker instance-buffer
    // rebuild; the baseline for the bypass-proof generation-delta derivation in
    // `take_markers_dirty`. Starts at 0 (a fresh store's generation), so any
    // pre-populated markers correctly read as dirty on the first consume.
    #[cfg(feature = "marker-render")]
    last_marker_generation: u64,
    // AC-25 instrumentation: how many times the marker instance buffer has been
    // (re)built. A frame with `markers_dirty` clear performs ZERO rebuilds, so N
    // unrelated frames leave this at its prior value; each marker change bumps it
    // exactly once. Asserted at the worker level (no GPU needed — the rebuild
    // DECISION is `take_markers_dirty`).
    #[cfg(feature = "marker-render")]
    pub(crate) marker_rebuild_count: u64,
    // Floating-origin reference `R` (zoom-0 world pixels) the CURRENT marker
    // instance buffer was built against. Re-based to the camera center on every
    // rebuild so each instance's `rel_offset_z0` stays tiny (f32-precise at high
    // zoom — see MarkerInstance). A large pan (past MARKER_ORIGIN_REBASE_PX) arms a
    // rebuild so `R` follows the camera; an ordinary move does not (AC-25).
    #[cfg(feature = "marker-render")]
    marker_origin_z0: (f64, f64),
    // Snapped integer zoom the CURRENT marker instance buffer's clustering was
    // computed at (AC-18/AC-25). Cluster output depends on the snapped zoom (T-6
    // projects to world-px at `lower_tile_zoom()`), so a snapped-zoom crossing
    // while clustering is active must arm a rebuild — but ONLY then. `None` until
    // the first rebuild (or after a forced resync); recorded on every rebuild so a
    // steady frame at the same snapped zoom does not re-cluster (AC-25). A
    // camera-only zoom that does not change `lower_tile_zoom()`, or a crossing
    // where no layer clusters at that zoom, leaves this untouched → zero rebuilds.
    #[cfg(feature = "marker-render")]
    pub(crate) last_cluster_zoom: Option<u32>,
    // Whether the CURRENTLY-built marker instance buffer is a clustered one (some
    // layer clustered at `last_cluster_zoom`). Needed to arm a rebuild when zooming
    // OUT of the clustering band: at the new snapped zoom no layer clusters, so
    // `clustering_active_at(new)` is false and would not arm — but the buffer still
    // holds zoom-`last_cluster_zoom` cluster reps that must be de-clustered (AC-14).
    // Init `false`; recorded on every rebuild; reset by `force_marker_resync`.
    #[cfg(feature = "marker-render")]
    pub(crate) buffer_is_clustered: bool,
    // Central cluster-animation control (Phase C). Passed into
    // `build_marker_instances` on every rebuild; when disabled the rebuild builds no
    // grouping snapshot and stays exactly its Phase-B cost. Default is enabled
    // (250ms EaseOut). The runtime setter (RenderCommand + facade) lands with the
    // tween runtime (T-6); the field exists now so the slot-map / grouping foundation
    // has a config to thread.
    #[cfg(feature = "marker-render")]
    pub(crate) cluster_anim_config: ClusterAnimationConfig,
    // Global feed position-interpolation config (per-marker `MarkerOptions::interpolate`
    // overrides it). Applied when a position update arrives; no rebuild on change.
    #[cfg(feature = "marker-render")]
    pub(crate) marker_interp_config: MarkerInterpolationConfig,
    // In-flight FEED position tweens, keyed by `MarkerId` (NOT slot like `active_tweens`)
    // and re-resolved to a slot each frame via `slot_map`. Perpetual + per-marker +
    // staggered, so — unlike the episodic cluster tweens — it must NOT freeze rebuilds
    // (never sets `transition_active`) and is NOT cancelled on rebuild/rebase (MoveTween
    // stores absolute z0 + reads `marker_origin_z0` per frame, so both are transparent).
    // Seeded in `apply_set_marker_position(s)`; drained by `advance_animations` on
    // completion and by remove/clear (else the redraw pump would burn frames forever).
    #[cfg(feature = "marker-render")]
    pub(crate) feed_tweens: HashMap<MarkerId, MoveTween>,
    // Tweenable `MarkerId → buffer slot` map, re-derived on every full rebuild from
    // the build's `SlotOwner::Marker(..)` entries ONLY — cluster reps are excluded by
    // construction (a member's real id never resolves to a rep's slot). The Phase-C
    // tween (T-5) writes marker positions through this map without a full rebuild;
    // built here now so the data is available. Empty until the first rebuild.
    #[cfg(feature = "marker-render")]
    pub(crate) slot_map: HashMap<MarkerId, u32>,
    // Tweenable `Rep min_id → buffer slot` map, re-derived on every full rebuild from the
    // build's `SlotOwner::Rep(min_id)` entries ONLY (the SEPARATE rep companion to
    // `slot_map`; reps stay excluded from `slot_map` by construction). Lets the Phase-C
    // rep animation (cluster merge / split) address a representative's slot the same way
    // member tweens address a marker's — so a rep's position can slide between centroids
    // instead of popping. Empty until the first clustered rebuild.
    #[cfg(feature = "marker-render")]
    pub(crate) rep_slot_map: HashMap<MarkerId, u32>,
    // The previous full rebuild's per-layer multi-member grouping snapshot (or `None`
    // when animations are disabled / nothing clustered). The transition-diff (T-4/T-6)
    // diffs the new grouping against this; stored here now so the foundation retains
    // it across rebuilds.
    #[cfg(feature = "marker-render")]
    pub(crate) prev_grouping: Option<Vec<LayerGrouping>>,
    // In-flight cluster break-apart / merge / split tweens (Phase C, T-5), keyed by the
    // target's BUFFER SLOT (not a `MarkerId`). The slot is resolved ONCE at seed time
    // (member via `slot_map`, rep via `rep_slot_map`) and stored as the key — the buffer
    // is stable for the duration of a transition (break-apart rebuilds-now then holds;
    // merge/split-merge defers), so `advance_animations` writes each tween at its stored
    // slot directly with no per-tick map lookup. Slot-keying also lets a rep and a member
    // that share an id (a rep's `min_id` IS a real member id) coexist without collision.
    // Seeded by the transition-diff (T-6); empty when nothing is animating. `insert`
    // overwrites any prior tween at the same slot (cancel-and-retarget on interruption).
    #[cfg(feature = "marker-render")]
    pub(crate) active_tweens: HashMap<u32, MoveTween>,
    // Set while `active_tweens` is non-empty: it gates `prepare_marker_instances` to
    // DEFER (not clear) the whole-buffer rebuild during a transition, so the per-frame
    // tween writes are not clobbered and an unrelated `generation`-bump is applied at
    // settle rather than dropped. Cleared when the last tween completes (settle) or on
    // a structural cancel (rebase / resync).
    #[cfg(feature = "marker-render")]
    pub(crate) transition_active: bool,
    // Reusable scratch for `advance_animations`: the per-frame `(slot, rel_offset_z0)`
    // batch handed to the ONE coalesced `write_marker_slot_positions` call. Retained and
    // cleared+refilled each tick so a K≈N break-apart pays no per-frame allocation.
    #[cfg(feature = "marker-render")]
    anim_write_scratch: Vec<(u32, [f32; 2])>,
    // Reusable scratch for the cluster-written slots in a frame — used only when feed
    // tweens overlap a cluster transition, to enforce cluster precedence without a
    // per-frame `HashSet` allocation. Empty (free) in the common feed-only case.
    #[cfg(feature = "marker-render")]
    cluster_slot_scratch: HashSet<u32>,
    // Opt-in per-frame marker-path timing (env `OSM_MARKER_FRAME_TRACE=1`), cached
    // once at construction so the hot path pays a single bool check, never an env
    // lookup. When set, `render_frame` emits a one-line stderr breakdown for any
    // frame slower than `MARKER_FRAME_TRACE_BUDGET_MS`.
    #[cfg(feature = "marker-render")]
    pub(crate) marker_trace_enabled: bool,
    // Scratch accumulator for the current frame's substep timings; reset at the top
    // of `prepare_marker_instances_at` and populated only when the trace is enabled.
    #[cfg(feature = "marker-render")]
    pub(crate) marker_trace: MarkerFrameTrace,
    // Latest committed hit-test model (individual markers + cluster reps), retained
    // so `publish_hit_state` can republish it alongside a fresh camera/viewport on a
    // camera-only move (which performs no rebuild — AC-25). Replaced on every
    // `commit_full_rebuild`; empty until the first rebuild.
    #[cfg(feature = "marker-render")]
    hit_model: Arc<HitModelSnapshot>,
    // Cross-thread publication target for `hit_model` + the current camera/viewport,
    // read by `AndroidMapRenderer::hit_test_at`. Same Arc-sharing model as `stats`.
    hit_state: Arc<Mutex<PublishedHitState>>,
    // Shared, last-writer-wins telemetry snapshot published once per frame.
    stats: Arc<Mutex<TelemetrySnapshot>>,
    // Cross-thread pipeline telemetry written by the tile-loader thread; sampled
    // into each `TelemetrySnapshot` in `write_stats_snapshot`.
    pipeline: PipelineTelemetry,
    // Prefetch gate; when false only current-visible tiles are requested/uploaded.
    // Never toggled on Android (default stays `true` → identical behavior).
    prefetch_enabled: bool,
    // Overlay awaiting a GpuSurface: `SetOverlay` may arrive before the surface
    // exists, so it is stashed here and moved into the surface once created.
    #[cfg(not(target_os = "android"))]
    pending_overlay: Option<Box<dyn FrameOverlay>>,
}

impl RendererWorker {
    pub(crate) fn new(
        state: RenderState,
        tile_requests: Sender<TileLoaderRequest>,
        format: TileFormat,
        stats: Arc<Mutex<TelemetrySnapshot>>,
        pipeline: PipelineTelemetry,
        // The shared publication target, or `None` to create a private one (tests that
        // never query hit state). Seeded with the state's current camera.
        hit_state: Option<Arc<Mutex<PublishedHitState>>>,
    ) -> Self {
        let hit_state = hit_state.unwrap_or_else(|| {
            Arc::new(Mutex::new(PublishedHitState {
                model: Arc::new(HitModelSnapshot::new()),
                camera: state.camera(),
                viewport: None,
                transition_active: false,
            }))
        });
        Self {
            state,
            surface_width_px: 0,
            surface_height_px: 0,
            surface_density: 1.0,
            content_insets: (0.0, 0.0, 0.0, 0.0),
            loaded_tiles: SizedLruCache::new(TileCacheLimits::default().ram_bytes),
            format,
            pending_tile_loads: HashSet::new(),
            request_generation: 0,
            last_camera_center: None,
            camera_velocity_hint: (0.0, 0.0),
            pending_tile_priorities: HashMap::new(),
            tile_requests,
            gpu: None,
            camera_motion: CameraMotion {
                last_camera: None,
                last_update: None,
                velocity_tiles_per_sec: (0.0, 0.0),
            },
            frame_timing: FrameTiming {
                last_frame: None,
                frame_interval: TARGET_FRAME_INTERVAL,
            },
            telemetry: TileTelemetry::default(),
            cache_limits: TileCacheLimits::default(),
            last_visible_zoom: None,
            last_plan_visible_ids: HashSet::new(),
            last_plan_size: 0,
            last_plan_cap: 0,
            protected_tile_ids: HashSet::new(),
            fallback_keep_ids: HashSet::new(),
            last_stable_tile_ids: Vec::new(),
            pending_camera: None,
            pending_camera_received_at: None,
            needs_render: false,
            render_in_flight: false,
            idle_wait_since_last_frame: false,
            #[cfg(feature = "marker-render")]
            markers_dirty: false,
            #[cfg(feature = "marker-render")]
            last_marker_generation: 0,
            #[cfg(feature = "marker-render")]
            marker_rebuild_count: 0,
            #[cfg(feature = "marker-render")]
            marker_origin_z0: (0.0, 0.0),
            #[cfg(feature = "marker-render")]
            last_cluster_zoom: None,
            #[cfg(feature = "marker-render")]
            buffer_is_clustered: false,
            #[cfg(feature = "marker-render")]
            cluster_anim_config: ClusterAnimationConfig::default(),
            #[cfg(feature = "marker-render")]
            marker_interp_config: MarkerInterpolationConfig::default(),
            #[cfg(feature = "marker-render")]
            feed_tweens: HashMap::new(),
            #[cfg(feature = "marker-render")]
            slot_map: HashMap::new(),
            #[cfg(feature = "marker-render")]
            rep_slot_map: HashMap::new(),
            #[cfg(feature = "marker-render")]
            prev_grouping: None,
            #[cfg(feature = "marker-render")]
            active_tweens: HashMap::new(),
            #[cfg(feature = "marker-render")]
            transition_active: false,
            #[cfg(feature = "marker-render")]
            anim_write_scratch: Vec::new(),
            #[cfg(feature = "marker-render")]
            cluster_slot_scratch: HashSet::new(),
            #[cfg(feature = "marker-render")]
            marker_trace_enabled: std::env::var("OSM_MARKER_FRAME_TRACE")
                .map(|v| v == "1")
                .unwrap_or(false),
            #[cfg(feature = "marker-render")]
            marker_trace: MarkerFrameTrace::default(),
            #[cfg(feature = "marker-render")]
            hit_model: Arc::new(HitModelSnapshot::new()),
            hit_state,
            stats,
            pipeline,
            prefetch_enabled: true,
            #[cfg(not(target_os = "android"))]
            pending_overlay: None,
        }
    }

    /// Short static label for a command variant, for the per-command trace in
    /// `run`. Cfg-gated variants (desktop overlay, marker commands) collapse to
    /// "Other" via the catch-all — the primary suspect for a gap is TileLoaded.
    fn render_command_label(command: &RenderCommand) -> &'static str {
        match command {
            RenderCommand::SurfaceCreated { .. } => "SurfaceCreated",
            RenderCommand::SurfaceDestroyed => "SurfaceDestroyed",
            RenderCommand::Resize { .. } => "Resize",
            RenderCommand::SetCamera(_) => "SetCamera",
            RenderCommand::AddTileLayer { .. } => "AddTileLayer",
            RenderCommand::RemoveLayer(_) => "RemoveLayer",
            RenderCommand::SetLayerVisible { .. } => "SetLayerVisible",
            RenderCommand::SetLayerOpacity { .. } => "SetLayerOpacity",
            RenderCommand::TileLoaded { .. } => "TileLoaded",
            RenderCommand::TileQueueStats { .. } => "TileQueueStats",
            RenderCommand::Shutdown => "Shutdown",
            _ => "Other",
        }
    }

    pub(crate) fn run(mut self, receiver: Receiver<RenderCommand>) {
        let runtime = match tokio::runtime::Runtime::new() {
            Ok(runtime) => runtime,
            Err(error) => {
                log_error(format!("failed to create renderer async runtime: {error}"));
                return;
            }
        };

        'run: loop {
            let timeout = self.time_until_next_frame();
            if timeout.is_none() {
                // Nothing to render: the worker is about to block in recv() waiting for the
                // next command (an idle pause between gestures). Mark it so the next
                // inter-frame gap is excluded from the worst-frame stutter metric.
                self.idle_wait_since_last_frame = true;
            }
            let recv_result = match timeout {
                Some(timeout) => receiver.recv_timeout(timeout),
                None => receiver.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };

            match recv_result {
                Ok(command) => {
                    // Greedily drain the channel before the single render_if_due()
                    // below. Invariant: without draining, every SetCamera costs a
                    // full vsync-locked frame (~16.3ms), capping the consumer at
                    // ~60 commands/s — below the 60-120/s MotionEvent rate — so the
                    // unbounded channel backlog grows monotonically under a gesture;
                    // the pending_camera.replace() coalescing only fires when
                    // commands are received in a batch between renders.
                    //
                    // Pairs with the camera_driven bypass in `render_if_due`: this
                    // loop coalesces a command burst into ONE frame, that bypass
                    // makes the resulting frame render without waiting out the
                    // self-pacing interval. Reason about the two together — either
                    // one alone re-introduces camera lag under a gesture.
                    //
                    // `.take(MAX_COMMANDS_PER_FRAME)` is a safety cap: a pathological
                    // flood must not defer the frame forever. `Take` stops before
                    // pulling item N+1, so nothing is consumed and dropped — the
                    // channel remainder is picked up by the next 'run iteration
                    // before its render.
                    for command in std::iter::once(command)
                        .chain(receiver.try_iter())
                        .take(MAX_COMMANDS_PER_FRAME)
                    {
                    // Time the processing of this single command to catch a handler
                    // that dominates the inter-frame gap (e.g. a TileLoaded burst).
                    // Only taken when a command is actually processed, not per-vsync;
                    // render_if_due() below is excluded (covered by avg_render).
                    let cmd_started = Instant::now();
                    let cmd_kind = Self::render_command_label(&command);
                    match command {
                    RenderCommand::SurfaceCreated { window } => {
                        log_info("surface created");
                        self.create_gpu_surface(window, &runtime);
                        self.mark_needs_render();
                    }
                    RenderCommand::SurfaceDestroyed => {
                        log_info("surface destroyed");
                        self.gpu = None;
                    }
                    RenderCommand::Resize {
                        width_px,
                        height_px,
                        density,
                    } => {
                        log_info(format!(
                            "resize surface width={} height={} density={:.2}",
                            width_px, height_px, density
                        ));
                        self.surface_width_px = width_px;
                        self.surface_height_px = height_px;
                        self.surface_density = density;
                        if let Some(gpu) = self.gpu.as_mut() {
                            gpu.configure(width_px, height_px);
                        }
                        self.apply_viewport();
                    }
                    #[cfg(not(target_os = "android"))]
                    RenderCommand::SetContentInsets {
                        left,
                        top,
                        right,
                        bottom,
                    } => {
                        self.content_insets = (left, top, right, bottom);
                        self.apply_viewport();
                    }
                    RenderCommand::SetCamera(camera) => {
                        self.telemetry.camera_updates_received += 1;
                        if self.pending_camera.replace(camera).is_some() {
                            self.telemetry.camera_updates_coalesced += 1;
                            // Coalescing over an un-applied camera: keep the earliest
                            // receipt so cam_latency reflects worst-case staleness.
                        } else {
                            self.pending_camera_received_at = Some(Instant::now());
                        }
                        self.mark_needs_render();
                    }
                    RenderCommand::AddTileLayer {
                        id,
                        url_template,
                        z_index,
                        opacity,
                        max_zoom,
                    } => {
                        if let Ok(id) = LayerId::new(id) {
                            let mut layer = TileLayer::new(id, url_template, z_index);
                            layer.common.opacity = opacity;
                            // Clamp to the engine ceiling so an out-of-range value can't
                            // fail layer validation; feeds the prefetch cap + zoom clamp.
                            layer.max_zoom = max_zoom.min(osm_core::MAX_ZOOM);
                            match self
                                .state
                                .layers_mut()
                                .add_or_replace(MapLayer::Tile(layer))
                            {
                                Ok(()) => {
                                    log_info("tile layer added or replaced");
                                    self.mark_needs_render();
                                }
                                Err(error) => {
                                    log_warn(format!("failed to add tile layer: {error}"))
                                }
                            }
                        }
                    }
                    RenderCommand::RemoveLayer(id) => {
                        if let Ok(id) = LayerId::new(id) {
                            self.state.layers_mut().remove(&id);
                            self.mark_needs_render();
                        }
                    }
                    RenderCommand::SetLayerVisible { id, visible } => {
                        if let Ok(id) = LayerId::new(id) {
                            match self.state.layers_mut().set_visible(&id, visible) {
                                Ok(()) => self.mark_needs_render(),
                                Err(error) => {
                                    log_warn(format!("failed to set layer visibility: {error}"))
                                }
                            }
                        }
                    }
                    RenderCommand::SetLayerOpacity { id, opacity } => {
                        if let Ok(id) = LayerId::new(id) {
                            match self.state.layers_mut().set_opacity(&id, opacity) {
                                Ok(()) => self.mark_needs_render(),
                                Err(error) => {
                                    log_warn(format!("failed to set layer opacity: {error}"))
                                }
                            }
                        }
                    }
                    RenderCommand::TileLoaded {
                        id,
                        tile,
                        error,
                        fetch_elapsed,
                        decode_elapsed,
                    } => {
                        self.handle_tile_loaded(id, tile, error, fetch_elapsed, decode_elapsed);
                    }
                    RenderCommand::TileQueueStats {
                        queued_pruned,
                        queued_stale_skipped,
                        queued_active_deferred,
                        tile_requests_started,
                    } => {
                        self.telemetry.queued_pruned += queued_pruned;
                        self.telemetry.queued_stale_skipped += queued_stale_skipped;
                        self.telemetry.queued_active_deferred += queued_active_deferred;
                        self.telemetry.tile_requests_started += tile_requests_started;
                    }
                    #[cfg(not(target_os = "android"))]
                    RenderCommand::SetOverlay(overlay) => {
                        if let Some(gpu) = self.gpu.as_mut() {
                            gpu.overlay = Some(overlay);
                        } else {
                            self.pending_overlay = Some(overlay);
                        }
                        self.mark_needs_render();
                    }
                    #[cfg(not(target_os = "android"))]
                    RenderCommand::ClearCache => {
                        log_info("clearing tile caches");
                        self.loaded_tiles.clear();
                        if let Some(gpu) = self.gpu.as_mut() {
                            gpu.uploaded_tiles.clear();
                            #[cfg(feature = "vector")]
                            gpu.uploaded_vector_tiles.clear();
                        }
                        self.pending_tile_loads.clear();
                        self.pending_tile_priorities.clear();
                        if self
                            .tile_requests
                            .send(TileLoaderRequest::ClearDiskCache)
                            .is_err()
                        {
                            log_warn("failed to request disk cache clear: tile loader is gone");
                        }
                        self.mark_needs_render();
                    }
                    #[cfg(not(target_os = "android"))]
                    RenderCommand::SetPrefetchEnabled(enabled) => {
                        self.prefetch_enabled = enabled;
                        self.mark_needs_render();
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::UpsertMarkers(markers) => {
                        self.apply_upsert_markers(markers);
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::SetMarkerLayer(layer) => {
                        self.apply_set_marker_layer(layer);
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::Select { id, selected } => {
                        self.apply_select(id, selected);
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::ToggleMarkerSelection(id) => {
                        self.apply_toggle_marker_selection(id);
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::SetMarkerPosition { id, lat, lon } => {
                        self.apply_set_marker_position(id, lat, lon);
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::SetMarkerPositions(positions) => {
                        self.apply_set_marker_positions(positions);
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::RemoveMarkers(ids) => {
                        self.apply_remove_markers(ids);
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::ClearMarkers => {
                        self.apply_clear_markers();
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::SetClusterAnimationConfig(config) => {
                        self.cluster_anim_config = config;
                        self.mark_needs_render();
                    }
                    #[cfg(feature = "marker-render")]
                    RenderCommand::SetMarkerInterpolationConfig(config) => {
                        // No rebuild needed — it changes only how the NEXT position
                        // update is applied (glide vs teleport).
                        self.marker_interp_config = config;
                        self.mark_needs_render();
                    }
                    RenderCommand::Shutdown => {
                        log_info("renderer worker shutting down");
                        // Exits the worker immediately, even mid-drain-batch.
                        break 'run;
                    }
                    }
                    let cmd_ms = cmd_started.elapsed().as_secs_f32() * 1_000.0;
                    if cmd_ms > self.telemetry.worst_cmd_ms {
                        self.telemetry.worst_cmd_ms = cmd_ms;
                        self.telemetry.worst_cmd_kind = cmd_kind;
                    }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.render_if_due();
                }
                Err(RecvTimeoutError::Disconnected) => break 'run,
            }

            self.render_if_due();
        }
    }

    fn mark_needs_render(&mut self) {
        self.needs_render = true;
    }
}
