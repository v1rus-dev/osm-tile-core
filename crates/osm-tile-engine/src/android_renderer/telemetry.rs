use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use osm_core::TileId;
use osm_renderer::MapCamera;

#[derive(Debug, Default)]
pub(crate) struct TileTelemetry {
    pub(crate) decoded_hit: u64,
    pub(crate) decoded_miss: u64,
    pub(crate) decoded_evictions: u64,
    // Tiles evicted from the RAM cache while still in the protected plan (the
    // `evict_one` protected fallback fired). Canary for the fetch→evict
    // treadmill: must stay 0 in steady state now that the plan is capped.
    pub(crate) protected_evictions: u64,
    pub(crate) gpu_hit: u64,
    pub(crate) gpu_miss: u64,
    pub(crate) gpu_evictions: u64,
    pub(crate) gpu_upload_deferred: u64,
    pub(crate) upload_count: u64,
    upload_time_total_ns: u128,
    fetch_count: u64,
    fetch_time_total_ns: u128,
    decode_count: u64,
    decode_time_total_ns: u128,
    pub(crate) render_count: u64,
    render_time_total_ns: u128,
    // Worst single frame-to-frame interval (ms) within the current telemetry
    // interval; reset each interval in `log_telemetry_if_due`. Feeds the HUD's
    // min-fps (1000 / max) so single-frame stutters are visible. Inter-frame gaps
    // that spanned an idle recv()-block (a user pause between gestures) are
    // excluded when recorded in `write_stats_snapshot`, so this reflects real
    // rendered-frame worst cases rather than idle time.
    pub(crate) frame_ms_max: f32,
    pub(crate) render_visible_tiles: u64,
    pub(crate) render_drawn_tiles: u64,
    pub(crate) render_missing_tiles: u64,
    // Cumulative count of failed `TileLoaded` commands (network/decode errors).
    // Aggregated into the ~1s telemetry line instead of a per-failure log to keep
    // failure bursts off the render-worker hot path. Cumulative to match its
    // neighbors (render_count, render_missing_tiles), which are never reset.
    pub(crate) tile_load_failures: u64,
    // Worst single-command processing duration (ms) and its variant label within
    // the current telemetry interval. Reset each interval in
    // `log_telemetry_if_due` (alongside `frame_ms_max`). Diagnostic: reveals a
    // command handler dominating the inter-frame gap in `run`.
    pub(crate) worst_cmd_ms: f32,
    pub(crate) worst_cmd_kind: &'static str,
    // Input→render latency (ms): time from a SetCamera command being received to
    // the render frame that applies it. This is the real gesture-follow lag
    // metric — distinct from frame_ms_max, which deliberately excludes gesture
    // frames. Both the worst and the running-avg accumulators are per-interval:
    // reset each interval in `log_telemetry_if_due` (alongside frame_ms_max /
    // worst_cmd_ms) so the values track the current ~1s window, not the session.
    pub(crate) cam_latency_ms_max: f32,
    pub(crate) cam_latency_total_ms: f64,
    pub(crate) cam_latency_count: u64,
    pub(crate) camera_updates_received: u64,
    pub(crate) camera_updates_applied: u64,
    pub(crate) camera_updates_coalesced: u64,
    pub(crate) tile_requests_enqueued: u64,
    pub(crate) tile_requests_started: u64,
    pub(crate) queued_pruned: u64,
    pub(crate) queued_stale_skipped: u64,
    pub(crate) queued_active_deferred: u64,
    pub(crate) last_log: Option<Instant>,
}

impl TileTelemetry {
    pub(crate) fn avg_decode_ms(&self) -> f64 {
        if self.decode_count == 0 {
            return 0.0;
        }
        self.decode_time_total_ns as f64 / self.decode_count as f64 / 1_000_000.0
    }

    pub(crate) fn record_fetch(&mut self, elapsed: std::time::Duration) {
        self.fetch_count += 1;
        self.fetch_time_total_ns += elapsed.as_nanos();
    }

    pub(crate) fn record_decode(&mut self, elapsed: std::time::Duration) {
        self.decode_count += 1;
        self.decode_time_total_ns += elapsed.as_nanos();
    }

    pub(crate) fn record_upload(&mut self, elapsed: std::time::Duration) {
        self.upload_count += 1;
        self.upload_time_total_ns += elapsed.as_nanos();
    }

    pub(crate) fn record_render(&mut self, elapsed: Duration, stats: RenderStats) {
        self.render_count += 1;
        self.render_time_total_ns += elapsed.as_nanos();
        self.render_visible_tiles += stats.visible_tiles as u64;
        self.render_drawn_tiles += stats.drawn_tiles as u64;
        self.render_missing_tiles += stats.missing_tiles as u64;
    }

    pub(crate) fn avg_fetch_ms(&self) -> f64 {
        avg_ms(self.fetch_time_total_ns, self.fetch_count)
    }

    pub(crate) fn avg_upload_ms(&self) -> f64 {
        avg_ms(self.upload_time_total_ns, self.upload_count)
    }

    pub(crate) fn avg_render_ms(&self) -> f64 {
        avg_ms(self.render_time_total_ns, self.render_count)
    }

    pub(crate) fn record_cam_latency(&mut self, latency_ms: f32) {
        self.cam_latency_ms_max = self.cam_latency_ms_max.max(latency_ms);
        self.cam_latency_total_ms += latency_ms as f64;
        self.cam_latency_count += 1;
    }

    pub(crate) fn avg_cam_latency_ms(&self) -> f64 {
        if self.cam_latency_count == 0 {
            0.0
        } else {
            self.cam_latency_total_ms / self.cam_latency_count as f64
        }
    }
}

fn avg_ms(total_ns: u128, count: u64) -> f64 {
    if count == 0 {
        0.0
    } else {
        total_ns as f64 / count as f64 / 1_000_000.0
    }
}

/// Cap for the loader's recent-tile-event ring buffer (see [`PipelineTelemetry`])
/// and the copy carried in each [`TelemetrySnapshot`].
const TILE_EVENT_RING_CAP: usize = 64;

/// Stage a tile occupies as it moves through the loader pipeline. Surfaced in
/// [`TelemetrySnapshot::recent_tile_events`] for the HUD event log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TilePipelineStage {
    Queued,
    Fetching,
    Decoding,
    Loaded,
    Cancelled,
    Failed,
}

/// A single tile pipeline stage-transition, recorded by the loader thread and
/// sampled into each [`TelemetrySnapshot`] for the HUD event log. `latency_ms` is
/// the elapsed time for the stage just entered where meaningful (fetch/decode
/// duration), else 0. `generation` is the plan generation the tile belongs to.
#[derive(Debug, Clone, Copy)]
pub struct TileEvent {
    pub id: TileId,
    pub stage: TilePipelineStage,
    pub latency_ms: u32,
    /// Internal plan-generation order token (debug/telemetry only); its
    /// semantics are not a stable public guarantee.
    pub generation: u64,
}

/// Cross-thread pipeline telemetry: live per-stage counts plus a bounded ring of
/// recent stage-transition events. Written by the tile-loader thread (and the
/// decode pool for `decode_queue`), sampled by the renderer worker into each
/// `TelemetrySnapshot`. Mirrors the `latency_ms` `Arc<Atomic*>` sharing pattern —
/// cheap atomics for the loop's hot path, a short mutex-guarded ring for events.
#[derive(Clone)]
pub(crate) struct PipelineTelemetry {
    pub(crate) queued: Arc<AtomicUsize>,
    pub(crate) fetching: Arc<AtomicUsize>,
    pub(crate) decode_queue: Arc<AtomicUsize>,
    events: Arc<Mutex<VecDeque<TileEvent>>>,
}

impl PipelineTelemetry {
    pub(crate) fn new() -> Self {
        Self {
            queued: Arc::new(AtomicUsize::new(0)),
            fetching: Arc::new(AtomicUsize::new(0)),
            decode_queue: Arc::new(AtomicUsize::new(0)),
            events: Arc::new(Mutex::new(VecDeque::with_capacity(TILE_EVENT_RING_CAP))),
        }
    }

    /// Mark one item entering the decode channel (queue-depth +1). Paired with
    /// [`mark_decode_dequeued`](Self::mark_decode_dequeued); the raw gauge
    /// arithmetic lives in these two methods so the inc/dec sites cannot drift.
    pub(crate) fn mark_decode_enqueued(&self) {
        self.decode_queue.fetch_add(1, Ordering::Relaxed);
    }

    /// Mark one item leaving the decode channel (queue-depth -1), saturating at 0
    /// so a stray decrement can never underflow the unsigned gauge.
    pub(crate) fn mark_decode_dequeued(&self) {
        let _ = self
            .decode_queue
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(1))
            });
    }

    /// Record a stage transition; drops the oldest event past the ring cap.
    /// Called only from the loader thread, so the lock is never contended long.
    pub(crate) fn push_event(&self, id: TileId, stage: TilePipelineStage, latency_ms: u32, generation: u64) {
        if let Ok(mut events) = self.events.lock() {
            if events.len() == TILE_EVENT_RING_CAP {
                events.pop_front();
            }
            events.push_back(TileEvent {
                id,
                stage,
                latency_ms,
                generation,
            });
        }
    }

    /// Copy the ring into an owned `Vec` (newest last) so the render/main thread
    /// reads a plain value without holding the loader's lock.
    pub(crate) fn snapshot_events(&self) -> Vec<TileEvent> {
        self.events
            .lock()
            .map(|events| events.iter().copied().collect())
            .unwrap_or_default()
    }
}

/// Immutable, cheap-to-clone snapshot of the renderer's per-frame telemetry,
/// published once per frame into a shared `Arc<Mutex<..>>` for an out-of-crate
/// HUD/overlay to read (see [`AndroidMapRenderer::latest_stats`]). Kept free of
/// `wgpu`/egui types so it is a plain data carrier; the plumbing is harmless on
/// Android and therefore not gated by `target_os`.
#[derive(Debug, Clone, Default)]
pub struct TelemetrySnapshot {
    /// Instantaneous frames-per-second from the last frame-to-frame delta.
    pub fps: f32,
    /// Last frame-to-frame interval in milliseconds.
    pub avg_frame_ms: f32,
    /// Worst (maximum) single frame-to-frame interval seen within the current
    /// ~1s telemetry interval, reset each interval. Reveals single-frame stutters
    /// that the per-frame `avg_frame_ms` / `fps` hide; the minimum instantaneous
    /// fps is `1000 / max_frame_ms`.
    pub max_frame_ms: f32,
    pub avg_render_ms: f32,
    pub avg_fetch_ms: f32,
    pub avg_decode_ms: f32,
    pub avg_upload_ms: f32,
    /// Cumulative tiles enqueued for loading over the worker's lifetime.
    pub tiles_queued: u64,
    /// Tiles currently outstanding (requested by the worker, not yet returned).
    pub tiles_in_flight: u64,
    /// Cumulative GPU uploads performed.
    pub uploads_completed: u64,
    /// Cumulative GPU uploads skipped past the per-frame upload budget.
    pub uploads_deferred: u64,
    pub visible_tiles: usize,
    pub drawn_tiles: usize,
    pub missing_tiles: usize,
    pub ram_cache_bytes: usize,
    pub ram_cache_entries: usize,
    pub gpu_cache_bytes: usize,
    pub gpu_cache_entries: usize,
    /// Current camera zoom (fractional) and the integer tile-zoom the plan
    /// fetches at, read from the live camera by the renderer worker.
    pub zoom: f32,
    pub zoom_level: u32,
    /// Live per-pipeline-stage counts. `queued`/`fetching`/`decode_queue` are
    /// sampled from the tile-loader thread; `loaded` is the RAM-LRU entry count.
    pub queued: usize,
    pub fetching: usize,
    pub decode_queue: usize,
    pub loaded: usize,
    /// Size of the tile plan built this frame and the cap it was truncated to.
    /// `plan_size` should sit below `plan_cap`; when they touch, prefetch tiers
    /// are being dropped to keep the plan within the RAM cache.
    pub plan_size: usize,
    pub plan_cap: usize,
    /// Cumulative count of protected-plan tiles evicted from the RAM cache — the
    /// treadmill canary (see `TileTelemetry::protected_evictions`). Steady-state 0.
    pub protected_evictions: u64,
    /// Owned copy of the loader's recent tile stage-transition events (newest
    /// last, capped at `TILE_EVENT_RING_CAP`), cloned out of the shared ring so
    /// the HUD never holds the loader's lock.
    pub recent_tile_events: Vec<TileEvent>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct RenderStats {
    pub(crate) visible_tiles: usize,
    pub(crate) drawn_tiles: usize,
    pub(crate) missing_tiles: usize,
    pub(crate) drawn_visible_tile_ids: Vec<TileId>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CameraMotion {
    pub(crate) last_camera: Option<MapCamera>,
    pub(crate) last_update: Option<Instant>,
    pub(crate) velocity_tiles_per_sec: (f64, f64),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameTiming {
    pub(crate) last_frame: Option<Instant>,
    pub(crate) frame_interval: Duration,
}

// Per-frame marker-path timing accumulator (Phase-C perf diagnostics, opt-in via
// the `OSM_MARKER_FRAME_TRACE=1` env var). Purely additive instrumentation: every
// write is guarded by the cached `marker_trace_enabled` bool, so when the trace is
// off this struct is only reset (a handful of stores) and never read. It records
// the wall-clock cost of each substep of the real `render_frame` marker path so a
// slow frame can be attributed to a specific stage (clustering rebuild vs diff vs
// tween tick vs GPU) instead of guessed at. Milliseconds throughout.
#[cfg(feature = "marker-render")]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MarkerFrameTrace {
    // `build_marker_instances` (clustering `cluster()` + grouping snapshot + AC-29
    // sort) — non-zero only on a frame that actually rebuilt.
    pub(crate) build_ms: f64,
    // `groupings_topologically_equal` short-circuit check inside `try_seed_transition`.
    pub(crate) topeq_ms: f64,
    // `involved_positions` projection inside `try_seed_transition`.
    pub(crate) involved_ms: f64,
    // `diff_transitions` (the O(G²) `best_match_prev` diff) inside `try_seed_transition`.
    pub(crate) diff_ms: f64,
    // `rebuild_slot_map` inside `commit_full_rebuild`.
    pub(crate) slotmap_ms: f64,
    // Whole `try_seed_transition` call (covers topeq + involved + diff + a possible
    // break-apart commit + tween seeding).
    pub(crate) seed_ms: f64,
    // Whole `prepare_marker_instances_at` call.
    pub(crate) prepare_ms: f64,
    // Whole `advance_animations` coalesced-tween tick.
    pub(crate) anim_ms: f64,
    // Whether `build_marker_instances` ran this frame (a full O(N) rebuild landed).
    pub(crate) rebuild_happened: bool,
    // Whether a transition seeded this frame (`try_seed_transition` returned true).
    pub(crate) seed_happened: bool,
}

// Frame-time threshold (ms) above which the `OSM_MARKER_FRAME_TRACE` trace emits a
// per-frame breakdown line to stderr. ~16 ms is the 60 fps budget.
#[cfg(feature = "marker-render")]
pub(crate) const MARKER_FRAME_TRACE_BUDGET_MS: f64 = 16.0;

// Convert a `Duration` to fractional milliseconds for the frame trace.
#[cfg(feature = "marker-render")]
#[inline]
pub(crate) fn dur_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}
