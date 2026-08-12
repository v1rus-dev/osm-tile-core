use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
// The loader's channel plumbing moved into `tile_loader`, so bare `mpsc` is now
// named only by the `use super::*` test module.
#[cfg(test)]
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// Only the Android JNI bridge names the engine handle here now (the facade's
// `from_engine` moved with it into `facade`), so the import is Android-only.
#[cfg(all(feature = "mobile", target_os = "android"))]
use crate::mobile::OsmTileEngine;
use crate::tile_request_queue::{TileLoadRequest, TileRequestLane, TileRequestMetadata};
// The scheduler itself lives in `tile_loader` now; the tests still construct one.
#[cfg(test)]
use crate::tile_request_queue::TileRequestScheduler;
use crate::tile_retention::{ancestors_down_to_root, should_evict_for_zoom};
// JNI bindings are Android-only; the GPU core compiles without them off-Android.
#[cfg(target_os = "android")]
use jni::JNIEnv;
#[cfg(target_os = "android")]
use jni::objects::{JClass, JObject, JString};
#[cfg(target_os = "android")]
use jni::sys::{jboolean, jdouble, jdoubleArray, jfloat, jint, jlong};
// Re-exported so the out-of-crate desktop harness can name tile ids in the HUD
// pipeline event log without depending on `osm-core` directly.
pub use osm_core::TileId;
// The raster upload path moved into `gpu::upload`; the tests still build tiles.
#[cfg(test)]
use osm_loader::content::RasterTile;
// Re-exported so the desktop harness / JNI can name the format on the public
// constructor without depending on `osm-loader` directly.
pub use osm_loader::TileFormat;
use osm_renderer::{
    LayerId, MapCamera, MapLayer, RenderState, RenderViewport, TileLayer, TileLoadPlan,
    TilePlanOptions, TilePlanPriority, plan_tile_loads, position_tile,
};
// Marker command payloads — only reachable behind the GPU marker pass, so gated
// with the `marker-render` feature (never in a `mobile`-only graph).
// Hit-test plumbing types. `android_renderer` only ever compiles with `marker-render`
// on (both `desktop` and `android-renderer` enable it), so these resolve; they are
// left ungated so the ungated tile tests that construct a `RendererWorker` can pass a
// `PublishedHitState` seed.
use crate::marker_render::HitModelSnapshot;
#[cfg(feature = "marker-render")]
use osm_renderer::{
    ClusterAnimationConfig, Easing, LayerGrouping, Marker, MarkerId, MarkerInterpolationConfig,
    MarkerLayer, MarkerStore, MarkerTransition, diff_transitions, ease,
    groupings_topologically_equal, layer_fingerprints, lerp_z0,
};

mod budget;
mod cache;
mod command;
mod facade;
mod geometry;
mod gpu;
mod logging;
mod shaders;
mod surface_handle;
mod telemetry;
mod tile_loader;

use self::budget::*;
use self::cache::*;
use self::command::*;
pub use self::facade::*;
use self::geometry::*;
use self::gpu::*;
// `FrameOverlay` is the public desktop seam for compositing an out-of-crate HUD into
// the map frame, so it stays reachable at `android_renderer::FrameOverlay` (it does
// not exist on Android, where a plain glob would have nothing `pub` to re-export).
#[cfg(not(target_os = "android"))]
pub use self::gpu::FrameOverlay;
use self::logging::*;
// Shader sources/attributes are consumed by `gpu` now; the tests still reach for
// the sRGB helpers through `use super::*`.
#[cfg(test)]
use self::shaders::*;
use self::surface_handle::*;
// `DesktopWindowHandle` names the public desktop facade's surface parameter, so it
// stays reachable at `android_renderer::DesktopWindowHandle` (it does not exist on
// Android, where a plain glob would have nothing `pub` to re-export).
#[cfg(not(target_os = "android"))]
pub use self::surface_handle::DesktopWindowHandle;
pub use self::telemetry::*;
use self::tile_loader::*;

const DEFAULT_TILE_LAYER_ID: &str = "base";

struct RendererWorker {
    state: RenderState,
    surface_width_px: u32,
    surface_height_px: u32,
    // Latest surface density, retained so content insets can rebuild the viewport
    // without another resize (desktop HUD). Defaults to 1.0.
    surface_density: f64,
    // Content insets (physical px: left, top, right, bottom) applied when building
    // the render viewport. Zero on Android (never set), so the viewport is the
    // full surface there.
    content_insets: (f64, f64, f64, f64),
    loaded_tiles: SizedLruCache<CpuTile>,
    format: TileFormat,
    pending_tile_loads: HashSet<TileId>,
    /// Monotonic sequence tag for correlation and heap tie-breaking only — see
    /// `TileRequestMetadata::generation`. It is NOT a validity token: nothing may
    /// accept or reject a tile by comparing generations.
    request_generation: u64,
    last_camera_center: Option<(f64, f64)>,
    camera_velocity_hint: (f32, f32),
    pending_tile_priorities: HashMap<TileId, TilePlanPriority>,
    tile_requests: Sender<TileLoaderRequest>,
    gpu: Option<GpuSurface>,
    camera_motion: CameraMotion,
    frame_timing: FrameTiming,
    telemetry: TileTelemetry,
    cache_limits: TileCacheLimits,
    last_visible_zoom: Option<u32>,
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
    last_stable_tile_ids: Vec<TileId>,
    pending_camera: Option<MapCamera>,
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
    markers_dirty: bool,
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
    marker_rebuild_count: u64,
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
    last_cluster_zoom: Option<u32>,
    // Whether the CURRENTLY-built marker instance buffer is a clustered one (some
    // layer clustered at `last_cluster_zoom`). Needed to arm a rebuild when zooming
    // OUT of the clustering band: at the new snapped zoom no layer clusters, so
    // `clustering_active_at(new)` is false and would not arm — but the buffer still
    // holds zoom-`last_cluster_zoom` cluster reps that must be de-clustered (AC-14).
    // Init `false`; recorded on every rebuild; reset by `force_marker_resync`.
    #[cfg(feature = "marker-render")]
    buffer_is_clustered: bool,
    // Central cluster-animation control (Phase C). Passed into
    // `build_marker_instances` on every rebuild; when disabled the rebuild builds no
    // grouping snapshot and stays exactly its Phase-B cost. Default is enabled
    // (250ms EaseOut). The runtime setter (RenderCommand + facade) lands with the
    // tween runtime (T-6); the field exists now so the slot-map / grouping foundation
    // has a config to thread.
    #[cfg(feature = "marker-render")]
    cluster_anim_config: ClusterAnimationConfig,
    // Global feed position-interpolation config (per-marker `MarkerOptions::interpolate`
    // overrides it). Applied when a position update arrives; no rebuild on change.
    #[cfg(feature = "marker-render")]
    marker_interp_config: MarkerInterpolationConfig,
    // In-flight FEED position tweens, keyed by `MarkerId` (NOT slot like `active_tweens`)
    // and re-resolved to a slot each frame via `slot_map`. Perpetual + per-marker +
    // staggered, so — unlike the episodic cluster tweens — it must NOT freeze rebuilds
    // (never sets `transition_active`) and is NOT cancelled on rebuild/rebase (MoveTween
    // stores absolute z0 + reads `marker_origin_z0` per frame, so both are transparent).
    // Seeded in `apply_set_marker_position(s)`; drained by `advance_animations` on
    // completion and by remove/clear (else the redraw pump would burn frames forever).
    #[cfg(feature = "marker-render")]
    feed_tweens: HashMap<MarkerId, MoveTween>,
    // Tweenable `MarkerId → buffer slot` map, re-derived on every full rebuild from
    // the build's `SlotOwner::Marker(..)` entries ONLY — cluster reps are excluded by
    // construction (a member's real id never resolves to a rep's slot). The Phase-C
    // tween (T-5) writes marker positions through this map without a full rebuild;
    // built here now so the data is available. Empty until the first rebuild.
    #[cfg(feature = "marker-render")]
    slot_map: HashMap<MarkerId, u32>,
    // Tweenable `Rep min_id → buffer slot` map, re-derived on every full rebuild from the
    // build's `SlotOwner::Rep(min_id)` entries ONLY (the SEPARATE rep companion to
    // `slot_map`; reps stay excluded from `slot_map` by construction). Lets the Phase-C
    // rep animation (cluster merge / split) address a representative's slot the same way
    // member tweens address a marker's — so a rep's position can slide between centroids
    // instead of popping. Empty until the first clustered rebuild.
    #[cfg(feature = "marker-render")]
    rep_slot_map: HashMap<MarkerId, u32>,
    // The previous full rebuild's per-layer multi-member grouping snapshot (or `None`
    // when animations are disabled / nothing clustered). The transition-diff (T-4/T-6)
    // diffs the new grouping against this; stored here now so the foundation retains
    // it across rebuilds.
    #[cfg(feature = "marker-render")]
    prev_grouping: Option<Vec<LayerGrouping>>,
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
    active_tweens: HashMap<u32, MoveTween>,
    // Set while `active_tweens` is non-empty: it gates `prepare_marker_instances` to
    // DEFER (not clear) the whole-buffer rebuild during a transition, so the per-frame
    // tween writes are not clobbered and an unrelated `generation`-bump is applied at
    // settle rather than dropped. Cleared when the last tween completes (settle) or on
    // a structural cancel (rebase / resync).
    #[cfg(feature = "marker-render")]
    transition_active: bool,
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
    marker_trace_enabled: bool,
    // Scratch accumulator for the current frame's substep timings; reset at the top
    // of `prepare_marker_instances_at` and populated only when the trace is enabled.
    #[cfg(feature = "marker-render")]
    marker_trace: MarkerFrameTrace,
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

/// One in-flight cluster-transition position tween (Phase C, T-5). Interpolates a
/// marker from `from_z0` to `to_z0` in zoom-0 world pixels over `duration` starting at
/// `start`, using ABSOLUTE elapsed progress (`clamp01((now - start)/duration)`) — no
/// accumulated `last_tick`/dt, so a dropped frame never desyncs the animation.
#[cfg(feature = "marker-render")]
#[derive(Debug, Clone, Copy)]
struct MoveTween {
    from_z0: (f64, f64),
    to_z0: (f64, f64),
    start: Instant,
    duration: Duration,
    easing: Easing,
}

/// The eased zoom-0 world-pixel position of `tween` at `now` — the ONE formula shared
/// by the per-tick `advance_animations` loop AND (T-6) the interruption path (a
/// re-entrant tween's new `from` is `eased_z0(old_tween, now)`), so the two never use
/// two different curves. Progress is absolute (`elapsed / duration`, clamped to
/// `[0, 1]`); a zero-duration tween reads as complete (`t = 1`). `saturating_duration_since`
/// guards against `now < start`.
#[cfg(feature = "marker-render")]
fn eased_z0(tween: &MoveTween, now: Instant) -> (f64, f64) {
    let duration_s = tween.duration.as_secs_f32();
    let t = if duration_s > 0.0 {
        (now.saturating_duration_since(tween.start).as_secs_f32() / duration_s).clamp(0.0, 1.0)
    } else {
        1.0
    };
    lerp_z0(tween.from_z0, tween.to_z0, ease(tween.easing, t))
}

/// Total multi-member cluster membership across every layer of a grouping snapshot
/// (each snapshotted group has `count >= 2`). Used to detect the direction of a
/// snapped-zoom crossing (T-6): a monotonic crossing either RAISES membership
/// (markers merge into clusters → members LOSE their individual slots) or LOWERS it
/// (clusters break apart → members GAIN individual slots).
#[cfg(feature = "marker-render")]
fn membership_count(grouping: &[LayerGrouping]) -> usize {
    grouping
        .iter()
        .flat_map(|layer| layer.groups.iter())
        .map(|group| group.member_ids.len())
        .sum()
}

/// Total number of multi-member cluster groups across every layer of a grouping snapshot.
/// The secondary crossing-direction signal (T-6): when membership is FLAT (a pure rep
/// split / merge), a rising group count is a cluster SPLIT (break-apart branch) and a
/// falling one is a cluster MERGE (merge branch).
#[cfg(feature = "marker-render")]
fn group_count(grouping: &[LayerGrouping]) -> usize {
    grouping.iter().map(|layer| layer.groups.len()).sum()
}

/// Real zoom-0 world-pixel position of every marker in a group whose topology CHANGED
/// between `prev` and `next` — the `current_pos` map `diff_transitions` needs for a
/// break-apart child's `to` and a merge member's `from`. Projected straight from the
/// store the SAME way `build_marker_instances` projects (`project_to_world_pixels(.., 0)`),
/// so a tween endpoint lands byte-for-byte where a full rebuild would place the marker.
///
/// A group whose `(layer_idx, topology_fingerprint)` appears in BOTH frames is **stable**
/// — its members are never tweened (the diff marks them stable) — so projecting them is
/// wasted work and they are skipped. Cost is therefore O(members of *changed* groups),
/// narrower than the union of all involved members, and never the whole store. (A
/// fingerprint collision could at worst skip a member that needed projecting, dropping
/// one frame's tween for it — the same accepted, astronomically-unlikely degradation the
/// topology short-circuit carries.)
#[cfg(feature = "marker-render")]
fn involved_positions(
    store: &MarkerStore,
    prev: &[LayerGrouping],
    next: &[LayerGrouping],
) -> HashMap<MarkerId, (f64, f64)> {
    let fingerprints = |groupings: &[LayerGrouping]| -> HashSet<(usize, u64)> {
        layer_fingerprints(groupings).collect()
    };
    let prev_fps = fingerprints(prev);
    let next_fps = fingerprints(next);

    let mut ids: HashSet<MarkerId> = HashSet::new();
    // A prev group is stable iff its fingerprint also exists in next (and vice-versa);
    // only changed groups contribute members that might tween.
    for layer in prev.iter() {
        for group in &layer.groups {
            if next_fps.contains(&(layer.layer_idx, group.topology_fingerprint)) {
                continue;
            }
            ids.extend(group.member_ids.iter().copied());
        }
    }
    for layer in next.iter() {
        for group in &layer.groups {
            if prev_fps.contains(&(layer.layer_idx, group.topology_fingerprint)) {
                continue;
            }
            ids.extend(group.member_ids.iter().copied());
        }
    }
    let mut out = HashMap::with_capacity(ids.len());
    for id in ids {
        if let Some(marker) = store.get(id)
            && let Ok(z0) =
                osm_renderer::MapProjection::WebMercator.project_to_world_pixels(marker.point(), 0)
        {
            out.insert(id, z0);
        }
    }
    out
}

impl RendererWorker {
    fn new(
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

    fn run(mut self, receiver: Receiver<RenderCommand>) {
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

    // --- Marker commands + `markers_dirty` gate (AC-25) --------------------
    //
    // Each arm mutates the marker store (or the layer stack) owned by
    // `RenderState`, arms the marker dirty gate, and requests a frame. The
    // instance-buffer rebuild that consumes the gate lands in T-9; T-8 only wires
    // the command → state → flag plumbing.

    /// Insert-or-replace markers into the shared store. The store bump plus the
    /// direct `mark_markers_dirty` both arm the gate (belt and suspenders — one
    /// for immediacy, one bypass-proof).
    #[cfg(feature = "marker-render")]
    fn apply_upsert_markers(&mut self, markers: Vec<Marker>) {
        // Upsert = insert-or-replace: the upserted position wins immediately, so drop any
        // in-flight feed glide for these ids (else it would keep gliding to the STALE old
        // target, overwriting the upserted position). A client wanting a glide uses
        // `set_marker_position`. Mirrors the remove/clear feed-tween cleanup.
        for marker in &markers {
            self.feed_tweens.remove(&marker.id);
        }
        self.state.markers_mut().upsert_many(markers);
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Add or replace a marker layer (matched by `LayerId`). A layer change does
    /// NOT touch the marker-store generation, so the direct `mark_markers_dirty`
    /// is what arms the gate here — exactly the case the generation-delta
    /// derivation alone would miss. A layer swap can enable/disable/re-parameterise
    /// clustering, changing the marker SET the buffer holds (members ⇄ reps), so it
    /// also cancels any in-flight transition unconditionally: the tweens were seeded
    /// against the old layer's buffer and would otherwise ghost past the AC-25 zoom
    /// gate. Cancelling unconditionally is cheap (a `Vec::clear` + a bool) and safe
    /// even for a same-shape replacement — the settle rebuild rebuilds the buffer.
    #[cfg(feature = "marker-render")]
    fn apply_set_marker_layer(&mut self, layer: MarkerLayer) {
        match self
            .state
            .layers_mut()
            .add_or_replace(MapLayer::Marker(layer))
        {
            Ok(()) => {
                log_info("marker layer added or replaced");
                self.cancel_active_transition();
                self.mark_markers_dirty();
                self.mark_needs_render();
            }
            Err(error) => log_warn(format!("failed to add marker layer: {error}")),
        }
    }

    /// Select or deselect a marker by id (selection carries pinned-for-ordering
    /// semantics — AC-29). Both paths bump the store generation on a real change.
    #[cfg(feature = "marker-render")]
    fn apply_select(&mut self, id: MarkerId, selected: bool) {
        if selected {
            self.state.markers_mut().select(id);
        } else {
            self.state.markers_mut().deselect(id);
        }
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Toggle a marker's selection against the authoritative store state (marker-tap).
    /// Reads `is_selected` on the worker so the caller (which cannot see the store)
    /// needn't track it. The store's generation bump on a real change arms the rebuild
    /// so the AC-29 stacking key (selected → on top) refreshes next frame.
    #[cfg(feature = "marker-render")]
    fn apply_toggle_marker_selection(&mut self, id: MarkerId) {
        let selected = self.state.markers().is_selected(id);
        self.apply_select(id, !selected);
    }

    /// Remove all markers from the store, arming a rebuild so the emptied set is
    /// re-uploaded. `MarkerStore::clear` bumps the generation only when the store
    /// was non-empty, so the direct `mark_markers_dirty` here also covers a
    /// redundant clear of an already-empty store. Clearing the set is structural, so it
    /// must also cancel any in-flight transition — otherwise the AC-25 zoom gate would
    /// early-return and the live tweens would keep animating deleted markers (ghosts).
    #[cfg(feature = "marker-render")]
    fn apply_clear_markers(&mut self) {
        self.state.markers_mut().clear();
        self.cancel_active_transition();
        // Drop all feed tweens too — otherwise a glide for a now-deleted marker would
        // ghost AND keep the redraw pump alive forever (the #1 feed-leak risk).
        self.feed_tweens.clear();
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Remove specific markers by id, arming a rebuild so the shrunk set is re-uploaded.
    /// `MarkerStore::remove` bumps the generation per real removal; the direct
    /// `mark_markers_dirty` also covers an all-unknown-ids no-op. Removing markers is
    /// structural (it changes the set the tweens were seeded against), so — like
    /// `apply_clear_markers` — it cancels any in-flight transition, else the AC-25 zoom
    /// gate could early-return and live tweens would keep animating deleted markers.
    #[cfg(feature = "marker-render")]
    fn apply_remove_markers(&mut self, ids: Vec<MarkerId>) {
        for id in ids {
            self.state.markers_mut().remove(id);
            // Drop any feed tween for the removed id — otherwise it would ghost a
            // deleted marker AND keep the redraw pump alive forever (the #1 feed-leak).
            self.feed_tweens.remove(&id);
        }
        self.cancel_active_transition();
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Effective feed-interpolation for a marker: the per-marker
    /// `MarkerOptions::interpolate` override wins; `None` (or an unknown id) defers to
    /// the global `marker_interp_config.enabled`.
    #[cfg(feature = "marker-render")]
    fn marker_interpolates(&self, id: MarkerId) -> bool {
        self.state
            .markers()
            .get(id)
            .and_then(|marker| marker.options.interpolate)
            .unwrap_or(self.marker_interp_config.enabled)
    }

    /// Project a geo `(lat, lon)` to zoom-0 world px, or `None` if invalid.
    #[cfg(feature = "marker-render")]
    fn project_z0(lat: f64, lon: f64) -> Option<(f64, f64)> {
        osm_renderer::GeoPoint::new(lat, lon)
            .ok()
            .and_then(|point| {
                osm_renderer::MapProjection::WebMercator
                    .project_to_world_pixels(point, 0)
                    .ok()
            })
    }

    /// The `from` z0 for a new feed tween of `id`, captured BEFORE the store is updated
    /// to the target: a still-live feed tween's CURRENT eased position (retarget — the
    /// same interruption formula the cluster path uses), else the marker's current
    /// stored position. `None` when the id is unknown.
    #[cfg(feature = "marker-render")]
    fn feed_from_z0(&self, id: MarkerId, now: Instant) -> Option<(f64, f64)> {
        if let Some(existing) = self.feed_tweens.get(&id) {
            return Some(eased_z0(existing, now));
        }
        self.state
            .markers()
            .get(id)
            .and_then(|marker| Self::project_z0(marker.lat, marker.lon))
    }

    /// Seed (or retarget) a feed tween for `id`, gliding `from → to` over the global
    /// interpolation duration. `insert` overwrites any live tween (retarget). Linear
    /// easing: a perpetual feed is constant-velocity between updates, so a retarget mid-
    /// glide is seamless. Never touches `transition_active`.
    #[cfg(feature = "marker-render")]
    fn seed_feed_tween(&mut self, id: MarkerId, from: (f64, f64), to: (f64, f64), now: Instant) {
        self.feed_tweens.insert(
            id,
            MoveTween {
                from_z0: from,
                to_z0: to,
                start: now,
                duration: Duration::from_millis(u64::from(self.marker_interp_config.duration_ms)),
                easing: Easing::Linear,
            },
        );
    }

    /// Update one marker's stored position (Phase B, Conservative — AC-8/AC-11).
    /// The store is ALWAYS updated to the target (the truth); the store bump arms the
    /// AC-25 gate so `take_markers_dirty` coalesces N same-frame moves into one rebuild.
    /// When feed-interpolation is effective for this marker, a feed tween is seeded from
    /// its pre-update position to the new target so `advance_animations` glides it
    /// (masking the teleport, since it runs strictly after the rebuild); otherwise it
    /// teleports (any stale feed tween is dropped). Invalid lat/lon are rejected at the
    /// facade, so an `Err` here is defensive only. Unknown id → silent no-op (AC-15).
    /// AC-12: an O(1) rebase check at this call site.
    #[cfg(feature = "marker-render")]
    fn apply_set_marker_position(&mut self, id: MarkerId, lat: f64, lon: f64) {
        let now = Instant::now();
        let interpolate = self.marker_interpolates(id);
        // Capture `from` BEFORE set_position overwrites the stored position.
        let from = if interpolate {
            self.feed_from_z0(id, now)
        } else {
            None
        };
        match self.state.markers_mut().set_position(id, lat, lon) {
            Ok(true) => {
                self.arm_marker_rebase_if_far(lat, lon);
                if interpolate {
                    if let (Some(from), Some(to)) = (from, Self::project_z0(lat, lon)) {
                        self.seed_feed_tween(id, from, to, now);
                    }
                } else {
                    // Not interpolating → drop any stale glide so it teleports cleanly.
                    self.feed_tweens.remove(&id);
                }
                self.mark_markers_dirty();
                self.mark_needs_render();
            }
            Ok(false) => {} // unknown/removed id → silent no-op
            Err(error) => log_warn(format!("ignored invalid marker position: {error}")),
        }
    }

    /// Batch position update (AC-8/AC-15). One store bump (like `upsert_many`)
    /// for the whole slice → one coalesced rebuild — load-bearing for AC-13.
    /// `set_positions` handles best-effort partial success and returns the
    /// **deduped** ids it actually applied, so the O(1) AC-12 rebase check runs
    /// exactly once per moved marker — against its FINAL persisted position (read
    /// back from the store), never a second membership lookup and never a stale
    /// duplicate coordinate. Stays O(batch), never an O(all-markers) scan. Feed tweens
    /// are seeded per-id (one `mark_markers_dirty` for the whole slice, as before);
    /// each id's `from` is captured BEFORE `set_positions` overwrites the store.
    #[cfg(feature = "marker-render")]
    fn apply_set_marker_positions(&mut self, positions: Vec<(MarkerId, f64, f64)>) {
        let now = Instant::now();
        // Capture pre-update `from` z0 for every interpolating id (once per id) BEFORE
        // `set_positions` overwrites the store.
        let mut froms: HashMap<MarkerId, (f64, f64)> = HashMap::new();
        for &(id, ..) in &positions {
            if self.marker_interpolates(id)
                && !froms.contains_key(&id)
                && let Some(from) = self.feed_from_z0(id, now)
            {
                froms.insert(id, from);
            }
        }
        match self.state.markers_mut().set_positions(&positions) {
            Ok(applied) if !applied.is_empty() => {
                for id in applied {
                    // Read the marker's actually-persisted final position once
                    // (last-write-wins already resolved by the store) and run the
                    // AC-12 rebase check against it — not the raw batch entry,
                    // which for a duplicate id could be the overwritten stale one.
                    if let Some((lat, lon)) = self.state.markers().get(id).map(|m| (m.lat, m.lon)) {
                        self.arm_marker_rebase_if_far(lat, lon);
                        if self.marker_interpolates(id) {
                            if let (Some(from), Some(to)) =
                                (froms.get(&id).copied(), Self::project_z0(lat, lon))
                            {
                                self.seed_feed_tween(id, from, to, now);
                            }
                        } else {
                            self.feed_tweens.remove(&id);
                        }
                    }
                }
                self.mark_markers_dirty();
                self.mark_needs_render();
            }
            Ok(_) => {} // no known ids matched → silent no-op
            Err(error) => log_warn(format!("ignored invalid marker positions batch: {error}")),
        }
    }

    /// AC-12: O(1) floating-origin guard at the position-update call site. Projects
    /// the moved marker's NEW geo position to zoom-0 world px, measures its distance
    /// from the current instance-buffer origin `R` in current-zoom SCREEN px, and if
    /// it exceeds [`MARKER_ORIGIN_REBASE_PX`] arms the existing rebase/full-rebuild
    /// path (`force_marker_resync`), which re-bases `R` on the next rebuild. The
    /// per-frame pan check (`prepare_marker_instances`) only catches the CAMERA
    /// panning away from `R`; a marker that jumps far from `R` while the camera is
    /// stationary needs this call-site check. In Conservative the generation bump
    /// already guarantees a rebuild, so this is belt-and-suspenders for the extreme
    /// case; it is the precision guard AC-12 mandates be present at the call site.
    /// Whether a zoom-0 world-px point lies outside the origin-rebase budget: its
    /// delta from the current instance-buffer origin `R` (`marker_origin_z0`),
    /// projected to current-zoom SCREEN px, exceeds [`MARKER_ORIGIN_REBASE_PX`]
    /// (squared comparison, no sqrt). Shared by the AC-12 call-site guard
    /// (`arm_marker_rebase_if_far`) and the per-frame pan check
    /// (`prepare_marker_instances`) so the identical geometry lives in one place.
    #[cfg(feature = "marker-render")]
    fn z0_exceeds_rebase_budget(&self, z0: (f64, f64)) -> bool {
        let scale = 2_f64.powf(self.state.camera().zoom);
        let dx_px = (z0.0 - self.marker_origin_z0.0) * scale;
        let dy_px = (z0.1 - self.marker_origin_z0.1) * scale;
        dx_px * dx_px + dy_px * dy_px > MARKER_ORIGIN_REBASE_PX * MARKER_ORIGIN_REBASE_PX
    }

    #[cfg(feature = "marker-render")]
    fn arm_marker_rebase_if_far(&mut self, lat: f64, lon: f64) {
        let Ok(z0) = osm_renderer::GeoPoint::new(lat, lon).and_then(|point| {
            osm_renderer::MapProjection::WebMercator.project_to_world_pixels(point, 0)
        }) else {
            return;
        };
        if self.z0_exceeds_rebase_budget(z0) {
            self.force_marker_resync();
        }
    }

    /// Arm the marker instance-buffer dirty gate directly (command-arm path).
    #[cfg(feature = "marker-render")]
    fn mark_markers_dirty(&mut self) {
        self.markers_dirty = true;
    }

    /// Cancel any in-flight cluster transition and settle immediately. Called by every
    /// structural mutation that changes the marker SET the tweens were seeded against —
    /// a `force_marker_resync` (surface recreate / far rebase), the per-frame rebase-arm,
    /// a `ClearMarkers`, and a marker-layer swap. A tween is keyed by a buffer slot that
    /// only means anything against the buffer it was seeded from; once the set changes,
    /// every live tween is stale and, since the AC-25 gate early-returns when the zoom did
    /// not move, would keep animating now-deleted markers for up to `duration_ms` (ghost
    /// markers). Dropping the tweens + clearing `transition_active` lets the ordinary
    /// rebuild produce the canonical buffer with no half-applied animation.
    #[cfg(feature = "marker-render")]
    fn cancel_active_transition(&mut self) {
        self.active_tweens.clear();
        self.transition_active = false;
        // NOTE: `feed_tweens` are deliberately NOT cleared here (nor in
        // `force_marker_resync`). Unlike cluster tweens (slot-keyed, valid only against
        // a frozen buffer), feed tweens are id-keyed, store absolute z0, and re-resolve
        // their slot + read `marker_origin_z0` every frame — so a rebuild, a re-sort, or
        // a floating-origin rebase is transparent to them. Only an actual removal of the
        // marker invalidates a feed tween (handled in remove/clear).
    }

    /// Force the next `prepare_marker_instances` to rebuild + re-upload the instance
    /// buffer regardless of the store generation. Used after a GPU surface
    /// (re)creation: the new `MarkerPipeline` starts empty, but the marker store may
    /// be unchanged, so the generation-delta gate alone would never repopulate it
    /// and markers would silently vanish. Resetting the recorded generation to a
    /// sentinel (plus arming the flag) guarantees exactly one resync rebuild —
    /// mirroring how tiles reactively repopulate a fresh surface.
    #[cfg(feature = "marker-render")]
    fn force_marker_resync(&mut self) {
        self.markers_dirty = true;
        self.last_marker_generation = u64::MAX;
        // Drop the recorded cluster zoom so the forced rebuild re-clusters from
        // scratch and re-anchors it (the rebuild block records it again).
        self.last_cluster_zoom = None;
        self.buffer_is_clustered = false;
        // Cancel-on-structural-resync (T-5): a hard rebuild (surface recreate, or a
        // rebase via `arm_marker_rebase_if_far`) re-derives the slot map and buffer,
        // invalidating any in-flight tween. Clear the tweens and settle so the forced
        // rebuild produces the canonical buffer with no half-applied animation.
        self.cancel_active_transition();
    }

    /// The camera center in the zoom-0 world-pixel space (the space
    /// `MarkerInstance::rel_offset_z0` and the floating origin `R` live in). Depends
    /// only on lat/lon (z0), so a zoom-only change never moves it.
    #[cfg(feature = "marker-render")]
    fn camera_center_z0(&self) -> (f64, f64) {
        let camera = self.state.camera();
        osm_renderer::GeoPoint::new(camera.center_lat, camera.center_lon)
            .and_then(|center| {
                osm_renderer::MapProjection::WebMercator.project_to_world_pixels(center, 0)
            })
            .unwrap_or((0.0, 0.0))
    }

    /// Consume the marker dirty gate: return whether the instance buffer must be
    /// rebuilt and, if so, record the generation just consumed and clear the flag.
    ///
    /// Bypass-proof: before reading the flag it re-derives dirtiness from the
    /// store's `generation()` delta, so a mutation made straight through
    /// `markers_mut()` (outside a command arm, which would not have set the flag)
    /// still reports dirty exactly once. After a `true` result the recorded
    /// generation advances, so an unrelated frame that follows observes no delta
    /// and reports clean → zero rebuilds (AC-25). T-9 calls this in the render
    /// path; it is unused in T-8 outside tests.
    #[cfg(feature = "marker-render")]
    fn take_markers_dirty(&mut self) -> bool {
        let generation = self.state.markers().generation();
        if generation != self.last_marker_generation {
            self.markers_dirty = true;
        }
        let dirty = self.markers_dirty;
        if dirty {
            self.last_marker_generation = generation;
            self.markers_dirty = false;
        }
        dirty
    }

    /// Whether any marker layer actually produces clusters at `snapped_zoom` —
    /// full parity with `build_marker_instances`' clustering gate: the layer has
    /// `cluster: Some(opts)` AND `snapped_zoom <= opts.max_zoom` AND the layer is
    /// contributing (`common.visible` AND `layer.min_zoom <= snapped_zoom <=
    /// layer.max_zoom`). Used to decide whether a snapped-zoom crossing must arm a
    /// cluster recompute (AC-18) WITHOUT arming a wasted rebuild when output would
    /// be byte-identical (no clustering layer, layer hidden, or snapped outside a
    /// layer's / the cluster's zoom range) — that is what keeps AC-25 intact.
    ///
    /// It deliberately does NOT evaluate `layer.filter.matches` (whether a filter
    /// excludes every marker is a harder per-marker problem), so a crossing above a
    /// fully-filtered-out clustering layer can still arm one wasted — but correct —
    /// rebuild: an accepted, narrower scope than full per-marker parity.
    #[cfg(feature = "marker-render")]
    fn clustering_active_at(&self, snapped_zoom: u32) -> bool {
        self.state
            .layers()
            .layers()
            .iter()
            .any(|layer| matches!(layer, MapLayer::Marker(m) if m.clusters_at(snapped_zoom)))
    }

    /// Per-frame marker instance-buffer gate (AC-25). When `take_markers_dirty`
    /// reports a change, rebuild the instance list from the shared store, bump the
    /// instrumentation counter, and re-upload to the GPU (if a surface exists). A
    /// frame with no pending marker change does NOTHING here — zero rebuilds — so
    /// an unrelated trigger (tile prefetch) never touches the marker buffer. Kept
    /// separate from the per-frame uniform write (which is cheap and always runs in
    /// the marker pass), so a camera-only move is a pure uniform update.
    // Wall-clock entry retained for the pre-Phase-C worker tests (they don't animate,
    // so the exact `now` is irrelevant). `render_frame` calls `prepare_marker_instances_at`
    // directly with the frame's `now` so seeded tween starts share the exact instant
    // `advance_animations` then ticks against (t = 0 on the seed frame).
    #[cfg(all(test, feature = "marker-render"))]
    fn prepare_marker_instances(&mut self) {
        self.prepare_marker_instances_at(Instant::now());
    }

    /// Per-frame marker instance-buffer gate at an explicit `now` (Phase C, T-6): the
    /// `now` becomes the `start` of any tween this rebuild seeds and the sample point
    /// for a re-entrant tween's interrupted `from`, so the seed and the same-frame
    /// `advance_animations` agree on absolute progress.
    #[cfg(feature = "marker-render")]
    fn prepare_marker_instances_at(&mut self, now: Instant) {
        // Reset this frame's marker-path trace accumulator (zero-cost when the trace
        // is off — a handful of stores, never read).
        if self.marker_trace_enabled {
            self.marker_trace = MarkerFrameTrace::default();
        }
        let center_z0 = self.camera_center_z0();

        // Floating-origin re-base: if the camera has panned past the pixel budget
        // from the current reference `R`, arm a rebuild so instances are recomputed
        // against a fresh `R` (kept near the camera → f32-precise at high zoom).
        // Gated on a non-empty store: with nothing to place there is nothing to
        // re-base, and the initial `R` (0,0) would otherwise spuriously trip this.
        if !self.state.markers().is_empty() && self.z0_exceeds_rebase_budget(center_z0) {
            self.markers_dirty = true;
            // Cancel-on-structural-resync (rebase-arm branch, T-5): a floating-origin
            // rebase re-bases `R` and re-derives the slot map, invalidating every
            // in-flight tween's offset basis. A hard rebase must win NOW — cancel the
            // transition and settle so the ordinary rebuild below runs cleanly.
            self.cancel_active_transition();
        }

        // Phase-C tween gate (T-5, arch C-2). While a cluster transition is animating
        // (and no structural rebase above cancelled it), the per-frame tween writes own
        // the instance buffer. DEFER the whole-buffer rebuild to settle: skip the
        // cluster-crossing rebuild-arm below and do NOT call `take_markers_dirty`, so
        // `markers_dirty` is left SET (never cleared) — an unrelated `generation`-bump
        // on another layer mid-transition is applied by the settle rebuild, not dropped.
        // `advance_animations` clears `transition_active` when the last tween completes;
        // the NEXT frame then runs the ordinary rebuild (= settle).
        //
        // EXCEPTION — re-entrant crossing (interruption, plan §D, T-6). A NEW snapped-zoom
        // crossing (fast pinch-zoom) that arrives before settle must RE-TARGET the
        // in-flight tweens, not be deferred. Detect it exactly as the crossing-arm below
        // does (snapped moved off the animation's anchored `last_cluster_zoom`, and
        // clustering is involved at the new zoom or in the current buffer); on such a
        // crossing fall through so the interception re-diffs and re-seeds (its seed
        // reads each still-active tween's current interpolated position for the new
        // `from`, and `insert` overwrites — never accumulates). Any other frame defers.
        if self.transition_active {
            let snapped = self.state.camera().lower_tile_zoom();
            let re_entrant_crossing = self.last_cluster_zoom != Some(snapped)
                && (self.clustering_active_at(snapped) || self.buffer_is_clustered);
            if !re_entrant_crossing {
                return;
            }
            // Arm the rebuild so `take_markers_dirty` triggers the re-diff below.
            self.markers_dirty = true;
        }

        // Clustering output depends on the SNAPPED integer zoom (T-6 projects to
        // world-px at `lower_tile_zoom()`), so a snapped-zoom crossing while a layer
        // is actually clustering at that zoom must arm a recompute. This sees the
        // already-coalesced camera (a fast multi-level zoom between frames lands on
        // one snapped value here → one rebuild), and stays AC-25-safe: a camera-only
        // zoom that does not move `lower_tile_zoom()`, or a crossing where nothing
        // clusters, arms nothing.
        // Arm on a snapped-zoom change whenever clustering affects EITHER the new
        // snapped zoom OR the currently-built buffer. The `buffer_is_clustered`
        // clause is what handles zooming OUT of the band: at the new zoom nothing
        // clusters (so `clustering_active_at` is false), but the buffer still holds
        // stale cluster reps built at the old zoom that must be de-clustered (AC-14).
        let snapped = self.state.camera().lower_tile_zoom();
        if self.last_cluster_zoom != Some(snapped)
            && (self.clustering_active_at(snapped) || self.buffer_is_clustered)
        {
            self.markers_dirty = true;
        }

        if !self.take_markers_dirty() {
            return;
        }
        // Prospective floating-origin for this rebuild — re-based to the camera center
        // so the freshly built offsets are measured from near the camera. Committed by
        // the instant-rebuild and break-apart paths (both upload a new buffer). A
        // MERGE-defer keeps the CURRENT buffer + its old origin, so it must NOT adopt
        // this — handled inside `try_seed_transition`.
        let new_origin = center_z0;
        let new_clustered = self.clustering_active_at(snapped);

        // One full CPU rebuild. `groupings` is `Some` iff cluster animations are enabled
        // (the transition-diff's only consumer); on the disabled path it stays `None`.
        let build_t = self.marker_trace_enabled.then(Instant::now);
        let output = crate::marker_render::build_marker_instances(
            &self.state,
            new_origin,
            &self.cluster_anim_config,
        );
        if let Some(t) = build_t {
            self.marker_trace.build_ms = dur_ms(t.elapsed());
            self.marker_trace.rebuild_happened = true;
        }

        // Phase-C transition interception (T-6). When enabled and the per-layer diff of
        // this rebuild's grouping against `prev_grouping` is non-empty, seed an animated
        // break-apart / merge instead of an instant swap and handle the buffer per
        // direction; then this frame is done (`advance_animations` runs the first tick +
        // the redraw pump). An empty diff (camera-only crossing → AC-25, or a within-
        // cluster move → AC-16) or a disabled config falls through to the instant swap.
        let seed_t = self.marker_trace_enabled.then(Instant::now);
        if self.cluster_anim_config.enabled
            && self.try_seed_transition(&output, new_origin, snapped, new_clustered, now)
        {
            if let Some(t) = seed_t {
                self.marker_trace.seed_ms = dur_ms(t.elapsed());
                self.marker_trace.seed_happened = true;
            }
            return;
        }
        if let Some(t) = seed_t {
            // Seed evaluated but returned false (topology equal / empty diff / no
            // seedable subset) — still record how long the diff attempt cost.
            self.marker_trace.seed_ms = dur_ms(t.elapsed());
        }

        // Instant rebuild (Phase-B path / settle / disabled): commit the freshly built
        // buffer. Anchor the cluster zoom + clustered flag to this rebuild so the next
        // frame at the same snapped zoom does not double-rebuild and a later crossing
        // back out of the band still arms a de-cluster (AC-14/AC-25). `output.groupings`
        // is MOVED into the commit (no clone).
        self.commit_full_rebuild(
            &output.instances,
            &output.slots,
            output.groupings,
            output.hit_model,
            new_origin,
            snapped,
            new_clustered,
        );
    }

    /// Re-derive BOTH tweenable slot maps from a rebuild's per-slot owner tags: the member
    /// `MarkerId → slot` map from `Marker(..)` entries and the SEPARATE rep `min_id → slot`
    /// map from `Rep(..)` entries. Reps stay excluded from the member map by construction
    /// (a member's real id never resolves to a rep's slot); the rep map is what lets a
    /// representative be tweened on a cluster merge / split. Called on every full rebuild so
    /// a rebase / re-sort never leaves a stale slot index (Phase C, T-1).
    #[cfg(feature = "marker-render")]
    fn rebuild_slot_map(&mut self, slots: &[crate::marker_render::SlotOwner]) {
        self.slot_map.clear();
        self.rep_slot_map.clear();
        for (slot, owner) in slots.iter().enumerate() {
            match owner {
                crate::marker_render::SlotOwner::Marker(id) => {
                    self.slot_map.insert(*id, slot as u32);
                }
                crate::marker_render::SlotOwner::Rep(min_id) => {
                    self.rep_slot_map.insert(*min_id, slot as u32);
                }
            }
        }
    }

    /// Commit a freshly built marker buffer as the live one: anchor the cluster zoom +
    /// clustered flag, bump the rebuild count, re-derive the slot map, retain the grouping
    /// snapshot for the transition-diff (T-4/T-6), and upload the instances. Shared by the
    /// instant-swap path and the break-apart seed (identical commit order). `groupings` is
    /// taken by value so the instant path can MOVE `output.groupings` (no clone) while the
    /// break-apart path passes an owned clone (it still needs `output` afterwards).
    #[cfg(feature = "marker-render")]
    #[allow(clippy::too_many_arguments)]
    fn commit_full_rebuild(
        &mut self,
        instances: &[crate::marker_render::MarkerInstance],
        slots: &[crate::marker_render::SlotOwner],
        groupings: Option<Vec<LayerGrouping>>,
        hit_model: HitModelSnapshot,
        new_origin: (f64, f64),
        snapped: u32,
        new_clustered: bool,
    ) {
        self.marker_origin_z0 = new_origin;
        self.last_cluster_zoom = Some(snapped);
        self.buffer_is_clustered = new_clustered;
        self.marker_rebuild_count = self.marker_rebuild_count.saturating_add(1);
        let slotmap_t = self.marker_trace_enabled.then(Instant::now);
        self.rebuild_slot_map(slots);
        if let Some(t) = slotmap_t {
            self.marker_trace.slotmap_ms += dur_ms(t.elapsed());
        }
        self.prev_grouping = groupings;
        // Adopt the freshly built hit model as the live one and publish it (with the
        // current camera/viewport) for `hit_test_at`. Bound to the commit point so hit
        // timing tracks the on-screen buffer: a break-apart commits now, a merge defers
        // its commit to settle — both keep the published model in sync automatically.
        self.hit_model = Arc::new(hit_model);
        self.publish_hit_state();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.upload_marker_instances(instances, new_origin);
        }
    }

    /// Publish the FULL hit-test inputs — committed `model` + live camera/viewport +
    /// the transition flag — into the shared `hit_state` for the caller thread's
    /// `hit_test_at`. Used ONLY by the model-owning paths (`commit_full_rebuild` and
    /// the `try_seed_transition` seed tail); a camera/viewport-only refresh must use
    /// [`refresh_published_camera_viewport`](Self::refresh_published_camera_viewport)
    /// instead, so it can never republish `transition_active`/`model` together.
    /// Locks only briefly; a poisoned lock is ignored (best-effort, like `latest_stats`).
    ///
    /// `transition_active` mirrors the worker's own flag, which stays true from the
    /// seed until the last tween completes. It is deliberately NOT re-published inside
    /// `advance_animations`' settle nor `cancel_active_transition`: the model only
    /// becomes consistent with the settled GPU buffer at the settle+1
    /// `commit_full_rebuild` (break-apart re-affirms the static buffer; merge
    /// materialises the reps), so leaving the flag true until that commit republishes
    /// it `false` — atomically with the settled `model` — keeps the suppression window
    /// exactly as long as the model is out of sync. Because ONLY this method writes the
    /// flag+model pair, the flag can transition true→false solely alongside the
    /// settled model swap; the camera/viewport refresh path cannot clear it early.
    #[cfg(feature = "marker-render")]
    fn publish_hit_state(&self) {
        if let Ok(mut published) = self.hit_state.lock() {
            published.model = self.hit_model.clone();
            published.camera = self.state.camera();
            published.viewport = self.state.viewport();
            published.transition_active = self.transition_active;
        }
    }

    /// Refresh ONLY the published `camera`/`viewport` (the transform `hit_test_at` maps
    /// taps through), leaving `model` and `transition_active` exactly as last published.
    /// Used by the camera-only move (AC-25: no rebuild) and the viewport rebuild, which
    /// must never republish the transition flag: doing so could pair a `false` flag with
    /// a still-pre-settle `model` in the tick between a tween completing / a structural
    /// cancel (both flip the worker flag without publishing) and the settle
    /// `commit_full_rebuild`. Keeping this path off `model`/`transition_active` preserves
    /// the true→false-only-with-settled-model invariant. O(1) under the lock.
    #[cfg(feature = "marker-render")]
    fn refresh_published_camera_viewport(&self) {
        if let Ok(mut published) = self.hit_state.lock() {
            published.camera = self.state.camera();
            published.viewport = self.state.viewport();
        }
    }

    /// Try to intercept a pending full rebuild as an animated cluster break-apart /
    /// merge (Phase C, T-6). `output` is this frame's freshly built buffer (origin
    /// `new_origin`, snapped zoom `new_snapped`, `new_clustered` = whether it clusters).
    ///
    /// Returns `false` — leaving all worker state untouched — when there is nothing to
    /// animate: no previous grouping to diff against (first rebuild), or the per-layer
    /// [`diff_transitions`] is empty (camera-only crossing → AC-25, or a within-cluster
    /// move → AC-16). The caller then performs the ordinary instant rebuild.
    ///
    /// Returns `true` after seeding `active_tweens` and handling the buffer by DIRECTION
    /// (a monotonic snapped-zoom crossing is entirely one or the other):
    /// - **Break-apart** (membership FALLS — members gain individual slots): upload the
    ///   new de-clustered buffer FIRST so the members have slots + `slot_map` entries,
    ///   then seed tweens `old centroid → real position`. The same-frame first tick
    ///   collapses them back to the old centroid (t = 0); later frames animate outward.
    /// - **Merge** (membership RISES or holds — members lose individual slots): DEFER the
    ///   clustered rebuild (keep the current de-clustered buffer + `slot_map` + origin so
    ///   members keep their slots), seed tweens `real position → new centroid`; the
    ///   deferred rebuild lands at settle and materialises the reps.
    ///
    /// Interruption (plan §D): a tween already live for an id restarts from its CURRENT
    /// interpolated position (`eased_z0`), and `insert` overwrites — never accumulates.
    #[cfg(feature = "marker-render")]
    fn try_seed_transition(
        &mut self,
        output: &crate::marker_render::MarkerBuildOutput,
        new_origin: (f64, f64),
        new_snapped: u32,
        new_clustered: bool,
        now: Instant,
    ) -> bool {
        // Both groupings are required to diff. `groupings` is `Some` here (enabled), and
        // `prev_grouping` is `None` only on the very first rebuild (nothing to animate
        // from) or right after a structural resync.
        let Some(new_grouping) = output.groupings.as_ref() else {
            return false;
        };
        let Some(prev_grouping) = self.prev_grouping.as_ref() else {
            return false;
        };

        // Cheap topology short-circuit (perf MAJOR). If no cluster's member SET changed
        // between frames — the common depot case: hundreds of stable clusters, a few
        // Phase-B movers that stay within their cluster — the diff is provably empty. Skip
        // the O(G²) `diff_transitions` + the involved-position projection entirely and let
        // the caller do the ordinary rebuild (this is also the AC-25 camera-only crossing
        // and the AC-16 within-cluster move). O(clusters), never O(N markers).
        let topeq_t = self.marker_trace_enabled.then(Instant::now);
        let topeq = groupings_topologically_equal(prev_grouping, new_grouping);
        if let Some(t) = topeq_t {
            self.marker_trace.topeq_ms = dur_ms(t.elapsed());
        }
        if topeq {
            return false;
        }

        let involved_t = self.marker_trace_enabled.then(Instant::now);
        let current_pos = involved_positions(self.state.markers(), prev_grouping, new_grouping);
        if let Some(t) = involved_t {
            self.marker_trace.involved_ms = dur_ms(t.elapsed());
        }
        let diff_t = self.marker_trace_enabled.then(Instant::now);
        let transitions = diff_transitions(prev_grouping, new_grouping, &current_pos);
        if let Some(t) = diff_t {
            self.marker_trace.diff_ms = dur_ms(t.elapsed());
        }
        if transitions.is_empty() {
            // No membership change (camera-only crossing / within-cluster move) → let the
            // caller do the ordinary instant rebuild. Worker state untouched.
            return false;
        }

        // Direction of the crossing. `is_break_apart` is a single GLOBAL binary flag that
        // decides which buffer the animation runs against:
        //   - break-apart (rebuild the NEW buffer NOW): members gain individual slots and
        //     newly-SPLIT reps gain their own slots, so both are addressable to tween.
        //   - merge (DEFER the rebuild, keep the current buffer): merging members keep their
        //     slots and MERGING reps keep theirs until the settle rebuild materialises the
        //     combined rep.
        // Total clustered membership is the primary signal — FALLING = a member break-apart,
        // RISING = a member merge. A pure REP split / merge keeps every member clustered, so
        // membership is FLAT; the group COUNT then decides (more groups → a cluster SPLIT →
        // break-apart branch; fewer groups → a cluster MERGE → merge branch). A monotonic
        // snapped-zoom crossing keeps these consistent; a mixed cross-layer frame degrades
        // gracefully (losing-direction tweens fail the seedable check below and are dropped;
        // the settle rebuild fixes those layers). No corruption, at worst a missed
        // sub-animation on the rarer direction.
        let prev_members = membership_count(prev_grouping);
        let new_members = membership_count(new_grouping);
        let is_break_apart = if new_members != prev_members {
            new_members < prev_members
        } else {
            group_count(new_grouping) > group_count(prev_grouping)
        };
        // (immutable borrows of `self.prev_grouping` / `output.groupings` end here —
        // `transitions` and the counts are owned.)

        // SEEDABLE subset (CRITICAL). A tween can only be driven if its target will own an
        // INDIVIDUAL slot in the buffer displayed during the animation. A MEMBER resolves
        // through `slot_map`, a REP through `rep_slot_map`. A target with no slot would be a
        // stale write and, if it emptied the tween set the same frame, a spurious settle +
        // snap — so it is excluded here (a pure cross-cluster migrant, in a Rep in BOTH
        // frames, is addressable in NEITHER map → correctly dropped). Addressability by
        // direction:
        //   - break-apart: the NEW buffer is uploaded now → address via `output.slots`
        //     (member `Marker(id)` / rep `Rep(min_id)`).
        //   - merge: the CURRENT buffer is kept → address via the live `slot_map` /
        //     `rep_slot_map`.
        let seedable: Vec<&MarkerTransition> = if is_break_apart {
            // Both sets are filled from `output.slots` (one insert per slot), so size to
            // it up front to avoid rehash growth on the O(N) fill.
            let mut new_marker_ids: HashSet<MarkerId> = HashSet::with_capacity(output.slots.len());
            let mut new_rep_ids: HashSet<MarkerId> = HashSet::with_capacity(output.slots.len());
            for owner in &output.slots {
                match owner {
                    crate::marker_render::SlotOwner::Marker(id) => {
                        new_marker_ids.insert(*id);
                    }
                    crate::marker_render::SlotOwner::Rep(min_id) => {
                        new_rep_ids.insert(*min_id);
                    }
                }
            }
            transitions
                .iter()
                .filter(|t| {
                    if t.is_rep {
                        new_rep_ids.contains(&t.id)
                    } else {
                        new_marker_ids.contains(&t.id)
                    }
                })
                .collect()
        } else {
            transitions
                .iter()
                .filter(|t| {
                    if t.is_rep {
                        self.rep_slot_map.contains_key(&t.id)
                    } else {
                        self.slot_map.contains_key(&t.id)
                    }
                })
                .collect()
        };
        if seedable.is_empty() {
            // Nothing individually animatable this frame (e.g. a purely-migration frame:
            // every changed marker is clustered in both frames). Do NOT commit to a
            // transition — leave all worker state untouched and return false so the caller
            // runs the ordinary instant rebuild (rep counts change with NO individual snap
            // and NO extra settle frame), recording `prev_grouping = new` consistently.
            return false;
        }

        let duration = Duration::from_millis(u64::from(self.cluster_anim_config.duration_ms));
        let easing = self.cluster_anim_config.easing;

        // Interruption support (break-apart only). The break-apart rebuild below REASSIGNS
        // slots, invalidating the slot-keyed tweens still in flight. Capture their current
        // on-screen position keyed by the STABLE identity (member id / rep min_id) via the
        // CURRENT maps BEFORE the rebuild, so a re-seeded target restarts from where it
        // visually is. Only built when actually interrupting a break-apart (rare — never
        // per-tick); the merge branch keeps the buffer, so it reads the prior tween by slot
        // directly below and needs no reverse map.
        let prior_interp: HashMap<(bool, MarkerId), (f64, f64)> =
            if is_break_apart && !self.active_tweens.is_empty() {
                let mut rev: HashMap<u32, (bool, MarkerId)> =
                    HashMap::with_capacity(self.slot_map.len() + self.rep_slot_map.len());
                for (&id, &slot) in &self.slot_map {
                    rev.insert(slot, (false, id));
                }
                for (&min_id, &slot) in &self.rep_slot_map {
                    rev.insert(slot, (true, min_id));
                }
                self.active_tweens
                    .iter()
                    .filter_map(|(&slot, tw)| rev.get(&slot).map(|&owner| (owner, eased_z0(tw, now))))
                    .collect()
            } else {
                HashMap::new()
            };

        if is_break_apart {
            // BREAK-APART / cluster SPLIT: rebuild + upload the new buffer FIRST so the
            // leaving members AND the newly-split reps gain slots (a member's tween `to` is
            // its real position, a split rep's `to` is its new centroid — this buffer places
            // both there, so the settle rebuild is a no-op re-affirm). `output` is a shared
            // `&MarkerBuildOutput`, so the grouping is cloned (can't move out of a borrow).
            self.commit_full_rebuild(
                &output.instances,
                &output.slots,
                output.groupings.clone(),
                output.hit_model.clone(),
                new_origin,
                new_snapped,
                new_clustered,
            );
            // The rebuild re-sorted the buffer → every prior slot key is now stale. Drop the
            // in-flight tweens; re-seeded targets restart from `prior_interp` (their on-
            // screen position), and any non-re-seeded stale tween would otherwise write a
            // wrong slot. Fresh (non-interrupted) break-aparts have an empty map here.
            self.active_tweens.clear();
        } else {
            // MERGE / cluster MERGE: DEFER the rebuild — keep the current buffer, its slot
            // maps, and its origin so merging members keep their slots and merging reps keep
            // theirs, and the tween writes stay consistent with the already-uploaded
            // instances. Record the new grouping as `prev` (so the settle rebuild diffs
            // clustered-vs-clustered → empty → no re-animation) and anchor the crossing so
            // the deferred settle recognises it as resolved. The settle rebuild (armed by
            // `advance_animations` when the last tween completes) materialises the reps.
            self.last_cluster_zoom = Some(new_snapped);
            // `buffer_is_clustered` is set to the eventual (post-settle) clustered state
            // AHEAD of the deferred upload — the buffer on the GPU is still the current one
            // until settle. Safe: the ONLY reader before settle is the re-entrant crossing
            // gate in `prepare_marker_instances`, and treating the buffer as "will be
            // clustered" is exactly what that gate wants.
            self.buffer_is_clustered = new_clustered;
            self.prev_grouping = output.groupings.clone();
        }

        // Seed the SEEDABLE tweens (members AND reps). Resolve each target's slot in the
        // NOW-CURRENT buffer (break-apart: post-commit maps of the new buffer; merge: the
        // retained maps). `insert` is keyed by slot and overwrites any prior tween at that
        // slot (cancel-and-retarget, never accumulate). Interruption `from`: break-apart
        // reads `prior_interp` by identity (slots were reassigned); merge reads the still-
        // present prior tween at the same (unchanged) slot directly.
        for transition in &seedable {
            let slot = if transition.is_rep {
                self.rep_slot_map.get(&transition.id).copied()
            } else {
                self.slot_map.get(&transition.id).copied()
            };
            // Seedability was proven above, so the slot resolves; guard defensively.
            let Some(slot) = slot else { continue };
            let from_z0 = if is_break_apart {
                prior_interp
                    .get(&(transition.is_rep, transition.id))
                    .copied()
                    .unwrap_or(transition.from_z0)
            } else {
                match self.active_tweens.get(&slot) {
                    Some(prior) => eased_z0(prior, now),
                    None => transition.from_z0,
                }
            };
            self.active_tweens.insert(
                slot,
                MoveTween {
                    from_z0,
                    to_z0: transition.to_z0,
                    start: now,
                    duration,
                    easing,
                },
            );
        }
        self.transition_active = true;
        // Raise the published transition flag so `hit_test_at` declines during the
        // tween: the GPU now animates interpolated positions the published model does
        // not track (break-apart committed the final model at the rebuild above; merge
        // deferred it entirely). The settle+1 `commit_full_rebuild` republishes it
        // `false` once the buffer is static and matches the model again.
        self.publish_hit_state();
        // Sustain the redraw pump; `advance_animations` runs the first tick this frame.
        self.mark_needs_render();
        true
    }

    /// Advance every in-flight cluster tween to `now`, writing their eased positions to
    /// the GPU in ONE coalesced buffer write (Phase C, T-5). MUST run STRICTLY AFTER
    /// `prepare_marker_instances` in `render_frame` (perf CRIT): the tween write must be
    /// the LAST write before `gpu.render`, so if a full rebuild landed the same frame the
    /// tween masks any snap (0 visible bad frames). Cost is O(active tweens), never
    /// O(markers) — it iterates only `active_tweens` and drops completed ones via
    /// `retain` — and issues exactly ONE `queue.write_buffer` per frame regardless of K
    /// (via `write_marker_slot_positions` over a retained scratch batch; no per-frame
    /// allocation). This is the fix for the K≈N break-apart write storm (K individual
    /// 8-byte writes → 1 range write). Progress is absolute (`eased_z0`), robust to
    /// dropped frames. Skips the GPU write when the surface is gone but still advances
    /// tween time. Tweens are keyed by their resolved slot, so the tick never re-resolves
    /// a slot — the seed guarantees the buffer holds that slot for the whole transition.
    ///
    /// Also advances the SEPARATE feed position tweens (`feed_tweens`, id-keyed) in the
    /// same coalesced write, with CLUSTER PRECEDENCE: a marker absorbed into a cluster is
    /// governed by the cluster tweens above, so a feed tween never writes a slot a cluster
    /// tween already wrote this frame, nor an id absent from `slot_map` (not individually
    /// rendered). Feed tweens NEVER touch `transition_active` (the feed is perpetual, not
    /// an episodic transition that freezes rebuilds). The redraw pump quiesces only when
    /// BOTH maps are empty (the top guard early-returns and stops re-arming) — a leaked
    /// feed tween would otherwise pump 60fps forever, so remove/clear drop them.
    #[cfg(feature = "marker-render")]
    fn advance_animations(&mut self, now: Instant) {
        if self.active_tweens.is_empty() && self.feed_tweens.is_empty() {
            return;
        }
        let origin = self.marker_origin_z0;
        let cluster_was_active = !self.active_tweens.is_empty();
        // Collect this tick's eased positions into the reused scratch, dropping completed
        // tweens. The slot is the map KEY (resolved once at seed time), so there is no
        // per-tick slot lookup — the buffer is stable for the duration of a transition, so
        // a stored slot never goes stale mid-flight. ONE coalesced GPU write follows —
        // never K individual `write_buffer` calls.
        self.anim_write_scratch.clear();
        {
            let scratch = &mut self.anim_write_scratch;
            self.active_tweens.retain(|&slot, tween| {
                let pos = eased_z0(tween, now);
                scratch.push((slot, [(pos.0 - origin.0) as f32, (pos.1 - origin.1) as f32]));
                now.saturating_duration_since(tween.start) < tween.duration
            });
        }

        // Feed tweens (id-keyed) — re-resolve the slot each frame (so rebuild/rebase are
        // transparent), skipping any slot a cluster tween already wrote this frame and any
        // id not individually rendered (absent from slot_map → absorbed into a cluster).
        if !self.feed_tweens.is_empty() {
            // Reuse the scratch set (no per-frame allocation): the cluster-written slots
            // to skip for cluster precedence.
            self.cluster_slot_scratch.clear();
            self.cluster_slot_scratch
                .extend(self.anim_write_scratch.iter().map(|&(slot, _)| slot));
            let cluster_slots = &self.cluster_slot_scratch;
            let slot_map = &self.slot_map;
            let scratch = &mut self.anim_write_scratch;
            self.feed_tweens.retain(|id, tween| {
                if let Some(&slot) = slot_map.get(id)
                    && !cluster_slots.contains(&slot)
                {
                    let pos = eased_z0(tween, now);
                    scratch.push((slot, [(pos.0 - origin.0) as f32, (pos.1 - origin.1) as f32]));
                }
                // A completed feed tween is dropped; no rebuild needed (see the settle
                // note below), so its completion is not tracked separately.
                now.saturating_duration_since(tween.start) < tween.duration
            });
        }

        // Skip the GPU write when the surface is absent (mirrors prepare's upload guard)
        // but still advance/complete tween time above. One coalesced write for the batch.
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.write_marker_slot_positions(&self.anim_write_scratch);
        }

        // Cluster transition gate — feed tweens NEVER touch `transition_active`.
        self.transition_active = !self.active_tweens.is_empty();
        // Settle ONLY on cluster completion (the member⇄rep structural swap needs the
        // canonical rebuild next frame, now with `transition_active == false`). A
        // completed FEED tween needs NO rebuild: this frame already wrote `eased_z0` at
        // t=1 (== to_z0 == target) into the slot, and the store was set to that target at
        // update time — a rebuild would reproduce byte-identical output.
        let cluster_completed = cluster_was_active && self.active_tweens.is_empty();
        if cluster_completed {
            self.mark_markers_dirty();
        }
        // Sustain the redraw pump. Quiescence depends on the top early-return + this
        // unconditional re-arm (NOT the dirty flag): once BOTH maps are empty this frame
        // arms one trailing frame that renders the final slot write, then that frame hits
        // the top early-return and stops re-arming — one trailing frame, no rebuild.
        self.mark_needs_render();
    }

    fn time_until_next_frame(&self) -> Option<Duration> {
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

    fn render_if_due(&mut self) {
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

    fn apply_pending_camera(&mut self) {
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

    fn create_gpu_surface(&mut self, window: SurfaceSource, runtime: &tokio::runtime::Runtime) {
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
    fn apply_viewport(&mut self) {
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

    fn render_frame(&mut self) {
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

    fn ensure_planned_tiles(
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

    fn update_camera_motion(&mut self, camera: MapCamera) {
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

    fn build_tile_request_plan(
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

    fn should_refresh_pending_tile(&self, tile_id: TileId, priority: TilePlanPriority) -> bool {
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

    fn prefetch_budget(&self) -> usize {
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

    fn camera_is_moving(&self) -> bool {
        self.pending_camera.is_some()
            || self
                .camera_motion
                .last_update
                .map(|updated| updated.elapsed() < CAMERA_IDLE_PREFETCH_DELAY)
                .unwrap_or(false)
    }

    fn log_telemetry_if_due(&mut self) {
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

    fn has_visible_tile_layer(&self) -> bool {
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

    fn update_camera_velocity_hint(&mut self, camera: MapCamera) {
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

    fn enforce_cache_limits(&mut self, visible_tiles: &[osm_renderer::VisibleTile]) {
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

    fn evict_far_zoom_layers(&mut self, visible_tiles: &[osm_renderer::VisibleTile]) {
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

    fn stale_tiles_for_current_camera(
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

    fn remember_drawn_tiles(&mut self, drawn_tile_ids: &[TileId]) {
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
    fn handle_tile_loaded(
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

    fn should_keep_late_tile(&self, tile_id: TileId) -> bool {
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

#[cfg(test)]
mod tests;

// JNI entry points are Android-only FFI; excluded from the desktop GPU core.
#[cfg(target_os = "android")]
mod jni_bridge;
