use std::collections::{HashMap, HashSet, VecDeque};
// Android FFI-only C types (log write + ANativeWindow); unused off-Android.
#[cfg(target_os = "android")]
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
#[cfg(target_os = "android")]
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(feature = "mobile")]
use crate::mobile::OsmTileEngine;
use crate::tile_request_queue::{
    TileLoadRequest, TileRequestLane, TileRequestMetadata, TileRequestScheduler,
};
use crate::tile_retention::{ancestors_down_to_root, should_evict_for_zoom};
// JNI bindings are Android-only; the GPU core compiles without them off-Android.
#[cfg(target_os = "android")]
use jni::JNIEnv;
#[cfg(target_os = "android")]
use jni::objects::{JClass, JObject, JString};
#[cfg(target_os = "android")]
use jni::sys::{jboolean, jdouble, jdoubleArray, jfloat, jint, jlong};
// Off-Android the desktop surface is built from any raw-window-handle provider.
#[cfg(not(target_os = "android"))]
use wgpu::rwh::{HasDisplayHandle, HasWindowHandle};
// Re-exported so the out-of-crate desktop harness can name tile ids in the HUD
// pipeline event log without depending on `osm-core` directly.
pub use osm_core::TileId;
use osm_loader::content::{RasterDecoder, RasterTile};
use osm_loader::{
    CachedTileSource, FileTileCache, HttpTileSource, TileContent, TileDecoder, TileSource,
};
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
use osm_renderer::HitTarget;
#[cfg(feature = "marker-render")]
use osm_renderer::{
    ClusterAnimationConfig, Easing, LayerGrouping, Marker, MarkerId, MarkerInterpolationConfig,
    MarkerLayer, MarkerStore, MarkerTransition, TileError, diff_transitions, ease,
    groupings_topologically_equal, layer_fingerprints, lerp_z0, validate_latitude,
    validate_longitude,
};

const DEFAULT_TILE_LAYER_ID: &str = "base";
// Android logcat tag + priority levels — only referenced by the Android log sink.
#[cfg(target_os = "android")]
const LOG_TAG: &str = "OsmTileEngine";
#[cfg(target_os = "android")]
const ANDROID_LOG_DEBUG: c_int = 3;
#[cfg(target_os = "android")]
const ANDROID_LOG_INFO: c_int = 4;
#[cfg(target_os = "android")]
const ANDROID_LOG_WARN: c_int = 5;
#[cfg(target_os = "android")]
const ANDROID_LOG_ERROR: c_int = 6;
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.02,
    g: 0.05,
    b: 0.12,
    a: 1.0,
};
// Raster tile pass: ONE instanced draw over a texture-2d-array. The per-vertex
// buffer is a static unit quad (`quad_uv` in [0,1]^2); every drawn tile — direct,
// ancestor sub-UV, child, or stale base — is ONE instance carrying its rotated NDC
// placement (`origin` + `edge_u`/`edge_v` basis vectors), a `uv_rect`
// (offset.xy + scale.zw) for ancestor sub-UV sampling, and the array `layer`. The
// map rotation is baked into the instance basis CPU-side (see `tile_instance`), so
// the shader stays a single mad; no per-frame uniform is needed.
const TILE_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    // Integer layer cannot be interpolated — flat-qualify it.
    @location(1) @interpolate(flat) layer: u32,
}

@group(0) @binding(0)
var tile_texture: texture_2d_array<f32>;

@group(0) @binding(1)
var tile_sampler: sampler;

@vertex
fn vs_main(
    @location(0) quad_uv: vec2<f32>,
    @location(1) origin: vec2<f32>,
    @location(2) edge_u: vec2<f32>,
    @location(3) edge_v: vec2<f32>,
    @location(4) uv_rect: vec4<f32>,
    @location(5) layer: u32,
) -> VertexOutput {
    var out: VertexOutput;
    // NDC placement: origin + u*edge_u + v*edge_v maps the unit quad onto the
    // (already rotation-baked) tile rect. See `tile_instance` for the CPU math.
    out.position = vec4<f32>(origin + quad_uv.x * edge_u + quad_uv.y * edge_v, 0.0, 1.0);
    // uv_rect.xy = uv offset, uv_rect.zw = uv scale (sub-UV for ancestor fallback).
    out.uv = uv_rect.xy + quad_uv * uv_rect.zw;
    out.layer = layer;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // encode_srgb (injected prelude) is the identity on an sRGB target (desktop, the
    // hardware encodes) and the sRGB OETF on a non-sRGB target (Android GL).
    return encode_srgb(textureSample(tile_texture, tile_sampler, in.uv, in.layer));
}
"#;
// The static unit-quad vertex layout: one `vec2<f32>` (`quad_uv`) at location 0.
const TILE_QUAD_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![0 => Float32x2];
// Per-instance layout (step_mode Instance): origin, edge_u, edge_v (rotated NDC
// basis), uv_rect (sub-UV), and the array layer as a `u32`.
const TILE_INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    1 => Float32x2,
    2 => Float32x2,
    3 => Float32x2,
    4 => Float32x4,
    5 => Uint32,
];

// Vector render path: draws tessellated geometry with a per-tile transform
// (normalized tile-local -> clip space) supplied as a dynamic-offset uniform.
#[cfg(feature = "vector")]
const VECTOR_SHADER: &str = r#"
// `matrix` packs the column-major 2x2 as a vec4 (m00, m10, m01, m11). A vec4 has
// an unambiguous 16-byte layout across every backend's uniform rules, unlike a
// `mat2x2<f32>` whose column stride differs between std140 and WGSL/scalar
// layouts — so we reconstruct the multiply by hand.
struct TileTransform {
    matrix: vec4<f32>,
    offset: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> tile_transform: TileTransform;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    let m = tile_transform.matrix;
    let rotated = vec2<f32>(
        m.x * position.x + m.z * position.y,
        m.y * position.x + m.w * position.y,
    );
    out.position = vec4<f32>(rotated + tile_transform.offset, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // See TILE_SHADER: identity on an sRGB target, sRGB OETF on a non-sRGB target.
    return encode_srgb(in.color);
}
"#;
#[cfg(feature = "vector")]
const VECTOR_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4];
// Size of one `TileTransform` uniform: a `vec4<f32>` matrix (16 B) followed by a
// `vec2<f32>` offset at byte 16, padded to the struct's 16-byte alignment (32 B).
// Verified against naga's uniform layout for the shader's `TileTransform`.
#[cfg(feature = "vector")]
const TILE_TRANSFORM_SIZE: u64 = 32;

// sRGB-encode prelude injected ahead of every fragment shader. All shader colors are
// authored/sampled in LINEAR space, so the render target must re-encode linear->sRGB
// on store to look correct. A desktop sRGB surface format does this in hardware — the
// reference path — so there `encode_srgb` is the identity to avoid a double encode.
// The Android GL backend exposes only NON-sRGB swapchain formats and does not support
// the SURFACE_VIEW_FORMATS downlevel flag, so neither an sRGB surface nor an sRGB view
// of the swapchain is available; the OETF variant reproduces the missing hardware
// encode. Alpha is passed through (hardware sRGB targets encode RGB only). Which
// variant is prepended is chosen per pipeline from its target format's `is_srgb()`.
// (Blending on the non-sRGB path happens in sRGB space rather than the desktop's
// linear space; for opaque raster tiles this is a no-op, and only marker AA edges
// differ sub-perceptibly.)
const SRGB_ENCODE_OETF: &str = r#"
fn encode_srgb(color: vec4<f32>) -> vec4<f32> {
    let rgb = max(color.rgb, vec3<f32>(0.0));
    let lo = rgb * 12.92;
    let hi = 1.055 * pow(rgb, vec3<f32>(1.0 / 2.4)) - 0.055;
    let cutoff = rgb <= vec3<f32>(0.0031308);
    return vec4<f32>(select(hi, lo, cutoff), color.a);
}
"#;
const SRGB_ENCODE_IDENTITY: &str = r#"
fn encode_srgb(color: vec4<f32>) -> vec4<f32> { return color; }
"#;

/// The `encode_srgb` WGSL prelude for a pipeline whose target `is_srgb` state is
/// given: identity when the target is sRGB (hardware encodes), the sRGB OETF when it
/// is not (Android GL). Prepended to each fragment shader's source.
pub(crate) fn srgb_encode_prelude(target_is_srgb: bool) -> &'static str {
    if target_is_srgb {
        SRGB_ENCODE_IDENTITY
    } else {
        SRGB_ENCODE_OETF
    }
}

/// Apply the sRGB OETF to a clear color's RGB (alpha untouched), matching the
/// in-shader `encode_srgb` for the clear pass, which bypasses the fragment shader.
/// Used only on the non-sRGB (Android GL) path.
fn srgb_encode_color(color: wgpu::Color) -> wgpu::Color {
    fn encode(c: f64) -> f64 {
        let c = c.max(0.0);
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }
    wgpu::Color {
        r: encode(color.r),
        g: encode(color.g),
        b: encode(color.b),
        a: color.a,
    }
}

const MB: usize = 1024 * 1024;
const DEFAULT_RAM_TILE_CACHE_LIMIT_BYTES: usize = 96 * MB;
const DEFAULT_GPU_TILE_CACHE_LIMIT_BYTES: usize = 128 * MB;
const DEFAULT_MAX_ZOOM_DISTANCE_TO_KEEP: u8 = 2;
const TARGET_FRAME_INTERVAL: Duration = Duration::from_millis(16);
const CAMERA_IDLE_PREFETCH_DELAY: Duration = Duration::from_millis(250);
const TELEMETRY_LOG_INTERVAL: Duration = Duration::from_secs(1);
// Safety cap for the worker's per-frame command drain — invariant spelled out at
// the `.take(MAX_COMMANDS_PER_FRAME)` in `RendererWorker::run`.
const MAX_COMMANDS_PER_FRAME: usize = 128;
// 4/frame during motion matches the rate the urgent path (URGENT_UPLOADS_PER_FRAME)
// already sustains for priority <= Fallback tiles, so the pipeline is known to
// handle it: at avg_upload ~0.9ms that is ~3.6ms/frame (~22% of the 16ms budget).
// Raised from 1 to cut the tile-arrival tail after motion.
const MOVING_UPLOADS_PER_FRAME: usize = 4;
const IDLE_UPLOADS_PER_FRAME: usize = 2;
// Floor for the per-frame upload ceiling, so the tiers that actually cover the
// screen (Visible + Fallback) drain at the same 4/frame at rest as in motion —
// the moment right after a fling stops is exactly when the Visible backlog has
// to be flushed. It is a floor on the TOTAL frame cost, not an extra lane.
const URGENT_UPLOADS_PER_FRAME: usize = 4;
// Fetch slots reserved for Fallback parents while the camera moves. Without a
// reserve the Visible treadmill eats 100% of the prefetch-budget slots and
// parents are never requested at all (1-7 Fallback requests per 20s fling vs
// 43-45k slot skips) — see swarm-report/upload-freeze-fling-debug.md. Parents
// are cheap: one z-2 tile covers 16 visible tiles.
// A stop-gap quota on top of the strict priority sort, not the end state: the
// designed fix is a fair-share pop across TileRequestLane tiers (follow-up).
const FALLBACK_SLOT_RESERVE: usize = 3;
// Per-frame GPU-upload lane for Fallback parents so the Visible stream can't
// starve parents out of the atlas during a fling. Carved OUT of the frame
// ceiling (see `total_cap` in `ensure_planned_tiles`), not added to it: a frame
// still costs at most 4 uploads (~1 MB), of which parents may take 2 — and only
// while parents are actually waiting.
const FALLBACK_UPLOADS_PER_FRAME: usize = 2;
const RECENT_TILE_HISTORY_LIMIT: usize = 32;

/// Split `total` into `(general, reserved)`, sizing the reserve by actual
/// `demand`, capping it at `reserve_cap`, and never letting it exceed HALF of
/// `total`.
///
/// One policy, two call sites (fetch slots in `ensure_planned_tiles`, GPU-upload
/// lanes in `upload_lanes`) — they drifted apart when each expressed it itself.
/// The half-cap is the invariant both depend on: it keeps `general >= 1` whenever
/// `total >= 1`, so the reserve can never starve the general lane
/// (1 -> 0 reserved, 2 -> 1, `2 * reserve_cap`+ -> `reserve_cap`). Without it a
/// saturated pipeline handed every free slot to Fallback and requested no Visible
/// tile at all — permanently, if a parent zoom 404s and so never leaves demand.
fn split_budget(total: usize, reserve_cap: usize, demand: usize) -> (usize, usize) {
    let reserved = reserve_cap.min(demand).min(total / 2);
    (total - reserved, reserved)
}

/// Split one frame's GPU-upload ceiling into `(general_cap, fallback_lane)`.
///
/// There is exactly ONE ceiling per frame — `max(upload_budget,
/// URGENT_UPLOADS_PER_FRAME)`, i.e. 4 both in motion and at rest, the same value
/// the pre-lane code reached via the urgent branch for priority <= Fallback. The
/// parent lane is carved OUT of it, never added on top (an additive lane pushed
/// the frame cost to 6 uploads ≈ 5.4ms at avg_upload 0.9ms, ~50% over the
/// MOVING_UPLOADS_PER_FRAME calibration), and it is claimed only while parents
/// are actually waiting — otherwise the general lane keeps the full ceiling, so
/// the Visible backlog right after a fling stops still drains at 4/frame.
/// Capped at half the ceiling by `split_budget`, the same policy the fetch-slot
/// reserve uses.
///
/// | mode | parents waiting | general | fallback | total |
/// |---|---|---|---|---|
/// | moving (budget 4) | no | 4 | 0 | 4 |
/// | moving (budget 4) | yes | 2 | 2 | 4 |
/// | idle (budget 2) | no | 4 | 0 | 4 |
/// | idle (budget 2) | yes | 2 | 2 | 4 |
fn upload_lanes(upload_budget: usize, fallback_demand: bool) -> (usize, usize) {
    let total_cap = upload_budget.max(URGENT_UPLOADS_PER_FRAME);
    // Upload demand is yes/no: one waiting parent claims the whole lane. The fetch
    // reserve instead sizes itself by the candidate count, because there a slot is
    // held for the entire fetch round-trip, not for one frame.
    let demand = if fallback_demand {
        FALLBACK_UPLOADS_PER_FRAME
    } else {
        0
    };
    split_budget(total_cap, FALLBACK_UPLOADS_PER_FRAME, demand)
}

#[derive(Debug, Clone, Copy)]
struct TileCacheLimits {
    ram_bytes: usize,
    gpu_bytes: usize,
    max_zoom_distance_to_keep: u8,
}

impl Default for TileCacheLimits {
    fn default() -> Self {
        Self {
            ram_bytes: DEFAULT_RAM_TILE_CACHE_LIMIT_BYTES,
            gpu_bytes: DEFAULT_GPU_TILE_CACHE_LIMIT_BYTES,
            max_zoom_distance_to_keep: DEFAULT_MAX_ZOOM_DISTANCE_TO_KEEP,
        }
    }
}

#[derive(Debug, Default)]
struct TileTelemetry {
    decoded_hit: u64,
    decoded_miss: u64,
    decoded_evictions: u64,
    // Tiles evicted from the RAM cache while still in the protected plan (the
    // `evict_one` protected fallback fired). Canary for the fetch→evict
    // treadmill: must stay 0 in steady state now that the plan is capped.
    protected_evictions: u64,
    gpu_hit: u64,
    gpu_miss: u64,
    gpu_evictions: u64,
    gpu_upload_deferred: u64,
    upload_count: u64,
    upload_time_total_ns: u128,
    fetch_count: u64,
    fetch_time_total_ns: u128,
    decode_count: u64,
    decode_time_total_ns: u128,
    render_count: u64,
    render_time_total_ns: u128,
    // Worst single frame-to-frame interval (ms) within the current telemetry
    // interval; reset each interval in `log_telemetry_if_due`. Feeds the HUD's
    // min-fps (1000 / max) so single-frame stutters are visible. Inter-frame gaps
    // that spanned an idle recv()-block (a user pause between gestures) are
    // excluded when recorded in `write_stats_snapshot`, so this reflects real
    // rendered-frame worst cases rather than idle time.
    frame_ms_max: f32,
    render_visible_tiles: u64,
    render_drawn_tiles: u64,
    render_missing_tiles: u64,
    // Cumulative count of failed `TileLoaded` commands (network/decode errors).
    // Aggregated into the ~1s telemetry line instead of a per-failure log to keep
    // failure bursts off the render-worker hot path. Cumulative to match its
    // neighbors (render_count, render_missing_tiles), which are never reset.
    tile_load_failures: u64,
    // Worst single-command processing duration (ms) and its variant label within
    // the current telemetry interval. Reset each interval in
    // `log_telemetry_if_due` (alongside `frame_ms_max`). Diagnostic: reveals a
    // command handler dominating the inter-frame gap in `run`.
    worst_cmd_ms: f32,
    worst_cmd_kind: &'static str,
    // Input→render latency (ms): time from a SetCamera command being received to
    // the render frame that applies it. This is the real gesture-follow lag
    // metric — distinct from frame_ms_max, which deliberately excludes gesture
    // frames. Both the worst and the running-avg accumulators are per-interval:
    // reset each interval in `log_telemetry_if_due` (alongside frame_ms_max /
    // worst_cmd_ms) so the values track the current ~1s window, not the session.
    cam_latency_ms_max: f32,
    cam_latency_total_ms: f64,
    cam_latency_count: u64,
    camera_updates_received: u64,
    camera_updates_applied: u64,
    camera_updates_coalesced: u64,
    tile_requests_enqueued: u64,
    tile_requests_started: u64,
    queued_pruned: u64,
    queued_stale_skipped: u64,
    queued_active_deferred: u64,
    last_log: Option<Instant>,
}

impl TileTelemetry {
    fn avg_decode_ms(&self) -> f64 {
        if self.decode_count == 0 {
            return 0.0;
        }
        self.decode_time_total_ns as f64 / self.decode_count as f64 / 1_000_000.0
    }

    fn record_fetch(&mut self, elapsed: std::time::Duration) {
        self.fetch_count += 1;
        self.fetch_time_total_ns += elapsed.as_nanos();
    }

    fn record_decode(&mut self, elapsed: std::time::Duration) {
        self.decode_count += 1;
        self.decode_time_total_ns += elapsed.as_nanos();
    }

    fn record_upload(&mut self, elapsed: std::time::Duration) {
        self.upload_count += 1;
        self.upload_time_total_ns += elapsed.as_nanos();
    }

    fn record_render(&mut self, elapsed: Duration, stats: RenderStats) {
        self.render_count += 1;
        self.render_time_total_ns += elapsed.as_nanos();
        self.render_visible_tiles += stats.visible_tiles as u64;
        self.render_drawn_tiles += stats.drawn_tiles as u64;
        self.render_missing_tiles += stats.missing_tiles as u64;
    }

    fn avg_fetch_ms(&self) -> f64 {
        avg_ms(self.fetch_time_total_ns, self.fetch_count)
    }

    fn avg_upload_ms(&self) -> f64 {
        avg_ms(self.upload_time_total_ns, self.upload_count)
    }

    fn avg_render_ms(&self) -> f64 {
        avg_ms(self.render_time_total_ns, self.render_count)
    }

    fn record_cam_latency(&mut self, latency_ms: f32) {
        self.cam_latency_ms_max = self.cam_latency_ms_max.max(latency_ms);
        self.cam_latency_total_ms += latency_ms as f64;
        self.cam_latency_count += 1;
    }

    fn avg_cam_latency_ms(&self) -> f64 {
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
struct PipelineTelemetry {
    queued: Arc<AtomicUsize>,
    fetching: Arc<AtomicUsize>,
    decode_queue: Arc<AtomicUsize>,
    events: Arc<Mutex<VecDeque<TileEvent>>>,
}

impl PipelineTelemetry {
    fn new() -> Self {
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
    fn mark_decode_enqueued(&self) {
        self.decode_queue.fetch_add(1, Ordering::Relaxed);
    }

    /// Mark one item leaving the decode channel (queue-depth -1), saturating at 0
    /// so a stray decrement can never underflow the unsigned gauge.
    fn mark_decode_dequeued(&self) {
        let _ = self
            .decode_queue
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(1))
            });
    }

    /// Record a stage transition; drops the oldest event past the ring cap.
    /// Called only from the loader thread, so the lock is never contended long.
    fn push_event(&self, id: TileId, stage: TilePipelineStage, latency_ms: u32, generation: u64) {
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
    fn snapshot_events(&self) -> Vec<TileEvent> {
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

#[derive(Debug)]
struct SizedLruCache<T> {
    entries: HashMap<TileId, CacheEntry<T>>,
    current_size_bytes: usize,
    size_limit_bytes: usize,
    access_tick: u64,
}

#[derive(Debug)]
struct CacheEntry<T> {
    value: T,
    size_bytes: usize,
    last_used_tick: u64,
}

impl<T> SizedLruCache<T> {
    fn new(size_limit_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            current_size_bytes: 0,
            size_limit_bytes,
            access_tick: 0,
        }
    }

    fn contains_key(&self, key: &TileId) -> bool {
        self.entries.contains_key(key)
    }

    fn insert(&mut self, key: TileId, value: T, size_bytes: usize) {
        let tick = self.next_access_tick();
        if let Some(previous) = self.entries.insert(
            key,
            CacheEntry {
                value,
                size_bytes,
                last_used_tick: tick,
            },
        ) {
            self.current_size_bytes = self.current_size_bytes.saturating_sub(previous.size_bytes);
        }
        self.current_size_bytes = self.current_size_bytes.saturating_add(size_bytes);
    }

    // Used by the vector tile pass (`uploaded_vector_tiles`) and the cache tests;
    // the raster pass now uses `TileArrayCache`, so a raster-only build without the
    // `vector` feature has no non-test caller.
    #[cfg_attr(not(feature = "vector"), allow(dead_code))]
    fn get_ref_touch(&mut self, key: &TileId) -> Option<&T> {
        let tick = self.next_access_tick();
        self.entries.get_mut(key).map(|entry| {
            entry.last_used_tick = tick;
            &entry.value
        })
    }

    fn with_ref_touch<R>(&mut self, key: &TileId, f: impl FnOnce(&T) -> R) -> Option<R> {
        let tick = self.next_access_tick();
        self.entries.get_mut(key).map(|entry| {
            entry.last_used_tick = tick;
            f(&entry.value)
        })
    }

    fn remove(&mut self, key: &TileId) -> Option<T> {
        let entry = self.entries.remove(key)?;
        self.current_size_bytes = self.current_size_bytes.saturating_sub(entry.size_bytes);
        Some(entry.value)
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.current_size_bytes = 0;
    }

    fn evict_one(&mut self, visible_tiles: &HashSet<TileId>) -> Option<TileId> {
        let candidate = self
            .entries
            .iter()
            .filter(|(tile_id, _)| !visible_tiles.contains(tile_id))
            .min_by_key(|(_, entry)| entry.last_used_tick)
            .map(|(tile_id, _)| *tile_id)
            .or_else(|| {
                self.entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_tick)
                    .map(|(tile_id, _)| *tile_id)
            })?;

        self.remove(&candidate)?;
        Some(candidate)
    }

    fn next_access_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.saturating_add(1);
        self.access_tick
    }
}

// ---------------------------------------------------------------------------
// Android FFI — only compiled when targeting Android. The `#[link]` blocks
// reference libandroid/liblog, which do not exist on desktop, so they must be
// gated by `target_os` (not by feature): a Linux smoke build of
// `--features android-renderer` excludes them and links the GPU core alone.
// ---------------------------------------------------------------------------
#[cfg(target_os = "android")]
type ANativeWindow = c_void;

#[cfg(target_os = "android")]
#[link(name = "android")]
unsafe extern "C" {
    fn ANativeWindow_fromSurface(
        env: *mut jni::sys::JNIEnv,
        surface: jni::sys::jobject,
    ) -> *mut ANativeWindow;
    fn ANativeWindow_release(window: *mut ANativeWindow);
}

#[cfg(target_os = "android")]
#[link(name = "log")]
unsafe extern "C" {
    fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

#[cfg(target_os = "android")]
fn log_android(priority: c_int, message: impl AsRef<str>) {
    let Ok(tag) = CString::new(LOG_TAG) else {
        return;
    };
    let text = message.as_ref().replace('\0', "\\0");
    let Ok(text) = CString::new(text) else {
        return;
    };

    unsafe {
        __android_log_write(priority, tag.as_ptr(), text.as_ptr());
    }
}

// Logging shim: on Android these route to logcat via `__android_log_write`
// (original behavior); off-Android they route to the `log` crate facade.
fn log_debug(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_DEBUG, message);
    #[cfg(not(target_os = "android"))]
    log::debug!("{}", message.as_ref());
}

fn log_info(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_INFO, message);
    #[cfg(not(target_os = "android"))]
    log::info!("{}", message.as_ref());
}

fn log_warn(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_WARN, message);
    #[cfg(not(target_os = "android"))]
    log::warn!("{}", message.as_ref());
}

fn log_error(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_ERROR, message);
    #[cfg(not(target_os = "android"))]
    log::error!("{}", message.as_ref());
}

#[cfg(target_os = "android")]
#[derive(Debug)]
struct NativeWindow {
    ptr: NonNull<ANativeWindow>,
}

#[cfg(target_os = "android")]
unsafe impl Send for NativeWindow {}

#[cfg(target_os = "android")]
impl NativeWindow {
    fn from_surface(env: &JNIEnv<'_>, surface: &JObject<'_>) -> Option<Self> {
        let ptr =
            unsafe { ANativeWindow_fromSurface(env.get_native_interface(), surface.as_raw()) };
        NonNull::new(ptr).map(|ptr| Self { ptr })
    }

    fn raw_handle(&self) -> NonNull<c_void> {
        self.ptr.cast()
    }
}

#[cfg(target_os = "android")]
impl Drop for NativeWindow {
    fn drop(&mut self) {
        unsafe { ANativeWindow_release(self.ptr.as_ptr()) };
    }
}

// ---------------------------------------------------------------------------
// Window-handle seam: the wgpu surface is created from a platform-specific
// source. On Android that is the `NativeWindow` built from the JNI Surface; off
// Android it is any raw-window-handle provider (a winit `Window` is plugged in
// by the desktop harness in T-2 — no desktop constructor exists yet).
// ---------------------------------------------------------------------------
#[cfg(not(target_os = "android"))]
pub trait DesktopWindowHandle: HasWindowHandle + HasDisplayHandle + Send {}

#[cfg(not(target_os = "android"))]
impl<T> DesktopWindowHandle for T where T: HasWindowHandle + HasDisplayHandle + Send {}

enum SurfaceSource {
    #[cfg(target_os = "android")]
    Android(NativeWindow),
    #[cfg(not(target_os = "android"))]
    Desktop(Box<dyn DesktopWindowHandle>),
}

impl std::fmt::Debug for SurfaceSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(target_os = "android")]
            SurfaceSource::Android(window) => f.debug_tuple("Android").field(window).finish(),
            #[cfg(not(target_os = "android"))]
            SurfaceSource::Desktop(_) => f.debug_tuple("Desktop").finish(),
        }
    }
}

/// Cross-thread hit-test inputs published by the worker on every committed rebuild
/// and camera/viewport change, read on the caller thread by [`AndroidMapRenderer::hit_test_at`].
///
/// The worker owns the authoritative [`MarkerStore`]; the caller thread cannot reach
/// it, so the worker publishes an owned [`HitModelSnapshot`] (behind an `Arc` so the
/// query clones only a refcount, not the model) plus the camera and viewport that
/// were current when it was committed. `viewport` is `None` until the first
/// `Resize` — the query returns no hit before a surface size is known. Mirrors the
/// `stats: Arc<Mutex<..>>` publication pattern.
struct PublishedHitState {
    model: Arc<HitModelSnapshot>,
    camera: MapCamera,
    viewport: Option<RenderViewport>,
    // True while a cluster break-apart/merge tween is in flight: the GPU shows
    // interpolated positions the published `model` does not track, so `hit_test_at`
    // must decline rather than resolve against a stale footprint. Set at seed, cleared
    // by the settle rebuild's `commit_full_rebuild` (both branches) — see
    // `publish_hit_state`.
    transition_active: bool,
}

pub struct AndroidMapRenderer {
    commands: Sender<RenderCommand>,
    tile_requests: Sender<TileLoaderRequest>,
    worker: Option<JoinHandle<()>>,
    tile_loader: Option<JoinHandle<()>>,
    // Telemetry + simulated-latency plumbing. Harmless on Android (the facade
    // that reads/writes them is desktop-only), so left unconditional.
    stats: Arc<Mutex<TelemetrySnapshot>>,
    latency_ms: Arc<AtomicU64>,
    // Cross-thread hit-test inputs (marker model + camera/viewport) published by the
    // worker; read by `hit_test_at` on the caller thread. Same Arc-sharing model as
    // `stats`.
    hit_state: Arc<Mutex<PublishedHitState>>,
}

impl AndroidMapRenderer {
    pub fn new(
        tile_url_template: String,
        cache_dir: String,
        format: TileFormat,
        max_zoom: u32,
    ) -> Result<Self, String> {
        log_info(format!(
            "creating Android renderer url_template={} cache_dir={} format={:?} max_zoom={}",
            tile_url_template, cache_dir, format, max_zoom
        ));
        let http_source =
            HttpTileSource::with_format(tile_url_template.clone(), format).map_err(|error| {
                let message = error.to_string();
                log_error(format!("failed to create HTTP tile source: {message}"));
                message
            })?;
        let cache = FileTileCache::new(PathBuf::from(cache_dir));
        let source = CachedTileSource::new(http_source, cache);
        Self::with_source(source, tile_url_template, format, max_zoom)
    }

    fn with_source(
        source: CachedTileSource<HttpTileSource>,
        tile_url_template: String,
        format: TileFormat,
        max_zoom: u32,
    ) -> Result<Self, String> {
        let decoder = build_decoder(format)?;
        let mut state = RenderState::new();
        let mut primary_layer = TileLayer::new(
            LayerId::new(DEFAULT_TILE_LAYER_ID).map_err(|error| error.to_string())?,
            tile_url_template,
            0,
        );
        // Deepest zoom the primary source actually serves. Drives the prefetch cap
        // (visible_source_max_zoom) and, via the Kotlin bridge, the interactive-zoom
        // clamp. Clamp to the engine ceiling so a bad value can't fail layer validation.
        primary_layer.max_zoom = max_zoom.min(osm_core::MAX_ZOOM);
        state
            .layers_mut()
            .add_or_replace(MapLayer::Tile(primary_layer))
            .map_err(|error| error.to_string())?;

        let (commands, receiver) = mpsc::channel();
        let (tile_requests, tile_request_receiver) = mpsc::channel();
        let stats = Arc::new(Mutex::new(TelemetrySnapshot::default()));
        let latency_ms = Arc::new(AtomicU64::new(0));
        // Seed the published hit state with the initial camera (no viewport / empty
        // model yet — both land on the first Resize + rebuild).
        let hit_state = Arc::new(Mutex::new(PublishedHitState {
            model: Arc::new(HitModelSnapshot::new()),
            camera: state.camera(),
            viewport: None,
            transition_active: false,
        }));
        // Shared pipeline telemetry: loader writes stage counts + events, worker
        // samples them into each snapshot (same Arc-sharing model as latency_ms).
        let pipeline_telemetry = PipelineTelemetry::new();
        let tile_loader_commands = commands.clone();
        let tile_loader_source = source.clone();
        let tile_loader_latency = latency_ms.clone();
        let tile_loader_pipeline = pipeline_telemetry.clone();
        let tile_loader = thread::Builder::new()
            .name("osm-map-tile-loader".to_owned())
            .spawn(move || {
                log_info("tile loader thread started");
                tile_loader_loop(
                    tile_loader_source,
                    tile_loader_commands,
                    tile_request_receiver,
                    decoder,
                    tile_loader_latency,
                    tile_loader_pipeline,
                )
            })
            .map_err(|error| {
                let message = error.to_string();
                log_error(format!("failed to spawn tile loader thread: {message}"));
                message
            })?;
        let worker_tile_requests = tile_requests.clone();
        let worker_stats = stats.clone();
        let worker_pipeline = pipeline_telemetry.clone();
        let worker_hit_state = hit_state.clone();
        let worker = thread::Builder::new()
            .name("osm-map-renderer".to_owned())
            .spawn(move || {
                log_info("renderer worker thread started");
                RendererWorker::new(
                    state,
                    worker_tile_requests,
                    format,
                    worker_stats,
                    worker_pipeline,
                    Some(worker_hit_state),
                )
                .run(receiver)
            })
            .map_err(|error| {
                let message = error.to_string();
                log_error(format!("failed to spawn renderer worker thread: {message}"));
                message
            })?;

        Ok(Self {
            commands,
            tile_requests,
            worker: Some(worker),
            tile_loader: Some(tile_loader),
            stats,
            latency_ms,
            hit_state,
        })
    }

    #[cfg(feature = "mobile")]
    fn from_engine(engine: Arc<OsmTileEngine>, max_zoom: u32) -> Result<Self, String> {
        // The mobile OsmTileEngine is raster-only (raw-bytes tile source), so the
        // renderer built from it runs the raster path.
        Self::with_source(
            engine.shared_source(),
            engine.tile_url_template(),
            TileFormat::Raster,
            max_zoom,
        )
    }

    fn send(&self, command: RenderCommand) {
        if self.commands.send(command).is_err() {
            log_warn("failed to send renderer command: renderer worker is gone");
        }
    }
}

// Public desktop facade: thin typed wrappers over the internal command channel so
// an out-of-crate harness (the winit `desktop` example) can drive the renderer
// without touching the internal `RenderCommand`/`SurfaceSource` types. Off-Android
// only — the Android path drives the same channel through `jni_bridge`.
#[cfg(not(target_os = "android"))]
impl AndroidMapRenderer {
    /// Attach a desktop window/display handle as the render surface.
    pub fn surface_created(&self, window: Box<dyn DesktopWindowHandle>) {
        self.send(RenderCommand::SurfaceCreated {
            window: SurfaceSource::Desktop(window),
        });
    }

    /// Update the surface size (physical pixels) and display density.
    pub fn resize(&self, width_px: u32, height_px: u32, density: f64) {
        self.send(RenderCommand::Resize {
            width_px,
            height_px,
            density,
        });
    }

    /// Update the map camera (center, zoom, bearing, pitch).
    pub fn set_camera(&self, camera: MapCamera) {
        self.send(RenderCommand::SetCamera(camera));
    }

    /// Set content insets (physical px) carving the visible region out of the full
    /// surface — e.g. an opaque HUD panel overlapping the surface. The map centers
    /// and rotates about the visible region; rendering still covers the whole
    /// surface. Persisted across resizes until changed.
    pub fn set_content_insets(&self, left: f64, top: f64, right: f64, bottom: f64) {
        self.send(RenderCommand::SetContentInsets {
            left,
            top,
            right,
            bottom,
        });
    }

    /// Latest per-frame telemetry snapshot (cloned out of the shared mutex).
    pub fn latest_stats(&self) -> TelemetrySnapshot {
        self.stats
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Install a frame overlay composited into every map frame (single submit).
    pub fn set_overlay(&self, overlay: Box<dyn FrameOverlay>) {
        self.send(RenderCommand::SetOverlay(overlay));
    }

    /// Drop all RAM/GPU tile caches and purge the on-disk tile cache.
    pub fn clear_cache(&self) {
        self.send(RenderCommand::ClearCache);
    }

    /// Enable/disable tile prefetch. When disabled, only tiles in the current
    /// visible set are requested and uploaded (no periphery/look-ahead/child).
    pub fn set_prefetch_enabled(&self, enabled: bool) {
        self.send(RenderCommand::SetPrefetchEnabled(enabled));
    }

    /// Inject an artificial per-tile network delay (milliseconds; 0 disables it)
    /// applied on the tile-loader thread before each fetch. Debug/testing aid.
    pub fn set_simulated_latency_ms(&self, ms: u64) {
        self.latency_ms.store(ms, Ordering::Relaxed);
    }
}

// Marker facade: typed wrappers over the command channel, mirroring `set_camera`.
// Gated on `marker-render` (not `not(target_os = "android")`) so markers are
// drivable on BOTH GPU builds — desktop and android-renderer — and absent from a
// `mobile`-only build.
#[cfg(feature = "marker-render")]
impl AndroidMapRenderer {
    /// Insert-or-replace markers in the shared marker store.
    pub fn upsert_markers(&self, markers: Vec<Marker>) {
        self.send(RenderCommand::UpsertMarkers(markers));
    }

    /// Add or replace a marker layer (matched by its `LayerId`).
    pub fn set_marker_layer(&self, layer: MarkerLayer) {
        self.send(RenderCommand::SetMarkerLayer(layer));
    }

    /// Select or deselect a marker by id.
    pub fn set_marker_selected(&self, id: MarkerId, selected: bool) {
        self.send(RenderCommand::Select { id, selected });
    }

    /// Toggle a marker's selection (marker-tap). Enqueues a command the worker applies
    /// against the authoritative store, so the caller needn't know the current state.
    /// Fire-and-forget over the same channel as `set_marker_selected`.
    pub fn toggle_marker_selection(&self, id: MarkerId) {
        self.send(RenderCommand::ToggleMarkerSelection(id));
    }

    /// Hit-test a screen point (physical px, `x` right / `y` down) against the markers
    /// and cluster representatives of the last committed rebuild, returning the
    /// top-most [`HitTarget`] under the point or `None` (empty space / no surface yet).
    ///
    /// Runs on the CALLER thread off a cross-thread snapshot: it locks `hit_state` only
    /// long enough to clone the model `Arc` and copy the camera/viewport, releases the
    /// lock, then runs the pure `osm_renderer::hit_test`. Returns `None` before the
    /// first `Resize` (no viewport) or if the transform rejects the inputs.
    ///
    /// Hit-testing is suppressed (returns `None`) during a cluster break-apart/merge
    /// tween — the GPU shows interpolated positions the published snapshot doesn't
    /// track (I4 may add live-position hit-testing).
    pub fn hit_test_at(&self, screen_point: (f64, f64)) -> Option<HitTarget> {
        let (model, camera, viewport) = {
            let published = self.hit_state.lock().ok()?;
            if published.transition_active {
                return None;
            }
            (
                published.model.clone(),
                published.camera,
                published.viewport?,
            )
        };
        let candidates = model.candidates();
        osm_renderer::hit_test(&candidates, camera, viewport, screen_point)
            .ok()
            .flatten()
    }

    /// The zoom at which the tapped cluster (`members`) breaks apart when its whole
    /// claiming layer is re-clustered — the target zoom for an animated dissolve-zoom.
    /// Runs on the CALLER thread off the published snapshot (same lock discipline as
    /// [`hit_test_at`](Self::hit_test_at)): lock, clone the model `Arc`, release, then
    /// scan. `None` when no clustering layer owns the members (empty slice, stale ids,
    /// or the owning layer no longer clusters). Not suppressed during a transition —
    /// it reads only geo positions + grouping params, not interpolated screen state.
    pub fn cluster_dissolve_zoom(&self, members: &[MarkerId]) -> Option<u32> {
        let model = {
            let published = self.hit_state.lock().ok()?;
            published.model.clone()
        };
        model.dissolve_zoom_for(members)
    }

    /// The tapped cluster's geo centroid + its dissolve zoom, resolved together in ONE
    /// lookup — the target for an animated fly-to-and-zoom that centers the cluster.
    /// Same lock discipline as [`cluster_dissolve_zoom`](Self::cluster_dissolve_zoom)
    /// (lock, clone the model `Arc`, release, then look up). `None` when no cluster/
    /// layer owns the members (empty slice, stale ids, or no snapshot yet).
    pub fn cluster_focus_target(
        &self,
        members: &[MarkerId],
    ) -> Option<(osm_renderer::GeoPoint, u32)> {
        let model = {
            let published = self.hit_state.lock().ok()?;
            published.model.clone()
        };
        model.cluster_focus_target(members)
    }

    /// Update a marker's authoritative stored position (AC-8). Flows through the
    /// same `RenderCommand` channel as the other marker mutators; the worker
    /// bumps the store generation so the AC-25 dirty gate rebuilds once next
    /// frame (Conservative — no separate position channel). lat/lon are
    /// validated up front (mirroring `Marker::new`), returning the existing
    /// [`TileError`] on an invalid coordinate — no panic, no silent clamp
    /// (AC-15). An unknown/removed id is a silent no-op on the worker.
    ///
    /// Unlike `MarkerStore::set_position` (which returns `Result<bool, TileError>`
    /// where `false` = unknown-id no-op), this facade returns `Result<(), TileError>`
    /// and does NOT surface the no-op/unknown-id signal: the update is dispatched
    /// fire-and-forget over the async `RenderCommand` channel, so whether the id
    /// existed cannot be reported synchronously here.
    pub fn set_marker_position(&self, id: MarkerId, lat: f64, lon: f64) -> Result<(), TileError> {
        validate_latitude(lat)?;
        validate_longitude(lon)?;
        self.send(RenderCommand::SetMarkerPosition { id, lat, lon });
        Ok(())
    }

    /// Batch form of [`Self::set_marker_position`] (AC-8): one channel send and
    /// one coalesced rebuild for the whole slice — load-bearing for the AC-13
    /// bench (N moves ≠ N sends). Every entry's lat/lon is validated first, so
    /// any invalid coordinate rejects the whole call before sending (no partial
    /// send). On the worker it is best-effort partial success — unknown ids are
    /// skipped and a duplicate id → last write wins (AC-15).
    ///
    /// Like [`Self::set_marker_position`], the returned `Result<(), TileError>`
    /// carries only the up-front validation outcome, NOT the worker's per-id
    /// applied/no-op result: the batch is dispatched fire-and-forget over the
    /// async `RenderCommand` channel and cannot synchronously report which ids
    /// existed.
    pub fn set_marker_positions(
        &self,
        positions: &[(MarkerId, f64, f64)],
    ) -> Result<(), TileError> {
        for &(_, lat, lon) in positions {
            validate_latitude(lat)?;
            validate_longitude(lon)?;
        }
        self.send(RenderCommand::SetMarkerPositions(positions.to_vec()));
        Ok(())
    }

    /// Remove all markers from the shared marker store. Needed because
    /// `upsert_markers` only inserts/replaces and can never shrink the set — a
    /// caller respawning a smaller set (or clearing entirely) must clear first,
    /// otherwise stale markers linger. Thin wrapper over `MarkerStore::clear`.
    pub fn clear_markers(&self) {
        self.send(RenderCommand::ClearMarkers);
    }

    /// Remove specific markers by id (bulk). Complements `clear_markers` (which drops
    /// everything) — the caller keeps the rest of the set. Unknown ids are silently
    /// skipped on the worker. Fire-and-forget over the same channel as
    /// `upsert_markers`; the store bump arms exactly one rebuild.
    pub fn remove_markers(&self, ids: Vec<MarkerId>) {
        self.send(RenderCommand::RemoveMarkers(ids));
    }

    /// Remove a single marker by id — convenience over [`Self::remove_markers`].
    pub fn remove_marker(&self, id: MarkerId) {
        self.send(RenderCommand::RemoveMarkers(vec![id]));
    }

    /// Set the central cluster break-apart / merge animation config at runtime — one
    /// toggle for ALL clusters (Phase C). Fire-and-forget over the same
    /// `RenderCommand` channel as the other setters (mirroring `set_camera`); the
    /// worker stores it and applies it on the next rebuild. Flip `enabled` to switch
    /// between animated transitions and the instant cluster swap.
    pub fn set_cluster_animation_config(&self, config: ClusterAnimationConfig) {
        self.send(RenderCommand::SetClusterAnimationConfig(config));
    }

    /// Set the global marker feed position-interpolation config at runtime — the
    /// default for markers whose `MarkerOptions::interpolate` is `None`. Fire-and-forget
    /// over the same channel as `set_cluster_animation_config`; the worker stores it and
    /// applies it to the NEXT position update (in-flight glides are not retargeted).
    pub fn set_marker_interpolation_config(&self, config: MarkerInterpolationConfig) {
        self.send(RenderCommand::SetMarkerInterpolationConfig(config));
    }
}

impl Drop for AndroidMapRenderer {
    fn drop(&mut self) {
        log_info("dropping Android renderer");
        let _ = self.commands.send(RenderCommand::Shutdown);
        let _ = self.tile_requests.send(TileLoaderRequest::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Some(tile_loader) = self.tile_loader.take() {
            let _ = tile_loader.join();
        }
    }
}

// Several variants (layer + surface-lifecycle commands) are constructed only by
// the Android JNI bridge (target_os = "android"); they are dead on desktop.
// `Debug` is provided manually below rather than derived: the desktop-only
// `SetOverlay` variant carries a `Box<dyn FrameOverlay>`, which is not `Debug`.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
enum RenderCommand {
    SurfaceCreated {
        window: SurfaceSource,
    },
    SurfaceDestroyed,
    Resize {
        width_px: u32,
        height_px: u32,
        density: f64,
    },
    SetCamera(MapCamera),
    AddTileLayer {
        id: String,
        url_template: String,
        z_index: i32,
        opacity: f32,
        max_zoom: u32,
    },
    RemoveLayer(String),
    SetLayerVisible {
        id: String,
        visible: bool,
    },
    SetLayerOpacity {
        id: String,
        opacity: f32,
    },
    // No generation/metadata field: accepting a result no longer depends on the
    // generation it was fetched under (see `handle_tile_loaded`). The loader's
    // `DecodedTileResult.metadata` is consumed for the pipeline event before the
    // command is built.
    TileLoaded {
        id: TileId,
        tile: Option<CpuTile>,
        error: Option<String>,
        fetch_elapsed: Duration,
        decode_elapsed: Duration,
    },
    TileQueueStats {
        queued_pruned: u64,
        queued_stale_skipped: u64,
        queued_active_deferred: u64,
        tile_requests_started: u64,
    },
    // Desktop debug-overlay controls. Never constructed on Android (the facade
    // methods that emit them are `cfg(not(target_os = "android"))`).
    #[cfg(not(target_os = "android"))]
    SetOverlay(Box<dyn FrameOverlay>),
    #[cfg(not(target_os = "android"))]
    ClearCache,
    #[cfg(not(target_os = "android"))]
    SetPrefetchEnabled(bool),
    // Desktop-only: content insets (physical px) carving the visible region out of
    // the full surface (e.g. a HUD panel). Never emitted on Android, so the
    // Android viewport keeps zero insets.
    #[cfg(not(target_os = "android"))]
    SetContentInsets {
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
    },
    // Marker commands mirror `SetCamera`: typed payloads pushed over the same
    // channel. Gated on `marker-render` (enabled by `desktop` and
    // `android-renderer`, never `mobile`) rather than `not(android)` — markers
    // render on both GPU builds, so these are NOT desktop-only.
    #[cfg(feature = "marker-render")]
    UpsertMarkers(Vec<Marker>),
    #[cfg(feature = "marker-render")]
    SetMarkerLayer(MarkerLayer),
    #[cfg(feature = "marker-render")]
    Select {
        id: MarkerId,
        selected: bool,
    },
    // Toggle a marker's selection (marker-tap): the worker reads the authoritative
    // store state and flips it, so the caller needn't track selection. Distinct from
    // `Select`, which sets an explicit target state.
    #[cfg(feature = "marker-render")]
    ToggleMarkerSelection(MarkerId),
    // Dynamic marker position updates (Phase B, Conservative). Single + batch;
    // the batch is one send per frame so N moves coalesce to one rebuild.
    #[cfg(feature = "marker-render")]
    SetMarkerPosition {
        id: MarkerId,
        lat: f64,
        lon: f64,
    },
    #[cfg(feature = "marker-render")]
    SetMarkerPositions(Vec<(MarkerId, f64, f64)>),
    // Remove specific markers by id (single or bulk). Complements `ClearMarkers`
    // (which drops everything) — the store's `remove` was previously unexposed.
    #[cfg(feature = "marker-render")]
    RemoveMarkers(Vec<MarkerId>),
    #[cfg(feature = "marker-render")]
    ClearMarkers,
    // Central cluster-animation control (Phase C, T-5). Mirrors `SetCamera`: a typed
    // payload over the same channel, applied to `cluster_anim_config` on the worker.
    #[cfg(feature = "marker-render")]
    SetClusterAnimationConfig(ClusterAnimationConfig),
    // Global marker feed position-interpolation control. Applied to
    // `marker_interp_config` on the worker; no rebuild needed on change.
    #[cfg(feature = "marker-render")]
    SetMarkerInterpolationConfig(MarkerInterpolationConfig),
    Shutdown,
}

impl std::fmt::Debug for RenderCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RenderCommand::SurfaceCreated { window } => f
                .debug_struct("SurfaceCreated")
                .field("window", window)
                .finish(),
            RenderCommand::SurfaceDestroyed => f.write_str("SurfaceDestroyed"),
            RenderCommand::Resize {
                width_px,
                height_px,
                density,
            } => f
                .debug_struct("Resize")
                .field("width_px", width_px)
                .field("height_px", height_px)
                .field("density", density)
                .finish(),
            RenderCommand::SetCamera(camera) => f.debug_tuple("SetCamera").field(camera).finish(),
            RenderCommand::AddTileLayer {
                id,
                url_template,
                z_index,
                opacity,
                max_zoom,
            } => f
                .debug_struct("AddTileLayer")
                .field("id", id)
                .field("url_template", url_template)
                .field("z_index", z_index)
                .field("opacity", opacity)
                .field("max_zoom", max_zoom)
                .finish(),
            RenderCommand::RemoveLayer(id) => f.debug_tuple("RemoveLayer").field(id).finish(),
            RenderCommand::SetLayerVisible { id, visible } => f
                .debug_struct("SetLayerVisible")
                .field("id", id)
                .field("visible", visible)
                .finish(),
            RenderCommand::SetLayerOpacity { id, opacity } => f
                .debug_struct("SetLayerOpacity")
                .field("id", id)
                .field("opacity", opacity)
                .finish(),
            RenderCommand::TileLoaded {
                id,
                tile,
                error,
                fetch_elapsed,
                decode_elapsed,
            } => f
                .debug_struct("TileLoaded")
                .field("id", id)
                .field("tile", tile)
                .field("error", error)
                .field("fetch_elapsed", fetch_elapsed)
                .field("decode_elapsed", decode_elapsed)
                .finish(),
            RenderCommand::TileQueueStats {
                queued_pruned,
                queued_stale_skipped,
                queued_active_deferred,
                tile_requests_started,
            } => f
                .debug_struct("TileQueueStats")
                .field("queued_pruned", queued_pruned)
                .field("queued_stale_skipped", queued_stale_skipped)
                .field("queued_active_deferred", queued_active_deferred)
                .field("tile_requests_started", tile_requests_started)
                .finish(),
            #[cfg(not(target_os = "android"))]
            RenderCommand::SetOverlay(_) => f.write_str("SetOverlay(..)"),
            #[cfg(not(target_os = "android"))]
            RenderCommand::ClearCache => f.write_str("ClearCache"),
            #[cfg(not(target_os = "android"))]
            RenderCommand::SetPrefetchEnabled(enabled) => {
                f.debug_tuple("SetPrefetchEnabled").field(enabled).finish()
            }
            #[cfg(not(target_os = "android"))]
            RenderCommand::SetContentInsets {
                left,
                top,
                right,
                bottom,
            } => f
                .debug_struct("SetContentInsets")
                .field("left", left)
                .field("top", top)
                .field("right", right)
                .field("bottom", bottom)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::UpsertMarkers(markers) => {
                f.debug_tuple("UpsertMarkers").field(markers).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerLayer(layer) => {
                f.debug_tuple("SetMarkerLayer").field(layer).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::Select { id, selected } => f
                .debug_struct("Select")
                .field("id", id)
                .field("selected", selected)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::ToggleMarkerSelection(id) => {
                f.debug_tuple("ToggleMarkerSelection").field(id).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerPosition { id, lat, lon } => f
                .debug_struct("SetMarkerPosition")
                .field("id", id)
                .field("lat", lat)
                .field("lon", lon)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerPositions(positions) => f
                .debug_tuple("SetMarkerPositions")
                .field(positions)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::RemoveMarkers(ids) => {
                f.debug_tuple("RemoveMarkers").field(ids).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::ClearMarkers => f.write_str("ClearMarkers"),
            #[cfg(feature = "marker-render")]
            RenderCommand::SetClusterAnimationConfig(config) => f
                .debug_tuple("SetClusterAnimationConfig")
                .field(config)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerInterpolationConfig(config) => f
                .debug_tuple("SetMarkerInterpolationConfig")
                .field(config)
                .finish(),
            RenderCommand::Shutdown => f.write_str("Shutdown"),
        }
    }
}

enum TileLoaderRequest {
    Load(TileLoadRequest),
    RetainPlan {
        generation: u64,
        current_zoom: u32,
        tile_ids: HashSet<TileId>,
    },
    // Desktop-only: purge the on-disk tile cache from the loader thread (which
    // owns the `CachedTileSource`). Forwarded by the worker on `ClearCache`.
    #[cfg(not(target_os = "android"))]
    ClearDiskCache,
    Shutdown,
}

#[derive(Debug)]
struct FetchedTile {
    request: TileLoadRequest,
    bytes: Result<Vec<u8>, String>,
    fetch_elapsed: Duration,
}

#[derive(Debug)]
struct DecodedTileResult {
    id: TileId,
    metadata: TileRequestMetadata,
    tile: Option<CpuTile>,
    error: Option<String>,
    fetch_elapsed: Duration,
    decode_elapsed: Duration,
}

/// One vertex of the static unit quad (`quad_uv` in [0,1]^2). Six of these form
/// the two triangles every raster tile instance is drawn over.
#[derive(Clone, Copy)]
#[repr(C)]
struct TileQuadVertex {
    quad_uv: [f32; 2],
}

/// The six unit-quad vertices (two triangles), ordered bl, br, tr, bl, tr, tl so
/// `quad_uv.x` runs left→right and `quad_uv.y` runs bottom→top — matching the UV
/// convention the instance's `uv_rect` and NDC basis are built against.
const TILE_UNIT_QUAD: [TileQuadVertex; 6] = [
    TileQuadVertex { quad_uv: [0.0, 0.0] },
    TileQuadVertex { quad_uv: [1.0, 0.0] },
    TileQuadVertex { quad_uv: [1.0, 1.0] },
    TileQuadVertex { quad_uv: [0.0, 0.0] },
    TileQuadVertex { quad_uv: [1.0, 1.0] },
    TileQuadVertex { quad_uv: [0.0, 1.0] },
];

/// Per-instance raster-tile data. `origin`/`edge_u`/`edge_v` place the unit quad in
/// NDC (`origin + u*edge_u + v*edge_v`) with the map rotation already baked in;
/// `uv_rect` is (uv offset.xy, uv scale.zw) for ancestor sub-UV sampling; `layer`
/// is the texture-array layer. All fields are `f32`/`u32`; size is 44 B (a multiple
/// of 4, every offset 4-aligned), so `bytes_of` is sound with no padding.
#[derive(Clone, Copy)]
#[repr(C)]
struct TileInstanceRaw {
    origin: [f32; 2],
    edge_u: [f32; 2],
    edge_v: [f32; 2],
    uv_rect: [f32; 4],
    layer: u32,
}

/// Upload-ready CPU tile artifact, one variant per tile format. Raster keeps the
/// decoded RGBA pixels; vector keeps the tessellated mesh (built on the decode
/// pool, see [`cpu_tile_from_content`]) rather than the raw geometry.
#[derive(Debug)]
enum CpuTile {
    Raster(RasterTile),
    // Only constructed under the `vector` feature (raster-only builds still need
    // the variant for the `cpu_tile_from_content` match arm and the cache type).
    #[cfg_attr(not(feature = "vector"), allow(dead_code))]
    Vector(crate::vector_mesh::TileMesh),
}

impl CpuTile {
    /// Approximate in-memory size in bytes, used for RAM-cache budgeting.
    fn size_bytes(&self) -> usize {
        match self {
            CpuTile::Raster(raster) => raster.rgba.len(),
            CpuTile::Vector(mesh) => mesh.size_bytes(),
        }
    }
}

/// Converts decoded tile content into the upload-ready [`CpuTile`]. For vector
/// tiles this tessellates on the calling thread — invoked on the decode-worker
/// pool so meshing never runs on the render thread. The raw `VectorTile`
/// geometry is dropped after tessellation (V-4 will re-decode from the on-disk
/// tile cache when re-tessellating on a style change).
fn cpu_tile_from_content(content: TileContent) -> CpuTile {
    match content {
        TileContent::Raster(raster) => CpuTile::Raster(raster),
        TileContent::Vector(vector_tile) => {
            #[cfg(feature = "vector")]
            {
                CpuTile::Vector(crate::vector_mesh::tessellate(&vector_tile))
            }
            #[cfg(not(feature = "vector"))]
            {
                // `build_decoder` refuses the vector format without this feature,
                // so a Vector content can never reach here.
                let _ = vector_tile;
                unreachable!("vector decode requires the `vector` feature")
            }
        }
    }
}

/// Builds the decoder for the configured tile format. Raster decoding is always
/// available (this module only compiles with `desktop`/`android-renderer`, both
/// of which enable `osm-loader/raster-decode`); vector decoding needs the
/// engine's `vector` feature.
fn build_decoder(format: TileFormat) -> Result<Arc<dyn TileDecoder>, String> {
    match format {
        TileFormat::Raster => Ok(Arc::new(RasterDecoder::new())),
        TileFormat::Vector => {
            #[cfg(feature = "vector")]
            {
                Ok(Arc::new(osm_loader::content::MvtDecoder::new()))
            }
            #[cfg(not(feature = "vector"))]
            {
                Err("vector tile format requires the `vector` feature".to_owned())
            }
        }
    }
}

/// LRU cache mapping a raster `TileId` to a layer of the shared texture-2d-array
/// (see `GpuSurface::tile_array_texture`). Replaces the per-tile texture+bind-group
/// cache: instead of one GPU texture per tile it hands out a layer index into ONE
/// array, so the whole raster pass binds a single texture and draws in one
/// instanced call.
///
/// Eviction is layer-count LRU (each layer is a fixed 256×256×4 slot, so counting
/// layers and counting bytes are equivalent — `size_bytes`/`size_limit_bytes` keep
/// the existing byte-accounting shape for the `enforce_cache_limits` call sites,
/// while `free_layers` is the authority on which array slots are reusable). Every
/// removal path (`remove`, `evict_one`, `clear`) returns the freed layer to
/// `free_layers`, keeping allocation coherent.
struct TileArrayCache {
    entries: HashMap<TileId, TileLayerEntry>,
    // Free array-layer indices available for the next allocation (a stack).
    free_layers: Vec<u32>,
    // Fixed number of layers in the backing texture array. Read only by `clear`,
    // which is reachable solely via the desktop-only `ClearCache` command, so the
    // field is dead on Android (matches `SizedLruCache::clear`).
    #[cfg_attr(target_os = "android", allow(dead_code))]
    capacity: u32,
    current_size_bytes: usize,
    size_limit_bytes: usize,
    access_tick: u64,
}

struct TileLayerEntry {
    layer: u32,
    size_bytes: usize,
    last_used_tick: u64,
}

impl TileArrayCache {
    fn new(capacity: u32, size_limit_bytes: usize) -> Self {
        // Seed the free list with every layer (reverse so allocation hands out
        // 0, 1, 2, … first, which keeps early frames using low layer indices).
        let free_layers = (0..capacity).rev().collect();
        Self {
            entries: HashMap::new(),
            free_layers,
            capacity,
            current_size_bytes: 0,
            size_limit_bytes,
            access_tick: 0,
        }
    }

    fn contains_key(&self, key: &TileId) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns the tile's array layer, marking it most-recently-used.
    fn layer_touch(&mut self, key: &TileId) -> Option<u32> {
        let tick = self.next_access_tick();
        self.entries.get_mut(key).map(|entry| {
            entry.last_used_tick = tick;
            entry.layer
        })
    }

    /// Allocates (or reuses) the array layer a tile will be written into and
    /// records it as most-recently-used. If the tile is already resident its
    /// existing layer is overwritten in place; otherwise a free layer is taken,
    /// evicting an entry to reclaim one when the array is full. When forced to
    /// evict, a tile in `protected` (the current frame's visible + protected set)
    /// is never chosen unless every resident tile is protected — mirroring
    /// `evict_one`, so a tile drawn this frame can't have its layer reclaimed.
    fn allocate(&mut self, key: TileId, size_bytes: usize, protected: &HashSet<TileId>) -> u32 {
        let tick = self.next_access_tick();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_tick = tick;
            self.current_size_bytes = self
                .current_size_bytes
                .saturating_sub(entry.size_bytes)
                .saturating_add(size_bytes);
            entry.size_bytes = size_bytes;
            return entry.layer;
        }
        let layer = self.free_layers.pop().unwrap_or_else(|| {
            // Array full: evict the LRU tile that is NOT protected (visible/plan)
            // to reclaim a layer, falling back to the global LRU only if every
            // resident tile is protected (the working set genuinely can't fit —
            // prevented by the adaptive layer capacity). Mirrors `evict_one`.
            let victim = self
                .entries
                .iter()
                .filter(|(tile_id, _)| !protected.contains(tile_id))
                .min_by_key(|(_, entry)| entry.last_used_tick)
                .map(|(id, _)| *id)
                .or_else(|| {
                    self.entries
                        .iter()
                        .min_by_key(|(_, entry)| entry.last_used_tick)
                        .map(|(id, _)| *id)
                });
            if let Some(victim) = victim {
                self.remove(&victim);
            }
            // After a removal a layer is free; fall back to 0 only if the cache was
            // somehow empty (capacity 0), which the PLAN_TILE_FLOOR guard prevents.
            self.free_layers.pop().unwrap_or(0)
        });
        self.entries.insert(
            key,
            TileLayerEntry {
                layer,
                size_bytes,
                last_used_tick: tick,
            },
        );
        self.current_size_bytes = self.current_size_bytes.saturating_add(size_bytes);
        layer
    }

    fn remove(&mut self, key: &TileId) -> Option<u32> {
        let entry = self.entries.remove(key)?;
        self.current_size_bytes = self.current_size_bytes.saturating_sub(entry.size_bytes);
        self.free_layers.push(entry.layer);
        Some(entry.layer)
    }

    // Reachable only via the desktop-only `ClearCache` command; dead on Android
    // (mirrors `SizedLruCache::clear`).
    #[cfg_attr(target_os = "android", allow(dead_code))]
    fn clear(&mut self) {
        self.entries.clear();
        self.current_size_bytes = 0;
        self.free_layers = (0..self.capacity).rev().collect();
    }

    /// Evicts one entry (preferring a non-`visible_tiles` one, else the global LRU),
    /// reclaiming its layer. Mirrors `SizedLruCache::evict_one`.
    fn evict_one(&mut self, visible_tiles: &HashSet<TileId>) -> Option<TileId> {
        let candidate = self
            .entries
            .iter()
            .filter(|(tile_id, _)| !visible_tiles.contains(tile_id))
            .min_by_key(|(_, entry)| entry.last_used_tick)
            .map(|(tile_id, _)| *tile_id)
            .or_else(|| {
                self.entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_tick)
                    .map(|(tile_id, _)| *tile_id)
            })?;
        self.remove(&candidate)?;
        Some(candidate)
    }

    fn next_access_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.saturating_add(1);
        self.access_tick
    }
}

/// GPU buffers for one tessellated mesh chunk (triangle-list, u16 indices).
#[cfg(feature = "vector")]
struct GpuMeshChunk {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

/// A vector tile uploaded to the GPU: its mesh chunks. Byte size is tracked by
/// the enclosing `SizedLruCache`, so it is not duplicated here.
#[cfg(feature = "vector")]
struct UploadedVectorTile {
    chunks: Vec<GpuMeshChunk>,
}

/// Per-tile vertex transform written into the dynamic-offset uniform buffer.
///
/// Laid out to match the WGSL `struct { matrix: vec4<f32>, offset: vec2<f32> }`
/// uniform: the column-major 2x2 is packed into a single `vec4` as
/// `(m00, m10, m01, m11)` at offset 0 (16 B), the `vec2` offset sits at byte 16,
/// and the struct is padded to its 16-byte alignment (32 B total). A `vec4`
/// carries the same 16-byte layout under every backend's uniform rules, so this
/// sidesteps the `mat2x2` column-stride ambiguity. All fields are `f32` with
/// zero-filled padding, so `bytes_of` is sound.
#[cfg(feature = "vector")]
#[derive(Clone, Copy)]
#[repr(C)]
struct TileTransform {
    matrix: [f32; 4],
    offset: [f32; 2],
    _pad: [f32; 2],
}

// The CPU struct must match the uniform slot size the shader reads.
#[cfg(feature = "vector")]
const _: () = assert!(std::mem::size_of::<TileTransform>() as u64 == TILE_TRANSFORM_SIZE);

/// Builds the dynamic-offset bind group for the vector transform uniform buffer.
/// Recreated whenever the buffer is recreated (grown).
#[cfg(feature = "vector")]
fn create_vector_transform_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("osm-map-renderer-vector-transform-bind-group"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: std::num::NonZeroU64::new(TILE_TRANSFORM_SIZE),
            }),
        }],
    })
}

struct TileDraw {
    // Texture-array layer holding this tile's pixels.
    layer: u32,
    uv_left: f32,
    uv_right: f32,
    uv_top: f32,
    uv_bottom: f32,
}

#[derive(Debug, Clone, Copy)]
struct TileQuad {
    screen_x_px: f32,
    screen_y_px: f32,
    size_px: f32,
    uv_left: f32,
    uv_right: f32,
    uv_top: f32,
    uv_bottom: f32,
}

#[derive(Debug, Default, Clone)]
struct RenderStats {
    visible_tiles: usize,
    drawn_tiles: usize,
    missing_tiles: usize,
    drawn_visible_tile_ids: Vec<TileId>,
}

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

#[derive(Debug, Clone, Copy)]
struct CameraMotion {
    last_camera: Option<MapCamera>,
    last_update: Option<Instant>,
    velocity_tiles_per_sec: (f64, f64),
}

#[derive(Debug, Clone, Copy)]
struct FrameTiming {
    last_frame: Option<Instant>,
    frame_interval: Duration,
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
struct MarkerFrameTrace {
    // `build_marker_instances` (clustering `cluster()` + grouping snapshot + AC-29
    // sort) — non-zero only on a frame that actually rebuilt.
    build_ms: f64,
    // `groupings_topologically_equal` short-circuit check inside `try_seed_transition`.
    topeq_ms: f64,
    // `involved_positions` projection inside `try_seed_transition`.
    involved_ms: f64,
    // `diff_transitions` (the O(G²) `best_match_prev` diff) inside `try_seed_transition`.
    diff_ms: f64,
    // `rebuild_slot_map` inside `commit_full_rebuild`.
    slotmap_ms: f64,
    // Whole `try_seed_transition` call (covers topeq + involved + diff + a possible
    // break-apart commit + tween seeding).
    seed_ms: f64,
    // Whole `prepare_marker_instances_at` call.
    prepare_ms: f64,
    // Whole `advance_animations` coalesced-tween tick.
    anim_ms: f64,
    // Whether `build_marker_instances` ran this frame (a full O(N) rebuild landed).
    rebuild_happened: bool,
    // Whether a transition seeded this frame (`try_seed_transition` returned true).
    seed_happened: bool,
}

// Frame-time threshold (ms) above which the `OSM_MARKER_FRAME_TRACE` trace emits a
// per-frame breakdown line to stderr. ~16 ms is the 60 fps budget.
#[cfg(feature = "marker-render")]
const MARKER_FRAME_TRACE_BUDGET_MS: f64 = 16.0;

// Convert a `Duration` to fractional milliseconds for the frame trace.
#[cfg(feature = "marker-render")]
#[inline]
fn dur_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// A per-frame overlay composited on top of the map content. Implemented by the
/// out-of-crate desktop harness (e.g. an egui HUD); the engine only exposes the
/// plain `wgpu` seam and never depends on egui. Invoked inside `GpuSurface::render`
/// after the map passes and before the single `queue.submit(..)` + `present()`,
/// so it draws into the same swapchain frame using the same encoder.
#[cfg(not(target_os = "android"))]
pub trait FrameOverlay: Send {
    fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        config: &wgpu::SurfaceConfiguration,
    );
}

struct GpuSurface {
    surface: wgpu::Surface<'static>,
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    quad_pipeline: wgpu::RenderPipeline,
    // The static unit-quad vertex buffer (6 verts), shared by every tile instance.
    tile_unit_quad_buffer: wgpu::Buffer,
    // Per-frame instance buffer (one `TileInstanceRaw` per drawn quad), grown on
    // demand — mirrors the old per-tile vertex buffer's grow-on-demand pattern.
    tile_instance_buffer: wgpu::Buffer,
    tile_instance_buffer_capacity_bytes: u64,
    // The shared texture-2d-array backing all raster tiles, its bound view, and the
    // single (view + sampler) bind group. Created once; tiles occupy layers.
    tile_array_texture: wgpu::Texture,
    tile_array_bind_group: wgpu::BindGroup,
    uploaded_tiles: TileArrayCache,
    #[cfg(feature = "vector")]
    vector_pipeline: wgpu::RenderPipeline,
    #[cfg(feature = "vector")]
    vector_transform_layout: wgpu::BindGroupLayout,
    // Persistent per-tile transform uniform buffer + its dynamic-offset bind
    // group, grown (recreated) only when the drawn-tile count outgrows capacity
    // — mirrors the raster `tile_instance_buffer` to avoid per-frame allocation.
    #[cfg(feature = "vector")]
    vector_transform_buffer: wgpu::Buffer,
    #[cfg(feature = "vector")]
    vector_transform_buffer_capacity_bytes: u64,
    #[cfg(feature = "vector")]
    vector_transform_bind_group: wgpu::BindGroup,
    #[cfg(feature = "vector")]
    uploaded_vector_tiles: SizedLruCache<UploadedVectorTile>,
    // Instanced marker pass (Phase 0 SDF default points). Its instance buffer is
    // rebuilt only when `markers_dirty` (AC-25); the per-frame camera uniform is
    // written every frame from the shared `ViewRotation` terms.
    #[cfg(feature = "marker-render")]
    markers: crate::marker_render::MarkerPipeline,
    // Floating-origin reference `R` (z0 world pixels) the uploaded instance buffer
    // was built against; set alongside each upload so the per-frame uniform can
    // carry `R − camera_center` (see MarkerUniform::origin_minus_center).
    #[cfg(feature = "marker-render")]
    marker_origin_z0: (f64, f64),
    config: Option<wgpu::SurfaceConfiguration>,
    // The surface format the pipelines were built against (sRGB-preferring; see
    // `new`). `configure` forces the swapchain `config.format` to this SAME value so
    // the swapchain texture format and every pipeline's `ColorTargetState.format`
    // can never diverge (`get_default_config` would otherwise pick `formats[0]`).
    surface_format: wgpu::TextureFormat,
    // Whether the swapchain surface format is sRGB (desktop). When false (Android
    // GL), the shaders apply the sRGB OETF and the clear color is pre-encoded, since
    // the hardware performs no linear->sRGB encode on a non-sRGB target.
    surface_is_srgb: bool,
    // Optional per-frame overlay composited into the map frame (desktop HUD).
    #[cfg(not(target_os = "android"))]
    overlay: Option<Box<dyn FrameOverlay>>,
    // Keeps the window/display source alive for as long as the surface exists
    // (create_surface_unsafe borrows it; Drop releases NativeWindow on Android).
    _surface_source: SurfaceSource,
}

// Representative size of a decoded-RGBA 256px raster tile (256*256*4 bytes).
// Used as the per-tile estimate for RAM-cache capacity before the cache is warm.
const RASTER_TILE_APPROX_BYTES: usize = 256 * 256 * 4;

// Edge length (px) of one raster tile and hence one texture-array layer. Every
// layer is exactly this square; the whole engine's tile geometry is built on
// `osm_core::TILE_SIZE_PX` (256), so a tile that decodes to another size cannot be
// placed correctly and is rejected at upload (see `upload_tile`).
const TILE_ARRAY_TILE_SIZE_PX: u32 = 256;

// Target texture-array layer count (== the number of raster tiles the GPU cache
// can hold), clamped at init to the adapter's `max_texture_array_layers`. 512
// restores the pre-instancing ~512-tile ceiling: it comfortably exceeds the
// largest realistic working set (~144 visible on a 4K/ultrawide viewport +
// ancestor + child + stale tiles) so the single instanced array never forces the
// eviction path in the common case. VRAM cost: this is the array's HARD ceiling
// — 512 × 256×256×4 = 128 MiB allocated upfront — which matches the pre-instancing
// 128 MiB GPU cache byte budget (`DEFAULT_GPU_TILE_CACHE_LIMIT_BYTES`).
const TILE_ARRAY_LAYER_CAP: u32 = 512;

// Safe minimum layer count for the raster tile array: the working set (visible +
// ancestors + children + stale) must fit below this without forcing eviction.
// Set well above the ~144-tile large-viewport working set. GLES3 guarantees ≥256
// array layers, so a conformant adapter always clears this; if one reports fewer,
// the array capacity is clamped to what the adapter grants and a warning is logged
// (the array may then churn near capacity via `allocate`'s forced eviction).
const TILE_ARRAY_MIN_LAYERS: u32 = 192;

// Minimum plan cap: guarantees room for visible tiles + parent fallbacks even if
// the estimated cache capacity is tiny (e.g. a very small cache or cold start).
const PLAN_TILE_FLOOR: usize = 64;

// Floating-origin re-base threshold, in SCREEN pixels (current-zoom): the marker
// instance buffer is re-based (and rebuilt) once the camera center has panned this
// far from the buffer's reference origin `R`.
//
// Derivation: the shader sums two f32 operands each of magnitude ≈ D = |center − R|
// z0-units (`rel_offset_z0` and `origin_minus_center`); their combined quantization
// error is ≈ D·2⁻²³, and the world→screen scale 2^zoom amplifies it to a screen
// error ≈ (D·2^zoom)·2⁻²³ = P·2⁻²³ px, where P = D·2^zoom is EXACTLY the pan
// distance in screen pixels. Keeping the drift below 0.25 px at ANY zoom (incl.
// MAX_ZOOM = 30) therefore needs P < 0.25·2²³ = 2²¹ px. Expressing the threshold
// in screen px (not z0-units) makes it zoom-independent: at every zoom the camera
// can pan ≈ 2.1M px ≈ a thousand viewport widths before a re-base — so an ordinary
// pan/zoom never rebases (AC-25 holds); only a teleport-scale jump does.
#[cfg(feature = "marker-render")]
const MARKER_ORIGIN_REBASE_PX: f64 = 2_097_152.0; // 2^21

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

/// Result of trying to hand a completed fetch to the decode pool (C1).
enum DecodeHandoff {
    /// Enqueued to the decode channel, or stashed in `pending_decode` for retry.
    Continue,
    /// The decode channel is disconnected — the loader must stop.
    PoolGone,
}

/// Route one reaped fetch result toward the decode pool WITHOUT ever blocking.
///
/// C1: the pre-C code used a blocking `decode_tx.send`, which stalled the entire
/// control loop whenever the 2 decode workers saturated the 32-slot channel
/// (fetches stopped being reaped, slots stopped refilling, and RetainPlan/Load
/// intake stalled). Here we `try_send`; on `Full` the result is stashed in
/// `pending_decode` and retried at the top of the next turn (see the caller),
/// so intake and reaping keep running. The `decode_queue` gauge and
/// `decodes_in_flight` are bumped only on a *successful* send (an item that is
/// actually in the channel), never on a stash.
fn route_fetch_result(
    join_result: Result<FetchedTile, tokio::task::JoinError>,
    decode_tx: &mpsc::SyncSender<FetchedTile>,
    pending_decode: &mut VecDeque<FetchedTile>,
    abort_handles: &mut HashMap<TileId, tokio::task::AbortHandle>,
    decodes_in_flight: &mut usize,
    pipeline: &PipelineTelemetry,
) -> DecodeHandoff {
    match join_result {
        Ok(fetched) => {
            abort_handles.remove(&fetched.request.id);
            // B1: fetch finished — mark the decode stage once, here at reap time
            // (fetch_elapsed is final now), whether the item enters the channel
            // immediately or is stashed for a later retry. A retry does NOT
            // re-emit this event.
            pipeline.push_event(
                fetched.request.id,
                TilePipelineStage::Decoding,
                fetched.fetch_elapsed.as_millis() as u32,
                fetched.request.metadata.generation,
            );
            match decode_tx.try_send(fetched) {
                Ok(()) => {
                    pipeline.mark_decode_enqueued();
                    *decodes_in_flight += 1;
                    DecodeHandoff::Continue
                }
                Err(mpsc::TrySendError::Full(fetched)) => {
                    // C1: channel saturated — stash and retry next turn instead of
                    // blocking. Bounded by MAX_CONCURRENT_FETCHES because the
                    // caller gates new dispatch on `pending_decode.is_empty()`.
                    pending_decode.push_back(fetched);
                    DecodeHandoff::Continue
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    log_warn("decode queue disconnected");
                    DecodeHandoff::PoolGone
                }
            }
        }
        // A1: aborted stale fetch — its active_fetches/abort_handles entries were
        // already dropped at abort time, so skip it (not an error, not a decode).
        Err(join_error) if join_error.is_cancelled() => DecodeHandoff::Continue,
        Err(_) => {
            log_warn("tile fetch task failed to join");
            DecodeHandoff::Continue
        }
    }
}

/// Apply one incoming loader request (Load / RetainPlan / ClearDiskCache /
/// Shutdown). Factored out so it can run both from the non-blocking intake drain
/// and from the blocking idle wait at the bottom of the turn.
// Threads the loader's working state; intentionally passed as discrete refs
// rather than a state struct to keep the change contained to `tile_loader_loop`.
#[allow(clippy::too_many_arguments)]
fn apply_loader_request(
    request: TileLoaderRequest,
    scheduler: &mut TileRequestScheduler,
    active_fetches: &mut HashSet<TileId>,
    abort_handles: &mut HashMap<TileId, tokio::task::AbortHandle>,
    source: &CachedTileSource<HttpTileSource>,
    runtime: &tokio::runtime::Runtime,
    pipeline: &PipelineTelemetry,
    queued_pruned: &mut u64,
    shutting_down: &mut bool,
) {
    match request {
        TileLoaderRequest::Load(request) => {
            scheduler.queue(request);
        }
        TileLoaderRequest::RetainPlan {
            generation,
            current_zoom,
            tile_ids,
        } => {
            // A1: cancel any in-flight fetch whose tile is no longer in the plan,
            // freeing its slot at once so the next pop_next picks a current-
            // viewport tile instead of waiting on a stale fetch.
            let stale_in_flight: Vec<TileId> = active_fetches
                .iter()
                .filter(|id| !tile_ids.contains(*id))
                .copied()
                .collect();
            for id in stale_in_flight {
                // Only a fetch that is genuinely still running may leave
                // `active_fetches`. Aborting an already-finished task is a no-op —
                // its `FetchedTile` is still travelling to the decode pool — so
                // dropping the entry here would break the "at most one in-flight
                // fetch per tile" invariant the worker's unconditional pending
                // clear relies on: `pop_next` would stop deferring the queued
                // duplicate, a second fetch would start, and the first result would
                // clear the pending entry belonging to that second fetch. For a
                // finished (or already reaped — no abort handle) task the entry is
                // cleared by `apply_decoded_result` on delivery instead.
                // Residual: a task finishing between the check and `abort()` is
                // still mis-cleared, but that window is nanoseconds wide instead of
                // the full fetch-to-decode span.
                let std::collections::hash_map::Entry::Occupied(entry) = abort_handles.entry(id)
                else {
                    continue;
                };
                if entry.get().is_finished() {
                    continue;
                }
                entry.remove().abort();
                active_fetches.remove(&id);
                // B1: `generation` is the plan generation that superseded this
                // fetch (the original request's generation is not retained here).
                pipeline.push_event(id, TilePipelineStage::Cancelled, 0, generation);
            }
            let pruned = scheduler.retain_plan(current_zoom, tile_ids);
            *queued_pruned += pruned as u64;
            // Runs every render_frame (~60Hz); only log when something was actually
            // pruned. The count is aggregated into `queued_pruned` telemetry above.
            if pruned > 0 {
                log_debug(format!(
                    "tile loader pruned queued requests generation={} current_zoom={} pruned={}",
                    generation, current_zoom, pruned
                ));
            }
        }
        #[cfg(not(target_os = "android"))]
        TileLoaderRequest::ClearDiskCache => {
            log_info("clearing on-disk tile cache");
            if let Err(error) = runtime.block_on(source.cache().clear()) {
                log_warn(format!("failed to clear on-disk tile cache: {error}"));
            }
        }
        TileLoaderRequest::Shutdown => {
            log_info("tile loader shutdown requested");
            *shutting_down = true;
        }
    }
}

/// Forward one decoded tile result to the renderer worker and update pipeline
/// bookkeeping. Factored out so it runs both from the non-blocking decoded drain
/// and from the blocking decode-park wait.
#[allow(clippy::too_many_arguments)]
fn apply_decoded_result(
    result: DecodedTileResult,
    commands: &Sender<RenderCommand>,
    scheduler: &mut TileRequestScheduler,
    active_fetches: &mut HashSet<TileId>,
    source: &CachedTileSource<HttpTileSource>,
    runtime: &tokio::runtime::Runtime,
    decodes_in_flight: &mut usize,
    pipeline: &PipelineTelemetry,
) {
    // Decode pipeline emptied by one — the counterpart of the increment on a
    // successful `try_send` in `route_fetch_result`.
    *decodes_in_flight = decodes_in_flight.saturating_sub(1);
    active_fetches.remove(&result.id);
    // The duplicate Load deferred while this fetch was active is replayed only if
    // nothing was delivered; otherwise it would start a second fetch for a tile
    // that is already on its way into `loaded_tiles`.
    scheduler.settle_completed_fetch(result.id, result.tile.is_some());
    // B1: decode finished — Loaded on success, Failed on decode error.
    pipeline.push_event(
        result.id,
        if result.tile.is_some() {
            TilePipelineStage::Loaded
        } else {
            TilePipelineStage::Failed
        },
        result.decode_elapsed.as_millis() as u32,
        result.metadata.generation,
    );
    if result.tile.is_none() {
        let cache = source.cache().clone();
        if let Err(error) = runtime.block_on(cache.remove(result.id)) {
            log_warn(format!(
                "failed to remove undecodable cached tile z={} x={} y={}: {}",
                result.id.z, result.id.x, result.id.y, error
            ));
        }
    }
    if commands
        .send(RenderCommand::TileLoaded {
            id: result.id,
            tile: result.tile,
            error: result.error,
            fetch_elapsed: result.fetch_elapsed,
            decode_elapsed: result.decode_elapsed,
        })
        .is_err()
    {
        log_warn("failed to send decoded tile to renderer worker");
    }
}

fn tile_loader_loop(
    source: CachedTileSource<HttpTileSource>,
    commands: Sender<RenderCommand>,
    receiver: Receiver<TileLoaderRequest>,
    decoder: Arc<dyn TileDecoder>,
    // Simulated per-tile network latency in ms (0 = off). Harmless on Android;
    // only ever set non-zero through the desktop facade.
    latency_ms: Arc<AtomicU64>,
    // B1: shared pipeline telemetry — this thread writes stage counts + events;
    // the decode pool decrements `decode_queue` as it drains the channel.
    pipeline: PipelineTelemetry,
) {
    const MAX_CONCURRENT_FETCHES: usize = 8;
    const DECODE_QUEUE_BOUND: usize = 32;

    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(error) => {
            log_error(format!(
                "failed to create tile loader async runtime: {error}"
            ));
            return;
        }
    };

    // Decode is CPU-bound and bursts during pan/zoom, so leave >=2 cores free for
    // the render worker, this loader thread, the tokio runtime, JNI/UI, and the
    // GPU driver: `cpus - 2`, but never more than half the cores and at least one
    // worker. 1-core->1, 2-core->1, 4-core->2, 8-core->4.
    let decode_workers = std::thread::available_parallelism()
        .map(|cpus| {
            cpus.get()
                .saturating_sub(2)
                .clamp(1, (cpus.get() / 2).max(1))
        })
        .unwrap_or(2);
    let (decode_tx, decode_rx) = mpsc::sync_channel::<FetchedTile>(DECODE_QUEUE_BOUND);
    let (decoded_tx, decoded_rx) = mpsc::channel::<DecodedTileResult>();

    let decode_rx = std::sync::Arc::new(std::sync::Mutex::new(decode_rx));
    let mut decode_threads = Vec::with_capacity(decode_workers);
    for _ in 0..decode_workers {
        let rx = decode_rx.clone();
        let tx = decoded_tx.clone();
        let decoder = decoder.clone();
        // B1: decode-queue depth is incremented on send (below) and decremented
        // here the moment a worker takes an item off the channel.
        let worker_pipeline = pipeline.clone();
        decode_threads.push(std::thread::spawn(move || {
            loop {
                let fetched = {
                    let guard = rx.lock().expect("decode queue lock poisoned");
                    guard.recv()
                };
                let Ok(fetched) = fetched else { break };
                worker_pipeline.mark_decode_dequeued();
                let decode_started = Instant::now();
                // Tessellate (for vector) here on the decode pool, not the
                // render thread — see `cpu_tile_from_content`.
                let (tile, error) = match fetched.bytes {
                    Ok(bytes) => match decoder.decode(bytes) {
                        Ok(content) => (Some(cpu_tile_from_content(content)), None),
                        Err(error) => (None, Some(error.to_string())),
                    },
                    Err(error) => (None, Some(error)),
                };
                let _ = tx.send(DecodedTileResult {
                    id: fetched.request.id,
                    metadata: fetched.request.metadata,
                    tile,
                    error,
                    fetch_elapsed: fetched.fetch_elapsed,
                    decode_elapsed: decode_started.elapsed(),
                });
            }
        }));
    }

    let mut scheduler = TileRequestScheduler::new();
    let mut active_fetches = HashSet::new();
    // A1: abort handle per in-flight fetch, so a fetch whose tile drops out of
    // the plan can be cancelled to free its slot immediately.
    let mut abort_handles: HashMap<TileId, tokio::task::AbortHandle> = HashMap::new();
    let mut in_flight_fetches = tokio::task::JoinSet::new();
    // C1: completed fetches that could not be handed to the decode pool because
    // its channel was full. Retried at the TOP of each turn; new fetch dispatch
    // is gated on this being empty, so it never exceeds MAX_CONCURRENT_FETCHES.
    let mut pending_decode: VecDeque<FetchedTile> = VecDeque::new();
    // C: items handed to the decode pool (sitting in the channel or being
    // decoded by a worker) that have not yet come back on `decoded_rx`. Distinct
    // from `pipeline.decode_queue` (channel depth only); this drives the wait
    // strategy so the loop parks on `decoded_rx` while decodes are in flight
    // instead of falling into the long idle sleep and delaying the last tiles.
    let mut decodes_in_flight: usize = 0;
    let mut shutting_down = false;
    // Per-report stats. Accumulated across turns and reset only after a report is
    // actually sent, so a RetainPlan prune applied during a blocking wait is not
    // lost from the next report.
    let mut queued_pruned = 0_u64;
    let mut tile_requests_started = 0_u64;

    // Wait budgets — used only when a turn did no work (see the wait-selection
    // block at the bottom of the loop). None of these is an unconditional sleep.
    const IDLE_WAIT: Duration = Duration::from_millis(100);
    const FETCH_PARK_WAIT: Duration = Duration::from_millis(10);
    const DECODE_WAIT: Duration = Duration::from_millis(10);

    'main: loop {
        // C2: whether this turn made any progress. If it did, we loop again with
        // no wait (more work may already be ready); if not, we fall into exactly
        // ONE blocking wait at the bottom. This is what makes the loop event-
        // driven — there is no fixed per-iteration sleep and no busy spin.
        let mut did_work = false;

        // (a) C1: retry fetch results stashed when the decode channel was full.
        // Done first, and it gates dispatch below, so the stash stays bounded.
        while let Some(fetched) = pending_decode.pop_front() {
            match decode_tx.try_send(fetched) {
                Ok(()) => {
                    pipeline.mark_decode_enqueued();
                    decodes_in_flight += 1;
                    did_work = true;
                }
                Err(mpsc::TrySendError::Full(fetched)) => {
                    // Still full — put it back and stop retrying this turn.
                    pending_decode.push_front(fetched);
                    break;
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    log_warn("decode queue disconnected");
                    break 'main;
                }
            }
        }

        // (b) Drain ALL pending incoming messages, non-blocking, so RetainPlan /
        // staleness is always current before dispatch and reap (C1 fixed the old
        // behavior where a blocked decode handoff starved this intake).
        while let Ok(request) = receiver.try_recv() {
            did_work = true;
            apply_loader_request(
                request,
                &mut scheduler,
                &mut active_fetches,
                &mut abort_handles,
                &source,
                &runtime,
                &pipeline,
                &mut queued_pruned,
                &mut shutting_down,
            );
        }

        // (c) Dispatch fetches — ONLY while `pending_decode` is empty. This gate
        // is what bounds the stash: with no new fetch started while a completed
        // one is still awaiting the decode channel, at most MAX_CONCURRENT_FETCHES
        // results can ever be outstanding (in flight + stashed).
        if pending_decode.is_empty() {
            while in_flight_fetches.len() < MAX_CONCURRENT_FETCHES {
                let Some(request) = scheduler.pop_next(&active_fetches) else {
                    break;
                };
                let request_id = request.id;
                let request_generation = request.metadata.generation;
                let source = source.clone();
                let latency_ms = latency_ms.clone();
                active_fetches.insert(request_id);
                tile_requests_started += 1;
                did_work = true;
                // B1: fetch dispatched — no elapsed yet (latency 0).
                pipeline.push_event(
                    request_id,
                    TilePipelineStage::Fetching,
                    0,
                    request_generation,
                );
                let abort_handle = in_flight_fetches.spawn_on(
                    async move {
                        let fetch_started = Instant::now();
                        let cache_path = source.cache().tile_path(request.id);
                        let remote_url = source.source().tile_url(request.id);
                        // Debug/testing aid: inject artificial network latency before
                        // the load so slow-network behavior can be exercised on demand.
                        let latency = latency_ms.load(Ordering::Relaxed);
                        if latency > 0 {
                            tokio::time::sleep(Duration::from_millis(latency)).await;
                        }
                        let bytes = source
                            .load_tile(request.id)
                            .await
                            .map_err(|error| error.to_string());
                        if let Err(error) = &bytes {
                            log_warn(format!(
                                "tile z={} x={} y={} fetch failed in {}ms cache_path={} remote_url={}: {}",
                                request.id.z,
                                request.id.x,
                                request.id.y,
                                fetch_started.elapsed().as_millis(),
                                cache_path.display(),
                                remote_url,
                                error
                            ));
                        }
                        FetchedTile {
                            request,
                            bytes,
                            fetch_elapsed: fetch_started.elapsed(),
                        }
                    },
                    runtime.handle(),
                );
                abort_handles.insert(request_id, abort_handle);
            }
        }

        // (d) C2: reap ALL fetches ready right now (not one), routing each to the
        // decode pool via try_send-or-stash. `try_join_next` is a synchronous,
        // non-blocking poll of the JoinSet (no runtime, no timer): `Some` = a
        // finished task to route, `None` = nothing ready this instant → stop.
        while let Some(join_result) = in_flight_fetches.try_join_next() {
            did_work = true;
            match route_fetch_result(
                join_result,
                &decode_tx,
                &mut pending_decode,
                &mut abort_handles,
                &mut decodes_in_flight,
                &pipeline,
            ) {
                DecodeHandoff::Continue => {}
                DecodeHandoff::PoolGone => break 'main,
            }
        }

        // (e) Drain all decoded results and forward them to the renderer worker.
        loop {
            match decoded_rx.try_recv() {
                Ok(result) => {
                    did_work = true;
                    apply_decoded_result(
                        result,
                        &commands,
                        &mut scheduler,
                        &mut active_fetches,
                        &source,
                        &runtime,
                        &mut decodes_in_flight,
                        &pipeline,
                    );
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }

        scheduler.rebuild_if_fragmented();
        // B1: publish the live per-stage counts for the HUD (cheap, once per
        // loop turn). `decode_queue` is maintained via inc/dec at the channel.
        pipeline
            .queued
            .store(scheduler.queued_len(), Ordering::Relaxed);
        pipeline
            .fetching
            .store(active_fetches.len(), Ordering::Relaxed);
        let scheduler_stats = scheduler.drain_stats();
        if queued_pruned > 0
            || scheduler_stats.queued_stale_skipped > 0
            || scheduler_stats.queued_active_deferred > 0
            || tile_requests_started > 0
        {
            let _ = commands.send(RenderCommand::TileQueueStats {
                queued_pruned,
                queued_stale_skipped: scheduler_stats.queued_stale_skipped,
                queued_active_deferred: scheduler_stats.queued_active_deferred,
                tile_requests_started,
            });
            queued_pruned = 0;
            tile_requests_started = 0;
        }

        if shutting_down
            && scheduler.is_empty()
            && in_flight_fetches.is_empty()
            && active_fetches.is_empty()
        {
            break;
        }

        // Wait selection (C2, anti-busy-loop). Exactly one blocking wait per idle
        // turn, chosen by what is actually outstanding, so the CPU is ~0 when
        // idle and there is never a busy spin nor a fixed unconditional sleep.
        if did_work {
            // Progress was made — more may be ready right now; loop with no wait.
            // Bounded: `did_work` only trips on real progress (a finite amount
            // drains each turn), so the loop goes idle and blocks once it stops.
            continue;
        }

        // `pending_decode` non-empty implies the decode channel is full, which
        // implies decodes are in flight; either way the decode pool is busy.
        let decodes_outstanding = decodes_in_flight > 0 || !pending_decode.is_empty();

        if !in_flight_fetches.is_empty() {
            // Only async fetches to wait on: park on the next completion (bounded
            // by FETCH_PARK_WAIT so a RetainPlan/Load arriving mid-wait is still
            // seen promptly), routing the result rather than discarding it.
            if let Ok(Some(join_result)) = runtime.block_on(async {
                tokio::time::timeout(FETCH_PARK_WAIT, in_flight_fetches.join_next()).await
            }) {
                match route_fetch_result(
                    join_result,
                    &decode_tx,
                    &mut pending_decode,
                    &mut abort_handles,
                    &mut decodes_in_flight,
                    &pipeline,
                ) {
                    DecodeHandoff::Continue => {}
                    DecodeHandoff::PoolGone => break 'main,
                }
            }
        } else if decodes_outstanding {
            // Fetches done, decode workers still busy. We cannot select on both
            // channels at once, so park briefly on `decoded_rx` to forward
            // finished tiles without delay; new requests wait at most DECODE_WAIT.
            match decoded_rx.recv_timeout(DECODE_WAIT) {
                Ok(result) => apply_decoded_result(
                    result,
                    &commands,
                    &mut scheduler,
                    &mut active_fetches,
                    &source,
                    &runtime,
                    &mut decodes_in_flight,
                    &pipeline,
                ),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break 'main,
            }
        } else {
            // Fully idle: nothing queued, in flight, decoding, or stashed. Block
            // until a request arrives (wakes immediately on send); the timeout
            // only bounds how often an idle thread re-checks, keeping CPU ~0.
            match receiver.recv_timeout(IDLE_WAIT) {
                Ok(request) => apply_loader_request(
                    request,
                    &mut scheduler,
                    &mut active_fetches,
                    &mut abort_handles,
                    &source,
                    &runtime,
                    &pipeline,
                    &mut queued_pruned,
                    &mut shutting_down,
                ),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break 'main,
            }
        }
    }

    drop(decode_tx);
    for handle in decode_threads {
        let _ = handle.join();
    }
    log_info("tile loader thread stopped");
}

impl GpuSurface {
    fn new(source: SurfaceSource, runtime: &tokio::runtime::Runtime) -> Result<Self, String> {
        // `mut` is only needed on Android, where the backend is overridden below.
        #[cfg_attr(not(target_os = "android"), allow(unused_mut))]
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        // Android forces the GL backend (kept from the original renderer — the
        // emulator's Vulkan path was unreliable). Off-Android use wgpu's default
        // backend selection (Vulkan/Metal/DX12). This is a target split, not a
        // feature split: a Linux `android-renderer` smoke build must not force GL.
        #[cfg(target_os = "android")]
        {
            instance_descriptor.backends = wgpu::Backends::GL;
        }
        let instance = wgpu::Instance::new(instance_descriptor);
        let surface = match &source {
            #[cfg(target_os = "android")]
            SurfaceSource::Android(native_window) => {
                log_info("using OpenGL backend for Android wgpu surface");
                let raw_window_handle =
                    wgpu::rwh::AndroidNdkWindowHandle::new(native_window.raw_handle()).into();
                let raw_display_handle = wgpu::rwh::AndroidDisplayHandle::new().into();
                unsafe {
                    instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                        raw_display_handle: Some(raw_display_handle),
                        raw_window_handle,
                    })
                }
                .map_err(|error| error.to_string())?
            }
            #[cfg(not(target_os = "android"))]
            SurfaceSource::Desktop(window) => {
                // Same unsafe RawHandle path as Android so the surface is
                // 'static and the window is kept alive via `_surface_source`.
                // The concrete desktop window is supplied by the T-2 harness.
                let raw_window_handle = window
                    .window_handle()
                    .map_err(|error| error.to_string())?
                    .as_raw();
                let raw_display_handle = window
                    .display_handle()
                    .map_err(|error| error.to_string())?
                    .as_raw();
                unsafe {
                    instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                        raw_display_handle: Some(raw_display_handle),
                        raw_window_handle,
                    })
                }
                .map_err(|error| error.to_string())?
            }
        };
        let adapter = runtime
            .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                // wgpu 30 added limit bucketing (a fingerprinting mitigation for
                // untrusted/web content); `false` keeps the native renderer's
                // pre-30 behavior of exposing the adapter's real limits.
                apply_limit_buckets: false,
            }))
            .map_err(|error| error.to_string())?;
        let adapter_limits = adapter.limits();
        let mut required_limits =
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
        // The engine uses no compute pipelines and no storage buffers/textures, but
        // downlevel_defaults() still requests compute limits (e.g.
        // max_compute_workgroups_per_dimension = 65535) and storage limits (e.g.
        // max_storage_buffer_binding_size = 128 MiB) that the Android emulator's GLES
        // adapter does not grant (it reports these as low as 0), which fails request_device
        // and leaves the map black. Clamp these (unused) limits down to what the adapter
        // actually reports; real devices already meet or exceed what the renderer needs.
        required_limits.max_compute_workgroups_per_dimension = required_limits
            .max_compute_workgroups_per_dimension
            .min(adapter_limits.max_compute_workgroups_per_dimension);
        required_limits.max_compute_invocations_per_workgroup = required_limits
            .max_compute_invocations_per_workgroup
            .min(adapter_limits.max_compute_invocations_per_workgroup);
        required_limits.max_compute_workgroup_size_x = required_limits
            .max_compute_workgroup_size_x
            .min(adapter_limits.max_compute_workgroup_size_x);
        required_limits.max_compute_workgroup_size_y = required_limits
            .max_compute_workgroup_size_y
            .min(adapter_limits.max_compute_workgroup_size_y);
        required_limits.max_compute_workgroup_size_z = required_limits
            .max_compute_workgroup_size_z
            .min(adapter_limits.max_compute_workgroup_size_z);
        required_limits.max_compute_workgroup_storage_size = required_limits
            .max_compute_workgroup_storage_size
            .min(adapter_limits.max_compute_workgroup_storage_size);
        required_limits.max_storage_buffer_binding_size = required_limits
            .max_storage_buffer_binding_size
            .min(adapter_limits.max_storage_buffer_binding_size);
        required_limits.max_storage_buffers_per_shader_stage = required_limits
            .max_storage_buffers_per_shader_stage
            .min(adapter_limits.max_storage_buffers_per_shader_stage);
        required_limits.max_storage_textures_per_shader_stage = required_limits
            .max_storage_textures_per_shader_stage
            .min(adapter_limits.max_storage_textures_per_shader_stage);
        required_limits.max_dynamic_storage_buffers_per_pipeline_layout = required_limits
            .max_dynamic_storage_buffers_per_pipeline_layout
            .min(adapter_limits.max_dynamic_storage_buffers_per_pipeline_layout);
        // Raster-tile texture-array capacity: the target layer count clamped to what
        // the adapter grants (GLES3 guarantees ≥256). `downlevel_defaults()` already
        // requests 256 array layers, so `max` below only raises the requested limit
        // when the clamped capacity exceeds 256 — and never above the adapter's max,
        // keeping request_device valid. No artificial floor is applied: if an adapter
        // reports fewer than the safe working-set minimum we clamp to what it grants
        // and warn, rather than requesting more layers than it supports.
        let adapter_max_layers = adapter_limits.max_texture_array_layers;
        let tile_array_capacity = TILE_ARRAY_LAYER_CAP.min(adapter_max_layers);
        if adapter_max_layers < TILE_ARRAY_MIN_LAYERS {
            log_warn(format!(
                "adapter max_texture_array_layers={} is below the safe raster-tile \
                 working set ({}); the tile array may churn near capacity",
                adapter_max_layers, TILE_ARRAY_MIN_LAYERS
            ));
        }
        required_limits.max_texture_array_layers = required_limits
            .max_texture_array_layers
            .max(tile_array_capacity);
        // One-time GPU-capability log: the adapter's array-layer limit and the CAP
        // the raster tile array is created with (useful when diagnosing per-device
        // texture-array limits on real hardware).
        log_info(format!(
            "tile texture array: adapter max_texture_array_layers={}, using CAP={}",
            adapter_limits.max_texture_array_layers, tile_array_capacity
        ));
        let (device, queue) = runtime
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("osm-map-renderer-device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
            .map_err(|error| error.to_string())?;
        // The swapchain surface config format. Prefer an sRGB format when the backend
        // exposes one: desktop (Vulkan/Metal) does (e.g. Bgra8UnormSrgb), which makes
        // the render target hardware-encode linear->sRGB — the correct reference path.
        // The Android GL backend exposes ONLY non-sRGB swapchain formats (empirically
        // [Rgba8Unorm, Bgra8Unorm, Rgba16Float]) and does not support
        // SURFACE_VIEW_FORMATS, so neither an sRGB surface nor an sRGB view of it is
        // possible; `find` returns None and we keep `formats.first()`. On that
        // non-sRGB path the shaders apply the sRGB OETF themselves (see `encode_srgb`).
        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|format| format.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface reported no supported formats".to_owned())?;
        // When the render target is NOT an sRGB format the hardware does no linear->
        // sRGB encode on store, so the fragment shaders must apply it manually to
        // match the desktop sRGB-target reference. On an sRGB target this is `false`
        // and the injected `encode_srgb` is the identity (no double encode).
        let surface_is_srgb = surface_format.is_srgb();
        let tile_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("osm-map-renderer-tile-bind-group-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            // The raster pass samples ONE texture-2d-array (all tiles
                            // as layers) so the whole pass binds a single texture.
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("osm-map-renderer-tile-pipeline-layout"),
            bind_group_layouts: &[Some(&tile_bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("osm-map-renderer-tile-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}{}", srgb_encode_prelude(surface_is_srgb), TILE_SHADER).into(),
            ),
        });
        let tile_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("osm-map-renderer-tile-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let quad_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("osm-map-renderer-tile-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    // Slot 0: the static unit quad (per-vertex).
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TileQuadVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &TILE_QUAD_VERTEX_ATTRIBUTES,
                    }),
                    // Slot 1: per-instance tile placement + uv_rect + layer.
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TileInstanceRaw>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &TILE_INSTANCE_ATTRIBUTES,
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // Static unit-quad vertex buffer, uploaded once (shared by every instance).
        let tile_unit_quad_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-map-renderer-tile-unit-quad-buffer"),
            size: std::mem::size_of_val(&TILE_UNIT_QUAD) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tile_unit_quad_buffer, 0, bytes_of(&TILE_UNIT_QUAD));
        // Per-frame instance buffer, grown on demand in the raster pass.
        let tile_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-map-renderer-tile-instance-buffer"),
            size: 1,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The shared raster texture array: TILE×TILE×CAP, `Rgba8UnormSrgb` (same
        // format as the old per-tile textures), one bind group over its full-array
        // view + the sampler. Created once; `upload_tile` writes tiles into layers.
        let tile_array_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("osm-map-renderer-tile-array-texture"),
            size: wgpu::Extent3d {
                width: TILE_ARRAY_TILE_SIZE_PX,
                height: TILE_ARRAY_TILE_SIZE_PX,
                depth_or_array_layers: tile_array_capacity,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let tile_array_view = tile_array_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("osm-map-renderer-tile-array-view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let tile_array_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("osm-map-renderer-tile-array-bind-group"),
            layout: &tile_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tile_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&tile_sampler),
                },
            ],
        });

        // Vector render path: a position+color pipeline whose per-tile transform
        // (normalized tile-local -> clip space) is a dynamic-offset uniform.
        #[cfg(feature = "vector")]
        let vector_transform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("osm-map-renderer-vector-transform-layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(TILE_TRANSFORM_SIZE),
                    },
                    count: None,
                }],
            });
        #[cfg(feature = "vector")]
        let vector_pipeline = {
            let vector_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("osm-map-renderer-vector-pipeline-layout"),
                    bind_group_layouts: &[Some(&vector_transform_layout)],
                    immediate_size: 0,
                });
            let vector_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("osm-map-renderer-vector-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    format!("{}{}", srgb_encode_prelude(surface_is_srgb), VECTOR_SHADER).into(),
                ),
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("osm-map-renderer-vector-pipeline"),
                layout: Some(&vector_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &vector_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<crate::vector_mesh::VectorVertex>()
                            as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &VECTOR_VERTEX_ATTRIBUTES,
                    })],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &vector_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        // Persistent transform uniform buffer, sized for one tile initially and
        // grown on demand in `render_vector`.
        #[cfg(feature = "vector")]
        let vector_transform_buffer_capacity_bytes = device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(TILE_TRANSFORM_SIZE as u32)
            as u64;
        #[cfg(feature = "vector")]
        let vector_transform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-map-renderer-vector-transform-buffer"),
            size: vector_transform_buffer_capacity_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        #[cfg(feature = "vector")]
        let vector_transform_bind_group = create_vector_transform_bind_group(
            &device,
            &vector_transform_layout,
            &vector_transform_buffer,
        );

        // The instanced marker pipeline shares the swapchain format so its pass
        // composites over the tile/vector passes with `LoadOp::Load`. It derives the
        // same in-shader sRGB-encode decision from that format (see `encode_srgb`).
        #[cfg(feature = "marker-render")]
        let markers = crate::marker_render::MarkerPipeline::new(&device, surface_format);

        Ok(Self {
            surface,
            _instance: instance,
            adapter,
            device,
            queue,
            quad_pipeline,
            tile_unit_quad_buffer,
            tile_instance_buffer,
            tile_instance_buffer_capacity_bytes: 1,
            tile_array_texture,
            tile_array_bind_group,
            // The raster GPU cache holds up to CAP tiles, one per array layer. Its
            // byte limit is the smaller of the configured GPU budget and what the
            // array can physically hold (CAP × one-tile-bytes), so the byte-based
            // eviction in `enforce_cache_limits` keeps the resident count within the
            // array's layer capacity (each layer is a fixed 256×256×4 slot). With the
            // 512-layer CAP this is 128 MiB (512 tiles) — equal to the 128 MiB budget
            // and several times the largest realistic working set.
            uploaded_tiles: TileArrayCache::new(
                tile_array_capacity,
                (tile_array_capacity as usize * RASTER_TILE_APPROX_BYTES)
                    .min(TileCacheLimits::default().gpu_bytes),
            ),
            #[cfg(feature = "vector")]
            vector_pipeline,
            #[cfg(feature = "vector")]
            vector_transform_layout,
            #[cfg(feature = "vector")]
            vector_transform_buffer,
            #[cfg(feature = "vector")]
            vector_transform_buffer_capacity_bytes,
            #[cfg(feature = "vector")]
            vector_transform_bind_group,
            #[cfg(feature = "vector")]
            uploaded_vector_tiles: SizedLruCache::new(TileCacheLimits::default().gpu_bytes),
            #[cfg(feature = "marker-render")]
            markers,
            #[cfg(feature = "marker-render")]
            marker_origin_z0: (0.0, 0.0),
            config: None,
            surface_format,
            surface_is_srgb,
            #[cfg(not(target_os = "android"))]
            overlay: None,
            _surface_source: source,
        })
    }

    fn configure(&mut self, width_px: u32, height_px: u32) {
        if width_px == 0 || height_px == 0 {
            return;
        }

        let Some(mut config) = self
            .surface
            .get_default_config(&self.adapter, width_px, height_px)
        else {
            log_error("failed to choose Android wgpu surface configuration");
            return;
        };

        // `get_default_config` picks `caps.formats[0]`, which has NO sRGB preference,
        // whereas the pipelines were built for the sRGB-preferring `surface_format`
        // resolved in `new` (see there). Force the swapchain to that SAME format so
        // the swapchain texture format and the pipelines' `ColorTargetState.format`
        // cannot diverge on any backend/driver that orders formats differently — a
        // mismatch is a wgpu validation error at render. `surface_format` was chosen
        // from `caps.formats`, so it is always a valid surface format.
        config.format = self.surface_format;

        // The desktop egui overlay renders into a non-sRGB view of the swapchain
        // to avoid double gamma correction (see `render`); the map path keeps
        // rendering into the sRGB `config.format` view unchanged. Whitelist the
        // stripped format so that non-sRGB view is allowed. Harmless on Android
        // (no overlay), but gated to keep the Android surface config untouched.
        //
        // Android note: the GL backend does NOT support the SURFACE_VIEW_FORMATS
        // downlevel flag, so a `view_formats` whitelist here would fail
        // `Surface::configure` outright. The Android sRGB correction is therefore
        // done in-shader (see `encode_srgb`), not via a swapchain view.
        #[cfg(not(target_os = "android"))]
        if config.format.is_srgb() {
            config.view_formats = vec![config.format.remove_srgb_suffix()];
        }

        self.surface.configure(&self.device, &config);
        self.config = Some(config);
    }

    /// Whether the tile is already in the GPU cache for the given instance
    /// format. Vector mode must consult `uploaded_vector_tiles`, not the raster
    /// `uploaded_tiles` (which stays empty in vector mode), or the upload-gating
    /// loop treats every vector tile as perpetually not-yet-uploaded.
    fn tile_uploaded(&self, tile_id: &TileId, format: TileFormat) -> bool {
        match format {
            TileFormat::Raster => self.uploaded_tiles.contains_key(tile_id),
            #[cfg(feature = "vector")]
            TileFormat::Vector => self.uploaded_vector_tiles.contains_key(tile_id),
            #[cfg(not(feature = "vector"))]
            TileFormat::Vector => false,
        }
    }

    /// (bytes, entry count) of the GPU cache active for the instance format —
    /// raster `uploaded_tiles` or, under `vector`, `uploaded_vector_tiles`. The
    /// inactive cache stays empty, so only the active one is reported.
    fn active_cache_usage(&self, format: TileFormat) -> (usize, usize) {
        match format {
            TileFormat::Raster => (
                self.uploaded_tiles.current_size_bytes,
                self.uploaded_tiles.entries.len(),
            ),
            #[cfg(feature = "vector")]
            TileFormat::Vector => (
                self.uploaded_vector_tiles.current_size_bytes,
                self.uploaded_vector_tiles.entries.len(),
            ),
            #[cfg(not(feature = "vector"))]
            TileFormat::Vector => (0, 0),
        }
    }

    fn upload_tile(
        &mut self,
        tile_id: TileId,
        tile: &RasterTile,
        telemetry: &mut TileTelemetry,
        protected: &HashSet<TileId>,
    ) {
        let upload_started = std::time::Instant::now();
        // The texture array has fixed 256×256 layers and ALL engine tile geometry is
        // built on `osm_core::TILE_SIZE_PX` (256) — a non-256 tile can't be placed
        // correctly anywhere in the engine, not just this array. 256px is therefore
        // an engine-wide invariant: standard OSM raster tiles are 256px, so this only
        // ever trips on a misconfigured tile source. That is a source-config error,
        // not a runtime-recoverable case — reject the tile rather than corrupt a
        // layer. (A non-256 source keeps getting retried+rejected each frame; fix the
        // source config, don't try to rescale here.)
        if tile.width != TILE_ARRAY_TILE_SIZE_PX || tile.height != TILE_ARRAY_TILE_SIZE_PX {
            log_warn(format!(
                "skipping raster tile {:?}: size {}x{} != required {}px",
                tile_id, tile.width, tile.height, TILE_ARRAY_TILE_SIZE_PX
            ));
            return;
        }
        // Allocate (or reuse) the array layer for this tile, then write the pixels
        // into that layer via `origin.z = layer`.
        let texture_size_bytes = tile.width as usize * tile.height as usize * 4;
        let layer = self
            .uploaded_tiles
            .allocate(tile_id, texture_size_bytes, protected);
        let size = wgpu::Extent3d {
            width: tile.width,
            height: tile.height,
            depth_or_array_layers: 1,
        };
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.tile_array_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &tile.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tile.width * 4),
                rows_per_image: Some(tile.height),
            },
            size,
        );
        telemetry.record_upload(upload_started.elapsed());
    }

    /// Uploads a tessellated mesh as per-chunk vertex/index buffers. Uses the
    /// same `create_buffer` + `write_buffer` pattern as the raster path (no new
    /// wgpu util feature).
    #[cfg(feature = "vector")]
    fn upload_vector_tile(
        &mut self,
        tile_id: TileId,
        mesh: &crate::vector_mesh::TileMesh,
        telemetry: &mut TileTelemetry,
    ) {
        let upload_started = std::time::Instant::now();
        let mut chunks = Vec::with_capacity(mesh.chunks.len());
        let mut size_bytes = 0_usize;
        for chunk in &mesh.chunks {
            if chunk.vertices.is_empty() || chunk.indices.is_empty() {
                continue;
            }
            let vertex_bytes = bytes_of(&chunk.vertices);
            let vertex_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-vector-vertex-buffer"),
                size: vertex_bytes.len() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&vertex_buffer, 0, vertex_bytes);
            // Pad the u16 index data up to wgpu's 4-byte COPY_BUFFER_ALIGNMENT;
            // an odd triangle count makes the raw byte length a non-multiple of
            // 4, which `write_buffer` rejects. `index_count` stays the real count
            // so the trailing pad indices are never drawn.
            let index_bytes = bytes_of(&chunk.indices);
            let padded_index_len = crate::vector_mesh::padded_index_bytes_len(&chunk.indices);
            let mut padded_index_bytes = index_bytes.to_vec();
            padded_index_bytes.resize(padded_index_len, 0);
            let index_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-vector-index-buffer"),
                size: padded_index_len as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&index_buffer, 0, &padded_index_bytes);
            size_bytes += vertex_bytes.len() + padded_index_len;
            chunks.push(GpuMeshChunk {
                vertex_buffer,
                index_buffer,
                index_count: chunk.indices.len() as u32,
            });
        }
        self.uploaded_vector_tiles
            .insert(tile_id, UploadedVectorTile { chunks }, size_bytes);
        telemetry.record_upload(upload_started.elapsed());
    }

    // The map render entry point: tile/vector/marker passes share one encoder +
    // per-frame camera scalars, so a wide parameter list is inherent here.
    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        visible_tiles: Option<&[osm_renderer::VisibleTile]>,
        stale_tiles: &[osm_renderer::VisibleTile],
        mode: TileFormat,
        bearing_rad: f64,
        focal_ndc: (f32, f32),
        // Continuous camera zoom + camera center in the zoom-0 world-pixel space:
        // the marker pass needs them to build its per-frame uniform (the tile/vector
        // paths pre-bake positions CPU-side and don't). Cheap to thread even when
        // the marker pass is inactive.
        zoom: f64,
        center_z0: (f64, f64),
    ) -> Option<RenderStats> {
        self.config.as_ref()?;

        // Aspect-corrected rotation about the focal point (NDC), computed once and
        // shared by both draw paths so raster and vector stay aligned. Identity at
        // bearing 0; focal `(0, 0)` = surface center when there are no insets.
        let rotation = {
            let config = self
                .config
                .as_ref()
                .expect("surface configuration should exist");
            ViewRotation::new(
                bearing_rad,
                config.width as f32,
                config.height as f32,
                focal_ndc.0,
                focal_ndc.1,
            )
        };

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                if let Some(config) = self.config.clone() {
                    self.surface.configure(&self.device, &config);
                }
                return None;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return None;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log_error("Android wgpu surface returned a validation error");
                return None;
            }
        };

        // The map renders straight into the swapchain's own format. On desktop that
        // format is sRGB, so the hardware performs the linear->sRGB encode. On Android
        // (GL) it is non-sRGB and the fragment shaders do the encode themselves (see
        // `encode_srgb`) — the swapchain format could not be an sRGB one nor viewed as
        // sRGB (no SURFACE_VIEW_FORMATS on the GL backend).
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // The clear color is authored in linear space (like every color the shaders
        // emit). A desktop sRGB render target hardware-encodes it linear->sRGB; a
        // non-sRGB target (Android GL) stores it raw, which would show a too-dark
        // background. Match desktop by pre-encoding the clear color on the non-sRGB
        // path (mirrors the in-shader `encode_srgb`, which the clear pass bypasses).
        let clear_color = if self.surface_is_srgb {
            CLEAR_COLOR
        } else {
            srgb_encode_color(CLEAR_COLOR)
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("osm-map-renderer-clear-encoder"),
            });
        {
            let _render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("osm-map-renderer-clear-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }

        let mut stats = visible_tiles
            .map(|tiles| RenderStats {
                visible_tiles: tiles.len(),
                ..Default::default()
            })
            .unwrap_or_default();

        match mode {
            // Raster path — one texture-2d-array bind + a single instanced draw over
            // all quads. Every quad (stale base, direct, ancestor sub-UV, child) is
            // one `TileInstanceRaw`; instance order IS paint order (no depth buffer,
            // opaque tiles, ALPHA_BLENDING), so stale/ancestor are pushed first and
            // current tiles later paint over them — matching the old per-tile loop.
            TileFormat::Raster => {
                let config = self
                    .config
                    .as_ref()
                    .expect("surface configuration should exist")
                    .clone();
                let mut instances: Vec<TileInstanceRaw> = Vec::new();

                for stale_tile in stale_tiles {
                    let Some(tile_draw) = self.resolve_tile_draw(stale_tile.id) else {
                        continue;
                    };
                    instances.push(tile_instance(
                        TileQuad {
                            screen_x_px: stale_tile.screen_x_px,
                            screen_y_px: stale_tile.screen_y_px,
                            size_px: stale_tile.size_px,
                            uv_left: tile_draw.uv_left,
                            uv_right: tile_draw.uv_right,
                            uv_top: tile_draw.uv_top,
                            uv_bottom: tile_draw.uv_bottom,
                        },
                        &config,
                        rotation,
                        tile_draw.layer,
                    ));
                }

                if let Some(visible_tiles) = visible_tiles {
                    let mut missing_tiles = 0_usize;

                    for visible_tile in visible_tiles {
                        let has_direct_tile = self.uploaded_tiles.contains_key(&visible_tile.id);
                        if let Some(tile_draw) = self.resolve_tile_draw(visible_tile.id) {
                            instances.push(tile_instance(
                                TileQuad {
                                    screen_x_px: visible_tile.screen_x_px,
                                    screen_y_px: visible_tile.screen_y_px,
                                    size_px: visible_tile.size_px,
                                    uv_left: tile_draw.uv_left,
                                    uv_right: tile_draw.uv_right,
                                    uv_top: tile_draw.uv_top,
                                    uv_bottom: tile_draw.uv_bottom,
                                },
                                &config,
                                rotation,
                                tile_draw.layer,
                            ));
                            if has_direct_tile {
                                stats.drawn_visible_tile_ids.push(visible_tile.id);
                            }
                            continue;
                        }

                        let child_draws = self.resolve_child_tile_draws(visible_tile.id);
                        if child_draws.is_empty() {
                            missing_tiles += 1;
                            continue;
                        }

                        let child_size_px = visible_tile.size_px * 0.5;
                        for (quadrant_x, quadrant_y, tile_draw) in child_draws {
                            instances.push(tile_instance(
                                TileQuad {
                                    screen_x_px: visible_tile.screen_x_px
                                        + quadrant_x as f32 * child_size_px,
                                    screen_y_px: visible_tile.screen_y_px
                                        + quadrant_y as f32 * child_size_px,
                                    size_px: child_size_px,
                                    uv_left: tile_draw.uv_left,
                                    uv_right: tile_draw.uv_right,
                                    uv_top: tile_draw.uv_top,
                                    uv_bottom: tile_draw.uv_bottom,
                                },
                                &config,
                                rotation,
                                tile_draw.layer,
                            ));
                        }
                    }

                    stats.missing_tiles = missing_tiles;
                }

                if !instances.is_empty() {
                    stats.drawn_tiles = instances.len();
                    self.ensure_tile_instance_buffer_capacity(
                        (instances.len() * std::mem::size_of::<TileInstanceRaw>()) as u64,
                    );
                    self.write_tile_instances(&instances);
                    let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("osm-map-renderer-tile-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    render_pass.set_pipeline(&self.quad_pipeline);
                    // One bind group (the whole texture array + sampler), the static
                    // unit quad, the per-frame instance buffer — then a SINGLE draw of
                    // all instances (was ~72+ draws, one per tile).
                    render_pass.set_bind_group(0, &self.tile_array_bind_group, &[]);
                    render_pass.set_vertex_buffer(0, self.tile_unit_quad_buffer.slice(..));
                    let instance_bytes =
                        (instances.len() * std::mem::size_of::<TileInstanceRaw>()) as u64;
                    render_pass
                        .set_vertex_buffer(1, self.tile_instance_buffer.slice(0..instance_bytes));
                    render_pass.draw(0..6, 0..instances.len() as u32);
                }
            }
            // Vector path — tessellated geometry with per-tile transform uniforms.
            // No missing-tile/child fallback (MVP): a tile draws only once its
            // mesh is uploaded. When `vector` is off there are no vector tiles, so
            // only the clear pass above runs.
            TileFormat::Vector => {
                #[cfg(feature = "vector")]
                self.render_vector(
                    &view,
                    &mut encoder,
                    visible_tiles,
                    stale_tiles,
                    rotation,
                    &mut stats,
                );
            }
        }

        // Marker pass — an explicit step after the tile/vector pass (`LoadOp::Load`,
        // same encoder, before overlay + the single submit). This interim explicit
        // ordering IS the Phase-0 form (spec §Layer-stack integration); the full
        // data-driven `Tile < Vector < Marker` layer walk is T-10. The instance
        // buffer was (re)uploaded before this call only if `markers_dirty`; here we
        // just refresh the per-frame camera uniform and issue the single draw.
        #[cfg(feature = "marker-render")]
        self.render_markers(&view, &mut encoder, rotation, focal_ndc, zoom, center_z0);

        // Composite the desktop overlay (if any) into the same frame, using the
        // same encoder + swapchain view, so it lands in the single submit below.
        // Take/put-back avoids borrowing `self.overlay` while also borrowing
        // `self.device`/`self.queue`/`self.config`.
        #[cfg(not(target_os = "android"))]
        if let Some(mut overlay) = self.overlay.take() {
            let config = self
                .config
                .as_ref()
                .expect("surface configuration should exist");
            // Composite egui into a non-sRGB view of the same swapchain texture so
            // its premultiplied-alpha output isn't gamma-corrected a second time
            // (configure() whitelisted this view format). The map already drew into
            // the sRGB `view`; when the surface isn't sRGB the stripped format
            // equals the surface format, so this degrades to a plain view.
            let overlay_view = if config.format.is_srgb() {
                frame.texture.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(config.format.remove_srgb_suffix()),
                    ..Default::default()
                })
            } else {
                frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            overlay.paint(
                &self.device,
                &self.queue,
                &mut encoder,
                &overlay_view,
                config,
            );
            self.overlay = Some(overlay);
        }

        self.queue.submit(Some(encoder.finish()));
        // wgpu 30 moved SurfaceTexture::present() onto the queue.
        self.queue.present(frame);
        Some(stats)
    }

    /// Rebuild + re-upload the marker instance buffer. Called only when
    /// `markers_dirty` is set (AC-25) — a camera-only move never reaches here.
    /// `origin_z0` is the floating-origin reference `R` the instances were built
    /// against; recorded so the per-frame uniform can carry `R − camera_center`.
    #[cfg(feature = "marker-render")]
    fn upload_marker_instances(
        &mut self,
        instances: &[crate::marker_render::MarkerInstance],
        origin_z0: (f64, f64),
    ) {
        self.marker_origin_z0 = origin_z0;
        self.markers
            .upload_instances(&self.device, &self.queue, instances);
    }

    /// Coalesced, position-only write for a batch of marker slots — the Phase-C tween's
    /// per-tick GPU write (T-5). Mirrors [`upload_marker_instances`] as the thin
    /// `GpuSurface` seam over [`MarkerPipeline::write_marker_slot_positions`]: it moves
    /// each `(slot, rel_offset_z0)` in `updates` via a single `queue.write_buffer` over
    /// the touched slot range, without a full buffer rebuild. The caller guarantees the
    /// slots were produced by the current rebuild's slot map and the origin `R` is
    /// unchanged.
    #[cfg(feature = "marker-render")]
    fn write_marker_slot_positions(&mut self, updates: &[(u32, [f32; 2])]) {
        self.markers
            .write_marker_slot_positions(&self.queue, updates);
    }

    /// Encode the marker pass into the shared frame encoder. Refreshes the per-frame
    /// camera uniform from the SHARED `ViewRotation` (one rotation impl — the vertex
    /// shader reproduces `project_geo_to_screen` from these terms, guarded by the
    /// pure↔`ViewRotation` equivalence test), then issues the single instanced draw.
    #[cfg(feature = "marker-render")]
    fn render_markers(
        &mut self,
        view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
        rotation: ViewRotation,
        // Inset-aware focal point (NDC) that `render` computed from
        // `viewport.focal_px()` — the SAME anchor the tile/vector paths and
        // `project_geo_to_screen` use. Threaded in directly instead of recovered
        // from `rotation.pivot`: at bearing 0 `ViewRotation::new` returns identity
        // with `pivot = (0, 0)` (full-surface center), which discards the content
        // insets and offsets markers from their geo point. `rotation` is used only
        // for the linear terms (a, b, d, e); its pivot must not drive the anchor.
        focal_ndc: (f32, f32),
        zoom: f64,
        center_z0: (f64, f64),
    ) {
        let Some(config) = self.config.as_ref() else {
            return;
        };
        let width = config.width as f32;
        let height = config.height as f32;
        // Floating-origin residual: `R − camera_center` in f64, cast small. Summed
        // with each instance's `rel_offset_z0` in the shader (see MarkerUniform).
        let origin_minus_center = (
            self.marker_origin_z0.0 - center_z0.0,
            self.marker_origin_z0.1 - center_z0.1,
        );
        let uniform = Self::build_marker_uniform(
            rotation,
            focal_ndc,
            width,
            height,
            origin_minus_center,
            zoom,
        );
        self.markers.write_uniform(&self.queue, &uniform);
        self.markers.encode(encoder, view);
    }

    /// Pure builder for the per-frame `MarkerUniform` (no GPU/`self`), extracted so
    /// the anchor math is unit-testable without a device. `focal_ndc` is the
    /// inset-aware focal `render` passes through; `focal_px` is derived from it (NOT
    /// from `rotation.pivot`, which is `(0, 0)` at bearing 0 and would ignore content
    /// insets). `rotation` contributes only the linear terms `(a, b, d, e)`.
    #[cfg(feature = "marker-render")]
    fn build_marker_uniform(
        rotation: ViewRotation,
        focal_ndc: (f32, f32),
        width: f32,
        height: f32,
        origin_minus_center: (f64, f64),
        zoom: f64,
    ) -> crate::marker_render::MarkerUniform {
        let focal_px = (
            (focal_ndc.0 + 1.0) * 0.5 * width,
            (1.0 - focal_ndc.1) * 0.5 * height,
        );
        crate::marker_render::MarkerUniform {
            origin_minus_center: [origin_minus_center.0 as f32, origin_minus_center.1 as f32],
            focal_px: [focal_px.0, focal_px.1],
            viewport_px: [width, height],
            focal_ndc: [focal_ndc.0, focal_ndc.1],
            rot: [rotation.a, rotation.b, rotation.d, rotation.e],
            scale: 2.0_f32.powf(zoom as f32),
            zoom: zoom as f32,
            _pad: [0.0, 0.0],
        }
    }

    /// Draws the uploaded vector meshes for the current camera. Packs one
    /// `TileTransform` per drawn tile into the persistent dynamic-offset uniform
    /// buffer (grown only when the tile count outstrips capacity — no per-frame
    /// allocation), then issues one indexed draw per mesh chunk. Iterates stale
    /// tiles then visible tiles to match the raster draw order.
    #[cfg(feature = "vector")]
    fn render_vector(
        &mut self,
        view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
        visible_tiles: Option<&[osm_renderer::VisibleTile]>,
        stale_tiles: &[osm_renderer::VisibleTile],
        rotation: ViewRotation,
        stats: &mut RenderStats,
    ) {
        let Some(config) = self.config.as_ref() else {
            return;
        };
        let width = config.width as f32;
        let height = config.height as f32;

        // Each transform occupies one dynamic-offset slot, padded to the device's
        // minimum uniform-buffer offset alignment (typically 256 bytes).
        let alignment = self
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(TILE_TRANSFORM_SIZE as u32) as u64;

        // Collect the tiles that have an uploaded mesh, in draw order, touching
        // the LRU as we go. `visible` marks the ones that count as drawn.
        let mut draws: Vec<(TileId, TileTransform, bool)> = Vec::new();
        let push_tile = |tile: &osm_renderer::VisibleTile, visible: bool| {
            // North-up per-tile scale/offset (unchanged), then folded through the
            // aspect-corrected rotation about the focal point. The displayed
            // position is R·(north_up_ndc - pivot) + pivot, and north_up_ndc =
            // diag(scaleX, scaleY)·p + offset_unrot, so:
            //   matrix = R_aspect·diag(scaleX, scaleY)  (pure linear part)
            //   offset = R_aspect·(offset_unrot - pivot) + pivot
            // This is the SAME formula the raster path applies to its NDC corners
            // (`rotation.apply` on a point), so raster and vector pivot about the
            // identical focal NDC. At bearing 0 R_aspect is identity and the pivot
            // is irrelevant, reproducing the previous axis-aligned transform.
            let scale_x = tile.size_px / width * 2.0;
            let scale_y = -(tile.size_px / height * 2.0);
            let offset_x = tile.screen_x_px / width * 2.0 - 1.0;
            let offset_y = 1.0 - tile.screen_y_px / height * 2.0;
            // Columns of R_aspect·diag(scaleX, scaleY), packed as (m00, m10, m01,
            // m11). Linear-only (no pivot) — the pivot translation lives in offset.
            let (col0_x, col0_y) = rotation.apply_linear(scale_x, 0.0);
            let (col1_x, col1_y) = rotation.apply_linear(0.0, scale_y);
            // Offset is a point, so it rotates about the focal pivot.
            let (offset_rot_x, offset_rot_y) = rotation.apply(offset_x, offset_y);
            let transform = TileTransform {
                matrix: [col0_x, col0_y, col1_x, col1_y],
                offset: [offset_rot_x, offset_rot_y],
                _pad: [0.0, 0.0],
            };
            (tile.id, transform, visible)
        };
        for stale_tile in stale_tiles {
            if self
                .uploaded_vector_tiles
                .get_ref_touch(&stale_tile.id)
                .is_some()
            {
                draws.push(push_tile(stale_tile, false));
            }
        }
        if let Some(visible_tiles) = visible_tiles {
            for visible_tile in visible_tiles {
                if self
                    .uploaded_vector_tiles
                    .get_ref_touch(&visible_tile.id)
                    .is_some()
                {
                    draws.push(push_tile(visible_tile, true));
                }
            }
        }
        if draws.is_empty() {
            return;
        }

        // Pack the transforms into the persistent uniform buffer, one aligned
        // slot each. Grow (recreate) the buffer + bind group only when the drawn
        // tile count outgrows the current capacity.
        let stride = alignment as usize;
        let mut uniform_bytes = vec![0_u8; stride * draws.len()];
        for (index, (_, transform, _)) in draws.iter().enumerate() {
            let slot = &[*transform];
            uniform_bytes[index * stride..index * stride + TILE_TRANSFORM_SIZE as usize]
                .copy_from_slice(bytes_of(slot));
        }
        if uniform_bytes.len() as u64 > self.vector_transform_buffer_capacity_bytes {
            let capacity = (uniform_bytes.len() as u64).next_power_of_two();
            self.vector_transform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-vector-transform-buffer"),
                size: capacity,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vector_transform_buffer_capacity_bytes = capacity;
            self.vector_transform_bind_group = create_vector_transform_bind_group(
                &self.device,
                &self.vector_transform_layout,
                &self.vector_transform_buffer,
            );
        }
        self.queue
            .write_buffer(&self.vector_transform_buffer, 0, &uniform_bytes);

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("osm-map-renderer-vector-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_pipeline(&self.vector_pipeline);

        let mut drawn = 0_usize;
        for (index, (tile_id, _, visible)) in draws.iter().enumerate() {
            let Some(uploaded) = self.uploaded_vector_tiles.entries.get(tile_id) else {
                continue;
            };
            if uploaded.value.chunks.is_empty() {
                continue;
            }
            let offset = (index * stride) as u32;
            render_pass.set_bind_group(0, &self.vector_transform_bind_group, &[offset]);
            for chunk in &uploaded.value.chunks {
                render_pass.set_vertex_buffer(0, chunk.vertex_buffer.slice(..));
                render_pass
                    .set_index_buffer(chunk.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                render_pass.draw_indexed(0..chunk.index_count, 0, 0..1);
            }
            drawn += 1;
            if *visible {
                stats.drawn_visible_tile_ids.push(*tile_id);
            }
        }
        stats.drawn_tiles = drawn;
    }

    fn ensure_tile_instance_buffer_capacity(&mut self, required_bytes: u64) {
        if required_bytes > self.tile_instance_buffer_capacity_bytes {
            let capacity = required_bytes.next_power_of_two();
            self.tile_instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-tile-instance-buffer"),
                size: capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.tile_instance_buffer_capacity_bytes = capacity;
        }
    }

    fn write_tile_instances(&self, instances: &[TileInstanceRaw]) {
        let instance_bytes = bytes_of(instances);
        self.queue
            .write_buffer(&self.tile_instance_buffer, 0, instance_bytes);
    }

    fn resolve_tile_draw(&mut self, tile_id: TileId) -> Option<TileDraw> {
        if let Some(layer) = self.uploaded_tiles.layer_touch(&tile_id) {
            return Some(TileDraw {
                layer,
                uv_left: 0.0,
                uv_right: 1.0,
                uv_top: 0.0,
                uv_bottom: 1.0,
            });
        }

        let mut ancestor = tile_id;
        let mut scale_divisor = 1_u32;
        let mut child_offset_x = 0_u32;
        let mut child_offset_y = 0_u32;

        while ancestor.z > 0 {
            child_offset_x += (ancestor.x & 1) * scale_divisor;
            child_offset_y += (ancestor.y & 1) * scale_divisor;
            scale_divisor *= 2;
            ancestor = TileId {
                z: ancestor.z - 1,
                x: ancestor.x / 2,
                y: ancestor.y / 2,
            };

            if let Some(layer) = self.uploaded_tiles.layer_touch(&ancestor) {
                let factor = scale_divisor as f32;
                let uv_left = child_offset_x as f32 / factor;
                let uv_right = (child_offset_x + 1) as f32 / factor;
                let uv_top = child_offset_y as f32 / factor;
                let uv_bottom = (child_offset_y + 1) as f32 / factor;
                return Some(TileDraw {
                    layer,
                    uv_left,
                    uv_right,
                    uv_top,
                    uv_bottom,
                });
            }
        }

        None
    }

    fn resolve_child_tile_draws(&mut self, tile_id: TileId) -> Vec<(u8, u8, TileDraw)> {
        let Some(child_zoom) = tile_id.z.checked_add(1) else {
            return Vec::new();
        };
        if child_zoom > TileId::MAX_ZOOM {
            return Vec::new();
        }

        let mut draws = Vec::with_capacity(4);
        for quadrant_y in 0_u8..2 {
            for quadrant_x in 0_u8..2 {
                let Ok(child) = TileId::new(
                    child_zoom,
                    tile_id.x * 2 + u32::from(quadrant_x),
                    tile_id.y * 2 + u32::from(quadrant_y),
                ) else {
                    continue;
                };
                if let Some(layer) = self.uploaded_tiles.layer_touch(&child) {
                    draws.push((
                        quadrant_x,
                        quadrant_y,
                        TileDraw {
                            layer,
                            uv_left: 0.0,
                            uv_right: 1.0,
                            uv_top: 0.0,
                            uv_bottom: 1.0,
                        },
                    ));
                }
            }
        }
        draws
    }
}

/// Aspect-corrected screen-center rotation, precomputed once per frame from
/// `camera.bearing` and the surface dimensions and shared by the raster and
/// vector draw paths so they stay aligned. Applied to an NDC vec2 about the
/// focal point (`pivot`): `R_aspect·(p - pivot) + pivot` where
/// `R_aspect = S⁻¹·R(θ)·S` with `S = diag(halfW_px, halfH_px)` is a true visual
/// rotation once the aspect ratio is undone. The pivot is the visible region's
/// center in NDC — `(0, 0)` (surface center) when there are no content insets,
/// so the historical origin-pivot behavior is preserved. Identity at bearing 0
/// (pivot then irrelevant).
///
/// Marker contract: map rotation lives **only** in this tile-geometry stage and
/// is applied about the focal point. The CPU projection (osm-renderer) stays
/// north-up, so a future marker/overlay layer computes its anchor with the
/// north-up projection, then reuses **this** transform to rotate the anchor
/// **point only** — the marker sprite itself is drawn upright and never inherits
/// the tile rotation.
#[derive(Clone, Copy)]
struct ViewRotation {
    // NDC linear part (row form): x' = a*x + b*y, y' = d*x + e*y.
    a: f32,
    b: f32,
    d: f32,
    e: f32,
    // Rotation pivot in NDC (the focal point). The affine `apply` rotates about
    // it; `apply_linear` ignores it.
    pivot_x: f32,
    pivot_y: f32,
}

impl ViewRotation {
    fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            d: 0.0,
            e: 1.0,
            pivot_x: 0.0,
            pivot_y: 0.0,
        }
    }

    fn new(bearing_rad: f64, width: f32, height: f32, pivot_x: f32, pivot_y: f32) -> Self {
        if bearing_rad == 0.0 {
            return Self::identity();
        }
        let (sin, cos) = bearing_rad.sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        // hh/hw = height/width, hw/hh = width/height (the S⁻¹·R·S aspect terms).
        // The aspect uses the full surface dims; only the pivot shifts with the
        // content insets.
        Self {
            a: cos,
            b: -sin * (height / width),
            d: sin * (width / height),
            e: cos,
            pivot_x,
            pivot_y,
        }
    }

    /// Pure linear part `R_aspect·p` (no pivot translation). Used for the vector
    /// path's matrix columns, where the pivot's translation is folded into the
    /// separate `offset` term instead.
    #[inline]
    fn apply_linear(self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x + self.b * y, self.d * x + self.e * y)
    }

    /// Affine rotation about the pivot: `R_aspect·(p - pivot) + pivot`. Used for
    /// points (raster NDC corners, vector offset). Identity at bearing 0.
    #[inline]
    fn apply(self, x: f32, y: f32) -> (f32, f32) {
        let px = x - self.pivot_x;
        let py = y - self.pivot_y;
        (
            self.a * px + self.b * py + self.pivot_x,
            self.d * px + self.e * py + self.pivot_y,
        )
    }
}

/// Precompute the bearing's `(sin, cos)` for `tile_intersects_viewport`, hoisted
/// out of per-tile loops. `None` at bearing 0 selects the axis-aligned fast path.
fn viewport_rotation_trig(bearing_rad: f64) -> Option<(f32, f32)> {
    if bearing_rad == 0.0 {
        return None;
    }
    let (sin, cos) = bearing_rad.sin_cos();
    Some((sin as f32, cos as f32))
}

/// Tests whether a tile's screen rect overlaps the viewport. `rotation` carries
/// the precomputed `(sin, cos)` of the bearing so callers iterating over many
/// tiles compute the trig once; `None` means bearing 0 and takes the cheap
/// axis-aligned fast path.
fn tile_intersects_viewport(
    tile: &osm_renderer::VisibleTile,
    viewport: RenderViewport,
    rotation: Option<(f32, f32)>,
) -> bool {
    let width = viewport.width_px as f32;
    let height = viewport.height_px as f32;
    let Some((sin, cos)) = rotation else {
        return tile.screen_x_px + tile.size_px > 0.0
            && tile.screen_x_px < width
            && tile.screen_y_px + tile.size_px > 0.0
            && tile.screen_y_px < height;
    };

    // Rotate the tile's screen-rect corners about the focal point, then test the
    // rotated AABB against the viewport, so tiles that swing into view under
    // rotation are not culled. In pixel space the aspect-corrected GPU rotation
    // is a pure rotation about the focal point (the S⁻¹·R·S aspect scaling
    // cancels when mapping pixel -> NDC -> pixel), so we rotate raw pixel offsets
    // here. The focal point is the surface center at zero insets.
    let (focal_x, focal_y) = viewport.focal_px();
    let center_x = focal_x as f32;
    let center_y = focal_y as f32;
    let corners = [
        (tile.screen_x_px, tile.screen_y_px),
        (tile.screen_x_px + tile.size_px, tile.screen_y_px),
        (
            tile.screen_x_px + tile.size_px,
            tile.screen_y_px + tile.size_px,
        ),
        (tile.screen_x_px, tile.screen_y_px + tile.size_px),
    ];
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (px, py) in corners {
        let dx = px - center_x;
        let dy = py - center_y;
        let rotated_x = cos * dx + sin * dy + center_x;
        let rotated_y = -sin * dx + cos * dy + center_y;
        min_x = min_x.min(rotated_x);
        max_x = max_x.max(rotated_x);
        min_y = min_y.min(rotated_y);
        max_y = max_y.max(rotated_y);
    }
    max_x > 0.0 && min_x < width && max_y > 0.0 && min_y < height
}

/// Builds one raster-tile instance from a screen-space quad, baking the per-frame
/// map rotation into the NDC basis. The unit quad `(u, v)` maps to NDC as
/// `origin + u*edge_u + v*edge_v`, which is identical to rotating the four
/// axis-aligned NDC corners (the previous `tile_vertices` path): `origin` is the
/// bottom-left corner via the affine `apply` (rotation about the focal pivot), and
/// `edge_u`/`edge_v` are the rect's width/height vectors through the linear part
/// only (`apply_linear`), so the translation is carried once by `origin`. Identity
/// at bearing 0. `uv_rect` packs (uv offset.xy, uv scale.zw) for ancestor sub-UV.
fn tile_instance(
    quad: TileQuad,
    config: &wgpu::SurfaceConfiguration,
    rotation: ViewRotation,
    layer: u32,
) -> TileInstanceRaw {
    let width = config.width as f32;
    let height = config.height as f32;
    let left = quad.screen_x_px / width * 2.0 - 1.0;
    let right = (quad.screen_x_px + quad.size_px) / width * 2.0 - 1.0;
    let top = 1.0 - quad.screen_y_px / height * 2.0;
    let bottom = 1.0 - (quad.screen_y_px + quad.size_px) / height * 2.0;

    let origin = rotation.apply(left, bottom);
    let edge_u = rotation.apply_linear(right - left, 0.0);
    let edge_v = rotation.apply_linear(0.0, top - bottom);

    TileInstanceRaw {
        origin: [origin.0, origin.1],
        edge_u: [edge_u.0, edge_u.1],
        edge_v: [edge_v.0, edge_v.1],
        uv_rect: [
            quad.uv_left,
            quad.uv_bottom,
            quad.uv_right - quad.uv_left,
            quad.uv_top - quad.uv_bottom,
        ],
        layer,
    }
}

fn bytes_of<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[cfg(test)]
mod tests {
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
}

// JNI entry points are Android-only FFI; excluded from the desktop GPU core.
#[cfg(target_os = "android")]
mod jni_bridge;
