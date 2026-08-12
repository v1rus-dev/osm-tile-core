use std::time::Duration;

const MB: usize = 1024 * 1024;
const DEFAULT_RAM_TILE_CACHE_LIMIT_BYTES: usize = 96 * MB;
const DEFAULT_GPU_TILE_CACHE_LIMIT_BYTES: usize = 128 * MB;
const DEFAULT_MAX_ZOOM_DISTANCE_TO_KEEP: u8 = 2;
pub(crate) const TARGET_FRAME_INTERVAL: Duration = Duration::from_millis(16);
pub(crate) const CAMERA_IDLE_PREFETCH_DELAY: Duration = Duration::from_millis(250);
pub(crate) const TELEMETRY_LOG_INTERVAL: Duration = Duration::from_secs(1);
// Safety cap for the worker's per-frame command drain — invariant spelled out at
// the `.take(MAX_COMMANDS_PER_FRAME)` in `RendererWorker::run`.
pub(crate) const MAX_COMMANDS_PER_FRAME: usize = 128;
// 4/frame during motion matches the rate the urgent path (URGENT_UPLOADS_PER_FRAME)
// already sustains for priority <= Fallback tiles, so the pipeline is known to
// handle it: at avg_upload ~0.9ms that is ~3.6ms/frame (~22% of the 16ms budget).
// Raised from 1 to cut the tile-arrival tail after motion.
pub(crate) const MOVING_UPLOADS_PER_FRAME: usize = 4;
pub(crate) const IDLE_UPLOADS_PER_FRAME: usize = 2;
// Floor for the per-frame upload ceiling, so the tiers that actually cover the
// screen (Visible + Fallback) drain at the same 4/frame at rest as in motion —
// the moment right after a fling stops is exactly when the Visible backlog has
// to be flushed. It is a floor on the TOTAL frame cost, not an extra lane.
pub(crate) const URGENT_UPLOADS_PER_FRAME: usize = 4;
// Fetch slots reserved for Fallback parents while the camera moves. Without a
// reserve the Visible treadmill eats 100% of the prefetch-budget slots and
// parents are never requested at all (1-7 Fallback requests per 20s fling vs
// 43-45k slot skips) — see swarm-report/upload-freeze-fling-debug.md. Parents
// are cheap: one z-2 tile covers 16 visible tiles.
// A stop-gap quota on top of the strict priority sort, not the end state: the
// designed fix is a fair-share pop across TileRequestLane tiers (follow-up).
pub(crate) const FALLBACK_SLOT_RESERVE: usize = 3;
// Per-frame GPU-upload lane for Fallback parents so the Visible stream can't
// starve parents out of the atlas during a fling. Carved OUT of the frame
// ceiling (see `total_cap` in `ensure_planned_tiles`), not added to it: a frame
// still costs at most 4 uploads (~1 MB), of which parents may take 2 — and only
// while parents are actually waiting.
pub(crate) const FALLBACK_UPLOADS_PER_FRAME: usize = 2;
pub(crate) const RECENT_TILE_HISTORY_LIMIT: usize = 32;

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
pub(crate) fn split_budget(total: usize, reserve_cap: usize, demand: usize) -> (usize, usize) {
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
pub(crate) fn upload_lanes(upload_budget: usize, fallback_demand: bool) -> (usize, usize) {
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
pub(crate) struct TileCacheLimits {
    pub(crate) ram_bytes: usize,
    pub(crate) gpu_bytes: usize,
    pub(crate) max_zoom_distance_to_keep: u8,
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

// Representative size of a decoded-RGBA 256px raster tile (256*256*4 bytes).
// Used as the per-tile estimate for RAM-cache capacity before the cache is warm.
pub(crate) const RASTER_TILE_APPROX_BYTES: usize = 256 * 256 * 4;

// Edge length (px) of one raster tile and hence one texture-array layer. Every
// layer is exactly this square; the whole engine's tile geometry is built on
// `osm_core::TILE_SIZE_PX` (256), so a tile that decodes to another size cannot be
// placed correctly and is rejected at upload (see `upload_tile`).
pub(crate) const TILE_ARRAY_TILE_SIZE_PX: u32 = 256;

// Target texture-array layer count (== the number of raster tiles the GPU cache
// can hold), clamped at init to the adapter's `max_texture_array_layers`. 512
// restores the pre-instancing ~512-tile ceiling: it comfortably exceeds the
// largest realistic working set (~144 visible on a 4K/ultrawide viewport +
// ancestor + child + stale tiles) so the single instanced array never forces the
// eviction path in the common case. VRAM cost: this is the array's HARD ceiling
// — 512 × 256×256×4 = 128 MiB allocated upfront — which matches the pre-instancing
// 128 MiB GPU cache byte budget (`DEFAULT_GPU_TILE_CACHE_LIMIT_BYTES`).
pub(crate) const TILE_ARRAY_LAYER_CAP: u32 = 512;

// Safe minimum layer count for the raster tile array: the working set (visible +
// ancestors + children + stale) must fit below this without forcing eviction.
// Set well above the ~144-tile large-viewport working set. GLES3 guarantees ≥256
// array layers, so a conformant adapter always clears this; if one reports fewer,
// the array capacity is clamped to what the adapter grants and a warning is logged
// (the array may then churn near capacity via `allocate`'s forced eviction).
pub(crate) const TILE_ARRAY_MIN_LAYERS: u32 = 192;

// Minimum plan cap: guarantees room for visible tiles + parent fallbacks even if
// the estimated cache capacity is tiny (e.g. a very small cache or cold start).
pub(crate) const PLAN_TILE_FLOOR: usize = 64;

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
pub(crate) const MARKER_ORIGIN_REBASE_PX: f64 = 2_097_152.0; // 2^21
