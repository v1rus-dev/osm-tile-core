---
name: engine-threading-model
description: osm-tile-engine handle/worker split — AndroidMapRenderer facade, fire-and-forget command channel, worker owns all RenderState + marker slot/grouping state; Arc<Mutex> is the only worker→caller publish path.
metadata:
  type: project
---

The single engine handle is `AndroidMapRenderer` (in `crates/osm-tile-engine/src/android_renderer.rs`), used by BOTH the desktop example and the Android JNI bridge — not Android-only despite the name.

**Threading:** the handle holds `commands: Sender<RenderCommand>` (mpsc, fire-and-forget — no request/response, no return value) and a `worker: JoinHandle`. All authoritative state lives on the worker: `RenderState` (camera/viewport/layers/markers), plus the marker-render worker fields — `slot_map`, `rep_slot_map`, `prev_grouping`, `marker_origin_z0`, `last_cluster_zoom`, `buffer_is_clustered`, `cluster_anim_config`, `active_tweens`.

**Only worker→caller publish channel today:** `stats: Arc<Mutex<TelemetrySnapshot>>` (+ `latency_ms: Arc<AtomicU64>`). Any new data that must reach the UI/JNI thread (e.g. a hit-test snapshot) follows this `Arc<Mutex<T>>` pattern — there is no oneshot/callback plumbing.

**Marker rebuild cadence (AC-25):** `build_marker_instances` runs on the worker ONLY when `markers_dirty` (marker/layer change or store `generation()` delta) or a snapped-zoom crossing / origin rebase — NOT per frame. Between rebuilds the camera pans/zooms continuously; positions are handled by the floating-origin + continuous-zoom shader uniform, not a rebuild. `commit_full_rebuild(instances, slots, groupings, origin, snapped, clustered)` is the single commit hook (instant-swap + break-apart share it; a MERGE animation DEFERS the commit until settle, so the live buffer stays de-clustered during the defer).

**Why:** determines where any interaction/snapshot feature must publish state and on which thread it can run.
**How to apply:** UI-thread features that need worker-derived data publish an OWNED snapshot via `Arc<Mutex>` and run on the caller thread; don't assume you can borrow worker state or get a synchronous command reply. Hook snapshot publication to `commit_full_rebuild` so it tracks the live buffer through both animation directions. See [[hit-test-seam]].
