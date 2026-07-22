---
type: plan
slug: marker-phase2-clustering
date: 2026-07-21
status: approved
spec: docs/specs/2026-07-20-marker-system.md
risk_areas: [perf-critical]
review_verdict: pass
review_blockers: []
---

# Plan: Marker System Phase 2 — Core Clustering

## Context & Decision

The marker system (spec `docs/specs/2026-07-20-marker-system.md`) reached Phase 0 (GPU instanced
marker pass, committed) — Phase 1 (glyphon text / icon atlas) and Phase 4 (animation) are **not**
built. The user has decided to build **Phase 2 core clustering** now, scope-locked to "Ядро
кластеризации": a radial distance-based clustering engine wired into the existing per-layer marker
system, with per-marker runtime opt-out, GPU collapse to an SDF circle (colour + size-by-count), a
zoom-stable recompute that preserves AC-25, and cluster hit-testing — **without any new
dependency**. Count-text rendering (needs Phase 1 glyphon), custom cluster images (needs Phase 1
atlas), and gather/scatter animation (needs Phase 4) are explicitly deferred; the public API is
shaped so they add later without a breaking change.

This plan implements Phase 2 ACs **AC-14, AC-15, AC-18** in full, and **AC-16 / AC-17 partially**:

- **AC-16 partial** — a cluster renders as a single marker with a `ClusterStyle` backing + size
  bucket + colour; the **count label** is deferred to Phase 1 (glyphon).
- **AC-17 partial** — the *pinned-excluded-from-clustering* clause is delivered; the
  *pinned-remains-visible-across-all-zoom-levels* clause (b) is **deferred** (it couples with AC-21
  selection semantics and the shader zoom gate — Phase 3). This is stated honestly, not ticked done.

Cluster hit-testing groundwork lands ahead of Phase 3 (footprint + target only; the `MarkerEvent`
queue and worker cluster-candidate wiring stay Phase 3). It is the HOW; the WHAT is the spec.

## Technical Approach

### 1. A pure, grouping-only clustering module (`osm-renderer/src/clustering.rs`)

Validated by architecture review: the two existing marker paths (GPU `RenderState`/`MarkerStore` and
mobile `MapState`) diverge in **storage**, **projection space** (GPU projects to z0 world-px; mobile
projects at the snapped zoom), and **result shape** (`Vec<MarkerInstance>` vs UniFFI
`Vec<MarkerRenderItem>` with lat/lon centroid). The algorithm itself is identical. So the shared
module does **grouping only** — it never touches `MarkerStore`/`MapState`, never computes a centroid,
never knows about style. Each caller projects, computes its own centroid, and maps groups to its own
output. This removes the divergence risk (one algorithm) while keeping the frozen mobile UniFFI
contract intact.

```rust
// crates/osm-renderer/src/clustering.rs  (pure, no wgpu)
pub struct ClusterPoint {
    pub id: MarkerId,
    /// World pixels at the SNAPPED integer zoom (screen-scale). Caller projects.
    pub world_px: (f64, f64),
    /// false → never absorbed into a cluster (caller sets = clusterable && !pinned && !selected).
    pub clusterable: bool,
}
pub struct ClusterParams {
    pub radius_px: f64,
    pub min_points: usize,
    pub algorithm: ClusterAlgorithm,
}
/// A group of ≥1 members. len == 1 ⇒ render the member as an individual marker.
pub struct ClusterGroup { pub member_ids: Vec<MarkerId> }

pub fn cluster(points: &[ClusterPoint], params: &ClusterParams) -> Vec<ClusterGroup>;
```

- **`Radial` (new default)** — greedy distance-based clustering (Google/Leaflet standard): iterate
  unassigned clusterable points; for each seed, absorb every unassigned clusterable point within
  `radius_px`. Neighbour lookup uses a **world-pixel spatial-hash grid** with cell size = `radius_px`
  (à la Leaflet `DistanceGrid`): only the seed's cell + its 8 neighbours are scanned. Cited standard:
  supercluster maps the pixel radius into normalised space per zoom (`r = radius / (extent · 2^zoom)`)
  — here the caller has already projected to **world-px at the snapped zoom**, so the module compares
  raw pixel distances against `radius_px` directly and the pixel radius stays visually constant
  because the projection is redone per snapped zoom.
- **Dense-hotspot robustness (perf-critical).** The 3×3-neighbourhood scan is only amortised O(n)
  under locally-bounded density; a packed hotspot (many points in one cell that are *not* mutually
  within radius) degrades toward O(n · bucket_size). To bound worst-case cost the algorithm SHALL
  cap per-seed neighbour work: track already-assigned points and skip them (an assigned point is
  never re-scanned as a candidate), and when a single cell's live-point count exceeds a threshold
  `DENSE_CELL_CAP` (e.g. 256, const, documented), that cell falls back to **grid-bucket** assignment
  (one group per cell) instead of pairwise radius tests. This guarantees a hard O(n) ceiling on
  adversarial/dense input at the cost of slightly coarser grouping in extreme hotspots — the exact
  scenario clustering exists to compress, so coarser is acceptable. The fallback threshold is
  benchmarked under genuine pairwise pressure by T-9's **adversarial-dense** fixture (points spaced
  just under `radius_px` within a cell, exceeding `DENSE_CELL_CAP`) — not by Phase-0's
  everyone-merges-in-one-pass `Distribution::Dense`, which never drives the cap. Not assumed.
- **`Grid`** — the existing world-pixel bucket algorithm (`world_px / radius_px → cell`), preserved
  as a selectable option; produces the same result the current `map_state.rs` grid produces.
- **`min_points`** applied inside: any group with `< min_points` members is emitted as individual
  len-1 groups (so `min_points = 2` reproduces the current "singleton → marker" behaviour bit-for-bit).
- **Non-clusterable points** (`clusterable == false`) are always emitted as their own len-1 groups.
- **Determinism** (required by AC-25 + hit-test stability): output groups are sorted by the minimum
  `MarkerId` in each group, and members within a group are sorted by `MarkerId` — matching the
  current `map_state.rs` ordering.

### 2. Config & model changes (pure, `osm-renderer`)

- **`ClusterOptions`** += `algorithm: ClusterAlgorithm` (default `Radial`). It currently has no
  algorithm field, so `ClusterParams.algorithm` has nowhere to come from without this. `validate()`
  unchanged (algorithm is a closed enum).
- **`ClusterAlgorithm`** += `Radial` variant, made `#[default]` (was `Grid`). Enum is
  `#[non_exhaustive]`, so this is non-breaking. Deviation from the spec's "keep Grid default" is
  deliberate and user-requested: grid clustering produces jumpy/flashing cluster centres as cells
  shift (Google's own docs flag this); radial is the GoogleMaps-like result the user asked for. Grid
  stays available.
- **`MarkerOptions`** += `clusterable: bool` (default `true`). **Distinct from `pinned`**: `pinned`
  also forces draw-on-top (AC-17 clause a) — and, when clause (b) later lands, always-visible;
  `clusterable = false` only removes the marker from clustering input while it keeps normal
  visibility/stacking. This is the user's explicit per-marker runtime opt-out. (Architecture review
  defaulted to reusing `!pinned`; overridden here because the user explicitly requires a dedicated,
  runtime-toggleable flag.)
- **`MarkerStore`** += a runtime setter to flip `clusterable` on an existing marker
  (`set_clusterable(id, bool) -> bool`), bumping `generation` on change (bypass-proof `markers_dirty`,
  matching existing mutators).
- **`MarkerLayer`** += `cluster_style: ClusterStyle` (default). The existing
  `cluster: Option<ClusterOptions>` stays the enable/disable gate; `cluster_style` supplies the
  appearance and is consumed only when `cluster.is_some()`. `ClusterStyle.count_text` remains present
  but **non-rendering** this phase (consumed by the Phase 1 text pass — documented, not dead: it is a
  spec'd Phase-1 field).

### 3. GPU collapse (`osm-tile-engine/src/marker_render/pipeline.rs`, `build_marker_instances`)

Clustering is integrated **inside** the existing first-match-wins layer walk, **before** ordering,
per layer (fn signature unchanged — it already reads `state.camera().lower_tile_zoom()`).

**Emit-path restructure (resolves the store-keyed-emit trap).** Today the fn sorts id-only
`StackingEntry`s then rebuilds each instance via `store.get(entry.id)` → `marker_to_instance`
(pipeline.rs:357-367). A cluster representative is **not** a store `Marker`, so a synthetic
`StackingEntry` with a sentinel id would hit `store.get → None` and be silently dropped. The fn is
therefore restructured to carry the built instance alongside its stacking key:

1. Build a `Vec<(StackingEntry, MarkerInstance)>` for BOTH real markers and cluster representatives
   (no post-sort `store.get`): a real marker builds its `StackingEntry` (as today) + its
   `marker_to_instance`; a cluster rep builds a `StackingEntry` from the **centroid latitude** (+ a
   local synthetic id used only for the tiebreak, never for a store lookup) + a prebuilt
   `MarkerInstance` from `cluster_style`.
2. Sort the pairs by the stacking key, then emit the instances in order (AC-29 preserved).
   `stacking_cmp` is currently **private** to `marker_store`; expose a public `stacking_key(&StackingEntry) -> impl Ord` (or `pub fn stacking_cmp`) so the pipeline sorts `(StackingEntry, MarkerInstance)` pairs directly — round-tripping through `stacking_order` would reintroduce the id→instance lookup this restructure removes.

Per-layer clustering that feeds step 1:

1. For each `MarkerLayer` with `cluster: Some(opts)` **and** `snapped_zoom <= opts.max_zoom`: collect
   the markers that layer claims, build `ClusterPoint`s by projecting each marker to **world-px at
   the snapped zoom** (`project_to_world_pixels(point, 0) · 2^snapped_zoom` — reuse the z0 projection
   the instance path already uses, scaled by the integer factor), with
   `clusterable = marker.options.clusterable && !marker.options.pinned && !store.is_selected(id)`.
   (Layers with `snapped_zoom > opts.max_zoom` skip clustering — every claimed marker renders
   individually.)
2. `clustering::cluster(points, &ClusterParams{ radius_px, min_points, algorithm })`.
3. For each group: `len == 1` → the member is a normal marker instance (unchanged path).
   `len >= 2` → **one cluster-representative** `MarkerInstance`: an SDF default-point from
   `cluster_style.point` (colour from `point.color`), size chosen from `cluster_style.size_buckets`
   by member count (largest bucket whose `min_count <= count`; falls back to `point.size_px` if no
   bucket matches), positioned at the **centroid** (mean of member world-px, converted back to a z0
   `rel_offset` for the floating-origin instance).

**Cluster-representative synthetic instance & stacking fields (explicit — red-team crux).** The rep
is built by hand (no source `Marker`), so every field is pinned here so it is not guessed:
- `MarkerInstance.min_zoom = 0.0`, `max_zoom = TileId::MAX_ZOOM as f32` — the rep is
  **unconditionally shader-visible**; the CPU-side `snapped_zoom <= opts.max_zoom` + layer-range gate
  already decides whether the cluster exists at this zoom. Copying an arbitrary member's zoom range
  could make the shader hide a cluster the CPU said should render.
- `anchor_norm = [0.5, 0.5]`, `pixel_offset = [0.0, 0.0]`, `screen_rotation = 0.0` — `ClusterStyle`
  has no `Anchor`, so a cluster is centre-anchored, unoffset, unrotated (defaults, stated).
- `shape`/`color`/`stroke_*` from `cluster_style.point`; `size_px` from the size bucket; `alpha` from
  the layer opacity (as real markers).
- Synthetic **`StackingEntry`**: `on_top = false` (a cluster only ever absorbs non-pinned /
  non-selected markers); `id = min(member_ids)` (the group's canonical key from T-1 — deterministic,
  never used for a store lookup); `lat = mean(member `Marker.lat`)` computed **independently** from the
  world-px centroid used for the position. Do **not** reuse the world-px-Y mean as `lat`: `stacking_cmp`
  relies on real geographic latitude (higher lat → smaller screen-Y), and plugging raw world-Y into it
  **inverts** north/south ordering relative to real markers on the same layer. There is no inverse
  projection in the codebase, so averaging `Marker.lat` (as the mobile path does) is the only correct
  source.

Layers with `cluster: None`, and markers excluded from clustering, follow the current per-marker path
untouched. Single `draw_indexed` is preserved (cluster reps are just more instances). No count text
(Phase 1).

### 4. AC-25-safe recompute on snapped-zoom change (`android_renderer.rs`)

Validated by architecture review — no separate memoized cache is needed; the instance buffer already
IS the cluster cache and the dirty-gate triad already IS its key
(`last_marker_generation` for set/selection/style/layer changes, a new `last_cluster_zoom` for zoom,
and `apply_set_marker_layer` already calls `mark_markers_dirty` on config change). Modelled on the
existing floating-origin rebase block inside `prepare_marker_instances` (which already arms
`markers_dirty` from camera state each frame but only rebuilds when dirty):

- New worker field `last_cluster_zoom: Option<u32>` (beside `marker_origin_z0`).
- New helper **`clustering_active_at(snapped_zoom)`** → true iff some `MapLayer::Marker` has
  `cluster: Some(opts)` **and is actually contributing at this zoom** — full parity with
  `build_marker_instances`' own gating: `snapped_zoom <= opts.max_zoom` **and** `common.visible`
  **and** `layer.min_zoom <= snapped_zoom <= layer.max_zoom`. Per performance review, a bare
  `cluster.is_some()` check (or a `max_zoom`-only check) would arm a wasted rebuild on every zoom
  crossing where output is byte-identical (layer hidden, or snapped above the layer's own zoom range /
  the cluster `max_zoom`). It deliberately does **not** evaluate `layer.filter.matches(kind, zoom)`
  (whether a filter excludes *every* marker is a harder, per-marker problem) — so a crossing above a
  fully-filtered-out layer can still arm one wasted rebuild; accepted as a rare, low-cost case, not
  "full" per-marker parity.
- In `prepare_marker_instances`, before `take_markers_dirty()`:
  ```rust
  let snapped = self.state.camera().lower_tile_zoom();
  if self.clustering_active_at(snapped) && self.last_cluster_zoom != Some(snapped) {
      self.markers_dirty = true;
  }
  ```
- In the rebuild block (where `marker_origin_z0` is set), record
  `self.last_cluster_zoom = Some(snapped)`, so any rebuild (including a marker-set change) re-anchors
  the zoom and the next frame does not double-rebuild.

The comparison lives in `prepare_marker_instances` (which sees the already-coalesced camera, so a
fast multi-level zoom between frames yields exactly one rebuild to the final snapped zoom), **not** in
`SetCamera`. Per-frame cost is a `lower_tile_zoom()` (integer floor) + a short layer scan — negligible
vs the existing per-frame rebase distance check. AC-25 stays intact: pan at fixed snapped zoom →
snapped unchanged → 0 rebuilds; sub-integer zoom → `lower_tile_zoom()` unchanged → 0 rebuilds; snapped
crossing with no clustering active at either zoom → helper false → 0 rebuilds; snapped crossing with
clustering active → exactly 1 rebuild.

### 5. Cluster hit-testing (`osm-renderer/src/hit_test.rs`)

Extend the pure screen-space hit-test so clusters are hit-testable — **both** the input and output
contracts change (architecture review: the current input only carries `&Marker`):

- **Input:** `HitCandidate` becomes an enum (or gains a cluster variant) carrying either a
  `&Marker` (as today) or a cluster descriptor `{ centroid: GeoPoint, size_px: f64, member_ids:
  Vec<MarkerId>, z_index, on_top }`. Making it an enum with a `Vec`-carrying variant **drops `Copy`**
  from `HitCandidate` (keeps `Clone`) — symmetric with the `HitTarget` break below, disclosed here.
  A new `MarkerFootprint` constructor `for_cluster(centroid, size_px, camera, viewport)` builds the
  footprint from the centroid screen position (via the canonical `project_geo_to_screen`) + resolved
  cluster size (mirrors `for_marker`). The **source** of cluster candidates is the caller: on the
  native path the worker would recompute/cache clusters and feed cluster candidates — that worker
  wiring is **Phase 3**; this task delivers the pure function + its input/footprint types and
  unit-tests them directly.
- **Output:** `HitTarget` becomes an enum — `HitTarget::Marker(MarkerId)` |
  `HitTarget::Cluster { members: Vec<MarkerId> }`. It carries **no cluster id** this phase: the pure
  `hit_test` has the camera but not the cell/radius, so it cannot form the `cluster:{zoom}:{cell}` id
  and the input descriptor does not carry one — Phase 3 re-associates members→id at the call site (or
  the input descriptor gains an `id` then). This **drops `Copy` and `Eq`** from `HitTarget` (a member
  `Vec` is neither) — an accepted, disclosed Phase-0 API adjustment; `PartialEq` + `Clone` are kept.
  Chosen now (not left as an open question) so the shape is stable for Phase 3.
- The scan still walks the AC-29 order in reverse so the top-most footprint (marker or cluster) wins.
- **Same post-sort trap as the GPU path (red-team crux).** `hit_test` today keys
  `footprints: HashMap<MarkerId, MarkerFootprint>` and re-looks-up by `entry.id` after
  `stacking_order` reorders — and `MarkerFootprint.id` is a mandatory `MarkerId`. A cluster has no
  `MarkerId`, so this correlation must be restructured exactly like `build_marker_instances`: pair
  each `StackingEntry` with its resolved footprint in a `Vec<(StackingEntry, MarkerFootprint)>`, sort
  the pairs by the public `stacking_key`, and reverse-scan the pairs directly — **no** post-sort
  `HashMap<MarkerId, _>` lookup. `MarkerFootprint` gains a way to carry its target (the `HitTarget`
  it resolves to) so the scan returns marker-or-cluster without an id round-trip.

Event delivery (`MarkerEvent` / `take_marker_events()`) stays Phase 3.

### 6. Mobile parity (`osm-renderer/src/map_state.rs`)

`MapState::cluster_markers` is refactored to build `ClusterPoint`s (project each visible marker to
world-px at the target zoom, `clusterable = marker.options.clusterable && !pinned` — honouring the
FFI opt-out field, not just `!pinned`; selection is legitimately native-only, so it is absent here) →
`clustering::cluster(...)` **with `ClusterAlgorithm::Grid`** → map groups back to `MarkerRenderItem`,
keeping the **existing lat/lon centroid averaging** and the frozen
`clustered_markers`/`clustered_all`/`*_with_radius` signatures. The mobile path stays on **Grid**: the
`Radial` default is a GPU/new-caller concern, and Grid both preserves the frozen output and keeps the
single-cell `MarkerCluster.id` re-derivation valid (under Radial, members can straddle cells). This
eliminates the second divergent copy. Three things the refactor must handle explicitly (architecture
review):

- **`MarkerCluster.id` format is preserved** — the frozen contract emits
  `"cluster:{zoom}:{cell_x}:{cell_y}"`. The grouping-only module returns only `member_ids`, so T-5
  re-derives the cell from a member's projection (`world_px / radius_px` floor of the min-id member)
  to reconstruct the id. A new test pins the id string (no baseline test currently asserts it).
- **Excluding pinned (and `clusterable=false`) markers is an intentional, disclosed behaviour
  change** — today the mobile grid clusters *all* visible markers, pinned included; aligning it to
  exclude pinned + opted-out markers matches AC-17 + the opt-out contract. This is **not** hidden
  behind unchanged tests: a new mobile test exercises a pinned marker's exclusion. (Selected-marker
  exclusion is native-only; `MapState` has no selection concept.)

The existing `MapState` tests remain the behavioral baseline and must stay green 1:1 for the
non-pinned grouping/centroid output.

### 7. Performance contingency (decided now, not discovered later)

Recompute runs synchronously on the render **worker** thread inside `prepare_marker_instances` (not
the UI thread — no ANR risk), but a budget miss would stutter that thread's frame cadence. The
primary bet is that in-house Grid/Radial at O(n) clears the AC-18 ≤4 ms/10k bar (Phase 0 measured the
bare marker pass with huge headroom). **Contingency, pre-decided:** if the T-9 bench misses ≤4 ms/10k
p95 or the ≤16 ms frame budget on the reference machine, the fallback is **off-render-thread
recompute with a double-buffered result**: clustering runs on a helper thread keyed by
`(generation, snapped_zoom)`; the render loop keeps drawing the last-good instance buffer until the
new result is ready, then swaps it in and re-arms `markers_dirty` once. A new dirty trigger arriving
mid-compute **supersedes** the in-flight job (coalesce to latest input+zoom), never queues. This
interacts cleanly with the `last_cluster_zoom`/`generation` gate (the swap sets both to the values the
job was keyed on). This contingency is scoped but **not built** unless the bench forces it — decided
here so it is not a rework surprise after T-6/T-7 land.

## Affected Modules & Files

| Path | Change | Note |
|---|---|---|
| `crates/osm-renderer/src/clustering.rs` | New | Pure grouping-only module: `ClusterPoint`, `ClusterParams`, `ClusterGroup`, `cluster()`; `Radial` (spatial-hash greedy + dense-cell cap) + `Grid`. No wgpu, no centroid, no style. |
| `crates/osm-renderer/src/marker_style.rs` | Modified | `ClusterOptions` += `algorithm: ClusterAlgorithm` (default `Radial`); `ClusterAlgorithm` += `Radial` (`#[default]`, was `Grid`). |
| `crates/osm-renderer/src/marker.rs` | Modified | `MarkerOptions` += `clusterable: bool` (default true) + Default; always-valid. |
| `crates/osm-renderer/src/marker_store.rs` | Modified | `set_clusterable(id, bool) -> bool`, bump generation on change; expose a public `stacking_key`/`stacking_cmp` so the GPU pipeline can sort `(StackingEntry, MarkerInstance)` pairs directly. |
| `crates/osm-renderer/src/layer.rs` | Modified | `MarkerLayer` += `cluster_style: ClusterStyle` (default), consumed only when `cluster.is_some()`; derives (`Clone + PartialEq`) preserved. |
| `crates/osm-renderer/src/map_state.rs` | Modified | Refactor `cluster_markers` → call `clustering::cluster`; keep lat/lon centroid + frozen signatures + `cluster:{zoom}:{x}:{y}` id + green baseline; `clusterable=!pinned` disclosed + tested. |
| `crates/osm-renderer/src/hit_test.rs` | Modified | Cluster-aware `HitCandidate` (input enum, drops `Copy`) + `HitTarget` enum (output `Marker(id)`/`Cluster{members}`, no id this phase, drops `Copy`/`Eq`) + `MarkerFootprint::for_cluster`; AC-29 reverse scan preserved. |
| `crates/osm-renderer/src/lib.rs` | Modified | Re-export `clustering::{ClusterPoint, ClusterParams, ClusterGroup, cluster}`; export the new hit-test types. |
| `crates/osm-tile-engine/src/marker_render/pipeline.rs` | Modified | Per-layer clustering before ordering; emit-path restructured to `Vec<(StackingEntry, MarkerInstance)>` (no post-sort `store.get`); cluster-rep instance from `ClusterStyle` at centroid; single `draw_indexed`, signature unchanged. |
| `crates/osm-tile-engine/src/android_renderer.rs` | Modified | Worker `last_cluster_zoom: Option<u32>` + zoom-aware `clustering_active_at()` + snapped-zoom arm in `prepare_marker_instances` + record in rebuild block. |
| `crates/osm-tile-engine/benches/marker_pass.rs` + `crates/osm-tile-engine/src/marker_render/bench.rs` | Modified | New CPU-recompute bench (Radial, uniform + **Dense** dist, 1k/10k, manual p95 wall-clock) + a forced-dirty frame mode timing recompute+GPU together. |
| `crates/osm-tile-engine/examples/desktop.rs` | Modified (T-9) | HUD toggle: per-layer clustering on/off + radius, to drive the AC-14/AC-16 visual check. |
| `docs/plans/marker-phase2-clustering/{plan,tasks,progress}.md` | New | This plan. |
| `docs/specs/2026-07-20-marker-system.md` | Modified (receipts only) | Tick AC-14/15/18 delivered; AC-16 + AC-17 partial with deferred clauses named; Radial-default deviation noted. |

## Decisions Made

| Decision | Rationale | Alternatives rejected |
|---|---|---|
| Grouping-only shared module (`clustering.rs`), callers own projection/centroid/style | One algorithm, zero divergence, mobile UniFFI contract untouched (keeps lat/lon centroid + id) | All-in-one clusterer returning centroids — forces one projection/centroid model on both paths, risks breaking the frozen mobile contract |
| `Radial` greedy + spatial-hash + dense-cell cap as new default; keep `Grid` | User asked for GoogleMaps-like radial; grid clusters visibly jump on zoom; `#[non_exhaustive]` makes the added variant non-breaking; the cap gives a hard O(n) ceiling on hotspots | Grid-only (spec's original default) — rejected per user; uncapped radial — O(n²) on dense hotspots (perf review); supercluster crate — new dependency + identity ambiguity, build-once/query-many fits per-zoom recompute poorly |
| Dedicated `clusterable: bool` on `MarkerOptions`, distinct from `pinned` | User explicitly wants a runtime per-marker opt-out separate from pin semantics | Reuse `!pinned` (architecture review's default) — conflates "don't cluster me" with pin behaviour |
| Emit-path restructured to `(StackingEntry, MarkerInstance)` pairs | A cluster rep is not a store `Marker`; the old post-sort `store.get(id)` would drop it. Building the instance alongside the key avoids sentinel-id/store-collision hazards | Side map `sentinel_id → MarkerInstance` consulted before `store.get` — works but risks sentinel/real-id collision and keeps the fragile store-keyed loop |
| No separate memoized cluster cache; reuse instance buffer + dirty-gate triad | The instance buffer already is the cache; `last_marker_generation` + new `last_cluster_zoom` + existing layer-change arm already form the key | `HashMap` keyed by `(generation, snapped_zoom, config_hash)` — over-engineering on a working gate |
| Zoom-**aware** `clustering_active_at(snapped)` gate in `prepare_marker_instances` | Sees the coalesced camera (≤1 rebuild on fast zoom); mirrors the rebase block; avoids wasted rebuilds above a layer's `max_zoom` (perf review) | Bare `cluster.is_some()` gate — rebuilds on every crossing above `max_zoom` for identical output; compare in `SetCamera` — no coalescing, duplicated state |
| `HitTarget` becomes an enum now (drops `Copy`/`Eq`) | Cluster members need a `Vec`; picking the shape now keeps Phase 3 stable and surfaces the derive break immediately | Deferring the shape to an open question — hides an immediate Phase-0 derive/signature break |
| `clusterable=!pinned` on the mobile path, disclosed + tested | Aligns mobile with AC-17 pinned-exemption; consistent one-algorithm behaviour | Keep mobile clustering pinned markers to be literally 1:1 — perpetuates a pre-AC-17 quirk and a second behaviour |
| Off-thread double-buffer contingency pre-decided, built only if bench fails | Avoids reworking synchronous recompute wired into T-6/T-7 if a budget miss shows up on real hardware | Silence + "bench proves it" — leaves no plan if the bench fails on weaker hardware |

## Risks & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Radial degrades to O(n²) on dense hotspots → blows AC-18 ≤4 ms/10k | critical | Spatial-hash + skip-assigned + `DENSE_CELL_CAP` grid fallback → hard O(n) ceiling; T-9 benches a distinct **adversarial-dense** fixture (points at spacing ≈0.6–0.9×`radius_px` packed into one/few cells, sized > `DENSE_CELL_CAP` so many pairs straddle the radius and force the cap under genuine pairwise pressure) — NOT Phase-0's all-merge-in-one-pass `Distribution::Dense` — and it must meet ≤4 ms/10k p95 |
| AC-25 regression: a camera-only change triggers a rebuild | critical | Zoom-**aware** `clustering_active_at(snapped)` gate; explicit rebuild-count tests: pan / sub-zoom / cross-with-no-active-clustering / cross-above-max_zoom = 0, cross-with-active-clustering = 1, fast coalesced multi-level = 1 |
| Frame-cost bench can't measure recompute-in-frame (existing harness uploads outside the timed loop) | critical | T-9 adds a forced-dirty mode: `markers_dirty` set every measured frame so clustering + projection + build + upload is inside the timing bracket, combined with the GPU pass; verifies the ≤16 ms claim |
| GPU cluster rep dropped by the store-keyed emit loop | major | Restructure to `(StackingEntry, MarkerInstance)` pairs; no post-sort `store.get`; headless test asserts the cluster instance is emitted |
| Refactor of `MapState::cluster_markers` changes mobile output (id, pinned) | major | Preserve `cluster:{zoom}:{x}:{y}` id (re-derive cell) + pin it with a test; disclose `clusterable=!pinned` + add a pinned-exclusion test; keep non-pinned baseline green 1:1 |
| Synchronous recompute misses budget on weaker hardware | major | Pre-decided off-render-thread double-buffer contingency (§7), keyed by `(generation, snapped_zoom)`, superseding in-flight jobs; built only if T-9 forces it |
| GPU projection-space mismatch (z0 vs snapped-zoom px) | major | `ClusterPoint.world_px = z0_px · 2^snapped_zoom` (integer scale); unit-test grouping at several zooms |
| `HitTarget` enum drops `Copy`/`Eq` — Phase-0 API break | minor | Disclosed + intentional; keep `Clone + PartialEq`; update the one AC-3/hit-test test site |
| Cluster representative has no stable `lat` for stacking | minor | Synthesize `StackingEntry` from centroid latitude before ordering; determinism from sorted group output |

## Verification & Sources

| Source of truth | Type | Status | Sufficient for verification? |
|---|---|---|---|
| `docs/specs/2026-07-20-marker-system.md` (AC-14, AC-15, AC-16, AC-17, AC-18) | spec | present | yes — Phase 2 ACs define done; each maps to a task check below. AC-16 (count label) and AC-17 clause (b) (pinned always-visible) are explicitly **partial/deferred**, recorded, not silently ticked. |
| Existing `MapState` clustering tests (`map_state.rs` `#[cfg(test)]`) | before-state baseline | present | yes — they pin the mobile grid output; the refactor keeps them green 1:1 for non-pinned input, plus new tests for the disclosed id-preservation and pinned-exclusion deltas (task-types § refactoring). |
| Phase 0 AC-6/AC-18 bench (`docs/plans/marker-phase0/benchmark-results.md`) | perf baseline | present | yes — the reference numbers the new cluster bench extends; AC-18 ≤4 ms/10k recompute (uniform **and** Dense) + 16 ms in-frame budget verified empirically via the corrected T-9 harness. |
| Desktop harness (`examples/desktop.rs`) cluster toggle | manual visual (AC-14/AC-16 look) | to-capture (T-9) | partial — GPU circle + size bucket + colour is user-visible; the count label is out of scope this phase, so the visual check confirms clustering/collapse/colour/size only. |

**Complexity score (1–10):** 8 — band: tested (7–8). Multi-crate change touching the GPU hot path,
a hard AC-25 invariant, and a perf AC; below "critical" because no auth/PII/data-migration and the
public API surface is mostly pre-existing.

**Testing strategy (pyramid levels):** L0 build (workspace + `--no-default-features` + `desktop` +
`mobile` + `android-renderer`) always; L1 static (`clippy --all-targets --all-features`, `fmt`, AC-26
`cargo tree` mobile-clean gate); L2 unit/integration — pure clustering (incl. Dense/adversarial
fixtures), config/opt-out, `MapState` parity + id + pinned deltas, GPU-collapse headless test, AC-25
rebuild-count test (incl. above-`max_zoom` case), cluster hit-test — plus the criterion AC-18 bench
(CPU recompute + in-frame). Ladder tops out at L2; no device/UI/E2E tier. Public-API floor (qa §1):
every modified public symbol (`ClusterOptions`, `ClusterAlgorithm`, `MarkerOptions`, `MarkerLayer`,
`clustering::*`, `HitCandidate`, `HitTarget`) is exercised by a test.

## Out of Scope

- **Cluster count-text rendering** on GPU — needs Phase 1 glyphon; `ClusterStyle.count_text` stays
  present but non-rendering. AC-16's label clause deferred to Phase 1.
- **AC-17 clause (b)** — pinned/selected remaining visible across all zoom levels (overriding
  min/max zoom) — deferred; couples with AC-21 selection + the shader zoom gate (Phase 3). Only the
  clustering-exclusion clause (a) lands now.
- **Custom cluster image** (PNG/SVG icon backing) — needs Phase 1 icon atlas. No dead field added now.
- **Gather/scatter animation** of markers into/out of a cluster — needs Phase 4 `animation.rs` + tick.
- **`MarkerEvent` queue / tap-to-expand** and the **native worker cluster-candidate wiring** for
  hit-test — Phase 3. T-8 delivers the pure function + types only.
- **New mobile FFI surface** beyond keeping `clustered_markers` working (desktop-first per spec).
- **No new dependency** — radial + spatial hash are in-house.

## Open Questions

- [non-blocking] Runtime `clusterable` toggle transport on the native path: a dedicated
  `RenderCommand::SetClusterable{id,bool}`, or reuse `UpsertMarkers` with the flag set (upsert already
  bumps generation). Lean to reuse (no new command) unless a partial-update need appears.
- [non-blocking] `DENSE_CELL_CAP` exact value (256 provisional) — tune against the T-9 Dense bench.
- [non-blocking] Whether to align the mobile default radius (`DEFAULT_CLUSTER_RADIUS_PX = 64`) with
  `ClusterOptions.radius_px` default (60) — cosmetic, leave as-is unless a test needs parity.
