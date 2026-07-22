---
type: spec
slug: live-transit-clustering
date: 2026-07-22
status: approved
platform: [library, desktop, android]
surfaces: [api]
risk_areas: [perf-critical]
non_functional:
  sla: "Conservative position-update path stays within the marker frame sub-budget at the SHIP-GATE workload (N=1k, realistic moving fraction ~tens of movers among static markers, 60fps), bench-verified with a CPU/upload/GPU breakdown. N=10k and 100%-moving are informational STRESS points that inform slot-map escalation, not release gates."
acceptance_criteria_ids: [AC-1, AC-2, AC-3a, AC-3b, AC-4, AC-5, AC-6, AC-7, AC-8, AC-9, AC-10, AC-11, AC-12, AC-13, AC-14a, AC-14b, AC-15, AC-16]
design:
---

# Spec: Live Marker Clustering — sizing, meter radius, dynamic positions

Date: 2026-07-22
Status: approved
Slug: live-transit-clustering

> Scope note: the slug keeps "transit" for file/reference stability, but the mechanism is
> **general and composable** — any layer independently opts into a larger cluster style, a
> meter radius, and cheap position updates. The transit/depot scenario is illustrative only.

---

## Context and Motivation

The renderer already clusters markers by a pixel radius (Phase 2/3, branch `add_clusters`), but
three gaps block real "live map" use cases: cluster markers are visually indistinguishable from
regular icons; the cluster radius can only be expressed in screen pixels; and marker positions are
static — moving a marker re-uploads the whole GPU instance buffer through the full rebuild path, and
clustered markers never re-form as objects move.

**Phasing.** Phase A (cluster sizing + meter radius) and Phase B (dynamic positions) are specified in
full here. Phase C (break-apart/merge animations) is deferred to Future Phases — its design depends on
the Phase B benchmark outcome and needs a clustering transition-diff layer that does not yet exist.

**Anchor acceptance scenario (illustrative, not binding):** buses parked at a depot form a dense
cluster at a given zoom; a bus drives away → its position is updated cheaply → it leaves the cluster
radius → it stops being clustered → the cluster's count-driven size/bucket updates live. Note the
realistic shape: **a few movers among many static markers** — this, not "all N move every frame",
is the workload the ship gate targets (see AC-13). Smooth centroid-out animation of the departure is
Phase C.

## Acceptance Criteria

The feature is complete when ALL of the following are true.

### Phase A — cluster sizing (#2)

- [ ] **AC-1** — With default `ClusterStyle` (no explicit buckets configured), a cluster
  representative renders **visibly larger** than a regular marker: the default cluster base size is
  unambiguously larger than `DefaultPointStyle.size_px` (currently 16px), and default count-driven
  `size_buckets` tiers exist (≥ small/medium/large by member count) so denser clusters render larger.
  Falsifiable: assert default `ClusterStyle` produces `cluster_size_px(count)` strictly greater than
  16 for all counts, and monotonically non-decreasing across the default bucket thresholds.
- [ ] **AC-2** — The count-driven size updates when cluster membership changes at a fixed zoom.
  **Verified independently of Phase B** via a fixed-zoom add/remove fixture: cluster N markers, assert
  size bucket B; add/remove markers to change the count across a bucket threshold; assert the size
  bucket changes accordingly. (The Phase B dynamic path AC-10 is an additional integration check, not
  the sole verification of this AC.)
- [ ] **AC-3a** *(always required, falsifiable now)* — Cluster **size-tier differentiation** is present:
  clusters are visually distinguished from regular markers by size per AC-1. This is the guaranteed
  differentiation regardless of the count-text outcome.
- [x] **AC-3b** — ~~The member count number is rendered on the cluster representative.~~ **STRUCK
  (resolved to "defer" per OQ-1 option B).** Investigation finding (2026-07-22): the project has no
  `glyphon` dependency and no text-rendering pass anywhere; `ClusterStyle.count_text` is an unconsumed
  config field. Building a glyph text pass is a separate feature well outside this spec. Count text is
  moved to Out of Scope; AC-3a (size-tier differentiation) is the shipped cluster distinction.

### Phase A — radius units (#1)

- [ ] **AC-4** — The cluster radius is expressible as an enum with variants `Pixels(f32)` and
  `Meters(f32)`. `Pixels` is the default and reproduces the **current** clustering result exactly
  (existing `clustering.rs` tests remain green unchanged).
- [ ] **AC-5** — In `Meters` mode, grouping is **zoom-invariant**: the same input points yield the
  same groups across zoom levels (modulo `min_points` / `max_zoom` gating). Falsifiable: a fixture
  that clusters the same points at zooms z and z+2 under a `Meters` radius asserts identical group
  membership. The fixture exercises the **caller/GPU conversion seam** (`push_clustered_layer` /
  `ClusterParams` build site), not `cluster_markers` (pixel-only by default per OQ-2). (Sound because
  points and radius both scale by `2^zoom`, keeping `world_px/radius_px` constant.)
- [ ] **AC-6** — `Meters(f32)` is validated (finite, strictly positive); an invalid value produces the
  existing radius-validation error path (`RenderError`), not a panic or silent clamp.
- [ ] **AC-7** — **Meters is never seen by `clustering.rs`** (it stays pixel-only and unchanged); the
  meters→px conversion lives at the *caller*, at a single focal reference latitude (viewport/layer
  center). In **Phase A the conversion is wired only into the GPU path** (`push_clustered_layer`,
  pipeline.rs); the mobile pull-path (`cluster_markers`, map_state.rs) gains meters conversion **only
  if OQ-2 resolves to (B)** — otherwise mobile stays pixel-only and that is not a defect.

### Phase B — dynamic positions (#4) — GPU/engine path only

> Phase B is **GPU/engine-path only**. The mobile facade (`MapState`) is a separate pull-based store
> with its own `HashMap`, no generation counter, and no persistent GPU buffer; a mobile "position
> update" is just `upsert_markers` + a re-pull of `clustered_markers()` and needs **none** of the
> Phase B machinery below. See Technical Approach § Dual-path.

- [ ] **AC-8** — A public engine API exists: `set_marker_position(id, lat, lon)` and batch
  `set_marker_positions(&[(MarkerId, f64, f64)])`. It updates the marker's **authoritative** stored
  position and flows through the existing `RenderCommand` channel like other marker mutators.
- [ ] **AC-9** — After `set_marker_position` on a marker in a **non-clustered** layer, the marker
  renders at the new projected position on the next frame, matching a full rebuild byte-for-byte
  (identical `rel_offset_z0` while the reference origin `R` is unchanged).
- [ ] **AC-10** — After `set_marker_position` on a marker in a **clustered** layer that **crosses the
  radius**: membership is recomputed so the marker de-clusters and the source cluster's count/size
  updates. Recompute is **coalesced to at most once per drawn frame** in which any relevant marker
  moved (not once per update call).
- [ ] **AC-11** — **Conservative mode reuses the existing structural gate**: `set_marker_position`
  bumps the store `generation` exactly like `upsert_markers`, so `take_markers_dirty` coalesces it to
  one rebuild per frame and the `MarkerStore` "every mutator bumps generation" invariant is preserved.
  Camera-only AC-25 zero-rebuild guarantees still hold (existing tests
  `unrelated_camera_change_leaves_markers_clean`, `cluster_pan_only_causes_zero_rebuilds`, etc. pass
  unchanged). *The separate position-dirty channel is introduced only in the Classic escalation
  (Technical Approach § Escalation), not in Conservative.* New tests assert: N position updates in one
  frame → exactly one rebuild; a position update does not desync the generation gate.
- [ ] **AC-12** — Precision invariant preserved and extended: a marker moved far from `R` while the
  camera is stationary still renders correctly; if its distance from `R` exceeds
  `MARKER_ORIGIN_REBASE_PX` (2^21), an origin rebase / full rebuild is armed. The check is **O(1) at
  the `set_marker_position` call site** (compute the moved marker's `|rel_offset · 2^zoom|` then), not
  an O(N) per-frame scan of all markers.
- [ ] **AC-13** *(perf, blocking bench-gate)* — A benchmark, extending the existing `MarkerBench`
  harness and driving the **real position-update entry point** (per-marker/batch dirty-bump +
  coalesce + rebuild + upload — NOT a raw inline `build_marker_instances` loop), measures:
  - **Ship-gate workload:** N=1k, **realistic moving fraction — the bench hard-codes 20 movers among
    1k static markers** (~tens; the concrete number keeps the measurement deterministic), 60fps. The
    shipped Conservative strategy must stay within the **marker frame sub-budget** (see AC constraint on
    sub-budget below), reported as a **CPU-build / upload / GPU-pass p95+p99 breakdown**, not a single
    fused number.
  - **Stress workloads (informational, not release gates):** N=10k and/or 100%-moving. These inform
    whether/when to escalate; they do not block shipping Conservative.
  - AC-13 is not "green" until the numbers (with the CPU/upload/GPU breakdown) are recorded in
    `docs/plans/` and the strategy choice is justified by them, not by theory. **A-priori marker
    sub-budget bar = ship-gate p95 ≤ 6.0 ms**, derived from the project's own constants: `cluster()`
    CPU budget `CLUSTER_CPU_BUDGET_MS = 4.0` + an estimated ~2 ms for build/upload/GPU-pass, well
    inside the `INFRAME_BUDGET_MS = 16.0` fused frame so the tile/vector pass keeps headroom. This bar
    is set **before** the bench runs — if the bench lands and the bar must be loosened, that requires
    explicit user sign-off (a post-hoc bar could rationalize either escalation outcome).
- [ ] **AC-14a** — GPU-path correctness for moving clustered markers: AC-29 stacking order remains
  correct after moves (guaranteed because Conservative does a full rebuild that re-sorts), and the GPU
  clustering result is deterministic (`id = min(member_ids)` stacking tiebreak unchanged).
- [ ] **AC-14b** — The **mobile** id contract `cluster:{zoom}:{x}:{y}` (map_state.rs) is untouched by
  Phase B (Phase B does not run on the mobile path). This AC is a "no regression" assertion, not a
  moving-marker behavior.
- [ ] **AC-15** — `set_marker_position` / `set_marker_positions` error & edge contract (mirrors AC-6's
  shape): non-finite or out-of-range lat/lon → the existing `TileError` from
  `validate_latitude`/`validate_longitude` (no panic, no silent clamp); an unknown/removed `MarkerId`
  is a silent no-op signalled by a `bool` return (mirroring `remove`/`set_clusterable`); the batch
  form is **best-effort partial-success** (unknown ids skipped, known ids applied) and bumps the dirty
  signal **once per call** (mirroring `upsert_many`); a duplicate id within one batch → last write wins.
- [ ] **AC-16** — When a clustered member moves but **stays within** the cluster (no radius crossing),
  the cluster representative's position follows the recomputed **centroid** of its members (the rep is
  the mean of member positions, as today) — i.e. the cluster visibly drifts with its members rather
  than staying pinned. Falsifiable via a fixed fixture: move one member a known delta without crossing
  the radius; assert the rep centroid shifts by delta/count.

**Authoritative definition of done.** The implementing agent validates against this list before
marking any task complete.

## Prerequisites

| Prerequisite | Status | Owner | Exit criterion (binary) |
|--------------|--------|-------|-------------------------|
| Extend `MarkerBench` (`bench.rs` / `benches/marker_pass.rs`) with a continuous-position-update scenario | ✅ Done | Agent | **Result (2026-07-22, RTX 3070/Vulkan):** ship-gate (1k, 20 movers) CPU-build p95 = **0.2033 ms** ≤ 6.0 ms bar → **PASS, ~30× headroom**; 10k stress ~1.6 ms; upload/GPU-pass sub-µs. Conservative ships, no escalation. Artifact: `docs/plans/live-clustering/ac13-position-bench.md`. |
| Resolve count-text rendering (`ClusterStyle.count_text`) | ✅ Done | Agent | **Finding (2026-07-22):** no `glyphon` dep, no text-rendering pass exists, `count_text` unconsumed → **AC-3b STRUCK** (OQ-1→B), count text deferred to Out of Scope. Ship AC-3a size tiers only. |
| Before-state baseline for existing clustering ("Pixels unchanged", AC-4) | ✅ Done | Agent | The 8 `clustering.rs` tests + the AC-25 dirty-gate suite are green now and are the behavioral baseline. |

## Affected Modules and Files

| Module / File | Change type | Notes |
|---------------|-------------|-------|
| `crates/osm-renderer/src/marker_style.rs` | Modified | `ClusterRadius` enum (Pixels/Meters); `ClusterOptions.radius_px` → radius field; larger `ClusterStyle` defaults + default `size_buckets`; validation extension. |
| `crates/osm-renderer/src/clustering.rs` | **Unchanged** | Stays pixel-only (AC-7). Explicitly not modified. |
| `crates/osm-core/src/zoom.rs` | Read-only | `meters_per_pixel(lat, zoom)` (line 66) is the conversion bridge; no change. |
| `crates/osm-tile-engine/src/marker_render/pipeline.rs` | Modified | Meters→px conversion in `push_clustered_layer` (~499); larger default cluster sizing in `cluster_size_px` (~444); possible count-text rendering (AC-3b). |
| `crates/osm-renderer/src/map_state.rs` | Modified (conditional) | Meters→px in `cluster_markers` (~196) **only if OQ-2→(B)**; otherwise untouched. **Not** part of Phase B. |
| `crates/osm-renderer/src/marker_store.rs` | Modified | New `set_position(id, lat, lon) -> bool` mutator (re-validates lat/lon only, not full `Marker::validate`); Conservative bumps `generation` like other mutators (invariant preserved). Classic-only: a `position_generation` counter (deferred). |
| `crates/osm-tile-engine/src/android_renderer.rs` | Modified | `set_marker_position`/`set_marker_positions` facade + new `RenderCommand` variants (+ hand-written `Debug` arms, Debug is not derived ~963); command handlers bump generation + call `mark_needs_render()`; O(1) rebase check at call site (AC-12); Conservative reuses `take_markers_dirty`. Does NOT disturb AC-25 gate. |
| Public API (`crates/osm-renderer/src/lib.rs`, engine facade) | Modified | Export `ClusterRadius`; expose `set_marker_position` / `set_marker_positions`. |
| `crates/osm-tile-engine/benches/marker_pass.rs`, `src/marker_render/bench.rs` | Modified | New continuous-position-update bench with CPU/upload/GPU breakdown (AC-13). |
| `crates/osm-tile-engine/examples/desktop.rs` | Modified (optional) | Per-tick move loop (deterministic motion e.g. linear drift or seeded random-walk) to eyeball moving markers; no AC tied to it. |

Key integration points:
- `MarkerLayer.cluster: Option<ClusterOptions>` (layer.rs) — attach point for the radius enum.
- `build_marker_instances` (pipeline.rs:330) — the full-rebuild path Conservative reuses.
- `take_markers_dirty` (android_renderer.rs:1865) — the structural gate Conservative reuses; Classic
  adds a parallel `take_positions_dirty()`.
- `RenderCommand` channel + hand-written `Debug` (android_renderer.rs:~963) — new variants land here.

## Technical Approach

### Phase A — sizing (#2)
Pure configuration. Raise `ClusterStyle`'s default backing size and add default `ClusterSizeBucket`
tiers (small/medium/large by `min_count`) so `cluster_size_px` (pipeline.rs:444) yields markers clearly
larger than the 16px point default. Reps are already center-anchored and unrotated (pipeline.rs:558),
so scaling is safe. Count display (AC-3b) depends on the text-path prerequisite.

### Phase A — radius (#1)
`ClusterRadius { Pixels(f32), Meters(f32) }`. `Pixels` maps to today's `radius_px` unchanged. `Meters`
converts to a pixel radius **at the caller** just before building `ClusterParams`, via
`meters_per_pixel(focal_lat, snapped_zoom)` where `focal_lat` is the viewport/layer center latitude
(one reference latitude per layer — screen-consistent, not geodesic). `clustering.rs` never sees meters
(AC-7). Because `meters_per_pixel` scales with `2^zoom`, groups are zoom-invariant (AC-5).

### Phase B — dynamic positions (#4): Conservative-first + bench-gate

**Two cost claims, kept separate (this is the crux the review flagged):**
- **(a) Upload bytes are cheap at all tested N** — a full `queue.write_buffer` of even 10k×96B ≈ 1MB is
  negligible for the staging path. TRUE, and NOT the open question.
- **(b) CPU rebuild cost is the real open question** — `build_marker_instances` (pipeline.rs:330)
  allocates fresh `Vec`s, projects all N, runs O(n) clustering, and O(n log n) AC-29 sorts *all* N,
  every frame in which any marker moved. The project's own budgets (`CLUSTER_CPU_BUDGET_MS = 4.0` for
  `cluster()` at 10k, `INFRAME_BUDGET_MS = 16.0` fused) show this is non-trivial at 10k. The "full
  rebuild is microseconds" framing holds only at the **anchor scale (tens–hundreds of markers)**, not
  at 10k. **AC-13 gates on (b), not (a).**

**Conservative (ship first) — deliberately minimal:**
`set_marker_position` is a store mutator that updates lat/lon and **bumps `generation` exactly like
`upsert_markers`** (so the `MarkerStore` invariant is preserved — no new channel, no silent-loss
edge case). It flows through the `RenderCommand` channel; the handler calls `mark_needs_render()` so
the worker keeps ticking and consumes the final dirty flag (this is why coalescing needs **no timer** —
the existing edge-gated `take_markers_dirty` already collapses N updates/frame to one rebuild). The
batch form `set_marker_positions` is **load-bearing for AC-13**: one `RenderCommand::SetMarkerPositions(Vec)`
per frame, not N channel sends. AC-12's rebase check is O(1) at the call site. This reuses the proven
path → correct AC-29 order, correct clustering, no slot-map, no precision edge cases.

**Bench-gate (AC-13, blocking):** extend `MarkerBench` to drive the real API path; measure the
ship-gate (1k realistic) and stress (10k/100%-move) workloads with a CPU/upload/GPU p95+p99 breakdown;
record in `docs/plans/`.

**Escalation ladder if the ship-gate bench fails — cheapest first, slot-map last:**
1. **Conservative-side tune-ups (low risk):** reuse a scratch `Vec` across frames (kill per-frame alloc
   churn / p99 tail); skip rebuilding layers with no movers; recompute `cluster()` only for clustered
   layers that contain a mover; skip the AC-29 re-sort when relative order cannot have changed. These
   attack (b) without new persistent state. *(Note: the skip-re-sort tune-up needs its own cheap
   order-unchanged detection — it is a design task to resolve only IF this ladder step is reached; do
   not assume the optimization is free, since detection could cost as much as the sort.)*
2. **Classic (slot-map) — last resort, a real data-model addition:** a **persistent `MarkerId→slot`
   allocation table + free-list in the marker pipeline** (surviving frames), plus a **separate
   `position_generation` channel** and `take_positions_dirty()` so targeted `queue.write_buffer(slot*96,
   8-byte position)` skips the full rebuild. Documented risks: `lat` is in the AC-29 stacking key so a
   fixed slot yields stale draw order for *overlapping* markers (acceptable, invisible for
   non-overlapping); multi-cluster members have no individual slot (slot-map covers singletons +
   non-clustered only); the rebase gate needs the distance-from-`R` extension; and it introduces
   persistent pipeline state that Conservative does not have. **AC-16 fallback under Classic:** a
   clustered member's move has no slot → it MUST fall back to the full-rebuild path so the cluster-rep
   centroid still follows within-cluster moves; routing every position update through targeted writes
   would silently freeze the centroid and break AC-16.

**Why the separate channel is NOT in Conservative:** `take_markers_dirty` is already an edge-gated,
once-per-frame consumer, so bumping `generation` coalesces identically to a dedicated channel. The
separate `position_generation` channel earns its keep only in Classic, where a targeted write must
*avoid* tripping a full rebuild. Adding it to Conservative would relax the `MarkerStore` invariant for
no benefit.

### Dual-path (GPU vs mobile) — Phase B scope boundary
Phase B lives entirely on the GPU/engine path (`android_renderer` + `MarkerStore` + `MarkerPipeline`).
The mobile facade (`MapState`, map_state.rs) is pull-based: it has its own `HashMap`, no `generation`,
no persistent GPU buffer, and returns freshly-clustered results via `clustered_markers()`. A mobile
"position update" is simply `upsert_markers` of the moved marker followed by a re-pull — it needs none
of the position channel / coalesce / rebase machinery. AC-14b asserts the mobile id contract is
untouched.

### Phase C — animations (#3) — design outline only (see Future Phases)
Layering: `#4 (write primitive) → #3a (clustering transition-diff) → #3b (tween + tick)`. `#3a` is a
**new** layer: pure `cluster()` returns no identity continuity across zooms/recomputes (group id =
`min_id` jumps when the min member leaves), so old↔new groups must be matched (nearest-centroid or
stable group-id) to know where each child animates from/to. `#3b` holds a worker-side
`HashMap<MarkerId, MoveTween>`; the store keeps the authoritative target; the tween writes GPU slots
each frame **without** mutating the store, so `MarkerInstance` stays 96 bytes. **Phase C needs the
Classic targeted-write primitive UNCONDITIONALLY** — the per-frame tween writes GPU slots directly, so
the slot-map is required regardless of whether Conservative passes the Phase B ship-gate. The AC-13
bench does not decide *whether* Phase C needs the slot-map (it always does); it merely **validates the
animation workload** (continuous 60fps motion is a good proxy). Easing math lives in the pure crate; the
clock + GPU write live in the engine.

## Technical Constraints

- Must NOT modify `clustering.rs` grouping semantics (AC-7); it stays pure and pixel-only.
- Must NOT add new dependencies without approval.
- Must preserve the mobile-parity frozen id contract `cluster:{zoom}:{x}:{y}` (map_state.rs); Phase B
  does not touch the mobile path.
- Must preserve the single instanced pipeline + single `draw_indexed` invariant (pipeline.rs).
- **`MarkerStore` invariant:** Conservative preserves "every mutator bumps `generation`" (position
  mutator bumps it like the rest). If Classic is taken, the invariant is **explicitly amended** at the
  type level to "structural mutators bump `generation`; position mutators bump `position_generation`",
  with a doc-comment carve-out — never a silent relaxation.
- `MarkerInstance` must stay 96 bytes / `#[repr(C)]` (compile-time asserted) — no animation fields.
- The Phase B strategy choice must be justified by the AC-13 bench (with CPU/upload/GPU breakdown), not
  by theoretical estimates.
- `Pixels` radius mode must be behavior-preserving for existing configs.
- **Forward projection only.** `set_marker_position(lat, lon)` projects geo→world-px via
  `project_to_world_pixels` (forward); the Phase C tween interpolates in world-px (`rel_offset_z0`).
  Neither phase requires the `WebMercator` **inverse** the parent marker-system spec defers — do not
  take a dependency on it.
- **Marker frame sub-budget:** the marker path must leave headroom for the tile/vector pass that shares
  the 16ms frame; do not silently consume the whole `INFRAME_BUDGET_MS`. Record the chosen sub-budget
  when the bench lands.

## Decisions Made

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Meters radius semantics | **Focal-latitude** (meters at viewport/layer-center lat), zoom-invariant | Marker-merge engines all work in px/tile space; geodesic-meters is a density-binning class (deck.gl GridLayer/H3), not merge clustering. Keeps core pure; focal-vs-geodesic differs only at continental single-cluster spread (not a real clustering case). |
| Radius API shape | `ClusterRadius { Pixels(f32), Meters(f32) }`, Pixels default | Two genuinely-distinct behaviors (screen vs geographic). "MetersVisual" third mode dropped — it collapses into Pixels. |
| #4 buffer strategy | **Conservative full-rebuild first** (bump generation, reuse gate); escalation ladder = Conservative tune-ups → Classic slot-map last | Upload bytes are cheap at all N; the open question is CPU rebuild cost, which the bench answers. Slot-map adds the riskiest code + persistent pipeline state, so it is the last resort, not the first. |
| Conservative dirty signalling | **Reuse `generation` + `take_markers_dirty`** (no separate channel) | `take_markers_dirty` is already edge-gated once-per-frame, so generation-bump coalesces identically; a separate channel would relax the `MarkerStore` invariant for no Conservative benefit. Separate channel belongs to Classic only. |
| Ship-gate workload | **1k markers, realistic moving fraction (~tens of movers among static)**; 10k / 100%-move are informational stress | The user's actual ask is "~1000 markers"; the realistic anchor is few movers among many static. Gating release on 100%@10k would pre-ordain slot-map and make Conservative throwaway. |
| Bench methodology | Real-API path, CPU-build / upload / GPU-pass p95+p99 breakdown | A fused pass/fail number can't tell which stage blew the budget, so it can't justify the escalation choice. |
| #4 recompute cadence | Coalesce-per-frame via existing gate + `mark_needs_render` trailing edge (no timer) | Reuses the frame gate; the render-keep-alive guarantees the final recompute. |
| Animation state location | Worker-side `HashMap<MarkerId, MoveTween>`, store holds target, `MarkerInstance` untouched | Keeps GPU record 96B; separates authoritative target from in-flight tween. |
| Phasing | A (#2+#1) + B (#4) now; C (#3) Future | C depends on the B bench outcome and needs the new #3a diff layer + the Classic write primitive. |

## Out of Scope

- **Break-apart / merge animations (#3)** — deferred to Future Phase C (design outlined above).
- **Geodesic-truth meter clustering** (per-point haversine) — Meters is focal-latitude only.
  *(owner: future density-binning spec, if ever needed)*
- **Classic slot-map / partial `write_buffer`** — NOT built unless the AC-13 bench fails the ship gate
  *and* the Conservative tune-ups are insufficient. Note: Classic is a **data-model addition**
  (persistent `MarkerId→slot` table + free-list + separate position channel), behind the same public
  API — deferrable, but not a free internal toggle.
- **GPU-compute / storage-buffer clustering** ("Radical") — reconsider only at N→10^5; conflicts with
  the deterministic pure-CPU clustering + mobile-parity contract.
- **Server-side spatial-index clustering** (CARTO Quadbin/H3 style) — out entirely.
- **Spiderfy / expand-on-tap** interaction — not requested.
- **Cluster count text (AC-3b)** — **STRUCK to here** (resolved 2026-07-22): no glyphon/text pass in the
  project; rendering the count needs a new text-rendering subsystem, a separate feature.
- **Mobile Phase B** — dynamic-position machinery does not run on the mobile pull-path (mobile uses
  `upsert_markers` + re-pull).
- **Mobile Meters radius over FFI** — gated on OQ-2; default is GPU/native only.

## Open Questions

- [x] **OQ-1 — Count text on clusters (AC-3b)** — **RESOLVED → (B)** (2026-07-22): no glyphon/text pass
  exists, so ship size-tier differentiation only (AC-3a) and strike AC-3b to Out of Scope.
- [ ] **OQ-2 — Expose Meters radius on the mobile `MapState`/FFI path** — *non-blocking*
  - Options: (A) GPU/native config only; (B) also thread meters through `cluster_markers`.
  - Recommendation: (A) — mobile has no radius FFI setter today; add later if needed. AC-7 is written to
    make (A) the default without contradiction.

## Future Phases

**Phase C — break-apart / merge animations (#3):** on a zoom transition (or membership change), animate
members expanding from / collapsing into the cluster centroid with easing over a duration. Requires the
new **#3a clustering transition-diff** layer (match old↔new groups) plus the **#3b** worker-side
tween/tick built on a **targeted-write primitive (the Classic slot-map), which Phase C requires
unconditionally**. Deferred because the transition-diff layer does not yet exist in `clustering.rs` and
because Phase C should build on the Phase B foundation once landed. Note: even if Phase B ships
Conservative, Phase C forces building the Classic slot-map — this is a known, accepted Phase-B→Phase-C
extension, not a bench-conditional one. Specced separately after Phase B is implemented and validated.
