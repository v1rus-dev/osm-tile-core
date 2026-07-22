---
type: plan
slug: live-clustering-animations
date: 2026-07-22
status: approved
spec: docs/specs/2026-07-22-live-transit-clustering.md
risk_areas: [perf-critical]
review_verdict: pass
---

# Plan: Live-clustering Phase C — break-apart / merge animations

## Context & Decision

Phase A (sizing + Pixels|Meters radius) and Phase B (Conservative dynamic marker positions) of the
live-clustering spec (`docs/specs/2026-07-22-live-transit-clustering.md`) are implemented and committed
on branch `feature/live-clustering` (`2985fac`). This plan implements the spec's deferred **Phase C**:
cluster **break-apart / merge animations**.

**Decided (user):** animate cluster transitions — members expand OUT of the old cluster centroid
(break-apart, zoom-in / de-cluster) and collapse INTO the new centroid (merge, zoom-out), easing over
a duration. **Control is a single CENTRAL on/off toggle for all clusters** (not per-marker): a
`ClusterAnimationConfig { enabled: bool, duration_ms: u32, easing: Easing }` on the renderer, default
`enabled: true, duration_ms: 250, easing: EaseOut`, flippable at runtime. Per-marker
`MarkerAnimation` descriptors are NOT the driver here (they remain for a possible future per-marker
feature — out of scope).

**Source of truth:** the spec's Phase C section + the PC-N acceptance criteria in `tasks.md`.

**Two foundations the spec deferred, built here:** the **Classic slot-map** targeted-write primitive
(the tween writes GPU slots each frame without a full rebuild) and a **new transition-diff layer**
(`cluster()` has no cross-recompute identity). `clustering.rs` stays frozen.

> **Revision note (review cycle):** architecture + performance plan reviews were CONDITIONAL. This
> revision folds in every finding: the grouping-snapshot seam (arch C-1), the `transition_active`
> rebuild-suppression gate + strict advance-after-prepare ordering (arch C-2 + perf CRIT), DROPPING the
> incoherent `position_generation` channel (arch M-1 — the tween is fully worker-side, store untouched,
> so no store dirty-channel is needed), per-layer diff (arch M-4), a single shared centroid helper
> (arch M-3), the extended transition state machine covering partial-split / cross-cluster migration /
> interruption (arch M-2 + perf MAJ), and the bench methodology (perf MAJ: K-fixed/N-varying + a
> separate one-time transition-diff bench + a derived bar).

## Technical Approach

Dependency order: **slot-map → grouping-snapshot seam → central config + easing → per-layer
transition-diff → tween runtime + gate → transition interception → bench/tests.**

### A. Classic slot-map (targeted-write primitive)
`build_marker_instances` (pipeline.rs:331-443) sorts `pairs: Vec<(StackingEntry, MarkerInstance)>` by
the AC-29 key then discards `StackingEntry.id` at line 442. Final buffer index == post-sort index.
Change it to ALSO return the ordered `Vec<SlotOwner>` where `SlotOwner = Marker(MarkerId) | Rep(min_id)`
tags each buffer index; the engine builds the tweenable `HashMap<MarkerId, u32>` slot map on
`RendererWorker` **from `Marker(..)` entries only** — so cluster reps are **excluded by construction**
(arch n-1), not by discipline (a rep's `min_id` slot is never a tween target while the group is
collapsed). The map is rebuilt on **every** full rebuild. Add
`MarkerPipeline::write_marker_slot_position(queue, slot, rel_offset_z0)` →
`queue.write_buffer(buffer, slot*96 + 0, as_bytes(&rel_offset_z0))` — a **position-only 8-byte write**
at offset 0 (`rel_offset_z0` is the first field), plus a thin `GpuSurface::write_marker_slot_position`
wrapper mirroring `upload_marker_instances` (android_renderer.rs:4303). **Only the position is written
per tick** — the full 96-byte instance (opacity, size, color, style) is established by the transition's
seed rebuild (§D) and does NOT change during a position tween, so the tick needs no `layer_opacity` /
style source (resolves the "where does opacity live per tick" gap). `rel_offset_z0 = world_z0 - marker_origin_z0`.

**No store change.** The tween is entirely worker-side and never mutates the store, so **no
`position_generation` channel and no `MarkerStore` invariant change are introduced** (the earlier draft's
channel had no writer and no reader — removed). Phase B's `set_position(s)` are untouched. Suppression of
the full rebuild during an animation is a **worker-state gate** (§C), not a store concern.

**Slot-map validity.** Valid only while `marker_origin_z0` (R) and the buffer layout are unchanged. Any
full rebuild / rebase (tracked by `marker_rebuild_count`, field 1395) re-derives the map from the
rebuild's returned id-order. A tween moving a marker past `z0_exceeds_rebase_budget` triggers a rebase →
re-derive (and cancels the active transition — settle; see §C interruption).

**Known conflicts (scoped):** `lat` in the AC-29 stacking key → moving a slot without re-sorting yields
stale draw order for *overlapping* markers; accepted (motion masks it; the settle full-rebuild restores
order). Synthetic cluster-reps have no `MarkerId` → the slot map covers **singletons + non-clustered
only**; reps are handled by the rebuild at transition boundaries (§D), never per-frame tweened.

### B. Grouping-snapshot seam (arch C-1)  ·  single centroid helper (arch M-3)
The transition-diff needs the **old and new grouping**, but today the grouping is born and dies inside
`push_clustered_layer` (pipeline.rs:534-612) and nothing escapes. Add a **per-layer grouping snapshot**
to `build_marker_instances`'s return: `Vec<LayerGrouping>` where
`LayerGrouping { layer_idx, groups: Vec<GroupSnapshot> }` and
`GroupSnapshot { member_ids: Vec<MarkerId>, centroid_z0: (f64,f64), rep_lat: f64, count: usize }`.
The worker retains the **previous** frame's `Vec<LayerGrouping>` on `RendererWorker`
(`prev_grouping: Option<Vec<LayerGrouping>>`) to diff against the new one.

**Cost gating (arch n-2 / perf MAJOR).** The snapshot is only ever consumed by the animation diff, so
its construction is **gated on `config.enabled`** — when animations are OFF, `build_marker_instances`
builds NO `LayerGrouping` (zero added allocation on the common disabled path; the whole-buffer rebuild
stays exactly Phase-B cost). When ON, `GroupSnapshot` is captured **only for multi-member groups
(`count >= 2`)** — singletons are never snapshotted, so the cost is **O(number of real clusters)**, not
O(N markers). A leaving/joining singleton's identity is recovered from the prev/next multi-member group
`member_ids` it belonged to, which is all the diff needs. T-7 measures the added rebuild cost when
enabled vs the Phase-B baseline (see §E).

**Centroid is computed by ONE pure helper** in osm-renderer —
`cluster_centroid(members: &[(MarkerId, world_z0, lat)]) -> ((f64,f64) /*centroid_z0*/, f64 /*rep_lat*/)`
(lat is a SEPARATE input, averaged independently — reusing the world-Y mean would invert N/S, per
pipeline.rs:556-570). Used by BOTH `push_clustered_layer` (replacing its inline math) AND the
transition-diff — so the animation's `to`-centroid and the settle-rep centroid can never diverge.

### C. Central config + easing + tween runtime + the gate
Pure helpers in osm-renderer: `fn ease(easing: Easing, t: f32) -> f32`, `fn lerp_z0(from, to, t)`, and
the `ClusterAnimationConfig { enabled, duration_ms, easing }` type (Easing reused). Runtime state on
`RendererWorker`: `active_tweens: HashMap<MarkerId, MoveTween>` where
`MoveTween { from_z0, to_z0, start: Instant, duration: Duration, easing }` and a `transition_active: bool`.

**Progress model — absolute, not incremental.** Progress is `t = clamp01((now - tween.start).as_secs_f32()
/ duration)`, eased. There is **no accumulated `last_tick`/dt** (an absolute `elapsed/duration` is robust
to dropped frames; the earlier tasks.md "own last_tick" is removed).

**`advance_animations(now: Instant)` runs STRICTLY AFTER `prepare_marker_instances` inside
`render_frame`** (perf CRIT). Ordering is load-bearing: `build_marker_instances` renders each marker at
its **authoritative store** position; if any full rebuild lands in a frame with a live tween, running the
tween's slot-write **after** the rebuild makes the tween the last write before the single `gpu.render`
(android_renderer.rs:2331) — masking any snap in the same frame (0 visible bad frames). It iterates
`active_tweens` only (cost O(K active), not O(N) — the O(K) claim is bench-verified in T-7) and uses
`HashMap::retain` to drop completed tweens without a per-frame alloc. It **skips the GPU write when
`self.gpu.is_none()`** (surface destroyed) but still advances tween time (mirrors the `if let Some(gpu)`
guard at prepare's upload). While any tween is active it re-arms `needs_render` (the first
self-sustaining redraw pump — `needs_render` is single-shot today); when the last tween completes it
stops re-arming and **settles** (one full rebuild to the canonical static buffer → restores AC-29 order,
swaps members⇄rep) and the loop idles.

**The `transition_active` gate (arch C-2 + perf CRIT).** The snapped-zoom crossing is camera-driven and
today unconditionally arms `markers_dirty` → full rebuild (android_renderer.rs:2093-2098). While
`transition_active` is set, `prepare_marker_instances` must **not consume** the dirty state: it skips
re-arming the cluster-crossing rebuild AND does **not call `take_markers_dirty`**. The rebuild is a
whole-buffer operation (not per-layer), so it is **deferred wholesale until settle**, leaving
`markers_dirty` **SET** (arch n-3) — this is correctness, not just perf: an unrelated Phase-B marker
move on a *different* layer mid-transition bumps `generation` → sets `markers_dirty`; the gate must
**defer** it (leave set → rebuild runs at settle, ≤ the ~250ms duration) and never **clear** it (which
would silently drop that update). Structural mutations that must win *now* (a `Clear` / surface resync)
instead **cancel the transition → settle immediately → then rebuild**. Order + gate together guarantee
no snap.

### D. Transition interception + state machine (arch M-2 + perf MAJ)
On a snapped-zoom crossing or a cluster-set membership change, `prepare_marker_instances` computes the
**per-layer** transition-diff (§B snapshots, arch M-4) instead of an instant swap, seeds `active_tweens`,
sets `transition_active`, and drives to completion, then settles. The state machine is
**Idle → Animating → Settle**, covering (all in T-6 acceptance):
- **Full de-cluster / break-apart:** rep→members swap at t=0 (members start at the old centroid), animate
  outward to final positions.
- **Partial split** (a group of 5 → sub-group of 3 + 2 leaving singletons — the COMMON zoom case): the
  surviving sub-group stays a rep (no slot, rebuild-boundary), the leaving members animate out from the
  old centroid. "rep → (surviving sub-rep + leaving members)".
- **Merge / re-cluster:** members animate inward to the new centroid, swap members→rep at completion.
- **Cross-cluster migration** (a marker moves from group A to group B in one step): `from` = its old
  position, `to` = group B's new centroid (treated as a merge into B).
- **Interruption / re-entrancy** (a new crossing before the previous settle — fast pinch-zoom): the new
  transition's `from` for each affected marker is its **current interpolated GPU position** (not the
  store target); `active_tweens.insert` **overwrites** any prior tween for the same id (cancel-and-retarget,
  never accumulate). A structural rebuild (rebase, Clear, resync) mid-transition cancels → settle → then
  the next crossing seeds fresh.

Markers with no transition yield `from == to` (no tween). When `config.enabled == false`, the whole
interception is bypassed → today's instant swap (backward compatible).

### E. Perf strategy + benches (perf MAJ ×2)
Two distinct costs, two benches (extend `MarkerBench`, reuse its p95/p99 machinery):
1. **Steady tick** — per-frame `advance_animations` + targeted writes. **K-fixed / N-varying** to
   falsify the O(K)-not-O(N) claim: fix K=50 animating markers, run N ∈ {1k, 10k}; assert the tick p95 at
   N=10k is within ±10% of N=1k (mirrors Phase B's `ship_gate_1k_20movers` / `stress_10k_20movers`
   pattern, bench.rs:672-703). Bar: tick p95 ≤ **2.0 ms** — DERIVED for this write-only workload (K
   HashMap lookups + K easing evals + K `write_buffer` sub-writes; NOT the Phase-B 6.0ms which included a
   full `cluster()` recompute this path does not do). If the real number lands well under, record it and
   note the bar is intentionally conservative.
2. **One-time transition-diff** — a separate criterion micro-bench on `cluster_transition::diff` at a
   large simultaneous de-cluster (N≈1000, many groups changing at once), since the diff runs synchronously
   in the crossing frame (O(G_old×G_new) set-overlap). A-priori bar: diff ≤ **4.0 ms** (one frame's
   worth), separate from the steady-tick bar — this is the "seed" phase, not the steady tick.

Results → `docs/plans/live-clustering-animations/animation-bench.md`.

## Affected Modules & Files

| Path | Change | Note |
|---|---|---|
| `crates/osm-renderer/src/clustering.rs` | **Unchanged** | grouping semantics frozen |
| `crates/osm-renderer/src/cluster_transition.rs` | New | pure per-layer transition-diff + `cluster_centroid` helper |
| `crates/osm-renderer/src/anim.rs` | New | pure `ease`, `lerp_z0`, `ClusterAnimationConfig` |
| `crates/osm-renderer/src/lib.rs` | Modified | export new pure modules/types |
| `crates/osm-tile-engine/src/marker_render/pipeline.rs` | Modified | return ordered `Vec<MarkerId>` + per-layer grouping snapshot; use shared centroid helper; `write_marker_slot` |
| `crates/osm-tile-engine/src/android_renderer.rs` | Modified | slot-map, `active_tweens`, `prev_grouping`, `transition_active`, `advance_animations` (after prepare), redraw re-arm, interception, config setter |
| `crates/osm-tile-engine/src/marker_render/bench.rs`, `benches/marker_pass.rs` | Modified | steady-tick (K-fixed/N-varying) + one-time diff benches |
| `crates/osm-renderer/src/marker_store.rs` | **Unchanged** | NO position_generation channel (dropped); Phase B mutators intact |
| `crates/osm-renderer/src/map_state.rs` | **Unchanged** | mobile pull-path NOT animated |

## Decisions Made

| Decision | Choice | Rationale |
|---|---|---|
| Animation control | Single central `ClusterAnimationConfig{enabled,duration_ms,easing}`, default on (250ms EaseOut), runtime-flippable; NOT per-marker | User decision: "one variant, centrally on/off for all". Per-marker descriptors are out of scope. |
| Build the Classic slot-map now | Yes — Phase C needs it unconditionally | Tween writes GPU slots each frame without a full rebuild. |
| Rebuild suppression | worker-side `transition_active` gate (NOT a store `position_generation` channel) | The tween never mutates the store, so a store dirty-channel has no writer/reader; the real problem is the camera-driven crossing rebuild — a worker gate. Drops the incoherent channel (arch M-1). |
| advance vs prepare ordering | `advance_animations` STRICTLY AFTER `prepare_marker_instances` in `render_frame` | Tween slot-write must be the last write before `gpu.render`, masking any same-frame full rebuild (perf CRIT). |
| Progress model | absolute `elapsed/duration` from `tween.start`; no accumulated dt | Robust to dropped frames; removes the last_tick contradiction. |
| Transition-diff scope | per-layer, member-id set overlap + nearest-centroid tie-break | Clustering is per-layer (own style/radius); a flat global diff loses layer identity (arch M-4). Deterministic. |
| Centroid | one shared pure helper used by push_clustered_layer AND the diff | Prevents settle-rep vs animation-target divergence (arch M-3). |
| State machine | Idle→Animating→Settle covering full/partial split, migration, interruption | Partial split is the common zoom case; interruption restarts from current interpolated position, insert overwrites (arch M-2 + perf MAJ). |
| Perf bar | derived: steady tick ≤ 2.0ms (K write-only), one-time diff ≤ 4.0ms; K-fixed/N-varying to prove O(K) | Phase-B 6.0ms included a full recompute this path avoids; inheriting it would be a loose, unproven bar (perf MAJ). |
| Mobile | not animated | pull-path, no persistent buffer — same boundary as Phase B. |

## Risks & Mitigations

| Risk | Sev | Mitigation |
|---|---|---|
| Full rebuild lands in a frame with a live tween → visual snap | High | advance-after-prepare ordering + `transition_active` gate; T-5/T-6 test: unrelated `generation`-bump mid-animation → assert no snap. |
| Slot-map staleness across rebuild/rebase mid-tween → write to wrong slot (corruption) | High | Re-derive map on any `marker_rebuild_count` change; rebase mid-tween cancels→settle; T-1 byte-identity + `slot_map_rederived_after_rebuild` tests. |
| Re-entrant transition (fast pinch-zoom) glitch or leaked tweens | Med | Restart `from`=current interpolated pos, `insert` overwrites; T-6 `interrupted_transition_restarts_from_current_position`. |
| Per-frame tick cost scales with N not K | Med | iterate `active_tweens` only; T-7 K-fixed/N-varying assert p95(10k)≈p95(1k). |
| One-time diff frame hitch on mass de-cluster | Med | separate one-time diff bench + 4.0ms bar (T-7). |
| Redraw pump busy-loops | Med | time-bounded tweens; T-5 `worker_idles_after_last_tween_completes`. |

## Verification & Sources

- **Source of truth:** spec Phase C + PC-N acceptance in `tasks.md` (each PC-N has a checkable
  test/bench). No before-state baseline needed (net-new runtime; existing green tests cover the unchanged
  static path).
- **Complexity: 9/10 (critical band)** — full unit + integration tests + two perf benches with derived
  bars + expert reviews (perf + architecture, done at plan stage; re-run at code stage via /finalize).
- **Pyramid:** L0 build (all feature combos) + L1 clippy + L2 unit/integration (centroid helper,
  transition-diff incl. partial-split/migration/interruption, easing, slot-map byte-identity, tween
  lifecycle, no-snap-on-rebuild, AC-25 preserved) + the two benches. Visual smoothness confirmed manually
  in the desktop example (out of automated scope).

## Implementation clarifications (red-team pass)

Contract-level decisions an implementer needs; folded in after an adversarial build-through:

- **`build_marker_instances` return** → a named struct `MarkerBuildOutput { instances: Vec<MarkerInstance>,
  slots: Vec<SlotOwner>, groupings: Option<Vec<LayerGrouping>> }` (`groupings: None` when
  `!config.enabled`). Update all ~30 call sites (tests + `prepare_marker_instances`); the mobile path
  does NOT call it (uses `clustering::cluster` directly, map_state.rs:196) so no mobile ripple.
- **Transition detection = one hook, not two.** When `config.enabled`, EVERY full rebuild builds the new
  grouping and diffs it against `prev_grouping`; a **non-empty** diff seeds tweens, an **empty** diff is
  exactly "no animation" (camera-only crossing → AC-25 preserved). No separate crossing-detection branch.
- **Settle happens on the NEXT frame.** When the last tween completes, `advance_animations` clears
  `transition_active` and re-arms `needs_render`; the next frame's `prepare_marker_instances` sees
  `transition_active == false` + the still-deferred `markers_dirty` and does the ordinary rebuild (=
  settle). No rebuild body duplicated inside `advance_animations`; a ≤1-frame settle latency is accepted.
- **Joining-singleton `from` fallback (arch/red-team #5).** A marker that was a lone singleton in `prev`
  (never snapshotted) and joins a cluster in `next` uses `from` = its current projected store position
  (a merge is a zoom event, not a position move, so the store position is its true pre-merge spot).
- **Shared eased-position primitive.** ONE pure fn `eased_z0(tween, now) -> (f64,f64)` (=
  `lerp_z0(from, to, ease(easing, clamp01(elapsed/duration)))`) is called by BOTH the per-tick loop and
  the interruption path (a re-entrant tween's new `from` = `eased_z0(old_tween, now)`) — never two
  formulas.
- **Config threading.** `ClusterAnimationConfig` reaches the worker via a new
  `RenderCommand::SetClusterAnimationConfig(..)` (mirroring `SetCamera`) + a public facade setter; stored
  as a `RendererWorker` field and passed into `build_marker_instances`. `validate()` reuses
  `RenderError::InvalidAnimationDuration` (marker_style.rs:634).
- **Cancel-on-structural-resync wiring.** `force_marker_resync` (android_renderer.rs:1992) and the
  rebase-arm branch (~2077) must clear `active_tweens` + `transition_active` (settle) — implementer must
  add this at BOTH sites, not only at the interception site.
- **Group-match tie-break (T-4).** Largest `|member_ids ∩|` wins; ties broken by nearest centroid; a new
  group with zero intersection to any prev group is a fresh cluster (its members merge-in from current
  positions).
- **Test strategy (no GPU readback).** `RendererWorker` tests have no `self.gpu` (headless device lives
  only in bench.rs). So: the eased-position math + transition-diff + centroid + easing are tested as
  **pure functions** (CPU, matching T-1's precedent); tween **lifecycle/gate** (seed → advance →
  complete → settle, defer-not-clear, cancel-on-resync, no-snap) is tested at the worker level asserting
  **state transitions + computed target positions**, not GPU bytes (the `gpu.is_none()` guard makes the
  write a no-op in tests). GPU-path smoothness is a manual desktop-example check.

## Out of Scope

- `Fade` / `SizeFade` descriptor runtimes — `Move` (position tween) only; the tick framework generalizes
  later.
- **Rep SIZE pop at settle** (follow-on). Rep **position now animates** for cluster **merge** (≥2 reps
  collapse into one) and **split** (one rep fans out into several): a `rep_slot_map` slot addresses each
  representative, so it slides between centroids like a member (`cluster_merge_animates_reps_to_combined_centroid`,
  `cluster_split_animates_reps_from_old_centroid`). What still pops is only the rep's **size bucket** — it
  snaps to the settled member count at the settle rebuild rather than tweening its `size_px` (the tick writes
  position only; a `SizeFade` runtime is the deferred generalisation above).
  - **Position-vs-size asymmetry (documented known behavior, not corruption).** Because the tick writes
    `rel_offset_z0` only, a rep's *position* animates while its *size bucket* snaps at settle — and the two
    directions differ:
    - *Break-apart / split*: the settle rebuild materialises the sub-reps FIRST (break-apart uploads the new
      buffer up front), so each sub-rep is already at its **final size** while it slides OUT from the old
      parent centroid. Size is correct throughout; only position tweens.
    - *Merge*: the old-size reps slide INTO the combined centroid on the retained buffer (rebuild deferred),
      then at settle the combined rep **pops to its larger size** once the bigger member count materialises.
      Position tweens; size steps once at the end.
    This asymmetry is inherent to a position-only tick with a settle-time rebuild and is accepted.
  - Two rep cases still pop BOTH position and size because they have no rep→rep correspondence to tween:
    - *Merge of singletons into a brand-new rep*: previously-visible individuals collapse into a cluster that
      did not exist before — the members animate in (member tweens), and the new rep materialises at the
      combined centroid at settle (its position IS where the members converged, so the position jump is
      minimal; the size still pops).
    - *Partial merge into an EXISTING rep* (e.g. `Rep{1,2,3}` at zoom 8, zoom-out → `{1,2,3,4,5}`): the
      surviving cluster is a 1:1 preserved rep (not a rep merge/split), so only the joining members 4,5
      animate to the new centroid; the pre-existing `Rep{1,2,3}` stays put and JUMPS (position + size) to the
      5-member rep at settle. Accepted — pinned by `partial_merge_into_existing_rep_animates_only_joiners`.
- Per-marker animation config (user chose a central toggle).
- Mobile animation; spiderfy; count-text (still struck).

## Open Questions

None — the central-toggle decision (default on, 250ms EaseOut) resolved the only product fork. Remaining
items are mechanical and covered by tasks.
