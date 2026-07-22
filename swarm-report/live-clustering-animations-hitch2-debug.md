# Live-clustering animations — hitch #2 debug (Phase C)

Branch: `feature/live-clustering`. Symptom (DEBUG build, `cargo run --example desktop
--features desktop`): with clustering enabled, ~1700 markers → ~40 fps; ~10000 markers
→ ~1 fps. Sustained, scales badly with N. The isolated microbenches (coalesced tick,
one-time diff at G≈200) do not reproduce it.

## Verdict

**ROOT CAUSE: `diff_transitions` → `best_match_prev` is O(G_prev × G_next × group_size)
and runs on every cluster-topology crossing (every snapped-integer-zoom step during a
scroll-zoom over a clustered layer). At the desktop's real group counts it dominates the
frame by 1–3 orders of magnitude over everything else.**

- File: `crates/osm-renderer/src/cluster_transition.rs`
  - `best_match_prev` — **`164:`** (the quadratic scan)
  - `diff_layer` — **`256:`** (calls `best_match_prev` once per next group)
  - `diff_transitions` — **`211:`**
- Invoked from `RendererWorker::try_seed_transition` — `crates/osm-tile-engine/src/android_renderer.rs:2471` (`diff_transitions(...)`).

It is NOT a rebuild-every-frame loop (H1) and NOT a re-seed feedback loop (H2): at a
still or panning camera the per-frame gate does **zero** marker CPU work. The cost is
paid only on genuine zoom crossings — but a scroll-zoom fires many of them back-to-back,
so it reads as a sustained multi-hundred-ms / multi-second stall.

## Evidence (headless harness, DEBUG build, RTX 3070 box)

Harness: `android_renderer.rs::tests::live_clustering_hitch2_harness` (`#[ignore]`d).
It drives the REAL per-frame gate (`prepare_marker_instances_at` + `advance_animations`)
of a worker with `gpu = None`, so every CPU substep runs while the GPU upload is skipped
— exactly the path the isolated benches miss. Markers use the desktop example's Spread
distribution (same grid + id-seeded jitter); layer = 60 px radius, `max_zoom` 22.

```
cargo test -p osm-tile-engine --features desktop \
    live_clustering_hitch2_harness -- --ignored --nocapture
```

### N = 1700
```
baseline z6 rebuild: prepare=12.88ms  build=12.34ms  groups G=43
STILL hold (120 frames, camera fixed z6): rebuilds=0  seeds=0  transition_active=false  max_prepare=0.00ms
PAN  hold (120 frames, 0.15deg/frame z6): rebuilds=0  max_prepare=0.00ms
ZOOM sweep (98 frames z2↔z14 @0.25): rebuilds=26  seeds=13  avg_prepare=6.52ms  avg_advance=0.11ms
ZOOM worst frame (137.76ms marker CPU):
  build=5.45  seed_diff=132.26 (topeq=0.00  involved=1.88  diff=130.07)  slot_map=0.04  tweens=214
isolated build_marker_instances z6: 9.89ms
```

### N = 10000
```
baseline z6 rebuild: prepare=45.81ms  build=44.20ms  groups G=2441
STILL hold (120 frames, camera fixed z6): rebuilds=0  seeds=0  transition_active=false  max_prepare=0.00ms
PAN  hold (120 frames, 0.15deg/frame z6): rebuilds=0  max_prepare=0.00ms
ZOOM sweep (98 frames z2↔z14 @0.25): rebuilds=26  seeds=17  avg_prepare=163.10ms  avg_advance=0.72ms
ZOOM worst frame (3939.34ms marker CPU):
  build=28.09  seed_diff=3911.08 (topeq=0.00  involved=11.16  diff=3898.86)  slot_map=0.10  tweens=537
isolated build_marker_instances z6: 45.50ms
```

### Reading the numbers vs the hypotheses

- **H3 — O(G²) diff — CONFIRMED, dominant.** On a crossing frame `diff_transitions` is
  **130 ms @ N=1700** and **3.9 s @ N=10000**. Everything else on that frame is noise:
  `build` 5–28 ms, `involved_positions` 2–11 ms, `slot_map` <0.1 ms. Scaling: N grows
  5.9×, `diff` grows ~30× (≈ N^1.9) — quadratic in the group count G (43 → 2441). The
  microbenches used G≈200; (2441/200)² ≈ 149×, which is exactly the order of the gap
  that let this slip through.
- **H1 — full rebuild every frame — REJECTED.** STILL and PAN holds do 0 rebuilds and
  `max_prepare = 0.00 ms`: the AC-25 gate (`take_markers_dirty`) correctly returns early
  when nothing changed. Rebuilds happen only on the 26 crossing frames of the sweep.
- **H2 — re-seed feedback loop — REJECTED.** After the sweep, `transition_active=false`
  and `active_tweens=0`; the STILL hold never re-arms. No spurious topology churn.
- **H4 — clustering `cluster()` — present but minor.** `build_marker_instances`
  (clustering + snapshot + AC-29 sort) is 28 ms at 10k in debug — real, but ~140× smaller
  than the diff on the same frame. Not the bottleneck.
- **Coalesced tween write — healthy.** `avg_advance` is 0.11–0.72 ms with up to 537
  tweens: O(1) `write_buffer` calls per frame, not regressed.

### Why the diff is quadratic

`diff_layer` (cluster_transition.rs:256) already builds `prev_of` / `next_of`
(id → group-index) maps. But for the "which prev group did this next group descend from"
question it calls `best_match_prev(ng, prev_groups)` once per next group, and
`best_match_prev` **linearly scans every prev group** and computes an overlap by iterating
that prev group's members against a `HashSet`. That is O(G_prev × avg_group_size) per next
group → **O(G_prev × G_next × avg_group_size)** for the layer. With G≈2441 and ~4
members/group that is ~23 M hash probes per crossing — ~3.9 s in an unoptimized build.

## Fix direction (NOT applied — logic left untouched per the task)

Make `best_match_prev` index-driven instead of a full scan, using the id→prev-group map
`diff_layer` already has:

1. In `diff_layer`, pass `prev_of` (id → prev group index) into the matcher.
2. For a `next` group, tally overlaps only against the prev groups its own members map to:
   iterate `ng.member_ids`, look up `prev_of[id]`, and accumulate a per-prev-index overlap
   count in a small scratch map. The best is `argmax(overlap)`, centroid distance as the
   tiebreak (unchanged semantics).
3. This turns the matcher into O(members of the next group), so the whole layer diff
   becomes **O(total members) = O(N)** instead of O(G²) — with byte-identical output
   (same overlap-then-nearest-centroid rule, same determinism).

Expected effect: the 3.9 s @ 10k crossing frame drops to the ~30 ms build cost, i.e. the
diff stops being the bottleneck; `build_marker_instances` (H4) then becomes the next thing
to watch if 10k @ 60 fps is a target. A companion regression check: assert the new matcher
returns the same `Vec<MarkerTransition>` as the current one on the existing
`cluster_transition` fixtures.

## Part 1 — instrumentation for the USER to capture ground truth

Env-gated, zero-cost-when-off per-frame marker trace added to
`crates/osm-tile-engine/src/android_renderer.rs`:

- Cached bool `marker_trace_enabled` (read once from `OSM_MARKER_FRAME_TRACE` at worker
  construction) + a `MarkerFrameTrace` accumulator; every timing write is behind the bool.
- Substeps timed: `build_marker_instances` (build), `groupings_topologically_equal`
  (topeq), `involved_positions` (involved), `diff_transitions` (diff), `rebuild_slot_map`
  (slot_map), whole `try_seed_transition` (seed_diff), whole `prepare_marker_instances_at`
  (prepare), `advance_animations` (anim), and `gpu.render` (gpu).
- `render_frame` emits ONE stderr line per frame slower than 16 ms, with total ms, marker
  N, active tween count, whether a full rebuild / a seed happened, `transition_active`,
  snapped zoom, `buffer_is_clustered`, and the full substep breakdown.

### Command to capture ground truth on the real display

```
OSM_MARKER_FRAME_TRACE=1 cargo run -p osm-tile-engine --example desktop --features desktop
```

Then in the HUD: open **Markers**, set a group's count to 1700 (or 10000), enable
**cluster** on that group, **Respawn**, and **scroll-zoom** in/out across several levels.
Offending frames print e.g.:

```
OSM_MARKER_FRAME_TRACE total=3941.02ms N=10000 tweens=537 rebuild=true seed=true \
  transition_active=true snapped=5 clustered=true | prepare=3939.23 build=28.09 \
  seed_diff=3911.08(topeq=0.00 involved=11.16 diff=3898.86) slot_map=0.10 anim=0.10 gpu=1.20
```

The `diff=...` term inside `seed_diff` is the smoking gun.

## Files touched (instrumentation + harness only — no animation/clustering logic changed)

- `crates/osm-tile-engine/src/android_renderer.rs`
  - `MarkerFrameTrace` struct + `MARKER_FRAME_TRACE_BUDGET_MS` + `dur_ms` helper.
  - Worker fields `marker_trace_enabled` / `marker_trace` (+ init in `new`).
  - Guarded timing at each substep call site; `emit_marker_frame_trace` in `render_frame`.
  - `tests::live_clustering_hitch2_harness` (`#[ignore]`d) + helpers.
