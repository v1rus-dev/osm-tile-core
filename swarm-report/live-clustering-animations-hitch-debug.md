# Phase C cluster-animation hitch — root-cause debug

Branch: `feature/live-clustering`. Symptom (user, `cargo run --example desktop
--features desktop`): after Phase C, a **transient hitch** on a cluster
break-apart/merge crossing — FPS drops to ~20-30 for a fraction of a second at
moderate N, and **catastrophically to ~1 FPS for several seconds at ~9000
markers**. The Phase C microbenches all passed sub-ms and never caught it.

## Root cause (confirmed empirically)

**`advance_animations` issues one `queue.write_buffer` call per active tween,
every frame.** On a large-cluster break-apart the active-tween count `K` equals
the cluster size (≈ N), so a single de-clustering of ~9000 markers fires **~9000
individual `queue.write_buffer` calls per frame**, for the whole ~250 ms tween.
Each call is an 8-byte position write, but the cost is per-*call* wgpu/driver
staging-belt overhead, not payload size — so it scales linearly with K and
swamps the frame.

Exact call chain:

- `RendererWorker::advance_animations` — `crates/osm-tile-engine/src/android_renderer.rs:2602-2615`
  `self.active_tweens.retain(|id, tween| { … gpu.write_marker_slot_position(slot, rel_offset_z0); … })`
  → one call **per active tween** (K calls/frame).
- `GpuSurface::write_marker_slot_position` — `android_renderer.rs:4838-4841`
- `MarkerPipeline::write_marker_slot_position` — `crates/osm-tile-engine/src/marker_render/pipeline.rs:903-914`
  → `queue.write_buffer(&self.instance_buffer, slot*96, &8 bytes)` — **one
  `write_buffer` per call.**

`K` = size of `active_tweens`. It is seeded in `try_seed_transition`
(`android_renderer.rs:2562-2577`) with one tween **per seedable member of every
changed cluster**. A monotonic snapped-zoom crossing breaks apart *every*
cluster in the layer at once, so on a depot with one/few big clusters,
`K ≈ N`.

## Why the microbench missed it

The shipped anim-tick bench (`ANIM_TICK_K = 50`, `bench.rs:1680`) fixes **K = 50**
and only varies N. The per-tick cost is linear in K, so K=50 reads 0.65 ms
(debug) / 0.10 ms (release) — comfortably sub-ms — while the real break-apart of
a big cluster runs K in the thousands. The bench never scaled K, so it never saw
the storm.

## Reproduction

Harness added (bench/test code only — no production code touched):
`crates/osm-tile-engine/src/marker_render/bench.rs`
- `MarkerBench::hitch_frame_individual` / `hitch_frame_coalesced` — one real
  offscreen frame paying the marker write + GPU flush (submit + poll to
  completion), for the K-individual-write path vs one coalesced full-buffer
  upload.
- `MarkerBench::hitch_timed_build` — `build_marker_instances` cost, snapshot
  ON vs OFF, few-large vs many-small distributions.
- `#[ignore]` test `tests::hitch_harness`.

Run (real GPU: RTX 3070 / Vulkan, GPU-timestamp timing):

```
cargo test -p osm-tile-engine --features desktop hitch_harness \
    -- --ignored --nocapture --test-threads=1
# add --release for the optimized numbers
```

### Part 1 — per-frame marker-write cost (ms: total / issue / flush)

The user runs `cargo run` = **debug**, so the debug column is what they feel.

| K (=N) | INDIVIDUAL (debug) | COALESCED (debug) | INDIVIDUAL (release) | COALESCED (release) | speedup |
|-------:|-------------------:|------------------:|---------------------:|--------------------:|--------:|
|     50 |  0.65 / 0.40 / 0.25 | 0.20 / 0.03 / 0.17 |  0.10 / 0.05 / 0.05 | 0.04 / 0.00 / 0.04 |  ~2-3x |
|    500 |  4.57 / 3.66 / 0.90 | 0.21 / 0.03 / 0.18 |  0.60 / 0.47 / 0.12 | 0.05 / 0.01 / 0.04 | 12-22x |
|   2000 | 17.59 /14.49 / 3.11 | 0.23 / 0.05 / 0.18 |  2.28 / 1.88 / 0.41 | 0.08 / 0.03 / 0.05 | 30-75x |
|   5000 | 44.29 /36.53 / 7.75 | 0.39 / 0.11 / 0.28 |  5.67 / 4.72 / 0.93 | 0.12 / 0.07 / 0.05 | 47-112x |
| **9000** | **81.39 /66.61 /15.03** | **1.19 / 0.35 / 0.84** | **10.32 / 8.64 / 1.69** | **0.18 / 0.12 / 0.06** | **58-68x** |
|  15000 | 135.21/110.55/24.84 | 1.57 / 0.56 / 0.99 | 17.17 /14.42 / 2.77 | 0.32 / 0.21 / 0.10 | 54-86x |

Reading:
- The **dominant cost is `issue`** — the pure CPU-side cost of making K
  `queue.write_buffer` calls. ~7.4 µs/call debug, ~1 µs/call release. The
  8-byte payload is irrelevant; it is per-call staging-belt overhead.
- At **K=9000, debug: 81 ms/frame** for the marker write alone. A 250 ms tween
  therefore limps across several real frames, and the redraw pump keeps it
  alive — this is the "~1 FPS for several seconds" the user reports (the real
  windowed present path, plus the rest of the frame — tiles + HUD — piled on
  top, only makes it worse than this offscreen lower bound).
- At **K=9000, release: 10.3 ms/frame** just for the write storm — already
  eating most of the 16 ms budget before tiles/HUD, so even a release build
  drops frames on a big break-apart.
- **Coalescing** (one `write_buffer` of the whole instance range, exactly like
  Phase B's `upload_instances`) is **58-68x cheaper at K=9000**: 1.19 ms debug /
  0.18 ms release. This is the fix.

### Part 2 — `build_marker_instances` (grouping-snapshot clone), release

| N | distribution | groups | build snap ON | build snap OFF |
|---:|---|---:|---:|---:|
| 1000 | few-large | 1 | 0.096 ms | 0.094 ms |
| 1000 | many-small | 92 | 0.178 ms | 0.175 ms |
| 5000 | few-large | 1 | 0.536 ms | 0.532 ms |
| 5000 | many-small | 108 | 0.778 ms | 0.756 ms |
|10000 | few-large | 1 | 1.127 ms | 1.128 ms |
|10000 | many-small | 120 | 1.506 ms | 1.508 ms |

The `member_ids.clone()` per group (`pipeline.rs:647`) is **not** a culprit:
snapshot ON vs OFF is within noise (<0.05 ms) even at N=10000, and the few-large
case (one 10k-element clone) is *cheaper* than many-small. The one-time seed
rebuild is O(N) (~1.1 ms release / ~9.8 ms debug at 10k) — noticeable as a
single seed-frame cost, but not the sustained multi-second hitch.

### Part 3 — diff + endpoint maps at a full K=N break-apart, release

| N | `diff_transitions` | current_pos map | seedable set |
|---:|---:|---:|---:|
| 1000 | 0.043 ms | 0.012 ms | 0.012 ms |
| 5000 | 0.211 ms | 0.062 ms | 0.061 ms |
| 9000 | 0.405 ms | 0.116 ms | 0.109 ms |

One-time seed-frame CPU (build + diff + involved_positions + seedable set) at
N=9000 ≈ 12 ms release / ~27 ms debug — a single over-budget **seed frame** (the
initial fraction-of-a-second hitch at moderate N), but small next to the
**per-frame** 10-81 ms write storm that repeats for the whole animation.

## Dominant cost, per scenario

- **Seed frame** of a large break-apart: one-time O(N) rebuild + diff (~12 ms
  release / ~27 ms debug at 9k). Over budget once — the "fraction of a second"
  hitch at moderate N.
- **Every animation frame** thereafter (the real problem): the **K-individual
  `queue.write_buffer` storm in `advance_animations`**, ~10 ms release / ~81 ms
  debug at K=9000, repeated for the full ~250 ms tween → the sustained "~1 FPS
  for several seconds".

## Proposed fix direction (NOT implemented)

Coalesce the per-tick position writes in `advance_animations` into **one**
buffer write instead of K individual `queue.write_buffer` calls:

1. **Preferred:** keep a CPU-side shadow copy of the instance buffer (or just the
   `rel_offset_z0` column). Each tick, write the K eased offsets into the shadow,
   then issue **one** `queue.write_buffer` covering the affected contiguous
   instance range (or the whole buffer, as `upload_instances` already does). Part
   1 shows this is 58-68x cheaper at K=9000 and stays well under budget. The tick
   CPU work (K `eased_z0` evals) is already cheap (Part 1 `issue` for coalesced
   is ~0.12 ms release at K=9000).
   - Since the seed already uploaded a full buffer and the slot layout is stable
     during a transition, a whole-buffer re-upload per tick is simplest and
     still 0.18 ms release. If tighter, upload only `[min_slot, max_slot]`.
   - Note: `write_marker_slot_position` writes only the 8-byte offset field to
     preserve size/color/etc. A coalesced approach must therefore either patch
     offsets into a retained full-instance shadow (so the other fields stay
     correct) or write into a separate offset-only buffer/column.
2. Alternatively, cap concurrent tweens or stagger very large break-aparts, but
   that changes visible behavior — the coalesced upload is the clean win with no
   behavioral change.

Either way the mechanism to eliminate is: **K `queue.write_buffer` calls/frame →
1**.

## Files

- Root cause: `crates/osm-tile-engine/src/android_renderer.rs:2602-2615`
  (`advance_animations`), via `pipeline.rs:903-914`
  (`write_marker_slot_position` → `queue.write_buffer`).
- Seed path (one-time O(N)): `android_renderer.rs:2338` (`build_marker_instances`),
  `:2463-2464` (`involved_positions` + `diff_transitions`), `:2495-2513`
  (seedable set), `:2532-2539` (break-apart full rebuild + upload).
- Harness: `crates/osm-tile-engine/src/marker_render/bench.rs`
  (`hitch_*` methods + `tests::hitch_harness`, `#[ignore]`).
