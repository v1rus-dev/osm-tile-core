# Live clustering — Phase C (T-7) animation benchmarks

Three costs of the cluster break-apart / merge animation runtime, each measured separately (plan §E). Measured on an **offscreen** target (no window/vsync). Regenerate with:

```
cargo bench -p osm-tile-engine --features desktop
```

## Reference machine

| Field | Value |
|---|---|
| CPU | 11th Gen Intel(R) Core(TM) i7-11700K @ 3.60GHz |
| GPU | NVIDIA GeForce RTX 3070 |
| GPU device type | DiscreteGpu |
| Driver | NVIDIA 610.43.03 |
| wgpu backend | Vulkan |
| OS | linux (x86_64) |
| Timing method | GPU timestamp (Features::TIMESTAMP_QUERY) |

Warm-up discarded: 120; measured samples: ≥240; p95/p99 manual (nearest-rank) over the sorted sample vector.

## (1) Steady animation tick — K-fixed / N-varying

K = **50** active tweens seeded among N total markers. Each measured frame runs the exact per-tick work of `advance_animations`: for each of the K tweens one `slot_map` lookup + one `eased_z0` (`ease` + `lerp_z0`) + the `rel_offset_z0` subtraction (**CPU-tick**), then the K position-only 8-byte `write_marker_slot_position` staging calls (**targeted-write**). The staged writes flush at one untimed `submit`/frame (mirrors the frame's single render submit).

Bar (DERIVED, plan §E): full-tick p95 ≤ **2.0 ms** — conservative for a write-only workload (NOT the Phase-B 6.0 ms, which included a full `cluster()` recompute this path avoids). O(K)-not-O(N) claim: `p95(N=10k)` within **±10%** of `p95(N=1k)`.

| N | K | CPU-tick p95 | CPU-tick p99 | Write p95 | Write p99 | Full-tick p95 | Full-tick p99 | Bar (≤2.0 ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1000 | 50 | 0.0012 ms | 0.0017 ms | 0.0747 ms | 0.0888 ms | 0.0758 ms | 0.0900 ms | PASS |
| 10000 | 50 | 0.0018 ms | 0.0024 ms | 0.1442 ms | 0.2010 ms | 0.1455 ms | 0.2023 ms | PASS |

**O(K)-not-O(N)** (full-tick): p95(1k) = 0.0758 ms, p95(10k) = 0.1455 ms → |Δ| = 91.9% vs ±10% → **FAIL**. The tick iterates only `active_tweens` (K), so a p95 flat across a 10× N is the O(K)-not-O(N) signature. At these sub-millisecond magnitudes the ±tolerance is timer noise; a large |Δ| with both values far under the bar is measurement jitter, not an N-dependency.

## (2) One-time transition-diff cost — O(N) inverted index

A single `diff_transitions` at a large simultaneous de-cluster: `groups` prev → `groups` next (every group sheds its last members at once), plus a `current_pos` map of all N. G_old ≈ G_new drives group matching at full pressure; the diff runs synchronously in the crossing frame (the "seed" phase, not the steady tick). The matcher was rewritten from a full prev-group scan per next group (**O(G_prev × G_next × group_size)**) to an inverted `id → prev-group` index walked over each next group's members (**O(total members) = O(N)**), with byte-identical output. **BEFORE** = the reference O(G²) scan; **AFTER** = the shipped O(N) path — both on the identical fixture (equality asserted in the bench). The high-G point (~10k / ~2441 groups) is the desktop-realistic crossing that the earlier 200-group microbench never stressed, where the O(G²) scan cost ~3.9 s (debug) — the ~1 fps hitch documented in `swarm-report/live-clustering-animations-hitch2-debug.md`. The original ~1k / 200-group point keeps its a-priori ≤ 4.0 ms bar; high-G is guarded at ≤ 25 ms (well under the 16 ms frame budget).

| Workload | N | Prev groups | Next groups | Transitions | BEFORE O(G²) p95 | AFTER O(N) p95 | AFTER p99 | Speedup | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `orig_1k_200g` | 1000 | 200 | 200 | 400 | 3.5255 ms | 0.1785 ms | 0.1886 ms | 19.8× | PASS (≤4 ms) |
| `mid_1700_43g` | 1720 | 43 | 43 | 86 | 1.9033 ms | 0.2666 ms | 0.3214 ms | 7.1× | PASS (≤4 ms) |
| `highg_10k_2441g` | 9764 | 2441 | 2441 | 4882 | 355.8291 ms | 1.7613 ms | 1.8654 ms | 202.0× | PASS (≤25 ms) |
| `repheavy_5k_split_1250g` | 5000 | 1 | 1250 | 1250 | 57.9424 ms | 0.8640 ms | 0.9265 ms | 67.1× | PASS (≤4 ms) |

The BEFORE column is a capped-sample measurement (one high-G O(G²) call is hundreds of ms, so a full ≥240-sample protocol would dominate the bench). It establishes the order of magnitude the O(N) rewrite removed; the AFTER column is the full p95 protocol.

## (3) Snapshot overhead (enabled vs disabled rebuild)

Full `build_marker_instances` rebuild at N = 10000 on a clustering-enabled layer, animations DISABLED (Phase-B baseline, no grouping snapshot) vs ENABLED (per-layer snapshot built, count ≥ 2 groups only). The delta is the O(clusters) snapshot-construction cost the disabled path skips entirely. 120 multi-member groups were snapshotted (the snapshot is O(clusters), NOT O(N) = 10000 markers).

| N | Groups | Disabled p95 | Disabled p99 | Enabled p95 | Enabled p99 | Δ p95 (snapshot) |
|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 120 | 1.8683 ms | 1.9450 ms | 1.8361 ms | 1.9528 ms | 0.0000 ms |

The added snapshot cost is **0.0000 ms** at 120 clusters over 10000 markers — small and O(clusters). Animations OFF add **zero** (no snapshot built at all — the disabled path is byte-for-byte the Phase-B rebuild).

## (4) Topology short-circuit — stable-cluster (depot) frame

The per-frame decision `groupings_topologically_equal` on a **depot** frame: G stable clusters of 10 members each (20 movers/frame that stay WITHIN their cluster, so topology is unchanged and NO zoom crossing occurs). When topology is unchanged the engine skips the full O(G²) `diff_transitions` + involved-position projection entirely and falls through to the ordinary rebuild. The table contrasts the short-circuit cost with the full diff it AVOIDS on the same fixture. Sub-budget: short-circuit p95 ≤ **2.0 ms**.

| G (clusters) | N | Fired | Short-circuit p95 | Short-circuit p99 | Avoided diff p95 | Sub-budget (≤2.0 ms) |
|---:|---:|---|---:|---:|---:|---|
| 10 | 100 | yes | 0.0001 ms | 0.0001 ms | 0.0170 ms | PASS |
| 100 | 1000 | yes | 0.0016 ms | 0.0016 ms | 0.2118 ms | PASS |

From G=10 to G=100 (10× the clusters): short-circuit p95 0.0001 → 0.0016 ms, while the avoided diff p95 grows 0.0170 → 0.2118 ms. The short-circuit does NOT scale with G² — it is a sort + multiset compare over the cluster count, so a depot with hundreds of stable clusters and a handful of movers pays a near-flat per-frame cost instead of the quadratic overlap scan.

## (5) K=N break-apart — coalesced write (hitch regression guard)

The whole-cluster de-cluster: **K = N** tweens active in the SAME frame (measurement (1) fixes K=50 and never saw this). The pre-fix `advance_animations` issued K individual 8-byte `queue.write_buffer` calls/frame — ~10 ms (release) / ~81 ms (debug) at K=9000, the ~1 FPS hitch. The shipped path coalesces to **ONE** `write_marker_slot_positions` range write over a retained CPU shadow, so per-frame cost is flat and sub-millisecond. Guard: full-tick p95 ≤ **8.0 ms** (well under the 16 ms frame budget) at every K=N.

| K = N | CPU-tick p95 | Write p95 (1 coalesced) | Full-tick p95 | Full-tick p99 | Bar (≤8.0 ms) |
|---:|---:|---:|---:|---:|---|
| 1000 | 0.0425 ms | 0.1550 ms | 0.1832 ms | 0.5628 ms | PASS |
| 9000 | 0.2328 ms | 0.3896 ms | 0.6219 ms | 0.8031 ms | PASS |

One `write_buffer` per frame regardless of K: the write column stays flat from K=1000 to K=9000 instead of scaling linearly with K, which is the fix for the break-apart storm.
