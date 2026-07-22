# Live clustering — AC-13 position-update benchmark (Conservative)

Per-frame cost of the **Conservative** dynamic-position strategy: moving markers bump the store `generation` (coalesced once per frame), triggering one full `build_marker_instances` rebuild + upload + render. Measured on an **offscreen** target (no window/vsync). Regenerate with:

```
cargo bench -p osm-tile-engine --features desktop
```

## Faithful-to-shipped equivalence

The Conservative coalesce gate (`take_markers_dirty`) collapses N same-frame `set_marker_position` calls into ONE rebuild, and the batch `RenderCommand::SetMarkerPositions` makes the channel cost O(1)/frame. So each measured frame mutates the movers' positions once — through the **same** `MarkerStore::set_positions` mutator the command handler calls (one `generation` bump for the whole batch) — then runs the full rebuild the shipped worker runs. The worker channel / `take_markers_dirty` plumbing is omitted because it collapses to exactly this single rebuild (one flag read, no extra per-frame CPU).

**Excluded — per-mover rebase projection.** The shipped handler also runs a per-mover `arm_marker_rebase_if_far` (one WebMercator projection of each moved marker, the AC-12 origin guard); this bench mutates positions directly and does NOT reproduce it. That cost is O(movers): negligible at the ship-gate (20 movers), but the **100%-move stress rows** (`stress_1k_100pct`, `stress_10k_100pct`) omit it and are therefore a **lower bound** on real per-frame cost. The ship-gate row is unaffected.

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

## Methodology

- Clustering-enabled layer (`ClusterOptions::default()`, radius 60 px) over N default markers; the first `movers` are drifted ~0.0001°/frame (sign by id) through `MarkerStore::set_positions`, crossing the cluster radius over a run.
- Camera is **fixed** for the whole run: position updates (not camera motion) are what is measured, so a constant `snapped_zoom` / cluster radius keeps the p95 reflecting the marker-move rebuild cost, not zoom churn.
- Three stages timed **separately** (not fused): **CPU-build** = `build_marker_instances` (clustering + projection + centroid + stacking + instance build); **upload** = the `queue.write_buffer` staging call; **GPU-pass** = the marker render pass (timestamp bracket or CPU-poll fence). `upload` wraps only the staging call — the DMA flushes at the submit inside the GPU-pass timer.
- 120 warm-up frames discarded, then ≥240 measured frames; p95 and p99 computed manually (nearest-rank) from the sorted per-frame samples.

## A-priori gate

Ship-gate **CPU-build + cluster p95 ≤ 6.0 ms** (spec bar = `CLUSTER_CPU_BUDGET_MS` 4.0 + ~2.0 ms build/upload/GPU), inside the `INFRAME_BUDGET_MS` = 16.0 ms fused frame. Set **before** the bench ran. Only the `ship_gate_1k_20movers` workload is a release gate; the stress rows are informational and inform slot-map escalation, not shipping.

## Results

| Workload | N | Movers | CPU-build p95 | CPU-build p99 | Upload p95 | Upload p99 | GPU-pass p95 | GPU-pass p99 | Ship-gate verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ship_gate_1k_20movers` | 1000 | 20 | 0.2033 ms | 0.2589 ms | 0.0045 ms | 0.0047 ms | 0.0051 ms | 0.0051 ms | PASS |
| `stress_10k_20movers` | 10000 | 20 | 1.4626 ms | 1.6561 ms | 0.0083 ms | 0.0102 ms | 0.0072 ms | 0.0072 ms | — (informational) |
| `stress_1k_100pct` | 1000 | 1000 | 0.2356 ms | 0.2453 ms | 0.0082 ms | 0.0114 ms | 0.0051 ms | 0.0051 ms | — (informational) |
| `stress_10k_100pct` | 10000 | 10000 | 1.5641 ms | 1.6466 ms | 0.0088 ms | 0.0105 ms | 0.0328 ms | 0.0338 ms | — (informational) |

## Verdict

Ship-gate CPU-build + cluster p95 = **0.2033 ms** vs bar **6.0 ms** → **PASS**. The Conservative full-rebuild strategy **ships** at the ship-gate workload; no escalation (Conservative tune-ups / Classic slot-map) is indicated by this metric.

