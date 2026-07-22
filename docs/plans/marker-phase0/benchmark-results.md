# Marker Phase 0 — AC-6 benchmark results

Added marker-pass cost (p95) at 1k / 10k default-point markers, measured on an **offscreen** render target (no window/vsync) along a scripted pan/zoom/rotate path. Regenerate with:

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

## Methodology

- Offscreen target: 1920×1080, format `Bgra8UnormSrgb`, own device/queue (no swapchain).
- Warm-up frames discarded: 120; measured frames per scenario: ≥240 (criterion `iter_custom` drives; p95 computed manually from the sorted sample vector).
- Timing brackets **only the marker render pass** (instance buffer built once per scenario; a camera-only move is a uniform write, no CPU rebuild — AC-25).
- `added-cost = p95(frame with N markers) − p95(frame with 0 markers)`, same timing method for both terms on the identical scripted path.
- Spatial distribution: **spread** = uniform grid over ±0.08° lat/lon (viewport-filling); **dense** = ±0.0015° packed cluster (overdraw sensitivity). Camera pans over the box, zoom 10–14, bearing 0–360°.

## Results

Baseline (0 markers) p95 pass overhead: **0.0000 ms** (subtracted from every added-cost).

| Scenario | Markers | Distribution | p95 frame | Added-cost (p95) | Budget | Verdict |
|---|---:|---|---:|---:|---:|---|
| `baseline_0` | 0 | spread | 0.0000 ms | — (baseline) | — | — |
| `spread_1k` | 1000 | spread | 0.0082 ms | 0.0082 ms | ≤0.3 ms | PASS |
| `spread_10k` | 10000 | spread | 0.0420 ms | 0.0420 ms | ≤2 ms | PASS |
| `dense_10k` | 10000 | dense | 0.1505 ms | 0.1505 ms | ≤2 ms (ref) | PASS |

The **dense** scenario shares the 10k count with `spread_10k` but packs all markers into a tiny area to stress fragment overdraw (no depth test; the SDF fragment runs per overlapping quad). Real dense-POI hotspots are thinned by clustering (Phase 2); this records overdraw sensitivity as a measured fact.

---

# Marker Phase 2 — AC-18 clustering benchmark results

Clustering recompute cost (p95). AC-18: a recompute of 10,000 points completes in **≤4 ms p95**, and no frame that recomputes clustering in-frame exceeds the **16 ms** budget. Regenerate with:

```
cargo bench -p osm-tile-engine --features desktop
```

## (1) CPU-only `clustering::cluster` recompute (Radial)

- Pure CPU: wall-clock `Instant` around the `cluster()` call (NO GPU / no `TIMESTAMP_QUERY`), radius = 60 px, `min_points = 2`, `algorithm = Radial`. Manual p95 over ≥240 samples after 120 warm-up recomputes.
- **uniform** = deterministic pseudo-random spread (~2 points / spatial-hash cell). **dense** = adversarial: a hotspot cell packed past `DENSE_CELL_CAP` (256) firing the cap fallback, plus a 0.75·radius grid whose pairs straddle the radius (greedy pairwise scans under genuine pressure). **adjacent-dense** = red-team worst case: a block of MANY *adjacent* cells each packed just UNDER the cap (245 pts) so the wholesale-bucket fast path never fires and every seed scans a full 3×3 ≈ 9·245 candidate neighbourhood. Runs on ANY machine — no GPU adapter required.

| Fixture | Points | p95 recompute | Budget | Verdict |
|---|---:|---:|---:|---|
| `uniform` | 1000 | 0.2276 ms | ≤4 ms | PASS |
| `uniform` | 10000 | 2.3680 ms | ≤4 ms | PASS |
| `dense` | 1000 | 0.1761 ms | ≤4 ms | PASS |
| `dense` | 10000 | 2.6421 ms | ≤4 ms | PASS |
| `adjacent-dense` | 1000 | 0.0468 ms | ≤4 ms | PASS |
| `adjacent-dense` | 10000 | 0.5275 ms | ≤4 ms | PASS |

## (2) In-frame recompute (clustering + build + upload + render pass)

- Full recompute timed INSIDE the frame: `build_marker_instances` (clustering + projection + centroid + stacking + instance build) + instance upload + uniform write + render pass, one wall-clock bracket fenced on GPU completion, every measured frame (a clustering-enabled layer over the marker set).

| Scenario | Markers | Distribution | p95 frame | Budget | Verdict |
|---|---:|---|---:|---:|---|
| `inframe_recompute` | 10000 | spread | 1.7666 ms | ≤16 ms | PASS |

