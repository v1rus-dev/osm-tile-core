# Finalize: marker-phase2-clustering

**Date:** 2026-07-21
**Rounds run:** 1 (of 3 max)
**Exit:** PASS

## Rounds

### Round 1
- **Phase 0 (deep-scan, correctness recall, effort=xhigh — reason: >500 LOC multi-crate + new public API across modules):**
  1 CRITICAL found — **stale clusters when zooming OUT of the clustering band**. The AC-25 gate armed a rebuild only when clustering was active at the *new* snapped zoom, so an active→inactive crossing (e.g. snapped 16→17 with `cluster max_zoom=16`) never rebuilt; the buffer kept the zoom-16 cluster reps (built `min_zoom=0/max_zoom=MAX`, unconditionally shader-visible), so clusters persisted above the band and during pan, and absorbed individuals never reappeared (violates AC-14). T-7 test (d) missed it (clustering inactive at both ends). **FIXED** + regression test `cluster_zoom_out_of_band_causes_one_decluster_rebuild`. All other correctness categories (algorithm edges, DENSE_CELL_CAP fallback, 3×3 scan coverage, integer/shift overflow, GPU centroid units, lat-not-world-Y, size-bucket, selection exclusion, MapState refactor, hit-test restructure, build_marker_instances restructure) verified correct.
- **Phase A (code-reviewer):** PASS, 0 findings above threshold. Plan-conformance §1–§6 confirmed; crate-layering non-negotiable holds (no wgpu in osm-renderer); no dead public API for deferred features; render path panic-free. Two below-threshold notes (DENSE_CELL_CAP mirrored in bench.rs; `HitTarget` synthetic `id=min().unwrap_or(0)` theoretical collision on empty member_ids — no caller). Process note: new `clustering.rs` absent from the `git diff` artifact (untracked file) — reviewers read it from disk.
- **Phase B (/simplify):** effectively performed inline via the Phase D dedup fixes (is_clusterable helper, clusters_at predicate) + perf minors; no separate run needed.
- **Phase C (pr-review-toolkit):** skipped — not installed.
- **Phase D (experts): architecture + performance triggered.**
  - architecture: PASS, 0 critical / 2 major / 5 minor. Layering clean. M1 (predicate duplicated across crates) + M2/m5 (clusterable policy duplicated) FIXED via `MarkerLayer::clusters_at` + `Marker::is_clusterable`. Minors (config structs not `#[non_exhaustive]`; `stacking_order` now test-only; `count_text` inert; mobile hardwired Grid) — noted/deferred, no action.
  - performance: PASS-level, 1 major + minors + 1 needs-verification. MAJOR double-projection of singletons FIXED (reuse cached z0 via `instance_from_z0`). Minors FIXED (merged HashMaps, sort_unstable, preallocate pairs). NEEDS-VERIFICATION (multi-cell adjacent-dense worst case) **empirically refuted** — new `AdjacentDenseGrid` bench fixture, 10k p95 = 0.53 ms (< 4 ms), and geometrically shown unrealisable (density forces collapse → few seeds); clustering.rs untouched.
- **Final /check (whole workspace after all fixes):** PASS — `cargo test --workspace` 143 passed; desktop 71; mobile 18; `clippy --workspace --all-targets --all-features` 0 errors (7 known pre-existing warnings, none in clustering files); `fmt --all --check` clean; AC-26 `cargo tree` mobile graph free of wgpu/glyphon/etagere/resvg/usvg/tiny-skia.

## Remaining findings (not auto-fixed — non-BLOCK, for awareness)
| Severity | Category | Finding | File |
|---|---|---|---|
| NIT | consistency | `DENSE_CELL_CAP` mirrored as a separate const in bench.rs (drift risk) | marker_render/bench.rs |
| NIT | robustness | `HitTarget` synthetic `id = min().unwrap_or(0)` could collide with real id 0 on empty member_ids (no caller yet; Phase 3) | hit_test.rs |
| NIT | api-hygiene | growing config structs (`MarkerOptions`/`ClusterOptions`/`ClusterStyle`/`MarkerLayer`) not `#[non_exhaustive]` — new field is technically breaking (pre-1.0, internal consumers) | marker.rs, marker_style.rs, layer.rs |
| NIT | dead-ish | `stacking_order` now only used by its own tests (kept as public helper) | marker_store.rs |

## AC-18 empirical results (reference: i7-11700K / RTX 3070, Vulkan)
- CPU recompute Radial p95: uniform 10k **2.37 ms**, dense 10k **2.64 ms**, adjacent-dense 10k **0.53 ms** — all < 4 ms.
- In-frame (recompute + upload + render) 10k p95: **1.77 ms** — < 16 ms.

## Commits added during finalize
- none (all work uncommitted on branch add_clusters, per user; no PR opened).
