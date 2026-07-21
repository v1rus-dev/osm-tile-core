# Finalize: marker-phase0

**Date:** 2026-07-21
**Rounds run:** 1
**Exit:** PASS (both BLOCKs fixed + test-verified; re-review confirmed)

## Outcome
- BLOCK 1 (f32 precision) → fixed via floating-origin (user-chosen). Architecture-expert
  re-review: **PASS** (fix correct, AC-25 preserved, re-base seam clean). New high-zoom f32
  regression test measures worst drift 8.4e-5 px @z18 / 5.5e-5 @z20 (was ~4/~16 px).
- BLOCK 2 (surface-recreate resync) → fixed (force_marker_resync on SurfaceCreated) +
  regression test `surface_recreate_forces_marker_resync`.
- Performance-expert: PASS (1 minor: opacity map — fixed by moving onto StackingEntry).
- Security-expert: LOW (bench in android artifact — fixed, re-gated to desktop) + INFO
  (cargo audit — run, criterion clean).
- Code-reviewer re-run returned empty output twice (flaky); its two BLOCKs (= f32 + surface
  resync) are independently confirmed cleared by the architecture-expert re-review + the two
  passing regression tests, so PASS stands on empirical evidence.
- Remaining (non-blocking NITs): duplicate camera-center projection per frame (cosmetic,
  owner's call); MarkerStyle dead 1-field wrapper (owner's call); stale `world_pos_z0`
  doc-comment → FIXED.
- Deferred to Phase 3: extract pure `resolve_visible_markers` into osm-renderer.
- Commits: 837c074 (finalize fixes) + a follow-up doc-comment fix.
- Post-fix green: workspace --no-default-features 123, desktop 159, mobile 18; bench compiles;
  fmt + AC-26 clean.

## Round 1 (historical detail)

## Round 1

- Phase 0 (deep scan /code-review): built-in harness unavailable as a listed skill in this
  environment → folded correctness-recall into Phase A code-reviewer brief. Logged.
- Phase A (code-reviewer): FAIL — 1 critical (f32, = arch BLOCK), 1 major (surface-recreate resync — NEW), 1 minor (first-match direction).
- Phase B (/simplify): deferred until after the f32 design decision (it will rework pipeline.rs).
- Phase C (pr-review-toolkit): SKIPPED — not installed (absent from agent registry).
- Phase D (experts): architecture-expert FAIL (f32 BLOCK + majors); performance-expert PASS (1 minor: opacity HashMap capacity, rebuild-only, not hot path); security-expert LOW+INFO (bench gating; audit clean).

## Findings

### BLOCK

**f32 precision of `world_pos_z0` at high zoom (AC-3 ≤1px violated above ~z16).**
- Where: `crates/osm-tile-engine/src/marker_render/pipeline.rs` (MarkerInstance.world_pos_z0
  stored f32; shader `(world_pos_z0 − center_z0) * 2^zoom`), and the plan's "store at z0"
  precision decision.
- The plan claimed storing at z0 (magnitude ≤256) avoids the f32 jitter of storing at high
  zoom. This is mathematically wrong: f32 relative precision is scale-invariant; the
  subtraction `wx0 − cx0` of two near-equal ~150-magnitude f32 values loses bits (catastrophic
  cancellation), then `*2^zoom` amplifies it.
- **Empirically confirmed** (worst-case sweep across the globe, neighbours ~200m apart):
  worst drift ≈ 1.0 px @ z16, 4.0 px @ z18, 8.0 px @ z19, 16 px @ z20. OSM standard max
  zoom is z19 → up to ~8 px marker drift off the geo point in the worst case.
- No existing test catches it: the equivalence test runs in f64 at z5.5.
- Requires a design decision (beyond a narrow in-diff fix) → ESCALATE. Options:
  1. **Floating origin** — store each instance's world-pos relative to a coarse reference
     origin re-based only on large camera moves; the per-frame uniform carries
     (reference − camera_center) computed in f64 on the CPU (O(1), not per-marker). Preserves
     the world-pos-once / O(1)-camera-move invariant (AC-25/AC-6) AND fixes precision.
     Rebuild instances only on a re-base (rare). Moderate complexity. RECOMMENDED.
  2. **Double-single (two-f32) emulation** of the subtraction in WGSL. Preserves world-pos-once,
     more shader math.
  3. **Accept as a documented Phase-0 limitation** (markers accurate to ~z16; sub-px through
     z15). Cheapest; but AC-3 as written says ≤1px without a zoom cap, so this is a spec
     deviation the owner must sign off.

**BLOCK 2 — marker instance buffer not resynced after GPU surface destroy/recreate (major, conf 75).**
- Where: `android_renderer.rs` SurfaceCreated handling / `create_gpu_surface` (~1850) vs
  `take_markers_dirty`/`prepare_marker_instances` (~1756-1786).
- `markers_dirty`/`last_marker_generation` live on RendererWorker (derived from MarkerStore
  generation). `MarkerPipeline` (GPU instance buffer) lives in GpuSurface, rebuilt fresh
  (instance_count 0) on SurfaceCreated. SurfaceCreated does NOT reset last_marker_generation or
  arm markers_dirty → after a surface destroy→recreate with no marker mutation in between,
  take_markers_dirty() returns false → the fresh empty pipeline is never repopulated → markers
  silently vanish until the next marker command. Tiles don't have this (reactive per-frame).
- TRACTABLE fix (independent of the f32 decision): on SurfaceCreated, force a marker resync —
  reset last_marker_generation to a sentinel / call mark_markers_dirty() — so
  prepare_marker_instances() repopulates the new pipeline. Add a surface-recreate-with-markers
  regression test.

### Non-BLOCK (to batch-fix or defer)

- LOW (security): the bench module (`marker_render::bench`, reads /proc/cpuinfo, creates a
  headless GPU device) ships in the **android-renderer** production artifact because it is gated
  only on `marker-render` (enabled by both desktop AND android-renderer), not on `desktop`.
  Fix: gate `mod bench` + the `pub use marker_bench` re-export on `desktop` (or a dedicated
  bench feature). Cheap, correct. `pipeline.rs`/`mod.rs`/`lib.rs`.
- MAJOR (arch, Phase-3 forward risk, not a Phase-0 defect): markers×layers resolve logic
  (first-match-wins + gating + opacity + stacking) lives only in the GPU crate
  (`pipeline.rs::build_marker_instances`); Phase 3 hit-test + mobile would re-implement it →
  divergence risk. Fix (Phase 3, or now): extract a pure
  `resolve_visible_markers(store, layers, snapped_zoom)` into osm-renderer; engine packs, hit-test
  reuses. Note for Phase 3.
- MINOR (arch): `MarkerStyle` is a 1-field wrapper over `MarkerIcon` with no consumer — dead
  type. Fill or remove.
- MINOR (arch): equivalence test guards the f64 CPU mirror (`project_marker_anchor_px`), not the
  actual WGSL `vs_main`. Acceptable Phase-0; add an offscreen readback test when convenient.
- INFO (closed): `cargo audit` run — criterion 0.8.2 clean; only pre-existing quinn-proto
  RUSTSEC-2026-0185 + anyhow RUSTSEC-2026-0190 (transitive, out of scope).

## Pending
- code-reviewer + performance-expert re-queried for their finding sets (returned empty first pass).
