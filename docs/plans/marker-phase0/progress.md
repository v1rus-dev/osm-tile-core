---
type: progress
slug: marker-phase0
plan: docs/plans/marker-phase0/plan.md
---

# Progress — Marker System Phase 0

## Tasks
- [x] T-1 — Public config value objects (`marker_style.rs`)
- [x] T-2 — `MarkerOptions` + breaking `Marker::new` refactor
- [x] T-3 — Fill `MarkerLayer` + preserve `MapLayer` derives
- [x] T-4 — `MarkerStore` + wire into `RenderState`
- [x] T-5 — Deterministic stacking-order key (AC-29)
- [x] T-6 — Pure geo→screen anchor transform + AC-3 regression
- [x] T-7 — `marker-render` feature wiring + AC-26 gate + module scaffold
- [x] T-8 — New `RenderCommand` variants + `markers_dirty` gate (AC-25)
- [x] T-9 — Instanced marker pipeline + WGSL + SDF default points (AC-1,2,4,7,8)
- [x] T-10 — Layer-stack z-order walk + per-marker zoom visibility (AC-5,27)
- [x] T-11 — Criterion bench for marker-pass cost (AC-6) + harness hook

## Review
- Cycle 1 (performance-expert + architecture-expert): FAIL — 3 blockers (kind dropped, AC-5⨯AC-25 zoom rebuild, AC-6 vsync/timestamp), 5 major. All fixed in-place.
- Cycle 2: PASS from both (perf-expert verified wgpu-30 API names against source).
- Red-team (hostile implementer): 6 implementer gaps folded in — Marker lat/lon flat-field decision (map_state untouched), f32 world-pixel precision → z0 reference space, no windowless device → shared helper, layer-walk interim-is-the-form, markers×layers first-match-wins, concrete #[repr(C)] instance layout.
- Verdict: **PASS / approved**. Complexity 9 (critical) — pending user confirmation at the gate.

## Finalize (quality gate)
- 4 reviewers (Phase A code-reviewer + Phase D architecture/performance/security; Phase C pr-review-toolkit not installed). Performance PASS; security clean (criterion audit clean, only pre-existing quinn-proto/anyhow transitive).
- 2 BLOCKs → fixed in one consolidated round:
  - CRITICAL f32 precision: z0-storage did NOT fix it (cast-to-f32-before-subtract + *2^zoom; empirically ~1px@z16→16px@z20). USER CHOSE floating-origin → per-instance rel_offset_z0=(world−R) in f64, uniform origin_minus_center=(R−center) in f64/frame, shader (rel+omc)*scale; R re-based on rebuild + when camera drifts >2^21px (rare, AC-25 preserved). New high-zoom f32 test: 8.4e-5px@z18, 5.5e-5@z20. Plan §Decisions corrected.
  - MAJOR surface-recreate resync: force_marker_resync() (arms dirty + last_gen=u64::MAX) in create_gpu_surface + test.
  - Also: security LOW (bench re-gated marker-render→desktop, out of android artifact); perf nit (opacity moved onto StackingEntry, dropped the HashMap+extra lookup).
- Deferred to Phase 3: extract pure resolve_visible_markers into osm-renderer (markers×layers logic only in GPU crate → hit-test/mobile would duplicate). Left as-is: MarkerStyle dead 1-field wrapper (owner decides).
- Post-fix green: no-default 123, desktop 159 (+2), mobile 18, bench compiles, fmt/AC-26 clean. Re-review of the 2 FAIL experts in flight.

## Learnings
- T-1: 21 public config types in marker_style.rs; RgbaColor newtype ([r,g,b,a] u8, non-premultiplied sRGBA); added LabelPosition + ClusterSizeBucket as supporting closed types; MarkerAnimation::Move carries only duration+easing (target is Phase-4 runtime input). osm-renderer 40→58 tests; workspace --no-default-features 74→92.
- T-2: Marker = {id, lat, lon, options: MarkerOptions}; lat/lon stay FLAT pub f64 → map_state.rs production untouched (only test helper updated). Added MarkerLabel {text,placement,style} + RenderError::InvalidMarkerRotation. Mobile both-way mapping preserves kind (renderer-only options dropped on Marker→MobileMarker). Verified: no-default 95, desktop 103, mobile 18.
- T-3: MarkerLayer += {min_zoom, max_zoom, filter: MarkerFilter=All, cluster: Option<ClusterOptions>}; MapLayer derives intact (Clone+PartialEq hold since embedded enums are); sort_layers unchanged. osm-renderer 61 tests.
- T-4: MarkerStore (HashMap + selection HashSet + private generation:u64), bump-on-CHANGE (no-op mutators don't bump, real mutations always do) — tight AC-25 invariant. Wired into RenderState via markers()/markers_mut() (mirrors layers()). Rust-2024: `gen` is reserved, renamed locals. osm-renderer 72, workspace 106.
- T-5: StackingEntry{z_index,on_top,lat,id} + stacking_order() in marker_store.rs; latitude DESCENDING (higher lat → smaller screen-Y → drawn first, sits behind); total_cmp for stable NaN-free order; reverse() = top-most first (hit-test contract). osm-renderer 80.
- T-6: project_geo_to_screen() in camera.rs — convention independently matched to visible_tiles (NOT shared, to protect the 14 camera tests): scale 2^(zoom-lower_tile_zoom), (world-center)*scale+focal, rotation x'=x·cosθ-y·sinθ about focal, bearing-0 fast path. hit_test.rs = screen-space footprint reverse-scan (screen_rotation NOT applied to box — documented Phase-0 simplification). AC-3 test hand-derives expected pixel (bearing30°+insets, + bearing90° sign-pin). Camera suite 17 (14+3), osm-renderer 89. grep ndc/wgpu/vertex/shader in osm-renderer = 0 (only doc-comment mentions).
- MILESTONE: entire pure crate (T-1..T-6) done & green — osm-renderer 89, workspace --no-default 106, desktop 103, mobile 18. Committed as 4d424b9 (+ a1a5ce8 fmt-hygiene of groundwork: a bare `cargo fmt` by a subagent reformatted groundwork files — split into its own commit).
- T-7: marker-render feature (= ["dep:wgpu","dep:log"]) ⊂ desktop & android-renderer, never mobile. Headless device helper create_headless_device(features) in marker_render/mod.rs (compatible_surface:None, returns None if no adapter → tests skip gracefully); wgpu-30 API verified vs source. AC-26 grep empty. engine lib 22→23.
- T-8: RenderCommand::{UpsertMarkers,SetMarkerLayer,Select} all #[cfg(feature=marker-render)] (both GPU builds, not mobile) + Debug arms + facade senders + worker arms. markers_dirty dual-armed: command-set (needed for SetMarkerLayer which doesn't bump store generation) + generation-delta (bypass-proof for direct markers_mut()). take_markers_dirty() consume method = the T-9 seam. engine lib 23→28, desktop 137, mobile 18.
- T-9 BLOCKER FOUND & FIXED (the riskiest coupling, exactly what the equivalence test was added to catch): project_geo_to_screen (T-6) rotated by (P) [[cos,-sin],[sin,cos]] — the INVERSE/coverage direction copied from visible_tiles — but tile content displays via ViewRotation = (V) [[cos,sin],[-sin,cos]] in pixel space (verified vs shipped tile_intersects_viewport culling, commit 673d98e). Forward world→screen must be (V). Fixed project_geo_to_screen to (V) + re-derived AC-3 tests (bearing-90 east point now maps UP/north (240,42), matching tiles); visible_tiles keeps (P) intentionally (screen→world coverage). osm-renderer stayed 89 green. LESSON: a forward transform must NOT copy the coverage/inverse rotation sign; cross-check pure-vs-engine transforms with an equivalence test, never trust internal self-consistency (AC-3 test had encoded the wrong direction and still "passed").
- T-9: marker_render/pipeline.rs (839L) — MarkerInstance repr-C size 96 (assert), MarkerUniform size 64, WGSL inline. world_pos_z0=project_to_world_pixels(point,0) (≤256); screen_offset=(pos_z0-center_z0)*2^zoom (NO 256 factor — already in z0 world size); rotation REUSES ViewRotation a,b,d,e (one impl); billboard quad in screen-space after rotation. AC-5 zoom-gate in vertex shader (degenerate quad). AC-25 marker_rebuild_count gated on take_markers_dirty (test: 8 idle frames→0, upsert→1, 8 more→1, select→2). AC-2 single draw_indexed verified on REAL headless GPU (adapter present) for N=1/5/1000. Icon→default-point fallback+warn. EQUIVALENCE TEST pure↔ViewRotation PASSES ≤1px @ bearing37°+insets (the fix worked). PREMULTIPLIED_ALPHA_BLENDING. engine lib 28→36.
- T-10: markers×layers first-match-wins = LOWEST-z_index-accepting-layer claims marker (documented, flippable); gating = visible + layer zoom-range + MarkerFilter.matches(kind,snapped_zoom); layer opacity→instance alpha; layer z_index→AC-29 stacking (higher-z paints on top). No-layers fallback = implicit default layer draws all (keeps T-9 behavior). AC-25 reconfirmed: snapped zoom sampled only at rebuild, camera/zoom change → 0 rebuilds. engine lib 36→43. OPEN: first-match direction (lowest-z-wins) not pinned by plan — revisit if user wants top-layer-wins.
- T-11: criterion 0.8.2 (dev-only, audit clean; AC-26 confirms it stays out of mobile graph). Bench = library harness marker_render/bench.rs (GPU internals pub(crate)) + benches/marker_pass.rs driver; offscreen 1920x1080, GPU TIMESTAMP_QUERY timing (RenderPassTimestampWrites, verified vs wgpu-30 source) + CPU poll(Wait) fallback; iter_custom + MANUAL p95 over sorted ≥240 samples (≥120 warmup). encode_timed always opens pass (0-marker baseline = fixed pass overhead). MARKER_COUNT env hook in desktop.rs. AGENTS.md line fixed. AC-6 MEASURED on RTX3070/i7-11700K/Arch/Vulkan: 1k=0.0082ms, 10k=0.0419ms, 10k-dense=0.1505ms p95 added — all PASS with huge headroom. Artifact docs/plans/marker-phase0/benchmark-results.md. engine lib 43→48.
- ALL 11 TASKS DONE. Integrated green: workspace --no-default 123, desktop 157, mobile 18, desktop+vector builds, android-renderer builds, fmt clean, AC-26 clean. Only pre-existing warning: apply_linear dead-code (vector-gated, dead on desktop-only). Pre-existing RUSTSEC (quinn-proto 2026-0185, anyhow 2026-0190) untouched, out of scope.
- NOTE: stale LSP diagnostics can appear mid-flight when running parallel implementation subagents on the pure crate — always re-verify with a real `cargo build`, not the diagnostic snapshot.
