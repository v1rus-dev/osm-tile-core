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
- [ ] T-7 — `marker-render` feature wiring + AC-26 gate + module scaffold
- [ ] T-8 — New `RenderCommand` variants + `markers_dirty` gate (AC-25)
- [ ] T-9 — Instanced marker pipeline + WGSL + SDF default points (AC-1,2,4,7,8)
- [ ] T-10 — Layer-stack z-order walk + per-marker zoom visibility (AC-5,27)
- [ ] T-11 — Criterion bench for marker-pass cost (AC-6) + harness hook

## Review
- Cycle 1 (performance-expert + architecture-expert): FAIL — 3 blockers (kind dropped, AC-5⨯AC-25 zoom rebuild, AC-6 vsync/timestamp), 5 major. All fixed in-place.
- Cycle 2: PASS from both (perf-expert verified wgpu-30 API names against source).
- Red-team (hostile implementer): 6 implementer gaps folded in — Marker lat/lon flat-field decision (map_state untouched), f32 world-pixel precision → z0 reference space, no windowless device → shared helper, layer-walk interim-is-the-form, markers×layers first-match-wins, concrete #[repr(C)] instance layout.
- Verdict: **PASS / approved**. Complexity 9 (critical) — pending user confirmation at the gate.

## Learnings
- T-1: 21 public config types in marker_style.rs; RgbaColor newtype ([r,g,b,a] u8, non-premultiplied sRGBA); added LabelPosition + ClusterSizeBucket as supporting closed types; MarkerAnimation::Move carries only duration+easing (target is Phase-4 runtime input). osm-renderer 40→58 tests; workspace --no-default-features 74→92.
- T-2: Marker = {id, lat, lon, options: MarkerOptions}; lat/lon stay FLAT pub f64 → map_state.rs production untouched (only test helper updated). Added MarkerLabel {text,placement,style} + RenderError::InvalidMarkerRotation. Mobile both-way mapping preserves kind (renderer-only options dropped on Marker→MobileMarker). Verified: no-default 95, desktop 103, mobile 18.
- T-3: MarkerLayer += {min_zoom, max_zoom, filter: MarkerFilter=All, cluster: Option<ClusterOptions>}; MapLayer derives intact (Clone+PartialEq hold since embedded enums are); sort_layers unchanged. osm-renderer 61 tests.
- T-4: MarkerStore (HashMap + selection HashSet + private generation:u64), bump-on-CHANGE (no-op mutators don't bump, real mutations always do) — tight AC-25 invariant. Wired into RenderState via markers()/markers_mut() (mirrors layers()). Rust-2024: `gen` is reserved, renamed locals. osm-renderer 72, workspace 106.
- T-5: StackingEntry{z_index,on_top,lat,id} + stacking_order() in marker_store.rs; latitude DESCENDING (higher lat → smaller screen-Y → drawn first, sits behind); total_cmp for stable NaN-free order; reverse() = top-most first (hit-test contract). osm-renderer 80.
- T-6: project_geo_to_screen() in camera.rs — convention independently matched to visible_tiles (NOT shared, to protect the 14 camera tests): scale 2^(zoom-lower_tile_zoom), (world-center)*scale+focal, rotation x'=x·cosθ-y·sinθ about focal, bearing-0 fast path. hit_test.rs = screen-space footprint reverse-scan (screen_rotation NOT applied to box — documented Phase-0 simplification). AC-3 test hand-derives expected pixel (bearing30°+insets, + bearing90° sign-pin). Camera suite 17 (14+3), osm-renderer 89. grep ndc/wgpu/vertex/shader in osm-renderer = 0 (only doc-comment mentions).
- MILESTONE: entire pure crate (T-1..T-6) done & green — osm-renderer 89, workspace --no-default 106, desktop 103, mobile 18. GPU half (T-7..T-11) next.
- NOTE: stale LSP diagnostics can appear mid-flight when running parallel implementation subagents on the pure crate — always re-verify with a real `cargo build`, not the diagnostic snapshot.
