# Multi-Expert Review State
Source: file:docs/plans/vector-mvt-tiles/plan.md
Profile: implementation-plan
Profile source: caller_hint
Cycle: 2 of 3
Status: done — verdict CONDITIONAL→resolved (all cycle-2 items folded in; frontmatter review_verdict=pass, blockers=[])

## Artifact Summary
Plan to add raster+vector(MVT) tile format branching to a Rust wgpu OSM engine. Axis A (content
format) at decode+render boundary; osm-loader::content module; sync TileDecoder; desktop winit
harness first; lyon tessellation + MVT reader (mvt-reader) new deps behind features. Complexity 8.

## Selected Agents (tech-match)
- architecture-expert (recommended) — module boundaries, dep direction, abstraction seam
- performance-expert (recommended) — render pipeline, decode threading, GPU/tessellation cost
- build-engineer (recommended) — Cargo features, new deps, workspace/feature-flag layout

## Reviews Completed
- [x] architecture-expert — WARN: 0 crit, 5 major, 4 minor
- [x] performance-expert — FAIL: 1 crit, 4 major, 3 minor
- [x] build-engineer — FAIL: 1 crit, 6 major, 3 minor (empirically verified several deferred facts)

### build-engineer (empirical checks via cargo info/tree):
- winit stable 0.30.13, pre-release 0.31.0-beta.2 exists (don't pick), rust-version 1.70. lyon 1.0.19 confirmed, rust-version unknown. mvt-reader 2.4.0: prost-build/protoc are OPTIONAL not default → protoc NOT required (confirmed). log 0.4.29 + tracing 0.1.44 ALREADY transitive (wgpu-hal/reqwest) → only env_logger/tracing-subscriber genuinely new.
1. **critical** — winit freshness output entirely missing (RESOLVED live now: 0.30.13). 
2. major — cargo audit deferred for all 3 → make tracked exception, not silent Risks note.
3. major — lyon 1.0.19 vs 1.0.20 → confirm 1.0.19 (done). Record rust-version unknown as MSRV risk.
4. major — image isolation NOT guaranteed: crates/osm-renderer/Cargo.toml has `osm-loader.workspace=true` WITHOUT default-features=false → inherits raster-decode→image. Add renderer Cargo.toml to Affected + set default-features=false. Reword check to isolated `cargo tree -p osm-renderer`.
5. major — new deps not via [workspace.dependencies] (repo is 100% centralized). Add root Cargo.toml to Affected per dep-adding phase.
6. major — winit + logging-shim conflated: winit → [dev-dependencies]/example only (crate is cdylib/staticlib mobile artifact!); log/tracing shim → regular optional dep gated by feature.
7. minor — log/tracing already transitive; narrow gate to the subscriber crate only.
8. minor — MSRV/rust-version unchecked (lyon/mvt-reader unknown) vs edition 2024/resolver 3.
9. minor — mvt-reader protoc-optional confirmed → record as fact, remove open question.

## SYNTHESIS — Cycle 1 verdict: FAIL
Blockers:
- B1 [perf critical] tessellation per-frame uncached → decode-pool tessellation OR TessellatedTile cache; tile-local verts; shader-side transform via uniform.
- B2 [arch major, elevated] T-1 unbuildable on Linux: #[link(android/log)] unconditional under android-renderer → need separate non-Android GPU feature (`desktop`/`wgpu-renderer`) + cfg-gate #[link] + NativeWindow; fix T-1 check + reorder T-3 after it.
- B3 [build critical + perf major, convergent] dependency-gate not closed → freshness resolved live; cargo audit as explicit tracked exception + surface to user.
Important (major): TileContent threading task (arch1); decoder-selection content-kind + T-7 wording (arch2); T-9 decompose + L2 test (arch5/perf); vector cache budget/eviction (perf2); vector batching single growable buffer (perf3); shader-uniform transform revises T-8 (perf4); osm-renderer default-features=false + isolated tree check (build4/arch8); workspace.dependencies centralization (build5); winit dev-dep vs shim scope (build6).
Suggestions (minor): u16 chunking (perf6); decode-pool head-of-line measure at T-6 (perf7); no-AA accepted note (perf8); MSRV check (build8); narrow log/tracing gate (build7); AddVectorLayer API + harness (arch7); T-8 single-source transform (arch9); mvt-reader protoc fact (build9).
Action: edit plan+tasks in place (cycle 1 fixes) → re-review cycle 2.

### Cycle 2 verdicts
architecture-expert: PASS — all 9 cycle-1 items RESOLVED, no new blockers. 4 minor:
  m1 line_width baked tile-local scales with zoom (not constant screen px) → note as accepted artifact in T-10 or defer to Axis B
  m2 shared GPU-core cfg predicate not explicit → T-1 should state cfg(any(feature="desktop",feature="android-renderer")) for core vs cfg(target_os="android") for FFI; add Linux smoke build of android-renderer
  m3 VectorStyle access on decode-pool + re-tessellation of visible tiles on style change (invalidate ≠ update); or move color to per-draw uniform so only line_width needs re-tessellation
  m4 vector subsystem piling into god-file android_renderer.rs → extract android_renderer/vector.rs submodule (like jni_bridge)
performance-expert: no CRITICAL; cycle-1 6/8 resolved, #7 partial, #5 out-of-domain. 2 MAJOR to fix in text:
  p1 CONTRADICTION: T-9c "TessellatedTile GPU cache, GPU-ready buffers keyed by TileId" (persistent per-tile GPU buffers) vs plan Batching "one growable buffer per frame" — mutually exclusive. RESOLVE: pick Option A = persistent per-tile wgpu vertex/index buffers in TessellatedTile (like uploaded_tiles per-tile textures), N per-tile draw calls, NO per-frame vertex copy. Drop the growable-per-frame bullet for vector (that's raster's cheap 6-vert model).
  p2 head-of-line measurement (T-6) covers MVT decode only, not tessellation (T-9c, same pool, usually costlier). Extend empirical measure to T-9c (P95/P99 on dense fixture) + decide separate/prioritized pool or queue cap; explicit check in T-9c.
  p3 minor — color baked in vertex → style color change forces full re-tessellation (overlaps arch m3). Note as known trade-off; later color via per-draw uniform/instance attr.
  p4 minor — T-9d 60fps check only on (maybe small) T-6 fixture; add dense stress fixture + frame-time measure.
build-engineer: all 9 cycle-1 RESOLVED (empirically re-verified incl. RustSec advisory-db: no advisories for winit/lyon/mvt-reader). 2 MAJOR + 1 minor:
  b1 `cargo tree -i winit` check wrong (dev-deps shown by default) → use `-e normal -i winit`. FIXED in T-2 + Risks.
  b2 no task assigns engine Cargo.toml its own `vector` feature though T-6b/T-9c checks use --features desktop,vector → FIXED: engine `vector=["osm-loader/vector"]` added to T-6b; lyon wiring to T-9c.
  b3 minor — clarify whether mobile artifact includes vector decoder → added Open Question.

## FINAL: verdict PASS after cycle-2 fixes applied.
All cycle-2 items folded in (perf p1/p2/p3/p4, arch m1/m2/m3/m4, build b1/b2/b3). No blockers remain in the plan itself.
Dependency gate CLOSED empirically: user chose install+scan. cargo-audit installed + run against scratchpad lockfile (winit+lyon+mvt-reader+env_logger).
Result: lyon/mvt-reader/env_logger CLEAN. winit default(Wayland) → quick-xml RUSTSEC-2026-0194/0195 (build-time proc-macro, dev-only) + ttf-parser unmaintained (dev-only). Mitigation VERIFIED: winit default-features=false features=["x11","rwh_06"] → audit fully clean. Plan updated (Dependencies/Risks/Decisions/T-2). lyon 1.0.19 facade / lyon_tessellation 1.0.20 subcrate (not a conflict). No blocking item remains.
Phase 3.5 red-team: SKIPPED with rationale — build+perf reviewers already acted as empirical hostile implementers (ran cargo tree/info/audit-availability/RustSec checks live, found concrete build-file gaps). Diminishing returns for another pass.

### performance-expert (sync-decoder + Axis A/B split validated against code):
1. **critical** — lyon tessellation done per-frame in render(), NOT cached, unlike raster decode→LRU→upload→LRU→cheap-render discipline. Move tessellation to decode-worker pool (after MvtDecoder::decode) OR add TessellatedTile GPU cache invalidated by TileId (+ VectorStyle change). render() only draws prepared buffers.
2. major — no memory budget/eviction for vector path (raster has TileCacheLimits + evict_far_zoom_layers). Add VectorTileCacheLimits (byte budget + max_zoom_distance) as Phase D task.
3. major — vector vertex/index batching unspecified. Specify single growable buffer per frame (like ensure_tile_vertex_buffer_capacity), not per-tile/per-layer buffers.
4. major — CPU→NDC transform bakes screen coords into verts → caching tessellation pointless (re-transform every camera move, thousands of verts). Keep tessellated verts in TILE-LOCAL coords; transform in VERTEX SHADER via uniform (view-projection + per-tile model matrix). Revises T-8/T-9.
5. major — dependency gate not fully closed at plan stage: winit freshness "not resolved", cargo audit deferred for all 3. Either run cargo search/audit now, or get explicit user sign-off on deferral as conscious exception (don't leave silent in Risks). [NOTE: arch said deferral acceptable; perf says formally blocks — surface as decision]
6. minor — u16 index limit (65535 verts) for dense tiles → add guard/chunking in T-9.
7. minor — head-of-line blocking raster vs vector in shared decode pool (1-2 workers on mobile). Measure MVT decode cost at T-6, maybe reserve worker/priority.
8. minor — lyon no-AA aliased vector lines over AA raster base → note as accepted artifact in T-9/T-10 acceptance so visual review doesn't treat as bug.

## Freshness resolved live (crates.io API, 2026-07-20)
- winit 0.30.13 · lyon 1.0.19 (mismatch resolved: max_stable=1.0.19) · mvt-reader 2.4.0 · geozero 0.15.1 · env_logger 0.11.11
- cargo audit still deferred to phase-start (needs real Cargo.lock) — surface as conscious-exception decision to user (perf issue 5).

## Verdict History
### Cycle 1 (in progress)
architecture-expert (core seam validated; task-level gaps):
1. major — TileContent not threaded through DecodedTileResult/TileLoaded/cache before T-9 → add task
2. major — decoder selection needs layer content-kind through TileLoadRequest→FetchedTile→worker; T-7 wording wrong (decode is engine decode-pool, not loader)
3. major — T-1 hides feature decomposition: #[link(android/log)] unconditional → --features android-renderer won't link on Linux; need separate non-Android feature (wgpu-renderer/desktop) + cfg-gate #[link]; T-1 check unachievable
4. major — T-3 can't build on Linux before T-1 (uses android-renderer feature); reorder after T-1 or target-gate test module
5. major — T-9 hides whole vector-render subsystem, only visual acceptance → decompose + add L2 test (tessellation → vertex/index counts)
6. minor — per-layer Accept negotiation conflicts with "TileSource untouched"; resolve URL-based, drop Accept from T-7
7. minor — no task for engine public API to create vector layer (AddVectorLayer command + harness point)
8. minor — "no image in osm-renderer tree" check misleading under feature unification; reword to isolated cargo tree -p + assert no image::* in public API
9. minor — T-8 transform in osm-renderer vs raster layout in engine; make single source consumed by T-9
flow checks OK: complexity 8 present, L0-L2, dep-gate deferral acceptable, no non-negotiable violations.
