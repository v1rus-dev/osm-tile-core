---
name: project-marker-subsystem-placement
description: Where the marker subsystem lives (pure vs GPU), the two-store risk, the rotation-transform seam, and Phase-0 as-built architectural findings (f32 precision, layer-resolution seam).
metadata:
  type: project
---

Marker/annotation system spec: `docs/specs/2026-07-20-marker-system.md`; Phase-0 plan `docs/plans/marker-phase0/plan.md`. Phase-0 code reviewed as-built 2026-07-21 (`feature/markers`).

**Layering (sound, verified as-built).** Pure model/config/store/hit-test/transform → `osm-renderer` (grep-clean of wgpu/ndc/gpu/shader). GPU pass → `osm-tile-engine/src/marker_render/` (`mod.rs` headless device, `pipeline.rs` instanced pipeline+WGSL+SDF, `bench.rs`) behind leaf feature `marker-render` (⊂ desktop & android-renderer, never mobile; criterion dev-dep, bench gated desktop). AC-26 holds. `RenderState` (pure, in osm-renderer) owns the single `MarkerStore`; engine reads it → no layering breach. Command mirroring (`UpsertMarkers`/`SetMarkerLayer`/`Select`) + worker-side `markers_dirty` with a bypass-proof generation counter on `MarkerStore` = well-designed idle-cost gate (AC-25).

**Transform seam (sound + guarded, one caveat).** `project_geo_to_screen` (pure, pixel-space, rotation dir V) and the engine `ViewRotation` (NDC, aspect-corrected a,b,d,e) are provably the SAME rotation — the NDC aspect terms cancel back to the isotropic pixel rotation. Guarded by `marker_transform_matches_project_geo_to_screen` (engine test). CAVEAT: that test validates a **f64 CPU mirror** (`project_marker_anchor_px`) vs the pure fn at z5.5 — it does NOT exercise the actual WGSL nor f32 at high zoom.

**KEY AS-BUILT FINDINGS (durable):**
- **f32 high-zoom precision (BLOCK-level, theoretical — needs empirical high-zoom readback test).** The plan's headline decision — store `world_pos_z0` at zoom-0 (≤256 magnitude) and scale by `2^zoom` in-shader — does NOT improve f32 precision vs storing at current zoom. Relative precision is mantissa-bound (23 bits) and identical either way; quantizing `world_pos_z0` to f32 at magnitude ~256 then ×`2^zoom` amplifies the ULP. By calc: >1px drift above ~z16, tens of px by z20+ → fails AC-3 in the realistic POI (building-level z18-20) range. Real fix needs CPU-side f64 center subtraction / relative-to-origin (conflicts with world-pos-once/AC-25) or f32-pair emulation. No test catches it (equivalence test is f64 + z5.5).
- **Markers×layers resolution is engine-only (major).** `build_marker_instances` (pipeline.rs) does first-match-wins layer claim + filter/zoom/visible gating + opacity bake + AC-29 stacking — pure domain logic living in the GPU crate. `hit_test` (pure) takes pre-resolved `HitCandidate`s; Phase-3 wiring + the mobile data-out path will re-derive the SAME resolution → latent duplication/divergence (a marker drawn-but-not-hittable). Recommend extracting a pure `resolve_visible_markers(store,layers,zoom)->ordered list` in osm-renderer; engine only packs to `MarkerInstance`.
- **first-match-wins = lowest-z (minor).** Counterintuitive (a higher-z emphasis layer can't claim a marker a lower layer took); global-store + filter-layer model makes layer membership implicit. Document; consider highest-z.
- **`MarkerStyle` is a vestigial single-field wrapper** (`{icon: MarkerIcon}`) with no consumer (Marker/MarkerOptions carry `MarkerIcon` directly). Dead until it earns its place.
- **Two stores still coexist** (native `MarkerStore` in RenderState vs `MapState`'s own HashMap) — accepted Phase-0 deferral; unify on the Mobile phase.

**#[non_exhaustive] discipline (correct):** growing enums `IconSource`/`ClusterAlgorithm`/`MarkerAnimation` non_exhaustive; closed sets (`MarkerShape`/`NamedAnchor`/`AnchorPoint`/`MarkerIcon`/`FontWeight`/`LabelPosition`/`Easing`/`MarkerFilter`) exhaustive.

**Interim explicit marker-pass (clean deferral):** explicit step after tile/vector, `LoadOp::Load`, single submit, always-last (enforces Tile<Vector<Marker). Full data-driven walk deferred because `TileFormat` is renderer-lifetime-fixed. Does not corner Phase-1 (atlas/text pass = another explicit step).

Related: [[project-workspace-layout]]
