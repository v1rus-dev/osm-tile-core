---
name: project-marker-subsystem-placement
description: Where the marker subsystem lives (pure vs GPU), the two-store risk, the rotation-transform duplication risk, and how markers integrate into the render loop.
metadata:
  type: project
---

Marker/annotation system spec: `docs/specs/2026-07-20-marker-system.md` (draft, desktop-first, full public API up front). Reviewed 2026-07-20.

**Layering (sound).** Pure model/hit-test/animation → `osm-renderer` (wgpu-free); GPU pass/atlas/text/SVG → `osm-tile-engine` behind feature `marker-render` (never ⊂ `mobile`). `IconSource`=bytes/path/id, `TextStyle`=plain data. AC-26 (`cargo tree` clean on mobile) is structurally satisfiable — nothing in osm-core/osm-loader/osm-renderer pulls wgpu/glyphon/resvg/etagere.

**Current state that shapes the design:**
- `RenderState` (osm-renderer/src/render_state.rs) holds `camera: MapCamera` (continuous float + bearing + pitch) + `RenderViewport` (with content insets) + `LayerStack`. NO markers today.
- `MapState` (osm-renderer/src/map_state.rs) holds markers + grid clustering keyed on `Viewport{bounds, integer-zoom}` — a DIFFERENT viewport model from RenderState. This is the mobile-facade path.
- `render()` in android_renderer.rs draws a SINGLE `TileFormat` per frame; it does NOT iterate the layer stack. No render-time z-order today (raster OR vector).
- `ViewRotation` is a PRIVATE engine struct (aspect-corrected NDC rotation about focal pivot). osm-renderer `position_tile`/`visible_tiles` produce UNROTATED screen px; rotation is applied later in NDC by the engine. A pure pixel-space rotation-about-focal already exists inline in `tile_intersects_viewport`.

**Key risks flagged (see review):**
- **Two marker stores / two public APIs:** MapState (data-out) vs RenderState (native). "Single SoT" claim only holds per-path. Undermines "API up front." → unify the consumer-facing mutation API in Phase 0.
- **Transform duplication:** rotation-about-focal in both engine `ViewRotation` and a future pure hit-test → divergence. → promote the pure pixel-space rotation to a shared osm-renderer primitive; ViewRotation becomes a thin NDC adapter. Ties to [[project_workspace_layout]].
- **`render_state.rs` missing from the spec's Affected Modules table** despite being the SoT change.
- **`Marker` positional `new` (6 args) won't scale** to anchor/icon/label/pinned/anim without breaking the constructor each phase → builder/config object in Phase 0.

**Why:** Owner wants one public marker API that survives phased (desktop-first, mobile-later) delivery without breaking.
**How to apply:** When implementing markers, enforce a single mutation API + a single shared projection/rotation primitive; treat MapState/RenderState as internal projections, not parallel public surfaces.
