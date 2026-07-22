---
type: spec
slug: marker-system
date: 2026-07-20
status: approved
platform: [desktop, library]
surfaces: [api]
risk_areas: [perf-critical]
non_functional:
  sla: "60 fps target (≤16 ms frame); ≤10k markers must not push frame time over budget; 1k within measurement noise"
  a11y:
acceptance_criteria_ids: [AC-1, AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8, AC-9, AC-10, AC-11, AC-12, AC-13, AC-14, AC-15, AC-16, AC-17, AC-18, AC-19, AC-20, AC-21, AC-22, AC-23, AC-24, AC-25, AC-26, AC-27, AC-28, AC-29, AC-30]
design:
  figma:
  design_system:
---

# Spec: Marker / Annotation System

Date: 2026-07-20
Status: approved
Slug: marker-system

---

## Context and Motivation

`osm-tile-core` can render raster and vector map tiles natively (wgpu), but has **no way to draw markers/annotations** on the map — the data model (`Marker`, `MarkerCluster`, grid clustering) exists in `osm-renderer`, yet the renderer draws tiles only and the `MapLayer::Marker` slot is an empty shell. Consumers who want pins, POIs, labels, or clusters must render them in the host UI (MapLibre/MapKit), which only works when a platform map engine is present — the native `OsmMapView` / desktop surface gets nothing.

This spec defines a **complete, coherent public marker API** (familiar to MapLibre/Mapbox/Google Maps/MapKit/Leaflet users, adapted to this library's conventions) plus a **high-performance GPU rendering path** for it. The API is designed once, up front, so it does not break between implementation phases. The hard driver is scale: the engine must draw **5,000–10,000 markers with minimal frame impact and 1,000 markers with none** — this dictates instanced rendering + a shared texture atlas from day one. Implementation is **desktop-first**; the FFI/mobile path is a later phase (§Future Phases) but the API is shaped to be FFI-ready now.

## Acceptance Criteria

The feature is complete when ALL of the following are true. Each AC is tagged with the implementation phase that delivers it; the **public API types they exercise are all defined in Phase 0** even when the behavior lands later.

**Benchmark methodology (applies to every performance AC — AC-6, AC-18, AC-25, AC-30).** All performance numbers are measured with: **release build only**; a fixed **reference machine** whose CPU model, GPU model, OS, and wgpu backend are recorded verbatim in the committed benchmark output (a threshold is only meaningful against a named baseline); **≥100 discarded warm-up frames** (to populate the atlas + glyphon shaping caches) then **≥200 measured frames**; **p95** as the gating statistic (not mean); and a defined **"added cost" = (frame time with N markers) − (frame time with 0 markers) on an identical scripted camera path** (pan + zoom + rotate). Thresholds below are hard pass/fail against p95 on the reference machine.

**Phase 0 — Rendering foundation & performance**
- [ ] **AC-1** — Markers added to a `MarkerLayer` are drawn on the native surface at their geographic coordinate; a marker at a known lat/lon appears at the screen pixel predicted by the camera transform (within ≤1 px at bearing 0, zero insets).
- [ ] **AC-2** — All icon markers sharing one atlas are drawn in a **single instanced draw call** (one `draw_indexed(0..N)` with one atlas bind group per frame), verifiable via a render-pass debug assertion / GPU capture; the marker draw-call count stays 1 regardless of marker count. Adding markers does not add draw calls proportional to marker count.
- [ ] **AC-3** — Marker anchor placement stays glued to its geo point (≤1 px drift) under continuous-float zoom, pan, **bearing rotation about the focal pivot**, and non-zero content insets — i.e. it uses the same transform as `visible_tiles`/`ViewRotation`/`focal_px`. A regression test exercises a rotated + inset camera.
- [ ] **AC-4** — Markers are **billboard**: the icon quad stays screen-upright and screen-sized (constant device pixels across zoom levels) when the map bearing/zoom changes; the quad does not rotate or shear with the map. The anchor pixel offset and quad extent are applied in **screen space after** the rotation transform.
- [ ] **AC-5** — A marker with `min_zoom`/`max_zoom` set is visible only within that inclusive integer (snapped) zoom range and hidden outside it.
- [ ] **AC-6** — **Performance (empirical, benchmarked per the methodology above):** with 10,000 default-point markers visible, the added marker-pass cost is **≤2 ms p95** and total frame time stays ≤16 ms across the scripted pan/zoom/rotate path; with 1,000 markers the added cost is **≤0.3 ms p95**. Recorded in the committed benchmark output with the reference-machine spec.
- [ ] **AC-7** — A **default point marker** (no icon supplied) can be created programmatically with a configurable shape/color/size/stroke and renders through the same instanced path via a **procedural in-shader fill (SDF)** — with **no dependency on the Phase 1 rasterizer** (`resvg`/`tiny-skia`).
- [ ] **AC-8** — A marker's **anchor** is expressible as a normalized `[0,1]×[0,1]` point, as a named `Anchor` enum (`Center`/`Top`/`Bottom`/`Left`/`Right`/corners) resolving to normalized, and with an additional pixel offset; the anchored point is what touches the geo coordinate.

**Phase 1 — Customization, icons & text**
- [ ] **AC-9** — A custom **PNG** icon supplied as bytes (`IconSource`) is registered via `register_icon(&IconSource) -> IconId`, packed into the shared atlas, and rendered; multiple distinct icons render in the same instanced pass.
- [ ] **AC-10** — A custom **SVG** icon (bytes) is rasterized once at the target DPI and packed into the atlas identically to a PNG; re-rasterization does not occur per frame.
- [ ] **AC-11** — A marker can carry a **text label** positioned via a closed-set `LabelPlacement` enum (`Below`/`Above`/`Left`/`Right`/`Center`, default `Below`) plus an optional pixel offset, with per-label `TextStyle` (font family, size, weight, italic, color, letter spacing); the label can be shown/hidden independently of the icon.
- [ ] **AC-12** — Label typography honors a **host-supplied font**: font bytes registered at runtime are resolvable by family name; when a requested font/family is unavailable the label **degrades gracefully (skips or falls back) and never panics** (explicitly covering the cosmic-text "no default font" case).
- [ ] **AC-13** — A `MarkerLayer` carries **appearance/visibility rules**: `visible`, `opacity`, `z_index` (already in `LayerCommon`) plus a per-layer zoom range and a **declarative `MarkerFilter`** (see AC-28) that selects which markers are shown; toggling a layer's visibility shows/hides all its markers without removing them.
- [ ] **AC-30** — **Performance with labels (per the methodology above):** with 1,000 and 10,000 markers **each carrying a text label** (plus cluster-count labels where clustered), the added combined icon+text pass cost is measured and recorded, with a p95 budget set from the Phase 1 spike (label shaping/layout is the likely dominant cost and is benchmarked in isolation, not inferred from the icon-only number). **The concrete number from the spike is back-filled into this AC before Phase 1 is declared done** — it must not remain a soft/open threshold.

**Phase 2 — Clustering & pinning at scale**
- [x] **AC-14** — Clustering is configurable per layer with `cluster_radius_px`, `cluster_max_zoom`, and `min_points`; changing any recomputes clusters and updates rendering. *(delivered — per-layer `ClusterOptions` + `cluster_style`; dirty-driven recompute wired via AC-25-safe snapped-zoom trigger.)*
- [x] **AC-15** — Clustering algorithm is a **first-class selectable option** per layer (mirroring Google's pluggable algorithm): the `Grid` algorithm is implemented and selectable; a `Hierarchical` ("smart") algorithm is **either delivered or explicitly deferred per the Hierarchical-clustering Open Question**. A public `ClusterAlgorithm::Hierarchical` variant is exposed only if implemented (no dead public variant). *(delivered — smart algorithm shipped as `ClusterAlgorithm::Radial` (in-house greedy + world-pixel spatial-hash + `DENSE_CELL_CAP` fallback), made the **DEFAULT** — a user-requested deviation from the spec's "keep Grid default" because grid clusters visibly jump on zoom; `Grid` retained selectable. No dead `Hierarchical` variant added; `Radial` is the delivered smart variant.)*
- [~] **AC-16** — A cluster renders as a single marker: a configurable `ClusterStyle` icon backing (default-point style by default, optionally size-bucketed by member count) plus a **count** label via the text pass, positioned at the cluster centroid. *(**PARTIAL** — single SDF cluster marker with `ClusterStyle` backing (colour + size-by-count bucket) at the centroid delivered; the **count label** is deferred to Phase 1 (glyphon text pass not built). `ClusterStyle.count_text` is present but non-rendering.)*
- [~] **AC-17** — A marker flagged **`pinned` (notHidable)** is excluded from clustering and remains visible across all zoom levels (subject only to the map being in view), regardless of `min_zoom`/`max_zoom` and cluster settings. *(**PARTIAL** — exclusion from clustering (clause a) delivered: `pinned`/selected/`!clusterable` markers are removed from the clustering input; the **pinned-always-visible-across-all-zoom** clause (b) is deferred to Phase 3 (couples with AC-21 selection + the shader zoom gate). New per-marker `clusterable` opt-out flag delivered as public API.)*
- [x] **AC-18** — **Performance with clustering (per the methodology above):** clustering is recomputed only when the input set or snapped zoom changes (dirty-driven, never per frame); a recompute of 10,000 points completes in **≤4 ms p95** on the reference machine **and no frame during a recompute exceeds the 16 ms budget** (if the recompute cannot meet this synchronously, it runs off the render thread). The `Hierarchical` algorithm, if delivered, is benchmarked against this same bound (not assumed from the `Grid` result). *(delivered — **empirically PASS** on the reference machine (i7-11700K / RTX 3070): CPU `Radial` recompute 10k uniform 2.32 ms / adversarial-dense 2.50 ms p95; in-frame 10k 2.09 ms — all under 4 ms / 16 ms. Recompute is dirty-driven + snapped-zoom-gated (AC-25 preserved). See `docs/plans/marker-phase0/benchmark-results.md` Phase-2 section. §7 off-thread contingency NOT triggered.)*

**Phase 3 — Interaction**
- [ ] **AC-19** — A hit-test at a screen point returns the **top-most** marker (or cluster) — per the deterministic stacking order of AC-29 — whose rendered footprint (anchor + size + offset, resolved through the current transform incl. rotation & insets) contains that point, or none. The test is performed in screen space and does not use the geo inverse.
- [ ] **AC-20** — A tap/click on a marker enqueues a `MarkerEvent` carrying the `MarkerId` (and, for a cluster, its member ids) into a host-drained **event queue** (`take_marker_events() -> Vec<MarkerEvent>`); tapping empty map enqueues no marker event.
- [ ] **AC-21** — A marker can be **selected/deselected**; a selected marker gains **full `pinned` semantics** for the duration of selection (exempt from clustering **and** forced visible overriding `min_zoom`/`max_zoom`) and its selected state is queryable.

**Phase 4 — Animation, movement & tracking**
- [ ] **AC-22** — A marker can appear with a **fade** or **size+fade** animation over a configurable duration/easing; the animation runs via the render-loop tick and completes to the steady state.
- [ ] **AC-23** — A marker's position can be **animated** from A to B over a configurable duration/easing (movement), interpolated in projected (world-pixel) space; intermediate frames render at interpolated positions. Retargeting mid-flight (a new target set while moving) **replaces** the animation, starting from the current interpolated position; removing/hiding a marker mid-animation cancels and cleans up its animation state.
- [ ] **AC-24** — The camera can **track/follow** a specified marker: while tracking is on, the camera **recenters** on the marker's current (possibly animating) position each frame; a **user pan/zoom/rotate gesture stops tracking**; tracking can be started and stopped programmatically.
- [ ] **AC-25** — The marker instance buffer is rebuilt/uploaded only when a dedicated **`markers_dirty`** flag is set — by a marker-set/style/layer change or an active animation — **not** by `render_frame()` being invoked. When no such change is pending, a frame triggered by an unrelated source (e.g. background tile prefetch continuing after the camera settles) performs **zero** marker instance-buffer rebuilds/uploads, verified by an instrumentation counter/assertion. An active animation/tracking tick re-arms `mark_needs_render()` itself and introduces no independent timer/wakeup source.

**Cross-cutting**
- [ ] **AC-26** — The shipped **mobile cdylib/staticlib graph does not pull** `wgpu`, `glyphon`, `resvg`/`usvg`/`tiny-skia`, or `etagere`: a `mobile`-only build (no `android-renderer`) compiles without these in its dependency tree (verified via `cargo tree -e normal`), while the marker data model + clustering remain available to the mobile facade. *(standing gate — still holds after Phase 2: the new `clustering` module is pure/wgpu-free and `cargo tree -e normal --features mobile` shows none of these crates.)*
- [ ] **AC-27** — **Multiple `MarkerLayer`s** render simultaneously, are independently toggleable (visibility/opacity), and honor relative `z_index` ordering among themselves (and the `Tile < Vector < Marker` cross-type order).
- [ ] **AC-28** — The per-layer marker filter is a **declarative, `Clone + PartialEq` `MarkerFilter`** value (e.g. `All`, `ByKind(set)`, `ByZoom{min,max}`, `And`/`Or`/`Not`) — never a boxed closure — so `MarkerLayer`/`MapLayer` keep their existing `#[derive(Clone, PartialEq)]` and the filter is FFI-serializable.
- [ ] **AC-29** — Marker stacking order is **deterministic and stable frame-to-frame**: instances are ordered by (layer `z_index`, then `pinned`/selected drawn on top, then descending latitude / screen-Y à la Google, then `MarkerId` tiebreak); later instances paint on top (no depth test), and the **hit-test scans this exact order in reverse** so the visually top-most marker is the one returned (AC-19).

**Authoritative definition of done.** The implementing agent validates against this list before marking any task complete. ACs are delivered incrementally by phase; a phase is done when its ACs (plus AC-26, which holds at every phase) pass. **The AC-6/AC-18/AC-30 benchmarks re-run at the end of every phase that adds render work** (labels, clustering) — the Phase 0 headroom on bare icons is not the labeled/clustered workload consumers run.

## Prerequisites

| Prerequisite | Status | Owner | Notes |
|--------------|--------|-------|-------|
| Approve new dependencies through the plan-stage dependency gate (identity, latest stable, CVE scan, API study) | ⬜ Todo | Human + Agent | Candidates: `etagere`, `resvg`+`usvg`, `tiny-skia`, `glyphon`(+`cosmic-text`,`fontdb`), `supercluster`, `rstar`, and `criterion` (dev-dependency, for the benchmarks). Per `rules/dependencies.md`. |
| Run `cargo audit` (RUSTSEC/OSV) on all candidate crates | ⬜ Todo | Agent | Research could not run it; must close before any crate is added. |
| Bump `wgpu` 29 → 30 (decided) | ⬜ Todo | Agent | Decision made (owner). Before GPU work: produce the migration diff (`get_dependency_changes 29 → 30`), capture the existing-renderer baseline (row below), apply the bump, build-check tiles+vector unchanged. |
| Capture before-state baseline of the existing raster+vector renderer, re-verify after the wgpu bump | ⬜ Todo | Agent | The bump (and a possible glyphon-driven MSAA/format change) touches the working renderer. Capture a visual/behavioral baseline of current tile rendering before, re-verify 1:1 after. Per `rules/task-types.md` (tech migration). |
| Resolve `supercluster` crate identity | ⬜ Todo | Agent | Two `supercluster-rs` repos exist; confirm which is the published `supercluster` (v3.0.8) before depending. Only needed if `Hierarchical` (AC-15) is delivered. |
| Add `WebMercator` inverse (world-pixels → geo) to `osm-core` | ⬜ Todo | Agent (Phase 0/4) | Needed for **movement/tracking** (interpolate + recenter in world space) and optional tap→geo reporting to consumers. **Not** used by the AC-19 footprint hit-test, which is screen-space (see Technical Approach § Hit-testing). |
| Verify `glyphon` MSAA sample count + target texture format against the existing render pass | ⬜ Todo | Agent (Phase 1) | Research could not confirm glyphon's MSAA/format constraints. The text pass must share the marker pass's sample count / surface format; a mismatch forces either a resolve step or an MSAA config change on the existing renderer. Read `docs.rs/glyphon` `TextRenderer`/`Viewport` before implementing the text pass. |

## Affected Modules and Files

| Module / File | Change type | Notes |
|---------------|-------------|-------|
| `crates/osm-renderer/src/marker.rs` | Modified | Add `MarkerOptions` config struct (anchor, `MarkerIcon`, label + placement, `pinned`, min/max zoom, screen-space `rotation`, animation) and `Marker::new(id, GeoPoint, MarkerOptions) -> Result` — positional 3-arg `new` does not scale to ~10 fields (familiar MarkerOptions pattern). `MarkerIcon = Default(DefaultPointStyle) | Icon(IconId)`; `IconId` is a plain newtype defined here (no `image`/`wgpu`). Keep smart-constructor + `validate()`. |
| `crates/osm-renderer/src/style.rs` (or `marker_style.rs`) | **New** | Public config value objects, all plain data + `validate()`-guarded, all `Clone + PartialEq`: `MarkerOptions`, `MarkerStyle`, `DefaultPointStyle` (shape/color/size/stroke), `IconSource` (bytes/path/id — **never** `image`/`wgpu`), `IconId`, `MarkerIcon`, `Anchor` (+ normalized + pixel offset), `TextStyle` (family string/font-id, size, weight, italic, color RGBA, letter spacing), `LabelPlacement` (closed enum + offset), `MarkerFilter` (declarative enum — see AC-28), `ClusterOptions`, `ClusterAlgorithm`, `ClusterStyle`, `MarkerAnimation`/easing descriptors. |
| `crates/osm-renderer/src/layer.rs` | Modified | Fill `MarkerLayer`: appearance/visibility rules, per-layer zoom range, declarative `MarkerFilter`, per-layer `ClusterOptions`. **Filter is a `Clone + PartialEq` enum, not a closure**, preserving `MapLayer`'s existing derives. Preserve `Tile < Vector < Marker` z-order and support multiple coexisting marker layers (AC-27). |
| `crates/osm-renderer/src/map_state.rs` | Modified | Clustering: make recompute dirty-driven (input/zoom change), add algorithm selection, `pinned` exemption, `min_points`. |
| `crates/osm-renderer/src/marker_store.rs` | **New** | The single marker-store type + mutation API (upsert/remove/clear/selection), used by BOTH render paths. Native path: owned by `RenderState`. Deferred mobile data-out path: owned by the facade's `MapState`. One type ⇒ one public API (resolves the two-store concern). |
| `crates/osm-renderer/src/hit_test.rs` | **New** | Pure screen-space hit-test `hit_test(footprints, camera, viewport, screen_pt) -> Option<HitTarget>`, resolving footprints through the shared transform (rotation + insets), scanning the AC-29 order in reverse. No GPU, no geo inverse. Optional `rstar` index only if a 10k scan is measured too slow. |
| `crates/osm-renderer/src/animation.rs` | **New** | Time-driven interpolation primitives (fade, size, position lerp, easing) + `tick(elapsed) -> bool` (returns whether any animation is still active, to drive `markers_dirty` + `needs_render` re-arm). Pure; time injected. Retarget = replace; cleanup on removal. |
| `crates/osm-renderer/src/camera.rs` | Modified | Host the **canonical** geo↔screen + rotation-about-`focal_px` + inset transform as the single source of truth (used by hit-test AND consumed by the engine to build its NDC `ViewRotation` matrix — no parallel reimplementation). Add camera-follow-marker recenter + gesture-cancels-tracking. |
| `crates/osm-renderer/src/error.rs` | Modified | Extend `RenderError` (reuse `InvalidMarkerZoomRange`/`InvalidClusterRadius`; add icon/text/anim validation variants). |
| `crates/osm-renderer/src/lib.rs` | Modified | Centralized re-exports of new public types. |
| `crates/osm-tile-engine/src/android_renderer.rs` (incl. `RenderState`) | Modified | Marker GPU pass **inside** `GpuSurface::render` after tile/vector passes (`LoadOp::Load`), before overlay/submit; **new** net z-order layer-walk dispatching per `MapLayer` variant (today `render()` draws a single `TileFormat`/frame — this loop does not exist yet). New `RenderCommand::{UpsertMarkers, SetMarkerLayer, RegisterIcon, HitTest, Select, TrackMarker}` mirroring `SetCamera`; marker store added to `RenderState` (single source of truth on the native path). New `markers_dirty` flag gating instance rebuild/upload (distinct from `needs_render`). New worker→host `MarkerEvent` queue drained by `take_marker_events()`. `ViewRotation` is built from the shared `osm-renderer` transform, not reimplemented. |
| `crates/osm-tile-engine/src/marker_render/` | **New (feature `marker-render`)** | Instanced marker pipeline + WGSL; icon atlas (`etagere`); PNG decode (reuse `image` via loader) + SVG rasterize (`resvg`/`usvg`/`tiny-skia`) into atlas; text pass (`glyphon`) + `fontdb` font registry with graceful fallback. |
| `crates/osm-tile-engine/Cargo.toml` | Modified | `glyphon`/`resvg`/`usvg`/`tiny-skia`/`etagere` as **optional** deps behind new feature `marker-render`; `marker-render` ⊂ `desktop` and ⊂ `android-renderer`; **never** ⊂ `mobile`. |
| `crates/osm-core/src/projection.rs` | Modified | Add `WebMercator` inverse (world-pixels → geo). |
| `crates/osm-tile-engine/examples/desktop.rs` | Modified | Demo + benchmark harness: spawn 1k/10k markers, measure marker-pass frame cost (AC-6/AC-18). |
| `benches/` (workspace) | **New** | Criterion benchmark for marker-pass cost and clustering recompute at 1k/10k. |
| `AGENTS.md` | Modified | Correct the "native GPU rendering can live in osm-renderer later" line — GPU stays in engine. |
| `docs/mobile.md` | Modified (Future Phase) | Document both marker paths (data-out world vs native `OsmMapView` world). |

Key integration points:
- `GpuSurface::render` (`android_renderer.rs`) — the single place all wgpu passes share device/queue/encoder; the marker pass must live here.
- `MapCamera` / `RenderViewport` / `focal_px` / `visible_tiles` and the canonical geo↔screen + rotation-about-`focal_px` math (`osm-renderer/camera.rs`) — the pure transform every marker anchor and every hit-test must use. The NDC `ViewRotation` matrix stays in the engine (`android_renderer.rs`) and is **derived from** this pure math — the pure crate never gains an NDC/GPU-facing type.
- `MapLayer::Marker` + `sort_layers` (`layer.rs`) — the z-order contract the render loop must start honoring.
- `MapProjection::WebMercator.project_to_world_pixels` (`osm-core`) — the geo→world primitive; its inverse must be added.

## Technical Approach

**Layering (locked by architecture review).** The subsystem splits along the existing pure/GPU boundary:
- **`osm-renderer` (pure, wgpu-free):** all public config/model types, clustering, hit-testing, animation math, camera integration. This keeps the whole marker *contract* usable by the mobile facade over UniFFI **without** dragging in any renderer dependency. `IconSource` carries **bytes/path/id**, `TextStyle` carries **plain data** — never decoded image or glyphon/font types (same rule already applied to `RasterTile`).
- **`osm-tile-engine` (GPU, feature `marker-render`):** the instanced draw pass, icon atlas, SVG rasterization, and text pass — everything that needs `wgpu`. Gated so it is compiled into `desktop`/`android-renderer` but never into a `mobile`-only build.

**Rendering (the performance backbone).** One instanced pipeline draws every icon marker: a unit-quad vertex buffer (step_mode `Vertex`) + a per-instance buffer (step_mode `Instance`) holding `{world_pixel_position, size_px, atlas_uv_rect, color/tint, anchor_norm, pixel_offset, screen_rotation, alpha}`, issued as a single `draw_indexed(0..N)` against one atlas bind group. **The instance buffer stores each marker's WORLD-pixel position once** (from `project_to_world_pixels`); the **vertex shader** applies the per-frame camera transform (center-world, zoom scale, `focal` pivot, and the NDC `ViewRotation` matrix) via a small uniform — exactly the pattern the existing **vector-tile** path already uses (`TileTransform` + rotation bind group). Consequence: **pan/zoom/rotate is one uniform update, not a CPU rebuild** — the instance buffer is only rebuilt/re-uploaded when a `markers_dirty` change occurs (marker set/style/layer change, or an active animation), never merely because the camera moved or `render_frame()` fired for an unrelated reason (protects AC-25/AC-6). All distinct icons live in one **`etagere` shelf-packed atlas texture** → one bind group, no per-icon draw/bind churn; each `Marker` references its packed rect by the `IconId` returned from `register_icon(&IconSource)`. Default-point markers (AC-7) carry no atlas rect — they are drawn by a **procedural SDF fill in the marker fragment shader** (shape/color/size/stroke from `DefaultPointStyle`), so Phase 0 has no dependency on the Phase 1 rasterizer. PNG icons decode via the existing `image` path (loader isolation); SVG icons parse with `usvg` and rasterize once with `tiny-skia`/`resvg` to an RGBA pixmap uploaded into the atlas and cached (never re-rasterized per frame). The atlas is a fixed max-size texture; icons pack on demand, and on exhaustion the strategy is repack-or-grow up to the device max (`etagere` growth not doc-confirmed — verified at implementation, falling back to a full repack; the Phase 0/1 spike **measures the repack cost** and either documents it as an accepted one-time hitch with a number or makes it amortized/async off the render thread). A marker that still cannot be packed at the device max **falls back to the default-point marker + logs** (never invisible, never panics). Markers are **billboard**: the anchor world-position is transformed through the full camera transform including `ViewRotation` about `focal_px`; the anchor normalized point, the pixel offset, the `screen_rotation`, and the quad extent are then applied in **screen space after** rotation (so a pin's tip-down offset always points down on screen regardless of map bearing, and `size_px` is constant device pixels across zoom). Optional per-marker `screen_rotation` supports heading/direction icons without rotating with the map (`flat=true` remains out of scope).

**Text labels.** A separate **`glyphon`** pass (cosmic-text + its own etagere glyph atlas) composes into the existing render pass (middleware pattern) after icons. Per-label style comes from `TextStyle` mapped onto `cosmic_text::Attrs` (family, weight, style, color, letter spacing). Fonts are registered into a `fontdb`-backed `FontSystem` at runtime from host-provided bytes; family lookup resolves by name with a **graceful fallback / skip** when absent — the "no default font" panic path (fatal on Android) is explicitly guarded. Halo/outline for labels over busy tiles is **out of scope** for now (not built into glyphon; would need SDF or a dilate pass).

**Layer-stack integration (net-new work).** Today `GpuSurface::render` draws a single `TileFormat` per frame and does **not** iterate the layer stack — the z-order dispatch is new, not a modification of an existing loop. `render()` will iterate `state.layers()` in z-order and dispatch per `MapLayer` variant (`Tile`→raster pass, `Vector`→vector pass, `Marker`→marker pass), all sharing one encoder and ending in the single `queue.submit`. Acceptable interim within Phase 0: add the marker pass as an explicit step after the tile/vector passes, then generalize to the full data-driven layer-walk (the target clean form) — either way the `Tile < Vector < Marker` z-order and multiple coexisting marker layers (AC-27) must hold.

**Marker state on the native path (single source of truth).** The marker-store TYPE and its mutation API are defined **once** in `osm-renderer` (`marker_store.rs`) and used by both render paths, so there is one public API, not two. On the native (desktop-first) path the store lives in the worker's `RenderState`, fed by new `RenderCommand`s (`UpsertMarkers`/`SetMarkerLayer`/`RegisterIcon`/`Select`/`TrackMarker`) mirroring `SetCamera`. The deferred mobile data-out path keeps the store in the facade's `MapState` — same type, different owner. Only one owner is live per render path; desktop-first implements the `RenderState` owner.

**Stacking order (single definition, AC-29).** Instances are sorted by a deterministic key: layer `z_index` asc → `pinned`/selected last (on top) → descending latitude (screen-Y, Google-style) → `MarkerId`. No depth test; later instances paint over earlier. The order is stable frame-to-frame (required for dirty-region uploads) and is the exact order the hit-test scans in reverse, so "top-most rendered" == "hit-test result".

**Clustering.** Keep the existing world-pixel grid clustering but make it **dirty-driven**: recompute only when the marker set or the snapped integer zoom changes, cache, never per frame. `ClusterOptions` exposes `radius`/`max_zoom`/`min_points`; `ClusterAlgorithm` selects `Grid` (default, implemented) or `Hierarchical`. Grid is a cheap O(n) hashmap pass, well-suited to recompute-per-zoom-step. `Hierarchical` is evaluated in a Phase 2 spike against the `supercluster` crate (identity + CVE gate first) and **must pass the same AC-18 ≤4 ms/10k bar for its own recompute-on-zoom-change cost** (supercluster is build-once/query-many by design — a full rebuild per zoom step may be far costlier than Grid's per-call cost); if it fails, it is implemented in-house or deferred (Open Questions), and the public `Hierarchical` variant is exposed only if delivered. If a recompute cannot meet the bar synchronously, it runs **off the render thread** and the render uses the last good result until it completes (never stalls a frame); a new dirty trigger arriving while a recompute is in flight **supersedes/cancels it (coalesce to the latest input+zoom)** rather than queuing, so rapid zoom gestures cannot build an unbounded backlog. `pinned`/selected markers are removed from the clustering input entirely. A cluster's visual is a `ClusterStyle` (default-point backing, optional count-bucketed size) + a count label.

**Hit-testing.** A tap runs a **screen-space scan over the hit-testable marker set** in reverse stacking order (AC-29), testing each footprint (anchor + size + offset through the shared transform) and returning the first hit. It is a rare, one-shot event, so even a linear scan of the full visible set (up to the 10k target) stays cheap in Rust (sub-millisecond) — this is **benchmarked, not assumed to be small**; an `rstar` R-tree is added only if that benchmark says so. The scan is entirely screen-space and does **not** use the geo inverse (the inverse serves movement/tracking + optional tap→geo reporting only). On the native path the hit-test executes on the worker against `RenderState` (via a `HitTest` command) and its result is delivered as a `MarkerEvent` on the same queue as taps — no cross-thread lock on `RenderState`.

**Interaction & events.** Marker taps, hit-test results, and selection changes are delivered host-ward through a worker→host **event queue** drained by `take_marker_events() -> Vec<MarkerEvent>` (poll model, UniFFI-friendly and consistent with the existing one-directional `RenderCommand` queue) — not a boxed callback across the FFI boundary. Selection is stored on the marker store; a selected marker gains full `pinned` semantics (AC-21) until deselected.

**Animation.** A render-loop **tick(elapsed)** advances per-marker animation state (fade alpha, size factor, position lerp with easing); it touches only markers with active animations, sets `markers_dirty` so the instance buffer is updated via dirty-region writes for exactly those slots, and **re-arms `mark_needs_render()`** while any animation is active (using the worker's existing `recv_timeout` pacing — no new timer/wakeup source). Retargeting a move mid-flight replaces the animation from the current interpolated position; removing/hiding a marker cancels and frees its animation state. When nothing animates and no marker-set change is pending, the tick returns "inactive", `markers_dirty` stays clear, and the marker pass performs zero rebuilds/uploads even on frames fired by unrelated triggers (AC-25). Camera-follow recenters the camera on the tracked marker's current position each frame while tracking is on; any user pan/zoom/rotate gesture stops tracking.

**Error handling.** All new public constructors follow `new(...) -> Result<Self, RenderError>` calling `validate()`; validation errors extend `RenderError` (reusing `InvalidMarkerZoomRange`/`InvalidClusterRadius`). Runtime asset failures (bad PNG/SVG bytes, atlas exhaustion, missing font) **degrade and log** rather than panic.

## Technical Constraints

- **Crate layering is non-negotiable:** no `wgpu`/`glyphon`/`resvg`/`etagere` in `osm-renderer`, `osm-loader`, or `osm-core`. All GPU/asset-rasterization deps live in `osm-tile-engine` behind `marker-render`.
- **FFI-ready plain-data types:** `IconSource` = bytes/path/id; `TextStyle` = plain fields. No decoded-image, font-handle, or GPU types in any type reachable from the mobile facade.
- **Feature-gating:** `marker-render` ⊂ `desktop` and ⊂ `android-renderer`, never ⊂ `mobile`; `default = []` unchanged. AC-26 (`cargo tree` clean on mobile-only) is a standing gate.
- **No new dependency without approval** via the plan-stage gate + `cargo audit` (per `rules/dependencies.md`).
- **Transform fidelity (single implementation):** the geo↔screen + rotation-about-`focal_px` + content-inset math lives **once** in `osm-renderer`; hit-testing uses it directly and the engine's NDC `ViewRotation` is derived from it — no parallel reimplementation across the crate boundary. This is the single riskiest correctness coupling — a dedicated rotated+inset regression test is mandatory (AC-3).
- **Instance transform on the GPU:** store world-pixel position once; apply the camera transform per-frame in the shader via a uniform (vector-tile-path pattern). CPU must **not** re-project/rebuild the instance buffer on camera-only changes.
- **`markers_dirty` gates all instance rebuild/upload** — a flag distinct from `needs_render` and set only by marker/animation changes (AC-25).
- **Billboard, screen-upright, screen-pixel-constant size**; optional per-marker screen-space `rotation` is allowed (heading icons). No rotate-**with**-map (`flat=true`) and no zoom-proportional icon scaling in this spec.
- **Declarative `MarkerFilter`** (`Clone + PartialEq` enum) — never a boxed closure — to preserve `MapLayer`'s derives.
- **Events via a poll queue** (`take_marker_events()`), not FFI callbacks.
- **Continuous float zoom** for placement/scaling; **integer snapped zoom** for visibility thresholds and clustering (matches existing `docs/mobile.md` policy).
- **Never panic on runtime asset/font failure** — degrade + log (esp. the Android no-font case).
- **Minimal diff** to the existing renderer: add the marker pass and layer-walk without restructuring the tile/vector paths beyond what integration requires.
- **Performance is an acceptance criterion, proven empirically** (AC-6/AC-18) — a benchmark, not an argument.

## Decisions Made

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Design scope | Full public API up front, phased implementation | Owner requirement — avoid breaking the public contract between phases. |
| Implementation order | Desktop-first; mobile FFI/native-render deferred | Owner ("когда будем делать клиенты под мобилку"); faster iteration via the desktop harness. |
| wgpu version | Bump 29 → 30 | Owner decision. Text stack (glyphon 0.12 / wgpu_text 30) tracks wgpu 30; staying on 29 would force an unmaintained/lagging text stack. Requires the migration diff + before-state baseline of the existing renderer + build check (see Prerequisites). |
| Rendering technique | Single instanced draw + shared `etagere` atlas | Only approach that meets 5–10k markers with minimal frame impact. |
| Text stack | `glyphon` (cosmic-text) as a separate pass | Purpose-built for wgpu; per-run `Attrs` map directly onto platform typography; runtime font loading via `fontdb`. |
| SVG | `resvg`/`usvg`/`tiny-skia`, rasterize-once into atlas | Pure-Rust, no native code; treated like a PNG after rasterization. |
| Anchor representation | Normalized `[0,1]` + pixel offset + `Anchor` enum | Superset of Google (normalized), Leaflet (pixel), MapLibre (enum); most flexible & familiar. |
| Marker orientation | Billboard (upright, screen-sized) | Matches map-pin expectation and Google `flat=false` default. |
| Crate placement | Model/hit-test/animation → `osm-renderer`; GPU/atlas/text/SVG → `osm-tile-engine` | Architecture review: keeps mobile graph wgpu-free; GPU shares one `GpuSurface`. |
| Marker pass insertion | First-class pass inside `render()` + layer-stack walk; NOT `FrameOverlay` | `FrameOverlay` is `#[cfg(not(android))]` and always-last — cannot render markers on Android or honor z-order. |
| Native marker state | New `RenderCommand::UpsertMarkers`/`SetMarkerLayer`; markers in `RenderState` | Mirrors existing command-driven `SetCamera`; single source of truth for render + hit-test. |
| Mobile rendering story | Option C (per render path) — deferred | Native render only on `OsmMapView`; MapLibre/MapKit apps keep data-out. A-only regresses MapLibre; B-only leaves native view markerless. |
| Clustering recompute | Dirty-driven (set/zoom change), cached | Per-frame clustering of 10k would blow the frame budget. |
| Clustering algorithm | `Grid` default + selectable `Hierarchical` ("smart") | Mirrors Google's pluggable-algorithm familiarity; grid already exists. |
| Hit-testing | Screen-space scan in reverse stacking order; `rstar` only if a 10k-scan benchmark demands it | Taps are one-shot/rare; a 10k linear scan is sub-ms in Rust; screen-space avoids the geo inverse. |
| Pinned / selected | `pinned` exempts from clustering + forces visible over min/max zoom; selection ⇒ full pinned semantics while selected | Matches Google `collisionBehavior.REQUIRED` / MapKit `displayPriority.required`. |
| Per-marker min/max zoom | Kept (already in model) as a differentiator | Popular libs mostly gate at layer level; per-feature is our specific. |
| Instance transform | World-pixel position stored once; camera applied per-frame in shader (uniform) | Keeps pan/zoom/rotate at O(1) uniform update, not O(N) CPU rebuild — required for AC-6/AC-25 at 10k. |
| Idle-cost gate | Dedicated `markers_dirty` flag, separate from `needs_render` | `render_frame()` already fires on unrelated tile events; only a marker-scoped dirty flag makes "zero idle cost" real. |
| Marker constructor | `MarkerOptions` struct + `Marker::new(id, GeoPoint, options)` | A 10-field positional constructor doesn't scale; matches MapLibre/Google `MarkerOptions`. |
| Marker filter | Declarative `MarkerFilter` enum (`Clone + PartialEq`) | A boxed closure breaks `MapLayer`'s existing derives and isn't FFI-serializable. |
| Label placement | Closed `LabelPlacement` enum + pixel offset, default `Below` | Enumerable/testable set; mirrors the anchor approach. |
| Default-point rendering | Procedural SDF in the marker fragment shader | Renders in Phase 0 with no dependency on the Phase 1 SVG rasterizer. |
| Icon reference | `register_icon(&IconSource) -> IconId`; `Marker` holds `IconId` | Clean seam: `osm-renderer` stays wgpu/atlas-free; engine owns packing. |
| Cluster visual | `ClusterStyle` (default-point backing, optional count-bucketed size) + count label | Familiar (Leaflet/Google) and reuses the icon + text passes. |
| Screen-space marker rotation | Optional per-marker `rotation` (billboard, not map-locked) | Heading/direction icons are a common need; `flat=true` (rotate with map) stays out of scope. |
| Camera-follow vs gesture | Tracking recenters each frame; a user gesture stops tracking | Standard map-SDK behavior; avoids the camera fighting the user. |
| Event delivery | Poll queue `take_marker_events()` | UniFFI-friendly; consistent with the existing one-directional command queue. |
| Benchmark methodology | Release, reference-HW recorded, warm-up + p95, "added cost" = frame(N)−frame(0) | Bare thresholds on an unnamed machine aren't reproducible or falsifiable. |

## Out of Scope

- **Mobile FFI (UniFFI/JNI) bindings and native mobile marker rendering** — *(owner: same, target: Future Phase — Mobile)*. API is shaped to support it; not implemented here.
- **Text halo/outline, MSDF text/icons** — *(target: future spec)*. glyphon has no built-in halo; deferred pending an SDF spike.
- **Spiderfy / decluttering of coincident markers at max zoom** (Leaflet markercluster feature) — *(target: future spec)*.
- **Popups / callouts / info windows** attached to markers — separate concern, not in this spec.
- **Arbitrary host-supplied per-marker views** (Android `View` / SwiftUI) on the native path — impossible without a platform map engine; such apps stay in the data-out world.
- **Rotate-with-map markers (`flat=true`), 3D/pitch marker placement** — billboard only (though per-marker screen-space rotation IS in scope, AC-4); pitch is unused in the camera.
- **Zoom-proportional icon scaling** (icons that grow/shrink with zoom like tile content) — icons are screen-pixel-constant; a per-style zoom-scale curve is a *(target: future spec)*.
- **Marker drag/reposition-by-gesture** — only programmatic movement/animation (AC-23) is in scope.
- **Changing the existing data-out mobile behavior** — the current facade API is untouched by this spec.

## Open Questions

- [ ] **Hierarchical clustering implementation** — *non-blocking (Phase 2)*
  - Options: (A) `supercluster` crate (resolve identity + pass 10k benchmark & CVE gate first); (B) in-house hierarchical grid; (C) defer "smart" mode, ship Grid only.
  - Recommendation: spike (A) in Phase 2; fall back to (B) or (C) if it fails the bar.
- [ ] **SDF vs raster atlas for icons under continuous zoom** — *non-blocking (Phase 0 spike)*
  - Options: (A) plain raster atlas at fixed screen size; (B) SDF for zoom-crisp scaling.
  - Recommendation: start (A) (markers are drawn at ~fixed pixel size); revisit (B) only if crispness at scale is inadequate. Empirical, not theoretical.

## Future Phases

**Phase — Mobile (FFI + native rendering, Option C):** expose the marker API over UniFFI (iOS) and JNI (Android); implement the native marker render path for `OsmMapView` (host-supplied fonts mandatory before layout, graceful degradation, no arbitrary host views); keep the existing data-out path for MapLibre/MapKit apps unchanged. Update `docs/mobile.md` to document both paths. Specced separately after the desktop phases are implemented and validated.

**Phase — Advanced labels/decluttering (candidate):** text halo/outline, MSDF, collision-based label decluttering, spiderfy. Specced separately if demand warrants.
