# Plan state: vector-mvt-tiles

Operational scratch file for the write-plan run. Deleted after the plan is approved.

## Decision (from user)
- Axis A in scope: tile content format **raster (PNG/WebP/JPEG) + vector (MVT)**.
- Format of this step: **written plan only, no code changes**.
- Axis B (render backends wgpu/tiny-skia/svg) explicitly OUT of scope — mention as neighbor branch.

## Established facts (verified in-session, main)
- Workspace deps present: wgpu 29.0.1, image 0.25 (jpeg/png/webp), reqwest 0.12, tokio 1, thiserror 2, uniffi 0.31.1, jni 0.21, async-trait 0.1. Edition 2024.
- `TileSource::load_tile -> Vec<u8>` (osm-loader/src/source.rs) is format-agnostic — the seam.
- `VectorLayer` is an empty stub (osm-renderer/src/layer.rs:77-80).
- Native wgpu renderer (android_renderer.rs) already renders raster for Android: decode worker pool, MAX_CONCURRENT_FETCHES, look-ahead prefetch, 2-level LRU (RGBA + GPU), disk RGBA cache (OSMRGBA1).
- UniFFI `load_tile` (mobile.rs) is sync, block_on one tile, returns raw bytes; platform renders.
- No docs/specs, no prior plans. AGENTS.md constraints: osm-core no I/O/GPU; osm-renderer may host GPU rendering later; Android stays an adapter.
- Only example: crates/osm-loader/examples/fetch_tile.rs.

## Investigation agents (DONE)
- [x] Explore — render pipeline anatomy + portability split for desktop harness
- [x] architecture-expert — TileContent/TileDecoder seam, crate ownership, dep-direction
- [x] source-researcher — dependency intel (lyon, MVT decoders), MVT spec, minimal styling

### architecture-expert (DONE) — verdict WARN, 2 critical corrections
- 🔴 Do NOT put `image::RgbaImage` in shared `TileContent` — leaks `image` dep into osm-loader + transitively osm-renderer, destroys current isolation. Use flat `RasterTile { width, height, rgba: Vec<u8> }` (hoist existing private `LoadedTile` android_renderer.rs:506).
- 🔴 Preserve `OSMRGBA1` raw-RGBA cache fast-path when moving decode. Write characterization test on BOTH branches (real PNG + OSMRGBA1 buffer) as baseline BEFORE refactor. decode_tile_bytes has zero tests today.
- 🟡 Own Axis A in **osm-loader** (`mod content`), NOT core (violates no-I/O), NOT a new crate (YAGNI). Producer(decode)+consumer(engine) meet at loader.
- 🟡 `TileDecoder` must be **synchronous**: `trait TileDecoder: Send + Sync { fn decode(&self, bytes: Vec<u8>) -> Result<TileContent, DecodeError>; }`. Decode is CPU-bound (runs on decode worker pool, not tokio). Must REPLACE decode_tile_bytes, not run alongside (avoid two decode paths).
- 🟡 Axes almost orthogonal BUT tessellation leaks: `VectorTile` = pure decoded geometry (layers/features/point-path-polygon in tile-local int coords + tags), NO lyon/triangulation. Tessellation is Axis B → per-backend in engine behind android-renderer. Render half of Axis A = `match TileContent` inside each backend (texture upload vs path draw are fundamentally different — expected, fine).
- 🟢 Features: `raster-decode` (default, pulls `image` moved into loader as optional) + `vector`/`mvt` (off, MVT parser). Do NOT gate enum variants — enum + VectorTile always compile; only impl-decoders + heavy deps gated. Engine drops direct `image` dep, enables `osm-loader/raster-decode`.
- 🟢 Axis B not abstracted now; lyon not introduced until vector render actually built.
- Dep graph stays acyclic, no new edges.

### source-researcher (DONE) — dependency intel
- **lyon** (tessellation): latest stable 1.0.19 (crates.io API) / 1.0.20 (docs.rs) — MISMATCH, re-verify at impl. Stable 1.x, MIT/Apache/MPL, 4.8M downloads, active. **No built-in AA (confirmed)** → need MSAA/FXAA later. FillTessellator/StrokeTessellator → VertexBuffers via BuffersBuilder + custom FillVertexConstructor/StrokeVertexConstructor → wgpu vertex/index buffers. No RustSec advisory found (NOT fully confirmed — run cargo audit at impl). MSRV/edition unknown (not surfaced).
- **MVT decoder** — recommend **mvt-reader 2.4.0**: dedicated reader, deps prost 0.13 + geo-types 0.7 + **thiserror 2 (matches project)**, MIT, active (2026-06-06), 0 open issues. API: `Reader::new(data)? -> get_layer_names()? / get_features(layer_index)?`. Alt: **geozero 0.15.1** (with-mvt) — broader, pulls prost + prost-build (heavier), pre-1.0 (0.x), 1.14M downloads, has `with-tessellator` feature that plugs lyon directly. `mvt` crate (DougLau) = WRITER only, excluded. galileo-mvt 0.2.1 ≈1yr stale. Both readers pre-verify version + cargo audit at impl.
- **earcutr 0.5.0 / earcut 0.4.10**: fills-only alternative to lyon; still need lyon StrokeTessellator for lines → lyon covers both, prefer lyon single-dep unless profiling says otherwise.
- **MVT spec**: layers → features (Point/LineString/Polygon) as MoveTo/LineTo/ClosePath zigzag-delta command stream; per-layer `extent` (conventionally 4096, MUST read per-layer not hardcode); tags→shared keys/values. Coord transform: tile-local (0..extent) → /extent → world/screen via tile Z/X/Y bbox (standard slippy math, not in MVT spec). Spec: github.com/mapbox/vector-tile-spec/blob/master/2.1/
- **Styling**: no crate; define local `VectorStyle` = map layer-name → {fill_color, line_color, line_width}. Prior art: archived maplibre-rs used prost+lyon+earcutr+wgpu.
- **NEW DEP not researched: winit** (desktop harness window/event loop) — needs freshness + cargo audit at Phase A start. Standard companion to wgpu via raw-window-handle. Plus a logging shim (`log`/`tracing` + subscriber) to replace android __android_log_write off-device.

## Synthesis → plan order
A. Desktop harness (winit + wgpu on Linux): abstract 3 entanglement points (NativeWindow→raw-handle generic, forced Backends::GL→default, log_* FFI→cfg logging shim). Visual-verify tool for everything after.
B. Axis A abstraction, raster 1:1: characterization test (both decode branches) → `osm-loader::content` (TileContent/RasterTile/VectorTile/TileDecoder) → RasterDecoder (feature raster-decode, moves image into loader) → rewire android_renderer decode → verify raster unchanged.
C. MVT decode → VectorTile (no render): dep gate + mvt-reader behind `vector` feature → MvtDecoder → unit tests on fixture. Per-layer raster/vector content negotiation (Accept/url).
D. Vector render pass (wgpu) + lyon tessellation: dep gate + lyon → tessellate → new color pipeline+WGSL → new vector draw pass iterating sorted layers (Tile<Vector<Marker) → visual verify via harness.
E. Minimal styling: local VectorStyle map → roads/water/landuse distinct.
Out of scope: markers animation/tick, tiny-skia/svg backends (Axis B), full Mapbox GL style spec, text/labels, iOS.

Complexity: overall 8 (tested band). Decode/geometry logic → unit tests; GPU render passes → visual via desktop harness (no GPU test infra — documented gate exception).

## Findings (fill as agents return)
### Explore (DONE)
- Renderer compiled only under `android-renderer` feature; only osm-tile-engine has wgpu/jni. osm-core/loader/renderer fully portable already.
- **Backends::GL forced** (android_renderer.rs:1581). Desktop harness: swap to default (Vulkan/GL/Metal).
- **Winit seam**: `GpuSurface::new` takes `NativeWindow` only to build `raw_window_handle` (:1584-85) + keep alive (:1706). winit `Window` implements HasWindow/DisplayHandle → parameterize the handle type.
- **3 entanglement points** to abstract for desktop: (1) `NativeWindow` concrete type threaded through GpuSurface/RenderCommand::SurfaceCreated/create_gpu_surface; (2) forced GL backend; (3) `log_*` FFI (`__android_log_write`) called pervasively → needs a logging shim (tracing/log) with cfg per-platform.
- **Driver seam is clean**: `RenderCommand` enum (:435-470) + `AndroidMapRenderer` thread spawn (:355-407). A winit event loop feeds the same commands instead of JNI.
- **Raster assumption lives at DECODE**: `decode_tile_bytes` (:521-568). `OSMRGBA1` magic is read but never written in repo. Output `LoadedTile{width,height,rgba}` (:505-510) is inherently raster; flows via `RenderCommand::TileLoaded` → RAM LRU → `upload_tile` (Rgba8UnormSrgb texture) → single `quad_pipeline`.
- **Vector branch seam**: make `LoadedTile`/`TileLoaded`/`loaded_tiles` carry an enum {raster RGBA | parsed vector geometry}. Everything downstream of LoadedTile assumes raster → vector needs its OWN gpu upload + pipeline + WGSL, drawn in a NEW pass.
- **Renderer does NOT iterate layer stack today** — only draws one visible-tiles set gated by `has_visible_tile_layer()` (:918). Vector pass = new code iterating `state.layers().layers()` in sorted order, added after tile pass (:1904) before present (:1910). z-order contract already in `sort_layers` (Tile<Vector<Marker, layer.rs:198-204) + passing test (layer.rs:227).
- Shader has NO opacity uniform / NO transform matrix — geometry baked to NDC on CPU (`tile_vertices` :1980-2023). Per-layer opacity not honored in GPU pass today.
- **HTTP Accept header is raster-only** (source.rs:8 `image/webp,png,jpeg`) → vector layer needs different Accept / per-layer content negotiation.
- **Tests**: 36 unit tests, but ZERO on wgpu/decode/threading/renderer. Baseline for "raster unchanged" only exists at osm-core/loader/renderer logic level (tile selection camera.rs, layer order layer.rs, cache/fetch source.rs). GPU raster output has no automated coverage → **desktop harness is the visual-verification tool** (matches plan requirement).

### architecture-expert
_pending_

### source-researcher
_pending_

## Open design forks
_none yet_
