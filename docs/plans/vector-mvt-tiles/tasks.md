# Tasks: Raster + Vector (MVT) tile format branching

> Plan: ./plan.md · No spec (acceptance is behavioral / test-based)

## Phase A — Desktop harness (visual-verification tool, Linux)

## T-1 — New `desktop` feature: decouple GPU core from Android FFI
- after: none
- files: `crates/osm-tile-engine/Cargo.toml`, `crates/osm-tile-engine/src/android_renderer.rs`,
  `crates/osm-tile-engine/src/android_renderer/jni_bridge.rs`, `Cargo.toml` (root)
- acceptance: THE SYSTEM SHALL expose a `desktop` (a.k.a. `wgpu-renderer`) feature that compiles the
  portable GPU core WITHOUT Android FFI, using a TWO-LEVEL cfg model: FFI (`#[link(name="android")]`/
  `#[link(name="log")]`, `NativeWindow`/`ANativeWindow`, `jni_bridge`) is `#[cfg(target_os=
  "android")]`; the shared GPU core is `#[cfg(any(feature="desktop", feature="android-renderer"))]`.
  `log_*` route through a shim (`log`/`tracing` off-Android, `__android_log_write` on Android); the
  window handle is taken via a raw-window-handle source (not concrete `NativeWindow`); `Backends::GL`
  becomes a default backend selection off-Android.
- check: `cargo build -p osm-tile-engine --features desktop` green **on Linux**; `cargo build -p
  osm-tile-engine --features mobile,android-renderer` green **on Linux too** (target ≠ android — smoke
  proving no cfg hole: FFI excluded by `target_os`, core intact); grep confirms every `#[link]`/
  `__android_log_write`/`jni_bridge` use is under `cfg(target_os="android")` and the GPU core under
  `cfg(any(feature="desktop", feature="android-renderer"))`.

## T-2 — winit desktop harness driving the RenderCommand channel
- after: T-1
- files: `crates/osm-tile-engine/examples/desktop.rs`, `crates/osm-tile-engine/Cargo.toml`,
  `Cargo.toml` (root)
- acceptance: GIVEN the local raster server `http://localhost:8080/tile/{z}/{x}/{y}.png` WHEN `cargo
  run -p osm-tile-engine --example desktop --features desktop` on Linux THEN a window opens and
  pans/zooms a raster map, a winit event loop
  feeding the existing `RenderCommand` channel (SurfaceCreated/Resize/SetCamera). `winit 0.30.13`
  (`default-features = false, features = ["x11", "rwh_06"]` — X11-only; drops the Wayland stack whose
  `quick-xml`/`ttf-parser` deps `cargo audit` flagged, verified clean) + `env_logger 0.11.11` are
  `[dev-dependencies]` (via `[workspace.dependencies]`), NOT `[dependencies]`.
- check: manual run renders tiles (baseline screenshot to `swarm-report/`); `cargo audit` clean
  (already run at plan stage — re-confirm on the real lockfile); `cargo tree -p osm-tile-engine --features mobile,
  android-renderer -e normal -i winit` returns NOTHING (the `-e normal` edge filter excludes
  dev-deps; a plain `-i winit` would list the dev-dep and mislead — cycle-2 build #1). winit is
  absent from the non-dev (shipped-artifact) graph.

## Phase B — Axis A abstraction (raster behavior 1:1)

## T-3 — Characterization test for `decode_tile_bytes` (baseline, before refactor)
- after: T-1  (needs the `desktop` feature so the test builds/links on Linux)
- files: `crates/osm-tile-engine/src/android_renderer.rs` (test module, buildable under `desktop`)
- acceptance: THE SYSTEM SHALL have a test asserting `decode_tile_bytes` yields identical
  `width/height/rgba` for (a) a real PNG buffer and (b) an `OSMRGBA1`-magic pre-decoded buffer —
  capturing both branches before any refactor.
- check: `cargo test -p osm-tile-engine --features desktop decode` green.

## T-4 — `osm-loader::content` module + `image` isolation
- after: none
- files: `crates/osm-loader/src/content.rs`, `crates/osm-loader/src/lib.rs`,
  `crates/osm-loader/Cargo.toml`, `crates/osm-renderer/Cargo.toml`
- acceptance: THE SYSTEM SHALL expose `TileContent { Raster(RasterTile) | Vector(VectorTile) }`,
  `RasterTile { width, height, rgba }` (flat, no `image` type), a placeholder `VectorTile` (pure
  tile-local geometry, no lyon), `trait TileDecoder: Send + Sync { fn decode(&self, Vec<u8>) ->
  Result<TileContent, DecodeError> }` — enum/structs NOT feature-gated; `image` optional behind
  `raster-decode` (default); `osm-renderer` depends on `osm-loader` with `default-features = false`.
- check: `cargo build -p osm-loader` green; `cargo tree -p osm-renderer -i image` returns NOTHING
  (isolated, not `--workspace`); `ast-index api osm-loader` shows no `image::*` type in public
  signatures.

## T-5 — `RasterDecoder` (feature `raster-decode`) replaces `decode_tile_bytes`
- after: T-3, T-4
- files: `crates/osm-loader/src/decoder_raster.rs`, `crates/osm-loader/Cargo.toml`,
  `crates/osm-tile-engine/src/android_renderer.rs`, `crates/osm-tile-engine/Cargo.toml`
- acceptance: GIVEN the raster path WHEN a tile is decoded THEN it goes through
  `RasterDecoder::decode` (body moved verbatim from `decode_tile_bytes` incl. the `OSMRGBA1`
  fast-path with a clarifying comment); `LoadedTile` → `RasterTile`; `osm-tile-engine` drops its
  direct `image` dep and enables `osm-loader/raster-decode`. Behavior 1:1.
- check: the T-3 characterization test (retargeted to `RasterDecoder`) stays green; `cargo test
  --workspace` green; `cargo tree -p osm-tile-engine -i image` shows only the loader-mediated edge
  (no direct engine `image` dep); desktop harness renders raster identically to its T-2 screenshot.

## Phase C — MVT decode → VectorTile (no render yet)

## T-6 — MVT reader dependency gate + `MvtDecoder` (feature `vector`)
- after: T-4
- files: `crates/osm-loader/src/decoder_mvt.rs`, `crates/osm-loader/Cargo.toml`, `Cargo.toml` (root),
  `crates/osm-loader/tests/fixtures/`, plan.md (record gate result + measured decode cost)
- acceptance: GIVEN a real `.mvt` fixture WHEN `MvtDecoder::decode` runs THEN it returns a
  `VectorTile` whose layers/features/geometry types match the fixture (features in tile-local int
  coords, per-layer `extent` READ not hardcoded). `mvt-reader 2.4.0` (via `[workspace.dependencies]`)
  behind the `vector` feature only.
- check: `cargo test -p osm-loader --features vector mvt` green on the fixture; `cargo audit`
  (Phase-C tracked-exception gate) + `cargo info mvt-reader` MSRV recorded; `cargo tree -p osm-loader
  --features vector` shows the parser only under `vector` and no `prost-build`/`protoc`; the measured
  per-tile MVT decode cost is noted in plan.md (head-of-line-blocking check).

## T-6b — Thread `TileContent` + content-kind through cache and command channel
- after: T-5, T-6
- files: `crates/osm-tile-engine/src/android_renderer.rs`, `crates/osm-tile-engine/Cargo.toml`
  (add engine `vector = ["osm-loader/vector"]` feature — the `--features desktop,vector` checks below
  require it; cycle-2 build #2)
- acceptance: THE SYSTEM SHALL carry a content-kind through `TileLoadRequest → FetchedTile →
  DecodedTileResult`, route each fetch to `RasterDecoder` or `MvtDecoder` in the decode-worker pool,
  and store/deliver decoded content via `RenderCommand::TileLoaded` and the tile cache as
  `TileContent` (raster preserved 1:1; vector reaches the worker). No tessellation yet.
- check: `cargo test -p osm-tile-engine --features desktop,vector` green — a unit test asserts a
  raster-kind request selects `RasterDecoder` and a vector-kind request selects `MvtDecoder`, and a
  decoded `VectorTile` arrives in a `TileLoaded` command; raster regression tests still green.

## T-7 — Per-layer content negotiation by URL template
- after: T-6b
- files: `crates/osm-renderer/src/layer.rs`, `crates/osm-tile-engine/src/android_renderer.rs`
- acceptance: GIVEN a `TileLayer` marked vector WHEN its tiles are fetched THEN the layer's
  content-kind (raster/vector) is set from its configuration and drives decoder routing; negotiation
  is by **URL template** per layer — the raster-only `Accept` const (`source.rs:8`) and the
  format-agnostic `TileSource` are UNCHANGED (Accept keeps its `*/*;q=0.8` fallback).
- check: `cargo test -p osm-renderer layer` green (new content-kind field + validation); a test
  asserts a vector layer's tiles route to `MvtDecoder`, a raster layer's to `RasterDecoder`.

## Phase D — Vector render pass (wgpu) + tessellation

## T-8 — Tile-local → screen transform (single source, shader-consumed)
- after: T-6
- files: `crates/osm-renderer/src/` (transform fn/module), tests inline
- acceptance: THE SYSTEM SHALL provide ONE tile-local `(0..extent)` → world/screen transform for a
  `TileId` (view-projection + per-tile model matrix) matching existing raster placement
  (`camera.rs`/`projection.rs`), designed to be uploaded as a shader uniform (NOT baked per-vertex on
  CPU), and consumed by T-9a so raster and vector placement share one math source.
- check: `cargo test -p osm-renderer` green — known tile-local points → expected screen positions
  (tile corners map to the raster tile's screen rect).

## T-9a — Vector color pipeline + shader-uniform transform
- after: T-1, T-8
- files: `crates/osm-tile-engine/src/android_renderer.rs`
- acceptance: THE SYSTEM SHALL add a wgpu pipeline (vertex = tile-local position + color; vertex
  shader applies the T-8 transform via a per-tile uniform; no texture). Draw model = **persistent
  per-tile GPU vertex/index buffers, one draw call per visible vector tile** (NOT a growable
  per-frame buffer — that is raster's 6-vertex model; cycle-2 perf #1). No per-frame vertex copy.
- check: `cargo build -p osm-tile-engine --features desktop` green; harness draws a hardcoded
  test triangle from a persistent buffer in tile-local space at the correct screen location via the
  uniform transform (screenshot to `swarm-report/`).

## T-9b — Layer-stack draw iteration
- after: T-9a
- files: `crates/osm-tile-engine/src/android_renderer.rs`
- acceptance: GIVEN a sorted layer stack WHEN a frame renders THEN the renderer iterates
  `state.layers().layers()` and draws `MapLayer::Vector` entries in a pass AFTER the tile pass
  (`:1904`) and BEFORE present (`:1910`), honoring z-order (Tile < Vector < Marker, `layer.rs:198-204`).
- check: `cargo test -p osm-renderer layer` green (order contract); harness shows a vector layer
  drawn above the raster base (screenshot).

## T-9c — Decode-pool tessellation + two-stage cache + budget
- after: T-6b, T-9a
- files: `crates/osm-tile-engine/src/android_renderer.rs` (or new `android_renderer/vector.rs`
  submodule per plan target structure), `crates/osm-tile-engine/Cargo.toml` (wire `lyon` as optional
  dep under the vector/GPU-renderer feature — cycle-2 build #2)
- acceptance: THE SYSTEM SHALL tessellate `VectorTile` geometry (lyon `FillTessellator` +
  `StrokeTessellator`) ON THE DECODE-WORKER POOL (not in `render()`) into **CPU-side** tile-local
  `VertexBuffers`, cache them in a RAM cache keyed by `(TileId, style_generation)`; the render thread
  uploads once into persistent per-tile GPU buffers (`TessellatedTile` GPU cache). BOTH caches are
  byte-budgeted (`VectorTileCacheLimits` + eviction mirroring `evict_far_zoom_layers`). Meshes over
  65535 vertices chunk into multiple per-tile draw calls (`u16` limit). Per-feature colour +
  `line_width` are baked at tessellation; a `VectorStyle` change bumps `style_generation` → visible
  tiles re-tessellate (accepted MVP trade-off).
- check: `cargo test -p osm-tile-engine --features desktop,vector` green — a tessellation unit test
  asserts vertex/index counts for a known geometry (incl. a >65535-vertex case producing >1 chunk);
  the **P95/P99 tessellation time on a dense fixture** (roads+buildings+water) is measured and noted
  in plan.md alongside the T-6 decode cost (combined head-of-line budget; cycle-2 perf #2); `lyon
  1.0.19` gate (`cargo audit` + `cargo info` MSRV) recorded.

## T-9d — Integrate: draw cached tessellated vector tiles
- after: T-9b, T-9c
- files: `crates/osm-tile-engine/src/android_renderer.rs`
- acceptance: GIVEN cached `TessellatedTile`s for visible vector layers WHEN a frame renders THEN
  `render()` only draws the prepared buffers (no tessellation in the frame path); aliased vector
  edges over the bilinear raster base are an ACCEPTED artifact until Axis B AA.
- check: desktop harness renders the T-6 fixture's polygons/lines over the raster base while panning
  with NO per-frame tessellation; a **dense stress fixture** (many layers/tiles, exercising the
  >65535 `u16` chunking) is panned with a **frame-time measurement** (not a subjective "feels 60fps";
  cycle-2 perf #4); screenshot to `swarm-report/` (documented GPU-visual gate exception).

## T-9e — Engine `AddVectorLayer` API + harness/JNI entry
- after: T-9d
- files: `crates/osm-tile-engine/src/android_renderer.rs`,
  `crates/osm-tile-engine/src/android_renderer/jni_bridge.rs`,
  `crates/osm-tile-engine/examples/desktop.rs`
- acceptance: THE SYSTEM SHALL expose a `RenderCommand::AddVectorLayer` (+ a JNI entry and a harness
  call) so an external caller creates a vector layer end-to-end, parallel to the existing
  `AddTileLayer` (`:447`).
- check: harness adds a vector layer via the public API and it renders (screenshot); `cargo build
  -p osm-tile-engine --features mobile,android-renderer` green (JNI entry compiles).

## Phase E — Minimal styling

## T-10 — Local `VectorStyle` (layer → fill/line color + width)
- after: T-9d
- files: `crates/osm-tile-engine/src/android_renderer.rs` (or a small `style` module)
- acceptance: GIVEN a `VectorStyle` mapping layer-name → `{ fill_color, line_color, line_width }`
  WHEN vector layers render THEN roads/water/landuse render in distinct colors; unstyled layers fall
  back to a default. The decode-worker pool receives a `VectorStyle` snapshot at tessellation time; a
  style change bumps `style_generation` and **re-tessellates the currently visible tiles** (not just
  invalidates the cache — invalidation alone would leave visible tiles stale until re-fetch;
  cycle-2 arch #3). Colour baked in vertices → a colour-only change still re-tessellates (accepted
  MVP trade-off; documented for a future per-draw-uniform colour path).
- check: unit test on style lookup/default + that a style change enqueues visible tiles for
  re-tessellation (generation bump); desktop harness screenshot shows distinct road/water/landuse
  coloring, and a live style swap recolors visible tiles (to `swarm-report/`).
