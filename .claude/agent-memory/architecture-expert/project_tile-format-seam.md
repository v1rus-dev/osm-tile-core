---
name: project-tile-format-seam
description: Decision to add raster+vector tile support; recommended decode seam (TileContent/TileDecoder) placement and constraints
metadata:
  type: project
---

User decided (2026-07-20) to support both raster (PNG/WebP/JPEG) and vector (MVT) tiles. Evaluated a proposed `enum TileContent { Raster | Vector }` + `trait TileDecoder` seam layered ABOVE the existing format-agnostic `TileSource::load_tile -> Vec<u8>`.

**Recommendation given:** own `TileContent` / `TileDecoder` / `RasterTile` / `VectorTile` in `osm-loader` (decode = second half of loading; engine already depends on loader). Do NOT create a new crate yet (YAGNI). Axis A (content format) only; Axis B (render backends wgpu/tiny-skia) stays out — single backend exists.

**Why / key constraints:**
- Expose plain `RasterTile { width, height, rgba: Vec<u8> }` (== existing private `LoadedTile` in android_renderer.rs:506) — NOT `image::RgbaImage`. Putting an `image`-crate type in the enum makes `image` a public/mandatory transitive dep of renderer — the dependency-direction violation to avoid. `image` stays a feature-gated impl detail of the raster decoder.
- `VectorTile` = pure geometry (tile-local coords), NO `lyon`. Tessellation = Axis B = engine/wgpu concern, feature-gated. Decode→geometry can land + be tested with zero tessellation.
- `TileDecoder` must be SYNC + Send (decode is CPU-bound, runs on dedicated OS threads in android_renderer.rs:1393-1420, off the tokio runtime). Do not make it async.
- Baseline risk: android_renderer.rs `decode_tile_bytes` (521) has an OSMRGBA1 raw-RGBA cache fast-path (519-553) with NO unit test. Preserve it 1:1 when moving into the loader decoder; capture a characterization test as before-state baseline first.

**V-3 landed (2026-07-20, uncommitted on `feature/desktop-linux`):**
- Tessellation lives in `osm-tile-engine/src/vector_mesh.rs` (sibling of `android_renderer.rs`). Plain data types (`VectorVertex`/`MeshChunk`/`TileMesh`) always compiled; `tessellate()` + lyon trait impls behind `vector` feature. lyon never leaks to loader — verified clean.
- Workspace `Cargo.toml` pins `osm-loader = { default-features = false }` so `raster-decode`/`image` never leaks into `osm-renderer`. Engine pulls raster-decode per GPU feature (`desktop`/`android-renderer`), vector via `vector`. No feature-unification hazard.
- RAM cache (`RendererWorker.loaded_tiles`) now holds `CpuTile{Raster(RasterTile)|Vector(TileMesh)}` — raw `VectorTile` geometry is DROPPED after tessellation. **Design decision:** V-4 dynamic re-styling must re-decode raw MVT from the on-disk `FileTileCache` + re-tessellate (color is baked into verts). Sound for MVP (style changes infrequent); not a corner since disk holds raw bytes. If V-4 needs interactive restyle, revisit (retain geometry or move color to attribute/uniform).
- Format is a per-instance MODE on `RendererWorker.format`, threaded into `GpuSurface::render(mode)`. Two separate GPU LRU caches (`uploaded_tiles` raster, `uploaded_vector_tiles` vector), each cfg-gated.
- Known divergence flagged: `render_vector` allocates a fresh uniform buffer + bind group EVERY frame, unlike the raster path's growable `tile_vertex_buffer` + persistent per-tile bind groups.

Related: [[project-workspace-layout]]
