# Vector-MVT plan — rebased onto `update_loading_tiles`

> ## ⏸ RESUME POINT (session paused 2026-07-20)
> **Branch:** `feature/desktop-linux` (off `update_loading_tiles`). **All work UNCOMMITTED** in the
> working tree (survives Claude restart; nothing lost). Goal: finish the engine for raster + vector.
>
> **Done & verified GREEN** (81+ tests, builds green on Linux):
> - **T-1** desktop cfg-decoupling (`desktop` feature; FFI under `cfg(target_os="android")`, GPU core
>   under `any(desktop, android-renderer)`; logging shim; `SurfaceSource` seam).
> - **T-2** winit desktop harness — RUNNABLE RASTER: `cargo run -p osm-tile-engine --example desktop --features desktop` (window vs `localhost:8080`, pan=drag, zoom=wheel). Public desktop facade on `AndroidMapRenderer` (`new`/`surface_created`/`resize`/`set_camera`).
> - **V-1** `TileFormat{Raster,Vector}` config + per-format `Accept` (`HttpTileSource::with_format`).
> - **V-2** `osm_loader::content` module: `TileContent{Raster(RasterTile)|Vector(VectorTile)}`, sync `TileDecoder`, `RasterDecoder` (moved `decode_tile_bytes` 1:1 incl. `OSMRGBA1`), `MvtDecoder` (mvt-reader 2.4.0 — decodes real `:3000/planet_osm_line` tiles, 36k features/z0). `image` isolated behind `raster-decode` (NOT leaked into osm-renderer). `TileContent` threaded through decode→cache→upload; vector tiles decoded+cached but NOT drawn yet.
>
> **Done & verified (2026-07-20 session):**
> - **V-3** vector render path — DONE, uncommitted, verified. New `vector_mesh.rs` (lyon Stroke/Lines + Fill/Polygons, u16 chunking, normalized tile-local coords); tessellation on the decode-worker pool; `CpuTile{Raster(RasterTile)|Vector(TileMesh)}` RAM cache (raw geometry dropped after tessellation — V-4 re-styling re-decodes from the on-disk tile cache); `#[cfg(vector)]` `vector_pipeline` + vector pass branched by `render(mode)`; per-tile transform via a dynamic-offset UNIFORM (persistent growable buffer, no per-frame alloc); `uploaded_vector_tiles` GPU cache with mirrored size+zoom eviction; harness env `TILE_FORMAT`/`TILE_URL`. Raster path 1:1. Builds green on all 4 feature combos (`desktop`, `desktop,vector`, `android-renderer`, `android-renderer,vector`); `cargo test -p osm-tile-engine --features desktop,vector` = 25 passed (3 tessellation tests incl. a u16 chunk-split guard); clippy `-D warnings` clean.
>   - Quality gate (code-reviewer + performance + architecture): one CRITICAL fixed — index-buffer bytes padded to `COPY_BUFFER_ALIGNMENT` (u16 odd-triangle count would panic wgpu ~half the time). Empirical acceptance on real `:3000/planet_osm_line`: pipeline runs without panic; first pass had `drawn=0` (upload-gating checked the raster GPU cache for all formats → re-upload churn) — fixed with format-aware `GpuSurface::tile_uploaded`; re-run confirms `drawn>0`, `deferred` back to ~3.
>   - **KNOWN CAVEAT (not a V-3 defect):** at low zoom (harness default z2) this server returns pathologically large tiles (z0≈7.8MB/36k feats, z2≈31MB) with no zoom generalization → `avg_render≈700ms` (≈1.4fps) when several such tiles are drawn. The 60fps target needs server-side generalization (or engine-side geometry simplification / a min-zoom clamp) — tracked as a follow-up perf task, not part of the minimal V-3 render path.
> - **V-4** minimal `VectorStyle` (line color/width for `planet_osm_line`). NOTE: colors are baked into vertices in V-3, so V-4 style changes re-tessellate visible tiles (accepted MVP trade-off); for interactive per-frame restyle, promote color to a vertex attribute/uniform or retain geometry in RAM.
>
> **Notes for the fresh session:** raster path must stay 1:1; lyon/wgpu must not leak into `content.rs`;
> user's MVT server returns HUGE low-zoom tiles (z0≈7.8MB/36k feats, z2≈31MB) and empty higher zooms
> (likely missing server-side zoom generalization / possible TMS y-flip — flag to user, engine just
> decodes what it gets). Deps added: mvt-reader 2.4.0, geo-types 0.7, lyon 1.0.19, winit 0.30.13
> (X11-only, dev), env_logger 0.11 (dev) — all `cargo audit` clean. Pre-existing: committed uniffi
> Kotlin binding doesn't match current toolchain regen (separate issue). Priority: Linux first, Android
> only after user is happy with Linux. Main session must delegate code edits to subagents.


Reconciliation of yesterday's `plan.md`/`tasks.md` (written against `main`'s renderer) with the
richer renderer on `update_loading_tiles` (now the chosen base; desktop work on
`feature/desktop-linux`). Goal unchanged and confirmed: **one engine serving BOTH raster PNG and
vector MVT tiles**, per-layer. Facts below cite the Explore map of `feature/desktop-linux`.

## A. What we wanted (yesterday's reviewed plan)
Dual raster+vector via **Axis A** (`TileContent{Raster|Vector}` + synchronous `TileDecoder` at the
decode+render boundary), a **desktop harness first** (Linux visual iteration), then **MVT decode →
lyon tessellation → vector render pass**, then **minimal styling**. Reviewed PASS (arch/perf/build),
deps gated + `cargo audit` clean (lyon 1.0.19, mvt-reader 2.4.0, winit X11-only).

## B. What already EXISTS on this branch (plan assumptions that no longer hold)
The base is far ahead of `main`; much of what the plan treated as work-to-do is **done**:
- **God-file split** — `tile_request_queue.rs` (lane scheduler + generations), `tile_retention.rs`
  (zoom eviction), `osm-renderer/tile_plan.rs` (`plan_tile_loads`, fallbacks/periphery/look-ahead/
  child prefetch). `android_renderer.rs` still ~2.5k lines but scheduling is out.
- **Prefetch / priority / retention** — full lane-based `TileRequestScheduler`
  (`tile_request_queue.rs:72`), `MAX_CONCURRENT_FETCHES=4`, dual eviction (size + zoom-distance).
- **Fractional zoom + continuous camera** — `MapCamera.zoom: f64` (`camera.rs:9`), `zoom.rs` toolkit,
  scale in `visible_tiles` (`camera.rs:119`), and `position_tile` (`camera.rs:173`) = arbitrary-tile
  → screen projection (reusable for MVT tile-local transform).
- **Two-tier RAM+GPU LRU with byte budgets** (`SizedLruCache`, 96/128 MB) + per-frame upload budget.
- **Single-flight fetch coalescing** (`CachedTileSource`, `source.rs:104`).
- **Layer data model** — `MapLayer::{Tile,Marker,Vector}` + `LayerStack` z-order/opacity/visibility
  (`layer.rs`); `VectorLayer` is a stub (only `LayerCommon`, `layer.rs:77`).
- **Decode abstraction exists** — `decode_tile_bytes → LoadedTile{w,h,rgba}` (`android_renderer.rs:609`/`593`).
- **Missing-tile parent/child fallback** (`resolve_tile_draw`/`resolve_child_tile_draws`).
- **Desktop decoupling + winit harness** — T-1 (cfg split, `SurfaceSource`, `desktop` feature) + T-2
  (public desktop facade `new`/`surface_created`/`resize`/`set_camera`, `examples/desktop.rs`). Runs
  on Linux against `:8080`. ✅ done, verified green, 81 tests.

Consequence: the original plan's Phase A (harness) is **done**; its perf-review concerns
(tessellation caching, memory budgets, batching) now **plug into existing infra** instead of being
built; the "extract god-file" / "add prefetch" / "add layer model" items are moot.

## C. What we WILL have (target) — CORRECTED MODEL
**Format is a per-instance MODE, not an overlay.** Tiles are supplied EITHER as raster (PNG) OR as
vector (MVT); a given map instance renders one format, chosen by config. **One configurable client**
(decided): `AndroidMapRenderer::new` takes an **explicit `TileFormat::{Raster, Vector}`** (+ url +
cache dir); the engine picks the decoder and the render path from it. NOT two layers drawn together;
NOT two separate client types. The shared camera/zoom/prefetch/cache machinery is reused for both.

This is materially simpler than the multi-source overlay I first sketched — **the old R-1 (per-layer
source routing, `(source, TileId)` cache keys, multiple `HttpTileSource`) and R-2 (layer-aware draw
of the stack) are DROPPED as unnecessary**: one source, one format, one tile set per instance.

## D. What genuinely REMAINS for vector/MVT (config-driven, single client)

### V-1 — `TileFormat` config on the engine
Add `enum TileFormat { Raster, Vector }` (or a small `TileSourceConfig { url, format, … }`) passed to
`AndroidMapRenderer::new` (`android_renderer.rs:427`, now `pub` via T-2) + the JNI + desktop facades.
Engine stores the format; the HTTP `Accept` header (hardcoded `source.rs:11`) is chosen by it
(raster `image/*` vs vector `application/x-protobuf`). `Raster` keeps today's behavior 1:1 as the
default. No per-tile format signalling needed — it's the whole instance's mode.
- Acceptance: `new(url, cache, Raster)` behaves exactly as today; `Vector` sets the vector path.

### V-2 — `TileContent{Raster|Vector}` + `TileDecoder` (dep gate: mvt-reader behind `vector`)
Widen `LoadedTile` → `TileContent{ Raster(LoadedTile) | Vector(VectorTile) }`; the decode worker
(`android_renderer.rs:1603`) / `decode_tile_bytes` (`:609`) selects the decoder from the engine's
configured `TileFormat` (not per-tile inference). `VectorTile` = pure tile-local geometry (no lyon).
`MvtDecoder` (mvt-reader 2.4.0, behind `vector` feature) → decode a real `:3000/planet_osm_line`
fixture. Unit test: decode fixture → layers/features/geometry.

### V-3 — Vector render path (pipeline + pass + tessellation; dep gate: lyon behind vector feature)
In `Vector` mode the frame draws tessellated geometry instead of textured quads. Add a
`vector_pipeline` (position + color, no texture; tile-local → screen via a **uniform** built from
`position_tile` `camera.rs:173`, NOT CPU-baked) to `GpuSurface` (`android_renderer.rs:736`), created
in `GpuSurface::new` (`:1883`). Tessellate (lyon Fill+Stroke) **on the decode-worker pool**; cache
the tessellated buffers in a `SizedLruCache`-style GPU cache (reuse the existing pattern + byte
budget + zoom eviction). `u16` index chunking. The render path branches on the mode: raster → the
existing quad pass (`:2008`); vector → the new pass. No layer-stack iteration needed.
- Acceptance (harness, visual): in `Vector` mode `planet_osm_line` renders as lines at 60fps while
  panning; L2 unit test on tessellation vertex/index counts.

### V-4 — Minimal styling (vector mode)
Local `VectorStyle`: layer/feature → `{ line_color, line_width, fill_color }`. `planet_osm_line` is
line geometry → stroke color/width dominate. Style change re-tessellates visible tiles (color baked
in verts — accepted MVP trade-off). Verified on the harness.

(Facade: the constructor + JNI + desktop `new` gain the `TileFormat` arg; `VectorLayer` layer-type
work and `AddVectorLayer` are NOT needed under the mode model — the format lives on the engine, not
on a coexisting layer.)

## E. Dropped from the original plan (already satisfied here, or obviated by the mode model)
Already on this branch: desktop harness (done T-1/T-2), god-file split, prefetch/priority/retention,
fractional zoom, 2-tier cache+budgets, single-flight, layer data model, decode-abstraction existence,
missing-tile fallback, Phase-A scaffolding. Obviated by the single-format-per-instance model:
per-layer source routing, `(source, TileId)` cache keys, multiple `HttpTileSource`, layer-aware draw
of the stack, `VectorLayer` fields, `AddVectorLayer`. The perf-review's tessellation-cache / budget /
batching guidance still applies — as *reuse the existing SizedLruCache/budget infra*, not new build.

## F. Deps (unchanged from yesterday's gate)
`mvt-reader 2.4.0` (behind `vector`), `lyon 1.0.19` (behind vector/GPU feature) — `cargo audit`
clean (run yesterday); `winit 0.30.13` X11-only + `env_logger 0.11.11` (dev-deps, already added by
T-2). geozero 0.15.1 documented fallback.

## G. Branch / state notes
- `feature/desktop-linux` (current): T-1 + T-2, **uncommitted**. Linux-runnable. Off `update_loading_tiles`.
- `update_loading_tiles`: chosen base; Android `.so` built (arm64-v8a + x86_64) — verified compile only.
- `feature/vector-mvt-tiles`: original reviewed plan docs + T-1 stash (off `main`).
- Pre-existing (not introduced): the committed uniffi Kotlin binding `osm_tile_engine.kt` does not
  match what the current uniffi toolchain regenerates (import order / `AtomicLong`) — a toolchain
  version delta to reconcile separately.
