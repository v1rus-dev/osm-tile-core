---
type: plan
slug: vector-mvt-tiles
date: 2026-07-20
status: approved
spec: none
risk_areas: [perf-critical]
review_verdict: pass
review_blockers: []
---

# Plan: Raster + Vector (MVT) tile format branching

## Context & Decision

The engine renders **raster** tiles only today (`{z}/{x}/{y}.png` → `Vec<u8>` → RGBA texture →
single `quad_pipeline`). The user has decided (this session) to add a **branch by tile content
format**: keep raster (PNG/WebP/JPEG) and add **vector** (Mapbox Vector Tile / MVT), on the road to
a stylable "SVG-base" map. This plan is the HOW for that branch only. It deliberately scopes to
**Axis A** (tile content format: raster ↔ vector). **Axis B** (render backends wgpu / tiny-skia /
svg behind a `Renderer` trait) and moving markers / animation are out of scope — noted as neighbor
branches, not designed here. No prior spec exists; the decision and constraints are captured in the
originating conversation and in `swarm-report/plan-vector-mvt-tiles-state.md`. This revision (cycle
2) incorporates a 3-expert review — see `swarm-report/multiexpert-review-vector-mvt-tiles-state.md`.

## Technical Approach

### Two orthogonal axes (design invariant)
- **Axis A — content format** (this plan): lives at the **decode + render** boundary, NOT in the
  loader. `TileSource::load_tile -> Vec<u8>` (`crates/osm-loader/src/source.rs:12-15`) stays
  format-agnostic and untouched — HTTP fetch and the on-disk `.tile` cache are byte-transparent
  already (`crates/osm-loader/src/cache.rs:78-83`).
- **Axis B — render backend** (out of scope): wgpu is the only backend today
  (`android_renderer.rs`). Do **not** introduce a `Renderer`/backend trait until vector render is
  actually built. Tessellation output is a wgpu-specific artifact and stays in the engine.

### The content seam (owned by `osm-loader`, not core, not a new crate)
Introduce a `content` module in **`osm-loader`** — where the decode producer and the engine consumer
meet, adding no new edge to the graph (`osm-core ← osm-loader ← osm-renderer ← osm-tile-engine`).
`osm-core` stays I/O-free (AGENTS.md:7); a separate crate is YAGNI until an offline decode tool
needs decode without tokio/reqwest weight.

```rust
// crates/osm-loader/src/content.rs  (Axis A types — always compile, never feature-gated)
pub struct RasterTile { pub width: u32, pub height: u32, pub rgba: Vec<u8> }   // flat, no `image` type
pub struct VectorTile { /* layers -> features -> geometry in TILE-LOCAL int coords + tags; NO lyon */ }
pub enum TileContent { Raster(RasterTile), Vector(VectorTile) }

pub trait TileDecoder: Send + Sync {                 // SYNCHRONOUS — decode is CPU-bound
    fn decode(&self, bytes: Vec<u8>) -> Result<TileContent, DecodeError>;
}
```

Constraints from architecture review:
1. **No `image::RgbaImage` in the contract.** `RasterTile` is flat (hoisted from private
   `LoadedTile`, `android_renderer.rs:506-510`) so `image` never enters the public API of loader or
   renderer.
2. **`TileDecoder` is synchronous** and **replaces** `decode_tile_bytes`
   (`android_renderer.rs:521-568`), not beside it. Decode runs on the existing decode-worker pool
   (`android_renderer.rs:1385-1420`), separate from the tokio fetch runtime.
3. **`VectorTile` carries pure geometry, no tessellation.** Triangulation (lyon) is engine-side.

### Decoder selection is engine-side, keyed by layer content-kind (review: arch #2)
Decode happens in the engine's decode-worker pool (`android_renderer.rs:1404`), which today sees only
`(TileId, bytes)`. To pick `RasterDecoder` vs `MvtDecoder`, a **content-kind** must be threaded
through `TileLoadRequest → FetchedTile → DecodedTileResult`. The `TileSource`/loader HTTP layer stays
format-agnostic; **routing to the right decoder is the engine's job**, not the loader's.

### `TileContent` must flow end-to-end through cache + command channel (review: arch #1)
The raster path is `Option<LoadedTile>` in `DecodedTileResult` (`android_renderer.rs:487`),
`RenderCommand::TileLoaded { tile: Option<LoadedTile> }` (`:462-468`), and `SizedLruCache<LoadedTile>`
(`:602`). Adding vector requires threading `TileContent` (or parallel typed stores) through
`DecodedTileResult`, `RenderCommand::TileLoaded`, and the tile cache **before** any vector render
task. This is its own task (T-6b), not hidden inside the render task.

### Tessellation is cached, never per-frame; transform is shader-side (review cycle-1 perf #1/#3/#4, cycle-2 perf #1)
Vector must mirror the raster discipline **exactly** — decode-once → RAM cache → upload-once → GPU
cache → cheap per-frame draw — with the **same two-stage buffer model** (a wgpu device only exists on
the render thread, so the decode pool cannot create GPU buffers, just as it does not create textures
today):
- **Stage 1 — decode pool:** right after `MvtDecoder::decode` (sync, same thread), tessellate with
  lyon into **CPU-side** `VertexBuffers` (vertices in **tile-local coordinates**). Cache these in a
  RAM cache keyed by `(TileId, style_generation)`, analogous to `loaded_tiles` RGBA
  (`android_renderer.rs:602`). Delivered to the worker via `RenderCommand::TileLoaded`.
- **Stage 2 — render thread:** upload each tile's CPU buffers **once** into **persistent per-tile
  GPU vertex/index buffers**, held in a byte-budgeted `TessellatedTile` GPU cache analogous to
  `uploaded_tiles` (`:1704`, uploaded via a budgeted step like `upload_tile` `:1727`), keyed by
  `TileId`, invalidated on `VectorStyle` change.
- **`render()` only draws prepared buffers** — **one draw call per visible vector tile**, each
  binding that tile's persistent buffers plus a per-tile transform uniform. **No per-frame vertex
  copy / no growable per-frame rebuild** (that is the raster 6-vertex-quad model and is wrong for
  thousand-vertex vector meshes — cycle-2 perf #1). This resolves the earlier contradiction between
  "GPU cache keyed by TileId" and "one growable buffer per frame": we keep the former.
- **Transform tile-local → screen happens in the vertex shader** via a uniform (view-projection +
  per-tile model matrix), NOT baked into vertices on CPU — baking NDC (as the 6-vertex raster quad
  does, `tile_vertices` `:1980-2023`) would force re-transforming thousands of vertices every camera
  move and defeat the cache. Vertices stay tile-local so both caches amortize across frames.
- **`u16` index limit:** lyon `VertexBuffers<V, u16>` caps a mesh at 65535 vertices; dense layers
  chunk into multiple per-tile draw calls (guard in the tessellation step).
- **Memory budget:** a `VectorTileCacheLimits` (byte budget + `max_zoom_distance_to_keep`) mirroring
  raster `TileCacheLimits` (`:76-90`) + eviction analogous to `evict_far_zoom_layers` (`:1325-1364`)
  for BOTH the CPU tessellation cache and the GPU `TessellatedTile` cache.
- **Colour & line width are baked into vertices** at tessellation (per-feature `VectorStyle` lookup),
  so a **style change re-tessellates** visible tiles (bumps `style_generation` → cache miss → decode
  pool re-tessellates the visible set, not just invalidates). Accepted for the MVP (style set once);
  a future optimization moves colour to a per-draw uniform / instance attribute so only `line_width`
  needs re-tessellation (cycle-2 perf #3, arch #3). **`line_width` baked in tile-local space scales
  with zoom** (not constant screen-px) — an **accepted artifact** until Axis B shader-side stroke
  expansion (cycle-2 arch #1).

### Desktop harness first (Linux) — feature decomposition (review: arch #3, build #6)
The wgpu renderer builds only under `android-renderer`, and its `#[link(name = "android")]` /
`#[link(name = "log")]` blocks are **unconditional** (`android_renderer.rs:263-275`) — so it cannot
link on Linux as-is. Introduce a new **`desktop`** (a.k.a. `wgpu-renderer`) feature that compiles the
portable GPU core **without** Android FFI. **Two-level cfg model** (cycle-2 arch #2) — do not conflate
the target axis with the feature axis:
- `#[cfg(target_os = "android")]` — **only** the Android FFI: `#[link]` blocks, `NativeWindow`/
  `ANativeWindow` types, and the `jni_bridge` module.
- `#[cfg(any(feature = "desktop", feature = "android-renderer"))]` — the **shared GPU core** (wgpu
  device/pipeline/render loop), so it compiles under either feature. A CI smoke build of
  `--features mobile,android-renderer` **on Linux** (target ≠ android) must succeed with FFI excluded
  by `target_os` and the core intact — proving no combinatorial cfg hole.
- Route `log_*` through a shim: `__android_log_write` on Android, the `log`/`tracing` facade
  elsewhere (both facades are already transitively present via `wgpu-hal`/`reqwest`).
- Parameterize `GpuSurface::new`/`create_gpu_surface`/`RenderCommand::SurfaceCreated` over a
  raw-window-handle source instead of the concrete `NativeWindow` (winit `Window` implements
  `HasWindowHandle`/`HasDisplayHandle`; seam at `:1584-1593`); swap forced `Backends::GL` (`:1581`)
  for a desktop default.
- A winit event loop (in `examples/desktop.rs`) feeds the **same** `RenderCommand` channel
  (`:435-470`) that JNI feeds. `winit` is a **`[dev-dependencies]`/example-only** dep — it must never
  enter the shipped `cdylib`/`staticlib` mobile artifact.

The harness is the **visual verification tool** for later phases (no automated GPU test coverage).

### Vector render pass (decomposed — review: arch #5, perf)
A new pass drawn **after** the tile pass (`:1904`) and **before** present (`:1910`), iterating
`state.layers().layers()` in sorted order and drawing `MapLayer::Vector` entries. z-order (Tile <
Vector < Marker) is already in `sort_layers` (`layer.rs:198-204`, test `layer.rs:227`). The renderer
does NOT iterate the layer stack at draw time today — that iteration is new code. Split into: the
color pipeline + shader-uniform transform (T-9a), the layer-stack draw iteration (T-9b), the
decode-pool tessellation + `TessellatedTile` cache + budget + u16 chunking (T-9c), and integration
(T-9d). Engine gains an `AddVectorLayer` command/API so a caller (JNI + harness) can create a vector
layer end-to-end (T-9e). Aliased vector edges over the bilinear-filtered raster base are an **accepted
artifact** until Axis B AA — noted so visual review doesn't treat it as a bug.

## Affected Modules & Files

| Path | Change | Note |
|---|---|---|
| `Cargo.toml` (root) | Modified | Add `winit`, `mvt-reader`, `lyon`, `env_logger` (or `tracing-subscriber`) to `[workspace.dependencies]` — repo centralizes all deps. |
| `crates/osm-loader/src/content.rs` | New | `TileContent`, `RasterTile`, `VectorTile`, `TileDecoder`, `DecodeError`. |
| `crates/osm-loader/src/lib.rs` | Modified | Export `content`. |
| `crates/osm-loader/Cargo.toml` | Modified | `image` optional under `raster-decode` (default); `vector` feature → `mvt-reader`. |
| `crates/osm-loader/src/decoder_raster.rs` | New | `RasterDecoder` = current `decode_tile_bytes` body verbatim incl. `OSMRGBA1` fast-path. |
| `crates/osm-loader/src/decoder_mvt.rs` | New | `MvtDecoder` (feature `vector`) → `VectorTile`. |
| `crates/osm-renderer/Cargo.toml` | Modified | `osm-loader = { workspace = true, default-features = false }` — renderer uses only `TileContent` types, must NOT inherit `raster-decode`→`image`. |
| `crates/osm-renderer/src/layer.rs` | Modified | `TileLayer` gains a content-kind field for raster/vector negotiation. |
| `crates/osm-tile-engine/Cargo.toml` | Modified | New `desktop`/`wgpu-renderer` feature (GPU core sans Android FFI); own **`vector = ["osm-loader/vector"]`** feature; `lyon` as optional dep under the vector/GPU-renderer feature; drop direct `image`, enable `osm-loader/raster-decode`; `winit` + subscriber as `[dev-dependencies]`; `log`/`tracing` shim as optional dep. |
| `crates/osm-tile-engine/src/android_renderer.rs` | Modified | `cfg`-gate `#[link]`/`NativeWindow`/jni (target_os); shared GPU core under `any(desktop, android-renderer)`; logging shim; window-handle seam; backend default; `decode_tile_bytes` → `RasterDecoder`; `LoadedTile` → `RasterTile`; content-kind threading; `TileContent` through cache/commands; `AddVectorLayer`. |
| `crates/osm-tile-engine/src/android_renderer/vector.rs` | New (target structure) | Vector subsystem extracted into a submodule (like `jni_bridge`): color pipeline, `TessellatedTile` cache, tessellation, vector pass — to avoid growing the `android_renderer.rs` god-file (cycle-2 arch #4). |
| `crates/osm-tile-engine/src/android_renderer/jni_bridge.rs` | Modified | `cfg(target_os="android")`-gate the module; add JNI entry for `AddVectorLayer`. |
| `crates/osm-tile-engine/examples/desktop.rs` | New | winit event loop → `RenderCommand` channel; Linux. |
| `docs/mobile.md`, `AGENTS.md` | Modified | Document the raster/vector split + desktop harness once built. |

## Decisions Made

| Decision | Rationale | Alternatives rejected |
|---|---|---|
| Axis A owned by `osm-loader` (`mod content`) | Decode producer + engine consumer meet there; no new graph edge; core stays I/O-free | `osm-core` (violates no-I/O); new crate (YAGNI) |
| `RasterTile { width, height, rgba }`, flat | Keeps `image` out of the public contract | `TileContent::Raster(image::RgbaImage)` — leaks `image` up the graph |
| `TileDecoder` synchronous, replaces `decode_tile_bytes` | Decode is CPU-bound on the decode-worker pool; one decode path | `async fn decode` (drags onto tokio); decoder beside old fn (two paths) |
| Decoder routing is engine-side, keyed by layer content-kind threaded through the request | `TileSource` stays format-agnostic; decode is in the engine pool | Routing in loader (decode isn't there) |
| Tessellation on decode-pool + `TessellatedTile` cache; verts tile-local; transform in vertex shader via uniform | Matches raster decode-once/draw-cheap discipline; cache amortizes; avoids per-frame CPU re-transform of thousands of verts | Tessellate per-frame in `render()` (jank); bake NDC on CPU (defeats cache) |
| One growable vertex/index buffer per frame for vector | Mirrors raster batching; avoids N `create_buffer`/`write_buffer` per frame | Per-tile/per-layer buffers |
| `VectorTileCacheLimits` + eviction, mirroring raster | Bounded memory on mobile long-pan sessions | Unbounded vector cache (OOM risk) |
| New `desktop`/`wgpu-renderer` feature decoupling GPU core from Android FFI; `#[link]`/jni cfg-gated | The renderer can't link on Linux under `android-renderer`; needed for the harness | Building the harness under `android-renderer` (unlinkable on Linux) |
| `winit` = `[dev-dependencies]`/example only, **X11-only** (`default-features=false, features=["x11","rwh_06"]`) | Crate ships as `cdylib`/`staticlib`; winit must not enter the mobile artifact. X11-only drops the Wayland stack whose `quick-xml`/`ttf-parser` advisories `cargo audit` flagged (verified clean) | `winit` in `[dependencies]` (pollutes mobile build); default Wayland features (pulls flagged transitive deps) |
| New deps via `[workspace.dependencies]` | Repo centralizes 100% of deps; single version source | Per-crate direct version (drift) |
| MVT reader = `mvt-reader` 2.4.0 | Dedicated reader; `prost`+`geo-types`+`thiserror 2`; protoc NOT required by default (confirmed `cargo info`) | `geozero` with-mvt (heavier prost-build; documented fallback); `mvt` (writer-only); hand-rolled proto |
| Tessellation = `lyon` 1.0.19 | Fills + strokes in one dep | `earcutr`/`earcut` — fills only |
| Desktop harness first, winit + wgpu | Linux, no macOS; fast visual iteration; future desktop surface | Emulator-only iteration |
| No Axis B abstraction now | One backend; a `Renderer` trait with one impl is speculative | Building wgpu/tiny-skia/svg trait up front |

## Dependencies

New deps (Rust/Cargo; `maven-mcp` N/A). **Dependency-gate CLOSED at plan stage** — freshness via
crates.io, API studied, and `cargo audit` **actually run** (2026-07-20) against a resolved scratchpad
lockfile of all four new deps together (223 crates). All go in `[workspace.dependencies]`.

- **`winit` `0.30.13`** (Phase A) — desktop window + event loop feeding the wgpu surface; not covered
  by existing deps. Scope = **`[dev-dependencies]`/example only** — never in the shipped mobile
  artifact. **Configured `default-features = false, features = ["x11", "rwh_06"]`** (see vuln note).
  - Freshness: latest stable **0.30.13**; pre-release **0.31.0-beta.2** exists and is **not** selected
    (caret req doesn't match pre-releases). MSRV `rust-version = 1.70` (OK vs rustc 1.97.1).
  - Vulnerabilities: with winit's **default (Wayland)** features it pulls two HIGH advisories and one
    unmaintained warning, ALL confined to the Linux Wayland stack and ALL **dev-only** (winit is a
    dev-dep, never shipped): `quick-xml 0.39.4` — RUSTSEC-2026-0194 + RUSTSEC-2026-0195 (DoS), pulled
    by `wayland-scanner` (a **build-time proc-macro** parsing trusted Wayland protocol XML — not
    attacker input); `ttf-parser 0.25.1` unmaintained (RUSTSEC-2026-0192) via `sctk-adwaita` (CSD
    titlebar). **Mitigation verified: `winit` X11-only (`default-features=false, features=["x11",
    "rwh_06"]`) → `cargo audit` fully CLEAN** (188 crates, whole Wayland/quick-xml/ttf-parser subtree
    gone). `wayland-scanner` pins an old `quick-xml`, so a `cargo update` bump is not possible.
  - API: `EventLoop` + `Window: HasWindowHandle + HasDisplayHandle`, consumed by
    `wgpu::Instance::create_surface`.
  - Logging subscriber (harness only): **`env_logger` `0.11.11`**, `[dev-dependencies]` — clean. The
    `log`/`tracing` **facades** are already transitive (`log 0.4.29`, `tracing 0.1.44` via
    `wgpu-hal`/`reqwest`) — no new facade dep; the shim uses what's present.
- **`mvt-reader` `2.4.0`** (Phase C) — decode MVT protobuf → layers/features/geometry.
  - Freshness: latest stable **2.4.0** (2026-06-06). MSRV `rust-version` **unknown** (not declared) —
    verify resolution under edition-2024/resolver-3 when added.
  - Vulnerabilities: **CLEAN** (`cargo audit` 2026-07-20; no advisory on `mvt-reader`, `prost 0.13.5`,
    `geo-types 0.7.19`).
  - API (studied, `cargo info` + README, T1): `Reader::new(bytes)? → get_layer_names()? →
    get_features(layer_index)?`. Deps `prost 0.13`, `geo-types 0.7`, `thiserror 2` (matches project).
    **`prost-build`/`protoc` are OPTIONAL features, NOT default** (confirmed `cargo info`) → no
    protoc in dev/CI.
  - Fallback: **`geozero` `0.15.1`** (`with-mvt`) if a broader geo pipeline is wanted — heavier
    (`prost-build`), pre-1.0.
- **`lyon` `1.0.19`** (Phase D) — CPU tessellation → GPU triangles.
  - Freshness: facade **`lyon` 1.0.19**; its sub-crate **`lyon_tessellation` resolves to 1.0.20** —
    the earlier "1.0.19 vs 1.0.20" was facade-vs-subcrate, **not** a source discrepancy or conflict
    (both resolve together). MSRV `rust-version` **unknown** — verify when added.
  - Vulnerabilities: **CLEAN** (`cargo audit` 2026-07-20).
  - API (studied, docs.rs T1): `FillTessellator`/`StrokeTessellator` → `BuffersBuilder<VertexBuffers<
    V, u16>, _>` with custom `FillVertexConstructor`/`StrokeVertexConstructor`. **No built-in AA**
    (confirmed) → MSAA/FXAA is a later Axis-B concern.

> **Gate status: CLOSED.** identity + freshness + API + vulnerability scan all done at plan stage.
> Only real finding = winit's Wayland-stack advisories, dev-only and mitigated by the X11-only config
> above (empirically re-audited clean). Re-run `cargo audit` against the real workspace `Cargo.lock`
> once each dep is actually added (standard practice), but no open gate item remains.

## Risks & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Losing the `OSMRGBA1` raw-RGBA cache fast-path when moving `decode_tile_bytes` | critical | Characterization test on **both** branches captured **before** refactor (T-3); move body 1:1 incl. fast-path + comment. |
| `image` leaking into `osm-renderer` public API / build tree | critical | Flat `RasterTile`; `image` optional behind `raster-decode`; `osm-renderer` sets `osm-loader { default-features = false }`; check via **isolated** `cargo tree -p osm-renderer` + grep for no `image::*` in `osm-loader`/`osm-renderer` public API (`ast-index api`) — NOT a `--workspace` tree (would false-green under feature unification). |
| Vector tessellation per-frame → jank | critical | Tessellate on decode-pool; `TessellatedTile` cache; `render()` draws prepared buffers only (T-9c). |
| Unbounded vector memory on mobile long-pan | major | `VectorTileCacheLimits` + eviction mirroring raster (T-9c). |
| Desktop GPU core can't link on Linux under `android-renderer` | major | New `desktop` feature; cfg-gate `#[link]`/jni; logging shim (T-1). |
| `winit` polluting the shipped mobile artifact | major | `winit` = `[dev-dependencies]`/example only; verify with `cargo tree -p osm-tile-engine --features mobile,android-renderer -e normal -i winit` returning nothing (the `-e normal` edge filter excludes dev-deps; a plain `cargo tree -i` WOULD list a dev-dep — cycle-2 build #1) (T-2). |
| Decode pushed onto tokio, degrading fetch | major | `TileDecoder` synchronous; stays on decode-worker pool. |
| MVT decode **and lyon tessellation** starving raster in a 1–2-worker pool (head-of-line) | major | Tessellation (T-9c) is usually costlier than MVT decode and runs on the same pool — measure P95/P99 of **decode + tessellation** on a dense fixture (T-6 decode, T-9c tessellation); if heavy, reserve a worker / add a queue cap or priority so raster tiles aren't blocked (cycle-2 perf #2). |
| Dependency vulnerabilities | major → resolved | `cargo audit` run at plan stage: `lyon`/`mvt-reader`/`env_logger` clean; winit's Wayland stack (`quick-xml` CVEs build-time, `ttf-parser` unmaintained) is dev-only and mitigated by the X11-only winit config (re-audited clean). Re-run on the real workspace lockfile when deps land. |
| Vector layer served under raster-only `Accept` | minor | Content negotiation by **URL template** per layer (Accept keeps its `*/*;q=0.8` fallback); `TileSource` untouched (T-7). |
| `u16` index overflow on dense tiles | minor | Chunk into multiple draw calls at 65535-vertex boundary (T-9c). |
| Unknown MSRV of `lyon`/`mvt-reader` vs edition-2024/resolver-3 | minor | `cargo info` MSRV check in each dep gate; pin a working version if resolution drifts. |

## Verification & Sources

| Source of truth | Type | Status | Sufficient for verification? |
|---|---|---|---|
| Existing 36 workspace unit tests | before-state baseline | present | Partial — tile selection (`camera.rs`), layer order (`layer.rs:227`), cache/fetch (`source.rs`); NOT GPU/decode/threading. |
| Characterization test on `decode_tile_bytes` both branches | before-state baseline | to-capture-before-impl (T-3) | Yes for the raster-decode refactor. |
| Desktop harness rendering the local raster server `http://localhost:8080/tile/{z}/{x}/{y}.png` | behavioral baseline (visual) | server ready; harness to-build (T-1/T-2) | Yes for GPU output — only practical "raster unchanged" + vector-visible check; no automated GPU test infra. |
| MVT tile from `http://localhost:3000/planet_osm_line/{z}/{x}/{y}` (single line layer) | test fixture | server ready; capture at T-6 | Yes for decode — assert layer `planet_osm_line`, LineString features, per-layer extent. |
| Tessellation unit test (geometry → vertex/index counts) | unit test | to-write (T-9c) | Yes for tessellation logic — the non-visual half of the vector pass. |

**Complexity score (1–10):** 8 — band: tested (7–8) (qa-and-testing §0). The user confirms or
overrides at the gate. Multi-phase, touches the render pipeline, adds deps; no auth/payment/PII/
data-migration → not critical band.

**Testing strategy (pyramid levels):** L0 build always + L1 static (`cargo clippy --all-targets
--all-features`, `cargo fmt --all --check`) + L2 unit tests on the **logic** surfaces:
characterization test for raster decode (T-3), MVT decode → `VectorTile` on a fixture (T-6),
tile-local→screen transform (T-8), and lyon tessellation → vertex/index counts (T-9c). L2 tops the
ladder. **GPU render passes have no automated coverage** (no headless GPU test infra) — verified
**visually via the desktop harness**; documented, tracked gate exception (qa-and-testing §1) for the
render-pass tasks (T-2, T-9a/b/d), NOT a silent skip. Public symbols added to `osm-loader`
(`TileContent`, `RasterTile`, `VectorTile`, `TileDecoder`) are exercised by the decode tests
(public-API floor, qa-and-testing §1).

## Out of Scope

- **Axis B render backends** (`Renderer` trait, tiny-skia CPU fallback, SVG export).
- **Moving markers / `MarkerAnimation` / render-loop `tick`.**
- **Anti-aliasing** (MSAA/FXAA) for vector geometry — deferred to Axis B.
- **Full Mapbox GL style spec** — only a minimal local `VectorStyle`.
- **Text / label placement.**
- **iOS / desktop-on-macOS harness** — harness targets Linux.

## Open Questions

- [resolved] Dependency-gate: user chose to close it now — `cargo audit` installed and run at plan
  stage; gate CLOSED (see Dependencies). No blocking item remains.
- [non-blocking] Desktop harness placement: `crates/osm-tile-engine/examples/desktop.rs` (chosen) vs
  a dedicated `crates/osm-desktop` bin later if it grows.
- [non-blocking] New GPU-core feature name: `desktop` vs `wgpu-renderer` — decide at T-1 from what
  reads cleanest against the existing `android-renderer` grouping.
- [non-blocking] Does the default **mobile** artifact include the `vector` decoder, or is vector
  desktop-only for the first iteration? (T-9e builds `mobile,android-renderer` without `vector`.)
  `TileContent`/`VectorTile` data types are never feature-gated, so the mobile build compiles either
  way; decide whether `mobile` pulls `vector` before T-9e (cycle-2 build #3).
