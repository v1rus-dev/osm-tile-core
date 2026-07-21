---
type: plan
slug: marker-phase0
date: 2026-07-21
status: approved
spec: docs/specs/2026-07-20-marker-system.md
risk_areas: [perf-critical, public-api, cross-layer-transform]
review_verdict: pass
---

# Plan: Marker System — Phase 0 (Rendering foundation, performance & full public API)

## Context & Decision

The decision is made and specified: `docs/specs/2026-07-20-marker-system.md` (approved).
This plan covers **Phase 0 only**. Groundwork (HUD decouple + `wgpu` 29→30) is already
committed as `10cd7ce` on `feature/markers`; the marker GPU shaders are therefore written
against wgpu 30 from the start.

**Phase 0 delivers two things at once:**
1. The **entire public API surface for all phases** (config value objects in `osm-renderer`),
   so the contract never breaks between phases (spec §Acceptance "the public API types they
   exercise are all defined in Phase 0").
2. The **rendering foundation + performance path**: instanced GPU marker pass, procedural SDF
   default points, `markers_dirty` idle-cost gate, layer-stack z-order walk, criterion bench.

Phase 0 acceptance criteria (cite, do not restate — see spec): **AC-1, AC-2, AC-3, AC-4,
AC-5, AC-6, AC-7, AC-8** plus the foundational cross-cutting **AC-25** (markers_dirty),
**AC-26** (mobile graph clean), **AC-27** (multiple marker layers + `Tile < Vector < Marker`
z-order), **AC-28** (declarative `MarkerFilter: Clone + PartialEq` — delivered by the config
types in T-1/T-3), **AC-29** (deterministic stacking). Phases 1–4 ACs are out of scope for
*behavior* but their public *types* are defined here.

## Investigation findings (ground truth, this repo)

Corrections/confirmations vs. the spec's file table, gathered read-only:

- **`RenderState` lives in `osm-renderer`** (`render_state.rs`), imported by the engine — it is
  a **pure** type. So adding a `MarkerStore` to `RenderState` (spec's "native single source of
  truth") stays wgpu-free and does **not** breach crate layering. `osm-tile-engine` only reads
  the store to build GPU instances. (Spec's "marker store added to RenderState" is correct; the
  file lives in the pure crate, so no layering risk.)
- **`RenderError` already has** `InvalidMarkerZoomRange` and `InvalidClusterRadius`
  (`error.rs:29-33`); reuse them, add only new icon/text/anim validation variants.
  `pub type TileError = RenderError` (`lib.rs:23`) — `marker.rs`/`map_state.rs` `TileError` IS
  `RenderError`.
- **`MarkerLayer` is an empty shell** (`layer.rs:72-75`, only `common`). The
  `Tile < Vector < Marker` z-order already exists in `sort_layers` (`layer.rs:192-207`), proven
  by `layer_stack_sorts_by_z_index_type_and_id`.
- **Grid clustering already exists** (`map_state.rs:162-211`), pull-based/on-demand, no dirty
  cache. Phase 0 does NOT need to touch clustering behavior; it only defines the `ClusterOptions`
  / `ClusterAlgorithm` / `ClusterStyle` **types** (behavior is Phase 2). `map_state.rs` is left
  functionally unchanged in Phase 0.
- **Marker constructor today is positional**: `Marker::new(id, lat, lon, kind, min_zoom,
  max_zoom)` (`marker.rs:18`). Refactor to `Marker::new(id, GeoPoint, MarkerOptions) -> Result`
  is a **breaking public-API change** (allowed by spec §Decisions "MarkerOptions struct").
  **`kind: String` must NOT be dropped** — `MarkerFilter::ByKind(set)` (AC-28) filters on it and
  the mobile facade round-trips it in **both** directions (`MobileMarker.kind`↔`Marker.kind`,
  `try_into_marker`/`try_from_marker` in `mobile.rs`). Decision: `kind` moves **into
  `MarkerOptions`** (config-carried classification) and `Marker` exposes a `kind()` accessor.
  Callers to update: `mobile.rs` (both `MobileMarker`→`Marker` AND `Marker`→`MobileMarker`
  mappings, preserving `kind`), `map_state.rs` tests, `marker.rs` tests.
- **The camera transform math is pure and already single-sourced** in `osm-renderer/camera.rs`
  (`project_to_world_pixels` via `MapProjection::WebMercator`, `focal_px`, `visible_tiles`
  rotation-about-focal). **No NDC/GPU type leaks** (verified: zero `ndc|wgpu|vertex|shader` hits
  in `osm-renderer/src`). The engine's `ViewRotation` (`android_renderer.rs:3951-4013`) is the
  single NDC rotation impl and is already **derived from** `focal_px` + `bearing`. Phase 0 adds
  a pure **geo→screen-pixel** anchor-placement function here (the hit-test uses it directly; the
  marker GPU uniform is built to match it) — no parallel reimplementation.
- **No inverse projection** (world-pixels→geo) exists in `osm-core`. Phase 0's hit-test is
  **screen-space** and does not need it (spec §Technical Approach). The inverse is a **Phase 4**
  prerequisite (movement/tracking) — **deferred**, not built here.
- **The `TileTransform` + dynamic-offset uniform + `ViewRotation`** pattern
  (`android_renderer.rs:1146-1179, 3689-3831, 3951-4013`, WGSL `VECTOR_SHADER` 98-136) is the
  exact "world-pos-once + camera-in-shader" precedent to copy. **No `StepMode::Instance` exists
  anywhere yet** — the marker pass is the first instanced draw in the codebase.
- **The frame draws a single `TileFormat` per renderer instance** (`render_frame` uses a fixed
  `self.format`); there is **no layer-stack walk** in `GpuSurface::render` today. The z-order
  dispatch loop is net-new (spec §"Layer-stack integration (net-new work)").
- **`FrameOverlay` is `#[cfg(not(target_os="android"))]`** (`android_renderer.rs:1275`),
  desktop-only, post-map — it cannot host markers (confirmed; markers go in a first-class pass).
- **Build**: `criterion` and `etagere` are **NOT yet in any manifest** (approved through the
  gate but unadded). **Phase 0 needs only `criterion`** (dev-dep, for the bench) — `etagere`,
  `glyphon`, `resvg`/`tiny-skia` are **Phase 1+** (Phase 0's default points are procedural SDF,
  no atlas). No `benches/` dir exists. Features: `desktop` and `android-renderer` both pull
  `dep:wgpu`; `mobile` pulls only `uniffi`. `marker-render` must be a **new leaf feature** the
  two GPU builds opt into, never referenced by `mobile`; `default = []` unchanged. Verified today
  the mobile-only graph is free of wgpu/etagere/glyphon (AC-26 baseline holds).
- **Tests** are 100% inline `#[cfg(test)] mod tests`. Baseline: `cargo test --workspace
  --no-default-features` = 74; `--features osm-tile-engine/desktop` = 82 (recorded in
  `swarm-report/marker-system-baseline.md`).

## Technical Approach

**Two-crate split (locked by the spec's architecture review):**

- **`osm-renderer` (pure, wgpu-free)** — all public config/model types, the marker store, the
  stacking-order key, the pure geo→screen anchor transform, the hit-test foundation. Everything
  the mobile facade can reach stays plain-data (bytes/path/id, RGBA color, plain numbers) — never
  a decoded image, font handle, or GPU type.
- **`osm-tile-engine` (GPU, feature `marker-render`)** — the instanced pipeline + WGSL, the new
  `RenderCommand`s, the `markers_dirty` gate on the worker, the layer-stack walk. Gated so it
  compiles into `desktop`/`android-renderer` but never a `mobile`-only build.

**Rendering backbone.** One instanced pipeline draws every default-point marker: a unit-quad
vertex buffer (`step_mode Vertex`) + a per-instance buffer (`step_mode Instance`) holding
`{world_pixel_position_z0, size_px, color/tint, anchor_norm, pixel_offset, screen_rotation,
alpha, shape/stroke params, min_zoom, max_zoom}`. Issued as a single `draw_indexed(0..6, 0..N)`
(AC-2). **World-pixel position is stored once, relative to a re-based floating origin `R`**
(z0-space, see Decisions — f32-precision); the **vertex shader** applies the per-frame camera
transform (the `R − camera_center` residual from the uniform, `scale = 2^camera.zoom`, `focal`
pivot, rotation-about-pivot) via a small uniform. This
is *conceptually* the vector path's "camera-as-uniform" idea, but it is **net-new WGSL**: the
vector shader receives a pre-baked matrix computed per-tile on the CPU each frame, whereas the
marker shader computes the transform from raw camera scalars itself (so that a camera-only move
is a pure uniform write with zero CPU instance work). It must reproduce `ViewRotation::new`'s
aspect-corrected rotation-about-`focal` numerically — the pure↔`ViewRotation` equivalence test
(T-9) is the guard. Consequence: pan/zoom/rotate is **one uniform update, not a CPU rebuild**; the instance
buffer is rebuilt only when `markers_dirty` is set (AC-25/AC-6). Markers are **billboard**: the
anchor world-position goes through the full transform incl. rotation-about-`focal_px`, then the
anchor-norm, pixel offset, `screen_rotation`, and quad extent are applied in **screen space after**
rotation (AC-4). Default points render via a **procedural SDF fill in the fragment shader**
(shape/color/size/stroke from `DefaultPointStyle`) — **no atlas, no Phase-1 rasterizer** (AC-7).
Per the Phase-0 open question, icons (Phase 1) will start with a plain fixed-size raster atlas;
Phase 0 has no atlas at all.

**Layer-stack z-order walk (net-new) — Phase 0 form is the interim explicit step, by
constraint.** `TileFormat` (Raster xor Vector) is chosen **once** at renderer construction and is
baked into the tile-loader's decoder + the worker's fixed `self.format`; a single renderer
instance never draws both raster and vector tiles simultaneously today. A fully data-driven walk
that dispatches `Tile`→raster **and** `Vector`→vector per layer would require restructuring the
tile-loading/decoding pipeline — **out of Phase 0 scope**. Therefore Phase 0 ships the
spec-sanctioned interim: after the existing single-format tile/vector pass, add the **marker
pass** as an explicit step (`LoadOp::Load`, same encoder, before the single `queue.submit`),
honoring `Tile/Vector < Marker` and iterating the stack's `MarkerLayer`s in z-order for the
marker instances. The general data-driven multi-format walk is recorded as a **future item**, not
a Phase-0 risk-contingent choice. Multiple coexisting marker layers (AC-27) are fully supported
now (they feed the instance build per the first-match-wins rule).

**Per-marker zoom visibility is resolved in the shader, NOT by CPU per-frame filtering (AC-5 ⨯
AC-25).** `min_zoom`/`max_zoom` are per-instance attributes uploaded **once** (only on
`markers_dirty`); the current continuous/snapped zoom flows through the **per-frame camera
uniform**; the vertex shader collapses an out-of-range instance to a degenerate/zero-area quad
(or the fragment `discard`s). This is mandatory: filtering the instance list on the CPU per frame
would rebuild the instance buffer on every zoom step — and zoom is part of the AC-6 scripted
pan/zoom/rotate path — directly violating "pan/zoom/rotate is one uniform update, not a CPU
rebuild" (AC-25/AC-6). Layer-level visibility/opacity/filter still gate on the CPU (they change
rarely and set `markers_dirty` when they do).

**Marker state (single source of truth).** A new `MarkerStore` type + mutation API
(upsert/remove/clear/selection) is defined once in `osm-renderer/marker_store.rs`. On the native
(desktop-first) path it is owned by `RenderState`, fed by new `RenderCommand`s
(`UpsertMarkers`/`SetMarkerLayer`/`Select`) mirroring `SetCamera`. The mobile facade's `MapState`
keeps its **existing** HashMap store unchanged in Phase 0 (mobile render path is a Future Phase);
migrating `MapState` onto `MarkerStore` is explicitly deferred to avoid scope creep — the *type*
is shared-ready, only the native owner is wired now.

**Stacking order (AC-29).** A pure deterministic sort key in `osm-renderer`: (layer `z_index`
asc → `pinned`/selected last → descending latitude/screen-Y → `MarkerId` tiebreak). No depth
test; later instances paint on top. The hit-test scans this exact order in reverse.

**`markers_dirty` idle-cost gate (AC-25).** A flag distinct from `needs_render`, living on the
worker (`RendererWorker`, where `needs_render` already lives — not on the pure `RenderState`).
Set only by a marker set/style/layer change (and, later, an active animation). A frame fired by
an unrelated trigger (tile prefetch) with `markers_dirty` clear performs **zero** instance-buffer
rebuilds/uploads, verified by an instrumentation counter.

**The gate cannot be bypassed by a direct store mutation.** `MarkerStore` carries a monotonic
**mutation-generation counter** bumped by every mutator (upsert/remove/clear/select). The worker
snapshots the last-uploaded generation; `markers_dirty` is derived as `store.generation() !=
last_uploaded_generation` (the command arms also set the flag for immediacy). So even a future
caller that mutates `RenderState`'s store outside the command path still triggers exactly one
rebuild — the invariant "any store mutation ⇒ at most one rebuild, an unrelated frame ⇒ none"
holds structurally, not by convention.

**Hit-test foundation (AC-19 is Phase 3; Phase 0 lays the pure base).** Phase 0 creates
`hit_test.rs` with the screen-space footprint scan signature + the shared transform usage, and
the stacking-order reverse-scan; full tap-event wiring is Phase 3. Kept minimal to serve AC-29's
"hit-test scans this exact order in reverse" contract without pulling Phase 3 interaction scope.

**Headless GPU harness (net-new, shared by tests and the bench).** `GpuSurface::new` always
requires a real window (`SurfaceSource::Desktop`/`Android`) — there is **no windowless device
path today**. Both the automated GPU checks (AC-2 single-draw-call, AC-6 bench) need one, so
Phase 0 extracts a **surface-independent device/adapter helper** (`request_adapter{
compatible_surface: None }` → `request_device`) reused by the bench and any device-backed test.
The bench's device additionally requests `Features::TIMESTAMP_QUERY` (the shipped windowed device
keeps `Features::empty()` — the feature is NOT added to the live render path). Testability split
to avoid over-needing a GPU: the **AC-25 rebuild-decision counter is tested at the worker level
with `gpu: None`** (existing tests already build a bare `RendererWorker` this way) — the "would we
rebuild?" decision is pure and needs no device; the **AC-2 single-`draw_indexed` property** is
asserted through the headless device in the bench/an integration test (or, if the sandbox lacks a
GPU adapter, documented as harness-verified by the user — the decision logic that emits exactly
one draw is still unit-checkable).

**Performance is empirical (AC-6) — and the measurement must not be masked by vsync.** A
criterion bench measures added marker-pass cost at 1k/10k against the spec §"Benchmark
methodology" (release, reference-HW recorded, ≥100 warm-up + ≥200 measured frames, p95,
added-cost = frame(N)−frame(0) on a scripted pan/zoom/rotate path). Threshold: ≤2 ms p95 at 10k,
≤0.3 ms p95 at 1k. Two measurement pitfalls the codebase forces us to address explicitly (there
is **no** `PresentMode` config and **no** timestamp-query infra anywhere today):

1. **No swapchain/vsync in the bench.** Render to an **offscreen texture** (own device/queue, no
   window surface) so frame time is not quantized to the ~16 ms display interval (default `Fifo`
   would mask a ≤2 ms delta). The bench does not reuse the windowed `desktop.rs` present path.
2. **GPU-side timing, not CPU wall-clock around `submit()`.** Measure the marker pass with wgpu
   **`TIMESTAMP_QUERY`** (`write_timestamp` bracketing the marker render pass → resolve into a
   query buffer → map/readback), with `device.poll(PollType::Wait)` to serialize iterations. If
   the reference machine's backend lacks `Features::TIMESTAMP_QUERY`, fall back to CPU timing of
   an offscreen render with an explicit `poll(Wait)` fence per frame and **record which method was
   used** in the committed output. `frame(N)−frame(0)` uses the same method for both terms.

`criterion` does not report p95 out of the box (mean/median/std only). Use
`Bencher::iter_custom` to collect a `Vec<Duration>` of ≥200 per-frame samples and compute p95
manually from the sorted vector — criterion is the harness (warm-up/repeat control), not the
statistic source. A number on an unnamed machine, or a p50 dressed as p95, is not acceptance —
the reference-machine spec **and the timing method** are committed with the output.

## Affected Modules & Files

| Path | Change | Note |
|---|---|---|
| `crates/osm-renderer/src/marker_style.rs` | **New** | ALL public config value objects (see Decisions). Plain data, `Clone + PartialEq`, `validate()`-guarded. |
| `crates/osm-renderer/src/marker.rs` | Modified | `MarkerOptions` + `Marker::new(id, GeoPoint, MarkerOptions) -> Result` (breaking); keep `validate()`. `IconId` newtype. |
| `crates/osm-renderer/src/layer.rs` | Modified | Fill `MarkerLayer` (per-layer zoom range, `MarkerFilter`, `ClusterOptions`); preserve `MapLayer` `#[derive(Clone, PartialEq)]`. |
| `crates/osm-renderer/src/marker_store.rs` | **New** | `MarkerStore` (single type) + mutation/selection API; used by native path via `RenderState`. |
| `crates/osm-renderer/src/hit_test.rs` | **New** | Pure screen-space footprint scan signature + reverse stacking-order scan (foundation; full events Phase 3). |
| `crates/osm-renderer/src/camera.rs` | Modified | Pure geo→screen-pixel anchor transform (rotation-about-`focal_px` + insets) as single source of truth; rotated+inset regression test (AC-3). |
| `crates/osm-renderer/src/render_state.rs` | Modified | `RenderState` owns a `MarkerStore`; accessors + marker mutation. |
| `crates/osm-renderer/src/error.rs` | Modified | Add icon/text/anim validation variants (reuse existing zoom/cluster variants). |
| `crates/osm-renderer/src/lib.rs` | Modified | Re-export all new public types. |
| `crates/osm-tile-engine/src/marker_render/mod.rs` (+ `pipeline.rs`, `shader.wgsl` inline) | **New** (feature `marker-render`) | Instanced pipeline + WGSL (unit-quad + instance buffer, camera-in-shader uniform, SDF default-point fragment). |
| `crates/osm-tile-engine/src/android_renderer.rs` | Modified | Layer-stack z-order walk in `render`; marker pass (`LoadOp::Load`) after tile/vector; new `RenderCommand::{UpsertMarkers,SetMarkerLayer,Select}` (+ `Debug` arm + facade methods + worker arms); `markers_dirty` on worker distinct from `needs_render`; instrumentation counter for AC-25/AC-2; marker uniform built from the shared transform + reused `ViewRotation`. |
| `crates/osm-tile-engine/Cargo.toml` | Modified | New `marker-render` feature ⊂ `desktop` & `android-renderer`, never `mobile`; wire `criterion` dev-dep + `[[bench]]`. |
| `crates/osm-tile-engine/src/mobile.rs` | Modified | Update **both** mappings — `MobileMarker`→`Marker` (`try_into_marker`) AND `Marker`→`MobileMarker` (`try_from_marker`) — for the new `Marker::new(GeoPoint, MarkerOptions)` signature, preserving `kind` round-trip (keep mobile behavior identical). |
| `crates/osm-tile-engine/examples/desktop.rs` | Modified | Marker-spawn hook (1k/10k) + scripted camera path for the bench/demo. |
| `crates/osm-tile-engine/src/marker_render/mod.rs` (device helper) | **New** | Surface-independent wgpu device/adapter helper (`compatible_surface: None`) reused by tests + bench; `GpuSurface::new` needs a window, this does not. |
| `crates/osm-tile-engine/benches/marker_pass.rs` | **New** | Criterion bench: added marker-pass cost at 1k/10k (AC-6), offscreen + `TIMESTAMP_QUERY` + `iter_custom` manual p95. |
| `docs/plans/marker-phase0/benchmark-results.md` | **New** | Committed AC-6 output: p95 @ 1k/10k, reference-machine spec, timing method, distribution note. |
| `Cargo.toml` (workspace) | Modified | Add `criterion` to `[workspace.dependencies]`. |
| `AGENTS.md` | Modified | Correct the "native GPU rendering can live in osm-renderer later" line (GPU stays in engine). |

## Decisions Made

| Decision | Choice | Rationale |
|---|---|---|
| Config types module name | `marker_style.rs` (single new module) | Spec offered `style.rs`/`marker_style.rs`; `marker_style` is unambiguous next to a future generic `style`. |
| Full API up front | Define all phases' config types now (`MarkerOptions`, `MarkerStyle`, `DefaultPointStyle`, `IconSource`, `IconId`, `MarkerIcon`, `Anchor`, `TextStyle`, `LabelPlacement`, `MarkerFilter`, `ClusterOptions`, `ClusterAlgorithm`, `ClusterStyle`, `MarkerAnimation`/easing) | Spec owner requirement — public contract must not break between phases. Later-phase *behavior* stays unimplemented; types compile + validate now. |
| `ClusterAlgorithm::Hierarchical` | Do **not** expose the variant in Phase 0 | Spec AC-15: "exposed only if implemented (no dead public variant)". Phase 0 exposes only `Grid`. |
| Growing enums get `#[non_exhaustive]` | Enums that will gain variants later — `ClusterAlgorithm` (Hierarchical, Phase 2), `IconSource`, `MarkerAnimation` — are `#[non_exhaustive]`; genuinely closed sets (`Anchor`, `LabelPlacement`, `MarkerShape`, `MarkerFilter`) stay exhaustive | The "public contract must not break between phases" goal is defeated if adding a variant is a breaking change for downstream `match`. `#[non_exhaustive]` on the ones we KNOW will grow keeps the addition non-breaking; closed sets stay exhaustive so consumers get compile-time completeness. `MarkerFilter` is a closed algebra (adding a combinator is rare and would be a deliberate breaking bump). |
| `kind` classification | Moved into `MarkerOptions`; `Marker::kind()` accessor; round-tripped through the mobile facade both ways | `ByKind` filter (AC-28) and the existing mobile `MobileMarker.kind` both depend on it — dropping it breaks both. |
| **`Marker` field shape** — keep `lat`/`lon` as **flat `pub f64` fields**; only `kind`/`min_zoom`/`max_zoom`/config move into `MarkerOptions` | `map_state.rs:198-199` (production grid-clustering centroid math) reads `marker.lat`/`.lon` directly. Keeping them flat is what makes the "`map_state.rs` untouched" guarantee true; `Marker::new(id, GeoPoint, MarkerOptions)` unpacks the `GeoPoint` into these fields. `is_visible_at_zoom()` reads `self.options.{min,max}_zoom`; `point()` rebuilds a `GeoPoint`. `mobile.rs` (which reads `kind`/`min_zoom`/`max_zoom`) IS edited (already in T-2 scope). |
| **Marker world-pixel storage space (f32 precision) — floating origin.** Store each instance's position **relative to a re-based reference origin `R`** (in z0 world-pixel space), not as an absolute z0 position. The `world − R` and `R − camera_center` subtractions are done in **f64 on the CPU**; only the small residuals are cast to f32. | Storing at z0 (magnitude ≤256) does **not** by itself fix precision — f32 relative precision is scale-invariant, so subtracting two near-equal ~150-magnitude f32 values **in the shader** loses low mantissa bits (catastrophic cancellation), and `· 2^zoom` amplifies the error to whole pixels above ~z16 (empirically ~1px@z16, ~8px@z19, ~16px@z20), silently failing AC-3. The fix is the **floating origin**: the instance stores `rel_offset_z0 = world − R` and the per-frame uniform carries `origin_minus_center = R − camera_center`, both computed in f64 and kept tiny (R re-based to the camera center on each rebuild). The shader sums the two small f32 operands → `world − camera_center` without cancellation. `R` follows the camera only on a teleport-scale pan (screen-pixel budget `2²¹`px ≈ a thousand viewport widths; derivation in `android_renderer::MARKER_ORIGIN_REBASE_PX`), so an ordinary move never rebuilds (AC-25). Guarded by the f64 equivalence test **and** an f32 CPU-mirror test at z18/z20/z22. |
| **Marker vertex-shader camera math is NEW, not a `ViewRotation`/vector-path reuse** | The vector path recomputes a fully-baked NDC matrix+offset **per tile, per frame on the CPU** and issues one draw per tile — it is NOT world-pos-once-camera-in-shader. The marker shader is the codebase's first to compute the camera transform (center/scale/focal/bearing) from raw scalars in WGSL; it must re-derive `ViewRotation::new`'s aspect-corrected rotation-about-pivot numerically. Treated as a higher-risk task, guarded by the pure↔`ViewRotation` equivalence test. |
| **markers × multiple layers (AC-2 vs AC-27)** — **first-matching-layer-wins in z-order**; one instance per marker | One shared `MarkerStore`; each `MarkerLayer` applies its own `MarkerFilter` over it. To keep AC-2's single `draw_indexed` and avoid double-draw, the instance-buffer build walks layers in z-order and emits **one** instance per marker for the first layer whose filter matches, baking that layer's opacity into the instance alpha and its `z_index` into the AC-29 stacking key. |
| `markers_dirty` bypass-proofing | `MarkerStore` mutation-generation counter; worker derives dirty from generation delta | A public store mutator called outside the command path must not silently defeat AC-25. |
| Marker constructor | Breaking change to `Marker::new(id, GeoPoint, MarkerOptions)` | Spec §Decisions; 10-field positional `new` doesn't scale. Update all callers in the same task. |
| `map_state.rs` clustering | Untouched in Phase 0 | Clustering behavior is Phase 2; Phase 0 only defines the *types*. Minimal-diff. |
| `MarkerStore` owner | `RenderState` (native path) only; `MapState` (mobile) unchanged | Desktop-first; mobile render path is a Future Phase. Shared *type* defined; native owner wired. |
| Default-point rendering | Procedural in-shader SDF, no atlas | AC-7 — Phase 0 has zero dependency on the Phase-1 rasterizer/atlas. |
| Phase-0 deps added | `criterion` only (dev-dep) | `etagere`/`glyphon`/`resvg` are Phase 1+ (atlas/text); Phase 0 needs none. Keeps AC-26 trivially green. |
| `marker-render` feature | New leaf feature; `desktop`+`android-renderer` opt in; never `mobile` | AC-26 standing gate; matches the existing `dep:wgpu`-gating shape. |
| Inverse projection (world→geo) | Deferred to Phase 4 | Phase 0 hit-test is screen-space; inverse serves movement/tracking (Phase 4). Not built now. |
| `markers_dirty` location | On `RendererWorker` (engine), beside `needs_render` | The pure `RenderState` must stay render-agnostic; the idle-cost gate is a render concern. |
| Layer-walk form | Interim explicit marker-pass step, then generalize to data-driven walk | Spec-sanctioned; both satisfy `Tile<Vector<Marker` + multi-layer (AC-27). |
| Hit-test scope in Phase 0 | Pure foundation only (footprint scan + reverse stacking scan); no tap events | Full interaction is Phase 3; AC-29 only needs the reverse-scan contract to exist. |

## Dependencies (plan-stage gate — `rules/dependencies.md`)

Only **one** dependency is added in Phase 0. (The broader marker dep set — `etagere`,
`resvg`/`usvg`/`tiny-skia`, `glyphon`/`cosmic-text`/`fontdb` — was already studied and CVE-scanned
in the spec's dependency gate but is **Phase 1+**; not added here.)

**`criterion`** — dev-dependency (benchmark harness for AC-6). Role: statistical benchmarking
(warm-up, p95, sample distribution) — no std alternative gives p95/among-run stats.
- **Latest stable:** to be resolved via `maven-mcp`-equivalent for crates — `cargo search criterion` / crates.io — at implementation time (memory notes `0.8.2` was gate-approved; re-confirm latest stable before editing `Cargo.toml`).
- **Vulnerabilities:** re-run `cargo audit` after adding; spec's gate recorded it clean.
- **API surface:** `criterion::{criterion_group, criterion_main, Criterion}`, `bench_function`,
  custom measurement for the "added cost = frame(N) − frame(0)" delta. `harness = false` on the
  `[[bench]]` target. Verify current API against docs.rs at implementation.
- Confined to `[dev-dependencies]` / a `marker-render`-gated `[[bench]]`; never enters the
  shipped cdylib/staticlib graph → AC-26 unaffected.

## Risks & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Transform double-implementation** (pure geo→screen in pixel-space vs. engine NDC `ViewRotation`) drifts → markers slide off their geo point under rotation/insets (AC-3). This is the single riskiest coupling. Note: the pure transform (pixel-space) and `ViewRotation` (NDC, aspect-corrected) are, by construction, **two representations of the same rotation** — "derived from" means they must agree numerically, not literally share the rotation code (the pure crate cannot emit NDC). | High | Both are built from the **same scalars** (`bearing`, `focal_px`, continuous zoom scale) and the single `project_to_world_pixels`. Mandatory **equivalence test** (in the engine crate, where `ViewRotation` lives): a set of geo points at bearing≠0 + non-zero insets, projected through (a) the pure geo→screen transform and (b) `ViewRotation`, must land on the same screen pixel (≤1 px). Plus the pure AC-3 regression test in `osm-renderer`. A GPU-capture/screen-predict check in the demo cross-validates visually. |
| **Breaking `Marker::new`** misses a caller → build break on a feature not built by default (`mobile`). | Med | Update `mobile.rs` + all tests in the same task; verify `cargo test --workspace --no-default-features`, `--features osm-tile-engine/desktop`, AND `-p osm-tile-engine --features mobile` all build+pass. |
| **First instanced pipeline** in the codebase — `StepMode::Instance` + per-instance attribute layout has no local precedent; wgpu-30 instance-buffer API must be verified, not memorized. | Med | Verify wgpu 30 `VertexBufferLayout { step_mode: Instance }` + `draw_indexed(indices, base_vertex, instances)` against docs.rs/wgpu 30 before writing; model the buffer-grow path on the existing vector `next_power_of_two` upload. |
| **f32 world-pixel precision at high zoom** — the subtraction of two near-equal world-pixel positions in f32, amplified by `· 2^zoom`, drifts markers off their geo point above ~z16 (~8px@z19), silently failing AC-3. Storing at z0 does **not** help (f32 relative precision is scale-invariant). | High | **Floating origin** (see Decisions): store `rel_offset_z0 = world − R` per instance and `origin_minus_center = R − camera_center` in the uniform, both subtracted in **f64 on the CPU** with only the small residuals cast to f32; the shader sums the two tiny operands (no cancellation). `R` re-based to the camera center per rebuild, following the camera only on a teleport-scale pan (screen-pixel budget, `MARKER_ORIGIN_REBASE_PX`) so AC-25 holds. Verified by the f64 equivalence test + an **f32 CPU-mirror test at z18/z20/z22** (drift ≪1px). |
| **No windowless device path** — `GpuSurface::new` needs a real window; GPU tests + bench cannot construct a device. | Med | Extract a surface-independent device helper (see Technical Approach § Headless GPU harness); test AC-25 at the worker with `gpu: None`; the bench owns its own `TIMESTAMP_QUERY` device. |
| **Full data-driven layer-walk not reachable in Phase 0** — `TileFormat` is renderer-lifetime-fixed and baked into tile decoding. | Low | Ship the interim explicit marker-pass step (spec-sanctioned); record the general multi-format walk as a future item. `Tile/Vector < Marker` + multi-marker-layer still hold. |
| **`markers_dirty` leaks into idle frames** → AC-25 fails silently. | Med | Instrumentation counter asserted in a test/bench: N unrelated frames ⇒ 0 marker rebuilds. Flag set ONLY in the marker command arms + (later) animation tick. |
| **AC-6 not met at 10k** on the reference machine. | Med | World-pos-once + camera-in-shader makes camera moves O(1); if the bench misses, first suspect per-frame rebuilds (AC-25 counter), then instance struct size / overdraw. Empirical: the bench is the gate, tuned against real numbers, not argued. |
| **SDF default-point quality** under continuous zoom (Phase-0 open question). | Low | Start fixed screen-pixel size (recommendation A); revisit only if a real capture shows inadequacy. Documented as an open question, empirical. |
| **`cargo tree` regression** pulls wgpu into mobile via a mis-wired feature. | Low | AC-26 gate: `cargo tree -e normal --no-default-features --features osm-tile-engine/mobile` grep for `wgpu|etagere|glyphon` must stay empty; run it in the feature-wiring task. |
| **Overdraw under dense marker clusters** — no depth test, SDF fragment runs per overlapping quad; a uniform-random bench spawn is optimistic vs. a real dense-POI hotspot (clustering that would thin it out is Phase 2). | Low | T-11 documents the bench's spatial distribution assumption AND runs one extra dense/clustered-coordinate scenario (same algorithm, different coords) to record overdraw sensitivity as a measured fact, not a silent assumption. |
| **`next_power_of_two` instance-buffer realloc churn** near a power-of-two count under frequent incremental upsert. | Low | Phase 0's API is batch-upsert (not per-item streaming), so churn is negligible now; noted so a future streaming path revisits it. Pattern is already project-accepted (vector path). |

## Verification & Sources

**Source of truth:** the approved spec `docs/specs/2026-07-20-marker-system.md` (AC-1..AC-8,
AC-25/26/27/29) + the committed before-state baseline
`swarm-report/marker-system-baseline.md` (74 / 82 tests green). Both exist and are sufficient:
the spec defines each AC's pass/fail (incl. the AC-6 benchmark methodology), and the baseline
is the migration contract already satisfied by the wgpu bump. This is a *feature* task type
(not a migration) for the new marker code, so the spec/AC list is the primary contract; the
baseline guards that existing tile/vector rendering stays 1:1.

**Complexity score: 9 / 10 — band: critical** (`qa-and-testing` §0). Perf-critical, crosses
the pure/GPU crate boundary, introduces the first instanced pipeline, and makes a breaking
public-API change. *(Planner-proposed; user confirms/overrides at the gate.)*

**Testing strategy (critical band ⇒ full L0–L2 + benchmark + expert reviews):**
- **L0 build** — three feature configs must build: `--no-default-features`,
  `--features osm-tile-engine/desktop`, `-p osm-tile-engine --features mobile`.
- **L1 static** — `cargo clippy`, `cargo fmt --check`, `cargo audit` after adding `criterion`.
- **L2 unit/integration** (pure crate, where the logic is testable):
  - Public-API floor (`qa-and-testing` §1): every modified/new **public** symbol exercised —
    `MarkerOptions`/`Marker::new` validation (valid + each reject path), each `MarkerFilter`
    combinator (`All`/`ByKind`/`ByZoom`/`And`/`Or`/`Not`) `PartialEq` + eval, `Anchor`
    resolution to normalized + offset, `MarkerStore` mutation/selection, `RenderError` new
    variants.
  - **AC-3** — rotated + non-zero-inset camera: a known lat/lon maps to the predicted screen
    pixel within ≤1 px (pure transform test in `camera.rs`).
  - **Transform equivalence** — the pure geo→screen transform and the engine's `ViewRotation`
    agree to ≤1 px for a point set at bearing≠0 + non-zero insets (test in the engine crate,
    where `ViewRotation` is accessible). This is the automatic guard on the riskiest coupling.
  - **AC-29** — deterministic stacking key: fixed input ⇒ stable order across runs; hit-test
    reverse-scan returns the top-most.
  - **AC-5** — per-marker min/max zoom visibility at snapped integer zoom.
  - **AC-25** — instrumentation-counter test: unrelated frames ⇒ zero marker rebuilds.
  - **AC-2** — draw-call/instance-count assertion (render-pass instrumentation): one
    `draw_indexed` regardless of marker count.
- **Benchmark (AC-6)** — criterion `benches/marker_pass.rs`, release, reference-HW recorded,
  **offscreen render target (no vsync)**, **`TIMESTAMP_QUERY` GPU timing** (or a documented
  poll(Wait) CPU fallback), `iter_custom` + manual p95 over ≥200 samples, added-cost delta,
  plus a dense-distribution sensitivity scenario. GPU-surface-dependent parts (AC-1/AC-4 visual
  ≤1 px) are verified on the desktop harness (no display in the agent session — the user runs
  it), with the pure transform test (AC-3) + the pure↔`ViewRotation` equivalence test covering
  the math CPU-side.

## Out of Scope (Phase 0)

- Icons/atlas (`etagere`), PNG/SVG rasterization (`resvg`/`tiny-skia`), text labels (`glyphon`) — **Phase 1**.
- Clustering *behavior*, `Hierarchical` algorithm — **Phase 2** (types only in Phase 0).
- Tap events, selection events, `take_marker_events()` full wiring — **Phase 3** (pure hit-test foundation only in Phase 0).
- Animation/movement/tracking, inverse projection — **Phase 4**.
- Mobile FFI marker rendering, migrating `MapState` onto `MarkerStore` — **Future Phase (Mobile)**.
- Rotate-with-map (`flat=true`), zoom-proportional icon scaling, label halo — future specs.

## Open Questions

- [ ] **(non-blocking, Phase-0 spike)** SDF vs. raster atlas for icons under continuous zoom
  (spec Open Question). Phase 0 uses procedural SDF for *default points* only (no icons yet);
  the atlas question is a Phase-1 concern. Recommendation: start fixed screen-pixel size.
- [ ] **(non-blocking)** Interim explicit marker-pass step vs. fully data-driven layer-walk in
  `GpuSurface::render`. Both satisfy AC-27; pick the data-driven walk if it lands cleanly, else
  ship the interim step and generalize next. Decided at implementation, not a blocker.
