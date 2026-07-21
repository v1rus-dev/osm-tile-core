---
type: tasks
slug: marker-phase0
plan: docs/plans/marker-phase0/plan.md
spec: docs/specs/2026-07-20-marker-system.md
---

# Tasks — Marker System Phase 0

Ordered pure-crate-first → GPU-pass → bench. Each task builds on the prior; the pure crate
(T-1..T-6) must compile+test green before any GPU work (T-7..T-11). Baseline to preserve:
`--no-default-features` = 74, `--features osm-tile-engine/desktop` = 82,
`-p osm-tile-engine --features mobile` builds.

---

## T-1 — Public config value objects (`marker_style.rs`)
**after:** none
**files:** `crates/osm-renderer/src/marker_style.rs` (new), `crates/osm-renderer/src/error.rs`, `crates/osm-renderer/src/lib.rs`

Define the FULL public API surface for all phases as plain-data value objects, all
`#[derive(Debug, Clone, PartialEq)]`, all with `validate()` smart-constructors where they carry
constraints: `DefaultPointStyle` (shape enum/color RGBA/size_px/stroke), `MarkerStyle`,
`IconSource` (`Bytes`/`Path`/`Id` — never `image`/`wgpu`), `IconId` (newtype), `MarkerIcon`
(`Default(DefaultPointStyle)` | `Icon(IconId)`), `Anchor` (named enum + normalized `[0,1]²` +
pixel offset), `TextStyle` (family string, size, weight, italic, color RGBA, letter spacing),
`LabelPlacement` (closed enum + offset, default `Below`), `MarkerFilter` (`All`/`ByKind(set)`/
`ByZoom{min,max}`/`And`/`Or`/`Not`), `ClusterOptions` (`radius_px`/`max_zoom`/`min_points`),
`ClusterAlgorithm` (**only `Grid` variant exposed** — no `Hierarchical`), `ClusterStyle`,
`MarkerAnimation` + easing descriptors. Extend `RenderError` with icon/text/anim validation
variants (reuse existing `InvalidMarkerZoomRange`/`InvalidClusterRadius`). Re-export all from
`lib.rs`. Apply `#[non_exhaustive]` to enums that WILL grow (`ClusterAlgorithm`, `IconSource`,
`MarkerAnimation`); keep genuinely closed sets exhaustive (`Anchor`, `LabelPlacement`,
`MarkerShape`, `MarkerFilter`). This delivers **AC-28** (declarative `MarkerFilter: Clone +
PartialEq`, never a closure).

**Acceptance:** THE SYSTEM SHALL expose every listed type as `pub`, each `Clone + PartialEq`,
each constrained type with a `validate()` returning `Result<Self, RenderError>`.
`ClusterAlgorithm` SHALL NOT contain a `Hierarchical` variant and SHALL be `#[non_exhaustive]`;
`MarkerFilter` SHALL be a declarative enum (AC-28), not a boxed closure.
**Check:** `cargo test -p osm-renderer` green; unit tests cover each `validate()` reject path and
each `MarkerFilter` combinator's `PartialEq` + evaluation; `grep -n Hierarchical
crates/osm-renderer/src/marker_style.rs` returns nothing; `grep -n 'non_exhaustive'` shows it on
`ClusterAlgorithm`/`IconSource`/`MarkerAnimation`.

---

## T-2 — `MarkerOptions` + breaking `Marker::new` refactor
**after:** T-1
**files:** `crates/osm-renderer/src/marker.rs`, `crates/osm-tile-engine/src/mobile.rs`, tests in `marker.rs`/`map_state.rs`

Add `MarkerOptions { kind: String, anchor, icon: MarkerIcon, label + LabelPlacement, pinned,
min_zoom, max_zoom, screen_rotation, animation }` (`Clone + PartialEq`, `validate()`). **`kind`
must be carried here** (dropping it breaks `MarkerFilter::ByKind` and the mobile round-trip).
Change `Marker::new(id, GeoPoint, MarkerOptions) -> Result<Self, RenderError>`. **Keep `lat`/`lon`
as flat `pub f64` fields** on `Marker` (unpacked from the `GeoPoint` arg) — `map_state.rs:198-199`
production clustering reads them directly and MUST stay untouched; only `kind`/`min_zoom`/
`max_zoom`/config live in `MarkerOptions`. Add a `kind()` accessor; `is_visible_at_zoom()` reads
`self.options.{min,max}_zoom`; `point()` rebuilds a `GeoPoint`; keep `validate()`. Update the mobile facade
**both-way** mappings — `MobileMarker`→`Marker` (`try_into_marker`) AND `Marker`→`MobileMarker`
(`try_from_marker`, used by `visible_markers`/`clustered_markers`) — preserving `kind` and old
defaults; and all tests. **Mobile behavior identical** (one-line comment where a default is
preserved).

**Acceptance:** THE SYSTEM SHALL construct a `Marker` from `(MarkerId, GeoPoint, MarkerOptions)`
carrying `kind`, reject the same invalid zoom ranges via `InvalidMarkerZoomRange`, and round-trip
`kind` through the mobile facade unchanged in both directions.
**Check:** all three configs build; `cargo test --workspace --no-default-features` = 74 (or a
justified new count), `-p osm-tile-engine --features mobile` builds+tests; a mobile
round-trip test asserts `kind` survives `MobileMarker`→`Marker`→`MobileMarker`; **`map_state.rs`
production code is byte-identical** — only its `#[cfg(test)]` helper is updated to the new
`Marker::new` signature (the clustering at lines 198-199 reading `marker.lat`/`.lon` is untouched).

---

## T-3 — Fill `MarkerLayer` + preserve `MapLayer` derives
**after:** T-1
**files:** `crates/osm-renderer/src/layer.rs`

Extend `MarkerLayer` with per-layer zoom range, a `MarkerFilter`, and per-layer `ClusterOptions`
(appearance/visibility already via `LayerCommon`). Keep `MapLayer` `#[derive(Clone, PartialEq)]`
intact (filter is a declarative enum, NOT a closure — AC-28). Preserve the existing
`Tile < Vector < Marker` order in `sort_layers` and multi-marker-layer support (AC-27).

**Acceptance:** THE SYSTEM SHALL keep `MapLayer: Clone + PartialEq`; `MarkerLayer` SHALL carry a
`MarkerFilter` value; `sort_layers` SHALL keep `Tile < Vector < Marker` within equal `z_index`.
**Check:** `cargo test -p osm-renderer` green incl. the existing
`layer_stack_sorts_by_z_index_type_and_id`; a new test asserts two coexisting marker layers sort
by `z_index`; a compile-time `assert_impl_all!`-style or trait-bound test confirms `MapLayer:
Clone + PartialEq`.

---

## T-4 — `MarkerStore` (single type) + wire into `RenderState`
**after:** T-2
**files:** `crates/osm-renderer/src/marker_store.rs` (new), `crates/osm-renderer/src/render_state.rs`, `crates/osm-renderer/src/lib.rs`

New `MarkerStore` with upsert/remove/clear + selection (`select`/`deselect`/`is_selected`)
mutation API, plus a monotonic **mutation-generation counter** (`generation() -> u64`) bumped by
every mutator — this is the bypass-proof source for the engine's `markers_dirty` (T-8). `RenderState`
owns one; add marker mutation accessors mirroring `set_camera`. Do **not** touch `MapState`
(mobile keeps its HashMap store — deferred).

**Acceptance:** THE SYSTEM SHALL let `RenderState` upsert/remove/clear markers and
select/deselect by `MarkerId`, with selection queryable; every mutation SHALL increment
`generation()`.
**Check:** `cargo test -p osm-renderer` green; unit tests cover upsert-overwrite, remove,
clear, select/deselect idempotence, selection query, AND that each mutator bumps `generation()`
while read-only accessors do not.

---

## T-5 — Deterministic stacking-order key (AC-29)
**after:** T-4
**files:** `crates/osm-renderer/src/marker_store.rs` (or a `stacking.rs`), tests inline

A pure ordering function producing the AC-29 key: (layer `z_index` asc → `pinned`/selected last
→ descending latitude/screen-Y → `MarkerId`). Stable frame-to-frame.

**Acceptance:** THE SYSTEM SHALL order a fixed marker set identically across repeated calls, with
pinned/selected last and `MarkerId` as final tiebreak.
**Check:** unit test: shuffled input ⇒ identical output twice; pinned marker sorts after a
non-pinned peer at equal z/lat; equal-everything falls back to `MarkerId`.

---

## T-6 — Pure geo→screen anchor transform + AC-3 regression
**after:** T-5 _(the `hit_test` reverse-scan consumes the T-5 stacking key; the transform itself depends only on T-4)_
**files:** `crates/osm-renderer/src/camera.rs`, `crates/osm-renderer/src/hit_test.rs` (new), `crates/osm-renderer/src/lib.rs`

Add the single-source-of-truth pure transform: geo (`GeoPoint`) → world-pixel
(`project_to_world_pixels`) → screen-pixel with rotation-about-`focal_px` + content insets,
matching the `visible_tiles` convention. Create `hit_test.rs` with the screen-space footprint
scan signature (anchor + size + offset through this transform) scanning the T-5 order in reverse
(foundation; full tap events are Phase 3). Add the **mandatory AC-3 regression test**: a rotated
(non-zero bearing) + non-zero-inset camera maps a known lat/lon to the predicted screen pixel
within ≤1 px.

**Acceptance:** THE SYSTEM SHALL map a known geo point to the correct screen pixel (≤1 px) under
bearing≠0 and non-zero insets, using the same transform the engine's `ViewRotation` is derived
from. NO NDC/GPU type SHALL appear in `osm-renderer`.
**Check:** the AC-3 test passes; `grep -rE 'ndc|wgpu|vertex|shader' crates/osm-renderer/src` stays
empty; `hit_test` reverse-scan returns the top-most footprint for a point in overlap.

---

## T-7 — `marker-render` feature wiring + AC-26 gate + module scaffold
**after:** T-6
**files:** `crates/osm-tile-engine/Cargo.toml`, `crates/osm-tile-engine/src/lib.rs`, `crates/osm-tile-engine/src/marker_render/mod.rs` (new)

Add a new leaf feature `marker-render`; make `desktop` and `android-renderer` enable it; never
`mobile`; `default = []` unchanged. Scaffold the `marker_render` module gated on the feature.
Also add a **surface-independent wgpu device/adapter helper** (`request_adapter{
compatible_surface: None }` → `request_device`) — extracted so both the AC-6 offscreen bench
(T-11) and any device-backed test can create a device WITHOUT a window (`GpuSurface::new`
currently always needs one). The shipped windowed device keeps `Features::empty()`; only the
bench device (T-11) opts into `TIMESTAMP_QUERY`.

**Acceptance:** THE SYSTEM SHALL compile `marker_render` under `desktop`/`android-renderer` and
NOT under a `mobile`-only build; the mobile normal-edge graph SHALL contain no
`wgpu`/`etagere`/`glyphon`; a windowless device SHALL be creatable via the new helper.
**Check:** `cargo tree -e normal --no-default-features --features osm-tile-engine/mobile | grep
-E 'wgpu|etagere|glyphon'` is empty; all three configs build; the helper creates a device in a
smoke test (skipped gracefully if no adapter is available in the sandbox).

---

## T-8 — New `RenderCommand` variants + `markers_dirty` gate (AC-25)
**after:** T-7
**files:** `crates/osm-tile-engine/src/android_renderer.rs`

Add `RenderCommand::{UpsertMarkers, SetMarkerLayer, Select}` (+ hand-written `Debug` arms +
facade methods mirroring `set_camera` + worker command arms mutating `RenderState`'s store).
Add a `markers_dirty` flag on `RendererWorker` (distinct from `needs_render`), derived from the
store's `generation()` delta (T-4) and also set directly by the marker command arms. (The
instance-buffer rebuild path itself lands in T-9 — this task only wires the command/flag plumbing.)

**Acceptance:** THE SYSTEM SHALL set `markers_dirty` on a marker command / store-generation
change, and leave it clear on an unrelated (non-marker) command or frame.
**Check:** a worker-level test asserts a marker command sets `markers_dirty` and a
generation bump flips it; an unrelated command/frame leaves it clear. _(The "zero rebuilds on
unrelated frames" counter assertion lives in T-9, where the rebuild path exists.)_

---

## T-9 — Instanced marker pipeline + WGSL + SDF default points (AC-1,2,4,7,8)
**after:** T-8
**files:** `crates/osm-tile-engine/src/marker_render/{mod.rs,pipeline.rs}` + inline WGSL, `crates/osm-tile-engine/src/android_renderer.rs`

Build the first instanced pipeline. Define a concrete `#[repr(C)] MarkerInstance` (with a
`const _: () = assert!(size_of == …)` like `TileTransform`) + a matching `vertex_attr_array!`
`step_mode Instance` layout: `{world_pixel_position_z0: [f32;2], size_px: f32, color: [u8;4] or
[f32;4] (decide + document), anchor_norm: [f32;2], pixel_offset: [f32;2], screen_rotation: f32,
alpha: f32, shape: u32 (MarkerShape discriminant — document the enum→u32 mapping), stroke params,
min_zoom: f32, max_zoom: f32}` + a unit-quad vertex buffer (`step_mode Vertex`).

**Position is stored at the z0 reference space (f32-precision decision)** — `project_to_world_pixels`
at zoom 0 (magnitude ≤256), NOT at the current zoom. The per-frame uniform carries the camera
center in z0 space + `scale = 2^camera.zoom` + focal + bearing; the shader computes
`(pos_z0 − center_z0)·(256·scale)` on small operands.

**`min_zoom`/`max_zoom` are per-instance attributes (AC-5 gated IN the shader, not CPU per-frame
filtering)** — current continuous/snapped zoom arrives via the per-frame uniform; the vertex
shader collapses an out-of-range instance to a degenerate quad (or fragment `discard`).

**`GpuSurface::render` gains a `zoom` (and camera-center-z0) parameter** — today it receives only
`bearing_rad` + `focal_ndc` (`render_frame` at android_renderer.rs:~1724-1793); the marker
uniform needs the continuous zoom + center, so thread them through the `render()` signature.

Vertex shader applies the per-frame camera transform from raw scalars (net-new WGSL — the vector
path bakes its matrix CPU-side; do NOT assume a reusable shader). Reproduce `ViewRotation::new`'s
aspect-corrected rotation-about-`focal` numerically; billboard: anchor world-pos through
rotation-about-`focal`, then anchor-norm/offset/`screen_rotation`/quad extent in screen space
AFTER rotation; convert px→NDC.
Fragment shader draws the procedural SDF default-point (shape/color/size/stroke) — **no atlas**.
A `MarkerIcon::Icon(IconId)` in Phase 0 (no atlas yet) **falls back to the default-point + logs**
(never invisible, never panics — spec runtime-asset policy).

**Instance-buffer build (markers × layers → instances, first-match-wins):** walk the marker
layers in z-order; each `MarkerLayer` applies its `MarkerFilter` over the shared store; emit
**one** instance per marker for the **first** layer whose filter matches, baking that layer's
opacity into `alpha` and its `z_index` into the AC-29 stacking key. This keeps AC-2's single
`draw_indexed` (no marker drawn twice). Build only when `markers_dirty` (T-8); grow via
`next_power_of_two` like the vector path. Instrument a rebuild counter. Verify wgpu-30 instanced-draw API
(`VertexStepMode::Instance`, `draw_indexed(indices, base_vertex, instances)`) against docs.rs
before writing. Add the **pure↔`ViewRotation` equivalence test** here (engine crate, where
`ViewRotation` is accessible): geo points at bearing≠0 + insets land on the same screen pixel
(≤1 px) via the pure transform and via `ViewRotation`.

**Acceptance:** THE SYSTEM SHALL draw all default-point markers in a SINGLE `draw_indexed(0..6,
0, 0..N)` with one bind group; markers stay billboard (screen-upright, constant device px) under
zoom/bearing; a marker at a known lat/lon lands at the camera-predicted pixel (≤1 px at bearing
0); an out-of-`[min_zoom,max_zoom]` marker is hidden **without** a CPU instance-buffer rebuild;
an `Icon` variant falls back to a default-point; N unrelated frames cause ZERO instance-buffer
rebuilds (AC-25 counter).
**Check:** AC-25 rebuild-decision counter (tested at the worker with `gpu: None`, existing bare-
`RendererWorker` pattern) stays 0 over N unrelated frames and bumps exactly once per marker
change — no GPU needed; AC-2 single-`draw_indexed` asserted via the headless device (T-7 helper)
in an integration test, or documented harness-verified if the sandbox has no adapter (the
one-draw emit logic stays unit-checkable); the pure↔`ViewRotation` equivalence test passes; the
desktop harness (user-run) shows markers glued to geo points under pan/zoom/rotate incl. deep
zoom (f32-precision check); the AC-3 pure test (T-6) backs the math.

---

## T-10 — Layer-stack z-order walk + per-marker zoom visibility (AC-5,27)
**after:** T-9
**files:** `crates/osm-tile-engine/src/android_renderer.rs`

Add the z-order walk in `GpuSurface::render`: iterate `state.layers()` and dispatch per
`MapLayer` variant (`Tile`→raster, `Vector`→vector, `Marker`→marker pass), one encoder,
`LoadOp::Load`, single `queue.submit`. Interim explicit marker-pass-after-tile/vector is
acceptable if the full walk is risky. Per-marker `min_zoom`/`max_zoom` visibility is handled
**in the shader** (T-9), so zoom changes do NOT rebuild the instance buffer; this task only wires
**layer-level** gating (a layer's `visible`/zoom-range/filter — CPU-side, sets `markers_dirty`
when it changes). Support multiple coexisting marker layers.

**Acceptance:** THE SYSTEM SHALL render markers after tiles/vector honoring `Tile < Vector <
Marker`; multiple marker layers render simultaneously and toggle independently; a marker outside
its `[min_zoom, max_zoom]` snapped range is hidden (via the shader gate) with no instance-buffer
rebuild on zoom.
**Check:** `--features osm-tile-engine/desktop` = 82 (± justified new tests) still green; harness
shows two marker layers with correct z-order and zoom gating; the tile/vector baseline is
visually 1:1 (user-run).

---

## T-11 — Criterion bench for marker-pass cost (AC-6) + harness hook
**after:** T-10
**files:** `Cargo.toml` (workspace), `crates/osm-tile-engine/Cargo.toml`, `crates/osm-tile-engine/benches/marker_pass.rs` (new), `crates/osm-tile-engine/examples/desktop.rs`, `AGENTS.md`

Add `criterion` (dev-dep; re-confirm latest stable + `cargo audit`), a `[[bench]]` with
`harness = false` gated behind `marker-render`, and `benches/marker_pass.rs` measuring added
marker-pass cost at 1k/10k per the spec methodology, with the measurement pitfalls addressed:
- **Offscreen render target** via the **T-7 surface-independent device helper** (own
  device/queue, no window swapchain) so frame time is not quantized by vsync/`Fifo` (which would
  mask the ≤2 ms delta). Do NOT reuse the windowed `desktop.rs` present path for the bench. The
  bench device requests `Features::TIMESTAMP_QUERY` (shipped device stays `Features::empty()`).
- **GPU-side timing via `TIMESTAMP_QUERY`** (`write_timestamp` bracketing the marker render pass
  → resolve → readback) with `device.poll(PollType::Wait)` per iteration; if the reference
  machine lacks `Features::TIMESTAMP_QUERY`, fall back to CPU timing of the offscreen render with
  a `poll(Wait)` fence and **record which method was used**.
- **`iter_custom` + manual p95** over ≥200 samples (≥100 warm-up discarded); criterion is only
  the harness — p95 is computed from the sorted sample vector, not from criterion's mean/median.
- **added-cost = frame(N)−frame(0)** on a scripted pan/zoom/rotate path, same timing method for
  both terms.
- **Distribution:** document the bench's spatial distribution AND run one extra dense/clustered
  coordinate scenario to record overdraw sensitivity.
- **Committed output artifact:** write the p95 numbers + reference-machine spec (CPU/GPU/OS/wgpu
  backend) + timing method + distribution note to a committed file
  `docs/plans/marker-phase0/benchmark-results.md` (criterion's own `target/criterion/…` report is
  gitignored and does not contain the manual p95). `iter_custom` captures raw per-frame samples
  out-of-band (e.g. into a `RefCell<Vec<Duration>>`) for the manual p95.

Add the 1k/10k marker-spawn hook + scripted path to `desktop.rs` (windowed demo). Fix the stale
`AGENTS.md` line about GPU rendering location.

**Acceptance:** THE SYSTEM SHALL record p95 added marker-pass cost at 1k and 10k on a named
reference machine using GPU-timestamp (or documented poll(Wait) fallback) timing on an offscreen
target; the committed output SHALL state the machine spec AND the timing method; target ≤2 ms
p95 @ 10k, ≤0.3 ms p95 @ 1k.
**Check:** `cargo bench -p osm-tile-engine --features desktop,marker-render` produces the numbers
via `iter_custom`+manual-p95; the committed bench output states the reference-machine spec, the
timing method, and the distribution assumption + dense-scenario result; if a threshold misses,
the AC-25 rebuild counter and instance size are the first suspects (documented, empirical).
