# Before-state baseline — existing raster+vector renderer (pre-wgpu-30 bump)

Captured for the wgpu 29 → 30 migration prerequisite of the marker-system spec
(`docs/specs/2026-07-20-marker-system.md`). Per `rules/task-types.md` (tech migration):
the passing test suite IS the baseline — after the bump it must pass 1:1.

## Environment
- Commit: `e15685e` (branch `feature/markers`, spec-approved, no impl yet)
- Toolchain: `rustc 1.97.1 (8bab26f4f 2026-07-14)`, `cargo 1.97.1`
- Pinned GPU stack (pre-bump): `wgpu = 29.0.1`, `egui/egui-wgpu/egui-winit = 0.35.0`, `winit = 0.30.13`
- Date: 2026-07-20

## Test baseline (GREEN before any change)
| Command | Result |
|---|---|
| `cargo test --workspace --no-default-features` | **74 passed**, 0 failed (10 suites, 0.31s) |
| `cargo test --workspace --features osm-tile-engine/desktop` | **82 passed**, 0 failed (10 suites, 0.32s) |

Per-file `#[test]` counts (unit tests, source of the above):
- osm-core: geo.rs 4, projection.rs 2, tile_id.rs 3, zoom.rs 4
- osm-loader: content.rs 1, source.rs 2
- osm-renderer: camera.rs 14, layer.rs 4, map_state.rs 6, marker.rs 2, render_state.rs 3, tile_plan.rs 11
- osm-tile-engine: android_renderer.rs 8, mobile.rs 3, tile_request_queue.rs 12, tile_retention.rs 2, vector_mesh.rs 3

## Acceptance after bump
The exact same two commands must report the exact same pass counts (74 / 82), zero
failures, after `wgpu 29 → 30` (+ forced egui/winit cascade) is applied. Any delta is a
regression to investigate before proceeding to marker GPU work.

Note: these tests are CPU/pure-logic (no live GPU surface required). Visual raster/vector
render parity on the desktop harness is verified separately by running the harness after
the bump (GPU surface path not covered by unit tests).
