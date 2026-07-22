# Test results — desktop-interaction — iteration 1

- Command(s):
  - `cargo test -p osm-core`
  - `cargo test -p osm-renderer`
  - `cargo build --example desktop -p osm-tile-engine --features desktop`
- Outcome: PASS
- Totals: osm-core 16/16 passed; osm-renderer 141/141 passed; desktop example build succeeded (0 errors, 1 pre-existing unrelated warning)

## New tests confirmed present and passing

- `projection::tests::round_trips_project_then_unproject` — ok (osm-core)
- `projection::tests::unprojects_middle_of_world_to_origin_at_zero_zoom` — ok (osm-core)
- `camera::tests::screen_to_geo_round_trips_geo_through_projection` — ok (osm-renderer)
- `camera::tests::screen_to_geo_round_trips_screen_point` — ok (osm-renderer)
- `camera::tests::screen_to_geo_focal_pixel_maps_to_camera_center` — ok (osm-renderer)
- `camera::tests::zoomed_about_pins_geo_under_cursor` — ok (osm-renderer)

## Full test result lines

```
osm-core:
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
   Doc-tests osm_core
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

osm-renderer:
test result: ok. 141 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.37s
   Doc-tests osm_renderer
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

## Build output (desktop example)

```
warning: method `apply_linear` is never used
    --> crates/osm-tile-engine/src/android_renderer.rs:5539:8
     |
5504 | impl ViewRotation {
     | ----------------- method in this implementation
...
5539 |     fn apply_linear(self, x: f32, y: f32) -> (f32, f32) {
     |        ^^^^^^^^^^^^
     |
     = note: `#[warn(dead_code)]` (part of `#[warn(unused)]`) on by default

warning: `osm-tile-engine` (lib) generated 1 warning
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.13s
```
Note: this warning is in `android_renderer.rs` (`ViewRotation::apply_linear`), unrelated to the
desktop-interaction change (which touches `projection.rs`, `camera.rs`, `lib.rs`, `examples/desktop.rs`).
No compile errors.

## Failures

None.

## Build/compile errors (if any)

None.

<!-- CHECKPOINT: tests iteration 1 @ 2026-07-22T00:00:00Z -->
