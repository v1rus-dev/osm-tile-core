# Test results — desktop-interaction (I2) — independent acceptance verification

- Branch: feature/desktop-interaction
- Commands:
  - `cargo test -p osm-renderer`
  - `cargo test -p osm-tile-engine --features desktop`
  - `cargo build --example desktop -p osm-tile-engine --features desktop`
  - `cargo clippy -p osm-tile-engine -p osm-renderer --features desktop`
- Outcome: PASS

## 1. `cargo test -p osm-renderer`

```
test result: ok. 141 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.34s

   Doc-tests osm_renderer
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

## 2. `cargo test -p osm-tile-engine --features desktop`

```
test result: ok. 118 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 5.66s
   (+ 2 empty bin-target suites, + 0 doc-tests, all ok)
```

1 ignored = `android_renderer::tests::live_clustering_hitch2_harness` (pre-existing, marked
`ignored, perf diagnostic harness; run explicitly with --ignored --nocapture` — unrelated to I2).

Named tests confirmed present and passing:
- `marker_render::pipeline::tests::hit_model_individual_markers_match_emitted_instances` — ok
- `marker_render::pipeline::tests::hit_model_cluster_matches_group_members_and_size` — ok
- `marker_render::pipeline::tests::hit_model_candidates_resolve_marker_and_cluster_hits` — ok
- `android_renderer::tests::toggle_marker_selection_flips_store_state_and_arms_dirty` — ok
- `android_renderer::tests::transition_flag_is_published_and_suppresses_hit_test` — ok

## 3. `cargo build --example desktop -p osm-tile-engine --features desktop`

```
warning: method `apply_linear` is never used (android_renderer.rs:5737) — pre-existing/unrelated
warning: `osm-tile-engine` (lib) generated 1 warning
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.11s
```

Compiles successfully. No errors.

## 4. `cargo clippy -p osm-tile-engine -p osm-renderer --features desktop`

Ran once (cached, 0.11s) then re-forced with `touch` on `hit_model.rs` and `android_renderer.rs`
to confirm a genuine fresh clippy pass (not a stale cache hit) — re-run took 0.44s and showed
`Checking osm-tile-engine v0.1.0 ...` confirming real analysis:

```
warning: method `apply_linear` is never used
    --> crates/osm-tile-engine/src/android_renderer.rs:5737:8
warning: `osm-tile-engine` (lib) generated 1 warning
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.44s
```

Only the known/pre-existing `apply_linear is never used` dead-code warning. No new clippy
findings on the I2 diff (hit_model.rs, marker_render/pipeline.rs, marker_render/mod.rs,
android_renderer.rs, lib.rs, examples/desktop.rs).

## Failures

None.

## Build/compile errors (if any)

None.

<!-- CHECKPOINT: tests iteration i2-verification @ 2026-07-22T00:00:00Z -->
