# Test results — desktop-interaction (marker-CRUD) — independent acceptance verification

- Branch: feature/desktop-interaction
- Commands:
  - `cargo test -p osm-renderer`
  - `cargo test -p osm-tile-engine --features desktop`
  - `cargo build --example desktop -p osm-tile-engine --features desktop`
  - `cargo clippy -p osm-tile-engine -p osm-renderer --features desktop`
- Outcome: PASS

## 1. `cargo test -p osm-renderer`

```
test result: ok. 147 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.36s

   Doc-tests osm_renderer
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

Named test confirmed present and passing:
- `marker_store::tests::remove_and_clear_drop_selection_state` — ok

## 2. `cargo test -p osm-tile-engine --features desktop`

```
test result: ok. 122 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 5.94s
   (+ 2 empty bin-target suites, + 0 doc-tests, all ok)
```

1 ignored = `android_renderer::tests::live_clustering_hitch2_harness` (pre-existing, marked
`ignored, perf diagnostic harness; run explicitly with --ignored --nocapture` — unrelated).

Named test confirmed present and passing:
- `android_renderer::tests::remove_markers_drops_from_store_and_arms_dirty` — ok

## 3. `cargo build --example desktop -p osm-tile-engine --features desktop`

```
warning: method `apply_linear` is never used (android_renderer.rs:5809) — pre-existing/unrelated
warning: `osm-tile-engine` (lib) generated 1 warning
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.12s
```

Compiles successfully. No errors.

## 4. `cargo clippy -p osm-tile-engine -p osm-renderer --features desktop`

Ran once (cached), then re-forced with `touch` on the three changed files
(`marker_store.rs`, `examples/desktop.rs`, `android_renderer.rs`) to confirm a genuine fresh
clippy pass — re-run showed `Checking osm-renderer ...` / `Checking osm-tile-engine ...`
(0.63s), confirming real analysis rather than a stale cache hit:

```
warning: method `apply_linear` is never used
    --> crates/osm-tile-engine/src/android_renderer.rs:5809:8
warning: `osm-tile-engine` (lib) generated 1 warning
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.63s
```

Only the known/pre-existing `apply_linear is never used` dead-code warning. No new clippy
findings on the marker-CRUD diff (marker_store.rs, android_renderer.rs, examples/desktop.rs).

## Failures

None.

## Build/compile errors (if any)

None.

<!-- CHECKPOINT: tests iteration i3-verification @ 2026-07-22T00:00:00Z -->
