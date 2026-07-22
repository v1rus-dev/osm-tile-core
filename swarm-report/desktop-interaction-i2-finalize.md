# Finalize: desktop-interaction-i2

**Date:** 2026-07-22
**Rounds run:** 2 (of 3 max)
**Exit:** PASS

## Scope
I2 — tap hit-testing wiring (approach A, owned snapshot captured during rebuild):
- new `marker_render/hit_model.rs` `HitModelSnapshot` (owned markers + geo-centroid clusters).
- capture at all four emission points in `build_marker_instances` (reuses render grouping).
- cross-thread publish `Arc<Mutex<PublishedHitState { model, camera, viewport, transition_active }>>`.
- engine API `AndroidMapRenderer::hit_test_at` (pure `hit_test` on caller thread) + `HitTarget` re-export.
- `RenderCommand::ToggleMarkerSelection` + `toggle_marker_selection`.
- desktop tap-vs-drag; marker-tap → toggle selection (HUD), cluster-tap → cursor-anchored zoom step (I4 placeholder).
- hit-testing suppressed during cluster break-apart/merge tween.

Diff (code): ~990 lines across hit_model.rs (new), pipeline.rs, android_renderer.rs, lib.rs, desktop.rs.

## Rounds

### Round 1
- Phase A (code-reviewer): **WARN** — 1 major/75: taps resolve against wrong footprint for the whole
  ~250ms cluster break-apart/merge tween (published model holds endpoint positions while the GPU shows
  interpolated ones; cluster-tap→zoom itself triggers splits). Verified clean: all 4 emission points
  capture in lockstep, centroid unproject matches rendered rep, lock discipline (Arc-clone + Copy only,
  scan outside lock), publish call sites, ToggleMarkerSelection dirty/no-race, tap-vs-drag.
- Phase D (performance-expert): **PASS** — Marker clone is on the infrequent rebuild path (camera-only
  pan does not set markers_dirty → no per-frame clone); candidates() per-tap only; lock O(1). One
  optional capacity hint.
- Fix: suppress hit-testing while a transition is active (`transition_active` flag; `hit_test_at` → None)
  + capacity hint. `/check`: 118 tests green.

### Round 2
- Re-review: main finding **resolved**, but found a narrower residual race (major/75): camera/viewport
  publish path mirrored the worker `transition_active`, which is flipped false without publishing — a
  one-tick window could publish false with the stale pre-settle model.
- Fix: split publication — full `publish_hit_state` (model+camera+viewport+transition_active) only from
  model-owning paths; new `refresh_published_camera_viewport` (camera+viewport only) from transform paths.
  Published `(transition_active, model)` now changes atomically in one writer.
- Final re-review: **PASS** — invariant fully upheld, no other window; regression test asserts the exact
  scenario. `/check`: 118 tests green.

## Remaining findings (not auto-fixed)
None.

## Acknowledged risks
Deferred by design (documented, not defects): hit-testing against mid-animation tween positions (suppressed
instead), per-marker screen_rotation in the footprint, cluster-id formation.

## Commits added during finalize
None (committed after the gate as one I2 commit).
