# Finalize: desktop-interaction-i4

**Date:** 2026-07-22
**Rounds run:** 2 (of 3 max)
**Exit:** PASS

## Scope
I4 — general reusable animated camera + animated cluster zoom-to-dissolve:
- osm-renderer: `MapCamera::lerp` (center/zoom/pitch linear, bearing shortest-angle);
  `CameraAnimation { FlyTo, ZoomAbout }` + `sample(viewport, t)` (ZoomAbout drift-free via
  `zoomed_about` from the fixed `from`); `clustering::members_separated`.
- engine: `LayerClusterContext` (whole claiming layer captured during rebuild) + pure
  `dissolve_zoom` (linear zoom scan re-clustering the whole layer until tapped members split,
  capped at min(cluster_max_zoom, layer_max_zoom)+1 clamped to MAX_ZOOM); facade
  `cluster_dissolve_zoom(members)`.
- desktop: per-frame animation driver, `camera_anim_enabled` toggle + HUD checkbox, cluster-tap
  → ZoomAbout to dissolve zoom (400ms) with instant fallback when unreachable, teleport/reset
  presets → FlyTo (600ms), cancel-on-manual-input across all camera-edit surfaces.
- Marker-following deferred (separate continuous-smoothing mechanism, later step).

Diff (code): ~640 lines across camera.rs, clustering.rs, lib.rs, hit_model.rs, pipeline.rs,
android_renderer.rs, desktop.rs.

## Rounds

### Round 1
- Phase A (code-reviewer): **WARN** — 1 major/75 + 1 minor/50, BOTH in the desktop driver.
  Core verified correct by independent reasoning: dissolve_zoom re-clusters the whole layer,
  z0*2^z scaling matches push_clustered_layer, radius re-resolved per candidate zoom,
  scan range/cap correct, no overflow; LayerClusterContext holds the whole layer; ZoomAbout
  drift-free (pin test at 5 t-values); lerp bearing shortest-path; driver no double-send/panics;
  push_clustered_layer signature change breaks no call site.
- Phase D (performance-expert): **PASS** — LayerClusterContext capture folds into the existing
  per-marker loop (with_capacity, no extra pass), bounded by the infrequent rebuild cadence
  (one rebuild per integer-zoom crossing during animation, not per-frame); dissolve scan off
  hot path; driver scalar-only, matches existing drag-path cost.
- Round 1 findings:
  - major/75: manual HUD/keyboard camera edits (rotate buttons, bearing/zoom sliders, zoom
    presets, N key) didn't cancel an in-flight animation → clobbered next frame.
  - minor/50: demo camera MAX_ZOOM (19) below cluster max_zoom (22) → dissolve target clamped,
    animation finishes without splitting.
- Fixes: (1) `camera_anim = None` added to all manual camera-edit handlers; (2) guard — start
  ZoomAbout only when target_zoom ≤ MAX_ZOOM, else instant fallback (chosen over raising the
  ceiling: tile server serves only to z19; dissolve cap 23 is unreachable regardless).

### Round 2
- Re-review: **PASS** with one residual minor/75 — `fly_or_jump_to`'s instant `else` branch
  (used when the toggle is off) didn't clear `camera_anim`, so a toggle-off mid-flight + preset
  click could be clobbered.
- Fix: one-line `self.camera_anim = None;` in the instant branch (main-session trivial edit;
  compile-checked). Closes the last surface of the cancel contract.
- `/check`: osm-renderer 146, osm-tile-engine 120 green; build + clippy clean.

## Remaining findings (not auto-fixed)
None.

## Acknowledged risks
Deferred by design (documented): continuous marker-following (separate mechanism), animation
duration scaling by zoom delta, hit-testing against mid-animation positions (suppressed since I2),
Android/JNI wiring (reuses the same core primitives).

## Commits added during finalize
None (committed after the gate as one I4 commit).
