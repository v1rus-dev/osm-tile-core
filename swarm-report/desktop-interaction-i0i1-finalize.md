# Finalize: desktop-interaction-i0i1

**Date:** 2026-07-22
**Rounds run:** 1 (of 3 max)
**Exit:** PASS

## Scope
I0 + I1 of the desktop-interaction block:
- I0a `osm-core`: `MapProjection::unproject_from_world_pixels` (inverse Web Mercator).
- I0b `osm-renderer`: `screen_to_geo` (pixel → geo, inverse of `project_geo_to_screen`).
- I1a `osm-renderer`: `MapCamera::zoomed_about` (cursor-anchored zoom primitive).
- I1b `desktop.rs`: mouse-wheel zoom anchored at cursor, center-anchored fallback.

Diff: 4 files, +385 / -2. New public API in 2 modules (osm-core, osm-renderer).

## Rounds

### Round 1
- Phase 0 (deep scan): folded into Phase A code-reviewer (which performed independent
  line-by-line correctness derivation of the inverse math). Effort ~high (new public API,
  cross-module).
- Phase A (code-reviewer): **PASS**, 0 findings (0 BLOCK / 0 WARN / 0 NIT). Verified by
  independent derivation: inverse Web Mercator matches forward analytically; inverse
  rotation = transpose of forward (Mᵗ = M⁻¹); `zoomed_about` pin invariant re-derived and
  correct; `z` sourced from the new zoom's `lower_tile_zoom` (the easy-to-miss detail) is
  correct; error path CoreError→RenderError exhaustive; no panics in the winit event loop;
  desktop viewport insets match the render-time formula. Test matrix judged genuinely
  thorough (round-trips across bearing × inset × zoom, pin across zoom-in/out × bearing).
- Phase B (/simplify): skipped — diff small/idiomatic, Phase A found no quality/simplification
  findings. Proportional-effort decision on a personal project.
- Phase C (pr-review-toolkit): skipped (not evaluated as installed; diff is pure math + wiring).
- Phase D (experts): performance-expert ran — **no findings** (new inverse code is
  input-event-only, not on the per-frame/per-marker path; marker projection runs on GPU).
  architecture-expert / security-expert / ux-expert: no triggers (small idiomatic addition,
  no new module boundary, no security surface, no UI); code-reviewer explicitly concurred they
  would add little.
- `/check` after round: build + tests green (see acceptance gate).

## Remaining findings (not auto-fixed)
None.

## Acknowledged risks
None.

## Commits added during finalize
None (changes left uncommitted in working tree pending user go-ahead).
