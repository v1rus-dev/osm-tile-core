# Finalize: android-emulator-render

**Date:** 2026-07-23
**Rounds run:** 1 (of 3 max)
**Exit:** PASS

## Scope
Two uncommitted fixes in shared GPU code (`crates/osm-tile-engine/src/android_renderer.rs`, `crates/osm-tile-engine/src/marker_render/pipeline.rs`):
1. Device-limits clamp — clamp unused compute/storage `required_limits` to `adapter.limits()` so the emulator's GLES adapter yields a wgpu device (fixed black screen).
2. In-shader sRGB encode — WGSL `encode_srgb()` prelude (identity on sRGB targets / OETF on non-sRGB GL) so Android GL renders correct colors matching the desktop reference.

## Rounds

### Round 1
- Phase 0 (deep scan): folded into Phase A/D (single-session review).
- Phase A (code-reviewer): **WARN** — 0 critical, 1 major, 2 minor.
  - **major (75) — FIXED:** `surface_format` (sRGB-preferring, drives pipelines) could diverge from `configure()`'s `get_default_config()` (`caps.formats[0]`, no sRGB preference) → pipeline/swapchain format mismatch → potential wgpu validation panic on a backend that orders non-sRGB first. Fix: store the resolved `surface_format` and force `config.format` to it in `configure()`.
  - minor (50): duplicated WGSL prelude between android_renderer + marker module — acknowledged intentional (module-isolation for `marker-render`-only builds), documented in code. NIT.
  - minor (50) — ADDRESSED: no unit test for pure `srgb_encode_color`. Added `srgb_encode_color_matches_oetf`.
- Phase D (performance-expert): **PASS** — OETF is one branch-free `select`+`pow` per output fragment, only on the non-sRGB (Android GL) path; desktop identity path emits no branch/pow (Rust-side string selection, not compiler DCE); all shader/pipeline/format setup is one-time in `GpuSurface::new`, nothing per-frame. One NIT: clear-color re-encoded each frame (negligible; invariant). Fill-rate impact on low-end GLES flagged as theoretical — verify on real device.
- `/check` equivalent after fix: `cargo build --features desktop` green; new unit test passes; Android x86_64 rebuilt, emulator renders `drawn=15588 uploads=252`, no surface-creation error, no validation panic, colors correct (pastel OSM). Desktop harness previously run + screenshotted: colors unchanged.

## Remaining findings (not auto-fixed)
| Severity | Confidence | Category | Finding | Phase | File |
|---|---|---|---|---|---|
| NIT | 50 | quality | Duplicated WGSL sRGB prelude (intentional, documented) | A | android_renderer.rs / marker_render/pipeline.rs |
| NIT | — | perf | clear-color re-encoded per frame (invariant, negligible) | D | android_renderer.rs render() |

## Acknowledged risks
- Fill-rate cost of the per-fragment OETF on low-end Android GLES is theoretical only (tested on emulator for correctness, not perf) — to be confirmed during the upcoming Android performance pass.

## Commits added during finalize
- (samples) View-based Android sample harness
- (fix) android-renderer device-limits clamp
- (fix) android-renderer in-shader sRGB encode + unit test
- (chore) agent-memory notes
