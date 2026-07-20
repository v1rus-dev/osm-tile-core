# Finalize: tile-loading-optimization

**Date:** 2026-07-20
**Rounds run:** 1 (of 3 max)
**Exit:** PASS
**Branch:** feature/desktop-linux (uncommitted working-tree changes vs HEAD 524c80a)
**Diff:** swarm-report/tile-loading-optimization-diff.txt (5 files, +888/−134)

## Scope reviewed
Phase A (fetch cancellation + cancel-safe coalescing + fallback clamp + concurrency tuning), Phase B (pipeline telemetry + HUD), idle-camera generation-bump fix, plan-capacity cap, Phase C (control-loop restructure). Raster path.

## Rounds

### Round 1
- **Phase 0 (deep scan):** effort tier = **xhigh** (reason: threading/concurrency change + diff >500 LOC). Correctness recall covered by the code-reviewer + performance-expert passes below (built-in `/code-review` harness not separately bound in this environment; noted).
- **Phase A (code-reviewer):** verdict PASS — 0 critical, 0 major, 3 minor.
- **Phase D (experts, parallel):**
  - performance-expert: WARN — **1 major** (decode-worker over-subscription), 2 minor.
  - architecture-expert: PASS — 3 minor (public API + boundaries sound).
  - security-expert: not triggered (no narrow/broad security patterns; HTTP source not under network path, no new deps/auth/creds).
- **Phase B (/simplify):** substituted with targeted low-risk fixes (FIX 4 decode_queue encapsulation, FIX 5 try_join_next idiom) rather than a blind auto-simplify pass over the just-verified concurrency loop — deliberate, to avoid destabilizing verified control-flow. Documented deviation.
- **Phase C (pr-review-toolkit):** skipped — plugin not installed.
- **`/check` after fixes:** PASS — osm-renderer 33 tests, osm-tile-engine 22 tests, clippy clean, builds green (default / desktop / android-renderer / example).

## BLOCK fixed this round
- **[major, perf] Decode-worker over-subscription** (`android_renderer.rs` tile_loader_loop). A3's `max(2, cpus-1)` spawned cpus−1 CPU-bound decode threads, starving render/UI/network on low-core (Android) devices. Fixed to `cpus.saturating_sub(2).clamp(1, max(1, cpus/2))` → 1-core:1, 2-core:1, 4-core:2, 8-core:4 (leaves ≥2 cores free on multi-core).

## Additional low-risk fixes applied (correctness / scope / robustness)
- **[correctness] Plan-cap truncation floor** — `plan_tile_loads` now floors the cap at the Visible+Fallback count so on-screen tiles can never be truncated (latent blank-screen guard). New regression test `planner_never_truncates_visible_or_fallback_below_cap`.
- **[scope] Raster-only plan cap** — cap applied only for `TileFormat::Raster`; `None` for vector (raster-calibrated byte estimate; resolves code-reviewer Issue 1 + perf vector-jitter minor).
- **[robustness] `decode_queue` gauge** — encapsulated inc/dec into `PipelineTelemetry::mark_decode_enqueued/dequeued` (saturating, can't underflow).
- **[idiom] `try_join_next`** — non-blocking fetch drain now uses `JoinSet::try_join_next` (tokio 1.52.2) instead of `block_on(timeout(ZERO, join_next()))`; genuine blocking waits untouched.
- **[doc] `TileEvent.generation`** — documented as internal order token, not a stable public guarantee.

## Remaining findings (not auto-fixed — reviewer awareness, non-blocking)
| Severity | Conf | Category | Finding | File |
|---|---|---|---|---|
| WARN | 50 | efficiency | `RetainPlan` sent every render frame → loader wakes at frame cadence, not fully idle. Follow-up: gate the send on plan/generation change. | android_renderer.rs ensure_planned_tiles |
| NIT | 65 | cohesion | Telemetry cluster growing in ~3900-line android_renderer.rs; candidate for a `telemetry` submodule (pre-existing debt). | android_renderer.rs |
| NIT | — | perf/android | Decode threads run at default priority; lowering to THREAD_PRIORITY_BACKGROUND on Android would further protect the UI thread under contention. Needs on-device measurement. | android_renderer.rs |
| NIT | — | quality | Two `#[allow(clippy::too_many_arguments)]` on extracted loader helpers (acknowledged trade-off to keep the diff contained). | android_renderer.rs |

## Acknowledged risks
- Multithreaded fetch cancellation and control-loop responsiveness are accepted **empirically via the HUD** (per the plan), not by unit tests — the acceptance step (manual `./run-raster.sh` run) is still pending user verification.

## Commits added during finalize
- None (working tree only; commit is a separate user-initiated step).
