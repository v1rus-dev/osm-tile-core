# Finalize: live-clustering

**Date:** 2026-07-22
**Rounds run:** 1 (of 3 max)
**Exit:** PASS
**Branch:** feature/live-clustering (off add_clusters), uncommitted working tree

## Scope
Phase A (cluster sizing #2 + ClusterRadius{Pixels|Meters} #1) + Phase B Conservative
(dynamic marker positions #4) of spec docs/specs/2026-07-22-live-transit-clustering.md.
Diff: ~1442 insertions, 8 production/bench files. clustering.rs + map_state.rs untouched.

## Rounds

### Round 1
- Phase 0 (deep scan): folded into Phase A code-reviewer (correctness recall + removed-behavior +
  broken-caller checks requested explicitly). effort ~xhigh (new public API × 2 modules, >500 LOC).
- Phase A (code-reviewer): **PASS** — 0 critical, 0 major, 1 minor (batch duplicate-id rebase check
  on stale coord). Explicitly confirmed all spec invariants (clustering.rs/map_state.rs unchanged,
  no slot-map/position_generation, generation-bump preserved, AC-12 O(1), meters at caller, 96B instance).
- Phase B (/simplify): applied 3 minor cleanups — (1) extract `z0_exceeds_rebase_budget` dedup of
  rebase geometry (production, android_renderer.rs); (2) drop dead `_frame` param + CpuPositionBench.frame_index
  (bench); (3) dedup `workspace_path`/`write_to` artifact helpers (bench). No behavior change, tests green.
- Phase C (pr-review-toolkit): **skipped** — not installed.
- Phase D (experts, parallel):
  - performance-expert: **PASS** (hot path) — 2 minor (bench rebase-projection gap → documented;
    double HashMap lookup in apply_set_marker_positions → fixed via single-pass on applied ids).
  - architecture-expert: **PASS** — 0 critical/major, 4 minor (all confirmations: #1 rebase seam correct
    for Classic — leave; #2 bench channel-bypass justified — leave/documented; #3 facade vs store contract
    → one-line doc added; #4 double validation defensive — leave).
- Fixes applied (one batched round + simplify round): findings code-reviewer#1, perf#1, perf#2, arch#3,
  simplify#1/#2/#3. Store `set_positions` now returns `Result<Vec<MarkerId>>` (deduped applied ids) so the
  AC-12 rebase check evaluates each moved marker's persisted final position once (kills double lookup +
  stale-duplicate). Added regression test `batch_duplicate_id_rebase_check_uses_final_position`.
- `/check` after round: **PASS** — osm-renderer 119, osm-tile-engine desktop 83; workspace --no-default +
  mobile build; clippy clean (1 pre-existing unrelated `apply_linear` dead-code warning).

## Unresolved BLOCKs
None.

## Remaining findings (not auto-fixed)
| Severity | Confidence | Category | Finding | Phase | File:Line |
|---|---|---|---|---|---|
| NIT | n/a | dead-code | `ViewRotation::apply_linear` never used (PRE-EXISTING, not from this change) | D | android_renderer.rs:4706 |

## Acknowledged risks
- AC-13 stress rows (100%-move) are a lower bound (per-mover rebase projection excluded from bench) —
  documented in bench + artifact. Ship-gate (20 movers) unaffected: CPU-build p95 0.20ms ≤ 6.0ms.
- Classic slot-map + Phase C animations deferred by spec (bench passed → no escalation needed).

## Commits added during finalize
None — all changes left uncommitted in the working tree per instruction.
