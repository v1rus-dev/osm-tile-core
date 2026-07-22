# Finalize: live-clustering-animations (Phase C)

**Date:** 2026-07-22
**Rounds run:** 2 (of 3)
**Exit:** PASS
**Branch:** feature/live-clustering (off add_clusters), Phase C uncommitted on top of 2985fac

## Scope
Phase C cluster break-apart / merge animations per plan docs/plans/live-clustering-animations/plan.md
(tasks T-1..T-8). New pure modules anim.rs + cluster_transition.rs; slot-map + tween runtime +
transition interception in android_renderer/pipeline; benches. clustering.rs/map_state.rs/marker_store.rs
frozen (verified). ~2900 insertions.

## Rounds

### Round 1
- code-reviewer: **FAIL** — 1 critical (cross-cluster migration seeds an unwritable tween → spurious
  settle + instant snap; migration test never called advance_animations) + 1 minor (stale dead_code attr).
- performance-expert: **CONDITIONAL** — 1 major (diff runs on EVERY rebuild when enabled → depot O(G²)/frame,
  not benched) + minors (involved_positions O(all members); cluster_centroid .collect(); seed clone).
- architecture-expert: **CONDITIONAL** — 1 major (partial merge into existing rep → rep position+size pop
  at settle; reps not tweenable by construction) + minors (comments, dead_code, coverage note).
- Fixes (one batched round): (1) seedable-subset filter — unwritable/no-slot transitions never seeded;
  empty subset → ordinary rebuild (no snap, no spurious frame); migration test rewritten to drive
  advance_animations. (2) topology_fingerprint short-circuit before diff (O(clusters)) +
  involved_positions narrowed to changed groups + new bench measurement 4. (3) partial-merge documented
  in Out of Scope + test pinning "only joiners animate, rep not tweened". (4) cluster_centroid iterator.
  (5) removed dead_code attr. (6) clarifying comments.

### Round 2 (re-review)
- code-reviewer: **PASS**, 0 findings — critical RESOLVED (unwritable tweens excluded, empty-subset no
  mutation, one rebuild), minor RESOLVED. No new issues.
- performance-expert: **PASS** — major RESOLVED (short-circuit before diff, single call site, depot path
  benched; fingerprint order-independent + collision-safe/self-healing; involved_positions O(changed);
  measurement 4 faithful). Minors resolved.
- /simplify: applied 4 minor cleanups — extract commit_full_rebuild (dedup rebuild sequence); drop dead
  GroupSnapshot.rep_lat + derivable .count; share layer_fingerprints across crates; hoist mark_needs_render.
- /check after round: **PASS**.

## Unresolved BLOCKs
None.

## Remaining findings (not auto-fixed)
| Severity | Category | Finding | File:Line |
|---|---|---|---|
| NIT | dead-code | `ViewRotation::apply_linear` never used (PRE-EXISTING, vector-tile block, not this change) | android_renderer.rs:5236 |

## Acknowledged / documented scope limits (in plan Out of Scope)
- Fade/SizeFade descriptor runtimes deferred (Move-only).
- Partial merge INTO an existing rep: joining members animate, the existing rep pops (position+size) at
  settle — reps are excluded from tweening by construction.
- Pure cross-cluster migration (marker clustered in both frames): not individually animated (no slot);
  renders as rep-count change via rebuild, no snap.
- 64-bit topology-fingerprint collision residual: worst case one skipped animation frame, self-heals.
- Mixed cross-layer break-apart+merge in one rebuild: losing-direction tweens dropped, settle self-heals.

## Perf (AC — benches on RTX 3070/Vulkan)
- Steady tick K=50: p95 0.054ms (10k) / 0.057ms (1k) ≤ 2.0ms bar; O(K)-not-O(N) Δ=5.4% ≤ ±10%.
- One-time transition-diff (N=1000): p95 1.84ms ≤ 4.0ms.
- Snapshot overhead: Δ≈0 (O(clusters)); disabled adds zero.
- Topology short-circuit (depot path): p95 0.0001→0.0017ms (G=10→100), vs avoided diff up to 1.09ms.

## Tests
osm-renderer 133, osm-tile-engine desktop 105 (238 total); workspace --no-default + mobile build; clippy clean.

## Commits added during finalize
None — Phase C left uncommitted in the working tree per instruction.
