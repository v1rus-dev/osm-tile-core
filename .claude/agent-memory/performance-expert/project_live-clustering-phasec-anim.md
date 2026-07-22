---
name: project-live-clustering-phasec-anim
description: Perf design + known bench gap for Phase C cluster break-apart/merge animation (cluster_transition.rs, android_renderer.rs marker path)
metadata:
  type: project
---

Phase C (live-clustering-animations, branch feature/live-clustering off add_clusters) fixed two
real perf regressions found during finalize: an O(G²) `best_match_prev` diff
(`crates/osm-renderer/src/cluster_transition.rs`) and a K-individual-`write_buffer`-per-frame
storm (`advance_animations` in `crates/osm-tile-engine/src/android_renderer.rs`). Both fixes are
real and benched at desktop scale (10k markers / ~2441 groups): diff O(N) inverted-index p95
≈1.6ms (`docs/plans/live-clustering-animations/animation-bench.md` measurement 2), coalesced
write p95 ≈0.5ms at K=9000 (measurement 5). See `swarm-report/live-clustering-animations-hitch-debug.md`
and `-hitch2-debug.md` for the original root-cause writeups.

A later delta added cluster REP animation (representative slides between centroids on
merge/split, not just member break-apart) plus a slot-keyed `active_tweens: HashMap<u32,
MoveTween>` refactor (keyed by resolved buffer slot, not `MarkerId`, so a rep and a member
sharing an id never collide). Symmetric `best_match_next` (inverted `next_of` index) mirrors
`best_match_prev` and is genuinely O(N) — confirmed both algorithmically and by a correctness
cross-check against the O(G²) reference at G=1200 with a dedicated split/merge fixture
(`on_diff_matches_reference_full_scan_at_many_groups` in cluster_transition.rs, asserts >=4 rep
transitions match byte-for-byte).

**Known gap (not a bug, flag if re-reviewing this area):** the shipped perf benchmark
(`ANIM_DIFF_WORKLOADS` / `highg_10k_2441g` in `marker_render/bench.rs`, feeding the 1.60ms number
in animation-bench.md) builds a 1:1 partial-leave fixture only (`build_anim_diff_fixture` —
every prev group sheds `leavers` members but still maps 1:1 to exactly one next group). Its
`transitions` count (4882) is 100% member-class (`is_rep == false`); `split_children`/
`merge_parents` in `diff_layer` never see an entry with `>=2` items, so no `is_rep` transition is
ever emitted or timed in this benchmark. `best_match_next` itself IS exercised at scale (it runs
unconditionally every call), but the rep-emission grouping/filtering path (`split_children`,
`merge_parents`, and `try_seed_transition`'s `new_marker_ids`/`new_rep_ids` HashSet construction
over `output.slots`, `prior_interp` reverse-map) is untimed at any N/G scale — only correctness-
checked at small N (G=2 unit tests) or G=1200 with a handful of dedicated split/merge groups (no
timing assertion there, just equality). Algorithmically these are all O(G) or O(N) single passes
(no nested loop over G found), so this is a bench-coverage gap, not a suspected complexity bug —
but if a future change touches this area, add a real high-G *rep-heavy* timing fixture (many
groups actually merging/splitting at once) rather than trusting the existing 1.60ms number to
cover it.

**Why:** surfaced during a finalize-stage performance review of the rep-animation delta; the
task specifically asked to verify the high-G bench "actually exercises rep transitions," and
reading `build_anim_diff_fixture` + the reported `transitions` count confirmed it does not.

**How to apply:** when asked to verify a benchmark's coverage claim, don't trust the docstring —
trace the fixture-generation code to what topology it actually produces, and check the
reported/asserted output shape (e.g. a `transitions` or `is_rep` count) against what the story
being tested requires.
