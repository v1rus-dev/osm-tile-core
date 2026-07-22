# Tasks: live-clustering-animations (Phase C)

Ordered. Each task: dependencies, files, acceptance (Given/When/Then), and the check that proves it.
PC-N are the plan-level acceptance criteria.

---

## T-1 — Slot-map foundation: retain MarkerId→slot + targeted write
**after:** none
**files:** `crates/osm-tile-engine/src/marker_render/pipeline.rs`, `crates/osm-tile-engine/src/android_renderer.rs`
**acceptance (PC-4):**
- GIVEN a built instance buffer, WHEN `build_marker_instances` returns, THEN it also returns the ordered
  `Vec<SlotOwner>` (`SlotOwner = Marker(MarkerId) | Rep(min_id)` per buffer index); the engine builds a
  `HashMap<MarkerId,u32>` slot map **from `Marker(..)` entries only** (cluster reps excluded BY
  CONSTRUCTION, arch n-1), rebuilt on every full rebuild.
- GIVEN a cluster rep at some slot, WHEN the tweenable slot map is built, THEN that slot is NOT a
  tween-addressable entry (a member's real id never resolves to the rep's slot).
- GIVEN a marker at slot S with origin R unchanged, WHEN `write_marker_slot_position(S, rel_offset_z0)`
  issues a targeted **8-byte** `queue.write_buffer(buffer, S*96+0, bytes)` (position field only), THEN
  the written `rel_offset_z0` bytes are **byte-identical** to what a full rebuild produces for the same
  position (the rest of the 96-byte instance is untouched — established by the seed rebuild).
- `build_marker_instances` returns a named `MarkerBuildOutput { instances, slots: Vec<SlotOwner>, groupings }`.
- GIVEN a full rebuild / rebase, WHEN it completes, THEN the slot map is re-derived from the new id-order.
**check (CPU-level, no GPU readback — mirror existing headless marker tests):** unit tests
`targeted_slot_write_is_byte_identical_to_full_rebuild` (compare two `MarkerInstance` from
`instance_from_z0` vs full-rebuild at same origin), `slot_map_rederived_after_rebuild`; build
`cargo build -p osm-tile-engine --features desktop`.

## T-2 — Grouping-snapshot seam + shared centroid helper  (was: position_generation — DROPPED)
**after:** none (parallel with T-1)
**files:** `crates/osm-tile-engine/src/marker_render/pipeline.rs`, `crates/osm-renderer/src/cluster_transition.rs` (new, centroid helper only here), `crates/osm-tile-engine/src/android_renderer.rs`
**acceptance (PC-3 foundation, arch C-1/M-3/M-4):**
- GIVEN clustering runs per layer AND `config.enabled`, WHEN `build_marker_instances` returns, THEN it
  also returns `Vec<LayerGrouping>` (`layer_idx`, `groups: Vec<GroupSnapshot{member_ids, centroid_z0,
  rep_lat, count}>`) capturing **only multi-member groups (`count >= 2`)** — singletons are NOT
  snapshotted (cost O(clusters), not O(N)); and the worker retains the PREVIOUS frame's snapshot in
  `prev_grouping` on `RendererWorker`.
- GIVEN `config.enabled == false`, THEN NO `LayerGrouping` is built (zero added allocation; rebuild stays
  exactly Phase-B cost) — snapshot construction is gated on the flag (arch n-2 / perf MAJOR).
- GIVEN a pure `cluster_centroid(members)` helper, THEN `push_clustered_layer` computes the rep centroid
  via that SAME helper (replacing its inline mean at pipeline.rs:556-570) so the rep and the diff can
  never diverge.
- `crates/osm-renderer/src/marker_store.rs` is UNCHANGED (no position_generation channel).
**check:** unit test `centroid_helper_matches_prior_rep_centroid` (helper output == old inline formula on
a fixture); `push_clustered_layer_uses_shared_centroid`; `git diff` shows marker_store.rs unchanged.

## T-3 — Pure easing/lerp + central ClusterAnimationConfig
**after:** none (parallel)
**files:** `crates/osm-renderer/src/anim.rs` (new), `crates/osm-renderer/src/lib.rs`
**acceptance (PC-7):**
- GIVEN `Easing::{Linear,EaseIn,EaseOut,EaseInOut}`, WHEN `ease(easing,t)`, THEN `ease(_,0)==0`,
  `ease(_,1)==1`, monotonic non-decreasing on [0,1], each curve matches its shape (spot values).
- GIVEN `lerp_z0(from,to,t)`, THEN componentwise linear interp; `t=0→from`, `t=1→to`.
- GIVEN `ClusterAnimationConfig`, THEN `Default` = `{enabled:true, duration_ms:250, easing:EaseOut}`;
  `validate()` rejects `duration_ms==0` when enabled.
**check:** unit tests `easing_endpoints_and_monotonic`, `lerp_z0_endpoints`, `cluster_anim_config_default`.

## T-4 — Pure per-layer transition-diff
**after:** T-2 (uses GroupSnapshot + centroid helper)
**files:** `crates/osm-renderer/src/cluster_transition.rs`, `crates/osm-renderer/src/lib.rs`
**acceptance (PC-3, arch M-2/M-4):**
- GIVEN old and new `Vec<LayerGrouping>`, WHEN `diff(prev, next)` runs, THEN per layer it matches groups
  by `member_ids` set overlap (largest `|∩|` wins; ties → nearest centroid; zero-overlap next group = a
  fresh cluster) and yields, per affected marker id, a `from` and `to` world-px position: **break-apart**
  children start at the old parent centroid; **partial split** = leaving members start at old centroid
  while the surviving sub-group stays a rep; **merge** members end at the new centroid; **joining
  singleton** (lone in prev, not snapshotted) uses `from` = current store position; **cross-cluster
  migration** from old pos to the new group's centroid; unchanged markers `from==to`.
- Deterministic (identical input → identical output). `clustering.rs` unchanged. Diff is per-layer (never
  crosses layer boundaries).
**check:** unit tests `break_apart_children_start_at_old_centroid`, `partial_split_only_leaving_members_move`,
`merge_members_end_at_new_centroid`, `cross_cluster_migration_targets_new_centroid`,
`transition_diff_is_deterministic`, `diff_is_per_layer`; `git diff` clustering.rs untouched.

## T-5 — Tween runtime + advance_animations (after prepare) + redraw pump + transition_active gate
**after:** T-1, T-3, T-4
**files:** `crates/osm-tile-engine/src/android_renderer.rs`
**acceptance (PC-6, arch C-2, perf CRIT + minors):**
- GIVEN seeded `MoveTween`s, WHEN `advance_animations(now)` runs **STRICTLY AFTER**
  `prepare_marker_instances` in `render_frame`, THEN each active marker's slot is written to its
  eased-interpolated position via `HashMap::retain` (completed dropped, no per-frame alloc), progress =
  absolute `clamp01((now-start)/duration)` (no accumulated last_tick).
- GIVEN `self.gpu.is_none()`, THEN advance still advances tween time but SKIPS the GPU write.
- GIVEN any tween active, THEN `needs_render` is re-armed (redraw pump) AND `transition_active` is set so
  `prepare_marker_instances` skips the cluster-crossing rebuild-arm and does NOT call `take_markers_dirty`
  — the whole-buffer rebuild is DEFERRED (markers_dirty left SET), not cleared; GIVEN the last tween
  completes, THEN settle (one full rebuild consuming the deferred dirty state → canonical buffer) and the
  worker idles (needs_render false).
- GIVEN an unrelated Phase-B marker update on a DIFFERENT layer lands mid-transition, THEN its
  `markers_dirty` is deferred to settle (NOT dropped) and applied by the settle rebuild.
- GIVEN an unrelated structural `generation`-bump (e.g. `upsert_markers` on a different marker) lands in a
  frame with a live tween, THEN the tweened marker does NOT snap to its final position on ANY frame
  (advance-after-prepare masks it).
**check:** integration tests `tween_writes_eased_position_each_tick`,
`worker_idles_after_last_tween_completes`, `settle_restores_static_buffer_byte_identical`,
`unrelated_rebuild_midtween_does_not_snap`, `advance_skips_gpu_write_when_surface_absent`,
`unrelated_layer_update_deferred_to_settle`.

## T-6 — Transition interception (break-apart / partial-split / merge / migration / interruption) + central toggle
**after:** T-2, T-4, T-5
**files:** `crates/osm-tile-engine/src/android_renderer.rs`
**acceptance (PC-1, PC-2, PC-9, arch M-2):**
- GIVEN `config.enabled` and a snapped-zoom crossing (or cluster-set change) that DE-clusters, WHEN
  detected in `prepare_marker_instances`, THEN instead of the instant swap it computes the per-layer
  transition-diff, swaps rep→members at t=0, seeds tweens outward, drives to completion, settles (PC-1).
- Partial split: only leaving members animate; surviving sub-group stays a rep. Merge: members animate to
  the new centroid, swap members→rep at completion (PC-2). Cross-cluster migration handled.
- GIVEN a NEW crossing before the previous settle, THEN each affected tween restarts with `from` = current
  interpolated GPU position and `active_tweens.insert` overwrites (no accumulation, no leaked tween).
- GIVEN a clustered-member move staying within a multi-member cluster, THEN Phase B full rebuild fallback,
  preserving AC-16 (PC-9).
- GIVEN `config.enabled == false`, THEN the instant swap path (current behavior) is used — no animation.
- GIVEN a camera-only pan/zoom crossing no band / changing no cluster set, THEN no animation armed (AC-25).
**check:** integration tests `zoom_in_declusters_animates_from_centroid`, `partial_split_only_leaving_move`,
`zoom_out_clusters_animates_to_centroid`, `cross_cluster_migration`,
`interrupted_transition_restarts_from_current_position`, `within_cluster_move_falls_back_to_rebuild`,
`disabled_config_uses_instant_swap`, `camera_only_change_arms_no_animation`.

## T-7 — Benches: steady tick (K-fixed/N-varying) + one-time transition-diff
**after:** T-4, T-5, T-6
**files:** `crates/osm-tile-engine/src/marker_render/bench.rs`, `crates/osm-tile-engine/benches/marker_pass.rs`
**acceptance (PC-8, perf MAJ):**
- Steady tick: fix K=50 animating markers, run N ∈ {1k, 10k}; report `advance_animations` CPU + targeted-
  write p95/p99 per N; assert p95(N=10k) within ±10% of p95(N=1k) (proves O(K) not O(N)); tick p95 ≤ 2.0ms
  DERIVED bar.
- One-time diff: separate micro-bench on `cluster_transition::diff` at a large simultaneous de-cluster
  (N≈1000, many groups); assert ≤ 4.0ms a-priori bar.
- Snapshot overhead (arch n-2 / perf MAJOR): measure `build_marker_instances` rebuild cost with
  `config.enabled` (snapshot built, count≥2) vs the Phase-B baseline (enabled=false, no snapshot) at
  N=10k; record the delta and confirm it is small and O(clusters), not O(N).
- Results → `docs/plans/live-clustering-animations/animation-bench.md`.
**check:** `cargo bench -p osm-tile-engine --features desktop` produces the artifact with both breakdowns;
bars recorded (or, on failure, the escalation lever documented — no silent pass).

## T-8 — Final gate: build/test/clippy across feature combos
**after:** T-1..T-7
**files:** — (verification only)
**acceptance (PC-7):**
- MarkerInstance stays 96 bytes; `clustering.rs` + `marker_store.rs` + `map_state.rs` unchanged; no new deps.
- All green: osm-renderer + osm-tile-engine desktop tests; workspace `--no-default-features` + mobile build;
  clippy clean.
**check:** `cargo test -p osm-renderer`, `cargo test -p osm-tile-engine --features desktop`,
`cargo build --workspace --no-default-features`, `cargo build -p osm-tile-engine --no-default-features --features mobile`,
`cargo clippy`; `size_of::<MarkerInstance>()==96` assert intact; `git diff` shows the three frozen files untouched.
