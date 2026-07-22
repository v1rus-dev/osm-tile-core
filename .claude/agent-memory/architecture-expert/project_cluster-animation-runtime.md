---
name: cluster-animation-runtime
description: Phase C live-clustering animation architecture — pure diff in renderer, slot-keyed tween runtime in engine, two-map member/rep separation, direction-gated buffer strategy.
metadata:
  type: project
---

Phase C cluster break-apart/merge animation (branch `feature/live-clustering`), extends [[project_clustering-design]] and [[project_marker-gpu-buffer-model]].

**Layering.** Pure math + diff live in `osm-renderer` (`anim.rs` = easing/lerp/`ClusterAnimationConfig`; `cluster_transition.rs` = `diff_transitions`, `GroupSnapshot`, `LayerGrouping`, `MarkerTransition{is_rep}`). Runtime tween state lives engine-side (`osm-tile-engine/src/android_renderer.rs`). Dep direction preserved engine→renderer→core; `clustering.rs` frozen/untouched.

**Two-map rep separation (the reps-invariant change).** `SlotOwner::{Marker(id), Rep(min_id)}` tags each buffer slot. `slot_map: HashMap<MarkerId,u32>` built from `Marker(..)` ONLY (members still exclusion-by-construction); `rep_slot_map` built from `Rep(..)` ONLY. Both rebuilt together in `rebuild_slot_map` (clear+repopulate) so never mutually stale. A rep's `min_id` IS a real member id, but the two maps are distinct domains and `active_tweens` is keyed by BUFFER SLOT (u32), not id — so a rep-tween and member-tween sharing an id land on disjoint slots (Marker/Rep slots never coincide). Clean separation, invariant sharpened not muddied.

**Slot-keyed tweens.** `active_tweens: HashMap<u32,MoveTween>` keyed by slot resolved once at seed. Sound ONLY because the buffer is frozen for a transition's duration: `transition_active` deferral gate blocks rebuilds; every structural rebuild path (force_marker_resync, rebase-arm, break-apart commit) clears tweens first. Fragility: invariant is convention across methods, not type-enforced; `MarkerPipeline::write_marker_slot_positions` indexes `instance_shadow[slot]` with no bounds guard.

**Direction detection (engine layer, correct).** `is_break_apart`: membership FALL→break-apart(rebuild-now), RISE→merge(defer); FLAT→group_count rise=split(break-apart)/fall=merge. Sound because a single snapped-zoom crossing is monotonic. Break-apart rebuilds new buffer now (members+split-reps get slots, tween old-centroid→dest); merge defers (keeps buffer, tween real→merged-centroid, settle materializes combined rep). Merge size-pops: rep count-bucket size snaps at settle while position tweens (break-apart reps carry final size during slide — visual asymmetry, not corruption).

**Diff purity/O(N).** Rep passes reuse inverted index: `best_match_next` symmetric to `best_match_prev`, split via `best_match` grouping, merge via `best_next`. O(N), deterministic, guarded by an in-test O(G²) reference (`diff_transitions_ref`).
