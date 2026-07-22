---
name: feed-interpolation-seam
description: Design for smooth per-marker position interpolation on a ~1Hz live feed — id-keyed feed_tweens (NOT slot-keyed), coexists with rebuilds, mask-by-advance-after-prepare, no transition_active.
metadata:
  type: project
---

Design (NOT yet implemented) for feed-position interpolation, extends [[project_cluster-animation-runtime]] + [[project_marker-gpu-buffer-model]] + [[project_engine-threading-model]].

**Core architectural split from cluster tweens.** Cluster `active_tweens` are SLOT-keyed and require a FROZEN buffer (`transition_active` defers rebuilds) — sound only because a cluster transition is EPISODIC (~250ms). Feed interpolation is PERPETUAL + PER-MARKER + STAGGERED, so it must NOT freeze rebuilds. Therefore feed tweens are a SEPARATE map `feed_tweens: HashMap<MarkerId, MoveTween>` — **id-keyed, re-resolved to slot each frame via `slot_map.get(id)`**, and **never set `transition_active`**. Reuses `MoveTween` (absolute z0 storage) + `eased_z0` as-is.

**Why id-keyed survives rebuilds.** MoveTween stores absolute zoom-0 world-px; `advance` reads `self.marker_origin_z0` per frame → a full rebuild (re-sort, re-slot) and even a floating-origin REBASE are transparent to feed tweens (unlike cluster tweens which MUST cancel on rebuild). So `force_marker_resync`/`cancel_active_transition` must NOT clear feed_tweens (deliberate divergence).

**Teleport avoidance = existing advance-after-prepare invariant.** `apply_set_marker_position` for an interpolated marker still updates the store to TARGET + marks dirty (today's semantics). The rebuild emits the instance at target; `advance_animations` runs STRICTLY AFTER `prepare_marker_instances` (render_frame ~3332/3344) and overwrites the slot with the eased position → 0 visible teleport. Same masking the cluster path relies on.

**Retarget under rapid updates:** new `from = eased_z0(existing_feed_tween, now)` (reuse cluster interruption formula, android_renderer.rs ~3048); else `from = project(current stored pos)` read BEFORE set_position overwrites. `to = project(new)`. insert overwrites.

**Cluster coexistence scope (first cut):** feed applies ONLY to individually-rendered markers (`slot_map` hit). In the shared coalesced `advance` batch, cluster `active_tweens` write FIRST, feed writes only slots NOT cluster-claimed AND resolving in slot_map. Absorbed-into-cluster markers → feed write skipped (governed by cluster tweens). Defer cross-over handling.

**#1 correctness risk — redraw pump quiescence.** `advance` keeps `needs_render` alive while EITHER map non-empty; on feed tween completion drop it + `mark_markers_dirty` (settle static instance at target). `apply_remove_markers`/`apply_clear_markers` MUST `feed_tweens.remove/clear` or the pump burns frames forever at rest.

**Config:** mirror `ClusterAnimationConfig` — `MarkerInterpolationConfig{enabled:bool,duration_ms:u32}` (default enabled=false) in osm-renderer/anim.rs + `SetMarkerInterpolationConfig` command + facade setter. Per-marker `interpolate: Option<bool>` on `MarkerOptions` (travels via upsert). Effective = `marker.interpolate.unwrap_or(global.enabled)`, evaluated in `apply_set_marker_position`.

**Hit-test:** feed does NOT set transition_active → taps stay ENABLED (a perpetual feed must not disable hit-testing), resolve at TARGET (hit-follows-interpolation deferred, same as cluster mid-tween). No cross-thread state (worker owns feed_tweens).

**Deferred:** clustered-marker interpolation, hit-follows-motion, dead-reckoning, retarget-in-flight on config change, skip-rebuild-during-glide perf optimization (mark-dirty-per-update is fine at feed scale).
