---
name: marker-gpu-buffer-model
description: How the GPU marker instance buffer is built/uploaded/ordered today — load-bearing constraints for any dynamic per-marker position-update (Phase 4) work.
metadata:
  type: project
---

The GPU marker path (osm-tile-engine) is a **full-rebuild, stacking-ordered, single-buffer** design. Facts that constrain Phase-4 dynamic position updates:

- **No MarkerId→slot map exists.** `build_marker_instances` (pipeline.rs:330) returns a `Vec<MarkerInstance>` rebuilt from scratch each dirty frame, then **sorted by AC-29 stacking order** (`pairs.sort_unstable_by(stacking_cmp)`, pipeline.rs:436) — NOT id-order, NOT insertion-order. Upload is a full `queue.write_buffer(buf, 0, all)` (pipeline.rs:777). Store is a `HashMap` with arbitrary iter order (marker_store.rs:115).
- **Floating-origin single-R f32 scheme.** `MarkerInstance.rel_offset_z0 = world_z0 − R` (f64→f32, pipeline.rs:264); uniform carries `origin_minus_center = R − camera_center`; shader sums them ×2^zoom. Precision budget: error ≈ (screen-distance-from-R)·2⁻²³ px. Rebase when pan > 2²¹ screen px (android_renderer.rs:1465). **The rebase gate is CAMERA-pan-only** (android_renderer.rs:1916) — it does NOT monitor a marker drifting far from R. A rebase forces a full rebuild → invalidates every rel_offset → any slot map must be rebuilt in lockstep.
- **Cluster reps are synthetic** (no MarkerId; use `min(member_ids)` as stacking id, pipeline.rs:549-575). A clustered layer's instance set is a function of ALL member positions → no stable slot for a marker inside a multi-member group.
- **Dirty gate** = `markers_dirty` bool + store `generation()` delta (`take_markers_dirty`, android_renderer.rs:1865). Every store mutation bumps generation → full rebuild. A cheap position-nudge path must NOT reuse this channel or it defeats itself.

**Key tension for Phase 4:** a position update changes the marker's `lat`, which changes its AC-29 stacking key (stale paint order if slot kept fixed) and, for clustered layers, its group membership (whole-set recompute). So "stable slots" work cleanly only for non-clustered singletons; they are an optimistic cache, not an invariant.

**Recommendation on record:** Conservative (throttled full rebuild behind `set_marker_position`) likely suffices at the depot/bus scale — the same "tens of KB upload is negligible" assumption that justifies partial writes also makes a full re-upload negligible. Build the slot map only if a bench at realistic N (1k/10k, continuous motion) demands it. See [[clustering-design]].

**Landed (branch `feature/live-clustering`, Conservative Phase A+B):**
- **Meters radius = config tag in renderer, conversion in engine.** `ClusterRadius { Pixels(f32), Meters(f32) }` lives in `osm-renderer/marker_style.rs` as a pure *uninterpreted* config unit; the meters→px conversion (`resolve_cluster_radius_px` via `osm_core::meters_per_pixel(focal_lat, snapped_zoom)`) lives ONLY at the engine caller seam `push_clustered_layer` (pipeline.rs). `clustering.rs`/`ClusterParams.radius_px` (f64) stay pixel-only and unchanged (AC-7). This is the established "what=config in renderer, how=resolve in engine" boundary — replicate it for any future unit-tagged config.
- **Mobile has its OWN radius plumbing** (`MapState.cluster_radius_px: f64` + free-fn `cluster_markers`); it never consumed `ClusterOptions`, so the `radius_px→radius` rename didn't touch map_state.rs and Meters is structurally unreachable from mobile (OQ-2→A).
- **`arm_marker_rebase_if_far` (android_renderer.rs, AC-12 O(1) call-site check) is redundant-in-effect under Conservative** — `R` re-bases to the camera center on EVERY rebuild (android_renderer.rs:2083) and every move already forces a rebuild. It is NOT dead code: it is the exact precision seam **Classic** needs, where a targeted `write_buffer` does not rebuild/re-base, so a marker jumping far from `R` must fall back to full rebuild. Do not delete it when reading Conservative.
- **Classic escalation seam is clean:** store `set_position/set_positions -> Result<bool, TileError>` signatures stay stable; Classic only swaps the internal `generation` bump for `position_generation` (a type-level invariant amendment, already specced) and branches inside `apply_set_marker_position` (targeted write for singleton/non-clustered, full-rebuild fallback for clustered members per AC-16). `MarkerInstance` stays 96B for Phase C.
