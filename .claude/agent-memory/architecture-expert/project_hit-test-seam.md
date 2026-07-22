---
name: hit-test-seam
description: Tap hit-testing design — recommend approach A (owned candidate snapshot captured during build_marker_instances, published via Arc<Mutex>, pure hit_test run on caller thread). Rejected B (re-run clustering at tap time).
metadata:
  type: project
---

Design decision for wiring `osm_renderer::hit_test` (pure, in `crates/osm-renderer/src/hit_test.rs`, currently dormant/no call sites) into taps.

**Recommendation: A (capture + publish an owned snapshot), not B (re-run clustering at tap time).** Decisive reason is the thread split, not just single-source-of-truth: the worker owns `RenderState`; taps arrive on the UI/JNI thread. B would have to publish RAW state (markers+layers+camera+config) across the boundary and re-run O(N) clustering per tap anyway — so it does NOT avoid publishing state, it just publishes less-derived state and duplicates the grouping logic (divergence risk, and it can't represent mid-animation visual state). A publishes the already-derived footprints; the grouping is computed exactly once.

**Snapshot shape (owned, no borrows across threads):** first cut clones the individual `Marker`s (SlotOwner::Marker entries) — carries ALL footprint inputs (point, anchor, icon/size) with zero risk of omitting a field — plus cluster records for SlotOwner::Rep entries: `{ centroid_geo (via osm_core unproject_from_world_pixels(centroid_z0)), size_px, member_ids, z_index, on_top }`. Store GEO for clusters (camera-independent) so the LIVE camera is applied at tap time — pan/zoom between rebuilds never stales the hit model. Tap handler rebuilds `&[HitCandidate]` borrowing from the snapshot's owned `Vec<Marker>`; `HitCandidate::Marker`'s `&'a Marker` borrow is satisfied by the snapshot, held under an Arc clone for the scan. Pure fn used UNCHANGED (minimal diff). 2b optimization (compact owned record + a pure-fn record entry, avoids Marker clone) deferred until mobile memory profiling flags it.

**Publish:** `Arc<Mutex<PublishedHitState { model: Arc<HitModelSnapshot>, camera, viewport }>>`, mirroring `stats`. Updated at `commit_full_rebuild` (tracks the live buffer through both animation directions — merge-defer keeps it de-clustered, matching screen) and camera/viewport updated on every SetCamera/Resize apply. Reading camera fresher than the snapshot is correct, not a hazard (geo is camera-independent).

**Public API:** `AndroidMapRenderer::hit_test_at(screen_point) -> Option<HitTarget>` — locks, Arc-clones snapshot + copies camera/viewport, unlocks, runs `osm_renderer::hit_test` on the CALLER thread (synchronous, lock held only microseconds). Re-export `HitTarget` from `osm_tile_engine` (as MapCamera is). Async command-to-worker path rejected (frame of latency).

**groupings vs hit model:** keep SEPARATE. Do NOT generalize the anim `groupings` snapshot (count>=2 only, anim-gated) to carry hit fields — that regresses the deliberately-zero disabled-anim cost. Emit both from the SAME emission points in build_marker_instances (no second clustering pass).

**Deferred:** per-marker screen_rotation in footprint (pure fn already documents it doesn't rotate the box), hit-testing against in-flight tween positions (settled grouping only, animations <=250ms), cluster-id formation (HitTarget::Cluster returns members only).

See [[engine-threading-model]], [[marker-gpu-buffer-model]], [[cluster-animation-runtime]].
