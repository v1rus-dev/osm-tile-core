---
name: i4-zoom-to-cluster
description: I4 design — animated camera zoom-to-tapped-cluster-until-dissolve + global toggle. Dissolve-zoom = lazy caller-side re-cluster; camera anim = scalar-zoom tween + per-frame zoomed_about (no center lerp); toggle example-local.
metadata:
  type: project
---

Design decision for feature I4 (animated camera zoom to a tapped cluster until it breaks apart + global on/off). Extends [[hit-test-seam]] and [[cluster-animation-runtime]].

**A. Dissolve-zoom → Option 2 (lazy, caller-side), NOT eager or request/response.**
Why: taps are RARE, rebuilds INFREQUENT; eager (per-rebuild, per-cluster whole-layer re-cluster) wastes work when no tap happens; a request/response channel contradicts the established publish-snapshot + pure-fn-on-caller-thread seam (same reason A beat B in [[hit-test-seam]]). Reuses the pure `osm_renderer::clustering::cluster` unchanged → zero divergence with the render grouping.
- Snapshot gains `Vec<LayerClusterContext>` (engine, `marker_render/hit_model.rs`): per clustering layer, `points_z0: Vec<{id, world_z0:(f64,f64), clusterable}>` for EVERY claimed marker (members + singletons — not just reps), plus `radius: ClusterRadius, algorithm, min_points, cluster_max_zoom(=opts.max_zoom), layer_max_zoom, focal_lat`. Captured in `build_marker_instances`/`push_clustered_layer` from the `by_id` z0 positions (unscaled z0, re-scaled per trial zoom).
- Pure helper added to osm-renderer `clustering.rs`: `members_separated(groups, tapped) -> bool`.
- Search loop lives in the engine facade (`android_renderer.rs`, caller thread, sibling to `hit_test_at`): `cluster_dissolve_zoom(members) -> Option<u32>`. Linear scan trial zoom `from+1 ..= min(cluster_max+1, MAX_ZOOM)`, re-scaling z0 by 2^z, resolving radius via `resolve_cluster_radius_px` (make pub(crate)), calling `cluster`, first zoom where `members_separated` wins. Linear (not binary) — separation is monotonic only for Pixels radius; Meters is ZOOM-INVARIANT (world_px and radius_px both scale 2^z → grouping identical every zoom → dissolves only at max_zoom+1 when clustering turns off). Linear scan is correct for both.

**B. Camera anim → scalar-zoom tween + per-frame `zoomed_about`; NO `MapCamera::lerp`.**
Pitfall: lerping center_lat/lon and zoom independently drifts the pinned point (center is a nonlinear fn of zoom in the pin equation). Fix: capture `start_camera` + `anchor_screen` at tap; each frame `camera_t = start_camera.zoomed_about(viewport, anchor_screen, ease_zoom(t))` — the pin is exact at every t, bearing/pitch preserved by `..self`. Reuses tested `zoomed_about` + `anim::ease`; only scalar zoom interpolates. Example owns wall-clock (start Instant + duration), pumps in about_to_wait/redraw (already re-arms ~60fps), send_camera each frame. Consistent with I1's pure-primitive-in-renderer / driver-in-example seam.

**Toggle → example-local bool (HUD checkbox, default true).** Off = keep I2 instant single-step. Camera-animation enable is a DRIVER concern (wall-clock timing); the engine has no animated-camera concept (SetCamera is instantaneous). Distinct from engine `ClusterAnimationConfig.enabled` (governs render-side break-apart tween). Do NOT push camera timing into the worker.

**C. Interplay.** Camera tween → zoom crossing → marker rebuild → Phase-C break-apart tween is a FORWARD chain, no feedback into the camera tween (schedule fixed at tap). `transition_active` suppresses hit-test during the render tween — benign (user isn't tapping mid-zoom); add example guard: ignore cluster taps while a camera tween is active. Multi-level jumps (Meters → max_zoom+1) cross several boundaries → several restarting break-apart tweens (Phase-C clears tweens per rebuild) — busy but correct; duration-scaling deferrable. Degenerate: cluster_max_zoom >= MAX_ZOOM + members stay grouped at MAX_ZOOM → return ceiling (best-effort), None only for no-viewport/members-not-found.

**Risks:** per-rebuild `LayerClusterContext` capture is O(N)/clustering-layer on EVERY rebuild (bigger cost than the rare-tap search) — gate behind interaction-enabled if mobile profiling flags it. Meters-radius dissolve = big zoom jump (UX). TOCTOU between hit_test_at and cluster_dissolve_zoom is benign.
