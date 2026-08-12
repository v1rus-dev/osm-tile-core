use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::marker_render::HitModelSnapshot;
use osm_renderer::MapLayer;
#[cfg(feature = "marker-render")]
use osm_renderer::{Easing, LayerGrouping, Marker, MarkerId, MarkerLayer};

use super::super::budget::MARKER_ORIGIN_REBASE_PX;
use super::super::logging::{log_info, log_warn};
use super::super::telemetry::{MarkerFrameTrace, dur_ms};
use super::{MoveTween, RendererWorker, eased_z0};

impl RendererWorker {
    // --- Marker commands + `markers_dirty` gate (AC-25) --------------------
    //
    // Each arm mutates the marker store (or the layer stack) owned by
    // `RenderState`, arms the marker dirty gate, and requests a frame. The
    // instance-buffer rebuild that consumes the gate lands in T-9; T-8 only wires
    // the command → state → flag plumbing.

    /// Insert-or-replace markers into the shared store. The store bump plus the
    /// direct `mark_markers_dirty` both arm the gate (belt and suspenders — one
    /// for immediacy, one bypass-proof).
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_upsert_markers(&mut self, markers: Vec<Marker>) {
        // Upsert = insert-or-replace: the upserted position wins immediately, so drop any
        // in-flight feed glide for these ids (else it would keep gliding to the STALE old
        // target, overwriting the upserted position). A client wanting a glide uses
        // `set_marker_position`. Mirrors the remove/clear feed-tween cleanup.
        for marker in &markers {
            self.feed_tweens.remove(&marker.id);
        }
        self.state.markers_mut().upsert_many(markers);
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Add or replace a marker layer (matched by `LayerId`). A layer change does
    /// NOT touch the marker-store generation, so the direct `mark_markers_dirty`
    /// is what arms the gate here — exactly the case the generation-delta
    /// derivation alone would miss. A layer swap can enable/disable/re-parameterise
    /// clustering, changing the marker SET the buffer holds (members ⇄ reps), so it
    /// also cancels any in-flight transition unconditionally: the tweens were seeded
    /// against the old layer's buffer and would otherwise ghost past the AC-25 zoom
    /// gate. Cancelling unconditionally is cheap (a `Vec::clear` + a bool) and safe
    /// even for a same-shape replacement — the settle rebuild rebuilds the buffer.
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_set_marker_layer(&mut self, layer: MarkerLayer) {
        match self
            .state
            .layers_mut()
            .add_or_replace(MapLayer::Marker(layer))
        {
            Ok(()) => {
                log_info("marker layer added or replaced");
                self.cancel_active_transition();
                self.mark_markers_dirty();
                self.mark_needs_render();
            }
            Err(error) => log_warn(format!("failed to add marker layer: {error}")),
        }
    }

    /// Select or deselect a marker by id (selection carries pinned-for-ordering
    /// semantics — AC-29). Both paths bump the store generation on a real change.
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_select(&mut self, id: MarkerId, selected: bool) {
        if selected {
            self.state.markers_mut().select(id);
        } else {
            self.state.markers_mut().deselect(id);
        }
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Toggle a marker's selection against the authoritative store state (marker-tap).
    /// Reads `is_selected` on the worker so the caller (which cannot see the store)
    /// needn't track it. The store's generation bump on a real change arms the rebuild
    /// so the AC-29 stacking key (selected → on top) refreshes next frame.
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_toggle_marker_selection(&mut self, id: MarkerId) {
        let selected = self.state.markers().is_selected(id);
        self.apply_select(id, !selected);
    }

    /// Remove all markers from the store, arming a rebuild so the emptied set is
    /// re-uploaded. `MarkerStore::clear` bumps the generation only when the store
    /// was non-empty, so the direct `mark_markers_dirty` here also covers a
    /// redundant clear of an already-empty store. Clearing the set is structural, so it
    /// must also cancel any in-flight transition — otherwise the AC-25 zoom gate would
    /// early-return and the live tweens would keep animating deleted markers (ghosts).
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_clear_markers(&mut self) {
        self.state.markers_mut().clear();
        self.cancel_active_transition();
        // Drop all feed tweens too — otherwise a glide for a now-deleted marker would
        // ghost AND keep the redraw pump alive forever (the #1 feed-leak risk).
        self.feed_tweens.clear();
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Remove specific markers by id, arming a rebuild so the shrunk set is re-uploaded.
    /// `MarkerStore::remove` bumps the generation per real removal; the direct
    /// `mark_markers_dirty` also covers an all-unknown-ids no-op. Removing markers is
    /// structural (it changes the set the tweens were seeded against), so — like
    /// `apply_clear_markers` — it cancels any in-flight transition, else the AC-25 zoom
    /// gate could early-return and live tweens would keep animating deleted markers.
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_remove_markers(&mut self, ids: Vec<MarkerId>) {
        for id in ids {
            self.state.markers_mut().remove(id);
            // Drop any feed tween for the removed id — otherwise it would ghost a
            // deleted marker AND keep the redraw pump alive forever (the #1 feed-leak).
            self.feed_tweens.remove(&id);
        }
        self.cancel_active_transition();
        self.mark_markers_dirty();
        self.mark_needs_render();
    }

    /// Effective feed-interpolation for a marker: the per-marker
    /// `MarkerOptions::interpolate` override wins; `None` (or an unknown id) defers to
    /// the global `marker_interp_config.enabled`.
    #[cfg(feature = "marker-render")]
    fn marker_interpolates(&self, id: MarkerId) -> bool {
        self.state
            .markers()
            .get(id)
            .and_then(|marker| marker.options.interpolate)
            .unwrap_or(self.marker_interp_config.enabled)
    }

    /// Project a geo `(lat, lon)` to zoom-0 world px, or `None` if invalid.
    #[cfg(feature = "marker-render")]
    fn project_z0(lat: f64, lon: f64) -> Option<(f64, f64)> {
        osm_renderer::GeoPoint::new(lat, lon)
            .ok()
            .and_then(|point| {
                osm_renderer::MapProjection::WebMercator
                    .project_to_world_pixels(point, 0)
                    .ok()
            })
    }

    /// The `from` z0 for a new feed tween of `id`, captured BEFORE the store is updated
    /// to the target: a still-live feed tween's CURRENT eased position (retarget — the
    /// same interruption formula the cluster path uses), else the marker's current
    /// stored position. `None` when the id is unknown.
    #[cfg(feature = "marker-render")]
    fn feed_from_z0(&self, id: MarkerId, now: Instant) -> Option<(f64, f64)> {
        if let Some(existing) = self.feed_tweens.get(&id) {
            return Some(eased_z0(existing, now));
        }
        self.state
            .markers()
            .get(id)
            .and_then(|marker| Self::project_z0(marker.lat, marker.lon))
    }

    /// Seed (or retarget) a feed tween for `id`, gliding `from → to` over the global
    /// interpolation duration. `insert` overwrites any live tween (retarget). Linear
    /// easing: a perpetual feed is constant-velocity between updates, so a retarget mid-
    /// glide is seamless. Never touches `transition_active`.
    #[cfg(feature = "marker-render")]
    fn seed_feed_tween(&mut self, id: MarkerId, from: (f64, f64), to: (f64, f64), now: Instant) {
        self.feed_tweens.insert(
            id,
            MoveTween {
                from_z0: from,
                to_z0: to,
                start: now,
                duration: Duration::from_millis(u64::from(self.marker_interp_config.duration_ms)),
                easing: Easing::Linear,
            },
        );
    }

    /// Update one marker's stored position (Phase B, Conservative — AC-8/AC-11).
    /// The store is ALWAYS updated to the target (the truth); the store bump arms the
    /// AC-25 gate so `take_markers_dirty` coalesces N same-frame moves into one rebuild.
    /// When feed-interpolation is effective for this marker, a feed tween is seeded from
    /// its pre-update position to the new target so `advance_animations` glides it
    /// (masking the teleport, since it runs strictly after the rebuild); otherwise it
    /// teleports (any stale feed tween is dropped). Invalid lat/lon are rejected at the
    /// facade, so an `Err` here is defensive only. Unknown id → silent no-op (AC-15).
    /// AC-12: an O(1) rebase check at this call site.
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_set_marker_position(&mut self, id: MarkerId, lat: f64, lon: f64) {
        let now = Instant::now();
        let interpolate = self.marker_interpolates(id);
        // Capture `from` BEFORE set_position overwrites the stored position.
        let from = if interpolate {
            self.feed_from_z0(id, now)
        } else {
            None
        };
        match self.state.markers_mut().set_position(id, lat, lon) {
            Ok(true) => {
                self.arm_marker_rebase_if_far(lat, lon);
                if interpolate {
                    if let (Some(from), Some(to)) = (from, Self::project_z0(lat, lon)) {
                        self.seed_feed_tween(id, from, to, now);
                    }
                } else {
                    // Not interpolating → drop any stale glide so it teleports cleanly.
                    self.feed_tweens.remove(&id);
                }
                self.mark_markers_dirty();
                self.mark_needs_render();
            }
            Ok(false) => {} // unknown/removed id → silent no-op
            Err(error) => log_warn(format!("ignored invalid marker position: {error}")),
        }
    }

    /// Batch position update (AC-8/AC-15). One store bump (like `upsert_many`)
    /// for the whole slice → one coalesced rebuild — load-bearing for AC-13.
    /// `set_positions` handles best-effort partial success and returns the
    /// **deduped** ids it actually applied, so the O(1) AC-12 rebase check runs
    /// exactly once per moved marker — against its FINAL persisted position (read
    /// back from the store), never a second membership lookup and never a stale
    /// duplicate coordinate. Stays O(batch), never an O(all-markers) scan. Feed tweens
    /// are seeded per-id (one `mark_markers_dirty` for the whole slice, as before);
    /// each id's `from` is captured BEFORE `set_positions` overwrites the store.
    #[cfg(feature = "marker-render")]
    pub(crate) fn apply_set_marker_positions(&mut self, positions: Vec<(MarkerId, f64, f64)>) {
        let now = Instant::now();
        // Capture pre-update `from` z0 for every interpolating id (once per id) BEFORE
        // `set_positions` overwrites the store.
        let mut froms: HashMap<MarkerId, (f64, f64)> = HashMap::new();
        for &(id, ..) in &positions {
            if self.marker_interpolates(id)
                && !froms.contains_key(&id)
                && let Some(from) = self.feed_from_z0(id, now)
            {
                froms.insert(id, from);
            }
        }
        match self.state.markers_mut().set_positions(&positions) {
            Ok(applied) if !applied.is_empty() => {
                for id in applied {
                    // Read the marker's actually-persisted final position once
                    // (last-write-wins already resolved by the store) and run the
                    // AC-12 rebase check against it — not the raw batch entry,
                    // which for a duplicate id could be the overwritten stale one.
                    if let Some((lat, lon)) = self.state.markers().get(id).map(|m| (m.lat, m.lon)) {
                        self.arm_marker_rebase_if_far(lat, lon);
                        if self.marker_interpolates(id) {
                            if let (Some(from), Some(to)) =
                                (froms.get(&id).copied(), Self::project_z0(lat, lon))
                            {
                                self.seed_feed_tween(id, from, to, now);
                            }
                        } else {
                            self.feed_tweens.remove(&id);
                        }
                    }
                }
                self.mark_markers_dirty();
                self.mark_needs_render();
            }
            Ok(_) => {} // no known ids matched → silent no-op
            Err(error) => log_warn(format!("ignored invalid marker positions batch: {error}")),
        }
    }

    /// AC-12: O(1) floating-origin guard at the position-update call site. Projects
    /// the moved marker's NEW geo position to zoom-0 world px, measures its distance
    /// from the current instance-buffer origin `R` in current-zoom SCREEN px, and if
    /// it exceeds [`MARKER_ORIGIN_REBASE_PX`] arms the existing rebase/full-rebuild
    /// path (`force_marker_resync`), which re-bases `R` on the next rebuild. The
    /// per-frame pan check (`prepare_marker_instances`) only catches the CAMERA
    /// panning away from `R`; a marker that jumps far from `R` while the camera is
    /// stationary needs this call-site check. In Conservative the generation bump
    /// already guarantees a rebuild, so this is belt-and-suspenders for the extreme
    /// case; it is the precision guard AC-12 mandates be present at the call site.
    /// Whether a zoom-0 world-px point lies outside the origin-rebase budget: its
    /// delta from the current instance-buffer origin `R` (`marker_origin_z0`),
    /// projected to current-zoom SCREEN px, exceeds [`MARKER_ORIGIN_REBASE_PX`]
    /// (squared comparison, no sqrt). Shared by the AC-12 call-site guard
    /// (`arm_marker_rebase_if_far`) and the per-frame pan check
    /// (`prepare_marker_instances`) so the identical geometry lives in one place.
    #[cfg(feature = "marker-render")]
    fn z0_exceeds_rebase_budget(&self, z0: (f64, f64)) -> bool {
        let scale = 2_f64.powf(self.state.camera().zoom);
        let dx_px = (z0.0 - self.marker_origin_z0.0) * scale;
        let dy_px = (z0.1 - self.marker_origin_z0.1) * scale;
        dx_px * dx_px + dy_px * dy_px > MARKER_ORIGIN_REBASE_PX * MARKER_ORIGIN_REBASE_PX
    }

    #[cfg(feature = "marker-render")]
    fn arm_marker_rebase_if_far(&mut self, lat: f64, lon: f64) {
        let Ok(z0) = osm_renderer::GeoPoint::new(lat, lon).and_then(|point| {
            osm_renderer::MapProjection::WebMercator.project_to_world_pixels(point, 0)
        }) else {
            return;
        };
        if self.z0_exceeds_rebase_budget(z0) {
            self.force_marker_resync();
        }
    }

    /// Arm the marker instance-buffer dirty gate directly (command-arm path).
    #[cfg(feature = "marker-render")]
    pub(crate) fn mark_markers_dirty(&mut self) {
        self.markers_dirty = true;
    }

    /// Cancel any in-flight cluster transition and settle immediately. Called by every
    /// structural mutation that changes the marker SET the tweens were seeded against —
    /// a `force_marker_resync` (surface recreate / far rebase), the per-frame rebase-arm,
    /// a `ClearMarkers`, and a marker-layer swap. A tween is keyed by a buffer slot that
    /// only means anything against the buffer it was seeded from; once the set changes,
    /// every live tween is stale and, since the AC-25 gate early-returns when the zoom did
    /// not move, would keep animating now-deleted markers for up to `duration_ms` (ghost
    /// markers). Dropping the tweens + clearing `transition_active` lets the ordinary
    /// rebuild produce the canonical buffer with no half-applied animation.
    #[cfg(feature = "marker-render")]
    fn cancel_active_transition(&mut self) {
        self.active_tweens.clear();
        self.transition_active = false;
        // NOTE: `feed_tweens` are deliberately NOT cleared here (nor in
        // `force_marker_resync`). Unlike cluster tweens (slot-keyed, valid only against
        // a frozen buffer), feed tweens are id-keyed, store absolute z0, and re-resolve
        // their slot + read `marker_origin_z0` every frame — so a rebuild, a re-sort, or
        // a floating-origin rebase is transparent to them. Only an actual removal of the
        // marker invalidates a feed tween (handled in remove/clear).
    }

    /// Force the next `prepare_marker_instances` to rebuild + re-upload the instance
    /// buffer regardless of the store generation. Used after a GPU surface
    /// (re)creation: the new `MarkerPipeline` starts empty, but the marker store may
    /// be unchanged, so the generation-delta gate alone would never repopulate it
    /// and markers would silently vanish. Resetting the recorded generation to a
    /// sentinel (plus arming the flag) guarantees exactly one resync rebuild —
    /// mirroring how tiles reactively repopulate a fresh surface.
    #[cfg(feature = "marker-render")]
    pub(crate) fn force_marker_resync(&mut self) {
        self.markers_dirty = true;
        self.last_marker_generation = u64::MAX;
        // Drop the recorded cluster zoom so the forced rebuild re-clusters from
        // scratch and re-anchors it (the rebuild block records it again).
        self.last_cluster_zoom = None;
        self.buffer_is_clustered = false;
        // Cancel-on-structural-resync (T-5): a hard rebuild (surface recreate, or a
        // rebase via `arm_marker_rebase_if_far`) re-derives the slot map and buffer,
        // invalidating any in-flight tween. Clear the tweens and settle so the forced
        // rebuild produces the canonical buffer with no half-applied animation.
        self.cancel_active_transition();
    }

    /// The camera center in the zoom-0 world-pixel space (the space
    /// `MarkerInstance::rel_offset_z0` and the floating origin `R` live in). Depends
    /// only on lat/lon (z0), so a zoom-only change never moves it.
    #[cfg(feature = "marker-render")]
    pub(crate) fn camera_center_z0(&self) -> (f64, f64) {
        let camera = self.state.camera();
        osm_renderer::GeoPoint::new(camera.center_lat, camera.center_lon)
            .and_then(|center| {
                osm_renderer::MapProjection::WebMercator.project_to_world_pixels(center, 0)
            })
            .unwrap_or((0.0, 0.0))
    }

    /// Consume the marker dirty gate: return whether the instance buffer must be
    /// rebuilt and, if so, record the generation just consumed and clear the flag.
    ///
    /// Bypass-proof: before reading the flag it re-derives dirtiness from the
    /// store's `generation()` delta, so a mutation made straight through
    /// `markers_mut()` (outside a command arm, which would not have set the flag)
    /// still reports dirty exactly once. After a `true` result the recorded
    /// generation advances, so an unrelated frame that follows observes no delta
    /// and reports clean → zero rebuilds (AC-25). T-9 calls this in the render
    /// path; it is unused in T-8 outside tests.
    #[cfg(feature = "marker-render")]
    pub(crate) fn take_markers_dirty(&mut self) -> bool {
        let generation = self.state.markers().generation();
        if generation != self.last_marker_generation {
            self.markers_dirty = true;
        }
        let dirty = self.markers_dirty;
        if dirty {
            self.last_marker_generation = generation;
            self.markers_dirty = false;
        }
        dirty
    }

    /// Whether any marker layer actually produces clusters at `snapped_zoom` —
    /// full parity with `build_marker_instances`' clustering gate: the layer has
    /// `cluster: Some(opts)` AND `snapped_zoom <= opts.max_zoom` AND the layer is
    /// contributing (`common.visible` AND `layer.min_zoom <= snapped_zoom <=
    /// layer.max_zoom`). Used to decide whether a snapped-zoom crossing must arm a
    /// cluster recompute (AC-18) WITHOUT arming a wasted rebuild when output would
    /// be byte-identical (no clustering layer, layer hidden, or snapped outside a
    /// layer's / the cluster's zoom range) — that is what keeps AC-25 intact.
    ///
    /// It deliberately does NOT evaluate `layer.filter.matches` (whether a filter
    /// excludes every marker is a harder per-marker problem), so a crossing above a
    /// fully-filtered-out clustering layer can still arm one wasted — but correct —
    /// rebuild: an accepted, narrower scope than full per-marker parity.
    #[cfg(feature = "marker-render")]
    fn clustering_active_at(&self, snapped_zoom: u32) -> bool {
        self.state
            .layers()
            .layers()
            .iter()
            .any(|layer| matches!(layer, MapLayer::Marker(m) if m.clusters_at(snapped_zoom)))
    }

    /// Per-frame marker instance-buffer gate (AC-25). When `take_markers_dirty`
    /// reports a change, rebuild the instance list from the shared store, bump the
    /// instrumentation counter, and re-upload to the GPU (if a surface exists). A
    /// frame with no pending marker change does NOTHING here — zero rebuilds — so
    /// an unrelated trigger (tile prefetch) never touches the marker buffer. Kept
    /// separate from the per-frame uniform write (which is cheap and always runs in
    /// the marker pass), so a camera-only move is a pure uniform update.
    // Wall-clock entry retained for the pre-Phase-C worker tests (they don't animate,
    // so the exact `now` is irrelevant). `render_frame` calls `prepare_marker_instances_at`
    // directly with the frame's `now` so seeded tween starts share the exact instant
    // `advance_animations` then ticks against (t = 0 on the seed frame).
    #[cfg(all(test, feature = "marker-render"))]
    pub(crate) fn prepare_marker_instances(&mut self) {
        self.prepare_marker_instances_at(Instant::now());
    }

    /// Per-frame marker instance-buffer gate at an explicit `now` (Phase C, T-6): the
    /// `now` becomes the `start` of any tween this rebuild seeds and the sample point
    /// for a re-entrant tween's interrupted `from`, so the seed and the same-frame
    /// `advance_animations` agree on absolute progress.
    #[cfg(feature = "marker-render")]
    pub(crate) fn prepare_marker_instances_at(&mut self, now: Instant) {
        // Reset this frame's marker-path trace accumulator (zero-cost when the trace
        // is off — a handful of stores, never read).
        if self.marker_trace_enabled {
            self.marker_trace = MarkerFrameTrace::default();
        }
        let center_z0 = self.camera_center_z0();

        // Floating-origin re-base: if the camera has panned past the pixel budget
        // from the current reference `R`, arm a rebuild so instances are recomputed
        // against a fresh `R` (kept near the camera → f32-precise at high zoom).
        // Gated on a non-empty store: with nothing to place there is nothing to
        // re-base, and the initial `R` (0,0) would otherwise spuriously trip this.
        if !self.state.markers().is_empty() && self.z0_exceeds_rebase_budget(center_z0) {
            self.markers_dirty = true;
            // Cancel-on-structural-resync (rebase-arm branch, T-5): a floating-origin
            // rebase re-bases `R` and re-derives the slot map, invalidating every
            // in-flight tween's offset basis. A hard rebase must win NOW — cancel the
            // transition and settle so the ordinary rebuild below runs cleanly.
            self.cancel_active_transition();
        }

        // Phase-C tween gate (T-5, arch C-2). While a cluster transition is animating
        // (and no structural rebase above cancelled it), the per-frame tween writes own
        // the instance buffer. DEFER the whole-buffer rebuild to settle: skip the
        // cluster-crossing rebuild-arm below and do NOT call `take_markers_dirty`, so
        // `markers_dirty` is left SET (never cleared) — an unrelated `generation`-bump
        // on another layer mid-transition is applied by the settle rebuild, not dropped.
        // `advance_animations` clears `transition_active` when the last tween completes;
        // the NEXT frame then runs the ordinary rebuild (= settle).
        //
        // EXCEPTION — re-entrant crossing (interruption, plan §D, T-6). A NEW snapped-zoom
        // crossing (fast pinch-zoom) that arrives before settle must RE-TARGET the
        // in-flight tweens, not be deferred. Detect it exactly as the crossing-arm below
        // does (snapped moved off the animation's anchored `last_cluster_zoom`, and
        // clustering is involved at the new zoom or in the current buffer); on such a
        // crossing fall through so the interception re-diffs and re-seeds (its seed
        // reads each still-active tween's current interpolated position for the new
        // `from`, and `insert` overwrites — never accumulates). Any other frame defers.
        if self.transition_active {
            let snapped = self.state.camera().lower_tile_zoom();
            let re_entrant_crossing = self.last_cluster_zoom != Some(snapped)
                && (self.clustering_active_at(snapped) || self.buffer_is_clustered);
            if !re_entrant_crossing {
                return;
            }
            // Arm the rebuild so `take_markers_dirty` triggers the re-diff below.
            self.markers_dirty = true;
        }

        // Clustering output depends on the SNAPPED integer zoom (T-6 projects to
        // world-px at `lower_tile_zoom()`), so a snapped-zoom crossing while a layer
        // is actually clustering at that zoom must arm a recompute. This sees the
        // already-coalesced camera (a fast multi-level zoom between frames lands on
        // one snapped value here → one rebuild), and stays AC-25-safe: a camera-only
        // zoom that does not move `lower_tile_zoom()`, or a crossing where nothing
        // clusters, arms nothing.
        // Arm on a snapped-zoom change whenever clustering affects EITHER the new
        // snapped zoom OR the currently-built buffer. The `buffer_is_clustered`
        // clause is what handles zooming OUT of the band: at the new zoom nothing
        // clusters (so `clustering_active_at` is false), but the buffer still holds
        // stale cluster reps built at the old zoom that must be de-clustered (AC-14).
        let snapped = self.state.camera().lower_tile_zoom();
        if self.last_cluster_zoom != Some(snapped)
            && (self.clustering_active_at(snapped) || self.buffer_is_clustered)
        {
            self.markers_dirty = true;
        }

        if !self.take_markers_dirty() {
            return;
        }
        // Prospective floating-origin for this rebuild — re-based to the camera center
        // so the freshly built offsets are measured from near the camera. Committed by
        // the instant-rebuild and break-apart paths (both upload a new buffer). A
        // MERGE-defer keeps the CURRENT buffer + its old origin, so it must NOT adopt
        // this — handled inside `try_seed_transition`.
        let new_origin = center_z0;
        let new_clustered = self.clustering_active_at(snapped);

        // One full CPU rebuild. `groupings` is `Some` iff cluster animations are enabled
        // (the transition-diff's only consumer); on the disabled path it stays `None`.
        let build_t = self.marker_trace_enabled.then(Instant::now);
        let output = crate::marker_render::build_marker_instances(
            &self.state,
            new_origin,
            &self.cluster_anim_config,
        );
        if let Some(t) = build_t {
            self.marker_trace.build_ms = dur_ms(t.elapsed());
            self.marker_trace.rebuild_happened = true;
        }

        // Phase-C transition interception (T-6). When enabled and the per-layer diff of
        // this rebuild's grouping against `prev_grouping` is non-empty, seed an animated
        // break-apart / merge instead of an instant swap and handle the buffer per
        // direction; then this frame is done (`advance_animations` runs the first tick +
        // the redraw pump). An empty diff (camera-only crossing → AC-25, or a within-
        // cluster move → AC-16) or a disabled config falls through to the instant swap.
        let seed_t = self.marker_trace_enabled.then(Instant::now);
        if self.cluster_anim_config.enabled
            && self.try_seed_transition(&output, new_origin, snapped, new_clustered, now)
        {
            if let Some(t) = seed_t {
                self.marker_trace.seed_ms = dur_ms(t.elapsed());
                self.marker_trace.seed_happened = true;
            }
            return;
        }
        if let Some(t) = seed_t {
            // Seed evaluated but returned false (topology equal / empty diff / no
            // seedable subset) — still record how long the diff attempt cost.
            self.marker_trace.seed_ms = dur_ms(t.elapsed());
        }

        // Instant rebuild (Phase-B path / settle / disabled): commit the freshly built
        // buffer. Anchor the cluster zoom + clustered flag to this rebuild so the next
        // frame at the same snapped zoom does not double-rebuild and a later crossing
        // back out of the band still arms a de-cluster (AC-14/AC-25). `output.groupings`
        // is MOVED into the commit (no clone).
        self.commit_full_rebuild(
            &output.instances,
            &output.slots,
            output.groupings,
            output.hit_model,
            new_origin,
            snapped,
            new_clustered,
        );
    }

    /// Re-derive BOTH tweenable slot maps from a rebuild's per-slot owner tags: the member
    /// `MarkerId → slot` map from `Marker(..)` entries and the SEPARATE rep `min_id → slot`
    /// map from `Rep(..)` entries. Reps stay excluded from the member map by construction
    /// (a member's real id never resolves to a rep's slot); the rep map is what lets a
    /// representative be tweened on a cluster merge / split. Called on every full rebuild so
    /// a rebase / re-sort never leaves a stale slot index (Phase C, T-1).
    #[cfg(feature = "marker-render")]
    fn rebuild_slot_map(&mut self, slots: &[crate::marker_render::SlotOwner]) {
        self.slot_map.clear();
        self.rep_slot_map.clear();
        for (slot, owner) in slots.iter().enumerate() {
            match owner {
                crate::marker_render::SlotOwner::Marker(id) => {
                    self.slot_map.insert(*id, slot as u32);
                }
                crate::marker_render::SlotOwner::Rep(min_id) => {
                    self.rep_slot_map.insert(*min_id, slot as u32);
                }
            }
        }
    }

    /// Commit a freshly built marker buffer as the live one: anchor the cluster zoom +
    /// clustered flag, bump the rebuild count, re-derive the slot map, retain the grouping
    /// snapshot for the transition-diff (T-4/T-6), and upload the instances. Shared by the
    /// instant-swap path and the break-apart seed (identical commit order). `groupings` is
    /// taken by value so the instant path can MOVE `output.groupings` (no clone) while the
    /// break-apart path passes an owned clone (it still needs `output` afterwards).
    #[cfg(feature = "marker-render")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_full_rebuild(
        &mut self,
        instances: &[crate::marker_render::MarkerInstance],
        slots: &[crate::marker_render::SlotOwner],
        groupings: Option<Vec<LayerGrouping>>,
        hit_model: HitModelSnapshot,
        new_origin: (f64, f64),
        snapped: u32,
        new_clustered: bool,
    ) {
        self.marker_origin_z0 = new_origin;
        self.last_cluster_zoom = Some(snapped);
        self.buffer_is_clustered = new_clustered;
        self.marker_rebuild_count = self.marker_rebuild_count.saturating_add(1);
        let slotmap_t = self.marker_trace_enabled.then(Instant::now);
        self.rebuild_slot_map(slots);
        if let Some(t) = slotmap_t {
            self.marker_trace.slotmap_ms += dur_ms(t.elapsed());
        }
        self.prev_grouping = groupings;
        // Adopt the freshly built hit model as the live one and publish it (with the
        // current camera/viewport) for `hit_test_at`. Bound to the commit point so hit
        // timing tracks the on-screen buffer: a break-apart commits now, a merge defers
        // its commit to settle — both keep the published model in sync automatically.
        self.hit_model = Arc::new(hit_model);
        self.publish_hit_state();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.upload_marker_instances(instances, new_origin);
        }
    }

    /// Publish the FULL hit-test inputs — committed `model` + live camera/viewport +
    /// the transition flag — into the shared `hit_state` for the caller thread's
    /// `hit_test_at`. Used ONLY by the model-owning paths (`commit_full_rebuild` and
    /// the `try_seed_transition` seed tail); a camera/viewport-only refresh must use
    /// [`refresh_published_camera_viewport`](Self::refresh_published_camera_viewport)
    /// instead, so it can never republish `transition_active`/`model` together.
    /// Locks only briefly; a poisoned lock is ignored (best-effort, like `latest_stats`).
    ///
    /// `transition_active` mirrors the worker's own flag, which stays true from the
    /// seed until the last tween completes. It is deliberately NOT re-published inside
    /// `advance_animations`' settle nor `cancel_active_transition`: the model only
    /// becomes consistent with the settled GPU buffer at the settle+1
    /// `commit_full_rebuild` (break-apart re-affirms the static buffer; merge
    /// materialises the reps), so leaving the flag true until that commit republishes
    /// it `false` — atomically with the settled `model` — keeps the suppression window
    /// exactly as long as the model is out of sync. Because ONLY this method writes the
    /// flag+model pair, the flag can transition true→false solely alongside the
    /// settled model swap; the camera/viewport refresh path cannot clear it early.
    #[cfg(feature = "marker-render")]
    pub(crate) fn publish_hit_state(&self) {
        if let Ok(mut published) = self.hit_state.lock() {
            published.model = self.hit_model.clone();
            published.camera = self.state.camera();
            published.viewport = self.state.viewport();
            published.transition_active = self.transition_active;
        }
    }

    /// Refresh ONLY the published `camera`/`viewport` (the transform `hit_test_at` maps
    /// taps through), leaving `model` and `transition_active` exactly as last published.
    /// Used by the camera-only move (AC-25: no rebuild) and the viewport rebuild, which
    /// must never republish the transition flag: doing so could pair a `false` flag with
    /// a still-pre-settle `model` in the tick between a tween completing / a structural
    /// cancel (both flip the worker flag without publishing) and the settle
    /// `commit_full_rebuild`. Keeping this path off `model`/`transition_active` preserves
    /// the true→false-only-with-settled-model invariant. O(1) under the lock.
    #[cfg(feature = "marker-render")]
    pub(crate) fn refresh_published_camera_viewport(&self) {
        if let Ok(mut published) = self.hit_state.lock() {
            published.camera = self.state.camera();
            published.viewport = self.state.viewport();
        }
    }
}
