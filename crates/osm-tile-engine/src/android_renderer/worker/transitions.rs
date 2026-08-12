use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

#[cfg(feature = "marker-render")]
use osm_renderer::{
    Easing, LayerGrouping, MarkerId, MarkerStore, MarkerTransition, diff_transitions, ease,
    groupings_topologically_equal, layer_fingerprints, lerp_z0,
};

use super::super::telemetry::dur_ms;
use super::RendererWorker;

/// One in-flight cluster-transition position tween (Phase C, T-5). Interpolates a
/// marker from `from_z0` to `to_z0` in zoom-0 world pixels over `duration` starting at
/// `start`, using ABSOLUTE elapsed progress (`clamp01((now - start)/duration)`) — no
/// accumulated `last_tick`/dt, so a dropped frame never desyncs the animation.
#[cfg(feature = "marker-render")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoveTween {
    pub(crate) from_z0: (f64, f64),
    pub(crate) to_z0: (f64, f64),
    pub(crate) start: Instant,
    pub(crate) duration: Duration,
    pub(crate) easing: Easing,
}

/// The eased zoom-0 world-pixel position of `tween` at `now` — the ONE formula shared
/// by the per-tick `advance_animations` loop AND (T-6) the interruption path (a
/// re-entrant tween's new `from` is `eased_z0(old_tween, now)`), so the two never use
/// two different curves. Progress is absolute (`elapsed / duration`, clamped to
/// `[0, 1]`); a zero-duration tween reads as complete (`t = 1`). `saturating_duration_since`
/// guards against `now < start`.
#[cfg(feature = "marker-render")]
pub(crate) fn eased_z0(tween: &MoveTween, now: Instant) -> (f64, f64) {
    let duration_s = tween.duration.as_secs_f32();
    let t = if duration_s > 0.0 {
        (now.saturating_duration_since(tween.start).as_secs_f32() / duration_s).clamp(0.0, 1.0)
    } else {
        1.0
    };
    lerp_z0(tween.from_z0, tween.to_z0, ease(tween.easing, t))
}

/// Total multi-member cluster membership across every layer of a grouping snapshot
/// (each snapshotted group has `count >= 2`). Used to detect the direction of a
/// snapped-zoom crossing (T-6): a monotonic crossing either RAISES membership
/// (markers merge into clusters → members LOSE their individual slots) or LOWERS it
/// (clusters break apart → members GAIN individual slots).
#[cfg(feature = "marker-render")]
fn membership_count(grouping: &[LayerGrouping]) -> usize {
    grouping
        .iter()
        .flat_map(|layer| layer.groups.iter())
        .map(|group| group.member_ids.len())
        .sum()
}

/// Total number of multi-member cluster groups across every layer of a grouping snapshot.
/// The secondary crossing-direction signal (T-6): when membership is FLAT (a pure rep
/// split / merge), a rising group count is a cluster SPLIT (break-apart branch) and a
/// falling one is a cluster MERGE (merge branch).
#[cfg(feature = "marker-render")]
fn group_count(grouping: &[LayerGrouping]) -> usize {
    grouping.iter().map(|layer| layer.groups.len()).sum()
}

/// Real zoom-0 world-pixel position of every marker in a group whose topology CHANGED
/// between `prev` and `next` — the `current_pos` map `diff_transitions` needs for a
/// break-apart child's `to` and a merge member's `from`. Projected straight from the
/// store the SAME way `build_marker_instances` projects (`project_to_world_pixels(.., 0)`),
/// so a tween endpoint lands byte-for-byte where a full rebuild would place the marker.
///
/// A group whose `(layer_idx, topology_fingerprint)` appears in BOTH frames is **stable**
/// — its members are never tweened (the diff marks them stable) — so projecting them is
/// wasted work and they are skipped. Cost is therefore O(members of *changed* groups),
/// narrower than the union of all involved members, and never the whole store. (A
/// fingerprint collision could at worst skip a member that needed projecting, dropping
/// one frame's tween for it — the same accepted, astronomically-unlikely degradation the
/// topology short-circuit carries.)
#[cfg(feature = "marker-render")]
fn involved_positions(
    store: &MarkerStore,
    prev: &[LayerGrouping],
    next: &[LayerGrouping],
) -> HashMap<MarkerId, (f64, f64)> {
    let fingerprints = |groupings: &[LayerGrouping]| -> HashSet<(usize, u64)> {
        layer_fingerprints(groupings).collect()
    };
    let prev_fps = fingerprints(prev);
    let next_fps = fingerprints(next);

    let mut ids: HashSet<MarkerId> = HashSet::new();
    // A prev group is stable iff its fingerprint also exists in next (and vice-versa);
    // only changed groups contribute members that might tween.
    for layer in prev.iter() {
        for group in &layer.groups {
            if next_fps.contains(&(layer.layer_idx, group.topology_fingerprint)) {
                continue;
            }
            ids.extend(group.member_ids.iter().copied());
        }
    }
    for layer in next.iter() {
        for group in &layer.groups {
            if prev_fps.contains(&(layer.layer_idx, group.topology_fingerprint)) {
                continue;
            }
            ids.extend(group.member_ids.iter().copied());
        }
    }
    let mut out = HashMap::with_capacity(ids.len());
    for id in ids {
        if let Some(marker) = store.get(id)
            && let Ok(z0) =
                osm_renderer::MapProjection::WebMercator.project_to_world_pixels(marker.point(), 0)
        {
            out.insert(id, z0);
        }
    }
    out
}

impl RendererWorker {
    /// Try to intercept a pending full rebuild as an animated cluster break-apart /
    /// merge (Phase C, T-6). `output` is this frame's freshly built buffer (origin
    /// `new_origin`, snapped zoom `new_snapped`, `new_clustered` = whether it clusters).
    ///
    /// Returns `false` — leaving all worker state untouched — when there is nothing to
    /// animate: no previous grouping to diff against (first rebuild), or the per-layer
    /// [`diff_transitions`] is empty (camera-only crossing → AC-25, or a within-cluster
    /// move → AC-16). The caller then performs the ordinary instant rebuild.
    ///
    /// Returns `true` after seeding `active_tweens` and handling the buffer by DIRECTION
    /// (a monotonic snapped-zoom crossing is entirely one or the other):
    /// - **Break-apart** (membership FALLS — members gain individual slots): upload the
    ///   new de-clustered buffer FIRST so the members have slots + `slot_map` entries,
    ///   then seed tweens `old centroid → real position`. The same-frame first tick
    ///   collapses them back to the old centroid (t = 0); later frames animate outward.
    /// - **Merge** (membership RISES or holds — members lose individual slots): DEFER the
    ///   clustered rebuild (keep the current de-clustered buffer + `slot_map` + origin so
    ///   members keep their slots), seed tweens `real position → new centroid`; the
    ///   deferred rebuild lands at settle and materialises the reps.
    ///
    /// Interruption (plan §D): a tween already live for an id restarts from its CURRENT
    /// interpolated position (`eased_z0`), and `insert` overwrites — never accumulates.
    #[cfg(feature = "marker-render")]
    pub(super) fn try_seed_transition(
        &mut self,
        output: &crate::marker_render::MarkerBuildOutput,
        new_origin: (f64, f64),
        new_snapped: u32,
        new_clustered: bool,
        now: Instant,
    ) -> bool {
        // Both groupings are required to diff. `groupings` is `Some` here (enabled), and
        // `prev_grouping` is `None` only on the very first rebuild (nothing to animate
        // from) or right after a structural resync.
        let Some(new_grouping) = output.groupings.as_ref() else {
            return false;
        };
        let Some(prev_grouping) = self.prev_grouping.as_ref() else {
            return false;
        };

        // Cheap topology short-circuit (perf MAJOR). If no cluster's member SET changed
        // between frames — the common depot case: hundreds of stable clusters, a few
        // Phase-B movers that stay within their cluster — the diff is provably empty. Skip
        // the O(G²) `diff_transitions` + the involved-position projection entirely and let
        // the caller do the ordinary rebuild (this is also the AC-25 camera-only crossing
        // and the AC-16 within-cluster move). O(clusters), never O(N markers).
        let topeq_t = self.marker_trace_enabled.then(Instant::now);
        let topeq = groupings_topologically_equal(prev_grouping, new_grouping);
        if let Some(t) = topeq_t {
            self.marker_trace.topeq_ms = dur_ms(t.elapsed());
        }
        if topeq {
            return false;
        }

        let involved_t = self.marker_trace_enabled.then(Instant::now);
        let current_pos = involved_positions(self.state.markers(), prev_grouping, new_grouping);
        if let Some(t) = involved_t {
            self.marker_trace.involved_ms = dur_ms(t.elapsed());
        }
        let diff_t = self.marker_trace_enabled.then(Instant::now);
        let transitions = diff_transitions(prev_grouping, new_grouping, &current_pos);
        if let Some(t) = diff_t {
            self.marker_trace.diff_ms = dur_ms(t.elapsed());
        }
        if transitions.is_empty() {
            // No membership change (camera-only crossing / within-cluster move) → let the
            // caller do the ordinary instant rebuild. Worker state untouched.
            return false;
        }

        // Direction of the crossing. `is_break_apart` is a single GLOBAL binary flag that
        // decides which buffer the animation runs against:
        //   - break-apart (rebuild the NEW buffer NOW): members gain individual slots and
        //     newly-SPLIT reps gain their own slots, so both are addressable to tween.
        //   - merge (DEFER the rebuild, keep the current buffer): merging members keep their
        //     slots and MERGING reps keep theirs until the settle rebuild materialises the
        //     combined rep.
        // Total clustered membership is the primary signal — FALLING = a member break-apart,
        // RISING = a member merge. A pure REP split / merge keeps every member clustered, so
        // membership is FLAT; the group COUNT then decides (more groups → a cluster SPLIT →
        // break-apart branch; fewer groups → a cluster MERGE → merge branch). A monotonic
        // snapped-zoom crossing keeps these consistent; a mixed cross-layer frame degrades
        // gracefully (losing-direction tweens fail the seedable check below and are dropped;
        // the settle rebuild fixes those layers). No corruption, at worst a missed
        // sub-animation on the rarer direction.
        let prev_members = membership_count(prev_grouping);
        let new_members = membership_count(new_grouping);
        let is_break_apart = if new_members != prev_members {
            new_members < prev_members
        } else {
            group_count(new_grouping) > group_count(prev_grouping)
        };
        // (immutable borrows of `self.prev_grouping` / `output.groupings` end here —
        // `transitions` and the counts are owned.)

        // SEEDABLE subset (CRITICAL). A tween can only be driven if its target will own an
        // INDIVIDUAL slot in the buffer displayed during the animation. A MEMBER resolves
        // through `slot_map`, a REP through `rep_slot_map`. A target with no slot would be a
        // stale write and, if it emptied the tween set the same frame, a spurious settle +
        // snap — so it is excluded here (a pure cross-cluster migrant, in a Rep in BOTH
        // frames, is addressable in NEITHER map → correctly dropped). Addressability by
        // direction:
        //   - break-apart: the NEW buffer is uploaded now → address via `output.slots`
        //     (member `Marker(id)` / rep `Rep(min_id)`).
        //   - merge: the CURRENT buffer is kept → address via the live `slot_map` /
        //     `rep_slot_map`.
        let seedable: Vec<&MarkerTransition> = if is_break_apart {
            // Both sets are filled from `output.slots` (one insert per slot), so size to
            // it up front to avoid rehash growth on the O(N) fill.
            let mut new_marker_ids: HashSet<MarkerId> = HashSet::with_capacity(output.slots.len());
            let mut new_rep_ids: HashSet<MarkerId> = HashSet::with_capacity(output.slots.len());
            for owner in &output.slots {
                match owner {
                    crate::marker_render::SlotOwner::Marker(id) => {
                        new_marker_ids.insert(*id);
                    }
                    crate::marker_render::SlotOwner::Rep(min_id) => {
                        new_rep_ids.insert(*min_id);
                    }
                }
            }
            transitions
                .iter()
                .filter(|t| {
                    if t.is_rep {
                        new_rep_ids.contains(&t.id)
                    } else {
                        new_marker_ids.contains(&t.id)
                    }
                })
                .collect()
        } else {
            transitions
                .iter()
                .filter(|t| {
                    if t.is_rep {
                        self.rep_slot_map.contains_key(&t.id)
                    } else {
                        self.slot_map.contains_key(&t.id)
                    }
                })
                .collect()
        };
        if seedable.is_empty() {
            // Nothing individually animatable this frame (e.g. a purely-migration frame:
            // every changed marker is clustered in both frames). Do NOT commit to a
            // transition — leave all worker state untouched and return false so the caller
            // runs the ordinary instant rebuild (rep counts change with NO individual snap
            // and NO extra settle frame), recording `prev_grouping = new` consistently.
            return false;
        }

        let duration = Duration::from_millis(u64::from(self.cluster_anim_config.duration_ms));
        let easing = self.cluster_anim_config.easing;

        // Interruption support (break-apart only). The break-apart rebuild below REASSIGNS
        // slots, invalidating the slot-keyed tweens still in flight. Capture their current
        // on-screen position keyed by the STABLE identity (member id / rep min_id) via the
        // CURRENT maps BEFORE the rebuild, so a re-seeded target restarts from where it
        // visually is. Only built when actually interrupting a break-apart (rare — never
        // per-tick); the merge branch keeps the buffer, so it reads the prior tween by slot
        // directly below and needs no reverse map.
        let prior_interp: HashMap<(bool, MarkerId), (f64, f64)> =
            if is_break_apart && !self.active_tweens.is_empty() {
                let mut rev: HashMap<u32, (bool, MarkerId)> =
                    HashMap::with_capacity(self.slot_map.len() + self.rep_slot_map.len());
                for (&id, &slot) in &self.slot_map {
                    rev.insert(slot, (false, id));
                }
                for (&min_id, &slot) in &self.rep_slot_map {
                    rev.insert(slot, (true, min_id));
                }
                self.active_tweens
                    .iter()
                    .filter_map(|(&slot, tw)| rev.get(&slot).map(|&owner| (owner, eased_z0(tw, now))))
                    .collect()
            } else {
                HashMap::new()
            };

        if is_break_apart {
            // BREAK-APART / cluster SPLIT: rebuild + upload the new buffer FIRST so the
            // leaving members AND the newly-split reps gain slots (a member's tween `to` is
            // its real position, a split rep's `to` is its new centroid — this buffer places
            // both there, so the settle rebuild is a no-op re-affirm). `output` is a shared
            // `&MarkerBuildOutput`, so the grouping is cloned (can't move out of a borrow).
            self.commit_full_rebuild(
                &output.instances,
                &output.slots,
                output.groupings.clone(),
                output.hit_model.clone(),
                new_origin,
                new_snapped,
                new_clustered,
            );
            // The rebuild re-sorted the buffer → every prior slot key is now stale. Drop the
            // in-flight tweens; re-seeded targets restart from `prior_interp` (their on-
            // screen position), and any non-re-seeded stale tween would otherwise write a
            // wrong slot. Fresh (non-interrupted) break-aparts have an empty map here.
            self.active_tweens.clear();
        } else {
            // MERGE / cluster MERGE: DEFER the rebuild — keep the current buffer, its slot
            // maps, and its origin so merging members keep their slots and merging reps keep
            // theirs, and the tween writes stay consistent with the already-uploaded
            // instances. Record the new grouping as `prev` (so the settle rebuild diffs
            // clustered-vs-clustered → empty → no re-animation) and anchor the crossing so
            // the deferred settle recognises it as resolved. The settle rebuild (armed by
            // `advance_animations` when the last tween completes) materialises the reps.
            self.last_cluster_zoom = Some(new_snapped);
            // `buffer_is_clustered` is set to the eventual (post-settle) clustered state
            // AHEAD of the deferred upload — the buffer on the GPU is still the current one
            // until settle. Safe: the ONLY reader before settle is the re-entrant crossing
            // gate in `prepare_marker_instances`, and treating the buffer as "will be
            // clustered" is exactly what that gate wants.
            self.buffer_is_clustered = new_clustered;
            self.prev_grouping = output.groupings.clone();
        }

        // Seed the SEEDABLE tweens (members AND reps). Resolve each target's slot in the
        // NOW-CURRENT buffer (break-apart: post-commit maps of the new buffer; merge: the
        // retained maps). `insert` is keyed by slot and overwrites any prior tween at that
        // slot (cancel-and-retarget, never accumulate). Interruption `from`: break-apart
        // reads `prior_interp` by identity (slots were reassigned); merge reads the still-
        // present prior tween at the same (unchanged) slot directly.
        for transition in &seedable {
            let slot = if transition.is_rep {
                self.rep_slot_map.get(&transition.id).copied()
            } else {
                self.slot_map.get(&transition.id).copied()
            };
            // Seedability was proven above, so the slot resolves; guard defensively.
            let Some(slot) = slot else { continue };
            let from_z0 = if is_break_apart {
                prior_interp
                    .get(&(transition.is_rep, transition.id))
                    .copied()
                    .unwrap_or(transition.from_z0)
            } else {
                match self.active_tweens.get(&slot) {
                    Some(prior) => eased_z0(prior, now),
                    None => transition.from_z0,
                }
            };
            self.active_tweens.insert(
                slot,
                MoveTween {
                    from_z0,
                    to_z0: transition.to_z0,
                    start: now,
                    duration,
                    easing,
                },
            );
        }
        self.transition_active = true;
        // Raise the published transition flag so `hit_test_at` declines during the
        // tween: the GPU now animates interpolated positions the published model does
        // not track (break-apart committed the final model at the rebuild above; merge
        // deferred it entirely). The settle+1 `commit_full_rebuild` republishes it
        // `false` once the buffer is static and matches the model again.
        self.publish_hit_state();
        // Sustain the redraw pump; `advance_animations` runs the first tick this frame.
        self.mark_needs_render();
        true
    }

    /// Advance every in-flight cluster tween to `now`, writing their eased positions to
    /// the GPU in ONE coalesced buffer write (Phase C, T-5). MUST run STRICTLY AFTER
    /// `prepare_marker_instances` in `render_frame` (perf CRIT): the tween write must be
    /// the LAST write before `gpu.render`, so if a full rebuild landed the same frame the
    /// tween masks any snap (0 visible bad frames). Cost is O(active tweens), never
    /// O(markers) — it iterates only `active_tweens` and drops completed ones via
    /// `retain` — and issues exactly ONE `queue.write_buffer` per frame regardless of K
    /// (via `write_marker_slot_positions` over a retained scratch batch; no per-frame
    /// allocation). This is the fix for the K≈N break-apart write storm (K individual
    /// 8-byte writes → 1 range write). Progress is absolute (`eased_z0`), robust to
    /// dropped frames. Skips the GPU write when the surface is gone but still advances
    /// tween time. Tweens are keyed by their resolved slot, so the tick never re-resolves
    /// a slot — the seed guarantees the buffer holds that slot for the whole transition.
    ///
    /// Also advances the SEPARATE feed position tweens (`feed_tweens`, id-keyed) in the
    /// same coalesced write, with CLUSTER PRECEDENCE: a marker absorbed into a cluster is
    /// governed by the cluster tweens above, so a feed tween never writes a slot a cluster
    /// tween already wrote this frame, nor an id absent from `slot_map` (not individually
    /// rendered). Feed tweens NEVER touch `transition_active` (the feed is perpetual, not
    /// an episodic transition that freezes rebuilds). The redraw pump quiesces only when
    /// BOTH maps are empty (the top guard early-returns and stops re-arming) — a leaked
    /// feed tween would otherwise pump 60fps forever, so remove/clear drop them.
    #[cfg(feature = "marker-render")]
    pub(crate) fn advance_animations(&mut self, now: Instant) {
        if self.active_tweens.is_empty() && self.feed_tweens.is_empty() {
            return;
        }
        let origin = self.marker_origin_z0;
        let cluster_was_active = !self.active_tweens.is_empty();
        // Collect this tick's eased positions into the reused scratch, dropping completed
        // tweens. The slot is the map KEY (resolved once at seed time), so there is no
        // per-tick slot lookup — the buffer is stable for the duration of a transition, so
        // a stored slot never goes stale mid-flight. ONE coalesced GPU write follows —
        // never K individual `write_buffer` calls.
        self.anim_write_scratch.clear();
        {
            let scratch = &mut self.anim_write_scratch;
            self.active_tweens.retain(|&slot, tween| {
                let pos = eased_z0(tween, now);
                scratch.push((slot, [(pos.0 - origin.0) as f32, (pos.1 - origin.1) as f32]));
                now.saturating_duration_since(tween.start) < tween.duration
            });
        }

        // Feed tweens (id-keyed) — re-resolve the slot each frame (so rebuild/rebase are
        // transparent), skipping any slot a cluster tween already wrote this frame and any
        // id not individually rendered (absent from slot_map → absorbed into a cluster).
        if !self.feed_tweens.is_empty() {
            // Reuse the scratch set (no per-frame allocation): the cluster-written slots
            // to skip for cluster precedence.
            self.cluster_slot_scratch.clear();
            self.cluster_slot_scratch
                .extend(self.anim_write_scratch.iter().map(|&(slot, _)| slot));
            let cluster_slots = &self.cluster_slot_scratch;
            let slot_map = &self.slot_map;
            let scratch = &mut self.anim_write_scratch;
            self.feed_tweens.retain(|id, tween| {
                if let Some(&slot) = slot_map.get(id)
                    && !cluster_slots.contains(&slot)
                {
                    let pos = eased_z0(tween, now);
                    scratch.push((slot, [(pos.0 - origin.0) as f32, (pos.1 - origin.1) as f32]));
                }
                // A completed feed tween is dropped; no rebuild needed (see the settle
                // note below), so its completion is not tracked separately.
                now.saturating_duration_since(tween.start) < tween.duration
            });
        }

        // Skip the GPU write when the surface is absent (mirrors prepare's upload guard)
        // but still advance/complete tween time above. One coalesced write for the batch.
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.write_marker_slot_positions(&self.anim_write_scratch);
        }

        // Cluster transition gate — feed tweens NEVER touch `transition_active`.
        self.transition_active = !self.active_tweens.is_empty();
        // Settle ONLY on cluster completion (the member⇄rep structural swap needs the
        // canonical rebuild next frame, now with `transition_active == false`). A
        // completed FEED tween needs NO rebuild: this frame already wrote `eased_z0` at
        // t=1 (== to_z0 == target) into the slot, and the store was set to that target at
        // update time — a rebuild would reproduce byte-identical output.
        let cluster_completed = cluster_was_active && self.active_tweens.is_empty();
        if cluster_completed {
            self.mark_markers_dirty();
        }
        // Sustain the redraw pump. Quiescence depends on the top early-return + this
        // unconditional re-arm (NOT the dirty flag): once BOTH maps are empty this frame
        // arms one trailing frame that renders the final slot write, then that frame hits
        // the top early-return and stops re-arming — one trailing frame, no rebuild.
        self.mark_needs_render();
    }
}
