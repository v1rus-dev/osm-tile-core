//! Pure cluster-transition primitives (Phase C foundation): the single shared
//! centroid helper plus the per-layer grouping-snapshot types the animation
//! transition-diff will consume.
//!
//! [`clustering`](crate::clustering) stays frozen — this module only *reads* the
//! grouping the engine already computes and re-expresses a cluster's representative
//! position. Keeping the centroid math here (rather than inline in the engine's
//! `push_clustered_layer`) means the settle-rep centroid and the animation's
//! `to`-centroid are computed by the SAME function and can never diverge.

use crate::MarkerId;
use std::collections::HashMap;

/// Compute a cluster representative's centroid and representative latitude from its
/// members.
///
/// Returns `(centroid_z0, rep_lat)` where:
/// - `centroid_z0` is the componentwise mean of the members' zoom-0 world-pixel
///   positions (`project_to_world_pixels(point, 0)`), and
/// - `rep_lat` is the mean of the members' latitudes, **averaged independently** from
///   the world-Y mean.
///
/// The latitude is a separate input on purpose: Web-Mercator world-Y is a nonlinear,
/// inversely-monotonic function of latitude, so reusing the `centroid_z0.1` mean as a
/// latitude would invert north/south in the stacking key. This mirrors the exact
/// inline math the engine's `push_clustered_layer` used before this helper existed.
///
/// `members` is any iterator of `(world_z0, lat)` pairs — an `IntoIterator` rather than
/// a slice so callers stream a group's members straight from their own maps without
/// collecting an intermediate `Vec` per rep per rebuild. It must yield at least one
/// item (division by the count is otherwise undefined); callers pass a group's members
/// (a real cluster rep has `>= 2`). The mean is sum-then-divide in a single pass, so the
/// result is byte-identical to the prior slice form.
pub fn cluster_centroid<I>(members: I) -> ((f64, f64), f64)
where
    I: IntoIterator<Item = ((f64, f64), f64)>,
{
    let (mut sum_x, mut sum_y, mut sum_lat, mut n) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ((x, y), lat) in members {
        sum_x += x;
        sum_y += y;
        sum_lat += lat;
        n += 1.0;
    }
    ((sum_x / n, sum_y / n), sum_lat / n)
}

/// Order-independent topology fingerprint of a cluster's member set.
///
/// Combines a per-id integer mix (splitmix64 finalizer) with `wrapping_add`, which is
/// **commutative**, so the SAME member set hashes identically no matter what order the
/// engine happens to emit `member_ids` in frame-to-frame. Order-independence is required
/// because the transition-diff matches groups by member-set overlap, not by member order
/// — a re-emit in a different order is the SAME topology and must produce the same
/// fingerprint. Ids are unique within a group, so no self-cancellation. The member count
/// seeds the accumulator to further separate different-cardinality sets.
///
/// Used by [`groupings_topologically_equal`] to short-circuit the transition-diff when
/// no cluster's membership changed between frames (the common depot case: many stable
/// clusters, a few movers). A hash collision would at worst skip an animation for one
/// frame (a visual snap that self-heals on the next rebuild), never corrupt state — an
/// accepted, astronomically-unlikely degradation, not a soundness risk.
pub fn topology_fingerprint(member_ids: &[MarkerId]) -> u64 {
    let mut acc: u64 = member_ids.len() as u64;
    for &id in member_ids {
        // splitmix64 finalizer — a cheap, well-distributed 64-bit integer mix.
        let mut z = id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        acc = acc.wrapping_add(z);
    }
    acc
}

/// Flatten a per-layer grouping into its `(layer_idx, topology_fingerprint)` pairs — one
/// per multi-member group. This is the shared projection both the topology-equality key
/// (sorted into a `Vec`) and the engine's involved-position filter (collected into a
/// `HashSet`) build on, so the two stay identical by construction.
pub fn layer_fingerprints(groupings: &[LayerGrouping]) -> impl Iterator<Item = (usize, u64)> + '_ {
    groupings.iter().flat_map(|l| {
        l.groups
            .iter()
            .map(move |g| (l.layer_idx, g.topology_fingerprint))
    })
}

/// Whether two per-layer groupings have the SAME cluster topology — identical multisets
/// of `(layer_idx, topology_fingerprint)`.
///
/// When `true`, no marker crossed the clustered⇄visible boundary or migrated between
/// clusters, so [`diff_transitions`] is provably empty. The engine uses this to skip the
/// O(G²) diff + the involved-position projection on every rebuild where topology is
/// unchanged (within-cluster Phase-B moves, camera-only crossings) — the check itself is
/// O(G log G) over the cluster count, never O(N) markers.
pub fn groupings_topologically_equal(prev: &[LayerGrouping], next: &[LayerGrouping]) -> bool {
    fn key(groupings: &[LayerGrouping]) -> Vec<(usize, u64)> {
        let mut v: Vec<(usize, u64)> = layer_fingerprints(groupings).collect();
        v.sort_unstable();
        v
    }
    // Cheap cardinality gate before the sort/compare.
    let prev_groups: usize = prev.iter().map(|l| l.groups.len()).sum();
    let next_groups: usize = next.iter().map(|l| l.groups.len()).sum();
    prev_groups == next_groups && key(prev) == key(next)
}

/// Snapshot of ONE multi-member cluster group at rebuild time — the minimal identity
/// the transition-diff needs to match a group across frames and drive its tween.
///
/// Only groups with `count >= 2` are ever snapshotted (singletons are recovered from
/// the prev/next groups they join or leave), so the snapshot cost is O(clusters), not
/// O(markers).
#[derive(Debug, Clone, PartialEq)]
pub struct GroupSnapshot {
    /// The real store ids collapsed into this representative.
    pub member_ids: Vec<MarkerId>,
    /// Representative centroid in zoom-0 world pixels (see [`cluster_centroid`]).
    pub centroid_z0: (f64, f64),
    /// Order-independent hash of `member_ids` (see [`topology_fingerprint`]) — lets the
    /// engine detect an unchanged cluster topology cheaply and skip the full diff.
    pub topology_fingerprint: u64,
}

/// The multi-member grouping of a single marker layer, tagged by the layer's index
/// in the built marker-layer set. Clustering is per-layer (each has its own style /
/// radius), so the transition-diff matches groups within one `layer_idx` and never
/// across layers.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerGrouping {
    /// Index of the owning marker layer in the ascending-`z_index` marker-layer set.
    pub layer_idx: usize,
    /// The layer's `count >= 2` groups, in emission order.
    pub groups: Vec<GroupSnapshot>,
}

/// One break-apart / merge / split animation: the zoom-0 world-pixel position an
/// entity tweens `from` this frame `to` its destination. Emitted only for entities
/// that actually change state — a member crossing the clustered⇄visible boundary or
/// migrating, or a cluster **representative** that merges into / splits out of another
/// cluster. Stable entities are omitted (see [`diff_transitions`]).
///
/// `is_rep` distinguishes the two target kinds so the engine's seed resolves the slot
/// through the right map (member `slot_map` vs `rep_slot_map`):
/// - `is_rep == false` — `id` is a real store [`MarkerId`] (a singleton / non-clustered
///   marker that gains or loses its individual slot).
/// - `is_rep == true` — `id` is a cluster representative's `min` member id (the same key
///   [`crate`]'s buffer tags its `Rep` slot with); the representative itself slides
///   between two centroids as clusters merge or split.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerTransition {
    /// The animated entity's key: a real store id when `!is_rep`, or the representative's
    /// `min(member_ids)` when `is_rep`.
    pub id: MarkerId,
    /// Start position in zoom-0 world pixels.
    pub from_z0: (f64, f64),
    /// End position in zoom-0 world pixels.
    pub to_z0: (f64, f64),
    /// Whether `id` names a cluster representative (`true`) or a real store marker
    /// (`false`). See the type docs.
    pub is_rep: bool,
}

/// Squared euclidean distance between two zoom-0 world-pixel positions. Used only to
/// compare candidates, so the (monotonic) square root is skipped.
fn sq_dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    dx * dx + dy * dy
}

/// For a `next` group, find the index of the `prev` group (same layer, already sliced
/// by the caller) it descends from: the one with the **largest member-id overlap**;
/// ties are broken by **nearest centroid** (euclidean on `centroid_z0`), and a further
/// exact tie keeps the lower prev index (determinism). A `next` group with **zero**
/// overlap to every prev group is a fresh cluster → `None`.
///
/// `prev_of` is the caller's id→prev-group-index map (built once per layer). Instead of
/// scanning ALL prev groups for each next group (the former O(G_prev × group_size) per
/// next group → O(G_prev × G_next × group_size) per layer), this walks only this group's
/// members through `prev_of` and tallies overlap per candidate prev group in a small
/// scratch map — visiting only prev groups that actually share ≥1 member. Cost is
/// O(|next.member_ids|), so the whole-layer diff is O(total members) = O(N).
///
/// Byte-for-byte identical result to the old full scan: the overlap |A ∩ B| is symmetric,
/// so counting a prev group's shared members from the *next* side yields the same count as
/// the old prev-side `HashSet` filter (each id is in at most one prev group). The
/// lowest-prev-index tie-break, previously implicit in the ascending scan order, is made
/// explicit here because the tally map has no inherent iteration order.
fn best_match_prev(
    next: &GroupSnapshot,
    prev_groups: &[GroupSnapshot],
    prev_of: &HashMap<MarkerId, usize>,
) -> Option<usize> {
    // prev group index → overlap count (only groups sharing ≥1 member are inserted, so
    // the minimum tally is 1 — matching the old `overlap == 0 → continue`).
    let mut overlaps: HashMap<usize, usize> = HashMap::new();
    for id in &next.member_ids {
        if let Some(&pi) = prev_of.get(id) {
            *overlaps.entry(pi).or_insert(0) += 1;
        }
    }
    // (prev index, overlap count, squared centroid distance). Argmax overlap; ties →
    // nearest centroid; exact overlap+distance tie → lowest prev index.
    let mut best: Option<(usize, usize, f64)> = None;
    for (&pi, &overlap) in &overlaps {
        let dist = sq_dist(next.centroid_z0, prev_groups[pi].centroid_z0);
        let better = match best {
            None => true,
            Some((best_pi, best_overlap, best_dist)) => {
                overlap > best_overlap
                    || (overlap == best_overlap && dist < best_dist)
                    || (overlap == best_overlap && dist == best_dist && pi < best_pi)
            }
        };
        if better {
            best = Some((pi, overlap, dist));
        }
    }
    best.map(|(pi, _, _)| pi)
}

/// Symmetric counterpart of [`best_match_prev`]: for a `prev` group, the `next` group
/// (same layer, already sliced) it best maps INTO — largest member-id overlap, ties
/// broken by nearest centroid then lowest next index. `None` when it shares no member
/// with any next group (the whole cluster de-clustered).
///
/// Used to detect a cluster **merge** (≥2 prev groups whose best next is the SAME group).
/// `next_of` is the caller's id→next-group-index map (built once per layer), so the walk
/// is O(|prev.member_ids|) — the whole-layer pass stays O(total members) = O(N), never
/// O(G²). The overlap |A ∩ B| is symmetric, so this yields the same counts as scanning
/// from the next side.
fn best_match_next(
    prev: &GroupSnapshot,
    next_groups: &[GroupSnapshot],
    next_of: &HashMap<MarkerId, usize>,
) -> Option<usize> {
    let mut overlaps: HashMap<usize, usize> = HashMap::new();
    for id in &prev.member_ids {
        if let Some(&ni) = next_of.get(id) {
            *overlaps.entry(ni).or_insert(0) += 1;
        }
    }
    let mut best: Option<(usize, usize, f64)> = None;
    for (&ni, &overlap) in &overlaps {
        let dist = sq_dist(prev.centroid_z0, next_groups[ni].centroid_z0);
        let better = match best {
            None => true,
            Some((best_ni, best_overlap, best_dist)) => {
                overlap > best_overlap
                    || (overlap == best_overlap && dist < best_dist)
                    || (overlap == best_overlap && dist == best_dist && ni < best_ni)
            }
        };
        if better {
            best = Some((ni, overlap, dist));
        }
    }
    best.map(|(ni, _, _)| ni)
}

/// The `min(member_ids)` of a group — the key the engine tags its `Rep` buffer slot with
/// (mirrors `push_clustered_layer`), so a rep transition resolves to the right slot.
fn rep_key(group: &GroupSnapshot) -> MarkerId {
    group
        .member_ids
        .iter()
        .copied()
        .min()
        .expect("a snapshotted group has >= 2 members")
}

/// Diff two consecutive frames' per-layer cluster groupings into the set of per-marker
/// break-apart / merge / migration tweens.
///
/// `prev` / `next` are the previous and current frames' **multi-member** groupings
/// (`count >= 2` only — singletons are never snapshotted, arch n-2). `current_pos`
/// maps each involved marker to its **real** zoom-0 world-pixel position THIS frame
/// (the engine supplies it from the build projection), used as the `from` of a joining
/// marker and the `to` of a marker that becomes individually visible.
///
/// Matching is strictly **per layer** (`layer_idx`) — the same id in two different
/// layers is never treated as the same cluster. Within a layer, groups are matched by
/// [`best_match_prev`]. Per marker:
///
/// - **Break-apart child** — was in a prev multi-group, is in NO next multi-group
///   (became individually visible): `from` = prev group centroid, `to` = `current_pos`.
/// - **Merge member / joining singleton** — was in NO prev multi-group, is in a next
///   multi-group: `from` = `current_pos`, `to` = next group centroid.
/// - **Cross-cluster migration** — was in prev group A, is in next group B whose best
///   match is NOT A: `from` = A's centroid, `to` = B's centroid.
/// - **Stable** — in matched prev/next groups (next group's best match IS its prev
///   group), or visible in both frames: omitted (no tween).
///
/// A marker missing from `current_pos` when its `from`/`to` needs it (break-apart /
/// merge) is skipped — it cannot be animated without that endpoint. Output is
/// deterministic: identical input yields an identical, id-sorted `Vec`.
pub fn diff_transitions(
    prev: &[LayerGrouping],
    next: &[LayerGrouping],
    current_pos: &HashMap<MarkerId, (f64, f64)>,
) -> Vec<MarkerTransition> {
    let mut out: Vec<MarkerTransition> = Vec::new();

    // Union of layer indices present in either frame (a layer may exist in only one).
    let mut layer_indices: Vec<usize> = prev
        .iter()
        .map(|l| l.layer_idx)
        .chain(next.iter().map(|l| l.layer_idx))
        .collect();
    layer_indices.sort_unstable();
    layer_indices.dedup();

    for layer_idx in layer_indices {
        // Each layer_idx is unique per frame (engine contract) → first match is THE match.
        let empty: &[GroupSnapshot] = &[];
        let prev_groups = prev
            .iter()
            .find(|l| l.layer_idx == layer_idx)
            .map_or(empty, |l| l.groups.as_slice());
        let next_groups = next
            .iter()
            .find(|l| l.layer_idx == layer_idx)
            .map_or(empty, |l| l.groups.as_slice());
        diff_layer(prev_groups, next_groups, current_pos, &mut out);
    }

    // Total order for determinism. id is the primary key; `is_rep` separates a member and
    // a rep that happen to share an id (across layers); the position tuples are a further
    // tie-break so the rare cross-layer duplicate id is still stable.
    out.sort_by(|a, b| {
        a.id
            .cmp(&b.id)
            .then(a.is_rep.cmp(&b.is_rep))
            .then(a.from_z0.0.total_cmp(&b.from_z0.0))
            .then(a.from_z0.1.total_cmp(&b.from_z0.1))
            .then(a.to_z0.0.total_cmp(&b.to_z0.0))
            .then(a.to_z0.1.total_cmp(&b.to_z0.1))
    });
    out
}

/// Diff a single layer's prev/next multi-member groups, appending its transitions to
/// `out`. Callers pass already-sliced per-layer group lists.
fn diff_layer(
    prev_groups: &[GroupSnapshot],
    next_groups: &[GroupSnapshot],
    current_pos: &HashMap<MarkerId, (f64, f64)>,
    out: &mut Vec<MarkerTransition>,
) {
    // id → prev group index / next group index (a marker is in at most one of each).
    let mut prev_of: HashMap<MarkerId, usize> = HashMap::new();
    for (gi, g) in prev_groups.iter().enumerate() {
        for &id in &g.member_ids {
            prev_of.insert(id, gi);
        }
    }
    let mut next_of: HashMap<MarkerId, usize> = HashMap::new();
    for (gi, g) in next_groups.iter().enumerate() {
        for &id in &g.member_ids {
            next_of.insert(id, gi);
        }
    }

    // For each next group, the prev group it descends from (or None = fresh cluster).
    // The `prev_of` inverted index makes each match O(next group size) → O(N) per layer.
    let best_match: Vec<Option<usize>> = next_groups
        .iter()
        .map(|ng| best_match_prev(ng, prev_groups, &prev_of))
        .collect();

    // Break-apart children: were clustered, now in no multi-group → individually visible.
    for g in prev_groups {
        for &id in &g.member_ids {
            if next_of.contains_key(&id) {
                continue; // still clustered somewhere → handled by the next-group pass
            }
            if let Some(&pos) = current_pos.get(&id) {
                out.push(MarkerTransition {
                    id,
                    from_z0: g.centroid_z0,
                    to_z0: pos,
                    is_rep: false,
                });
            }
            // No current position → cannot animate to it; skip.
        }
    }

    // Merge members + cross-cluster migrations: walk the next multi-groups.
    for (ngi, ng) in next_groups.iter().enumerate() {
        for &id in &ng.member_ids {
            match prev_of.get(&id) {
                // Was NOT clustered before → merges in from its current real position.
                None => {
                    if let Some(&pos) = current_pos.get(&id) {
                        out.push(MarkerTransition {
                            id,
                            from_z0: pos,
                            to_z0: ng.centroid_z0,
                            is_rep: false,
                        });
                    }
                }
                Some(&prev_gi) => {
                    if best_match[ngi] == Some(prev_gi) {
                        // Same cluster preserved → stable, no tween.
                    } else {
                        // Migrated to a different cluster: old centroid → new centroid.
                        out.push(MarkerTransition {
                            id,
                            from_z0: prev_groups[prev_gi].centroid_z0,
                            to_z0: ng.centroid_z0,
                            is_rep: false,
                        });
                    }
                }
            }
        }
    }

    // Representative transitions (cluster split / merge). The member passes above never
    // move a still-clustered member; these slide the REPS themselves so a cluster that
    // splits into several or several that merge into one animate their position instead
    // of popping. Detection reuses the same O(N) inverted-index matching:
    //
    // - SPLIT (1 prev group → ≥2 next groups): a prev group is the best match of ≥2 next
    //   groups. Each such new rep emerges FROM the old prev centroid → its own new
    //   centroid. Keyed by the new group's rep key (its slot exists in the rebuilt buffer).
    // - MERGE (≥2 prev groups → 1 next group): a next group is the best-into target of ≥2
    //   prev groups. Each old rep slides FROM its own centroid → the merged next centroid.
    //   Keyed by each prev group's rep key (its slot exists in the retained buffer).
    //
    // A cluster preserved 1:1 (mutual best match, count 1 on both sides) yields nothing.

    // SPLIT: group next-group indices by the prev group they descend from (via the
    // already-computed `best_match`); a prev group split into ≥2 next groups animates.
    let mut split_children: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ngi, bm) in best_match.iter().enumerate() {
        if let Some(pgi) = bm {
            split_children.entry(*pgi).or_default().push(ngi);
        }
    }
    for (&pgi, ngis) in &split_children {
        if ngis.len() < 2 {
            continue; // 1:1 descent (preserved / partial-split survivor) → no rep move
        }
        for &ngi in ngis {
            let ng = &next_groups[ngi];
            out.push(MarkerTransition {
                id: rep_key(ng),
                from_z0: prev_groups[pgi].centroid_z0,
                to_z0: ng.centroid_z0,
                is_rep: true,
            });
        }
    }

    // MERGE: for each prev group, the next group it maps INTO; a next group that ≥2 prev
    // groups map into is a merge target, and each of those prev reps slides into it.
    let best_next: Vec<Option<usize>> = prev_groups
        .iter()
        .map(|pg| best_match_next(pg, next_groups, &next_of))
        .collect();
    let mut merge_parents: HashMap<usize, Vec<usize>> = HashMap::new();
    for (pgi, bn) in best_next.iter().enumerate() {
        if let Some(ngi) = bn {
            merge_parents.entry(*ngi).or_default().push(pgi);
        }
    }
    for (&ngi, pgis) in &merge_parents {
        if pgis.len() < 2 {
            continue; // 1:1 ascent → no rep move (a plain merge-in is a MEMBER transition)
        }
        for &pgi in pgis {
            let pg = &prev_groups[pgi];
            out.push(MarkerTransition {
                id: rep_key(pg),
                from_z0: pg.centroid_z0,
                to_z0: next_groups[ngi].centroid_z0,
                is_rep: true,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The helper reproduces the exact inline mean `push_clustered_layer` used before
    // extraction: centroid = mean of z0 world positions, rep_lat = mean of the
    // members' latitudes computed SEPARATELY.
    #[test]
    fn centroid_helper_matches_prior_rep_centroid() {
        // Fixture: three members with distinct z0 positions and latitudes.
        let members: Vec<(MarkerId, (f64, f64), f64)> = vec![
            (1, (100.0, 200.0), 53.9),
            (2, (140.0, 260.0), 54.1),
            (3, (120.0, 200.0), 40.0),
        ];

        // Old inline formula, transcribed.
        let n = members.len() as f64;
        let (mut sum_x, mut sum_y, mut sum_lat) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &(_, (x, y), lat) in &members {
            sum_x += x;
            sum_y += y;
            sum_lat += lat;
        }
        let expected_centroid = (sum_x / n, sum_y / n);
        let expected_lat = sum_lat / n;

        // New `IntoIterator` signature: stream `(world_z0, lat)` pairs (the id is not
        // part of the centroid math), matching how `push_clustered_layer` now calls it.
        let (centroid, rep_lat) = cluster_centroid(members.iter().map(|&(_, xy, lat)| (xy, lat)));
        assert_eq!(centroid, expected_centroid);
        assert_eq!(rep_lat, expected_lat);

        // And the latitude mean is NOT the world-Y mean (guards the north/south
        // inversion the separate average exists to prevent).
        assert_ne!(rep_lat, centroid.1);
    }

    // ---- transition-diff test helpers ------------------------------------------

    /// Build a `count >= 2` group snapshot from ids and a centroid.
    fn group(member_ids: &[MarkerId], centroid_z0: (f64, f64)) -> GroupSnapshot {
        GroupSnapshot {
            member_ids: member_ids.to_vec(),
            centroid_z0,
            topology_fingerprint: topology_fingerprint(member_ids),
        }
    }

    fn layer(layer_idx: usize, groups: Vec<GroupSnapshot>) -> LayerGrouping {
        LayerGrouping { layer_idx, groups }
    }

    fn pos(pairs: &[(MarkerId, (f64, f64))]) -> HashMap<MarkerId, (f64, f64)> {
        pairs.iter().copied().collect()
    }

    /// Look up the single transition for `id` (panics if absent / duplicated).
    fn one(out: &[MarkerTransition], id: MarkerId) -> &MarkerTransition {
        let mut it = out.iter().filter(|t| t.id == id);
        let t = it.next().unwrap_or_else(|| panic!("no transition for id {id}"));
        assert!(it.next().is_none(), "duplicate transition for id {id}");
        t
    }

    // Break-apart: a prev cluster fully de-clusters (no next multi-group). Every child
    // starts at the OLD centroid and ends at its real current position.
    #[test]
    fn break_apart_children_start_at_old_centroid() {
        let centroid = (100.0, 100.0);
        let prev = vec![layer(0, vec![group(&[1, 2, 3], centroid)])];
        let next: Vec<LayerGrouping> = vec![];
        let current = pos(&[(1, (80.0, 90.0)), (2, (120.0, 110.0)), (3, (100.0, 130.0))]);

        let out = diff_transitions(&prev, &next, &current);
        assert_eq!(out.len(), 3);
        for &(id, p) in &[(1u64, (80.0, 90.0)), (2, (120.0, 110.0)), (3, (100.0, 130.0))] {
            let t = one(&out, id);
            assert_eq!(t.from_z0, centroid, "id {id} from = old centroid");
            assert_eq!(t.to_z0, p, "id {id} to = current pos");
        }
    }

    // Partial split: a 5-member group becomes a 3-member sub-group (still a cluster)
    // plus 2 leaving members. ONLY the 2 leavers get transitions, from the old centroid;
    // the 3 survivors are stable (best-match preserved).
    #[test]
    fn partial_split_only_leaving_members_move() {
        let old_centroid = (100.0, 100.0);
        let prev = vec![layer(0, vec![group(&[1, 2, 3, 4, 5], old_centroid)])];
        // Surviving sub-group keeps the largest overlap → matched → stable.
        let next = vec![layer(0, vec![group(&[1, 2, 3], (95.0, 95.0))])];
        let current = pos(&[(4, (140.0, 60.0)), (5, (60.0, 140.0))]);

        let out = diff_transitions(&prev, &next, &current);
        assert_eq!(out.len(), 2, "only the 2 leaving members move");
        let t4 = one(&out, 4);
        assert_eq!(t4.from_z0, old_centroid);
        assert_eq!(t4.to_z0, (140.0, 60.0));
        let t5 = one(&out, 5);
        assert_eq!(t5.from_z0, old_centroid);
        assert_eq!(t5.to_z0, (60.0, 140.0));
    }

    // Merge: previously-visible markers collapse into a new cluster. Each ends at the
    // NEW centroid and starts at its current real position.
    #[test]
    fn merge_members_end_at_new_centroid() {
        let new_centroid = (50.0, 50.0);
        let prev: Vec<LayerGrouping> = vec![];
        let next = vec![layer(0, vec![group(&[1, 2, 3], new_centroid)])];
        let current = pos(&[(1, (10.0, 20.0)), (2, (90.0, 30.0)), (3, (50.0, 100.0))]);

        let out = diff_transitions(&prev, &next, &current);
        assert_eq!(out.len(), 3);
        for &(id, p) in &[(1u64, (10.0, 20.0)), (2, (90.0, 30.0)), (3, (50.0, 100.0))] {
            let t = one(&out, id);
            assert_eq!(t.from_z0, p, "id {id} from = current pos");
            assert_eq!(t.to_z0, new_centroid, "id {id} to = new centroid");
        }
    }

    // Joining singleton: a marker that was a lone singleton in prev (never snapshotted)
    // and joins a next cluster starts from its CURRENT real position; the surviving
    // members of the preserved cluster stay stable.
    #[test]
    fn joining_singleton_from_current_position() {
        let old_centroid = (100.0, 100.0);
        let new_centroid = (98.0, 102.0);
        let prev = vec![layer(0, vec![group(&[1, 2], old_centroid)])];
        let next = vec![layer(0, vec![group(&[1, 2, 3], new_centroid)])];
        let current = pos(&[(3, (200.0, 10.0))]);

        let out = diff_transitions(&prev, &next, &current);
        // Only the joining singleton animates; 1 & 2 are the preserved cluster.
        assert_eq!(out.len(), 1);
        let t = one(&out, 3);
        assert_eq!(t.from_z0, (200.0, 10.0), "from = current store position");
        assert_eq!(t.to_z0, new_centroid, "to = new cluster centroid");
    }

    // Cross-cluster migration: a marker leaves group A and joins group B (whose best
    // match is B, not A) in one step. from = A's centroid, to = B's new centroid.
    #[test]
    fn cross_cluster_migration_targets_new_centroid() {
        let a_centroid = (0.0, 0.0);
        let b_centroid = (500.0, 500.0);
        let prev = vec![layer(
            0,
            vec![group(&[1, 2, 3], a_centroid), group(&[4, 5, 6], b_centroid)],
        )];
        // next X keeps A's identity (overlap {1,2}); next Y is B + migrant 3.
        let y_centroid = (505.0, 495.0);
        let next = vec![layer(
            0,
            vec![
                group(&[1, 2], (2.0, -2.0)),
                group(&[3, 4, 5, 6], y_centroid),
            ],
        )];
        let current = pos(&[]);

        let out = diff_transitions(&prev, &next, &current);
        // Only marker 3 migrates; everyone else is stable.
        assert_eq!(out.len(), 1);
        let t = one(&out, 3);
        assert_eq!(t.from_z0, a_centroid, "from = old cluster A centroid");
        assert_eq!(t.to_z0, y_centroid, "to = new cluster Y centroid");
    }

    // A cluster that is preserved across frames (best-match points back to itself),
    // even with a drifted centroid, yields NO member transitions.
    #[test]
    fn stable_cluster_yields_no_transition() {
        let prev = vec![layer(0, vec![group(&[1, 2, 3], (100.0, 100.0))])];
        let next = vec![layer(0, vec![group(&[1, 2, 3], (103.0, 97.0))])];
        let out = diff_transitions(&prev, &next, &pos(&[]));
        assert!(out.is_empty(), "preserved cluster must not tween members");
    }

    // Cluster MERGE: two prev multi-member groups collapse into one next group. Each OLD
    // rep (keyed by its group's min id) slides from its own centroid to the merged
    // centroid. Members stay clustered → no member break-apart, only rep transitions.
    #[test]
    fn cluster_merge_emits_rep_transitions_for_each_old_rep() {
        let a_centroid = (0.0, 0.0);
        let b_centroid = (100.0, 0.0);
        let merged_centroid = (50.0, 0.0);
        let prev = vec![layer(
            0,
            vec![group(&[1, 2, 3], a_centroid), group(&[4, 5, 6], b_centroid)],
        )];
        let next = vec![layer(0, vec![group(&[1, 2, 3, 4, 5, 6], merged_centroid)])];

        let out = diff_transitions(&prev, &next, &pos(&[]));
        let reps: Vec<&MarkerTransition> = out.iter().filter(|t| t.is_rep).collect();
        assert_eq!(reps.len(), 2, "one rep transition per merging old group");
        // Rep A keyed by min id 1; rep B keyed by min id 4.
        let ra = reps.iter().find(|t| t.id == 1).expect("rep for group A (min id 1)");
        assert_eq!(ra.from_z0, a_centroid);
        assert_eq!(ra.to_z0, merged_centroid);
        let rb = reps.iter().find(|t| t.id == 4).expect("rep for group B (min id 4)");
        assert_eq!(rb.from_z0, b_centroid);
        assert_eq!(rb.to_z0, merged_centroid);
    }

    // Cluster SPLIT: one prev multi-member group fans out into two next groups. Each NEW
    // rep (keyed by its next group's min id) emerges from the old centroid to its own new
    // centroid. Members stay clustered → only rep transitions.
    #[test]
    fn cluster_split_emits_rep_transitions_for_each_new_rep() {
        let old_centroid = (50.0, 0.0);
        let a_centroid = (0.0, 0.0);
        let b_centroid = (100.0, 0.0);
        let prev = vec![layer(0, vec![group(&[1, 2, 3, 4, 5, 6], old_centroid)])];
        let next = vec![layer(
            0,
            vec![group(&[1, 2, 3], a_centroid), group(&[4, 5, 6], b_centroid)],
        )];

        let out = diff_transitions(&prev, &next, &pos(&[]));
        let reps: Vec<&MarkerTransition> = out.iter().filter(|t| t.is_rep).collect();
        assert_eq!(reps.len(), 2, "one rep transition per new split group");
        let ra = reps.iter().find(|t| t.id == 1).expect("new rep A (min id 1)");
        assert_eq!(ra.from_z0, old_centroid, "new rep emerges from the old centroid");
        assert_eq!(ra.to_z0, a_centroid);
        let rb = reps.iter().find(|t| t.id == 4).expect("new rep B (min id 4)");
        assert_eq!(rb.from_z0, old_centroid);
        assert_eq!(rb.to_z0, b_centroid);
    }

    // A partial split with a SINGLE surviving sub-group (5 → sub-group of 3 + 2 leavers)
    // is NOT a rep split: only one next group descends from the prev, so the rep is
    // preserved (no rep transition) and the 2 leavers get MEMBER transitions.
    #[test]
    fn partial_split_single_survivor_emits_no_rep_transition() {
        let old_centroid = (100.0, 100.0);
        let prev = vec![layer(0, vec![group(&[1, 2, 3, 4, 5], old_centroid)])];
        let next = vec![layer(0, vec![group(&[1, 2, 3], (95.0, 95.0))])];
        let current = pos(&[(4, (140.0, 60.0)), (5, (60.0, 140.0))]);

        let out = diff_transitions(&prev, &next, &current);
        assert!(out.iter().all(|t| !t.is_rep), "one survivor → no rep move");
        assert_eq!(out.len(), 2, "only the 2 leaving members move");
    }

    // Determinism: shuffling layer order, group order, and member order yields an
    // identical id-sorted output.
    #[test]
    fn transition_diff_is_deterministic() {
        // A mixed scenario: a break-apart (layer 0) and a merge (layer 1).
        let prev = vec![
            layer(0, vec![group(&[1, 2, 3], (100.0, 100.0))]),
            layer(1, vec![group(&[10, 11], (0.0, 0.0))]),
        ];
        let next = vec![
            layer(1, vec![group(&[10, 11, 12], (5.0, 5.0))]),
            // layer 0 fully de-clusters → not present in next
        ];
        let current = pos(&[
            (1, (80.0, 90.0)),
            (2, (120.0, 110.0)),
            (3, (100.0, 130.0)),
            (12, (200.0, 200.0)),
        ]);
        let baseline = diff_transitions(&prev, &next, &current);

        // Shuffled: reverse layer order, group member order.
        let prev_shuf = vec![
            layer(1, vec![group(&[11, 10], (0.0, 0.0))]),
            layer(0, vec![group(&[3, 1, 2], (100.0, 100.0))]),
        ];
        let next_shuf = vec![layer(1, vec![group(&[12, 11, 10], (5.0, 5.0))])];
        let shuffled = diff_transitions(&prev_shuf, &next_shuf, &current);

        assert_eq!(baseline, shuffled, "output must be order-independent");
        // And genuinely sorted by id.
        let ids: Vec<MarkerId> = baseline.iter().map(|t| t.id).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(ids, sorted);
    }

    // The topology fingerprint is order-independent: the same member SET hashes
    // identically regardless of emission order, and different sets differ.
    #[test]
    fn topology_fingerprint_is_order_independent() {
        assert_eq!(
            topology_fingerprint(&[1, 2, 3]),
            topology_fingerprint(&[3, 1, 2]),
            "same set, different order → same fingerprint"
        );
        assert_ne!(
            topology_fingerprint(&[1, 2, 3]),
            topology_fingerprint(&[1, 2, 4]),
            "different member set → different fingerprint"
        );
        assert_ne!(
            topology_fingerprint(&[1, 2, 3]),
            topology_fingerprint(&[1, 2]),
            "different cardinality → different fingerprint"
        );
    }

    // Topology equality ignores centroid drift (fingerprint is member-set only) but sees
    // a membership change or a group moving to a different layer.
    #[test]
    fn groupings_topologically_equal_detects_membership_change() {
        let a = vec![layer(0, vec![group(&[1, 2, 3], (100.0, 100.0))])];
        // Same members, drifted centroid, shuffled member order → still equal.
        let b = vec![layer(0, vec![group(&[3, 2, 1], (140.0, 60.0))])];
        assert!(groupings_topologically_equal(&a, &b));

        // A member joins → not equal.
        let c = vec![layer(0, vec![group(&[1, 2, 3, 4], (100.0, 100.0))])];
        assert!(!groupings_topologically_equal(&a, &c));

        // Same members on a different layer → not equal (per-layer identity).
        let d = vec![layer(1, vec![group(&[1, 2, 3], (100.0, 100.0))])];
        assert!(!groupings_topologically_equal(&a, &d));

        // Empty vs empty → equal (no clusters either frame).
        assert!(groupings_topologically_equal(&[], &[]));
    }

    // ---- O(N)-vs-O(G²) equivalence guard (many groups) --------------------------

    /// Reference O(G²) matcher — a verbatim transcription of the pre-optimization
    /// `best_match_prev` (full scan over every prev group, prev-side `HashSet` overlap,
    /// implicit lowest-index tie-break via ascending scan order). Kept ONLY in the test
    /// module as the ground truth the O(N) production matcher must reproduce byte-for-byte.
    fn best_match_prev_ref(next: &GroupSnapshot, prev_groups: &[GroupSnapshot]) -> Option<usize> {
        use std::collections::HashSet;
        let next_set: HashSet<MarkerId> = next.member_ids.iter().copied().collect();
        let mut best: Option<(usize, usize, f64)> = None;
        for (pi, pg) in prev_groups.iter().enumerate() {
            let overlap = pg.member_ids.iter().filter(|id| next_set.contains(id)).count();
            if overlap == 0 {
                continue;
            }
            let dist = sq_dist(next.centroid_z0, pg.centroid_z0);
            match best {
                None => best = Some((pi, overlap, dist)),
                Some((_, best_overlap, best_dist)) => {
                    if overlap > best_overlap || (overlap == best_overlap && dist < best_dist) {
                        best = Some((pi, overlap, dist));
                    }
                }
            }
        }
        best.map(|(pi, _, _)| pi)
    }

    /// Symmetric O(G²) reference for [`best_match_next`] — full scan over every next group,
    /// same overlap / nearest-centroid / lowest-index tie-break. Ground truth for the rep
    /// merge detection in the O(N) production path.
    fn best_match_next_ref(prev: &GroupSnapshot, next_groups: &[GroupSnapshot]) -> Option<usize> {
        use std::collections::HashSet;
        let prev_set: HashSet<MarkerId> = prev.member_ids.iter().copied().collect();
        let mut best: Option<(usize, usize, f64)> = None;
        for (ni, ng) in next_groups.iter().enumerate() {
            let overlap = ng.member_ids.iter().filter(|id| prev_set.contains(id)).count();
            if overlap == 0 {
                continue;
            }
            let dist = sq_dist(prev.centroid_z0, ng.centroid_z0);
            match best {
                None => best = Some((ni, overlap, dist)),
                Some((_, best_overlap, best_dist)) => {
                    if overlap > best_overlap || (overlap == best_overlap && dist < best_dist) {
                        best = Some((ni, overlap, dist));
                    }
                }
            }
        }
        best.map(|(ni, _, _)| ni)
    }

    /// Reference diff built on [`best_match_prev_ref`] / [`best_match_next_ref`] — mirrors
    /// `diff_transitions` / `diff_layer` structurally (members + rep split/merge) but with
    /// the old quadratic matchers, so a mismatch pins a semantic drift in the O(N) rewrite
    /// rather than in the surrounding logic.
    fn diff_transitions_ref(
        prev: &[LayerGrouping],
        next: &[LayerGrouping],
        current_pos: &HashMap<MarkerId, (f64, f64)>,
    ) -> Vec<MarkerTransition> {
        let mut out: Vec<MarkerTransition> = Vec::new();
        let mut layer_indices: Vec<usize> = prev
            .iter()
            .map(|l| l.layer_idx)
            .chain(next.iter().map(|l| l.layer_idx))
            .collect();
        layer_indices.sort_unstable();
        layer_indices.dedup();

        for layer_idx in layer_indices {
            let empty: &[GroupSnapshot] = &[];
            let prev_groups = prev
                .iter()
                .find(|l| l.layer_idx == layer_idx)
                .map_or(empty, |l| l.groups.as_slice());
            let next_groups = next
                .iter()
                .find(|l| l.layer_idx == layer_idx)
                .map_or(empty, |l| l.groups.as_slice());

            let mut prev_of: HashMap<MarkerId, usize> = HashMap::new();
            for (gi, g) in prev_groups.iter().enumerate() {
                for &id in &g.member_ids {
                    prev_of.insert(id, gi);
                }
            }
            let mut next_of: HashMap<MarkerId, usize> = HashMap::new();
            for (gi, g) in next_groups.iter().enumerate() {
                for &id in &g.member_ids {
                    next_of.insert(id, gi);
                }
            }
            let best_match: Vec<Option<usize>> = next_groups
                .iter()
                .map(|ng| best_match_prev_ref(ng, prev_groups))
                .collect();

            for g in prev_groups {
                for &id in &g.member_ids {
                    if next_of.contains_key(&id) {
                        continue;
                    }
                    if let Some(&pos) = current_pos.get(&id) {
                        out.push(MarkerTransition {
                            id,
                            from_z0: g.centroid_z0,
                            to_z0: pos,
                            is_rep: false,
                        });
                    }
                }
            }
            for (ngi, ng) in next_groups.iter().enumerate() {
                for &id in &ng.member_ids {
                    match prev_of.get(&id) {
                        None => {
                            if let Some(&pos) = current_pos.get(&id) {
                                out.push(MarkerTransition {
                                    id,
                                    from_z0: pos,
                                    to_z0: ng.centroid_z0,
                                    is_rep: false,
                                });
                            }
                        }
                        Some(&prev_gi) => {
                            if best_match[ngi] != Some(prev_gi) {
                                out.push(MarkerTransition {
                                    id,
                                    from_z0: prev_groups[prev_gi].centroid_z0,
                                    to_z0: ng.centroid_z0,
                                    is_rep: false,
                                });
                            }
                        }
                    }
                }
            }

            // Rep split (≥2 next descend from one prev) — mirrors `diff_layer`.
            let mut split_children: HashMap<usize, Vec<usize>> = HashMap::new();
            for (ngi, bm) in best_match.iter().enumerate() {
                if let Some(pgi) = bm {
                    split_children.entry(*pgi).or_default().push(ngi);
                }
            }
            for (&pgi, ngis) in &split_children {
                if ngis.len() < 2 {
                    continue;
                }
                for &ngi in ngis {
                    let ng = &next_groups[ngi];
                    out.push(MarkerTransition {
                        id: rep_key(ng),
                        from_z0: prev_groups[pgi].centroid_z0,
                        to_z0: ng.centroid_z0,
                        is_rep: true,
                    });
                }
            }

            // Rep merge (≥2 prev map into one next) — mirrors `diff_layer`.
            let best_next: Vec<Option<usize>> = prev_groups
                .iter()
                .map(|pg| best_match_next_ref(pg, next_groups))
                .collect();
            let mut merge_parents: HashMap<usize, Vec<usize>> = HashMap::new();
            for (pgi, bn) in best_next.iter().enumerate() {
                if let Some(ngi) = bn {
                    merge_parents.entry(*ngi).or_default().push(pgi);
                }
            }
            for (&ngi, pgis) in &merge_parents {
                if pgis.len() < 2 {
                    continue;
                }
                for &pgi in pgis {
                    let pg = &prev_groups[pgi];
                    out.push(MarkerTransition {
                        id: rep_key(pg),
                        from_z0: pg.centroid_z0,
                        to_z0: next_groups[ngi].centroid_z0,
                        is_rep: true,
                    });
                }
            }
        }
        out.sort_by(|a, b| {
            a.id
                .cmp(&b.id)
                .then(a.is_rep.cmp(&b.is_rep))
                .then(a.from_z0.0.total_cmp(&b.from_z0.0))
                .then(a.from_z0.1.total_cmp(&b.from_z0.1))
                .then(a.to_z0.0.total_cmp(&b.to_z0.0))
                .then(a.to_z0.1.total_cmp(&b.to_z0.1))
        });
        out
    }

    // The O(N) matcher must produce EXACTLY the reference O(G²) diff on a large,
    // many-group fixture that mixes every transition class the microbenches at G≈200
    // never stressed together: hundreds of preserved clusters (best-match points to
    // itself), simultaneous break-apart leavers, joining singletons, a fresh cluster,
    // and cross-cluster migrations with overlap ties that exercise the nearest-centroid
    // and lowest-index tie-breaks. Deterministic construction (no RNG dependency).
    #[test]
    fn on_diff_matches_reference_full_scan_at_many_groups() {
        const G: MarkerId = 1200; // desktop-realistic group count (>> the old ~200)
        const SIZE: MarkerId = 4; // ~4 members/group

        let mut prev_groups: Vec<GroupSnapshot> = Vec::new();
        let mut next_groups: Vec<GroupSnapshot> = Vec::new();
        let mut current: HashMap<MarkerId, (f64, f64)> = HashMap::new();

        for g in 0..G {
            let base = g * SIZE;
            let members: Vec<MarkerId> = (0..SIZE).map(|i| base + i).collect();
            // Spatially distinct centroids; two adjacent groups sit close so a migrant
            // between them creates a genuine nearest-centroid tie-break decision.
            let centroid = (g as f64 * 40.0, (g % 7) as f64 * 3.0);
            for (i, &id) in members.iter().enumerate() {
                current.insert(id, (centroid.0 + i as f64 * 2.0, centroid.1 + i as f64 * 1.5));
            }
            prev_groups.push(group(&members, centroid));

            // Next-frame topology, varied by g % 4 to mix transition classes:
            match g % 4 {
                // Preserved cluster (drifted centroid) → all members stable.
                0 => next_groups.push(group(&members, (centroid.0 + 1.0, centroid.1 - 1.0))),
                // Partial de-cluster: shed the last member (break-apart child), survivors matched.
                1 => {
                    let sub: Vec<MarkerId> = members[..(SIZE as usize - 1)].to_vec();
                    next_groups.push(group(&sub, (centroid.0 + 0.5, centroid.1)));
                }
                // Full break-apart: no next group at all (every member becomes visible).
                2 => {}
                // Cross-cluster migration + a joining fresh id: this group keeps its
                // majority (matched) but absorbs the first member of the PREVIOUS group
                // (a migrant) plus a brand-new id (fresh join, no prev group).
                _ => {
                    let mut m = members.clone();
                    if g > 0 {
                        m.push((g - 1) * SIZE); // migrant from the previous group
                    }
                    let fresh = G * SIZE + g; // never in any prev group
                    m.push(fresh);
                    current.insert(fresh, (centroid.0 - 3.0, centroid.1 + 4.0));
                    next_groups.push(group(&m, (centroid.0 + 2.0, centroid.1 + 2.0)));
                }
            }
        }

        // Layer 1: a dedicated cluster SPLIT and MERGE so the equivalence guard also covers
        // the rep-transition passes (the layer-0 fixture only exercises member classes).
        // Split: one prev group {10000..10005} → two next groups. Merge: two prev groups
        // → one next group. Distinct id space (>= 10_000) from layer 0.
        let split_prev = group(&[10000, 10001, 10002, 10003, 10004, 10005], (0.0, 0.0));
        let split_a = group(&[10000, 10001, 10002], (-20.0, 0.0));
        let split_b = group(&[10003, 10004, 10005], (20.0, 0.0));
        let merge_prev_a = group(&[11000, 11001, 11002], (100.0, 0.0));
        let merge_prev_b = group(&[11003, 11004, 11005], (140.0, 0.0));
        let merge_next = group(&[11000, 11001, 11002, 11003, 11004, 11005], (120.0, 0.0));
        let layer1_prev = layer(1, vec![split_prev, merge_prev_a, merge_prev_b]);
        let layer1_next = layer(1, vec![split_a, split_b, merge_next]);

        let prev = vec![layer(0, prev_groups), layer1_prev];
        let next = vec![layer(0, next_groups), layer1_next];

        let got = diff_transitions(&prev, &next, &current);
        let expected = diff_transitions_ref(&prev, &next, &current);
        assert_eq!(
            got, expected,
            "O(N) diff must be byte-for-byte identical to the O(G²) reference at {G} groups"
        );
        // The rep passes fired: at least the 2 split + 2 merge reps are is_rep transitions.
        assert!(
            got.iter().filter(|t| t.is_rep).count() >= 4,
            "the split/merge fixture must emit rep transitions"
        );
        // Sanity: the fixture actually produced a non-trivial number of transitions.
        assert!(!got.is_empty(), "fixture must exercise real transitions");
    }

    // Per-layer isolation: the SAME ids clustered in prev layer 0 and next layer 1 must
    // NOT match across layers (which would read as "stable"). They resolve as a
    // break-apart in layer 0 and a merge in layer 1 — two transitions per id.
    #[test]
    fn diff_is_per_layer() {
        let prev = vec![layer(0, vec![group(&[1, 2, 3], (100.0, 100.0))])];
        let next = vec![layer(1, vec![group(&[1, 2, 3], (50.0, 50.0))])];
        let current = pos(&[(1, (10.0, 10.0)), (2, (20.0, 20.0)), (3, (30.0, 30.0))]);

        let out = diff_transitions(&prev, &next, &current);
        // If layers matched, all 3 would be stable → 0 transitions. Per-layer, each id
        // gets a break-apart (layer 0) AND a merge (layer 1) = 6 transitions.
        assert_eq!(out.len(), 6, "no cross-layer matching");
        for id in [1u64, 2, 3] {
            let count = out.iter().filter(|t| t.id == id).count();
            assert_eq!(count, 2, "id {id} appears once per layer");
        }
        // The break-apart for id 1 leaves the layer-0 centroid; the merge arrives at
        // the layer-1 centroid.
        let from_centroids: Vec<(f64, f64)> =
            out.iter().filter(|t| t.id == 1).map(|t| t.from_z0).collect();
        assert!(from_centroids.contains(&(100.0, 100.0)), "break-apart from layer-0 centroid");
        let to_centroids: Vec<(f64, f64)> =
            out.iter().filter(|t| t.id == 1).map(|t| t.to_z0).collect();
        assert!(to_centroids.contains(&(50.0, 50.0)), "merge to layer-1 centroid");
    }
}
