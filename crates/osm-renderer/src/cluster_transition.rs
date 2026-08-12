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
mod tests;
