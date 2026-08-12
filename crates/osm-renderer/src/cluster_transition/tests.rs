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
