//! T-7 measurement 2: the one-time transition-diff bench — its fixtures, the
//! reference O(G²) matcher kept as the "before" term, and the workload runner.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use osm_renderer::{
    GroupSnapshot, LayerGrouping, MarkerId, MarkerTransition, diff_transitions, topology_fingerprint,
};

use super::config::{DEFAULT_MEASURED_FRAMES, DEFAULT_WARMUP_FRAMES};
use super::report::{ms, percentile};

/// One-time transition-diff a-priori bar (plan §E): a single `diff_transitions` at a
/// large simultaneous de-cluster completes in ≤ 4.0 ms (one frame's worth), separate
/// from the steady-tick bar (this is the "seed" phase, not the steady tick). Applies to
/// the original ~1k / 200-group point.
pub const ANIM_DIFF_P95_MS: f64 = 4.0;

/// Frame-budget ceiling for the desktop-realistic HIGH-G transition-diff (~10k markers /
/// ~2441 groups, every group changing). After the O(N) inverted-index rewrite the diff is
/// sub-ms (release) / low-ms (debug); the pre-fix O(G²) scan was ~3.9 s (debug) on this
/// shape (see `swarm-report/live-clustering-animations-hitch2-debug.md`). This generous
/// bound is set well under the 16 ms frame budget yet orders of magnitude above the O(N)
/// path, so the guard test stays non-flaky in a debug `cargo test` run while still failing
/// hard if the quadratic scan ever returns.
pub const ANIM_DIFF_HIGHG_BUDGET_MS: f64 = 25.0;

/// Sample budget for the reference O(G²) "before" measurement recorded alongside each
/// workload's O(N) "after" p95. Small on purpose: at high G one old-scan call is
/// ~hundreds of ms (release), so a full ≥240-sample protocol would dominate the bench
/// runtime. A handful of samples is enough to establish the before/after order of
/// magnitude the artifact documents.
const ANIM_DIFF_OLDSCAN_WARMUP: usize = 2;
const ANIM_DIFF_OLDSCAN_SAMPLES: usize = 12;

// --- Diff fixture shape (measurement 2) ------------------------------------

/// The membership-change shape a [`DiffWorkload`] builds — selects which emission path in
/// `diff_transitions` the fixture actually exercises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffShape {
    /// `groups` prev/next groups of `group_size`, each shedding its last `leavers` members
    /// at once (a simultaneous partial de-cluster). Exercises the MEMBER break-apart path;
    /// every group descends 1:1, so `split_children`/`merge_parents` never fire.
    PartialDecluster,
    /// ONE large prev cluster of `groups × group_size` members splitting into `groups` next
    /// child groups of `group_size` each. Exercises the REP-split path (`split_children`
    /// with `len >= 2`): the diff emits `groups` `is_rep` transitions — the path the 1:1
    /// de-cluster shapes never reach. `leavers` is unused.
    RepSplit,
}

/// One transition-diff workload. For [`DiffShape::PartialDecluster`]: `groups` prev/next
/// cluster groups of `group_size` members each, every group shedding its last `leavers`
/// members at once. G_old ≈ G_new so group matching runs at full pressure — the former
/// `best_match_prev` full scan was O(G_old × G_new × group_size), the class of bug this bench
/// must now catch instead of hide. For [`DiffShape::RepSplit`] the fields are reinterpreted
/// (see the enum docs) to drive the rep-transition emission path at scale.
#[derive(Debug, Clone, Copy)]
pub struct DiffWorkload {
    pub label: &'static str,
    pub groups: usize,
    pub group_size: usize,
    pub leavers: usize,
    pub shape: DiffShape,
}

/// Transition-diff workloads, small→large. The original microbench point (200 groups)
/// is kept for continuity — that low G is exactly what HID the O(G²) blow-up. The mid
/// and high-G points reproduce the desktop distributions the hitch2 debug captured: a
/// low-zoom frame collapsing ~1700 markers into ~43 big clusters, and a real crossing at
/// ~10k markers spread over ~2441 mostly-small clusters where every group changes at once
/// (the O(G²) pressure that drove the 3.9 s crossing-frame stall).
pub const ANIM_DIFF_WORKLOADS: &[DiffWorkload] = &[
    DiffWorkload {
        label: "orig_1k_200g",
        groups: 200,
        group_size: 5,
        leavers: 2,
        shape: DiffShape::PartialDecluster,
    },
    DiffWorkload {
        label: "mid_1700_43g",
        groups: 43,
        group_size: 40,
        leavers: 2,
        shape: DiffShape::PartialDecluster,
    },
    DiffWorkload {
        label: "highg_10k_2441g",
        groups: 2441,
        group_size: 4,
        leavers: 2,
        shape: DiffShape::PartialDecluster,
    },
    // REP-HEAVY: one ~5000-member prev cluster splitting into ~1250 next child groups of 4 in
    // one frame. The 1:1-descent de-cluster shapes above NEVER trigger `split_children` /
    // `merge_parents` (len >= 2), so the rep-transition emission path went unmeasured at scale;
    // this shape emits ~1250 `is_rep` transitions per diff, exercising exactly that path.
    DiffWorkload {
        label: "repheavy_5k_split_1250g",
        groups: 1250,
        group_size: 4,
        leavers: 0,
        shape: DiffShape::RepSplit,
    },
];

/// Measured outcome of the one-time transition-diff bench (measurement 2), one per
/// [`DiffWorkload`].
#[derive(Debug, Clone)]
pub struct AnimDiffOutcome {
    /// Workload label (e.g. `highg_10k_2441g`).
    pub label: &'static str,
    /// Total markers across the fixture's groups.
    pub marker_count: usize,
    pub prev_groups: usize,
    pub next_groups: usize,
    /// Number of `MarkerTransition`s the diff emits (break-apart leavers).
    pub transitions: usize,
    /// AFTER: p95 of the shipped O(N) inverted-index `diff_transitions`.
    pub p95: Duration,
    pub p99: Duration,
    pub sample_count: usize,
    /// BEFORE: p95 of the reference O(G²) full-scan matcher on the identical fixture
    /// (capped-sample measurement — see [`ANIM_DIFF_OLDSCAN_SAMPLES`]).
    pub oldscan_p95: Duration,
    pub oldscan_sample_count: usize,
}

/// `(prev grouping, next grouping, current positions)` — the input triple to one
/// `diff_transitions` call, produced by [`build_anim_diff_fixture`].
type DiffFixture = (Vec<LayerGrouping>, Vec<LayerGrouping>, HashMap<MarkerId, (f64, f64)>);

/// Build the transition-diff fixture for `w`: a large **simultaneous partial de-cluster**
/// — `w.groups` prev groups of `w.group_size` each lose their last `w.leavers` members at
/// once. Returns `(prev, next, current_pos)`. The surviving sub-groups keep the largest
/// overlap (matched → stable); the leavers become break-apart children (`from` = old
/// centroid, `to` = `current_pos`). All ids are in `current_pos`. G_old ≈ G_new drives the
/// group-matching pressure that exposed the former O(G²) scan.
pub(super) fn build_anim_diff_fixture(w: &DiffWorkload) -> DiffFixture {
    if w.shape == DiffShape::RepSplit {
        return build_rep_split_fixture(w);
    }
    let mut prev_groups: Vec<GroupSnapshot> = Vec::with_capacity(w.groups);
    let mut next_groups: Vec<GroupSnapshot> = Vec::with_capacity(w.groups);
    let mut current: HashMap<MarkerId, (f64, f64)> = HashMap::new();

    for g in 0..w.groups {
        let base = (g * w.group_size) as MarkerId;
        let member_ids: Vec<MarkerId> = (0..w.group_size as MarkerId).map(|i| base + i).collect();
        // Spread group centroids along x so they are spatially distinct.
        let centroid = (g as f64 * 100.0, 0.0);
        // Every member gets a scattered current position (leavers need it as their `to`).
        for (i, &id) in member_ids.iter().enumerate() {
            current.insert(id, (centroid.0 + i as f64 * 7.0, centroid.1 + i as f64 * 5.0));
        }
        prev_groups.push(GroupSnapshot {
            member_ids: member_ids.clone(),
            centroid_z0: centroid,
            topology_fingerprint: topology_fingerprint(&member_ids),
        });
        // Next group: the surviving sub-group (drop the last `leavers`), drifted centroid.
        let survivors = w.group_size.saturating_sub(w.leavers).max(1);
        let sub: Vec<MarkerId> = member_ids[..survivors.min(member_ids.len())].to_vec();
        next_groups.push(GroupSnapshot {
            member_ids: sub.clone(),
            centroid_z0: (centroid.0 + 3.0, centroid.1 - 2.0),
            topology_fingerprint: topology_fingerprint(&sub),
        });
    }

    let prev = vec![LayerGrouping {
        layer_idx: 0,
        groups: prev_groups,
    }];
    let next = vec![LayerGrouping {
        layer_idx: 0,
        groups: next_groups,
    }];
    (prev, next, current)
}

/// Build the REP-SPLIT fixture for `w` ([`DiffShape::RepSplit`]): ONE prev cluster of all
/// `w.groups × w.group_size` members splits into `w.groups` next child groups of `w.group_size`
/// each. Every next group descends from the single prev group (shares members with it), so
/// `split_children` gets `w.groups` children under one parent (`len >= 2`) and the diff emits
/// `w.groups` `is_rep` transitions — the rep-emission path the 1:1 de-cluster shapes never
/// reach. Members stay clustered in both frames (best-match preserved), so no MEMBER
/// transition is emitted; the workload isolates the rep path.
fn build_rep_split_fixture(w: &DiffWorkload) -> DiffFixture {
    let total = w.groups * w.group_size;
    let mut current: HashMap<MarkerId, (f64, f64)> = HashMap::with_capacity(total);

    // One prev group holding every member, centroid at the origin.
    let prev_members: Vec<MarkerId> = (0..total as MarkerId).collect();
    for &id in &prev_members {
        current.insert(id, (id as f64 * 3.0, id as f64 * 2.0));
    }
    let prev_group = GroupSnapshot {
        member_ids: prev_members.clone(),
        centroid_z0: (0.0, 0.0),
        topology_fingerprint: topology_fingerprint(&prev_members),
    };

    // `w.groups` next child groups, each `w.group_size` consecutive ids, distinct centroids
    // spread along x so they are spatially separated (and all descend from the one prev group).
    let mut next_groups: Vec<GroupSnapshot> = Vec::with_capacity(w.groups);
    for g in 0..w.groups {
        let base = (g * w.group_size) as MarkerId;
        let member_ids: Vec<MarkerId> = (0..w.group_size as MarkerId).map(|i| base + i).collect();
        next_groups.push(GroupSnapshot {
            member_ids: member_ids.clone(),
            centroid_z0: (g as f64 * 100.0 + 50.0, 25.0),
            topology_fingerprint: topology_fingerprint(&member_ids),
        });
    }

    let prev = vec![LayerGrouping {
        layer_idx: 0,
        groups: vec![prev_group],
    }];
    let next = vec![LayerGrouping {
        layer_idx: 0,
        groups: next_groups,
    }];
    (prev, next, current)
}

/// Reference O(G²) transition-diff — the pre-optimization algorithm, kept in bench-support
/// code ONLY to measure the "before" the shipped O(N) `diff_transitions` improved on
/// (never on the shipped path). Matches each next group by a FULL scan over every prev
/// group (prev-side `HashSet` overlap), exactly as the old `best_match_prev` did. The
/// surrounding break-apart / merge / migration structure and the final id-sort mirror
/// `diff_transitions`, so its output equals the production diff and only its *cost* differs
/// — that cost delta is what the artifact's before/after column captures.
pub(super) fn diff_transitions_oldscan(
    prev: &[LayerGrouping],
    next: &[LayerGrouping],
    current_pos: &HashMap<MarkerId, (f64, f64)>,
) -> Vec<MarkerTransition> {
    fn best_match_prev_oldscan(next: &GroupSnapshot, prev_groups: &[GroupSnapshot]) -> Option<usize> {
        let next_set: std::collections::HashSet<MarkerId> =
            next.member_ids.iter().copied().collect();
        let mut best: Option<(usize, usize, f64)> = None;
        for (pi, pg) in prev_groups.iter().enumerate() {
            let overlap = pg.member_ids.iter().filter(|id| next_set.contains(id)).count();
            if overlap == 0 {
                continue;
            }
            let dx = next.centroid_z0.0 - pg.centroid_z0.0;
            let dy = next.centroid_z0.1 - pg.centroid_z0.1;
            let dist = dx * dx + dy * dy;
            match best {
                None => best = Some((pi, overlap, dist)),
                Some((_, bo, bd)) => {
                    if overlap > bo || (overlap == bo && dist < bd) {
                        best = Some((pi, overlap, dist));
                    }
                }
            }
        }
        best.map(|(pi, _, _)| pi)
    }

    // Symmetric full-scan counterpart used by the rep-MERGE pass: for a prev group, the next
    // group it best maps INTO (largest overlap, ties → nearest centroid then lowest index).
    fn best_match_next_oldscan(prev: &GroupSnapshot, next_groups: &[GroupSnapshot]) -> Option<usize> {
        let prev_set: std::collections::HashSet<MarkerId> =
            prev.member_ids.iter().copied().collect();
        let mut best: Option<(usize, usize, f64)> = None;
        for (ni, ng) in next_groups.iter().enumerate() {
            let overlap = ng.member_ids.iter().filter(|id| prev_set.contains(id)).count();
            if overlap == 0 {
                continue;
            }
            let dx = prev.centroid_z0.0 - ng.centroid_z0.0;
            let dy = prev.centroid_z0.1 - ng.centroid_z0.1;
            let dist = dx * dx + dy * dy;
            match best {
                None => best = Some((ni, overlap, dist)),
                Some((_, bo, bd)) => {
                    if overlap > bo || (overlap == bo && dist < bd) {
                        best = Some((ni, overlap, dist));
                    }
                }
            }
        }
        best.map(|(ni, _, _)| ni)
    }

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
            .map(|ng| best_match_prev_oldscan(ng, prev_groups))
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

        // Representative SPLIT (mirrors `diff_layer`): a prev group that is the best match of
        // >= 2 next groups animates each new rep FROM the old prev centroid TO its own new
        // centroid. Reuses the O(G²) `best_match` above, so the reference stays quadratic.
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
                    id: ng.member_ids.iter().copied().min().expect("group has members"),
                    from_z0: prev_groups[pgi].centroid_z0,
                    to_z0: ng.centroid_z0,
                    is_rep: true,
                });
            }
        }

        // Representative MERGE (mirrors `diff_layer`): a next group that >= 2 prev groups map
        // INTO animates each old rep FROM its own centroid TO the merged next centroid. The
        // best-into match is a FULL scan over next groups — the O(G²) reference counterpart.
        let best_next: Vec<Option<usize>> = prev_groups
            .iter()
            .map(|pg| best_match_next_oldscan(pg, next_groups))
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
                    id: pg.member_ids.iter().copied().min().expect("group has members"),
                    from_z0: pg.centroid_z0,
                    to_z0: next_groups[ngi].centroid_z0,
                    is_rep: true,
                });
            }
        }
    }
    // Same total order as production `diff_transitions` (id, then is_rep, then positions) so a
    // fixture that emits both member and rep transitions still compares byte-for-byte.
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

/// Run the one-time transition-diff bench (measurement 2) across all
/// [`ANIM_DIFF_WORKLOADS`]: for each, manual p95/p99 over ≥[`DEFAULT_MEASURED_FRAMES`]
/// wall-clock samples of the shipped O(N) `diff_transitions` (AFTER), plus a capped-sample
/// p95 of the reference O(G²) [`diff_transitions_oldscan`] on the identical fixture
/// (BEFORE). Pure CPU — runs on ANY machine (no GPU adapter). Asserts every fixture yields
/// byte-identical output on both paths, so the before/after only reflects cost.
pub fn run_anim_diff_bench() -> Vec<AnimDiffOutcome> {
    ANIM_DIFF_WORKLOADS
        .iter()
        .map(run_one_anim_diff_workload)
        .collect()
}

/// Measure one [`DiffWorkload`]'s before/after transition-diff cost.
fn run_one_anim_diff_workload(w: &DiffWorkload) -> AnimDiffOutcome {
    let (prev, next, current) = build_anim_diff_fixture(w);
    let prev_groups: usize = prev.iter().map(|l| l.groups.len()).sum();
    let next_groups: usize = next.iter().map(|l| l.groups.len()).sum();
    let marker_count = w.groups * w.group_size;

    // Equivalence check: the shipped O(N) diff and the reference O(G²) scan must agree
    // byte-for-byte on this fixture, so the before/after captures only the cost delta.
    let after_out: Vec<MarkerTransition> = diff_transitions(&prev, &next, &current);
    let before_out: Vec<MarkerTransition> = diff_transitions_oldscan(&prev, &next, &current);
    assert_eq!(
        after_out, before_out,
        "[{}] O(N) diff diverged from the O(G²) reference — before/after would be apples-to-oranges",
        w.label
    );
    let transitions = after_out.len();

    // AFTER — full p95 protocol on the shipped O(N) path (now fast even at high G).
    for _ in 0..DEFAULT_WARMUP_FRAMES {
        std::hint::black_box(diff_transitions(&prev, &next, &current));
    }
    let mut samples = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
    while samples.len() < DEFAULT_MEASURED_FRAMES {
        let start = Instant::now();
        let out = diff_transitions(&prev, &next, &current);
        let elapsed = start.elapsed();
        std::hint::black_box(out.len());
        samples.push(elapsed);
    }
    let sample_count = samples.len();
    let p95 = percentile(&mut samples, 95.0);
    let p99 = percentile(&mut samples, 99.0);

    // BEFORE — capped-sample p95 of the reference O(G²) scan (one high-G call is
    // ~hundreds of ms, so the sample budget is intentionally small).
    for _ in 0..ANIM_DIFF_OLDSCAN_WARMUP {
        std::hint::black_box(diff_transitions_oldscan(&prev, &next, &current));
    }
    let mut old_samples = Vec::with_capacity(ANIM_DIFF_OLDSCAN_SAMPLES);
    while old_samples.len() < ANIM_DIFF_OLDSCAN_SAMPLES {
        let start = Instant::now();
        let out = diff_transitions_oldscan(&prev, &next, &current);
        let elapsed = start.elapsed();
        std::hint::black_box(out.len());
        old_samples.push(elapsed);
    }
    let oldscan_sample_count = old_samples.len();
    let oldscan_p95 = percentile(&mut old_samples, 95.0);

    eprintln!(
        "marker_pass[anim-diff:{label}]: N={marker_count} ({prev_groups}→{next_groups} groups, \
         {transitions} transitions) → AFTER(O(N)) p95 {:.4} ms / p99 {:.4} ms ({sample_count} \
         samples); BEFORE(O(G²)) p95 {:.4} ms ({oldscan_sample_count} samples)",
        ms(p95),
        ms(p99),
        ms(oldscan_p95),
        label = w.label,
    );
    AnimDiffOutcome {
        label: w.label,
        marker_count,
        prev_groups,
        next_groups,
        transitions,
        p95,
        p99,
        sample_count,
        oldscan_p95,
        oldscan_sample_count,
    }
}
