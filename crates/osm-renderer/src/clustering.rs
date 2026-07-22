//! Pure, grouping-only marker clustering (AC-15).
//!
//! This module answers a single question: *given a set of already-projected
//! points, which markers group together?* It is deliberately minimal and free
//! of any `wgpu`/GPU dependency, `GeoPoint` projection, centroid math, or style
//! — the caller pre-projects each marker to world pixels at the target zoom,
//! calls [`cluster`], and maps the returned [`ClusterGroup`]s back to its own
//! output shape (GPU `MarkerInstance` or mobile `MarkerRenderItem`). Keeping the
//! algorithm here — and nothing else — gives both marker paths one identical
//! grouping implementation with zero divergence, while the frozen mobile UniFFI
//! contract (lat/lon centroid, `cluster:{zoom}:{x}:{y}` id) stays owned by its
//! caller.

use std::collections::HashMap;

use crate::{ClusterAlgorithm, MarkerId};

/// A point fed into [`cluster`]. The caller has already projected the marker to
/// world pixels at the **snapped integer zoom** (screen-scale), so the module
/// compares raw pixel distances directly against `radius_px`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterPoint {
    pub id: MarkerId,
    /// World pixels at the snapped integer zoom. The caller does the projection.
    pub world_px: (f64, f64),
    /// `false` ⇒ this point is never absorbed into a cluster and never absorbs
    /// others — it is always emitted as its own `len == 1` group. The caller
    /// sets this to `clusterable && !pinned && !selected`.
    pub clusterable: bool,
}

/// Grouping parameters for one [`cluster`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterParams {
    /// Cluster radius in world pixels; expected positive & finite (the caller's
    /// `ClusterOptions::validate` guarantees this).
    pub radius_px: f64,
    /// Minimum members for a group to survive as a cluster; any group with fewer
    /// members is emitted as individual `len == 1` groups.
    pub min_points: usize,
    /// Which grouping algorithm to run.
    pub algorithm: ClusterAlgorithm,
}

/// A group of ≥1 members. `member_ids.len() == 1` ⇒ render the member as an
/// individual marker; `>= 2` ⇒ render a single cluster representative.
///
/// Owns a `Vec`, so it is `Clone` but not `Copy`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterGroup {
    pub member_ids: Vec<MarkerId>,
}

/// Hard O(n) ceiling for a single grid cell (perf-critical, red-team blocker).
///
/// The `Radial` 3×3-neighbourhood scan is only amortised O(n) under locally
/// bounded density; a packed hotspot (many points in one cell that are *not*
/// mutually within radius) would degrade toward O(n · bucket_size). When a
/// single cell holds more than this many *live* (unassigned, clusterable)
/// points, that whole cell is assigned as ONE grid-bucket group instead of being
/// pairwise radius-tested — trading coarser grouping in an extreme hotspot (the
/// exact scenario clustering exists to compress) for a guaranteed O(n) ceiling.
const DENSE_CELL_CAP: usize = 256;

/// Groups `points` into clusters according to `params`.
///
/// The input is first sorted into a canonical order by `MarkerId` into a local
/// working copy *before* any greedy seeding, so the result is invariant to the
/// caller's iteration order (callers feed from a `HashMap` with arbitrary
/// order). The output is deterministic: groups are sorted by their minimum
/// `MarkerId`, and members within each group are sorted by `MarkerId`.
pub fn cluster(points: &[ClusterPoint], params: &ClusterParams) -> Vec<ClusterGroup> {
    // Canonical order first — this is what makes grouping order-independent.
    let mut sorted: Vec<ClusterPoint> = points.to_vec();
    // `id` is a unique MarkerId, so a stable sort adds nothing over an unstable one.
    sorted.sort_unstable_by_key(|point| point.id);

    let raw_groups = match params.algorithm {
        ClusterAlgorithm::Radial => radial_groups(&sorted, params.radius_px),
        ClusterAlgorithm::Grid => grid_groups(&sorted, params.radius_px),
    };

    // Apply `min_points`: a group with too few members is dissolved back into
    // individual `len == 1` groups (so `min_points = 2` yields
    // singleton→len-1, pair+→cluster).
    let mut out: Vec<Vec<MarkerId>> = Vec::with_capacity(raw_groups.len());
    for mut members in raw_groups {
        if members.len() < params.min_points {
            for id in members {
                out.push(vec![id]);
            }
        } else {
            members.sort_unstable();
            out.push(members);
        }
    }

    // Deterministic output: members already sorted for surviving groups; the
    // dissolved singletons are trivially sorted. Sort groups by their min id
    // (index 0 after the member sort).
    out.sort_by_key(|members| members[0]);

    out.into_iter()
        .map(|member_ids| ClusterGroup { member_ids })
        .collect()
}

/// Whether the `tapped` marker ids are NO LONGER all in a single [`ClusterGroup`] —
/// i.e. the originally-tapped cluster has broken apart.
///
/// Returns `false` only when some single group contains EVERY tapped id (still one
/// cluster); `true` when they span more than one group or any became a singleton.
/// An empty `tapped`, or ids absent from every group, reports `true` (trivially not
/// all-in-one). Used by the dissolve-zoom scan to find the zoom at which a tapped
/// cluster splits when the whole layer is re-clustered.
pub fn members_separated(groups: &[ClusterGroup], tapped: &[MarkerId]) -> bool {
    if tapped.is_empty() {
        return true;
    }
    let all_in_one_group = groups
        .iter()
        .any(|group| tapped.iter().all(|id| group.member_ids.contains(id)));
    !all_in_one_group
}

/// Returns the `(cell_x, cell_y)` a point falls in for the given radius.
fn cell_of(point: &ClusterPoint, radius_px: f64) -> (i64, i64) {
    (
        (point.world_px.0 / radius_px).floor() as i64,
        (point.world_px.1 / radius_px).floor() as i64,
    )
}

/// `Radial` (default): greedy distance-based clustering accelerated by a
/// world-pixel spatial-hash grid (cell size = `radius_px`). Iterates the
/// canonically-ordered clusterable points; each still-unassigned point becomes a
/// seed and absorbs every still-unassigned clusterable point within `radius_px`
/// (Euclidean), scanning only its own cell + the 8 neighbours. Already-assigned
/// points are never re-scanned. A cell whose live count exceeds
/// [`DENSE_CELL_CAP`] is assigned wholesale as one bucket group (see the const).
///
/// `sorted` is assumed pre-sorted by `MarkerId`, which makes the seed order —
/// and thus the whole result — canonical.
fn radial_groups(sorted: &[ClusterPoint], radius_px: f64) -> Vec<Vec<MarkerId>> {
    let mut groups: Vec<Vec<MarkerId>> = Vec::new();

    // Bin clusterable point indices by cell; non-clusterable points are emitted
    // immediately as their own len-1 groups and never enter the grid.
    let mut cell_idx: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (index, point) in sorted.iter().enumerate() {
        if point.clusterable {
            cell_idx
                .entry(cell_of(point, radius_px))
                .or_default()
                .push(index);
        } else {
            groups.push(vec![point.id]);
        }
    }

    // Live (unassigned) count per cell — kept in sync with `assigned` so the
    // dense-cap check is O(1) instead of a re-scan.
    let mut live: HashMap<(i64, i64), usize> = cell_idx
        .iter()
        .map(|(cell, idxs)| (*cell, idxs.len()))
        .collect();

    let mut assigned = vec![false; sorted.len()];
    let radius_sq = radius_px * radius_px;

    for (seed, seed_point) in sorted.iter().enumerate() {
        if !seed_point.clusterable || assigned[seed] {
            continue;
        }
        let seed_cell = cell_of(seed_point, radius_px);

        // Dense hotspot: bucket the whole cell as one group, no pairwise tests.
        if live.get(&seed_cell).copied().unwrap_or(0) > DENSE_CELL_CAP {
            let mut members = Vec::new();
            if let Some(idxs) = cell_idx.get(&seed_cell) {
                for &j in idxs {
                    if !assigned[j] {
                        assigned[j] = true;
                        members.push(sorted[j].id);
                    }
                }
            }
            *live.get_mut(&seed_cell).unwrap() = 0;
            groups.push(members);
            continue;
        }

        assigned[seed] = true;
        *live.get_mut(&seed_cell).unwrap() -= 1;
        let mut members = vec![seed_point.id];

        // Scan the seed's cell + 8 neighbours.
        for dx in -1..=1 {
            for dy in -1..=1 {
                let ncell = (seed_cell.0 + dx, seed_cell.1 + dy);
                // A dense neighbour is left for its own seed to bucket — never
                // pairwise-scanned from here (keeps the O(n) ceiling).
                if live.get(&ncell).copied().unwrap_or(0) > DENSE_CELL_CAP {
                    continue;
                }
                let Some(idxs) = cell_idx.get(&ncell) else {
                    continue;
                };
                for &j in idxs {
                    if assigned[j] {
                        continue;
                    }
                    let candidate = &sorted[j];
                    let ddx = candidate.world_px.0 - seed_point.world_px.0;
                    let ddy = candidate.world_px.1 - seed_point.world_px.1;
                    if ddx * ddx + ddy * ddy <= radius_sq {
                        assigned[j] = true;
                        *live.get_mut(&ncell).unwrap() -= 1;
                        members.push(candidate.id);
                    }
                }
            }
        }

        groups.push(members);
    }

    groups
}

/// `Grid`: the world-pixel bucket algorithm — every clusterable point in the
/// same `(floor(x/radius_px), floor(y/radius_px))` cell forms one group. This
/// reproduces what `map_state.rs::cluster_markers` does for the grid path (T-5
/// refactors that call site onto this module). Non-clusterable points are always
/// emitted as their own len-1 groups.
///
/// `sorted` is assumed pre-sorted by `MarkerId`; group ordering is normalised in
/// [`cluster`] regardless.
fn grid_groups(sorted: &[ClusterPoint], radius_px: f64) -> Vec<Vec<MarkerId>> {
    let mut groups: Vec<Vec<MarkerId>> = Vec::new();
    let mut cells: HashMap<(i64, i64), Vec<MarkerId>> = HashMap::new();

    for point in sorted {
        if !point.clusterable {
            groups.push(vec![point.id]);
            continue;
        }
        cells
            .entry(cell_of(point, radius_px))
            .or_default()
            .push(point.id);
    }

    groups.extend(cells.into_values());
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(id: MarkerId, x: f64, y: f64) -> ClusterPoint {
        ClusterPoint {
            id,
            world_px: (x, y),
            clusterable: true,
        }
    }

    fn radial(radius_px: f64, min_points: usize) -> ClusterParams {
        ClusterParams {
            radius_px,
            min_points,
            algorithm: ClusterAlgorithm::Radial,
        }
    }

    fn grid(radius_px: f64, min_points: usize) -> ClusterParams {
        ClusterParams {
            radius_px,
            min_points,
            algorithm: ClusterAlgorithm::Grid,
        }
    }

    /// Flattens groups to a `Vec<Vec<MarkerId>>` for easy assertions.
    fn ids(groups: &[ClusterGroup]) -> Vec<Vec<MarkerId>> {
        groups.iter().map(|g| g.member_ids.clone()).collect()
    }

    #[test]
    fn two_points_within_radius_form_one_group() {
        let points = [point(1, 0.0, 0.0), point(2, 50.0, 0.0)];
        let groups = cluster(&points, &radial(100.0, 2));
        assert_eq!(ids(&groups), vec![vec![1, 2]]);
    }

    #[test]
    fn two_points_beyond_radius_stay_separate() {
        let points = [point(1, 0.0, 0.0), point(2, 200.0, 0.0)];
        let groups = cluster(&points, &radial(100.0, 2));
        assert_eq!(ids(&groups), vec![vec![1], vec![2]]);
    }

    #[test]
    fn min_points_three_dissolves_a_pair_into_singletons() {
        // A pair within radius, but min_points = 3 ⇒ the 2-group is dissolved.
        let points = [point(1, 0.0, 0.0), point(2, 10.0, 0.0)];
        let groups = cluster(&points, &radial(100.0, 3));
        assert_eq!(ids(&groups), vec![vec![1], vec![2]]);
    }

    #[test]
    fn non_clusterable_point_never_merges_even_inside_radius() {
        // Point 2 is inside point 1's radius but is not clusterable, so neither
        // absorbs the other — both stay len-1.
        let mut two = point(2, 10.0, 0.0);
        two.clusterable = false;
        let points = [point(1, 0.0, 0.0), two];
        let groups = cluster(&points, &radial(100.0, 2));
        assert_eq!(ids(&groups), vec![vec![1], vec![2]]);

        // Same on the Grid path.
        let groups_grid = cluster(&points, &grid(100.0, 2));
        assert_eq!(ids(&groups_grid), vec![vec![1], vec![2]]);
    }

    #[test]
    fn radial_vs_grid_documented_results_on_fixed_fixture() {
        // Fixture: two points straddling a grid cell boundary (radius 100, cell
        // boundary at x = 100) but only 10px apart, plus a distant point.
        //   id 1 @ (95, 10)  → grid cell (0, 0)
        //   id 2 @ (105, 10) → grid cell (1, 0)   [dist(1,2) = 10 < radius]
        //   id 3 @ (500, 10) → grid cell (5, 0)   [far from both]
        let points = [
            point(1, 95.0, 10.0),
            point(2, 105.0, 10.0),
            point(3, 500.0, 10.0),
        ];

        // Radial: 1 and 2 are within radius ⇒ merged; 3 alone.
        let radial_groups = cluster(&points, &radial(100.0, 2));
        assert_eq!(ids(&radial_groups), vec![vec![1, 2], vec![3]]);

        // Grid: 1 and 2 land in different cells across the boundary ⇒ NOT merged;
        // all three are singletons.
        let grid_groups = cluster(&points, &grid(100.0, 2));
        assert_eq!(ids(&grid_groups), vec![vec![1], vec![2], vec![3]]);
    }

    #[test]
    fn output_is_invariant_to_input_order() {
        // A fixture with two clusters and a loner.
        let base = [
            point(10, 0.0, 0.0),
            point(20, 30.0, 0.0),
            point(30, 40.0, 20.0),
            point(40, 1000.0, 1000.0),
            point(50, 1020.0, 1010.0),
            point(60, 5000.0, 5000.0),
        ];

        let forward = cluster(&base, &radial(100.0, 2));

        let mut reversed = base;
        reversed.reverse();
        let backward = cluster(&reversed, &radial(100.0, 2));

        // A deterministic hand-shuffle (not sorted, not reversed).
        let shuffled = [base[3], base[0], base[5], base[2], base[4], base[1]];
        let shuffled = cluster(&shuffled, &radial(100.0, 2));

        assert_eq!(forward, backward);
        assert_eq!(forward, shuffled);
        // Sanity: the expected grouping.
        assert_eq!(
            ids(&forward),
            vec![vec![10, 20, 30], vec![40, 50], vec![60]]
        );
    }

    #[test]
    fn dense_cell_over_cap_is_bucketed_wholesale() {
        // Pack (DENSE_CELL_CAP + 44) clusterable points into a single cell
        // (radius 100, all x in [0, 100), y = 0) so the cap fallback fires.
        let count = DENSE_CELL_CAP + 44;
        let points: Vec<ClusterPoint> = (0..count)
            .map(|i| point(i as MarkerId, (i as f64) * 0.3, 0.0))
            .collect();
        assert!(points.iter().all(|p| cell_of(p, 100.0) == (0, 0)));

        let groups = cluster(&points, &radial(100.0, 2));

        // Exactly one group holding every point, members sorted by id.
        assert_eq!(groups.len(), 1);
        let expected: Vec<MarkerId> = (0..count as MarkerId).collect();
        assert_eq!(groups[0].member_ids, expected);
    }

    #[test]
    fn empty_input_yields_no_groups() {
        let groups = cluster(&[], &radial(100.0, 2));
        assert!(groups.is_empty());
    }

    #[test]
    fn members_separated_detects_break_apart() {
        // All tapped ids in ONE group → not separated.
        let one = [ClusterGroup {
            member_ids: vec![1, 2, 3],
        }];
        assert!(!members_separated(&one, &[1, 2, 3]));

        // Tapped ids split across two groups → separated.
        let two = [
            ClusterGroup {
                member_ids: vec![1, 2],
            },
            ClusterGroup {
                member_ids: vec![3],
            },
        ];
        assert!(members_separated(&two, &[1, 2, 3]));

        // Some became singletons → separated.
        let singletons = [
            ClusterGroup {
                member_ids: vec![1],
            },
            ClusterGroup {
                member_ids: vec![2],
            },
            ClusterGroup {
                member_ids: vec![3],
            },
        ];
        assert!(members_separated(&singletons, &[1, 2, 3]));
    }
}
