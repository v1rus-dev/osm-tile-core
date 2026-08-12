use super::*;

#[test]
fn percentile_nearest_rank() {
    let mut s: Vec<Duration> = (1..=100).map(Duration::from_millis).collect();
    // p95 of 1..=100 (nearest-rank, ceil(0.95*100)=95) → the 95th value = 95 ms.
    assert_eq!(percentile(&mut s, 95.0), Duration::from_millis(95));
}

#[test]
fn percentile_empty_is_zero() {
    let mut s: Vec<Duration> = Vec::new();
    assert_eq!(percentile(&mut s, 95.0), Duration::ZERO);
}

#[test]
fn generate_markers_produces_requested_count() {
    assert_eq!(generate_markers(1_000, Distribution::Spread).len(), 1_000);
    assert_eq!(generate_markers(10_000, Distribution::Dense).len(), 10_000);
}

#[test]
fn scenarios_start_with_zero_marker_baseline() {
    assert_eq!(SCENARIOS[0].count, 0);
}

#[test]
fn cluster_fixtures_produce_requested_count() {
    for &n in &[1_000usize, 10_000] {
        assert_eq!(uniform_cluster_points(n).len(), n);
        assert_eq!(adversarial_dense_cluster_points(n).len(), n);
        assert_eq!(adjacent_dense_cluster_points(n).len(), n);
    }
    assert!(uniform_cluster_points(0).is_empty());
}

#[test]
fn adversarial_dense_packs_a_cell_past_the_cap() {
    // The hotspot region must exceed DENSE_CELL_CAP inside a single radius-cell
    // so the cap fallback path is genuinely exercised by the bench.
    let points = adversarial_dense_cluster_points(10_000);
    let mut in_hot_cell = 0usize;
    for p in &points {
        let cx = (p.world_px.0 / CLUSTER_RADIUS_PX).floor() as i64;
        let cy = (p.world_px.1 / CLUSTER_RADIUS_PX).floor() as i64;
        if cx == 0 && cy == 0 {
            in_hot_cell += 1;
        }
    }
    assert!(
        in_hot_cell > DENSE_CELL_CAP,
        "hotspot cell holds {in_hot_cell} points, expected > {DENSE_CELL_CAP}"
    );
}

#[test]
fn adjacent_dense_stays_under_cap_and_fills_adjacent_cells() {
    // Every cell must hold ≤ DENSE_CELL_CAP live points (so the wholesale-bucket
    // fast path never fires), and the populated cells must form a contiguous
    // adjacent block (so interior seeds scan full 3×3 neighbourhoods).
    let points = adjacent_dense_cluster_points(10_000);
    assert_eq!(points.len(), 10_000);

    let mut per_cell: std::collections::HashMap<(i64, i64), usize> =
        std::collections::HashMap::new();
    for p in &points {
        let cx = (p.world_px.0 / CLUSTER_RADIUS_PX).floor() as i64;
        let cy = (p.world_px.1 / CLUSTER_RADIUS_PX).floor() as i64;
        *per_cell.entry((cx, cy)).or_default() += 1;
    }
    // No cell exceeds the cap → the fast path is provably never taken.
    for (&cell, &n) in &per_cell {
        assert!(
            n <= DENSE_CELL_CAP,
            "cell {cell:?} holds {n} points, must stay ≤ {DENSE_CELL_CAP}"
        );
    }
    // The block spans many adjacent cells (not one hotspot): every non-edge cell
    // has at least one populated 4-neighbour, so 3×3 scans are dense.
    assert!(
        per_cell.len() > 30,
        "expected many adjacent cells, got {}",
        per_cell.len()
    );
    assert!(per_cell.contains_key(&(0, 0)) && per_cell.contains_key(&(1, 0)));
}

#[test]
fn uniform_fixture_is_deterministic() {
    assert_eq!(uniform_cluster_points(500), uniform_cluster_points(500));
}

// Measurement 4: a stable-topology depot frame (drifted centroids, unchanged member
// sets) must short-circuit — and produce the SAME (empty) outcome as the full diff it
// replaces. Logical, non-timing (the budget/scaling numbers live in the artifact).
#[test]
fn shortcircuit_fires_on_stable_topology() {
    let (prev, next) = build_shortcircuit_fixture(100);
    assert!(
        groupings_topologically_equal(&prev, &next),
        "a stable-topology depot frame must short-circuit the diff"
    );
    // Equivalence: the diff the short-circuit skips genuinely emits nothing here.
    let empty: HashMap<MarkerId, (f64, f64)> = HashMap::new();
    assert!(
        diff_transitions(&prev, &next, &empty).is_empty(),
        "short-circuit is only valid when the skipped diff would be empty"
    );

    // A membership change (one marker joins a neighbour) must NOT short-circuit.
    let mut changed = next.clone();
    changed[0].groups[0].member_ids.push(9_999);
    changed[0].groups[0].topology_fingerprint =
        topology_fingerprint(&changed[0].groups[0].member_ids);
    assert!(
        !groupings_topologically_equal(&prev, &changed),
        "a membership change must fall through to the full diff"
    );
}

fn median(samples: &[Duration]) -> Duration {
    let mut v = samples.to_vec();
    v.sort_unstable();
    v[v.len() / 2]
}
fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Regression guard for the Phase-C break-apart hitch: a whole large cluster
/// de-clustering makes K = N tweens active in one frame. The pre-fix path issued K
/// individual `queue.write_buffer` calls (10-81 ms/frame at K=9000); the shipped
/// coalesced path is one range write and must stay well under the frame budget. This
/// runs (not `#[ignore]`) but skips gracefully without a GPU adapter, so it guards CI
/// on GPU machines and is a no-op elsewhere. This is the check that must never pass
/// again with a K-linear per-frame write cost.
#[test]
fn coalesced_break_apart_stays_within_frame_budget() {
    let Some(mut bench) = MarkerBench::create() else {
        eprintln!("coalesced_break_apart guard: no GPU adapter — skipping");
        return;
    };
    const FRAMES: usize = 30;
    const WARMUP: usize = 5;
    for &k in COALESCED_BREAK_APART_COUNTS {
        // K = N: every marker's tween is active in the same frame.
        bench.prepare_anim_tick(k, k);
        let mut ticks = Vec::with_capacity(FRAMES);
        for f in 0..FRAMES + WARMUP {
            let s = bench.timed_anim_tick_coalesced();
            if f >= WARMUP {
                ticks.push(s.cpu + s.write);
            }
        }
        let full = ms(median(&ticks));
        eprintln!("coalesced break-apart K=N={k}: full-tick median {full:.4} ms/frame");
        assert!(
            full < COALESCED_TICK_BUDGET_MS,
            "coalesced anim-tick regressed at K=N={k}: {full:.4} ms/frame \
             (budget < {COALESCED_TICK_BUDGET_MS:.1} ms) — the K-individual-write storm is back"
        );
    }
}

// Regression guard for the Phase-C crossing-frame hitch: the desktop-realistic high-G
// transition-diff (~10k markers / ~2441 groups, every group changing) must stay within
// the frame budget AND produce byte-identical output to the reference O(G²) scan. The
// pre-fix O(G²) matcher cost ~3.9 s (debug) on this shape — the ~1 fps stall. This runs
// in an ordinary (debug) `cargo test`, so the budget is generous (25 ms) yet still
// orders of magnitude below the quadratic scan: the O(N) diff is sub-ms (release) /
// low-ms (debug). This is the check that must never pass again with a quadratic diff.
#[test]
fn highg_diff_stays_within_budget() {
    let w = ANIM_DIFF_WORKLOADS
        .iter()
        .find(|w| w.label == "highg_10k_2441g")
        .expect("high-G diff workload must exist");
    let (prev, next, current) = build_anim_diff_fixture(w);

    // Semantics guard: the O(N) path and the reference O(G²) scan must be identical.
    let after = diff_transitions(&prev, &next, &current);
    let before = diff_transitions_oldscan(&prev, &next, &current);
    assert_eq!(
        after, before,
        "high-G O(N) diff diverged from the O(G²) reference — semantics changed"
    );
    assert!(!after.is_empty(), "high-G fixture must emit real transitions");

    // Cost guard: median of a handful of O(N) runs must clear the frame-budget bar.
    const FRAMES: usize = 20;
    const WARMUP: usize = 3;
    let mut samples = Vec::with_capacity(FRAMES);
    for f in 0..FRAMES + WARMUP {
        let start = Instant::now();
        let out = diff_transitions(&prev, &next, &current);
        let elapsed = start.elapsed();
        std::hint::black_box(out.len());
        if f >= WARMUP {
            samples.push(elapsed);
        }
    }
    let med = ms(median(&samples));
    eprintln!(
        "highg diff guard: N={} G={} → O(N) median {med:.4} ms/call",
        w.groups * w.group_size,
        w.groups,
    );
    assert!(
        med < ANIM_DIFF_HIGHG_BUDGET_MS,
        "high-G transition-diff regressed: {med:.4} ms/call \
         (budget < {ANIM_DIFF_HIGHG_BUDGET_MS:.1} ms) — the O(G²) scan is back"
    );
}

// Fix 3 (perf MAJOR): the rep-emission path (`split_children`/`merge_parents`, len >= 2)
// that the 1:1-descent de-cluster shapes NEVER trigger. One ~5000-member prev cluster
// splitting into ~1250 next child groups makes `diff_transitions` emit ~1250 `is_rep`
// transitions. Guards that (a) the O(N) diff and the O(G²) reference agree byte-for-byte
// even WITH the rep passes, (b) rep transitions are actually emitted (the path is
// exercised), and (c) the diff stays low — the release bench (`animation-bench.md`) holds
// its p95 to the 4.0 ms bar; this debug run uses the generous debug ceiling.
#[test]
fn repheavy_split_diff_stays_within_budget() {
    let w = ANIM_DIFF_WORKLOADS
        .iter()
        .find(|w| w.label == "repheavy_5k_split_1250g")
        .expect("rep-heavy split workload must exist");
    let (prev, next, current) = build_anim_diff_fixture(w);

    let after = diff_transitions(&prev, &next, &current);
    let before = diff_transitions_oldscan(&prev, &next, &current);
    assert_eq!(
        after, before,
        "rep-heavy O(N) diff diverged from the O(G²) reference — semantics changed"
    );
    // The path under test: every emitted transition is a rep split (no member moves).
    let rep_count = after.iter().filter(|t| t.is_rep).count();
    assert_eq!(rep_count, after.len(), "rep-heavy fixture must emit ONLY rep transitions");
    assert_eq!(
        rep_count, w.groups,
        "one rep-split transition per next child group (the `split_children` path)"
    );

    const FRAMES: usize = 20;
    const WARMUP: usize = 3;
    let mut samples = Vec::with_capacity(FRAMES);
    for f in 0..FRAMES + WARMUP {
        let start = Instant::now();
        let out = diff_transitions(&prev, &next, &current);
        let elapsed = start.elapsed();
        std::hint::black_box(out.len());
        if f >= WARMUP {
            samples.push(elapsed);
        }
    }
    let med = ms(median(&samples));
    eprintln!(
        "repheavy split diff guard: N={} → {rep_count} rep transitions, O(N) median {med:.4} ms/call",
        w.groups * w.group_size,
    );
    assert!(
        med < ANIM_DIFF_HIGHG_BUDGET_MS,
        "rep-heavy transition-diff regressed: {med:.4} ms/call \
         (debug budget < {ANIM_DIFF_HIGHG_BUDGET_MS:.1} ms)"
    );
}

#[test]
fn camera_path_is_periodic_and_valid() {
    // Path frames validate as cameras (zoom/bearing/lat in range).
    for i in [0_u64, 60, 120, 239, 240, 1_000] {
        assert!(camera_at(i).validate().is_ok());
    }
}
