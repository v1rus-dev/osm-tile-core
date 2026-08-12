//! T-7 cluster-animation benches: the steady tick (K-fixed / N-varying), the
//! snapshot-overhead rebuild and the topology short-circuit decision.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::marker_render::build_marker_instances;
use osm_renderer::{
    ClusterAnimationConfig, Easing, GeoPoint, GroupSnapshot, LayerGrouping, MapProjection, MarkerId,
    RenderState, RenderViewport, diff_transitions, ease, groupings_topologically_equal, lerp_z0,
    topology_fingerprint,
};

use super::config::{
    ANIM_ENABLED_CONFIG, BENCH_ANIM_CONFIG, BOX_CENTER_LAT, BOX_CENTER_LON, DEFAULT_MEASURED_FRAMES,
    DEFAULT_WARMUP_FRAMES, Distribution, VIEWPORT_H, VIEWPORT_W,
};
use super::fixtures::{camera_at, install_clustered_markers};
use super::report::{ms, percentile};

// ===========================================================================
// T-7 — cluster-animation benches: steady tick (K-fixed / N-varying),
// one-time transition-diff, and snapshot-overhead.
// ===========================================================================

/// Steady-tick FIXED tween count K: the number of markers animating simultaneously.
/// Held constant while N (total markers) varies, so the tick p95 tracking K not N is
/// falsifiable (plan §E).
pub const ANIM_TICK_K: usize = 50;

/// Steady-tick N sweep (total markers). K animating markers are seeded among these.
pub const ANIM_TICK_COUNTS: &[usize] = &[1_000, 10_000];

/// DERIVED steady-tick bar (plan §E): per-frame `advance_animations` p95 ≤ 2.0 ms for
/// the write-only workload (K slot lookups + K easing evals + K 8-byte `write_buffer`).
/// Intentionally conservative — NOT the Phase-B 6.0 ms (that included a full `cluster()`
/// recompute this path avoids). Set before the bench ran.
pub const ANIM_TICK_P95_MS: f64 = 2.0;

/// The ±tolerance for the O(K)-not-O(N) claim: `p95(N=10k)` must land within this
/// fraction of `p95(N=1k)` (plan §E: ±10%).
pub const ANIM_TICK_N_TOLERANCE: f64 = 0.10;

/// K=N break-apart sweep: a whole large cluster de-clustering at once, so **every**
/// tween is active in the same frame (K = N). This is the workload the shipped anim-tick
/// bench (K fixed at 50) never exercised and that the hitch regression lived in — the
/// per-frame write cost is what exploded (K individual `write_buffer` calls). Measured
/// with the coalesced write path (`timed_anim_tick_coalesced`), which must stay flat.
pub const COALESCED_BREAK_APART_COUNTS: &[usize] = &[1_000, 9_000];

/// Frame-budget ceiling for the coalesced K=N break-apart tick (guard): per-frame
/// CPU-tick + coalesced write must stay well under the 16 ms frame budget at K=N=9000.
/// The pre-fix K-individual-write path was 10 ms (release) / 81 ms (debug) at K=9000;
/// the coalesced path is sub-millisecond, so this generous bound cleanly separates the
/// two and stays non-flaky in a debug `cargo test` run.
pub const COALESCED_TICK_BUDGET_MS: f64 = 8.0;

/// N for the snapshot-overhead bench (measurement 3): the rebuild cost delta between
/// animations enabled (snapshot built) and disabled (Phase-B baseline) at this count.
pub const ANIM_SNAPSHOT_COUNT: usize = 10_000;

/// Long tween duration so every seeded tween stays in-flight across the whole measured
/// run (each frame's `eased_z0` is a real mid-flight interpolation, never a t=0/t=1
/// short-circuit). The steady-tick cost is duration-independent — `ease`/`lerp` are
/// O(1) regardless of progress — this just keeps the K tweens alive.
pub(super) const ANIM_TWEEN_DURATION: Duration = Duration::from_secs(10);

// --- Topology short-circuit fixture (measurement 4) ------------------------

/// Cluster counts (G) for the topology short-circuit bench — the depot scenario. Two
/// points so the report shows the short-circuit staying flat (O(G log G)) while the
/// AVOIDED diff grows O(G²).
const ANIM_SHORTCIRCUIT_GROUPS: &[usize] = &[10, 100];
/// Members per stable cluster (G × this ≈ N markers; 100 × 10 = 1000, the plan's depot
/// scale of "hundreds of stable clusters among 1k markers").
pub(super) const ANIM_SHORTCIRCUIT_GROUP_SIZE: usize = 10;
/// Movers per frame — clusters whose centroid DRIFTS but whose membership is UNCHANGED (a
/// within-cluster Phase-B move). Topology stays identical, so the short-circuit fires; the
/// full O(G²) diff would run for nothing.
pub(super) const ANIM_SHORTCIRCUIT_MOVERS: usize = 20;

/// Sub-budget for the per-frame short-circuit decision (reuses the steady-tick 2.0 ms bar
/// — both are cheap per-frame work that must fit inside the marker frame budget).
pub const ANIM_SHORTCIRCUIT_P95_MS: f64 = ANIM_TICK_P95_MS;

/// One in-flight tween, bench-local mirror of the engine-private
/// `android_renderer::MoveTween` (absolute `elapsed/duration` progress model).
#[derive(Debug, Clone, Copy)]
pub(super) struct BenchTween {
    pub(super) from_z0: (f64, f64),
    pub(super) to_z0: (f64, f64),
    pub(super) start: Instant,
    pub(super) duration: Duration,
    pub(super) easing: Easing,
}

/// Eased zoom-0 world-pixel position of `tween` at `now` — a faithful copy of
/// `android_renderer::eased_z0`: absolute progress `clamp01(elapsed / duration)`
/// (zero-duration reads complete), through the SAME public `ease` + `lerp_z0`
/// primitives the shipped tween loop uses. Reconstructed here (rather than reaching
/// into the private engine fn) so the bench changes no production code.
pub(super) fn bench_eased_z0(tween: &BenchTween, now: Instant) -> (f64, f64) {
    let duration_s = tween.duration.as_secs_f32();
    let t = if duration_s > 0.0 {
        (now.saturating_duration_since(tween.start).as_secs_f32() / duration_s).clamp(0.0, 1.0)
    } else {
        1.0
    };
    lerp_z0(tween.from_z0, tween.to_z0, ease(tween.easing, t))
}

/// One steady-tick frame's cost split: the CPU-tick (lookup + eased + rel_offset) and
/// the targeted-write (the K `write_buffer` staging calls) measured separately.
#[derive(Debug, Clone, Copy)]
pub struct AnimTickSample {
    /// CPU work of `advance_animations`' `retain` closure over K tweens: K slot-map
    /// lookups + K `eased_z0` evals + K `rel_offset_z0` subtractions.
    pub cpu: Duration,
    /// The K targeted 8-byte `write_marker_slot_position` staging calls.
    pub write: Duration,
}

/// GPU-less steady-tick harness: the CPU-tick term (K slot-map lookups + K `eased_z0`
/// evals + K `rel_offset` subtractions) with NO wgpu device, so measurement 1's
/// O(K)-not-O(N) CPU claim is measurable in a headless sandbox. The targeted-write term
/// genuinely needs a queue and is reported NOT-MEASURED there.
pub struct CpuAnimTickBench {
    slot_map: HashMap<MarkerId, u32>,
    tweens: Vec<(MarkerId, BenchTween)>,
    scratch: Vec<(u32, [f32; 2])>,
    origin: (f64, f64),
}

impl CpuAnimTickBench {
    /// Build the CPU-only steady-tick scenario: an identity `id → slot` map over
    /// `0..count` and `k` in-flight tweens on the first `k` ids.
    pub fn new(count: usize, k: usize) -> Self {
        let k = k.min(count);
        let now = Instant::now();
        let tweens = (0..k as MarkerId)
            .map(|id| {
                let base = id as f64;
                (
                    id,
                    BenchTween {
                        from_z0: (base, -base),
                        to_z0: (base + 64.0, -base + 48.0),
                        start: now,
                        duration: ANIM_TWEEN_DURATION,
                        easing: Easing::EaseOut,
                    },
                )
            })
            .collect();
        Self {
            slot_map: (0..count as MarkerId).map(|id| (id, id as u32)).collect(),
            tweens,
            scratch: Vec::with_capacity(k),
            origin: (0.0, 0.0),
        }
    }

    /// Time exactly the CPU-tick over K tweens (no GPU write). Same lookup + `eased_z0`
    /// + `rel_offset` work as [`MarkerBench::timed_anim_tick`]'s CPU bracket.
    pub fn timed_cpu_tick(&mut self) -> Duration {
        let now = Instant::now();
        let origin = self.origin;
        self.scratch.clear();
        let start = Instant::now();
        for (id, tween) in &self.tweens {
            let slot = *self.slot_map.get(id).expect("tween id must own a slot");
            let pos = bench_eased_z0(tween, now);
            let rel = [(pos.0 - origin.0) as f32, (pos.1 - origin.1) as f32];
            self.scratch.push((slot, rel));
        }
        let elapsed = start.elapsed();
        std::hint::black_box(&self.scratch);
        elapsed
    }
}

/// One steady-tick workload's measured outcome (per N). `write_*` / `tick_*` are `None`
/// on the headless CPU-only run (no GPU queue).
#[derive(Debug, Clone)]
pub struct AnimTickOutcome {
    pub count: usize,
    pub k: usize,
    pub cpu_p95: Duration,
    pub cpu_p99: Duration,
    pub write_p95: Option<Duration>,
    pub write_p99: Option<Duration>,
    /// Full tick = CPU + write per frame (the 2.0 ms bar's workload). `None` headless.
    pub tick_p95: Option<Duration>,
    pub tick_p99: Option<Duration>,
    pub sample_count: usize,
}

/// Assemble an [`AnimTickOutcome`] from raw per-frame samples. `write` is `None` on the
/// headless run; the full-tick vector (per-frame `cpu + write`) is computed BEFORE the
/// percentile sort so the index pairing survives.
pub fn anim_tick_outcome(
    count: usize,
    k: usize,
    cpu: Vec<Duration>,
    write: Option<Vec<Duration>>,
) -> AnimTickOutcome {
    let sample_count = cpu.len();
    let tick: Option<Vec<Duration>> = write
        .as_ref()
        .map(|w| cpu.iter().zip(w.iter()).map(|(c, x)| *c + *x).collect());
    let mut cpu_sorted = cpu;
    let cpu_p95 = percentile(&mut cpu_sorted, 95.0);
    let cpu_p99 = percentile(&mut cpu_sorted, 99.0);
    let opt_pctiles = |s: Option<Vec<Duration>>| match s {
        Some(mut v) => (
            Some(percentile(&mut v, 95.0)),
            Some(percentile(&mut v, 99.0)),
        ),
        None => (None, None),
    };
    let (write_p95, write_p99) = opt_pctiles(write);
    let (tick_p95, tick_p99) = opt_pctiles(tick);
    AnimTickOutcome {
        count,
        k,
        cpu_p95,
        cpu_p99,
        write_p95,
        write_p99,
        tick_p95,
        tick_p99,
        sample_count,
    }
}

/// Measured outcome of the snapshot-overhead bench (measurement 3).
#[derive(Debug, Clone)]
pub struct AnimSnapshotOutcome {
    pub count: usize,
    /// Total multi-member groups snapshotted when enabled (proves cost is O(clusters)).
    pub group_count: usize,
    /// Phase-B baseline rebuild p95 (`config.enabled == false`, no snapshot).
    pub disabled_p95: Duration,
    pub disabled_p99: Duration,
    /// Rebuild p95 with animations enabled (per-layer snapshot built).
    pub enabled_p95: Duration,
    pub enabled_p99: Duration,
    pub sample_count: usize,
}

impl AnimSnapshotOutcome {
    /// The added snapshot cost = enabled p95 − disabled p95 (clamped ≥ 0). This is the
    /// O(clusters) grouping-snapshot construction the disabled path skips entirely.
    pub fn delta_p95_ms(&self) -> f64 {
        (ms(self.enabled_p95) - ms(self.disabled_p95)).max(0.0)
    }
}

/// Run the snapshot-overhead bench (measurement 3): time the full
/// `build_marker_instances` rebuild at N = [`ANIM_SNAPSHOT_COUNT`] on a clustering-
/// enabled layer, once with animations DISABLED (Phase-B baseline, no grouping
/// snapshot) and once ENABLED (per-layer snapshot built), and report the delta. Pure
/// CPU — the rebuild is the measured cost; no GPU adapter required.
pub fn run_anim_snapshot_bench() -> AnimSnapshotOutcome {
    let count = ANIM_SNAPSHOT_COUNT;
    let mut state = RenderState::new();
    if let Ok(viewport) = RenderViewport::new(VIEWPORT_W, VIEWPORT_H, 1.0) {
        let _ = state.set_viewport(viewport);
    }
    let _ = state.set_camera(camera_at(0));
    install_clustered_markers(&mut state, count, Distribution::Spread);
    let origin = GeoPoint::new(BOX_CENTER_LAT, BOX_CENTER_LON)
        .ok()
        .and_then(|c| MapProjection::WebMercator.project_to_world_pixels(c, 0).ok())
        .unwrap_or((0.0, 0.0));

    // Group count from one enabled build (the snapshot the diff would consume).
    let group_count = build_marker_instances(&state, origin, &ANIM_ENABLED_CONFIG)
        .groupings
        .as_ref()
        .map(|g| g.iter().map(|l| l.groups.len()).sum())
        .unwrap_or(0);

    let (disabled_p95, disabled_p99, sample_count) =
        measure_build_p95(&state, origin, &BENCH_ANIM_CONFIG);
    let (enabled_p95, enabled_p99, _) = measure_build_p95(&state, origin, &ANIM_ENABLED_CONFIG);

    eprintln!(
        "marker_pass[anim-snapshot]: N={count} ({group_count} groups) → disabled p95 {:.4} ms, \
         enabled p95 {:.4} ms, delta {:.4} ms ({sample_count} samples)",
        ms(disabled_p95),
        ms(enabled_p95),
        (ms(enabled_p95) - ms(disabled_p95)).max(0.0),
    );
    AnimSnapshotOutcome {
        count,
        group_count,
        disabled_p95,
        disabled_p99,
        enabled_p95,
        enabled_p99,
        sample_count,
    }
}

/// Manual p95/p99 of the `build_marker_instances` CPU rebuild under `config`.
fn measure_build_p95(
    state: &RenderState,
    origin: (f64, f64),
    config: &ClusterAnimationConfig,
) -> (Duration, Duration, usize) {
    for _ in 0..DEFAULT_WARMUP_FRAMES {
        std::hint::black_box(build_marker_instances(state, origin, config).instances.len());
    }
    let mut samples = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
    while samples.len() < DEFAULT_MEASURED_FRAMES {
        let start = Instant::now();
        let out = build_marker_instances(state, origin, config);
        let elapsed = start.elapsed();
        std::hint::black_box(out.instances.len());
        samples.push(elapsed);
    }
    let sample_count = samples.len();
    let p95 = percentile(&mut samples, 95.0);
    let p99 = percentile(&mut samples, 99.0);
    (p95, p99, sample_count)
}

/// Measured outcome of the topology short-circuit bench (measurement 4).
#[derive(Debug, Clone)]
pub struct AnimShortCircuitOutcome {
    /// Number of stable clusters (G) in the fixture.
    pub groups: usize,
    /// Total markers (G × group size).
    pub marker_count: usize,
    /// p95/p99 of the per-frame short-circuit decision (`groupings_topologically_equal`).
    pub shortcircuit_p95: Duration,
    pub shortcircuit_p99: Duration,
    /// p95 of the full `diff_transitions` on the SAME fixture — the O(G²) work the
    /// short-circuit avoids on a stable-topology (depot) frame.
    pub avoided_diff_p95: Duration,
    pub sample_count: usize,
    /// Sanity flag: the short-circuit actually fired (topology detected equal).
    pub short_circuited: bool,
}

/// Build the topology short-circuit fixture: `groups` stable clusters of
/// [`ANIM_SHORTCIRCUIT_GROUP_SIZE`] members each. `next` has the SAME member sets as
/// `prev` (topology unchanged) — the first [`ANIM_SHORTCIRCUIT_MOVERS`] clusters have a
/// DRIFTED centroid (a within-cluster Phase-B move), which the fingerprint (member-set
/// only) ignores, so `groupings_topologically_equal` returns `true`.
pub(super) fn build_shortcircuit_fixture(groups: usize) -> (Vec<LayerGrouping>, Vec<LayerGrouping>) {
    let mut prev = Vec::with_capacity(groups);
    let mut next = Vec::with_capacity(groups);
    for g in 0..groups {
        let base = (g * ANIM_SHORTCIRCUIT_GROUP_SIZE) as MarkerId;
        let member_ids: Vec<MarkerId> = (0..ANIM_SHORTCIRCUIT_GROUP_SIZE as MarkerId)
            .map(|i| base + i)
            .collect();
        let centroid = (g as f64 * 100.0, 0.0);
        let fp = topology_fingerprint(&member_ids);
        prev.push(GroupSnapshot {
            member_ids: member_ids.clone(),
            centroid_z0: centroid,
            topology_fingerprint: fp,
        });
        // Movers: the first MOVERS clusters drift their centroid (members unchanged).
        let drift = if g < ANIM_SHORTCIRCUIT_MOVERS {
            (3.0, -2.0)
        } else {
            (0.0, 0.0)
        };
        next.push(GroupSnapshot {
            member_ids: member_ids.clone(),
            centroid_z0: (centroid.0 + drift.0, centroid.1 + drift.1),
            topology_fingerprint: fp,
        });
    }
    (
        vec![LayerGrouping {
            layer_idx: 0,
            groups: prev,
        }],
        vec![LayerGrouping {
            layer_idx: 0,
            groups: next,
        }],
    )
}

/// Run the topology short-circuit bench (measurement 4): for each G in
/// [`ANIM_SHORTCIRCUIT_GROUPS`], time the per-frame `groupings_topologically_equal`
/// decision on a stable-topology depot frame and, for contrast, the full
/// `diff_transitions` it replaces. Pure CPU — runs on ANY machine.
pub fn run_anim_shortcircuit_bench() -> Vec<AnimShortCircuitOutcome> {
    let mut outcomes = Vec::new();
    for &groups in ANIM_SHORTCIRCUIT_GROUPS {
        let (prev, next) = build_shortcircuit_fixture(groups);
        let marker_count = groups * ANIM_SHORTCIRCUIT_GROUP_SIZE;
        let short_circuited = groupings_topologically_equal(&prev, &next);
        let empty: HashMap<MarkerId, (f64, f64)> = HashMap::new();

        for _ in 0..DEFAULT_WARMUP_FRAMES {
            std::hint::black_box(groupings_topologically_equal(&prev, &next));
        }
        let mut sc = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
        while sc.len() < DEFAULT_MEASURED_FRAMES {
            let start = Instant::now();
            let eq = groupings_topologically_equal(&prev, &next);
            let elapsed = start.elapsed();
            std::hint::black_box(eq);
            sc.push(elapsed);
        }
        // The AVOIDED full-diff cost on the same fixture (its O(G²) `best_match` overlap
        // scan is the work skipped — the emitted transition set is empty either way).
        let mut df = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
        while df.len() < DEFAULT_MEASURED_FRAMES {
            let start = Instant::now();
            let out = diff_transitions(&prev, &next, &empty);
            let elapsed = start.elapsed();
            std::hint::black_box(out.len());
            df.push(elapsed);
        }
        let sample_count = sc.len();
        let shortcircuit_p95 = percentile(&mut sc, 95.0);
        let shortcircuit_p99 = percentile(&mut sc, 99.0);
        let avoided_diff_p95 = percentile(&mut df, 95.0);
        eprintln!(
            "marker_pass[anim-shortcircuit]: G={groups} N={marker_count} → short-circuit p95 \
             {:.4} ms / p99 {:.4} ms (avoided diff p95 {:.4} ms), fired={short_circuited} \
             ({sample_count} samples)",
            ms(shortcircuit_p95),
            ms(shortcircuit_p99),
            ms(avoided_diff_p95),
        );
        outcomes.push(AnimShortCircuitOutcome {
            groups,
            marker_count,
            shortcircuit_p95,
            shortcircuit_p99,
            avoided_diff_p95,
            sample_count,
            short_circuited,
        });
    }
    outcomes
}
