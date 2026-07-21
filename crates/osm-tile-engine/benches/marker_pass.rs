//! AC-6 benchmark: added marker-pass cost at 1k / 10k default-point markers.
//!
//! `harness = false` — this file owns `main`. criterion is used only as the
//! warm-up/repeat driver (`iter_custom`); the gating **p95 is computed manually**
//! from the sorted per-frame sample vector (criterion's mean/median is not the
//! acceptance statistic). All GPU work lives in the library harness
//! (`osm_tile_engine::marker_bench`) so this binary stays thin and the engine's
//! GPU internals stay private.
//!
//! Run: `cargo bench -p osm-tile-engine --features desktop`
//!
//! On a machine with a wgpu adapter it renders offscreen, measures each scenario,
//! and (re)writes the committed artifact `docs/plans/marker-phase0/benchmark-
//! results.md` with the p95 numbers + reference-machine spec + timing method. On a
//! GPU-less sandbox it writes a NOT-MEASURED artifact instead of failing.

use std::cell::RefCell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::Criterion;
use osm_renderer::{ClusterAlgorithm, ClusterParams, cluster};
use osm_tile_engine::marker_bench::{
    self, CLUSTER_RADIUS_PX, ClusterCpuOutcome, ClusterFixture, DEFAULT_MEASURED_FRAMES,
    DEFAULT_WARMUP_FRAMES, Distribution, InFrameOutcome, MarkerBench, SCENARIOS, ScenarioOutcome,
};

fn write_artifact(contents: &str) {
    let path = marker_bench::artifact_path();
    match std::fs::write(&path, contents) {
        Ok(()) => eprintln!("marker_pass: wrote {}", path.display()),
        Err(error) => eprintln!("marker_pass: failed to write {}: {error}", path.display()),
    }
}

/// AC-18 part (1): the CPU-only `clustering::cluster` recompute bench. Runs on ANY
/// machine — NO GPU adapter needed — so it is executed BEFORE the GPU path so the
/// numbers are produced even in a headless sandbox. Manual p95 over wall-clock
/// `Instant` samples (Radial, 1k + 10k, uniform + adversarial-dense).
fn run_cpu_cluster_bench() -> Vec<ClusterCpuOutcome> {
    let params = ClusterParams {
        radius_px: CLUSTER_RADIUS_PX,
        min_points: 2,
        algorithm: ClusterAlgorithm::Radial,
    };
    let mut outcomes = Vec::new();
    for fixture in [
        ClusterFixture::Uniform,
        ClusterFixture::AdversarialDense,
        ClusterFixture::AdjacentDenseGrid,
    ] {
        for &count in &[1_000usize, 10_000] {
            let points = fixture.points(count);

            // Warm-up recomputes (caches/branch predictors), discarded.
            for _ in 0..DEFAULT_WARMUP_FRAMES {
                black_box(cluster(black_box(&points), &params));
            }

            let mut samples = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
            while samples.len() < DEFAULT_MEASURED_FRAMES {
                let start = Instant::now();
                let groups = cluster(&points, &params);
                let elapsed = start.elapsed();
                black_box(groups);
                samples.push(elapsed);
            }
            let sample_count = samples.len();
            let p95 = marker_bench::percentile(&mut samples, 95.0);
            eprintln!(
                "marker_pass[cpu-cluster]: {} {count} → p95 {:.4} ms ({sample_count} samples)",
                fixture.label(),
                p95.as_secs_f64() * 1000.0,
            );
            outcomes.push(ClusterCpuOutcome {
                fixture,
                count,
                p95,
                sample_count,
            });
        }
    }
    outcomes
}

/// AC-18 part (2): time the FULL clustering recompute in-frame (build + upload +
/// render) on a clustering-enabled layer over 10k markers. GPU-only.
fn run_inframe_cluster_bench(bench: &mut MarkerBench) -> InFrameOutcome {
    let count = 10_000usize;
    let distribution = Distribution::Spread;
    bench.prepare_clustered(count, distribution);

    for _ in 0..DEFAULT_WARMUP_FRAMES {
        bench.timed_frame_recompute();
    }
    let mut samples = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
    while samples.len() < DEFAULT_MEASURED_FRAMES {
        samples.push(bench.timed_frame_recompute());
    }
    let sample_count = samples.len();
    let p95 = marker_bench::percentile(&mut samples, 95.0);
    eprintln!(
        "marker_pass[inframe-cluster]: {count} → p95 {:.4} ms ({sample_count} samples)",
        p95.as_secs_f64() * 1000.0,
    );
    InFrameOutcome {
        count,
        distribution,
        p95,
        sample_count,
    }
}

fn main() {
    // Part (1) — CPU clustering recompute. Independent of any GPU adapter, so it
    // runs first and its numbers are recorded even when `MarkerBench::create()`
    // finds no adapter below.
    let cpu_outcomes = run_cpu_cluster_bench();

    let Some(mut bench) = MarkerBench::create() else {
        // No adapter (headless sandbox): record the AC-6 methodology + the CPU
        // clustering numbers we DID measure; never fake the GPU numbers.
        let mut contents = marker_bench::render_not_measured();
        contents.push_str(&marker_bench::render_cluster_section(&cpu_outcomes, None));
        write_artifact(&contents);
        eprintln!(
            "marker_pass: no GPU adapter — wrote NOT-MEASURED AC-6 artifact + CPU clustering numbers"
        );
        return;
    };

    let machine = bench.machine();
    let timing = bench.timing_method();
    eprintln!(
        "marker_pass: GPU={} backend={} timing={}",
        machine.gpu,
        machine.backend,
        timing.label()
    );

    // criterion is only the harness. We run our own ≥100-frame warm-up per
    // scenario, so keep criterion's warm-up short; measurement time bounds how many
    // extra measured frames it collects (all fed into the manual p95).
    let mut criterion = Criterion::default()
        .configure_from_args()
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_secs(2));

    let mut outcomes: Vec<ScenarioOutcome> = Vec::new();
    for &scenario in SCENARIOS {
        bench.prepare(scenario);

        // Discarded warm-up frames (spec: ≥100) — populate driver/pipeline caches.
        for _ in 0..DEFAULT_WARMUP_FRAMES {
            bench.timed_frame();
        }

        // Collect raw per-frame durations out-of-band for the manual p95.
        let samples = RefCell::new(Vec::<Duration>::new());
        if scenario.count == 0 {
            // The 0-marker baseline is only the `added-cost` subtrahend, not a
            // reported benchmark. Its empty GPU pass measures ~0 ns, which trips
            // criterion's "zero time per iteration" analysis error — so collect its
            // samples directly rather than through `bench_function`.
            let mut collected = samples.borrow_mut();
            while collected.len() < DEFAULT_MEASURED_FRAMES {
                collected.push(bench.timed_frame());
            }
        } else {
            criterion.bench_function(scenario.label, |b| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let frame = bench.timed_frame();
                        samples.borrow_mut().push(frame);
                        total += frame;
                    }
                    total
                });
            });

            // Guarantee ≥200 measured samples for the p95 even if criterion
            // collected fewer (all frames here are post-warm-up).
            while samples.borrow().len() < DEFAULT_MEASURED_FRAMES {
                let frame = bench.timed_frame();
                samples.borrow_mut().push(frame);
            }
        }

        let mut collected = samples.into_inner();
        let sample_count = collected.len();
        let p95 = marker_bench::percentile(&mut collected, 95.0);
        outcomes.push(ScenarioOutcome {
            scenario,
            p95,
            sample_count,
        });
    }

    criterion.final_summary();

    // Part (2) — in-frame recompute (GPU present here).
    let inframe = run_inframe_cluster_bench(&mut bench);

    // Phase-0 AC-6 report + appended Phase-2 clustering (CPU recompute + in-frame).
    let mut contents =
        marker_bench::render_report(&machine, timing, &outcomes, DEFAULT_WARMUP_FRAMES);
    contents.push_str(&marker_bench::render_cluster_section(
        &cpu_outcomes,
        Some(&inframe),
    ));
    write_artifact(&contents);
}
