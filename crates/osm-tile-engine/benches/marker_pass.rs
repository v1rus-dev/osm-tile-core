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
use std::time::Duration;

use criterion::Criterion;
use osm_tile_engine::marker_bench::{
    self, DEFAULT_MEASURED_FRAMES, DEFAULT_WARMUP_FRAMES, MarkerBench, SCENARIOS, ScenarioOutcome,
};

fn write_artifact(contents: &str) {
    let path = marker_bench::artifact_path();
    match std::fs::write(&path, contents) {
        Ok(()) => eprintln!("marker_pass: wrote {}", path.display()),
        Err(error) => eprintln!("marker_pass: failed to write {}: {error}", path.display()),
    }
}

fn main() {
    let Some(mut bench) = MarkerBench::create() else {
        // No adapter (headless sandbox): record the methodology, never fake numbers.
        write_artifact(&marker_bench::render_not_measured());
        eprintln!("marker_pass: no GPU adapter available — wrote NOT-MEASURED artifact");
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

    write_artifact(&marker_bench::render_report(
        &machine,
        timing,
        &outcomes,
        DEFAULT_WARMUP_FRAMES,
    ));
}
