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
use std::path::PathBuf;
use std::time::{Duration, Instant};

use criterion::Criterion;
use osm_renderer::{ClusterAlgorithm, ClusterParams, cluster};
use osm_tile_engine::marker_bench::{
    self, ANIM_TICK_COUNTS, ANIM_TICK_K, AnimTickOutcome, COALESCED_BREAK_APART_COUNTS,
    CLUSTER_RADIUS_PX, ClusterCpuOutcome, ClusterFixture, CpuAnimTickBench, CpuPositionBench,
    DEFAULT_MEASURED_FRAMES, DEFAULT_WARMUP_FRAMES, Distribution, InFrameOutcome, MarkerBench,
    POSITION_WORKLOADS, PositionOutcome, PositionWorkload, SCENARIOS, ScenarioOutcome,
};

/// Write `contents` to `path`, creating the parent dir if needed (some artifact
/// dirs, e.g. `docs/plans/live-clustering/`, may not exist yet). `create_dir_all`
/// on an already-existing dir is a no-op, so it is always safe to run.
fn write_to(path: PathBuf, contents: &str) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(&path, contents) {
        Ok(()) => eprintln!("marker_pass: wrote {}", path.display()),
        Err(error) => eprintln!("marker_pass: failed to write {}: {error}", path.display()),
    }
}

fn write_artifact(contents: &str) {
    write_to(marker_bench::artifact_path(), contents);
}

fn write_position_artifact(contents: &str) {
    write_to(marker_bench::position_artifact_path(), contents);
}

fn write_animation_artifact(contents: &str) {
    write_to(marker_bench::animation_artifact_path(), contents);
}

/// T-7 measurement 1 (GPU present): the steady animation tick over K fixed tweens at
/// each N in `ANIM_TICK_COUNTS`, full CPU-tick + targeted-write split.
fn run_anim_tick_gpu(bench: &mut MarkerBench) -> Vec<AnimTickOutcome> {
    let mut outcomes = Vec::new();
    for &count in ANIM_TICK_COUNTS {
        bench.prepare_anim_tick(count, ANIM_TICK_K);
        for _ in 0..DEFAULT_WARMUP_FRAMES {
            bench.timed_anim_tick();
        }
        let (mut cpu, mut write) = (
            Vec::with_capacity(DEFAULT_MEASURED_FRAMES),
            Vec::with_capacity(DEFAULT_MEASURED_FRAMES),
        );
        while cpu.len() < DEFAULT_MEASURED_FRAMES {
            let s = bench.timed_anim_tick();
            cpu.push(s.cpu);
            write.push(s.write);
        }
        let o = marker_bench::anim_tick_outcome(count, ANIM_TICK_K, cpu, Some(write));
        eprintln!(
            "marker_pass[anim-tick]: N={count} K={ANIM_TICK_K} → cpu p95 {:.4} ms / write p95 {} / \
             full-tick p95 {}",
            o.cpu_p95.as_secs_f64() * 1000.0,
            o.write_p95.map_or("n/a".into(), |d| format!("{:.4} ms", d.as_secs_f64() * 1000.0)),
            o.tick_p95.map_or("n/a".into(), |d| format!("{:.4} ms", d.as_secs_f64() * 1000.0)),
        );
        outcomes.push(o);
    }
    outcomes
}

/// Hitch regression guard (GPU present): the K=N break-apart — a whole large cluster
/// de-clustering with EVERY tween active in one frame — measured with the shipped
/// coalesced write path (`timed_anim_tick_coalesced`, one `write_buffer`/frame). Unlike
/// [`run_anim_tick_gpu`] (K fixed at 50) this scales K to N, the workload the original
/// bench missed and the ~1 FPS hitch lived in.
fn run_coalesced_break_apart_gpu(bench: &mut MarkerBench) -> Vec<AnimTickOutcome> {
    let mut outcomes = Vec::new();
    for &count in COALESCED_BREAK_APART_COUNTS {
        bench.prepare_anim_tick(count, count);
        for _ in 0..DEFAULT_WARMUP_FRAMES {
            bench.timed_anim_tick_coalesced();
        }
        let (mut cpu, mut write) = (
            Vec::with_capacity(DEFAULT_MEASURED_FRAMES),
            Vec::with_capacity(DEFAULT_MEASURED_FRAMES),
        );
        while cpu.len() < DEFAULT_MEASURED_FRAMES {
            let s = bench.timed_anim_tick_coalesced();
            cpu.push(s.cpu);
            write.push(s.write);
        }
        let o = marker_bench::anim_tick_outcome(count, count, cpu, Some(write));
        eprintln!(
            "marker_pass[break-apart]: K=N={count} → cpu p95 {:.4} ms / write p95 {} / \
             full-tick p95 {} (coalesced, 1 write/frame)",
            o.cpu_p95.as_secs_f64() * 1000.0,
            o.write_p95.map_or("n/a".into(), |d| format!("{:.4} ms", d.as_secs_f64() * 1000.0)),
            o.tick_p95.map_or("n/a".into(), |d| format!("{:.4} ms", d.as_secs_f64() * 1000.0)),
        );
        outcomes.push(o);
    }
    outcomes
}

/// T-7 measurement 1 (headless): the CPU-tick term only (targeted-write NOT-MEASURED
/// without a GPU queue) at each N.
fn run_anim_tick_cpu() -> Vec<AnimTickOutcome> {
    let mut outcomes = Vec::new();
    for &count in ANIM_TICK_COUNTS {
        let mut b = CpuAnimTickBench::new(count, ANIM_TICK_K);
        for _ in 0..DEFAULT_WARMUP_FRAMES {
            b.timed_cpu_tick();
        }
        let mut cpu = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
        while cpu.len() < DEFAULT_MEASURED_FRAMES {
            cpu.push(b.timed_cpu_tick());
        }
        outcomes.push(marker_bench::anim_tick_outcome(count, ANIM_TICK_K, cpu, None));
    }
    outcomes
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

/// AC-13 (blocking bench-gate): the Conservative continuous-position-update path.
/// GPU present → full CPU-build / upload / GPU-pass p95+p99 breakdown, all three
/// from the same measured frames via `timed_frame_position_update`.
fn run_position_bench_gpu(bench: &mut MarkerBench) -> Vec<PositionOutcome> {
    let mut outcomes = Vec::new();
    for &w in POSITION_WORKLOADS {
        bench.prepare_position(w.count, w.movers, w.distribution);
        for _ in 0..DEFAULT_WARMUP_FRAMES {
            bench.timed_frame_position_update();
        }
        let (mut cpu, mut upload, mut gpu) = (
            Vec::with_capacity(DEFAULT_MEASURED_FRAMES),
            Vec::with_capacity(DEFAULT_MEASURED_FRAMES),
            Vec::with_capacity(DEFAULT_MEASURED_FRAMES),
        );
        while cpu.len() < DEFAULT_MEASURED_FRAMES {
            let f = bench.timed_frame_position_update();
            cpu.push(f.cpu_build);
            upload.push(f.upload);
            gpu.push(f.gpu_pass);
        }
        outcomes.push(position_outcome(w, cpu, Some(upload), Some(gpu)));
    }
    outcomes
}

/// Headless (no adapter): measure only the CPU-build + cluster term — the primary
/// AC-13 gate metric — via the GPU-less `CpuPositionBench`. Upload / GPU-pass stay
/// `None` (NOT-MEASURED), never invented.
fn run_position_bench_cpu() -> Vec<PositionOutcome> {
    let mut outcomes = Vec::new();
    for &w in POSITION_WORKLOADS {
        let mut cpu_bench = CpuPositionBench::new(w.count, w.movers, w.distribution);
        for _ in 0..DEFAULT_WARMUP_FRAMES {
            cpu_bench.timed_cpu_build();
        }
        let mut cpu = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
        while cpu.len() < DEFAULT_MEASURED_FRAMES {
            cpu.push(cpu_bench.timed_cpu_build());
        }
        outcomes.push(position_outcome(w, cpu, None, None));
    }
    outcomes
}

/// Assemble a `PositionOutcome` (p95 + p99 per stage) from raw per-frame samples.
fn position_outcome(
    workload: PositionWorkload,
    mut cpu: Vec<Duration>,
    upload: Option<Vec<Duration>>,
    gpu: Option<Vec<Duration>>,
) -> PositionOutcome {
    let sample_count = cpu.len();
    let cpu_build_p95 = marker_bench::percentile(&mut cpu, 95.0);
    let cpu_build_p99 = marker_bench::percentile(&mut cpu, 99.0);
    let (upload_p95, upload_p99) = pctiles(upload);
    let (gpu_pass_p95, gpu_pass_p99) = pctiles(gpu);
    eprintln!(
        "marker_pass[position]: {} (N={}, movers={}) → cpu-build p95 {:.4} ms / p99 {:.4} ms ({sample_count} samples)",
        workload.label,
        workload.count,
        workload.movers,
        cpu_build_p95.as_secs_f64() * 1000.0,
        cpu_build_p99.as_secs_f64() * 1000.0,
    );
    PositionOutcome {
        workload,
        cpu_build_p95,
        cpu_build_p99,
        upload_p95,
        upload_p99,
        gpu_pass_p95,
        gpu_pass_p99,
        sample_count,
    }
}

/// (p95, p99) of an optional sample vector — `(None, None)` when NOT-MEASURED.
fn pctiles(samples: Option<Vec<Duration>>) -> (Option<Duration>, Option<Duration>) {
    match samples {
        Some(mut s) => (
            Some(marker_bench::percentile(&mut s, 95.0)),
            Some(marker_bench::percentile(&mut s, 99.0)),
        ),
        None => (None, None),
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

        // AC-13 gate metric is CPU-build + cluster, measurable without a GPU: run
        // the CPU-only position bench and write its artifact (upload/GPU NOT-MEASURED).
        let position = run_position_bench_cpu();
        write_position_artifact(&marker_bench::render_position_report(
            None,
            None,
            &position,
            DEFAULT_WARMUP_FRAMES,
        ));

        // T-7 (headless): CPU-tick + transition-diff + snapshot-overhead all run without
        // a GPU; only the steady-tick targeted-write term is NOT-MEASURED.
        let anim_tick = run_anim_tick_cpu();
        let anim_diff = marker_bench::run_anim_diff_bench();
        let anim_snapshot = marker_bench::run_anim_snapshot_bench();
        let anim_shortcircuit = marker_bench::run_anim_shortcircuit_bench();
        write_animation_artifact(&marker_bench::render_animation_report(
            None,
            None,
            &anim_tick,
            &anim_diff,
            &anim_snapshot,
            &anim_shortcircuit,
            DEFAULT_WARMUP_FRAMES,
        ));

        eprintln!(
            "marker_pass: no GPU adapter — wrote NOT-MEASURED AC-6 artifact + CPU clustering + \
             AC-13 CPU-build + T-7 CPU-tick/diff/snapshot/short-circuit numbers"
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

    // AC-13 — Conservative position-update bench (full CPU/upload/GPU breakdown).
    let position = run_position_bench_gpu(&mut bench);
    write_position_artifact(&marker_bench::render_position_report(
        Some(&machine),
        Some(timing),
        &position,
        DEFAULT_WARMUP_FRAMES,
    ));

    // T-7 — Phase C animation benches: steady tick (K-fixed / N-varying) +
    // one-time transition-diff + snapshot-overhead.
    let anim_tick = run_anim_tick_gpu(&mut bench);
    let anim_diff = marker_bench::run_anim_diff_bench();
    let anim_snapshot = marker_bench::run_anim_snapshot_bench();
    let anim_shortcircuit = marker_bench::run_anim_shortcircuit_bench();
    // Hitch regression guard: the K=N coalesced break-apart, appended as section (5).
    let break_apart = run_coalesced_break_apart_gpu(&mut bench);
    let mut animation = marker_bench::render_animation_report(
        Some(&machine),
        Some(timing),
        &anim_tick,
        &anim_diff,
        &anim_snapshot,
        &anim_shortcircuit,
        DEFAULT_WARMUP_FRAMES,
    );
    animation.push_str(&marker_bench::render_coalesced_break_apart_section(&break_apart));
    write_animation_artifact(&animation);
}
