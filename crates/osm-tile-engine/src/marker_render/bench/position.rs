//! AC-13 continuous-position-update bench: the GPU-less CPU-rebuild harness and
//! the workload table it is driven with.

use std::time::{Duration, Instant};

use crate::marker_render::build_marker_instances;
use osm_renderer::{GeoPoint, MapProjection, MarkerId, RenderState, RenderViewport};

use super::config::{BENCH_ANIM_CONFIG, BOX_CENTER_LAT, BOX_CENTER_LON, Distribution, VIEWPORT_H, VIEWPORT_W};
use super::fixtures::{apply_position_drift, camera_at, install_clustered_markers};

/// GPU-less AC-13 harness: owns just a [`RenderState`] (no wgpu device) so the
/// **CPU-build + cluster** term — the primary AC-13 gate metric — is measurable in
/// a headless sandbox where [`MarkerBench::create`] finds no adapter. It runs the
/// same [`build_marker_instances`] rebuild the shipped path runs, driven by the
/// same [`MarkerStore::set_positions`] mutator; only the upload + GPU pass (which
/// genuinely need a device) are unavailable and reported as NOT-MEASURED. Like
/// [`MarkerBench::timed_frame_position_update`], the per-mover
/// `arm_marker_rebase_if_far` projection is also excluded — see that method's note
/// (100%-move stress rows are a lower bound; the ship-gate row is unaffected).
pub struct CpuPositionBench {
    state: RenderState,
    origin_z0: (f64, f64),
    movers: Vec<MarkerId>,
}

impl CpuPositionBench {
    /// Build the CPU-only scenario: a clustering layer over `count` markers with
    /// the first `movers` drifted each frame.
    pub fn new(count: usize, movers: usize, distribution: Distribution) -> Self {
        let mut state = RenderState::new();
        // A viewport + camera must exist for `build_marker_instances`' zoom/filter
        // gates; a headless CPU run needs no GPU surface behind them.
        if let Ok(viewport) = RenderViewport::new(VIEWPORT_W, VIEWPORT_H, 1.0) {
            let _ = state.set_viewport(viewport);
        }
        let _ = state.set_camera(camera_at(0));
        install_clustered_markers(&mut state, count, distribution);
        let origin_z0 = GeoPoint::new(BOX_CENTER_LAT, BOX_CENTER_LON)
            .ok()
            .and_then(|c| MapProjection::WebMercator.project_to_world_pixels(c, 0).ok())
            .unwrap_or((0.0, 0.0));
        Self {
            state,
            origin_z0,
            movers: (0..movers.min(count) as MarkerId).collect(),
        }
    }

    /// Drift the movers (real batch mutator) then time exactly the CPU rebuild
    /// (`build_marker_instances`). Same operation the shipped Conservative path runs
    /// per frame; see [`MarkerBench::timed_frame_position_update`] for the equivalence.
    pub fn timed_cpu_build(&mut self) -> Duration {
        apply_position_drift(&mut self.state, &self.movers);
        let start = Instant::now();
        let instances = build_marker_instances(&self.state, self.origin_z0, &BENCH_ANIM_CONFIG).instances;
        let elapsed = start.elapsed();
        // Keep the rebuild from being optimized away.
        std::hint::black_box(instances.len());
        elapsed
    }
}

/// One AC-13 position-update workload.
#[derive(Debug, Clone, Copy)]
pub struct PositionWorkload {
    pub label: &'static str,
    pub count: usize,
    pub movers: usize,
    /// True for the single release-gating workload (1k, ~tens of movers).
    pub is_ship_gate: bool,
    pub distribution: Distribution,
}

/// AC-13 workloads: the ship-gate (1k / 20 movers) plus informational stress points
/// (N=10k, and 100%-moving at both N). Only the ship-gate is a release gate.
pub const POSITION_WORKLOADS: &[PositionWorkload] = &[
    PositionWorkload {
        label: "ship_gate_1k_20movers",
        count: 1_000,
        movers: 20,
        is_ship_gate: true,
        distribution: Distribution::Spread,
    },
    PositionWorkload {
        label: "stress_10k_20movers",
        count: 10_000,
        movers: 20,
        is_ship_gate: false,
        distribution: Distribution::Spread,
    },
    PositionWorkload {
        label: "stress_1k_100pct",
        count: 1_000,
        movers: 1_000,
        is_ship_gate: false,
        distribution: Distribution::Spread,
    },
    PositionWorkload {
        label: "stress_10k_100pct",
        count: 10_000,
        movers: 10_000,
        is_ship_gate: false,
        distribution: Distribution::Spread,
    },
];

/// A-priori AC-13 ship-gate bar (spec): ship-gate CPU-build + cluster p95 ≤ 6.0 ms
/// (= `CLUSTER_CPU_BUDGET_MS` 4.0 + ~2.0 ms build/upload/GPU), inside the 16 ms
/// fused frame. Set before the bench ran; loosening it needs explicit sign-off.
pub const POSITION_SHIP_GATE_P95_MS: f64 = 6.0;

/// One AC-13 workload's measured outcome. Upload / GPU-pass are `None` when no GPU
/// adapter was present (headless CPU-build-only run).
#[derive(Debug, Clone)]
pub struct PositionOutcome {
    pub workload: PositionWorkload,
    pub cpu_build_p95: Duration,
    pub cpu_build_p99: Duration,
    pub upload_p95: Option<Duration>,
    pub upload_p99: Option<Duration>,
    pub gpu_pass_p95: Option<Duration>,
    pub gpu_pass_p99: Option<Duration>,
    pub sample_count: usize,
}
