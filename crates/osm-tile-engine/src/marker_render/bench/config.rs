//! Bench-wide constants, tuning configs and the public scenario/machine types.

use osm_renderer::{ClusterAnimationConfig, Easing};

/// The bench measures the Phase-B (pre-animation) rebuild cost, so it drives
/// `build_marker_instances` with animations DISABLED — no grouping snapshot is built,
/// keeping the measured path identical to the shipped Conservative rebuild.
pub(super) const BENCH_ANIM_CONFIG: ClusterAnimationConfig = ClusterAnimationConfig {
    enabled: false,
    duration_ms: 250,
    easing: Easing::EaseOut,
};

/// Animations-ENABLED config (the shipped `Default`) used by the T-7 snapshot-overhead
/// bench: it drives `build_marker_instances` down the path that ALSO builds the
/// per-layer grouping snapshot (`groupings: Some(..)`), so the added rebuild cost vs
/// [`BENCH_ANIM_CONFIG`] (no snapshot) can be measured directly.
pub(super) const ANIM_ENABLED_CONFIG: ClusterAnimationConfig = ClusterAnimationConfig {
    enabled: true,
    duration_ms: 250,
    easing: Easing::EaseOut,
};

/// Offscreen render-target size (physical px). Fixed 1080p so the machine spec is
/// the only variable; markers are distributed to fall largely inside it.
pub(super) const VIEWPORT_W: u32 = 1920;
pub(super) const VIEWPORT_H: u32 = 1080;

/// A common desktop-surface format; any renderable format works for a bench.
pub(super) const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

/// Two `u64` timestamps (begin/end of pass), 8 bytes each.
pub(super) const TIMESTAMP_BYTES: u64 = 16;

/// Discarded warm-up frames (spec: ≥100). Populates driver/pipeline caches.
pub const DEFAULT_WARMUP_FRAMES: usize = 120;
/// Minimum recorded frames for the manual p95 (spec: ≥200).
pub const DEFAULT_MEASURED_FRAMES: usize = 240;

/// Scripted-path period in frames; one full pan/zoom/rotate loop. Matched to the
/// measured window so a single loop is sampled.
pub(super) const PATH_PERIOD_FRAMES: u64 = 240;

// Marker spatial distribution — centered on a fixed geographic box. The camera
// path oscillates over this box so a large fraction stays on-screen.
pub(super) const BOX_CENTER_LAT: f64 = 52.520_0; // Berlin-ish; arbitrary but fixed.
pub(super) const BOX_CENTER_LON: f64 = 13.405_0;
/// Half-extent (deg) of the SPREAD distribution box (markers cover the viewport).
pub(super) const SPREAD_HALF_DEG: f64 = 0.08;
/// Half-extent (deg) of the DENSE distribution box (heavy overdraw hotspot).
pub(super) const DENSE_HALF_DEG: f64 = 0.0015;

// --- AC-18 clustering-recompute bench constants ----------------------------

/// Cluster radius (world px) used by the CPU-recompute clustering bench. Matches
/// `ClusterOptions`' default `radius_px` (60) so the numbers reflect the shipped
/// default. The spatial-hash cell size equals this radius (see `clustering.rs`).
pub const CLUSTER_RADIUS_PX: f64 = 60.0;

/// AC-18 budget: a `cluster()` recompute of the point set completes in ≤4 ms p95.
pub const CLUSTER_CPU_BUDGET_MS: f64 = 4.0;

/// AC-18 budget: no frame that recomputes clustering + rebuilds + uploads +
/// renders exceeds the 16 ms frame budget.
pub const INFRAME_BUDGET_MS: f64 = 16.0;

/// Local mirror of `clustering::DENSE_CELL_CAP` (private to that module). The
/// adversarial-dense fixture packs a cell past this so the cap fallback fires.
pub(super) const DENSE_CELL_CAP: usize = 256;

/// Which timing path was used (recorded in the committed output).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimingMethod {
    /// GPU timestamp queries bracketing the marker pass.
    GpuTimestamp,
    /// CPU wall-clock around `submit` + `poll(Wait)` (no `TIMESTAMP_QUERY`).
    CpuPoll,
}

impl TimingMethod {
    pub fn label(self) -> &'static str {
        match self {
            TimingMethod::GpuTimestamp => "GPU timestamp (Features::TIMESTAMP_QUERY)",
            TimingMethod::CpuPoll => "CPU poll(Wait) fallback (no TIMESTAMP_QUERY)",
        }
    }
}

/// Marker spatial distribution for a scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distribution {
    /// Uniform grid over the viewport-sized box.
    Spread,
    /// Tightly packed cluster (overdraw sensitivity).
    Dense,
}

impl Distribution {
    pub fn label(self) -> &'static str {
        match self {
            Distribution::Spread => "spread",
            Distribution::Dense => "dense",
        }
    }

    pub(super) fn half_deg(self) -> f64 {
        match self {
            Distribution::Spread => SPREAD_HALF_DEG,
            Distribution::Dense => DENSE_HALF_DEG,
        }
    }
}

/// One bench scenario.
#[derive(Debug, Clone, Copy)]
pub struct Scenario {
    pub label: &'static str,
    pub count: usize,
    pub distribution: Distribution,
}

/// The scenarios the bench runs, in order. The first (0 markers) is the `frame(0)`
/// baseline every `added-cost` subtracts.
pub const SCENARIOS: &[Scenario] = &[
    Scenario {
        label: "baseline_0",
        count: 0,
        distribution: Distribution::Spread,
    },
    Scenario {
        label: "spread_1k",
        count: 1_000,
        distribution: Distribution::Spread,
    },
    Scenario {
        label: "spread_10k",
        count: 10_000,
        distribution: Distribution::Spread,
    },
    Scenario {
        label: "dense_10k",
        count: 10_000,
        distribution: Distribution::Dense,
    },
];

/// Reference-machine identity recorded in the committed output (a threshold is
/// only meaningful against a named machine — spec §Benchmark methodology).
#[derive(Debug, Clone)]
pub struct MachineSpec {
    pub gpu: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub cpu: String,
    pub os: String,
}

pub(super) fn detect_cpu() -> String {
    // Linux: parse /proc/cpuinfo "model name"; otherwise report the arch.
    #[cfg(target_os = "linux")]
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in info.lines() {
            if let Some((key, value)) = line.split_once(':')
                && key.trim() == "model name"
            {
                return value.trim().to_string();
            }
        }
    }
    format!("unknown ({})", std::env::consts::ARCH)
}

pub(super) fn detect_os() -> String {
    format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH)
}
