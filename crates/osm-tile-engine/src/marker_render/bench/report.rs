//! Statistics + the committed markdown artifacts (AC-6, AC-18, AC-13) and the
//! workspace-relative paths they are written to.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::config::{
    CLUSTER_CPU_BUDGET_MS, CLUSTER_RADIUS_PX, DEFAULT_MEASURED_FRAMES, DEFAULT_WARMUP_FRAMES,
    DENSE_HALF_DEG, Distribution, INFRAME_BUDGET_MS, MachineSpec, OFFSCREEN_FORMAT, SPREAD_HALF_DEG,
    Scenario, TimingMethod, VIEWPORT_H, VIEWPORT_W, detect_cpu,
};
use super::fixtures::ClusterFixture;
use super::position::{POSITION_SHIP_GATE_P95_MS, PositionOutcome};

/// Repo-relative path of the committed AC-13 position-update artifact.
pub const POSITION_ARTIFACT_REL_PATH: &str = "docs/plans/live-clustering/ac13-position-bench.md";

/// Resolve a workspace-relative path from the package manifest dir up to the
/// workspace root (independent of the process CWD at bench time). Shared by the
/// committed-artifact path helpers below.
fn workspace_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(rel)
}

/// Absolute path of the AC-13 artifact, resolved from the package manifest dir up
/// to the workspace root (independent of the process CWD at bench time).
pub fn position_artifact_path() -> PathBuf {
    workspace_path(POSITION_ARTIFACT_REL_PATH)
}

// ---------------------------------------------------------------------------
// Statistics + committed-output rendering (used by benches/marker_pass.rs).
// ---------------------------------------------------------------------------

/// p95 (or any percentile) from a sample vector. Sorts in place; nearest-rank
/// method. Empty input returns `Duration::ZERO`.
pub fn percentile(samples: &mut [Duration], pct: f64) -> Duration {
    if samples.is_empty() {
        return Duration::ZERO;
    }
    samples.sort_unstable();
    let rank = (pct / 100.0 * samples.len() as f64).ceil() as usize;
    let index = rank.saturating_sub(1).min(samples.len() - 1);
    samples[index]
}

/// One scenario's measured outcome (manual p95 over the collected samples).
#[derive(Debug, Clone)]
pub struct ScenarioOutcome {
    pub scenario: Scenario,
    pub p95: Duration,
    pub sample_count: usize,
}

/// Repo-relative path of the committed AC-6 artifact.
pub const ARTIFACT_REL_PATH: &str = "docs/plans/marker-phase0/benchmark-results.md";

/// Absolute path of the committed artifact, resolved from the package manifest
/// dir (`crates/osm-tile-engine`) up to the workspace root — independent of the
/// process CWD at bench time.
pub fn artifact_path() -> PathBuf {
    workspace_path(ARTIFACT_REL_PATH)
}

pub(super) fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

pub(super) fn threshold_verdict(added_ms: f64, budget_ms: f64) -> &'static str {
    if added_ms <= budget_ms {
        "PASS"
    } else {
        "FAIL"
    }
}

/// Render the committed markdown artifact from measured outcomes. `outcomes[0]`
/// must be the 0-marker baseline (the `added-cost` subtrahend).
pub fn render_report(
    machine: &MachineSpec,
    timing: TimingMethod,
    outcomes: &[ScenarioOutcome],
    warmup: usize,
) -> String {
    let baseline = outcomes
        .iter()
        .find(|o| o.scenario.count == 0)
        .map(|o| o.p95)
        .unwrap_or(Duration::ZERO);

    let mut out = String::new();
    out.push_str("# Marker Phase 0 — AC-6 benchmark results\n\n");
    out.push_str(
        "Added marker-pass cost (p95) at 1k / 10k default-point markers, measured on an \
         **offscreen** render target (no window/vsync) along a scripted pan/zoom/rotate path. \
         Regenerate with:\n\n",
    );
    out.push_str("```\ncargo bench -p osm-tile-engine --features desktop\n```\n\n");

    out.push_str("## Reference machine\n\n");
    out.push_str("| Field | Value |\n|---|---|\n");
    out.push_str(&format!("| CPU | {} |\n", machine.cpu));
    out.push_str(&format!("| GPU | {} |\n", machine.gpu));
    out.push_str(&format!("| GPU device type | {} |\n", machine.device_type));
    out.push_str(&format!("| Driver | {} |\n", machine.driver));
    out.push_str(&format!("| wgpu backend | {} |\n", machine.backend));
    out.push_str(&format!("| OS | {} |\n", machine.os));
    out.push_str(&format!("| Timing method | {} |\n\n", timing.label()));

    out.push_str("## Methodology\n\n");
    out.push_str(&format!(
        "- Offscreen target: {W}×{H}, format `{FMT:?}`, own device/queue (no swapchain).\n",
        W = VIEWPORT_W,
        H = VIEWPORT_H,
        FMT = OFFSCREEN_FORMAT
    ));
    out.push_str(&format!(
        "- Warm-up frames discarded: {warmup}; measured frames per scenario: ≥{measured} \
         (criterion `iter_custom` drives; p95 computed manually from the sorted sample vector).\n",
        measured = DEFAULT_MEASURED_FRAMES
    ));
    out.push_str(
        "- Timing brackets **only the marker render pass** (instance buffer built once per \
         scenario; a camera-only move is a uniform write, no CPU rebuild — AC-25).\n",
    );
    out.push_str(
        "- `added-cost = p95(frame with N markers) − p95(frame with 0 markers)`, same timing \
         method for both terms on the identical scripted path.\n",
    );
    out.push_str(&format!(
        "- Spatial distribution: **spread** = uniform grid over ±{SPREAD}° lat/lon (viewport-\
         filling); **dense** = ±{DENSE}° packed cluster (overdraw sensitivity). Camera pans over \
         the box, zoom 10–14, bearing 0–360°.\n\n",
        SPREAD = SPREAD_HALF_DEG,
        DENSE = DENSE_HALF_DEG
    ));

    out.push_str("## Results\n\n");
    out.push_str(&format!(
        "Baseline (0 markers) p95 pass overhead: **{:.4} ms** (subtracted from every added-cost).\n\n",
        ms(baseline)
    ));
    out.push_str(
        "| Scenario | Markers | Distribution | p95 frame | Added-cost (p95) | Budget | Verdict |\n",
    );
    out.push_str("|---|---:|---|---:|---:|---:|---|\n");
    for outcome in outcomes {
        let s = outcome.scenario;
        if s.count == 0 {
            out.push_str(&format!(
                "| `{}` | {} | {} | {:.4} ms | — (baseline) | — | — |\n",
                s.label,
                s.count,
                s.distribution.label(),
                ms(outcome.p95),
            ));
            continue;
        }
        let added_ms = (ms(outcome.p95) - ms(baseline)).max(0.0);
        let (budget_ms, budget_label): (f64, &str) = match (s.count, s.distribution) {
            (1_000, _) => (0.3, "≤0.3 ms"),
            (_, Distribution::Dense) => (2.0, "≤2 ms (ref)"),
            _ => (2.0, "≤2 ms"),
        };
        out.push_str(&format!(
            "| `{}` | {} | {} | {:.4} ms | {:.4} ms | {} | {} |\n",
            s.label,
            s.count,
            s.distribution.label(),
            ms(outcome.p95),
            added_ms,
            budget_label,
            threshold_verdict(added_ms, budget_ms),
        ));
    }
    out.push('\n');
    out.push_str(
        "The **dense** scenario shares the 10k count with `spread_10k` but packs all markers into \
         a tiny area to stress fragment overdraw (no depth test; the SDF fragment runs per \
         overlapping quad). Real dense-POI hotspots are thinned by clustering (Phase 2); this \
         records overdraw sensitivity as a measured fact.\n",
    );
    out
}

/// The NOT-MEASURED artifact, written when no GPU adapter is present so the user
/// can run the bench on real hardware. Contains the methodology but no numbers
/// (empirical honesty — never invent numbers).
pub fn render_not_measured() -> String {
    let mut out = String::new();
    out.push_str("# Marker Phase 0 — AC-6 benchmark results\n\n");
    out.push_str(
        "**NOT MEASURED — no GPU adapter in this environment.** The benchmark harness ran but \
         found no wgpu adapter, so no numbers were produced (numbers are never invented). Run on \
         the reference machine with:\n\n",
    );
    out.push_str("```\ncargo bench -p osm-tile-engine --features desktop\n```\n\n");
    out.push_str(
        "The bench regenerates this file with the p95 numbers and the reference-machine spec.\n\n",
    );
    out.push_str("## Methodology (what will be measured)\n\n");
    out.push_str(&format!(
        "- Offscreen target {W}×{H} (no window/vsync), own device/queue; timing brackets only the \
         marker render pass.\n",
        W = VIEWPORT_W,
        H = VIEWPORT_H
    ));
    out.push_str(
        "- GPU-timestamp timing (`Features::TIMESTAMP_QUERY`) when available, else a CPU \
         `poll(Wait)` wall-clock fallback (the method used is recorded).\n",
    );
    out.push_str(&format!(
        "- ≥{warmup} warm-up frames discarded, then ≥{measured} measured frames; p95 computed \
         manually from the sorted sample vector (criterion is only the harness).\n",
        warmup = DEFAULT_WARMUP_FRAMES,
        measured = DEFAULT_MEASURED_FRAMES
    ));
    out.push_str(
        "- `added-cost = p95(N markers) − p95(0 markers)` on a scripted pan/zoom/rotate path; a \
         dense/clustered scenario records overdraw sensitivity.\n",
    );
    out.push_str("- Targets (spec AC-6): ≤2 ms p95 added @ 10k, ≤0.3 ms p95 added @ 1k.\n");
    out
}

/// One CPU clustering-recompute outcome (manual p95 over wall-clock samples).
#[derive(Debug, Clone)]
pub struct ClusterCpuOutcome {
    pub fixture: ClusterFixture,
    pub count: usize,
    pub p95: Duration,
    pub sample_count: usize,
}

/// The in-frame recompute outcome (full clustering + build + upload + render).
#[derive(Debug, Clone)]
pub struct InFrameOutcome {
    pub count: usize,
    pub distribution: Distribution,
    pub p95: Duration,
    pub sample_count: usize,
}

/// Render the Phase-2 clustering section appended after the Phase-0 AC-6 report.
/// The CPU section is always populated (it runs with no GPU); `inframe` is `None`
/// when no GPU adapter was present so only the CPU recompute could be measured.
pub fn render_cluster_section(
    cpu: &[ClusterCpuOutcome],
    inframe: Option<&InFrameOutcome>,
) -> String {
    let mut out = String::new();
    out.push_str("\n---\n\n# Marker Phase 2 — AC-18 clustering benchmark results\n\n");
    out.push_str(
        "Clustering recompute cost (p95). AC-18: a recompute of 10,000 points completes in \
         **≤4 ms p95**, and no frame that recomputes clustering in-frame exceeds the **16 ms** \
         budget. Regenerate with:\n\n",
    );
    out.push_str("```\ncargo bench -p osm-tile-engine --features desktop\n```\n\n");

    out.push_str("## (1) CPU-only `clustering::cluster` recompute (Radial)\n\n");
    out.push_str(&format!(
        "- Pure CPU: wall-clock `Instant` around the `cluster()` call (NO GPU / no \
         `TIMESTAMP_QUERY`), radius = {radius} px, `min_points = 2`, `algorithm = Radial`. \
         Manual p95 over ≥{measured} samples after {warmup} warm-up recomputes.\n",
        radius = CLUSTER_RADIUS_PX,
        measured = DEFAULT_MEASURED_FRAMES,
        warmup = DEFAULT_WARMUP_FRAMES,
    ));
    out.push_str(
        "- **uniform** = deterministic pseudo-random spread (~2 points / spatial-hash cell). \
         **dense** = adversarial: a hotspot cell packed past `DENSE_CELL_CAP` (256) firing the \
         cap fallback, plus a 0.75·radius grid whose pairs straddle the radius (greedy pairwise \
         scans under genuine pressure). **adjacent-dense** = red-team worst case: a block of MANY \
         *adjacent* cells each packed just UNDER the cap (245 pts) so the wholesale-bucket fast \
         path never fires and every seed scans a full 3×3 ≈ 9·245 candidate neighbourhood. Runs \
         on ANY machine — no GPU adapter required.\n\n",
    );
    out.push_str("| Fixture | Points | p95 recompute | Budget | Verdict |\n");
    out.push_str("|---|---:|---:|---:|---|\n");
    for o in cpu {
        out.push_str(&format!(
            "| `{}` | {} | {:.4} ms | ≤{:.0} ms | {} |\n",
            o.fixture.label(),
            o.count,
            ms(o.p95),
            CLUSTER_CPU_BUDGET_MS,
            threshold_verdict(ms(o.p95), CLUSTER_CPU_BUDGET_MS),
        ));
    }
    out.push('\n');

    out.push_str("## (2) In-frame recompute (clustering + build + upload + render pass)\n\n");
    match inframe {
        Some(o) => {
            out.push_str(
                "- Full recompute timed INSIDE the frame: `build_marker_instances` (clustering + \
                 projection + centroid + stacking + instance build) + instance upload + uniform \
                 write + render pass, one wall-clock bracket fenced on GPU completion, every \
                 measured frame (a clustering-enabled layer over the marker set).\n\n",
            );
            out.push_str("| Scenario | Markers | Distribution | p95 frame | Budget | Verdict |\n");
            out.push_str("|---|---:|---|---:|---:|---|\n");
            out.push_str(&format!(
                "| `inframe_recompute` | {} | {} | {:.4} ms | ≤{:.0} ms | {} |\n\n",
                o.count,
                o.distribution.label(),
                ms(o.p95),
                INFRAME_BUDGET_MS,
                threshold_verdict(ms(o.p95), INFRAME_BUDGET_MS),
            ));
        }
        None => {
            out.push_str(
                "**NOT MEASURED — no GPU adapter in this environment.** The in-frame recompute \
                 bench needs a GPU; the CPU recompute above still ran. Re-run on the reference \
                 machine to fill this in.\n\n",
            );
        }
    }
    out
}

/// Format an optional measured duration as `"X.XXXX ms"` or `NOT-MEASURED`.
pub(super) fn opt_ms(d: Option<Duration>) -> String {
    match d {
        Some(d) => format!("{:.4} ms", ms(d)),
        None => "NOT-MEASURED".to_string(),
    }
}

/// Render the committed AC-13 position-update artifact. `machine` / `timing` are
/// `None` in a headless (no-adapter) run, where only the CPU-build + cluster term
/// (the primary gate metric) is populated and upload / GPU-pass read NOT-MEASURED.
pub fn render_position_report(
    machine: Option<&MachineSpec>,
    timing: Option<TimingMethod>,
    outcomes: &[PositionOutcome],
    warmup: usize,
) -> String {
    let mut out = String::new();
    out.push_str("# Live clustering — AC-13 position-update benchmark (Conservative)\n\n");
    out.push_str(
        "Per-frame cost of the **Conservative** dynamic-position strategy: moving markers bump the \
         store `generation` (coalesced once per frame), triggering one full `build_marker_instances` \
         rebuild + upload + render. Measured on an **offscreen** target (no window/vsync). Regenerate \
         with:\n\n",
    );
    out.push_str("```\ncargo bench -p osm-tile-engine --features desktop\n```\n\n");

    out.push_str("## Faithful-to-shipped equivalence\n\n");
    out.push_str(
        "The Conservative coalesce gate (`take_markers_dirty`) collapses N same-frame \
         `set_marker_position` calls into ONE rebuild, and the batch `RenderCommand::SetMarkerPositions` \
         makes the channel cost O(1)/frame. So each measured frame mutates the movers' positions once — \
         through the **same** `MarkerStore::set_positions` mutator the command handler calls (one \
         `generation` bump for the whole batch) — then runs the full rebuild the shipped worker runs. \
         The worker channel / `take_markers_dirty` plumbing is omitted because it collapses to exactly \
         this single rebuild (one flag read, no extra per-frame CPU).\n\n",
    );
    out.push_str(
        "**Excluded — per-mover rebase projection.** The shipped handler also runs a per-mover \
         `arm_marker_rebase_if_far` (one WebMercator projection of each moved marker, the AC-12 origin \
         guard); this bench mutates positions directly and does NOT reproduce it. That cost is O(movers): \
         negligible at the ship-gate (20 movers), but the **100%-move stress rows** (up to 10k movers) \
         omit it and are therefore a **lower bound** on real per-frame cost. The ship-gate row is \
         unaffected.\n\n",
    );

    out.push_str("## Reference machine\n\n");
    match machine {
        Some(m) => {
            out.push_str("| Field | Value |\n|---|---|\n");
            out.push_str(&format!("| CPU | {} |\n", m.cpu));
            out.push_str(&format!("| GPU | {} |\n", m.gpu));
            out.push_str(&format!("| GPU device type | {} |\n", m.device_type));
            out.push_str(&format!("| Driver | {} |\n", m.driver));
            out.push_str(&format!("| wgpu backend | {} |\n", m.backend));
            out.push_str(&format!("| OS | {} |\n", m.os));
            out.push_str(&format!(
                "| Timing method | {} |\n\n",
                timing.map(TimingMethod::label).unwrap_or("n/a")
            ));
        }
        None => {
            out.push_str(&format!(
                "**No GPU adapter in this environment.** CPU (`{}`) only — the **CPU-build + cluster** \
                 term (the primary AC-13 gate metric, since CPU rebuild is the open question) is \
                 measured; **upload** and **GPU-pass** need a device and are reported NOT-MEASURED. \
                 Numbers are never invented. Re-run on the reference machine to fill in upload / \
                 GPU-pass.\n\n",
                detect_cpu()
            ));
        }
    }

    out.push_str("## Methodology\n\n");
    out.push_str(&format!(
        "- Clustering-enabled layer (`ClusterOptions::default()`, radius {radius} px) over N default \
         markers; the first `movers` are drifted ~0.0001°/frame (sign by id) through \
         `MarkerStore::set_positions`, crossing the cluster radius over a run.\n",
        radius = CLUSTER_RADIUS_PX
    ));
    out.push_str(
        "- Camera is **fixed** for the whole run: position updates (not camera motion) are what is \
         measured, so a constant `snapped_zoom` / cluster radius keeps the p95 reflecting the \
         marker-move rebuild cost, not zoom churn.\n",
    );
    out.push_str(
        "- Three stages timed **separately** (not fused): **CPU-build** = `build_marker_instances` \
         (clustering + projection + centroid + stacking + instance build); **upload** = the \
         `queue.write_buffer` staging call; **GPU-pass** = the marker render pass (timestamp bracket \
         or CPU-poll fence). `upload` wraps only the staging call — the DMA flushes at the submit \
         inside the GPU-pass timer.\n",
    );
    out.push_str(&format!(
        "- {warmup} warm-up frames discarded, then ≥{measured} measured frames; p95 and p99 computed \
         manually (nearest-rank) from the sorted per-frame samples.\n\n",
        measured = DEFAULT_MEASURED_FRAMES
    ));

    out.push_str("## A-priori gate\n\n");
    out.push_str(&format!(
        "Ship-gate **CPU-build + cluster p95 ≤ {bar:.1} ms** (spec bar = `CLUSTER_CPU_BUDGET_MS` 4.0 + \
         ~2.0 ms build/upload/GPU), inside the `INFRAME_BUDGET_MS` = {frame:.1} ms fused frame. Set \
         **before** the bench ran. Only the `ship_gate_1k_20movers` workload is a release gate; the \
         stress rows are informational and inform slot-map escalation, not shipping.\n\n",
        bar = POSITION_SHIP_GATE_P95_MS,
        frame = INFRAME_BUDGET_MS,
    ));

    out.push_str("## Results\n\n");
    out.push_str(
        "| Workload | N | Movers | CPU-build p95 | CPU-build p99 | Upload p95 | Upload p99 | \
         GPU-pass p95 | GPU-pass p99 | Ship-gate verdict |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for o in outcomes {
        let w = o.workload;
        let verdict = if w.is_ship_gate {
            threshold_verdict(ms(o.cpu_build_p95), POSITION_SHIP_GATE_P95_MS)
        } else {
            "— (informational)"
        };
        out.push_str(&format!(
            "| `{}` | {} | {} | {:.4} ms | {:.4} ms | {} | {} | {} | {} | {} |\n",
            w.label,
            w.count,
            w.movers,
            ms(o.cpu_build_p95),
            ms(o.cpu_build_p99),
            opt_ms(o.upload_p95),
            opt_ms(o.upload_p99),
            opt_ms(o.gpu_pass_p95),
            opt_ms(o.gpu_pass_p99),
            verdict,
        ));
    }
    out.push('\n');

    // Ship-gate verdict + strategy conclusion.
    if let Some(gate) = outcomes.iter().find(|o| o.workload.is_ship_gate) {
        let p95_ms = ms(gate.cpu_build_p95);
        let pass = p95_ms <= POSITION_SHIP_GATE_P95_MS;
        out.push_str("## Verdict\n\n");
        out.push_str(&format!(
            "Ship-gate CPU-build + cluster p95 = **{p95_ms:.4} ms** vs bar **{bar:.1} ms** → **{verdict}**. ",
            bar = POSITION_SHIP_GATE_P95_MS,
            verdict = if pass { "PASS" } else { "FAIL" },
        ));
        if pass {
            out.push_str(
                "The Conservative full-rebuild strategy **ships** at the ship-gate workload; no \
                 escalation (Conservative tune-ups / Classic slot-map) is indicated by this metric.\n\n",
            );
        } else {
            out.push_str(
                "The Conservative full-rebuild strategy **fails** the ship-gate bar → escalation is \
                 indicated (Conservative tune-ups first, Classic slot-map last per the spec ladder). \
                 Loosening the bar requires explicit user sign-off.\n\n",
            );
        }
        if gate.gpu_pass_p95.is_none() {
            out.push_str(
                "> Note: upload / GPU-pass were NOT-MEASURED (no adapter). The gate metric is \
                 CPU-build + cluster, which the spec identifies as the open question; upload bytes are \
                 cheap at all tested N and the GPU pass is the same instanced draw the AC-6 bench \
                 already characterizes.\n\n",
            );
        }
    }

    out
}

/// Repo-relative path of the committed T-7 animation artifact.
pub const ANIMATION_ARTIFACT_REL_PATH: &str =
    "docs/plans/live-clustering-animations/animation-bench.md";

/// Absolute path of the T-7 animation artifact (workspace-root relative).
pub fn animation_artifact_path() -> PathBuf {
    workspace_path(ANIMATION_ARTIFACT_REL_PATH)
}
