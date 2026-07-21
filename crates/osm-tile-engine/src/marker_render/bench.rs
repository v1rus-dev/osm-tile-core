//! AC-6 marker-pass benchmark harness (library-side, offscreen).
//!
//! This module stands up an **offscreen** wgpu target (own device/queue, no
//! window/swapchain — so frame time is not quantized by vsync/`Fifo`, which would
//! mask the ≤2 ms delta) and drives the instanced marker pass along a scripted
//! pan/zoom/rotate path, timing **only the marker render pass** per frame.
//!
//! Two timing methods (chosen at runtime, recorded in the output):
//! - **GPU timestamp** (`Features::TIMESTAMP_QUERY`): `RenderPassTimestampWrites`
//!   bracket the marker pass (begin/end), resolved → read back, converted via
//!   `Queue::get_timestamp_period`. Isolates the GPU pass cost.
//! - **CPU-poll fallback** (adapter lacks `TIMESTAMP_QUERY`): wall-clock around
//!   `submit` + `device.poll(PollType::wait_indefinitely())`.
//!
//! The p95 statistic is computed **manually** from the sorted sample vector by the
//! bench binary (`benches/marker_pass.rs`); criterion is only the harness. The
//! `added-cost = p95(N markers) − p95(0 markers)` uses the same timing method for
//! both terms on the identical scripted path.
//!
//! Everything here is bench-support (behind `marker-render`, re-exported as
//! `osm_tile_engine::marker_bench`); it is NOT part of the shipped render path.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use osm_renderer::{
    GeoPoint, MapCamera, MapProjection, Marker, MarkerOptions, RenderState, RenderViewport,
};

use super::{
    HeadlessGpu, MarkerPipeline, MarkerUniform, build_marker_instances, create_headless_device,
};

/// Offscreen render-target size (physical px). Fixed 1080p so the machine spec is
/// the only variable; markers are distributed to fall largely inside it.
const VIEWPORT_W: u32 = 1920;
const VIEWPORT_H: u32 = 1080;

/// A common desktop-surface format; any renderable format works for a bench.
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

/// Two `u64` timestamps (begin/end of pass), 8 bytes each.
const TIMESTAMP_BYTES: u64 = 16;

/// Discarded warm-up frames (spec: ≥100). Populates driver/pipeline caches.
pub const DEFAULT_WARMUP_FRAMES: usize = 120;
/// Minimum recorded frames for the manual p95 (spec: ≥200).
pub const DEFAULT_MEASURED_FRAMES: usize = 240;

/// Scripted-path period in frames; one full pan/zoom/rotate loop. Matched to the
/// measured window so a single loop is sampled.
const PATH_PERIOD_FRAMES: u64 = 240;

// Marker spatial distribution — centered on a fixed geographic box. The camera
// path oscillates over this box so a large fraction stays on-screen.
const BOX_CENTER_LAT: f64 = 52.520_0; // Berlin-ish; arbitrary but fixed.
const BOX_CENTER_LON: f64 = 13.405_0;
/// Half-extent (deg) of the SPREAD distribution box (markers cover the viewport).
const SPREAD_HALF_DEG: f64 = 0.08;
/// Half-extent (deg) of the DENSE distribution box (heavy overdraw hotspot).
const DENSE_HALF_DEG: f64 = 0.0015;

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

    fn half_deg(self) -> f64 {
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

/// The offscreen bench target: device/queue/pipeline plus the scripted state.
pub struct MarkerBench {
    gpu: HeadlessGpu,
    pipeline: MarkerPipeline,
    _target: wgpu::Texture,
    target_view: wgpu::TextureView,
    timing: TimingMethod,
    timestamp_period_ns: f32,
    query_set: Option<wgpu::QuerySet>,
    resolve_buffer: Option<wgpu::Buffer>,
    readback_buffer: Option<wgpu::Buffer>,
    state: RenderState,
    frame_index: u64,
    /// Floating-origin reference `R` (z0 world pixels) the instance buffer is built
    /// against; the per-frame uniform carries `R − camera_center`. Fixed at the
    /// distribution box center so markers stay near `R` (small `rel_offset_z0`).
    origin_z0: (f64, f64),
}

impl MarkerBench {
    /// Acquire an offscreen GPU target, or `None` when no adapter is present (a
    /// GPU-less CI sandbox) so the caller can write the NOT-MEASURED artifact
    /// instead of panicking.
    pub fn create() -> Option<Self> {
        // Reuse the smoke test's runtime pattern; `create_headless_device` is async.
        let runtime = tokio::runtime::Runtime::new().ok()?;
        // Ask for TIMESTAMP_QUERY; the helper intersects with adapter support, so a
        // GPU without it still yields a device (→ CPU-poll fallback).
        let gpu = runtime.block_on(create_headless_device(wgpu::Features::TIMESTAMP_QUERY))?;

        let timing = if gpu.features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            TimingMethod::GpuTimestamp
        } else {
            TimingMethod::CpuPoll
        };
        let timestamp_period_ns = gpu.queue.get_timestamp_period();

        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("osm-marker-bench-target"),
            size: wgpu::Extent3d {
                width: VIEWPORT_W,
                height: VIEWPORT_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OFFSCREEN_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

        // Clear once so the marker pass's `LoadOp::Load` reads defined content.
        {
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("osm-marker-bench-clear"),
                });
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("osm-marker-bench-clear-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            gpu.queue.submit(Some(encoder.finish()));
        }

        let (query_set, resolve_buffer, readback_buffer) = if timing == TimingMethod::GpuTimestamp {
            let query_set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("osm-marker-bench-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-marker-bench-ts-resolve"),
                size: TIMESTAMP_BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-marker-bench-ts-readback"),
                size: TIMESTAMP_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(query_set), Some(resolve_buffer), Some(readback_buffer))
        } else {
            (None, None, None)
        };

        let pipeline = MarkerPipeline::new(&gpu.device, OFFSCREEN_FORMAT);

        let mut state = RenderState::new();
        // Viewport must exist; no content insets (focal = surface center).
        state
            .set_viewport(RenderViewport::new(VIEWPORT_W, VIEWPORT_H, 1.0).ok()?)
            .ok()?;
        state.set_camera(camera_at(0)).ok()?;

        Some(Self {
            gpu,
            pipeline,
            _target: target,
            target_view,
            timing,
            timestamp_period_ns,
            query_set,
            resolve_buffer,
            readback_buffer,
            state,
            frame_index: 0,
            // Re-base the floating origin to the marker box center once; the camera
            // only oscillates ±0.02° around it, so `R − camera_center` stays tiny.
            origin_z0: GeoPoint::new(BOX_CENTER_LAT, BOX_CENTER_LON)
                .ok()
                .and_then(|c| {
                    MapProjection::WebMercator
                        .project_to_world_pixels(c, 0)
                        .ok()
                })
                .unwrap_or((0.0, 0.0)),
        })
    }

    pub fn timing_method(&self) -> TimingMethod {
        self.timing
    }

    pub fn machine(&self) -> MachineSpec {
        let info = &self.gpu.adapter_info;
        MachineSpec {
            gpu: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .to_string(),
            cpu: detect_cpu(),
            os: detect_os(),
        }
    }

    /// Rebuild the marker set for a scenario and upload the instance buffer ONCE
    /// (per AC-25 a camera-only move does no instance work), then reset the path.
    pub fn prepare(&mut self, scenario: Scenario) {
        self.state.markers_mut().clear();
        if scenario.count > 0 {
            self.state
                .markers_mut()
                .upsert_many(generate_markers(scenario.count, scenario.distribution));
        }
        let instances = build_marker_instances(&self.state, self.origin_z0);
        self.pipeline
            .upload_instances(&self.gpu.device, &self.gpu.queue, &instances);
        self.frame_index = 0;
    }

    /// Advance the scripted camera one step and time exactly the marker pass.
    pub fn timed_frame(&mut self) -> Duration {
        let camera = camera_at(self.frame_index);
        self.frame_index = self.frame_index.wrapping_add(1);
        // Camera-only update: no instance rebuild (the instance buffer was built in
        // `prepare`). Only the per-frame uniform is rewritten.
        let _ = self.state.set_camera(camera);
        let uniform = build_uniform(camera, self.origin_z0);
        self.pipeline.write_uniform(&self.gpu.queue, &uniform);

        match self.timing {
            TimingMethod::GpuTimestamp => self.frame_gpu_timed(),
            TimingMethod::CpuPoll => self.frame_cpu_timed(),
        }
    }

    fn frame_gpu_timed(&mut self) -> Duration {
        let query_set = self.query_set.as_ref().expect("query set for GPU timing");
        let resolve = self.resolve_buffer.as_ref().expect("resolve buffer");
        let readback = self.readback_buffer.as_ref().expect("readback buffer");

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("osm-marker-bench-frame"),
            });
        self.pipeline.encode_timed(
            &mut encoder,
            &self.target_view,
            wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            },
        );
        encoder.resolve_query_set(query_set, 0..2, resolve, 0);
        encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, TIMESTAMP_BYTES);
        self.gpu.queue.submit(Some(encoder.finish()));

        // Block until the copy completes, then read the two timestamps.
        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();

        let (begin, end) = {
            let view = readback
                .slice(..)
                .get_mapped_range()
                .expect("mapped timestamp readback");
            let bytes: &[u8] = &view;
            (
                u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
                u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            )
        };
        readback.unmap();

        // Timestamps may wrap; `wrapping_sub` yields the correct short interval.
        let ticks = end.wrapping_sub(begin);
        let nanos = ticks as f64 * self.timestamp_period_ns as f64;
        Duration::from_nanos(nanos as u64)
    }

    fn frame_cpu_timed(&mut self) -> Duration {
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("osm-marker-bench-frame-cpu"),
            });
        self.pipeline.encode(&mut encoder, &self.target_view);
        let start = Instant::now();
        self.gpu.queue.submit(Some(encoder.finish()));
        // Fence: block until the GPU finished this submission, so the wall-clock
        // interval reflects real GPU work rather than just command submission.
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        start.elapsed()
    }
}

/// Scripted camera at frame `i`: a pan (circular), zoom (10..14), and continuous
/// bearing rotation (two turns per loop). Pure function of `i` so warm-up and
/// measured frames lie on the same continuous path.
fn camera_at(i: u64) -> MapCamera {
    let t = (i % PATH_PERIOD_FRAMES) as f64 / PATH_PERIOD_FRAMES as f64;
    let angle = t * std::f64::consts::TAU;
    MapCamera {
        center_lat: BOX_CENTER_LAT + 0.02 * angle.sin(),
        center_lon: BOX_CENTER_LON + 0.02 * angle.cos(),
        // 10..14 — inside the local demo zoom range, markers stay on-screen.
        zoom: 12.0 + 2.0 * (angle * 0.5).sin(),
        bearing: (t * 720.0) % 360.0,
        pitch: 0.0,
    }
}

/// Build the per-frame marker uniform for `camera` (no content insets → focal is
/// the surface center). Mirrors `android_renderer::render_markers`' uniform
/// assembly; the rotation terms reproduce `ViewRotation::new` (see
/// [`view_rotation_terms`]). `origin_z0` is the instance buffer's floating-origin
/// reference `R`; the uniform carries `R − camera_center` (f64-computed).
fn build_uniform(camera: MapCamera, origin_z0: (f64, f64)) -> MarkerUniform {
    let width = VIEWPORT_W as f32;
    let height = VIEWPORT_H as f32;
    let center_z0 = GeoPoint::new(camera.center_lat, camera.center_lon)
        .ok()
        .and_then(|center| {
            MapProjection::WebMercator
                .project_to_world_pixels(center, 0)
                .ok()
        })
        .unwrap_or((0.0, 0.0));
    let origin_minus_center = (origin_z0.0 - center_z0.0, origin_z0.1 - center_z0.1);
    // Zero insets: focal is the surface center → NDC (0, 0), px (w/2, h/2).
    let focal_ndc = (0.0_f32, 0.0_f32);
    let focal_px = (width * 0.5, height * 0.5);
    let rot = view_rotation_terms(camera.bearing_radians(), width, height);
    MarkerUniform {
        origin_minus_center: [origin_minus_center.0 as f32, origin_minus_center.1 as f32],
        focal_px: [focal_px.0, focal_px.1],
        viewport_px: [width, height],
        focal_ndc: [focal_ndc.0, focal_ndc.1],
        rot,
        scale: 2.0_f32.powf(camera.zoom as f32),
        zoom: camera.zoom as f32,
        _pad: [0.0, 0.0],
    }
}

/// The `ViewRotation` NDC linear terms `[a, b, d, e]` for a bearing — a numeric
/// copy of `android_renderer::ViewRotation::new` (which is private to that module).
/// The bench measures COST, not placement fidelity, so an exact match is not
/// load-bearing here; kept faithful anyway so a captured frame looks correct.
fn view_rotation_terms(bearing_rad: f64, width: f32, height: f32) -> [f32; 4] {
    if bearing_rad == 0.0 {
        return [1.0, 0.0, 0.0, 1.0];
    }
    let (sin, cos) = bearing_rad.sin_cos();
    let (sin, cos) = (sin as f32, cos as f32);
    [cos, -sin * (height / width), sin * (width / height), cos]
}

/// Generate `count` default-point markers as a near-square grid within the box for
/// `distribution` (centered on `BOX_CENTER`). Default `MarkerOptions` (full zoom
/// range, default point style), so every marker is drawn.
fn generate_markers(count: usize, distribution: Distribution) -> Vec<Marker> {
    let half = distribution.half_deg();
    let cols = (count as f64).sqrt().ceil().max(1.0) as usize;
    let rows = count.div_ceil(cols).max(1);
    let mut markers = Vec::with_capacity(count);
    for index in 0..count {
        let col = index % cols;
        let row = index / cols;
        // Map grid cell to [-half, +half] around the box center.
        let fx = if cols > 1 {
            col as f64 / (cols - 1) as f64
        } else {
            0.5
        };
        let fy = if rows > 1 {
            row as f64 / (rows - 1) as f64
        } else {
            0.5
        };
        let lon = BOX_CENTER_LON + (fx * 2.0 - 1.0) * half;
        let lat = BOX_CENTER_LAT + (fy * 2.0 - 1.0) * half;
        let point = GeoPoint::new(lat, lon).expect("bench marker coords are valid");
        let marker = Marker::new(index as u64, point, MarkerOptions::default())
            .expect("default marker options are valid");
        markers.push(marker);
    }
    markers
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
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(ARTIFACT_REL_PATH)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn threshold_verdict(added_ms: f64, budget_ms: f64) -> &'static str {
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

fn detect_cpu() -> String {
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

fn detect_os() -> String {
    format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH)
}

#[cfg(test)]
mod tests {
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
    fn camera_path_is_periodic_and_valid() {
        // Path frames validate as cameras (zoom/bearing/lat in range).
        for i in [0_u64, 60, 120, 239, 240, 1_000] {
            assert!(camera_at(i).validate().is_ok());
        }
    }
}
