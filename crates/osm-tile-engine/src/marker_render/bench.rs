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

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use osm_renderer::{
    ClusterAnimationConfig, ClusterOptions, ClusterPoint, Easing, GeoPoint, GroupSnapshot, LayerId,
    LayerGrouping, MapCamera, MapLayer, MapProjection, Marker, MarkerId, MarkerLayer, MarkerOptions,
    MarkerTransition, RenderState, RenderViewport, diff_transitions, ease,
    groupings_topologically_equal, lerp_z0, topology_fingerprint,
};

/// The bench measures the Phase-B (pre-animation) rebuild cost, so it drives
/// `build_marker_instances` with animations DISABLED — no grouping snapshot is built,
/// keeping the measured path identical to the shipped Conservative rebuild.
const BENCH_ANIM_CONFIG: ClusterAnimationConfig = ClusterAnimationConfig {
    enabled: false,
    duration_ms: 250,
    easing: Easing::EaseOut,
};

/// Animations-ENABLED config (the shipped `Default`) used by the T-7 snapshot-overhead
/// bench: it drives `build_marker_instances` down the path that ALSO builds the
/// per-layer grouping snapshot (`groupings: Some(..)`), so the added rebuild cost vs
/// [`BENCH_ANIM_CONFIG`] (no snapshot) can be measured directly.
const ANIM_ENABLED_CONFIG: ClusterAnimationConfig = ClusterAnimationConfig {
    enabled: true,
    duration_ms: 250,
    easing: Easing::EaseOut,
};

use super::{
    HeadlessGpu, MarkerPipeline, MarkerUniform, build_marker_instances,
    create_headless_device,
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
const DENSE_CELL_CAP: usize = 256;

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
    /// Mover ids for the AC-13 position-update scenario (the markers whose position
    /// is drifted each frame). Empty outside that scenario.
    movers: Vec<MarkerId>,
    /// T-7 steady-tick state: the tweenable `MarkerId → slot` map (N entries, mirrors
    /// the shipped `RendererWorker::slot_map`) that `advance_animations` looks each
    /// active tween up in. Empty outside the animation-tick scenario.
    anim_slot_map: HashMap<MarkerId, u32>,
    /// T-7 steady-tick state: the K active tweens advanced every measured frame.
    anim_tweens: Vec<(MarkerId, BenchTween)>,
    /// T-7 steady-tick scratch: the per-frame `(slot, rel_offset)` pairs, reused across
    /// frames so the tick loop allocates nothing (mirrors `advance_animations`' alloc-
    /// free `retain`).
    anim_scratch: Vec<(u32, [f32; 2])>,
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
            movers: Vec::new(),
            anim_slot_map: HashMap::new(),
            anim_tweens: Vec::new(),
            anim_scratch: Vec::new(),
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
        let instances = build_marker_instances(&self.state, self.origin_z0, &BENCH_ANIM_CONFIG).instances;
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

    /// Set up the in-frame clustering-recompute scenario (AC-18 part 2): a single
    /// clustering-enabled marker layer (`cluster: Some(ClusterOptions::default())`,
    /// filter `All`) claiming `count` markers in `distribution`.
    ///
    /// Unlike [`prepare`], this does NOT pre-build/upload the instance buffer —
    /// [`timed_frame_recompute`](Self::timed_frame_recompute) rebuilds it every
    /// measured frame so the recompute cost is inside the timing bracket.
    pub fn prepare_clustered(&mut self, count: usize, distribution: Distribution) {
        install_clustered_markers(&mut self.state, count, distribution);
        self.frame_index = 0;
    }

    /// Advance the scripted camera one step and time the FULL recompute in-frame:
    /// `build_marker_instances` (clustering + projection + centroid + stacking +
    /// instance build), the instance upload, the per-frame uniform write, and the
    /// render pass — all inside one wall-clock bracket fenced on GPU completion.
    ///
    /// Wall-clock (not GPU-timestamp) because the timestamp query brackets only the
    /// GPU pass; the CPU recompute + upload must be inside the measured interval, so
    /// this is timed the same way regardless of `TIMESTAMP_QUERY` support.
    pub fn timed_frame_recompute(&mut self) -> Duration {
        let camera = camera_at(self.frame_index);
        self.frame_index = self.frame_index.wrapping_add(1);
        let _ = self.state.set_camera(camera);
        let uniform = build_uniform(camera, self.origin_z0);

        let start = Instant::now();
        // FULL recompute: clustering runs inside `build_marker_instances`.
        let instances = build_marker_instances(&self.state, self.origin_z0, &BENCH_ANIM_CONFIG).instances;
        self.pipeline
            .upload_instances(&self.gpu.device, &self.gpu.queue, &instances);
        self.pipeline.write_uniform(&self.gpu.queue, &uniform);

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("osm-marker-bench-frame-recompute"),
            });
        self.pipeline.encode(&mut encoder, &self.target_view);
        self.gpu.queue.submit(Some(encoder.finish()));
        // Fence on GPU completion so the interval covers real render work too.
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        start.elapsed()
    }

    /// Set up the AC-13 continuous-position-update scenario: a clustering-enabled
    /// layer over `count` markers, of which the first `movers` are drifted every
    /// measured frame. Fixes the camera (position updates, not camera motion, are
    /// what is measured — a fixed camera keeps `snapped_zoom` / cluster radius
    /// constant so the p95 reflects the marker-move rebuild cost, not zoom churn),
    /// writes the uniform once, and records the mover ids.
    pub fn prepare_position(&mut self, count: usize, movers: usize, distribution: Distribution) {
        install_clustered_markers(&mut self.state, count, distribution);
        // Fixed representative camera for the whole run (valid; markers stay near R).
        let camera = camera_at(0);
        let _ = self.state.set_camera(camera);
        self.pipeline
            .write_uniform(&self.gpu.queue, &build_uniform(camera, self.origin_z0));
        self.movers = (0..movers.min(count) as MarkerId).collect();
        self.frame_index = 0;
    }

    /// Drive one AC-13 position-update frame and return the CPU-build / upload /
    /// GPU-pass breakdown.
    ///
    /// **Faithful-to-shipped equivalence.** The Conservative strategy coalesces N
    /// same-frame `set_marker_position` calls into ONE rebuild via the edge-gated
    /// `take_markers_dirty` (each mutator bumps the store `generation` once; the
    /// batch `set_positions` bumps it once for the whole slice), and the batch
    /// `RenderCommand` makes the channel cost O(1)/frame. So the shipped per-frame
    /// cost is exactly: mutate the movers' positions once (here via the same
    /// `MarkerStore::set_positions` mutator the command handler calls), then run one
    /// full `build_marker_instances` + upload + render. This method reproduces that
    /// path; it deliberately omits the worker channel/`take_markers_dirty` plumbing
    /// because those collapse to the single rebuild measured here (they add no
    /// per-frame CPU beyond one flag read).
    ///
    /// **What is NOT reproduced.** The shipped `apply_set_marker_position(s)` handler
    /// also runs a per-mover `arm_marker_rebase_if_far` — one WebMercator projection
    /// of each moved marker's new position (the AC-12 O(1) origin guard). This bench
    /// mutates positions straight through `MarkerStore::set_positions` and skips that
    /// per-mover projection, so its cost is EXCLUDED here. It is O(movers): negligible
    /// at the ship-gate (20 movers), but for the 100%-move stress rows (up to 10k
    /// movers) it means those rows understate real per-frame cost — treat them as a
    /// lower bound. The ship-gate row is unaffected.
    ///
    /// The three stages are timed separately (not fused) so the CPU-build (the
    /// AC-13 open question) is isolated from upload and the GPU pass. `upload` wraps
    /// only the `queue.write_buffer` staging call; the actual DMA is flushed at the
    /// `submit` inside the GPU-pass timer.
    pub fn timed_frame_position_update(&mut self) -> FrameBreakdown {
        apply_position_drift(&mut self.state, &self.movers);
        self.frame_index = self.frame_index.wrapping_add(1);

        // (1) CPU build: clustering + projection + centroid + stacking + instance
        // build — the full Conservative rebuild triggered by the moved markers.
        let t_build = Instant::now();
        let instances = build_marker_instances(&self.state, self.origin_z0, &BENCH_ANIM_CONFIG).instances;
        let cpu_build = t_build.elapsed();

        // (2) Upload: the instance-buffer staging write (grows the buffer if the
        // instance count changed as members crossed the cluster radius).
        let t_upload = Instant::now();
        self.pipeline
            .upload_instances(&self.gpu.device, &self.gpu.queue, &instances);
        let upload = t_upload.elapsed();

        // (3) GPU pass: render only, fenced on GPU completion (timestamp bracket
        // when available, else CPU-poll wall-clock — same terms as the other benches).
        let gpu_pass = match self.timing {
            TimingMethod::GpuTimestamp => self.frame_gpu_timed(),
            TimingMethod::CpuPoll => self.frame_cpu_timed(),
        };

        FrameBreakdown {
            cpu_build,
            upload,
            gpu_pass,
        }
    }

    /// Set up the T-7 steady-animation-tick scenario (measurement 1): a buffer of
    /// `count` markers (so `count` GPU slots exist), a `MarkerId → slot` map of `count`
    /// entries (the exact structure `advance_animations` looks each tween up in), and
    /// `k` active [`BenchTween`]s on the first `k` ids. The tween duration is long
    /// (10 s) so every tween stays in-flight across the whole measured run — each
    /// frame's `eased_z0` does real interpolation work (a mid-flight tick), never a
    /// t=0/t=1 short-circuit.
    ///
    /// K is FIXED while `count` (N) varies: the tick iterates `active_tweens` (K), and
    /// each iteration is one lookup into the N-sized slot map. If the per-tick cost is
    /// truly O(K) the p95 must not grow with N — [`timed_anim_tick`](Self::timed_anim_tick)
    /// measures exactly that.
    pub fn prepare_anim_tick(&mut self, count: usize, k: usize) {
        // Plain default-marker scenario: no clustering, so every marker owns its own slot
        // — an identity `id → slot` map over `0..count`, matching a fully de-clustered
        // layer (every id is a tween-addressable `SlotOwner::Marker`). Remove any marker
        // layer left by an earlier (clustering) scenario so `build_marker_instances`
        // falls back to its implicit, never-clustering default layer and yields exactly
        // `count` singleton instances. Without this the scenario is order-dependent: a
        // leftover clustered layer would collapse markers and shrink the instance buffer
        // below `count`, breaking the identity slot map at K=N.
        self.state.markers_mut().clear();
        let marker_layer_ids: Vec<LayerId> = self
            .state
            .layers()
            .layers()
            .iter()
            .filter(|l| matches!(l, MapLayer::Marker(_)))
            .map(|l| l.common().id.clone())
            .collect();
        for id in &marker_layer_ids {
            self.state.layers_mut().remove(id);
        }
        self.state
            .markers_mut()
            .upsert_many(generate_markers(count, Distribution::Spread));
        let instances =
            build_marker_instances(&self.state, self.origin_z0, &BENCH_ANIM_CONFIG).instances;
        self.pipeline
            .upload_instances(&self.gpu.device, &self.gpu.queue, &instances);

        self.anim_slot_map = (0..count as MarkerId).map(|id| (id, id as u32)).collect();

        let now = Instant::now();
        let k = k.min(count);
        self.anim_tweens = (0..k as MarkerId)
            .map(|id| {
                // Distinct, non-degenerate endpoints per tween so `lerp_z0` is real work.
                let base = id as f64;
                (
                    id,
                    BenchTween {
                        from_z0: (self.origin_z0.0 + base, self.origin_z0.1 - base),
                        to_z0: (self.origin_z0.0 + base + 64.0, self.origin_z0.1 - base + 48.0),
                        start: now,
                        duration: ANIM_TWEEN_DURATION,
                        easing: Easing::EaseOut,
                    },
                )
            })
            .collect();
        self.anim_scratch.clear();
        self.anim_scratch.reserve(k);
        self.frame_index = 0;
    }

    /// Drive one steady-animation-tick frame and return the CPU-tick / targeted-write
    /// split. This reproduces the exact per-frame work of the shipped
    /// `RendererWorker::advance_animations` over K active tweens:
    ///
    /// - **CPU-tick** — for each of the K tweens: one `slot_map` lookup, one `eased_z0`
    ///   (an `ease` + `lerp_z0` eval), and the `rel_offset_z0` subtraction. This is the
    ///   `retain`-closure CPU work, the term that could leak an O(N) dependency through
    ///   the N-sized slot map's cache footprint.
    /// - **targeted-write** — the K `write_marker_slot_position` staging calls (each an
    ///   8-byte `queue.write_buffer` at `slot*96+0`).
    ///
    /// `advance_animations` issues no `submit`/fence — the staged writes flush at the
    /// frame's single `gpu.render`. This bench mirrors that: the two timed brackets
    /// exclude the flush, and one untimed `queue.submit(empty)` per frame drains the
    /// staging belt so it can't grow unbounded over the run.
    pub fn timed_anim_tick(&mut self) -> AnimTickSample {
        let now = Instant::now();
        let origin = self.origin_z0;

        // (1) CPU-tick: lookup + eased_z0 + rel_offset, into the reused scratch.
        let tweens = &self.anim_tweens;
        let slot_map = &self.anim_slot_map;
        let scratch = &mut self.anim_scratch;
        scratch.clear();
        let t_cpu = Instant::now();
        for (id, tween) in tweens {
            let slot = *slot_map.get(id).expect("tween id must own a slot");
            let pos = bench_eased_z0(tween, now);
            let rel = [(pos.0 - origin.0) as f32, (pos.1 - origin.1) as f32];
            scratch.push((slot, rel));
        }
        let cpu = t_cpu.elapsed();
        std::hint::black_box(&self.anim_scratch);

        // (2) targeted-write: the K position-only 8-byte writes.
        let t_write = Instant::now();
        for &(slot, rel) in &self.anim_scratch {
            self.pipeline
                .write_marker_slot_position(&self.gpu.queue, slot, rel);
        }
        let write = t_write.elapsed();

        // Flush the staged writes once per frame (the real frame's single submit),
        // OUTSIDE the timed brackets.
        self.gpu.queue.submit(std::iter::empty());
        self.frame_index = self.frame_index.wrapping_add(1);

        AnimTickSample { cpu, write }
    }

    /// Same per-tick workload as [`timed_anim_tick`](Self::timed_anim_tick) but with the
    /// **shipped coalesced write path**: the K eased offsets go into the reused scratch
    /// (**CPU-tick**), then **ONE** `write_marker_slot_positions` range write for the
    /// whole batch (**write**) — exactly what `RendererWorker::advance_animations` now
    /// does. Used by the K=N break-apart regression guard: unlike `timed_anim_tick`'s K
    /// individual `write_buffer` calls (retained as the before/after baseline), this
    /// stays sub-millisecond at K=N=9000, so its per-frame cost must not creep back into
    /// the frame budget.
    pub fn timed_anim_tick_coalesced(&mut self) -> AnimTickSample {
        let now = Instant::now();
        let origin = self.origin_z0;

        // (1) CPU-tick: lookup + eased_z0 + rel_offset, into the reused scratch.
        let tweens = &self.anim_tweens;
        let slot_map = &self.anim_slot_map;
        let scratch = &mut self.anim_scratch;
        scratch.clear();
        let t_cpu = Instant::now();
        for (id, tween) in tweens {
            let slot = *slot_map.get(id).expect("tween id must own a slot");
            let pos = bench_eased_z0(tween, now);
            let rel = [(pos.0 - origin.0) as f32, (pos.1 - origin.1) as f32];
            scratch.push((slot, rel));
        }
        let cpu = t_cpu.elapsed();

        // (2) write: ONE coalesced range write for the whole K-slot batch.
        let t_write = Instant::now();
        self.pipeline
            .write_marker_slot_positions(&self.gpu.queue, &self.anim_scratch);
        let write = t_write.elapsed();

        // Flush once per frame (the real frame's single submit), OUTSIDE the brackets.
        self.gpu.queue.submit(std::iter::empty());
        self.frame_index = self.frame_index.wrapping_add(1);

        AnimTickSample { cpu, write }
    }

}

/// Install a single clustering-enabled marker layer (`MarkerFilter::All` default)
/// claiming `count` markers in `distribution` into `state`, clearing any prior
/// markers. Shared by [`MarkerBench::prepare_clustered`],
/// [`MarkerBench::prepare_position`], and [`CpuPositionBench`].
fn install_clustered_markers(state: &mut RenderState, count: usize, distribution: Distribution) {
    state.markers_mut().clear();
    let mut layer = MarkerLayer::new(
        LayerId::new("cluster-bench").expect("static bench layer id is valid"),
        0,
    );
    layer.cluster = Some(ClusterOptions::default());
    let _ = state.layers_mut().add_or_replace(MapLayer::Marker(layer));
    if count > 0 {
        state
            .markers_mut()
            .upsert_many(generate_markers(count, distribution));
    }
}

/// Apply one deterministic drift step to the `movers` and commit it through the
/// **real** batch mutator `MarkerStore::set_positions` (one `generation` bump for
/// the whole slice — the exact coalescing the Conservative
/// `RenderCommand::SetMarkerPositions` handler relies on). Each mover steps by a
/// small fixed delta whose sign varies by id, so movers spread and some cross the
/// cluster radius over a run while staying within valid lat/lon; the CPU rebuild
/// cost is dominated by processing all N regardless of how far movers travel.
fn apply_position_drift(state: &mut RenderState, movers: &[MarkerId]) {
    if movers.is_empty() {
        return;
    }
    // ~0.0001° ≈ 11 m at this latitude; a mover crosses a 60 px (~1.5 km @ z12)
    // cluster radius over ~130 frames, so real de-clustering happens across a run.
    const STEP_DEG: f64 = 0.0001;
    let mut batch: Vec<(MarkerId, f64, f64)> = Vec::with_capacity(movers.len());
    for &id in movers {
        if let Some(marker) = state.markers().get(id) {
            let dlat = if id % 2 == 0 { STEP_DEG } else { -STEP_DEG };
            let dlon = if id % 3 == 0 { STEP_DEG } else { -STEP_DEG };
            batch.push((id, marker.lat + dlat, marker.lon + dlon));
        }
    }
    // Best-effort partial success; one generation bump. Err only on invalid coords
    // (unreachable for these bounded deltas) — treated as a no-op for the bench.
    let _ = state.markers_mut().set_positions(&batch);
}

/// One AC-13 frame's three-stage cost breakdown (measured separately, not fused).
#[derive(Debug, Clone, Copy)]
pub struct FrameBreakdown {
    /// `build_marker_instances` — clustering + projection + centroid + stacking +
    /// instance build. The AC-13 open question (CPU rebuild cost).
    pub cpu_build: Duration,
    /// `queue.write_buffer` staging of the instance buffer.
    pub upload: Duration,
    /// The marker render pass (GPU-timestamp or CPU-poll fence).
    pub gpu_pass: Duration,
}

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
    workspace_path(ARTIFACT_REL_PATH)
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

// ---------------------------------------------------------------------------
// AC-18 clustering recompute bench — CPU fixtures + Phase-2 report section.
// ---------------------------------------------------------------------------

/// `splitmix64` — a tiny, dependency-free deterministic PRNG. Used to derive the
/// uniform fixture's positions from the point index (NO `rand` dependency, per
/// task constraints); the same seed always yields the same layout.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Which CPU clustering fixture a `cluster()` recompute is measured against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterFixture {
    /// Deterministic pseudo-random spread over a wide world-px area (~2 points
    /// per spatial-hash cell) — the realistic recompute workload.
    Uniform,
    /// Adversarial: a dense hotspot cell packed past `DENSE_CELL_CAP` (forces the
    /// cap fallback) plus a large grid at spacing 0.75·radius (many pairs straddle
    /// the radius → the greedy pairwise scans run under genuine pressure).
    AdversarialDense,
    /// Red-team worst case for the greedy pairwise scan: a block of MANY *adjacent*
    /// radius-sized cells, each packed just UNDER `DENSE_CELL_CAP` so the O(1)
    /// wholesale-bucket fast path never fires and every surviving seed scans a full
    /// 3×3 neighbourhood of ~9·245 candidates. See
    /// [`adjacent_dense_cluster_points`].
    AdjacentDenseGrid,
}

impl ClusterFixture {
    pub fn label(self) -> &'static str {
        match self {
            ClusterFixture::Uniform => "uniform",
            ClusterFixture::AdversarialDense => "dense",
            ClusterFixture::AdjacentDenseGrid => "adjacent-dense",
        }
    }

    /// Build `count` `ClusterPoint`s in world pixels directly (no projection).
    pub fn points(self, count: usize) -> Vec<ClusterPoint> {
        match self {
            ClusterFixture::Uniform => uniform_cluster_points(count),
            ClusterFixture::AdversarialDense => adversarial_dense_cluster_points(count),
            ClusterFixture::AdjacentDenseGrid => adjacent_dense_cluster_points(count),
        }
    }
}

/// Uniform (deterministic pseudo-random) spread of `count` clusterable points over
/// a square world-px area sized for ~2 points per `radius_px` cell — dense enough
/// to form real groups, sparse enough to exercise many spatial-hash cells.
pub fn uniform_cluster_points(count: usize) -> Vec<ClusterPoint> {
    if count == 0 {
        return Vec::new();
    }
    // area_side² / radius² cells, ~2 points/cell ⇒ side = sqrt(count/2)·radius.
    let side = (count as f64 / 2.0).max(1.0).sqrt() * CLUSTER_RADIUS_PX;
    let mut seed = 0xC0FF_EE00_u64 ^ (count as u64).wrapping_mul(0x9E37_79B9);
    (0..count)
        .map(|i| {
            let hx = splitmix64(&mut seed);
            let hy = splitmix64(&mut seed);
            let x = (hx as f64 / u64::MAX as f64) * side;
            let y = (hy as f64 / u64::MAX as f64) * side;
            ClusterPoint {
                id: i as MarkerId,
                world_px: (x, y),
                clusterable: true,
            }
        })
        .collect()
}

/// Adversarial-dense fixture (red-team, perf-critical). Two regions in ONE point
/// set so BOTH `Radial` hot paths run under pressure:
///
/// - **Dense hotspot** — `DENSE_CELL_CAP + 100` points packed into a single
///   `radius_px`-sized cell (spacing radius/20), so the cell's live count exceeds
///   the cap and the O(1) grid-bucket **cap fallback** fires (the safety valve
///   that guarantees the O(n) ceiling on a genuine hotspot).
/// - **Straddle grid** — the remaining points on a square grid at spacing
///   0.75·`radius_px`, placed far from the hotspot. At that spacing a seed's
///   radius-disc catches its immediate neighbours while diagonal pairs fall just
///   outside, so **many pairs straddle the radius** and the greedy pairwise scans
///   run at full 3×3-neighbourhood cost — the worst case for the pairwise path.
///
/// Note on the spec's "spacing 0.6–0.9·radius packed past DENSE_CELL_CAP": those
/// two clauses cannot co-hold in one cell — the spatial-hash cell IS `radius_px`
/// wide, so at 0.75·radius spacing a cell holds at most ~4 points, never >256.
/// The fixture therefore splits them: the hotspot region (tight spacing) trips the
/// cap, the straddle region (0.75·radius) drives the pairwise scans. Both branches
/// are exercised by one 1k / 10k recompute.
pub fn adversarial_dense_cluster_points(count: usize) -> Vec<ClusterPoint> {
    let mut points: Vec<ClusterPoint> = Vec::with_capacity(count);

    // Dense hotspot: > DENSE_CELL_CAP points inside a single (0,0) cell.
    let core = (DENSE_CELL_CAP + 100).min(count);
    let core_spacing = CLUSTER_RADIUS_PX / 20.0; // 3 px ⇒ 20 columns fit in a 60 px cell
    let core_cols = 20usize;
    for i in 0..core {
        let col = i % core_cols;
        let row = i / core_cols;
        // Offset by +1 px so every point stays strictly inside cell (0,0).
        let x = 1.0 + col as f64 * core_spacing;
        let y = 1.0 + row as f64 * core_spacing;
        points.push(ClusterPoint {
            id: i as MarkerId,
            world_px: (x, y),
            clusterable: true,
        });
    }

    // Straddle/pairwise grid for the remainder, offset far from the hotspot so it
    // occupies disjoint cells.
    let rest = count - core;
    if rest > 0 {
        let spacing = 0.75 * CLUSTER_RADIUS_PX; // 45 px
        let side = (rest as f64).sqrt().ceil().max(1.0) as usize;
        let (ox, oy) = (100_000.0_f64, 100_000.0_f64);
        for i in 0..rest {
            let col = i % side;
            let row = i / side;
            let x = ox + col as f64 * spacing;
            let y = oy + row as f64 * spacing;
            points.push(ClusterPoint {
                id: (core + i) as MarkerId,
                world_px: (x, y),
                clusterable: true,
            });
        }
    }

    points
}

/// Points per cell for [`adjacent_dense_cluster_points`] — just UNDER
/// `DENSE_CELL_CAP` (256) so the `> cap` wholesale-bucket fast path never triggers
/// and the cell is instead driven through the full greedy pairwise scan.
const ADJACENT_DENSE_PER_CELL: usize = 245;

/// Adjacent-dense worst-case fixture (red-team, `NEEDS-VERIFICATION`). Targets the
/// exact gap the single-hotspot `AdversarialDense` fixture leaves un-benched: MANY
/// *adjacent* spatial-hash cells each packed just under `DENSE_CELL_CAP`, so the
/// O(1) wholesale-bucket fast path does NOT fire for any of them, and every seed
/// that runs must iterate its full 3×3 neighbourhood — up to ~9·245 ≈ 2200
/// candidates. This maximises the greedy pairwise path's per-seed candidate scan
/// across the whole block (`AdversarialDense` has ONE over-cap cell that IS
/// wholesale-bucketed, surrounded by empty space, so its 3×3 scans stay cheap).
///
/// Layout: a √×√ block of adjacent `radius_px`-sized cells so every interior cell
/// has a fully-populated 3×3 neighbourhood; inside each cell the points sit on a
/// fine sub-grid (`sub × sub ≥ 245`, step `radius_px / (sub + 1)`) placed strictly
/// inside the cell, so `cell_of` maps every one of a cell's points to that single
/// cell and the live count lands at 245 (< 256 → fast path stays OFF).
///
/// Note on "points mutually > radius apart": that clause of the red-team scenario
/// is geometrically unrealisable *together with* near-cap density — a cell is only
/// `radius_px` wide, so 245 points inside it are necessarily mostly within radius of
/// one another (max in-cell separation is the diagonal ≈ 1.41·radius). Any two
/// *seeds* are provably > radius apart (an earlier seed absorbs every unassigned
/// point within radius), so dense cells force heavy collapse → few seeds. This
/// fixture therefore drives the *other* lever the concern names — maximal per-seed
/// 3×3 candidate iteration at just-under-cap density — which is the realisable worst
/// case for the pairwise scan.
pub fn adjacent_dense_cluster_points(count: usize) -> Vec<ClusterPoint> {
    if count == 0 {
        return Vec::new();
    }
    // √×√ block of adjacent cells so interior cells have full 3×3 neighbourhoods.
    let cells = count.div_ceil(ADJACENT_DENSE_PER_CELL);
    let block = (cells as f64).sqrt().ceil().max(1.0) as usize;
    // Sub-grid inside each cell: sub×sub ≥ PER_CELL slots (16×16 = 256 ≥ 245).
    let sub = (ADJACENT_DENSE_PER_CELL as f64).sqrt().ceil() as usize;
    // +1 in the denominator keeps every point strictly inside [0, radius_px) so it
    // stays in its own cell (no point lands on the cell boundary).
    let step = CLUSTER_RADIUS_PX / (sub as f64 + 1.0);

    let mut points = Vec::with_capacity(count);
    let mut id: MarkerId = 0;
    'outer: for cy in 0..block {
        for cx in 0..block {
            let cell_ox = cx as f64 * CLUSTER_RADIUS_PX;
            let cell_oy = cy as f64 * CLUSTER_RADIUS_PX;
            for k in 0..ADJACENT_DENSE_PER_CELL {
                if id as usize >= count {
                    break 'outer;
                }
                let sx = (k % sub) as f64;
                let sy = (k / sub) as f64;
                let x = cell_ox + (sx + 1.0) * step;
                let y = cell_oy + (sy + 1.0) * step;
                points.push(ClusterPoint {
                    id,
                    world_px: (x, y),
                    clusterable: true,
                });
                id += 1;
            }
        }
    }

    points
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
fn opt_ms(d: Option<Duration>) -> String {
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

// ===========================================================================
// T-7 — cluster-animation benches: steady tick (K-fixed / N-varying),
// one-time transition-diff, and snapshot-overhead.
// ===========================================================================

/// Repo-relative path of the committed T-7 animation artifact.
pub const ANIMATION_ARTIFACT_REL_PATH: &str =
    "docs/plans/live-clustering-animations/animation-bench.md";

/// Absolute path of the T-7 animation artifact (workspace-root relative).
pub fn animation_artifact_path() -> PathBuf {
    workspace_path(ANIMATION_ARTIFACT_REL_PATH)
}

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

/// One-time transition-diff a-priori bar (plan §E): a single `diff_transitions` at a
/// large simultaneous de-cluster completes in ≤ 4.0 ms (one frame's worth), separate
/// from the steady-tick bar (this is the "seed" phase, not the steady tick). Applies to
/// the original ~1k / 200-group point.
pub const ANIM_DIFF_P95_MS: f64 = 4.0;

/// Frame-budget ceiling for the desktop-realistic HIGH-G transition-diff (~10k markers /
/// ~2441 groups, every group changing). After the O(N) inverted-index rewrite the diff is
/// sub-ms (release) / low-ms (debug); the pre-fix O(G²) scan was ~3.9 s (debug) on this
/// shape (see `swarm-report/live-clustering-animations-hitch2-debug.md`). This generous
/// bound is set well under the 16 ms frame budget yet orders of magnitude above the O(N)
/// path, so the guard test stays non-flaky in a debug `cargo test` run while still failing
/// hard if the quadratic scan ever returns.
pub const ANIM_DIFF_HIGHG_BUDGET_MS: f64 = 25.0;

/// Sample budget for the reference O(G²) "before" measurement recorded alongside each
/// workload's O(N) "after" p95. Small on purpose: at high G one old-scan call is
/// ~hundreds of ms (release), so a full ≥240-sample protocol would dominate the bench
/// runtime. A handful of samples is enough to establish the before/after order of
/// magnitude the artifact documents.
const ANIM_DIFF_OLDSCAN_WARMUP: usize = 2;
const ANIM_DIFF_OLDSCAN_SAMPLES: usize = 12;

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
const ANIM_TWEEN_DURATION: Duration = Duration::from_secs(10);

// --- Diff fixture shape (measurement 2) ------------------------------------

/// The membership-change shape a [`DiffWorkload`] builds — selects which emission path in
/// `diff_transitions` the fixture actually exercises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffShape {
    /// `groups` prev/next groups of `group_size`, each shedding its last `leavers` members
    /// at once (a simultaneous partial de-cluster). Exercises the MEMBER break-apart path;
    /// every group descends 1:1, so `split_children`/`merge_parents` never fire.
    PartialDecluster,
    /// ONE large prev cluster of `groups × group_size` members splitting into `groups` next
    /// child groups of `group_size` each. Exercises the REP-split path (`split_children`
    /// with `len >= 2`): the diff emits `groups` `is_rep` transitions — the path the 1:1
    /// de-cluster shapes never reach. `leavers` is unused.
    RepSplit,
}

/// One transition-diff workload. For [`DiffShape::PartialDecluster`]: `groups` prev/next
/// cluster groups of `group_size` members each, every group shedding its last `leavers`
/// members at once. G_old ≈ G_new so group matching runs at full pressure — the former
/// `best_match_prev` full scan was O(G_old × G_new × group_size), the class of bug this bench
/// must now catch instead of hide. For [`DiffShape::RepSplit`] the fields are reinterpreted
/// (see the enum docs) to drive the rep-transition emission path at scale.
#[derive(Debug, Clone, Copy)]
pub struct DiffWorkload {
    pub label: &'static str,
    pub groups: usize,
    pub group_size: usize,
    pub leavers: usize,
    pub shape: DiffShape,
}

/// Transition-diff workloads, small→large. The original microbench point (200 groups)
/// is kept for continuity — that low G is exactly what HID the O(G²) blow-up. The mid
/// and high-G points reproduce the desktop distributions the hitch2 debug captured: a
/// low-zoom frame collapsing ~1700 markers into ~43 big clusters, and a real crossing at
/// ~10k markers spread over ~2441 mostly-small clusters where every group changes at once
/// (the O(G²) pressure that drove the 3.9 s crossing-frame stall).
pub const ANIM_DIFF_WORKLOADS: &[DiffWorkload] = &[
    DiffWorkload {
        label: "orig_1k_200g",
        groups: 200,
        group_size: 5,
        leavers: 2,
        shape: DiffShape::PartialDecluster,
    },
    DiffWorkload {
        label: "mid_1700_43g",
        groups: 43,
        group_size: 40,
        leavers: 2,
        shape: DiffShape::PartialDecluster,
    },
    DiffWorkload {
        label: "highg_10k_2441g",
        groups: 2441,
        group_size: 4,
        leavers: 2,
        shape: DiffShape::PartialDecluster,
    },
    // REP-HEAVY: one ~5000-member prev cluster splitting into ~1250 next child groups of 4 in
    // one frame. The 1:1-descent de-cluster shapes above NEVER trigger `split_children` /
    // `merge_parents` (len >= 2), so the rep-transition emission path went unmeasured at scale;
    // this shape emits ~1250 `is_rep` transitions per diff, exercising exactly that path.
    DiffWorkload {
        label: "repheavy_5k_split_1250g",
        groups: 1250,
        group_size: 4,
        leavers: 0,
        shape: DiffShape::RepSplit,
    },
];

// --- Topology short-circuit fixture (measurement 4) ------------------------

/// Cluster counts (G) for the topology short-circuit bench — the depot scenario. Two
/// points so the report shows the short-circuit staying flat (O(G log G)) while the
/// AVOIDED diff grows O(G²).
const ANIM_SHORTCIRCUIT_GROUPS: &[usize] = &[10, 100];
/// Members per stable cluster (G × this ≈ N markers; 100 × 10 = 1000, the plan's depot
/// scale of "hundreds of stable clusters among 1k markers").
const ANIM_SHORTCIRCUIT_GROUP_SIZE: usize = 10;
/// Movers per frame — clusters whose centroid DRIFTS but whose membership is UNCHANGED (a
/// within-cluster Phase-B move). Topology stays identical, so the short-circuit fires; the
/// full O(G²) diff would run for nothing.
const ANIM_SHORTCIRCUIT_MOVERS: usize = 20;

/// Sub-budget for the per-frame short-circuit decision (reuses the steady-tick 2.0 ms bar
/// — both are cheap per-frame work that must fit inside the marker frame budget).
pub const ANIM_SHORTCIRCUIT_P95_MS: f64 = ANIM_TICK_P95_MS;

/// One in-flight tween, bench-local mirror of the engine-private
/// `android_renderer::MoveTween` (absolute `elapsed/duration` progress model).
#[derive(Debug, Clone, Copy)]
struct BenchTween {
    from_z0: (f64, f64),
    to_z0: (f64, f64),
    start: Instant,
    duration: Duration,
    easing: Easing,
}

/// Eased zoom-0 world-pixel position of `tween` at `now` — a faithful copy of
/// `android_renderer::eased_z0`: absolute progress `clamp01(elapsed / duration)`
/// (zero-duration reads complete), through the SAME public `ease` + `lerp_z0`
/// primitives the shipped tween loop uses. Reconstructed here (rather than reaching
/// into the private engine fn) so the bench changes no production code.
fn bench_eased_z0(tween: &BenchTween, now: Instant) -> (f64, f64) {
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

/// Measured outcome of the one-time transition-diff bench (measurement 2), one per
/// [`DiffWorkload`].
#[derive(Debug, Clone)]
pub struct AnimDiffOutcome {
    /// Workload label (e.g. `highg_10k_2441g`).
    pub label: &'static str,
    /// Total markers across the fixture's groups.
    pub marker_count: usize,
    pub prev_groups: usize,
    pub next_groups: usize,
    /// Number of `MarkerTransition`s the diff emits (break-apart leavers).
    pub transitions: usize,
    /// AFTER: p95 of the shipped O(N) inverted-index `diff_transitions`.
    pub p95: Duration,
    pub p99: Duration,
    pub sample_count: usize,
    /// BEFORE: p95 of the reference O(G²) full-scan matcher on the identical fixture
    /// (capped-sample measurement — see [`ANIM_DIFF_OLDSCAN_SAMPLES`]).
    pub oldscan_p95: Duration,
    pub oldscan_sample_count: usize,
}

/// `(prev grouping, next grouping, current positions)` — the input triple to one
/// `diff_transitions` call, produced by [`build_anim_diff_fixture`].
type DiffFixture = (Vec<LayerGrouping>, Vec<LayerGrouping>, HashMap<MarkerId, (f64, f64)>);

/// Build the transition-diff fixture for `w`: a large **simultaneous partial de-cluster**
/// — `w.groups` prev groups of `w.group_size` each lose their last `w.leavers` members at
/// once. Returns `(prev, next, current_pos)`. The surviving sub-groups keep the largest
/// overlap (matched → stable); the leavers become break-apart children (`from` = old
/// centroid, `to` = `current_pos`). All ids are in `current_pos`. G_old ≈ G_new drives the
/// group-matching pressure that exposed the former O(G²) scan.
fn build_anim_diff_fixture(w: &DiffWorkload) -> DiffFixture {
    if w.shape == DiffShape::RepSplit {
        return build_rep_split_fixture(w);
    }
    let mut prev_groups: Vec<GroupSnapshot> = Vec::with_capacity(w.groups);
    let mut next_groups: Vec<GroupSnapshot> = Vec::with_capacity(w.groups);
    let mut current: HashMap<MarkerId, (f64, f64)> = HashMap::new();

    for g in 0..w.groups {
        let base = (g * w.group_size) as MarkerId;
        let member_ids: Vec<MarkerId> = (0..w.group_size as MarkerId).map(|i| base + i).collect();
        // Spread group centroids along x so they are spatially distinct.
        let centroid = (g as f64 * 100.0, 0.0);
        // Every member gets a scattered current position (leavers need it as their `to`).
        for (i, &id) in member_ids.iter().enumerate() {
            current.insert(id, (centroid.0 + i as f64 * 7.0, centroid.1 + i as f64 * 5.0));
        }
        prev_groups.push(GroupSnapshot {
            member_ids: member_ids.clone(),
            centroid_z0: centroid,
            topology_fingerprint: topology_fingerprint(&member_ids),
        });
        // Next group: the surviving sub-group (drop the last `leavers`), drifted centroid.
        let survivors = w.group_size.saturating_sub(w.leavers).max(1);
        let sub: Vec<MarkerId> = member_ids[..survivors.min(member_ids.len())].to_vec();
        next_groups.push(GroupSnapshot {
            member_ids: sub.clone(),
            centroid_z0: (centroid.0 + 3.0, centroid.1 - 2.0),
            topology_fingerprint: topology_fingerprint(&sub),
        });
    }

    let prev = vec![LayerGrouping {
        layer_idx: 0,
        groups: prev_groups,
    }];
    let next = vec![LayerGrouping {
        layer_idx: 0,
        groups: next_groups,
    }];
    (prev, next, current)
}

/// Build the REP-SPLIT fixture for `w` ([`DiffShape::RepSplit`]): ONE prev cluster of all
/// `w.groups × w.group_size` members splits into `w.groups` next child groups of `w.group_size`
/// each. Every next group descends from the single prev group (shares members with it), so
/// `split_children` gets `w.groups` children under one parent (`len >= 2`) and the diff emits
/// `w.groups` `is_rep` transitions — the rep-emission path the 1:1 de-cluster shapes never
/// reach. Members stay clustered in both frames (best-match preserved), so no MEMBER
/// transition is emitted; the workload isolates the rep path.
fn build_rep_split_fixture(w: &DiffWorkload) -> DiffFixture {
    let total = w.groups * w.group_size;
    let mut current: HashMap<MarkerId, (f64, f64)> = HashMap::with_capacity(total);

    // One prev group holding every member, centroid at the origin.
    let prev_members: Vec<MarkerId> = (0..total as MarkerId).collect();
    for &id in &prev_members {
        current.insert(id, (id as f64 * 3.0, id as f64 * 2.0));
    }
    let prev_group = GroupSnapshot {
        member_ids: prev_members.clone(),
        centroid_z0: (0.0, 0.0),
        topology_fingerprint: topology_fingerprint(&prev_members),
    };

    // `w.groups` next child groups, each `w.group_size` consecutive ids, distinct centroids
    // spread along x so they are spatially separated (and all descend from the one prev group).
    let mut next_groups: Vec<GroupSnapshot> = Vec::with_capacity(w.groups);
    for g in 0..w.groups {
        let base = (g * w.group_size) as MarkerId;
        let member_ids: Vec<MarkerId> = (0..w.group_size as MarkerId).map(|i| base + i).collect();
        next_groups.push(GroupSnapshot {
            member_ids: member_ids.clone(),
            centroid_z0: (g as f64 * 100.0 + 50.0, 25.0),
            topology_fingerprint: topology_fingerprint(&member_ids),
        });
    }

    let prev = vec![LayerGrouping {
        layer_idx: 0,
        groups: vec![prev_group],
    }];
    let next = vec![LayerGrouping {
        layer_idx: 0,
        groups: next_groups,
    }];
    (prev, next, current)
}

/// Reference O(G²) transition-diff — the pre-optimization algorithm, kept in bench-support
/// code ONLY to measure the "before" the shipped O(N) `diff_transitions` improved on
/// (never on the shipped path). Matches each next group by a FULL scan over every prev
/// group (prev-side `HashSet` overlap), exactly as the old `best_match_prev` did. The
/// surrounding break-apart / merge / migration structure and the final id-sort mirror
/// `diff_transitions`, so its output equals the production diff and only its *cost* differs
/// — that cost delta is what the artifact's before/after column captures.
fn diff_transitions_oldscan(
    prev: &[LayerGrouping],
    next: &[LayerGrouping],
    current_pos: &HashMap<MarkerId, (f64, f64)>,
) -> Vec<MarkerTransition> {
    fn best_match_prev_oldscan(next: &GroupSnapshot, prev_groups: &[GroupSnapshot]) -> Option<usize> {
        let next_set: std::collections::HashSet<MarkerId> =
            next.member_ids.iter().copied().collect();
        let mut best: Option<(usize, usize, f64)> = None;
        for (pi, pg) in prev_groups.iter().enumerate() {
            let overlap = pg.member_ids.iter().filter(|id| next_set.contains(id)).count();
            if overlap == 0 {
                continue;
            }
            let dx = next.centroid_z0.0 - pg.centroid_z0.0;
            let dy = next.centroid_z0.1 - pg.centroid_z0.1;
            let dist = dx * dx + dy * dy;
            match best {
                None => best = Some((pi, overlap, dist)),
                Some((_, bo, bd)) => {
                    if overlap > bo || (overlap == bo && dist < bd) {
                        best = Some((pi, overlap, dist));
                    }
                }
            }
        }
        best.map(|(pi, _, _)| pi)
    }

    // Symmetric full-scan counterpart used by the rep-MERGE pass: for a prev group, the next
    // group it best maps INTO (largest overlap, ties → nearest centroid then lowest index).
    fn best_match_next_oldscan(prev: &GroupSnapshot, next_groups: &[GroupSnapshot]) -> Option<usize> {
        let prev_set: std::collections::HashSet<MarkerId> =
            prev.member_ids.iter().copied().collect();
        let mut best: Option<(usize, usize, f64)> = None;
        for (ni, ng) in next_groups.iter().enumerate() {
            let overlap = ng.member_ids.iter().filter(|id| prev_set.contains(id)).count();
            if overlap == 0 {
                continue;
            }
            let dx = prev.centroid_z0.0 - ng.centroid_z0.0;
            let dy = prev.centroid_z0.1 - ng.centroid_z0.1;
            let dist = dx * dx + dy * dy;
            match best {
                None => best = Some((ni, overlap, dist)),
                Some((_, bo, bd)) => {
                    if overlap > bo || (overlap == bo && dist < bd) {
                        best = Some((ni, overlap, dist));
                    }
                }
            }
        }
        best.map(|(ni, _, _)| ni)
    }

    let mut out: Vec<MarkerTransition> = Vec::new();
    let mut layer_indices: Vec<usize> = prev
        .iter()
        .map(|l| l.layer_idx)
        .chain(next.iter().map(|l| l.layer_idx))
        .collect();
    layer_indices.sort_unstable();
    layer_indices.dedup();

    for layer_idx in layer_indices {
        let empty: &[GroupSnapshot] = &[];
        let prev_groups = prev
            .iter()
            .find(|l| l.layer_idx == layer_idx)
            .map_or(empty, |l| l.groups.as_slice());
        let next_groups = next
            .iter()
            .find(|l| l.layer_idx == layer_idx)
            .map_or(empty, |l| l.groups.as_slice());

        let mut prev_of: HashMap<MarkerId, usize> = HashMap::new();
        for (gi, g) in prev_groups.iter().enumerate() {
            for &id in &g.member_ids {
                prev_of.insert(id, gi);
            }
        }
        let mut next_of: HashMap<MarkerId, usize> = HashMap::new();
        for (gi, g) in next_groups.iter().enumerate() {
            for &id in &g.member_ids {
                next_of.insert(id, gi);
            }
        }
        let best_match: Vec<Option<usize>> = next_groups
            .iter()
            .map(|ng| best_match_prev_oldscan(ng, prev_groups))
            .collect();

        for g in prev_groups {
            for &id in &g.member_ids {
                if next_of.contains_key(&id) {
                    continue;
                }
                if let Some(&pos) = current_pos.get(&id) {
                    out.push(MarkerTransition {
                        id,
                        from_z0: g.centroid_z0,
                        to_z0: pos,
                        is_rep: false,
                    });
                }
            }
        }
        for (ngi, ng) in next_groups.iter().enumerate() {
            for &id in &ng.member_ids {
                match prev_of.get(&id) {
                    None => {
                        if let Some(&pos) = current_pos.get(&id) {
                            out.push(MarkerTransition {
                                id,
                                from_z0: pos,
                                to_z0: ng.centroid_z0,
                                is_rep: false,
                            });
                        }
                    }
                    Some(&prev_gi) => {
                        if best_match[ngi] != Some(prev_gi) {
                            out.push(MarkerTransition {
                                id,
                                from_z0: prev_groups[prev_gi].centroid_z0,
                                to_z0: ng.centroid_z0,
                                is_rep: false,
                            });
                        }
                    }
                }
            }
        }

        // Representative SPLIT (mirrors `diff_layer`): a prev group that is the best match of
        // >= 2 next groups animates each new rep FROM the old prev centroid TO its own new
        // centroid. Reuses the O(G²) `best_match` above, so the reference stays quadratic.
        let mut split_children: HashMap<usize, Vec<usize>> = HashMap::new();
        for (ngi, bm) in best_match.iter().enumerate() {
            if let Some(pgi) = bm {
                split_children.entry(*pgi).or_default().push(ngi);
            }
        }
        for (&pgi, ngis) in &split_children {
            if ngis.len() < 2 {
                continue;
            }
            for &ngi in ngis {
                let ng = &next_groups[ngi];
                out.push(MarkerTransition {
                    id: ng.member_ids.iter().copied().min().expect("group has members"),
                    from_z0: prev_groups[pgi].centroid_z0,
                    to_z0: ng.centroid_z0,
                    is_rep: true,
                });
            }
        }

        // Representative MERGE (mirrors `diff_layer`): a next group that >= 2 prev groups map
        // INTO animates each old rep FROM its own centroid TO the merged next centroid. The
        // best-into match is a FULL scan over next groups — the O(G²) reference counterpart.
        let best_next: Vec<Option<usize>> = prev_groups
            .iter()
            .map(|pg| best_match_next_oldscan(pg, next_groups))
            .collect();
        let mut merge_parents: HashMap<usize, Vec<usize>> = HashMap::new();
        for (pgi, bn) in best_next.iter().enumerate() {
            if let Some(ngi) = bn {
                merge_parents.entry(*ngi).or_default().push(pgi);
            }
        }
        for (&ngi, pgis) in &merge_parents {
            if pgis.len() < 2 {
                continue;
            }
            for &pgi in pgis {
                let pg = &prev_groups[pgi];
                out.push(MarkerTransition {
                    id: pg.member_ids.iter().copied().min().expect("group has members"),
                    from_z0: pg.centroid_z0,
                    to_z0: next_groups[ngi].centroid_z0,
                    is_rep: true,
                });
            }
        }
    }
    // Same total order as production `diff_transitions` (id, then is_rep, then positions) so a
    // fixture that emits both member and rep transitions still compares byte-for-byte.
    out.sort_by(|a, b| {
        a.id
            .cmp(&b.id)
            .then(a.is_rep.cmp(&b.is_rep))
            .then(a.from_z0.0.total_cmp(&b.from_z0.0))
            .then(a.from_z0.1.total_cmp(&b.from_z0.1))
            .then(a.to_z0.0.total_cmp(&b.to_z0.0))
            .then(a.to_z0.1.total_cmp(&b.to_z0.1))
    });
    out
}

/// Run the one-time transition-diff bench (measurement 2) across all
/// [`ANIM_DIFF_WORKLOADS`]: for each, manual p95/p99 over ≥[`DEFAULT_MEASURED_FRAMES`]
/// wall-clock samples of the shipped O(N) `diff_transitions` (AFTER), plus a capped-sample
/// p95 of the reference O(G²) [`diff_transitions_oldscan`] on the identical fixture
/// (BEFORE). Pure CPU — runs on ANY machine (no GPU adapter). Asserts every fixture yields
/// byte-identical output on both paths, so the before/after only reflects cost.
pub fn run_anim_diff_bench() -> Vec<AnimDiffOutcome> {
    ANIM_DIFF_WORKLOADS
        .iter()
        .map(run_one_anim_diff_workload)
        .collect()
}

/// Measure one [`DiffWorkload`]'s before/after transition-diff cost.
fn run_one_anim_diff_workload(w: &DiffWorkload) -> AnimDiffOutcome {
    let (prev, next, current) = build_anim_diff_fixture(w);
    let prev_groups: usize = prev.iter().map(|l| l.groups.len()).sum();
    let next_groups: usize = next.iter().map(|l| l.groups.len()).sum();
    let marker_count = w.groups * w.group_size;

    // Equivalence check: the shipped O(N) diff and the reference O(G²) scan must agree
    // byte-for-byte on this fixture, so the before/after captures only the cost delta.
    let after_out: Vec<MarkerTransition> = diff_transitions(&prev, &next, &current);
    let before_out: Vec<MarkerTransition> = diff_transitions_oldscan(&prev, &next, &current);
    assert_eq!(
        after_out, before_out,
        "[{}] O(N) diff diverged from the O(G²) reference — before/after would be apples-to-oranges",
        w.label
    );
    let transitions = after_out.len();

    // AFTER — full p95 protocol on the shipped O(N) path (now fast even at high G).
    for _ in 0..DEFAULT_WARMUP_FRAMES {
        std::hint::black_box(diff_transitions(&prev, &next, &current));
    }
    let mut samples = Vec::with_capacity(DEFAULT_MEASURED_FRAMES);
    while samples.len() < DEFAULT_MEASURED_FRAMES {
        let start = Instant::now();
        let out = diff_transitions(&prev, &next, &current);
        let elapsed = start.elapsed();
        std::hint::black_box(out.len());
        samples.push(elapsed);
    }
    let sample_count = samples.len();
    let p95 = percentile(&mut samples, 95.0);
    let p99 = percentile(&mut samples, 99.0);

    // BEFORE — capped-sample p95 of the reference O(G²) scan (one high-G call is
    // ~hundreds of ms, so the sample budget is intentionally small).
    for _ in 0..ANIM_DIFF_OLDSCAN_WARMUP {
        std::hint::black_box(diff_transitions_oldscan(&prev, &next, &current));
    }
    let mut old_samples = Vec::with_capacity(ANIM_DIFF_OLDSCAN_SAMPLES);
    while old_samples.len() < ANIM_DIFF_OLDSCAN_SAMPLES {
        let start = Instant::now();
        let out = diff_transitions_oldscan(&prev, &next, &current);
        let elapsed = start.elapsed();
        std::hint::black_box(out.len());
        old_samples.push(elapsed);
    }
    let oldscan_sample_count = old_samples.len();
    let oldscan_p95 = percentile(&mut old_samples, 95.0);

    eprintln!(
        "marker_pass[anim-diff:{label}]: N={marker_count} ({prev_groups}→{next_groups} groups, \
         {transitions} transitions) → AFTER(O(N)) p95 {:.4} ms / p99 {:.4} ms ({sample_count} \
         samples); BEFORE(O(G²)) p95 {:.4} ms ({oldscan_sample_count} samples)",
        ms(p95),
        ms(p99),
        ms(oldscan_p95),
        label = w.label,
    );
    AnimDiffOutcome {
        label: w.label,
        marker_count,
        prev_groups,
        next_groups,
        transitions,
        p95,
        p99,
        sample_count,
        oldscan_p95,
        oldscan_sample_count,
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
fn build_shortcircuit_fixture(groups: usize) -> (Vec<LayerGrouping>, Vec<LayerGrouping>) {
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

/// Render the committed T-7 animation artifact from the four measurements. `machine` /
/// `timing` are `None` on a headless run (steady-tick GPU-write term NOT-MEASURED).
pub fn render_animation_report(
    machine: Option<&MachineSpec>,
    timing: Option<TimingMethod>,
    tick: &[AnimTickOutcome],
    diff: &[AnimDiffOutcome],
    snapshot: &AnimSnapshotOutcome,
    shortcircuit: &[AnimShortCircuitOutcome],
    warmup: usize,
) -> String {
    let mut out = String::new();
    out.push_str("# Live clustering — Phase C (T-7) animation benchmarks\n\n");
    out.push_str(
        "Three costs of the cluster break-apart / merge animation runtime, each measured \
         separately (plan §E). Measured on an **offscreen** target (no window/vsync). Regenerate \
         with:\n\n",
    );
    out.push_str("```\ncargo bench -p osm-tile-engine --features desktop\n```\n\n");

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
                "**No GPU adapter in this environment.** CPU (`{}`) only — the **CPU-tick**, \
                 **transition-diff** and **snapshot-overhead** terms (all pure CPU) are measured; \
                 the steady-tick **targeted-write** term needs a queue and is reported \
                 NOT-MEASURED. Numbers are never invented. Re-run on the reference machine to fill \
                 in the write term.\n\n",
                detect_cpu()
            ));
        }
    }

    out.push_str(&format!(
        "Warm-up discarded: {warmup}; measured samples: ≥{measured}; p95/p99 manual (nearest-rank) \
         over the sorted sample vector.\n\n",
        measured = DEFAULT_MEASURED_FRAMES
    ));

    // --- Measurement 1: steady tick (K-fixed / N-varying) -------------------
    out.push_str("## (1) Steady animation tick — K-fixed / N-varying\n\n");
    out.push_str(&format!(
        "K = **{k}** active tweens seeded among N total markers. Each measured frame runs the exact \
         per-tick work of `advance_animations`: for each of the K tweens one `slot_map` lookup + one \
         `eased_z0` (`ease` + `lerp_z0`) + the `rel_offset_z0` subtraction (**CPU-tick**), then the K \
         position-only 8-byte `write_marker_slot_position` staging calls (**targeted-write**). The \
         staged writes flush at one untimed `submit`/frame (mirrors the frame's single render \
         submit).\n\n",
        k = ANIM_TICK_K,
    ));
    out.push_str(&format!(
        "Bar (DERIVED, plan §E): full-tick p95 ≤ **{bar:.1} ms** — conservative for a write-only \
         workload (NOT the Phase-B 6.0 ms, which included a full `cluster()` recompute this path \
         avoids). O(K)-not-O(N) claim: `p95(N=10k)` within **±{tol:.0}%** of `p95(N=1k)`.\n\n",
        bar = ANIM_TICK_P95_MS,
        tol = ANIM_TICK_N_TOLERANCE * 100.0,
    ));
    out.push_str(
        "| N | K | CPU-tick p95 | CPU-tick p99 | Write p95 | Write p99 | Full-tick p95 | Full-tick p99 | Bar (≤2.0 ms) |\n",
    );
    out.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for o in tick {
        // The 2.0 ms bar's workload is the full tick (CPU + write). Headless: CPU only.
        let bar_metric = o.tick_p95.unwrap_or(o.cpu_p95);
        out.push_str(&format!(
            "| {} | {} | {:.4} ms | {:.4} ms | {} | {} | {} | {} | {} |\n",
            o.count,
            o.k,
            ms(o.cpu_p95),
            ms(o.cpu_p99),
            opt_ms(o.write_p95),
            opt_ms(o.write_p99),
            opt_ms(o.tick_p95),
            opt_ms(o.tick_p99),
            threshold_verdict(ms(bar_metric), ANIM_TICK_P95_MS),
        ));
    }
    out.push('\n');

    // O(K)-not-O(N): compare p95(1k) vs p95(10k). Prefer full tick; fall back to CPU.
    let metric = |o: &AnimTickOutcome| ms(o.tick_p95.unwrap_or(o.cpu_p95));
    let metric_label = if tick.iter().all(|o| o.tick_p95.is_some()) {
        "full-tick"
    } else {
        "CPU-tick (headless — write NOT-MEASURED)"
    };
    if let (Some(a), Some(b)) = (
        tick.iter().find(|o| o.count == 1_000),
        tick.iter().find(|o| o.count == 10_000),
    ) {
        let p1 = metric(a);
        let p10 = metric(b);
        let rel = if p1 > 0.0 {
            (p10 - p1).abs() / p1
        } else {
            0.0
        };
        let pass = rel <= ANIM_TICK_N_TOLERANCE;
        out.push_str(&format!(
            "**O(K)-not-O(N)** ({metric_label}): p95(1k) = {p1:.4} ms, p95(10k) = {p10:.4} ms → \
             |Δ| = {:.1}% vs ±{tol:.0}% → **{verdict}**. ",
            rel * 100.0,
            tol = ANIM_TICK_N_TOLERANCE * 100.0,
            verdict = if pass { "PASS" } else { "FAIL" },
        ));
        out.push_str(
            "The tick iterates only `active_tweens` (K), so a p95 flat across a 10× N is the \
             O(K)-not-O(N) signature. At these sub-millisecond magnitudes the ±tolerance is timer \
             noise; a large |Δ| with both values far under the bar is measurement jitter, not an \
             N-dependency.\n\n",
        );
    }

    // --- Measurement 2: one-time transition-diff (O(N) rewrite, before/after) ------
    out.push_str("## (2) One-time transition-diff cost — O(N) inverted index\n\n");
    out.push_str(&format!(
        "A single `diff_transitions` at a large simultaneous de-cluster: `groups` prev → `groups` \
         next (every group sheds its last members at once), plus a `current_pos` map of all N. \
         G_old ≈ G_new drives group matching at full pressure; the diff runs synchronously in the \
         crossing frame (the \"seed\" phase, not the steady tick). The matcher was rewritten from a \
         full prev-group scan per next group (**O(G_prev × G_next × group_size)**) to an inverted \
         `id → prev-group` index walked over each next group's members (**O(total members) = \
         O(N)**), with byte-identical output. **BEFORE** = the reference O(G²) scan; **AFTER** = \
         the shipped O(N) path — both on the identical fixture (equality asserted in the bench). \
         The high-G point (~10k / ~2441 groups) is the desktop-realistic crossing that the earlier \
         200-group microbench never stressed, where the O(G²) scan cost ~3.9 s (debug) — the ~1 fps \
         hitch documented in `swarm-report/live-clustering-animations-hitch2-debug.md`. The original \
         ~1k / 200-group point keeps its a-priori ≤ {bar:.1} ms bar; high-G is guarded at ≤ \
         {hg:.0} ms (well under the 16 ms frame budget).\n\n",
        bar = ANIM_DIFF_P95_MS,
        hg = ANIM_DIFF_HIGHG_BUDGET_MS,
    ));
    out.push_str(
        "| Workload | N | Prev groups | Next groups | Transitions | BEFORE O(G²) p95 | AFTER O(N) p95 | AFTER p99 | Speedup | Verdict |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for d in diff {
        // High-G rows are guarded at the frame-budget ceiling; the original 200-group
        // point keeps its tighter a-priori bar.
        let is_highg = d.prev_groups >= 1_000;
        let bar = if is_highg {
            ANIM_DIFF_HIGHG_BUDGET_MS
        } else {
            ANIM_DIFF_P95_MS
        };
        let after_ms = ms(d.p95);
        let before_ms = ms(d.oldscan_p95);
        let speedup = if after_ms > 0.0 {
            before_ms / after_ms
        } else {
            0.0
        };
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {:.4} ms | {:.4} ms | {:.4} ms | {:.1}× | {} (≤{:.0} ms) |\n",
            d.label,
            d.marker_count,
            d.prev_groups,
            d.next_groups,
            d.transitions,
            before_ms,
            after_ms,
            ms(d.p99),
            speedup,
            threshold_verdict(after_ms, bar),
            bar,
        ));
    }
    out.push('\n');
    out.push_str(
        "The BEFORE column is a capped-sample measurement (one high-G O(G²) call is hundreds of ms, \
         so a full ≥240-sample protocol would dominate the bench). It establishes the order of \
         magnitude the O(N) rewrite removed; the AFTER column is the full p95 protocol.\n\n",
    );

    // --- Measurement 3: snapshot overhead -----------------------------------
    out.push_str("## (3) Snapshot overhead (enabled vs disabled rebuild)\n\n");
    out.push_str(&format!(
        "Full `build_marker_instances` rebuild at N = {n} on a clustering-enabled layer, animations \
         DISABLED (Phase-B baseline, no grouping snapshot) vs ENABLED (per-layer snapshot built, \
         count ≥ 2 groups only). The delta is the O(clusters) snapshot-construction cost the \
         disabled path skips entirely. {groups} multi-member groups were snapshotted (the snapshot \
         is O(clusters), NOT O(N) = {n} markers).\n\n",
        n = snapshot.count,
        groups = snapshot.group_count,
    ));
    out.push_str("| N | Groups | Disabled p95 | Disabled p99 | Enabled p95 | Enabled p99 | Δ p95 (snapshot) |\n");
    out.push_str("|---:|---:|---:|---:|---:|---:|---:|\n");
    out.push_str(&format!(
        "| {} | {} | {:.4} ms | {:.4} ms | {:.4} ms | {:.4} ms | {:.4} ms |\n\n",
        snapshot.count,
        snapshot.group_count,
        ms(snapshot.disabled_p95),
        ms(snapshot.disabled_p99),
        ms(snapshot.enabled_p95),
        ms(snapshot.enabled_p99),
        snapshot.delta_p95_ms(),
    ));
    out.push_str(&format!(
        "The added snapshot cost is **{:.4} ms** at {groups} clusters over {n} markers — small and \
         O(clusters). Animations OFF add **zero** (no snapshot built at all — the disabled path is \
         byte-for-byte the Phase-B rebuild).\n",
        snapshot.delta_p95_ms(),
        groups = snapshot.group_count,
        n = snapshot.count,
    ));

    // --- Measurement 4: topology short-circuit (depot frame) ----------------
    out.push_str("\n## (4) Topology short-circuit — stable-cluster (depot) frame\n\n");
    out.push_str(&format!(
        "The per-frame decision `groupings_topologically_equal` on a **depot** frame: G stable \
         clusters of {size} members each ({movers} movers/frame that stay WITHIN their cluster, so \
         topology is unchanged and NO zoom crossing occurs). When topology is unchanged the engine \
         skips the full O(G²) `diff_transitions` + involved-position projection entirely and falls \
         through to the ordinary rebuild. The table contrasts the short-circuit cost with the full \
         diff it AVOIDS on the same fixture. Sub-budget: short-circuit p95 ≤ **{bar:.1} ms**.\n\n",
        size = ANIM_SHORTCIRCUIT_GROUP_SIZE,
        movers = ANIM_SHORTCIRCUIT_MOVERS,
        bar = ANIM_SHORTCIRCUIT_P95_MS,
    ));
    out.push_str(
        "| G (clusters) | N | Fired | Short-circuit p95 | Short-circuit p99 | Avoided diff p95 | Sub-budget (≤2.0 ms) |\n",
    );
    out.push_str("|---:|---:|---|---:|---:|---:|---|\n");
    for o in shortcircuit {
        out.push_str(&format!(
            "| {} | {} | {} | {:.4} ms | {:.4} ms | {:.4} ms | {} |\n",
            o.groups,
            o.marker_count,
            if o.short_circuited { "yes" } else { "NO" },
            ms(o.shortcircuit_p95),
            ms(o.shortcircuit_p99),
            ms(o.avoided_diff_p95),
            threshold_verdict(ms(o.shortcircuit_p95), ANIM_SHORTCIRCUIT_P95_MS),
        ));
    }
    out.push('\n');
    // Scaling contrast: short-circuit is O(G log G) (a sort + compare) vs the avoided
    // O(G²) diff; the ratio at the two G points shows the short-circuit staying flat while
    // the diff grows quadratically.
    if let (Some(a), Some(b)) = (
        shortcircuit.iter().find(|o| o.groups == 10),
        shortcircuit.iter().find(|o| o.groups == 100),
    ) {
        out.push_str(&format!(
            "From G=10 to G=100 (10× the clusters): short-circuit p95 {:.4} → {:.4} ms, while the \
             avoided diff p95 grows {:.4} → {:.4} ms. The short-circuit does NOT scale with G² — it \
             is a sort + multiset compare over the cluster count, so a depot with hundreds of stable \
             clusters and a handful of movers pays a near-flat per-frame cost instead of the \
             quadratic overlap scan.\n",
            ms(a.shortcircuit_p95),
            ms(b.shortcircuit_p95),
            ms(a.avoided_diff_p95),
            ms(b.avoided_diff_p95),
        ));
    }

    out
}

/// Render the K=N break-apart regression section appended to the animation artifact:
/// the coalesced per-frame tick cost when a whole large cluster de-clusters at once
/// (K = N). This is the workload the K-fixed-at-50 tick bench missed and the hitch lived
/// in. Each row is measured with the shipped coalesced write path; the guard is that the
/// full-tick p95 stays under [`COALESCED_TICK_BUDGET_MS`] even at K=N=9000.
pub fn render_coalesced_break_apart_section(tick: &[AnimTickOutcome]) -> String {
    let mut out = String::new();
    out.push_str("\n## (5) K=N break-apart — coalesced write (hitch regression guard)\n\n");
    out.push_str(&format!(
        "The whole-cluster de-cluster: **K = N** tweens active in the SAME frame (measurement (1) \
         fixes K=50 and never saw this). The pre-fix `advance_animations` issued K individual \
         8-byte `queue.write_buffer` calls/frame — ~10 ms (release) / ~81 ms (debug) at K=9000, the \
         ~1 FPS hitch. The shipped path coalesces to **ONE** `write_marker_slot_positions` range \
         write over a retained CPU shadow, so per-frame cost is flat and sub-millisecond. Guard: \
         full-tick p95 ≤ **{bar:.1} ms** (well under the 16 ms frame budget) at every K=N.\n\n",
        bar = COALESCED_TICK_BUDGET_MS,
    ));
    out.push_str(
        "| K = N | CPU-tick p95 | Write p95 (1 coalesced) | Full-tick p95 | Full-tick p99 | Bar (≤8.0 ms) |\n",
    );
    out.push_str("|---:|---:|---:|---:|---:|---|\n");
    for o in tick {
        let full_p95 = o.tick_p95.unwrap_or(o.cpu_p95);
        out.push_str(&format!(
            "| {} | {:.4} ms | {} | {} | {} | {} |\n",
            o.count,
            ms(o.cpu_p95),
            opt_ms(o.write_p95),
            opt_ms(o.tick_p95),
            opt_ms(o.tick_p99),
            threshold_verdict(ms(full_p95), COALESCED_TICK_BUDGET_MS),
        ));
    }
    out.push_str(
        "\nOne `write_buffer` per frame regardless of K: the write column stays flat from K=1000 to \
         K=9000 instead of scaling linearly with K, which is the fix for the break-apart storm.\n",
    );
    out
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
}
