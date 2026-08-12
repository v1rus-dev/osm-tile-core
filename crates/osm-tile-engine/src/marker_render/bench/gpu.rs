//! The offscreen wgpu bench target: device/queue/pipeline plus the timed frame
//! drivers (GPU-timestamp or CPU-poll) for every GPU-backed scenario.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::marker_render::{
    HeadlessGpu, MarkerPipeline, build_marker_instances, create_headless_device,
};
use osm_renderer::{
    Easing, GeoPoint, LayerId, MapLayer, MapProjection, MarkerId, RenderState, RenderViewport,
};

use super::animation::{ANIM_TWEEN_DURATION, AnimTickSample, BenchTween, bench_eased_z0};
use super::config::{
    BENCH_ANIM_CONFIG, BOX_CENTER_LAT, BOX_CENTER_LON, Distribution, MachineSpec, OFFSCREEN_FORMAT,
    Scenario, TIMESTAMP_BYTES, TimingMethod, VIEWPORT_H, VIEWPORT_W, detect_cpu, detect_os,
};
use super::fixtures::{
    apply_position_drift, build_uniform, camera_at, generate_markers, install_clustered_markers,
};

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
