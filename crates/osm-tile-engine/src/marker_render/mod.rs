//! Instanced GPU marker pass.
//!
//! This module owns the engine-side marker rendering path: a single instanced
//! `draw_indexed` that paints every default-point marker (Phase 0 = procedural
//! SDF default points, no icon atlas). The pure config/model types, the marker
//! store, the stacking-order key and the geo→screen transform all live in the
//! wgpu-free `osm-renderer` crate; this module only consumes them to build GPU
//! instances. It is gated on the `marker-render` feature, which the GPU builds
//! (`desktop`/`android-renderer`) enable and a `mobile`-only build never does,
//! so the mobile dependency graph stays free of `wgpu` (AC-26).
//!
//! Scope of this task (T-7): the surface-independent device/adapter helper plus
//! the module scaffold. T-9 adds the instanced pipeline, WGSL and SDF fragment
//! shader in the sibling `pipeline` module.

mod hit_model;
mod pipeline;

// The bench module reads `/proc/cpuinfo` and stands up a headless GPU device; it
// is bench-only support and must NOT ship in the Android artifact. Gated on
// `desktop` (which enables `marker-render`), so `android-renderer` — which also
// enables `marker-render` — excludes it.
#[cfg(feature = "desktop")]
pub mod bench;

pub(crate) use hit_model::HitModelSnapshot;
#[cfg(test)]
pub(crate) use pipeline::project_marker_anchor_px;
pub(crate) use pipeline::{
    MarkerBuildOutput, MarkerInstance, MarkerPipeline, MarkerUniform, SlotOwner,
    build_marker_instances,
};

/// A windowless wgpu device plus the adapter metadata the caller needs to make
/// decisions (feature probing) and to report the reference machine (the AC-6
/// bench records the GPU/backend from `adapter_info`).
///
/// Compiled only for the desktop bench (`desktop`) and the crate's own tests;
/// never in the shipped `android-renderer` artifact (no headless-device creation
/// there — see the `bench` module gate above).
#[cfg(any(feature = "desktop", test))]
pub(crate) struct HeadlessGpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Adapter identity (GPU name, backend, device type, driver) — the AC-6 bench
    /// records this verbatim as the reference-machine spec.
    pub adapter_info: wgpu::AdapterInfo,
    /// The features actually enabled on the device — the intersection of the
    /// requested set with what the adapter supports (see below).
    pub features: wgpu::Features,
}

/// Create a wgpu device/queue WITHOUT a window surface.
///
/// `GpuSurface::new` always needs a real window (`SurfaceSource::Desktop`/
/// `Android`); the AC-2 single-draw-call check and the AC-6 offscreen bench
/// (T-11) both need a device but no window. This mirrors the windowed device
/// creation in `android_renderer.rs` (`request_adapter` → `request_device`) but
/// passes `compatible_surface: None` so no surface is required.
///
/// `desired_features` lets the caller opt into extra capabilities: the shipped
/// windowed device stays `Features::empty()`, and ONLY the bench device (T-11)
/// asks for `Features::TIMESTAMP_QUERY` — this helper never forces it on the
/// render path. The requested set is **intersected with the adapter's supported
/// features** so a missing capability degrades gracefully (the returned
/// `features` says what was actually enabled) instead of failing device creation
/// — the bench uses that to choose GPU-timestamp vs CPU-poll timing.
///
/// Returns `None` when no adapter is available (e.g. a headless CI sandbox with
/// no GPU), so callers (tests/bench) can skip gracefully instead of failing.
///
/// Same gate as [`HeadlessGpu`]: desktop bench + tests only, never shipped in the
/// Android artifact.
#[cfg(any(feature = "desktop", test))]
pub(crate) async fn create_headless_device(
    desired_features: wgpu::Features,
) -> Option<HeadlessGpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            // No surface: this is the whole point of the headless helper.
            compatible_surface: None,
            // wgpu 30 limit bucketing (a fingerprinting mitigation for
            // untrusted/web content); `false` keeps the adapter's real limits,
            // matching the windowed device in `android_renderer.rs`.
            apply_limit_buckets: false,
        })
        .await
        .ok()?;
    let adapter_info = adapter.get_info();
    // Only request features the adapter actually supports, so an adapter without
    // TIMESTAMP_QUERY still yields a device (the bench then falls back to CPU-poll
    // timing) rather than `None` (which the caller reads as "no GPU at all").
    let features = desired_features & adapter.features();
    let required_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("osm-marker-headless-device"),
            required_features: features,
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .ok()?;
    Some(HeadlessGpu {
        device,
        queue,
        adapter_info,
        features,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Smoke test for the surface-independent device helper. If no adapter is
    // available (headless sandbox without a GPU), it skips gracefully — it must
    // NOT fail CI on a machine without a GPU.
    #[test]
    fn headless_device_creates_or_skips() {
        let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
        // Shipped-device parity: request no extra features here (TIMESTAMP_QUERY
        // is the bench device's concern, T-11 — never the smoke test's).
        match runtime.block_on(create_headless_device(wgpu::Features::empty())) {
            Some(gpu) => {
                // Device is usable: a tiny buffer allocation must succeed.
                let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("marker-headless-smoke-buffer"),
                    size: 16,
                    usage: wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                assert_eq!(buffer.size(), 16);
            }
            None => {
                log::info!(
                    "create_headless_device: no GPU adapter available, skipping device smoke test"
                );
            }
        }
    }
}
