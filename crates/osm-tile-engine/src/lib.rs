#[cfg(feature = "mobile")]
uniffi::setup_scaffolding!();

#[cfg(feature = "mobile")]
pub mod mobile;

#[cfg(feature = "mobile")]
pub use mobile::{
    MobileMarker, MobileMarkerCluster, MobileMarkerRenderItem, MobileRenderItemType,
    MobileViewport, OsmTileEngine, OsmTileEngineError,
};

// GPU core is shared by the desktop harness and the Android renderer; only the
// Android FFI inside it is gated by `target_os` (see android_renderer.rs).
#[cfg(any(feature = "desktop", feature = "android-renderer"))]
pub mod android_renderer;

// Re-exported so the desktop harness can build a camera against the public facade
// (`AndroidMapRenderer::set_camera`) without depending on `osm-renderer` directly.
#[cfg(any(feature = "desktop", feature = "android-renderer"))]
pub use osm_renderer::MapCamera;

// Re-exported so a harness can match on `AndroidMapRenderer::hit_test_at`'s result
// without depending on `osm-renderer` directly (like `MapCamera`).
#[cfg(any(feature = "desktop", feature = "android-renderer"))]
pub use osm_renderer::HitTarget;

// CPU-side vector tile tessellation (plain mesh types always compile; the lyon
// path is behind `vector`). Used by the shared GPU core's vector render path.
#[cfg(any(feature = "desktop", feature = "android-renderer"))]
mod vector_mesh;

// Instanced GPU marker pass (Phase 0: procedural SDF default points, no atlas).
// Gated on the leaf `marker-render` feature, which `desktop`/`android-renderer`
// enable and `mobile` never does (AC-26).
#[cfg(feature = "marker-render")]
mod marker_render;

// AC-6 marker-pass benchmark harness (offscreen render target, GPU-timestamp or
// CPU-poll timing, scripted pan/zoom/rotate path). Public so the out-of-crate
// `benches/marker_pass.rs` target can drive the instanced marker pass through a
// stable API without reaching into the engine's private GPU internals. Gated on
// `desktop` (the only build that runs the bench): it reads `/proc/cpuinfo` and
// creates a headless GPU device, so it must stay out of the shipped
// `android-renderer` artifact (which also enables `marker-render`).
#[cfg(feature = "desktop")]
pub use marker_render::bench as marker_bench;

// Pure tile-scheduling logic used by the shared GPU core — gate it alongside.
#[cfg(any(feature = "desktop", feature = "android-renderer", test))]
mod tile_request_queue;

#[cfg(any(feature = "desktop", feature = "android-renderer", test))]
mod tile_retention;
