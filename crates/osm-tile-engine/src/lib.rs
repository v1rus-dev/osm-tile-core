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

// CPU-side vector tile tessellation (plain mesh types always compile; the lyon
// path is behind `vector`). Used by the shared GPU core's vector render path.
#[cfg(any(feature = "desktop", feature = "android-renderer"))]
mod vector_mesh;

// Pure tile-scheduling logic used by the shared GPU core — gate it alongside.
#[cfg(any(feature = "desktop", feature = "android-renderer", test))]
mod tile_request_queue;

#[cfg(any(feature = "desktop", feature = "android-renderer", test))]
mod tile_retention;
