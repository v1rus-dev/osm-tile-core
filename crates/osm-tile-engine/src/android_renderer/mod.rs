// `RendererWorker` moved into the `worker` subtree, so nothing in this file names
// these any more — they stay reachable for the `use super::*` test module only.
#[cfg(test)]
use std::collections::{HashMap, HashSet};
// The loader's channel plumbing moved into `tile_loader`, so bare `mpsc` is now
// named only by the `use super::*` test module.
#[cfg(test)]
use std::sync::mpsc;
#[cfg(test)]
use std::sync::Mutex;
// `jni_bridge` resolves the engine-handle type through its own `use super::*`, so
// `Arc` stays live on the Android+mobile graph as well as for the test module.
#[cfg(any(test, all(feature = "mobile", target_os = "android")))]
use std::sync::Arc;
#[cfg(test)]
use std::time::{Duration, Instant};

// Only the Android JNI bridge names the engine handle here now (the facade's
// `from_engine` moved with it into `facade`), so the import is Android-only.
#[cfg(all(feature = "mobile", target_os = "android"))]
use crate::mobile::OsmTileEngine;
#[cfg(test)]
use crate::tile_request_queue::{TileLoadRequest, TileRequestLane, TileRequestMetadata};
// The scheduler itself lives in `tile_loader` now; the tests still construct one.
#[cfg(test)]
use crate::tile_request_queue::TileRequestScheduler;
// JNI bindings are Android-only; the GPU core compiles without them off-Android.
#[cfg(target_os = "android")]
use jni::JNIEnv;
#[cfg(target_os = "android")]
use jni::objects::{JClass, JObject, JString};
#[cfg(target_os = "android")]
use jni::sys::{jboolean, jdouble, jdoubleArray, jfloat, jint, jlong};
// Re-exported so the out-of-crate desktop harness can name tile ids in the HUD
// pipeline event log without depending on `osm-core` directly.
pub use osm_core::TileId;
// The raster upload path moved into `gpu::upload`; the tests still build tiles.
#[cfg(test)]
use osm_loader::content::RasterTile;
// Re-exported so the desktop harness / JNI can name the format on the public
// constructor without depending on `osm-loader` directly.
pub use osm_loader::TileFormat;
#[cfg(test)]
use osm_renderer::{LayerId, MapLayer, RenderState, RenderViewport, TileLayer, TilePlanPriority};
// The JNI `set_camera` bridge builds a camera from raw doubles, so this one name
// is also live on Android.
#[cfg(any(test, target_os = "android"))]
use osm_renderer::MapCamera;
// Marker command payloads — only reachable behind the GPU marker pass, so gated
// with the `marker-render` feature (never in a `mobile`-only graph).
// Hit-test plumbing types. `android_renderer` only ever compiles with `marker-render`
// on (both `desktop` and `android-renderer` enable it), so these resolve; the
// ungated tile tests that construct a `RendererWorker` still pass a
// `PublishedHitState` seed, so the name stays feature-ungated for the test module.
#[cfg(test)]
use crate::marker_render::HitModelSnapshot;
#[cfg(all(test, feature = "marker-render"))]
use osm_renderer::{
    ClusterAnimationConfig, Easing, Marker, MarkerId, MarkerInterpolationConfig, MarkerLayer,
};

mod budget;
mod cache;
mod command;
mod facade;
mod geometry;
mod gpu;
mod logging;
mod shaders;
mod surface_handle;
mod telemetry;
mod tile_loader;
mod worker;

// The worker owned the last in-file users of these; they are now reached only by
// the `use super::*` test module (the sibling modules import what they need).
#[cfg(test)]
use self::budget::*;
#[cfg(test)]
use self::cache::*;
#[cfg(any(test, target_os = "android"))]
use self::command::*;
pub use self::facade::*;
#[cfg(test)]
use self::geometry::*;
#[cfg(test)]
use self::gpu::*;
// `FrameOverlay` is the public desktop seam for compositing an out-of-crate HUD into
// the map frame, so it stays reachable at `android_renderer::FrameOverlay` (it does
// not exist on Android, where a plain glob would have nothing `pub` to re-export).
#[cfg(not(target_os = "android"))]
pub use self::gpu::FrameOverlay;
// Shader sources/attributes are consumed by `gpu` now; the tests still reach for
// the sRGB helpers through `use super::*`.
#[cfg(test)]
use self::shaders::*;
// The JNI bridge's `use super::*` is the last in-crate consumer of the bare
// surface-handle names, so the glob is Android-only now.
#[cfg(target_os = "android")]
use self::surface_handle::*;
// `DesktopWindowHandle` names the public desktop facade's surface parameter, so it
// stays reachable at `android_renderer::DesktopWindowHandle` (it does not exist on
// Android, where a plain glob would have nothing `pub` to re-export).
#[cfg(not(target_os = "android"))]
pub use self::surface_handle::DesktopWindowHandle;
pub use self::telemetry::*;
use self::tile_loader::*;
use self::worker::*;

const DEFAULT_TILE_LAYER_ID: &str = "base";

#[cfg(test)]
mod tests;

// JNI entry points are Android-only FFI; excluded from the desktop GPU core.
#[cfg(target_os = "android")]
mod jni_bridge;
