use std::collections::HashSet;
use std::time::Duration;

use osm_core::TileId;
use osm_renderer::MapCamera;
#[cfg(feature = "marker-render")]
use osm_renderer::{
    ClusterAnimationConfig, Marker, MarkerId, MarkerInterpolationConfig, MarkerLayer,
};

use crate::tile_request_queue::{TileLoadRequest, TileRequestMetadata};

#[cfg(not(target_os = "android"))]
use super::FrameOverlay;
use super::cache::CpuTile;
use super::surface_handle::SurfaceSource;

// Several variants (layer + surface-lifecycle commands) are constructed only by
// the Android JNI bridge (target_os = "android"); they are dead on desktop.
// `Debug` is provided manually below rather than derived: the desktop-only
// `SetOverlay` variant carries a `Box<dyn FrameOverlay>`, which is not `Debug`.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub(crate) enum RenderCommand {
    SurfaceCreated {
        window: SurfaceSource,
    },
    SurfaceDestroyed,
    Resize {
        width_px: u32,
        height_px: u32,
        density: f64,
    },
    SetCamera(MapCamera),
    AddTileLayer {
        id: String,
        url_template: String,
        z_index: i32,
        opacity: f32,
        max_zoom: u32,
    },
    RemoveLayer(String),
    SetLayerVisible {
        id: String,
        visible: bool,
    },
    SetLayerOpacity {
        id: String,
        opacity: f32,
    },
    // No generation/metadata field: accepting a result no longer depends on the
    // generation it was fetched under (see `handle_tile_loaded`). The loader's
    // `DecodedTileResult.metadata` is consumed for the pipeline event before the
    // command is built.
    TileLoaded {
        id: TileId,
        tile: Option<CpuTile>,
        error: Option<String>,
        fetch_elapsed: Duration,
        decode_elapsed: Duration,
    },
    TileQueueStats {
        queued_pruned: u64,
        queued_stale_skipped: u64,
        queued_active_deferred: u64,
        tile_requests_started: u64,
    },
    // Desktop debug-overlay controls. Never constructed on Android (the facade
    // methods that emit them are `cfg(not(target_os = "android"))`).
    #[cfg(not(target_os = "android"))]
    SetOverlay(Box<dyn FrameOverlay>),
    #[cfg(not(target_os = "android"))]
    ClearCache,
    #[cfg(not(target_os = "android"))]
    SetPrefetchEnabled(bool),
    // Desktop-only: content insets (physical px) carving the visible region out of
    // the full surface (e.g. a HUD panel). Never emitted on Android, so the
    // Android viewport keeps zero insets.
    #[cfg(not(target_os = "android"))]
    SetContentInsets {
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
    },
    // Marker commands mirror `SetCamera`: typed payloads pushed over the same
    // channel. Gated on `marker-render` (enabled by `desktop` and
    // `android-renderer`, never `mobile`) rather than `not(android)` — markers
    // render on both GPU builds, so these are NOT desktop-only.
    #[cfg(feature = "marker-render")]
    UpsertMarkers(Vec<Marker>),
    #[cfg(feature = "marker-render")]
    SetMarkerLayer(MarkerLayer),
    #[cfg(feature = "marker-render")]
    Select {
        id: MarkerId,
        selected: bool,
    },
    // Toggle a marker's selection (marker-tap): the worker reads the authoritative
    // store state and flips it, so the caller needn't track selection. Distinct from
    // `Select`, which sets an explicit target state.
    #[cfg(feature = "marker-render")]
    ToggleMarkerSelection(MarkerId),
    // Dynamic marker position updates (Phase B, Conservative). Single + batch;
    // the batch is one send per frame so N moves coalesce to one rebuild.
    #[cfg(feature = "marker-render")]
    SetMarkerPosition {
        id: MarkerId,
        lat: f64,
        lon: f64,
    },
    #[cfg(feature = "marker-render")]
    SetMarkerPositions(Vec<(MarkerId, f64, f64)>),
    // Remove specific markers by id (single or bulk). Complements `ClearMarkers`
    // (which drops everything) — the store's `remove` was previously unexposed.
    #[cfg(feature = "marker-render")]
    RemoveMarkers(Vec<MarkerId>),
    #[cfg(feature = "marker-render")]
    ClearMarkers,
    // Central cluster-animation control (Phase C, T-5). Mirrors `SetCamera`: a typed
    // payload over the same channel, applied to `cluster_anim_config` on the worker.
    #[cfg(feature = "marker-render")]
    SetClusterAnimationConfig(ClusterAnimationConfig),
    // Global marker feed position-interpolation control. Applied to
    // `marker_interp_config` on the worker; no rebuild needed on change.
    #[cfg(feature = "marker-render")]
    SetMarkerInterpolationConfig(MarkerInterpolationConfig),
    Shutdown,
}

impl std::fmt::Debug for RenderCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RenderCommand::SurfaceCreated { window } => f
                .debug_struct("SurfaceCreated")
                .field("window", window)
                .finish(),
            RenderCommand::SurfaceDestroyed => f.write_str("SurfaceDestroyed"),
            RenderCommand::Resize {
                width_px,
                height_px,
                density,
            } => f
                .debug_struct("Resize")
                .field("width_px", width_px)
                .field("height_px", height_px)
                .field("density", density)
                .finish(),
            RenderCommand::SetCamera(camera) => f.debug_tuple("SetCamera").field(camera).finish(),
            RenderCommand::AddTileLayer {
                id,
                url_template,
                z_index,
                opacity,
                max_zoom,
            } => f
                .debug_struct("AddTileLayer")
                .field("id", id)
                .field("url_template", url_template)
                .field("z_index", z_index)
                .field("opacity", opacity)
                .field("max_zoom", max_zoom)
                .finish(),
            RenderCommand::RemoveLayer(id) => f.debug_tuple("RemoveLayer").field(id).finish(),
            RenderCommand::SetLayerVisible { id, visible } => f
                .debug_struct("SetLayerVisible")
                .field("id", id)
                .field("visible", visible)
                .finish(),
            RenderCommand::SetLayerOpacity { id, opacity } => f
                .debug_struct("SetLayerOpacity")
                .field("id", id)
                .field("opacity", opacity)
                .finish(),
            RenderCommand::TileLoaded {
                id,
                tile,
                error,
                fetch_elapsed,
                decode_elapsed,
            } => f
                .debug_struct("TileLoaded")
                .field("id", id)
                .field("tile", tile)
                .field("error", error)
                .field("fetch_elapsed", fetch_elapsed)
                .field("decode_elapsed", decode_elapsed)
                .finish(),
            RenderCommand::TileQueueStats {
                queued_pruned,
                queued_stale_skipped,
                queued_active_deferred,
                tile_requests_started,
            } => f
                .debug_struct("TileQueueStats")
                .field("queued_pruned", queued_pruned)
                .field("queued_stale_skipped", queued_stale_skipped)
                .field("queued_active_deferred", queued_active_deferred)
                .field("tile_requests_started", tile_requests_started)
                .finish(),
            #[cfg(not(target_os = "android"))]
            RenderCommand::SetOverlay(_) => f.write_str("SetOverlay(..)"),
            #[cfg(not(target_os = "android"))]
            RenderCommand::ClearCache => f.write_str("ClearCache"),
            #[cfg(not(target_os = "android"))]
            RenderCommand::SetPrefetchEnabled(enabled) => {
                f.debug_tuple("SetPrefetchEnabled").field(enabled).finish()
            }
            #[cfg(not(target_os = "android"))]
            RenderCommand::SetContentInsets {
                left,
                top,
                right,
                bottom,
            } => f
                .debug_struct("SetContentInsets")
                .field("left", left)
                .field("top", top)
                .field("right", right)
                .field("bottom", bottom)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::UpsertMarkers(markers) => {
                f.debug_tuple("UpsertMarkers").field(markers).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerLayer(layer) => {
                f.debug_tuple("SetMarkerLayer").field(layer).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::Select { id, selected } => f
                .debug_struct("Select")
                .field("id", id)
                .field("selected", selected)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::ToggleMarkerSelection(id) => {
                f.debug_tuple("ToggleMarkerSelection").field(id).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerPosition { id, lat, lon } => f
                .debug_struct("SetMarkerPosition")
                .field("id", id)
                .field("lat", lat)
                .field("lon", lon)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerPositions(positions) => f
                .debug_tuple("SetMarkerPositions")
                .field(positions)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::RemoveMarkers(ids) => {
                f.debug_tuple("RemoveMarkers").field(ids).finish()
            }
            #[cfg(feature = "marker-render")]
            RenderCommand::ClearMarkers => f.write_str("ClearMarkers"),
            #[cfg(feature = "marker-render")]
            RenderCommand::SetClusterAnimationConfig(config) => f
                .debug_tuple("SetClusterAnimationConfig")
                .field(config)
                .finish(),
            #[cfg(feature = "marker-render")]
            RenderCommand::SetMarkerInterpolationConfig(config) => f
                .debug_tuple("SetMarkerInterpolationConfig")
                .field(config)
                .finish(),
            RenderCommand::Shutdown => f.write_str("Shutdown"),
        }
    }
}

pub(crate) enum TileLoaderRequest {
    Load(TileLoadRequest),
    RetainPlan {
        generation: u64,
        current_zoom: u32,
        tile_ids: HashSet<TileId>,
    },
    // Desktop-only: purge the on-disk tile cache from the loader thread (which
    // owns the `CachedTileSource`). Forwarded by the worker on `ClearCache`.
    #[cfg(not(target_os = "android"))]
    ClearDiskCache,
    Shutdown,
}

#[derive(Debug)]
pub(crate) struct FetchedTile {
    pub(crate) request: TileLoadRequest,
    pub(crate) bytes: Result<Vec<u8>, String>,
    pub(crate) fetch_elapsed: Duration,
}

#[derive(Debug)]
pub(crate) struct DecodedTileResult {
    pub(crate) id: TileId,
    pub(crate) metadata: TileRequestMetadata,
    pub(crate) tile: Option<CpuTile>,
    pub(crate) error: Option<String>,
    pub(crate) fetch_elapsed: Duration,
    pub(crate) decode_elapsed: Duration,
}
