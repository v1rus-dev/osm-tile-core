use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
#[cfg(not(target_os = "android"))]
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use osm_loader::{CachedTileSource, FileTileCache, HttpTileSource, TileFormat};
use osm_renderer::{HitTarget, LayerId, MapCamera, MapLayer, RenderState, RenderViewport, TileLayer};
#[cfg(feature = "marker-render")]
use osm_renderer::{
    ClusterAnimationConfig, Marker, MarkerId, MarkerInterpolationConfig, MarkerLayer, TileError,
    validate_latitude, validate_longitude,
};

use crate::marker_render::HitModelSnapshot;
#[cfg(feature = "mobile")]
use crate::mobile::OsmTileEngine;

#[cfg(not(target_os = "android"))]
use super::FrameOverlay;
use super::cache::build_decoder;
use super::command::{RenderCommand, TileLoaderRequest};
use super::logging::{log_error, log_info, log_warn};
#[cfg(not(target_os = "android"))]
use super::surface_handle::{DesktopWindowHandle, SurfaceSource};
use super::telemetry::{PipelineTelemetry, TelemetrySnapshot};
use super::{DEFAULT_TILE_LAYER_ID, RendererWorker, tile_loader_loop};

/// Cross-thread hit-test inputs published by the worker on every committed rebuild
/// and camera/viewport change, read on the caller thread by [`AndroidMapRenderer::hit_test_at`].
///
/// The worker owns the authoritative [`MarkerStore`]; the caller thread cannot reach
/// it, so the worker publishes an owned [`HitModelSnapshot`] (behind an `Arc` so the
/// query clones only a refcount, not the model) plus the camera and viewport that
/// were current when it was committed. `viewport` is `None` until the first
/// `Resize` — the query returns no hit before a surface size is known. Mirrors the
/// `stats: Arc<Mutex<..>>` publication pattern.
pub(crate) struct PublishedHitState {
    pub(crate) model: Arc<HitModelSnapshot>,
    pub(crate) camera: MapCamera,
    pub(crate) viewport: Option<RenderViewport>,
    // True while a cluster break-apart/merge tween is in flight: the GPU shows
    // interpolated positions the published `model` does not track, so `hit_test_at`
    // must decline rather than resolve against a stale footprint. Set at seed, cleared
    // by the settle rebuild's `commit_full_rebuild` (both branches) — see
    // `publish_hit_state`.
    pub(crate) transition_active: bool,
}

pub struct AndroidMapRenderer {
    commands: Sender<RenderCommand>,
    tile_requests: Sender<TileLoaderRequest>,
    worker: Option<JoinHandle<()>>,
    tile_loader: Option<JoinHandle<()>>,
    // Telemetry + simulated-latency plumbing. Harmless on Android (the facade
    // that reads/writes them is desktop-only), so left unconditional.
    pub(crate) stats: Arc<Mutex<TelemetrySnapshot>>,
    latency_ms: Arc<AtomicU64>,
    // Cross-thread hit-test inputs (marker model + camera/viewport) published by the
    // worker; read by `hit_test_at` on the caller thread. Same Arc-sharing model as
    // `stats`.
    hit_state: Arc<Mutex<PublishedHitState>>,
}

impl AndroidMapRenderer {
    pub fn new(
        tile_url_template: String,
        cache_dir: String,
        format: TileFormat,
        max_zoom: u32,
    ) -> Result<Self, String> {
        log_info(format!(
            "creating Android renderer url_template={} cache_dir={} format={:?} max_zoom={}",
            tile_url_template, cache_dir, format, max_zoom
        ));
        let http_source =
            HttpTileSource::with_format(tile_url_template.clone(), format).map_err(|error| {
                let message = error.to_string();
                log_error(format!("failed to create HTTP tile source: {message}"));
                message
            })?;
        let cache = FileTileCache::new(PathBuf::from(cache_dir));
        let source = CachedTileSource::new(http_source, cache);
        Self::with_source(source, tile_url_template, format, max_zoom)
    }

    fn with_source(
        source: CachedTileSource<HttpTileSource>,
        tile_url_template: String,
        format: TileFormat,
        max_zoom: u32,
    ) -> Result<Self, String> {
        let decoder = build_decoder(format)?;
        let mut state = RenderState::new();
        let mut primary_layer = TileLayer::new(
            LayerId::new(DEFAULT_TILE_LAYER_ID).map_err(|error| error.to_string())?,
            tile_url_template,
            0,
        );
        // Deepest zoom the primary source actually serves. Drives the prefetch cap
        // (visible_source_max_zoom) and, via the Kotlin bridge, the interactive-zoom
        // clamp. Clamp to the engine ceiling so a bad value can't fail layer validation.
        primary_layer.max_zoom = max_zoom.min(osm_core::MAX_ZOOM);
        state
            .layers_mut()
            .add_or_replace(MapLayer::Tile(primary_layer))
            .map_err(|error| error.to_string())?;

        let (commands, receiver) = mpsc::channel();
        let (tile_requests, tile_request_receiver) = mpsc::channel();
        let stats = Arc::new(Mutex::new(TelemetrySnapshot::default()));
        let latency_ms = Arc::new(AtomicU64::new(0));
        // Seed the published hit state with the initial camera (no viewport / empty
        // model yet — both land on the first Resize + rebuild).
        let hit_state = Arc::new(Mutex::new(PublishedHitState {
            model: Arc::new(HitModelSnapshot::new()),
            camera: state.camera(),
            viewport: None,
            transition_active: false,
        }));
        // Shared pipeline telemetry: loader writes stage counts + events, worker
        // samples them into each snapshot (same Arc-sharing model as latency_ms).
        let pipeline_telemetry = PipelineTelemetry::new();
        let tile_loader_commands = commands.clone();
        let tile_loader_source = source.clone();
        let tile_loader_latency = latency_ms.clone();
        let tile_loader_pipeline = pipeline_telemetry.clone();
        let tile_loader = thread::Builder::new()
            .name("osm-map-tile-loader".to_owned())
            .spawn(move || {
                log_info("tile loader thread started");
                tile_loader_loop(
                    tile_loader_source,
                    tile_loader_commands,
                    tile_request_receiver,
                    decoder,
                    tile_loader_latency,
                    tile_loader_pipeline,
                )
            })
            .map_err(|error| {
                let message = error.to_string();
                log_error(format!("failed to spawn tile loader thread: {message}"));
                message
            })?;
        let worker_tile_requests = tile_requests.clone();
        let worker_stats = stats.clone();
        let worker_pipeline = pipeline_telemetry.clone();
        let worker_hit_state = hit_state.clone();
        let worker = thread::Builder::new()
            .name("osm-map-renderer".to_owned())
            .spawn(move || {
                log_info("renderer worker thread started");
                RendererWorker::new(
                    state,
                    worker_tile_requests,
                    format,
                    worker_stats,
                    worker_pipeline,
                    Some(worker_hit_state),
                )
                .run(receiver)
            })
            .map_err(|error| {
                let message = error.to_string();
                log_error(format!("failed to spawn renderer worker thread: {message}"));
                message
            })?;

        Ok(Self {
            commands,
            tile_requests,
            worker: Some(worker),
            tile_loader: Some(tile_loader),
            stats,
            latency_ms,
            hit_state,
        })
    }

    #[cfg(feature = "mobile")]
    pub(crate) fn from_engine(engine: Arc<OsmTileEngine>, max_zoom: u32) -> Result<Self, String> {
        // The mobile OsmTileEngine is raster-only (raw-bytes tile source), so the
        // renderer built from it runs the raster path.
        Self::with_source(
            engine.shared_source(),
            engine.tile_url_template(),
            TileFormat::Raster,
            max_zoom,
        )
    }

    pub(crate) fn send(&self, command: RenderCommand) {
        if self.commands.send(command).is_err() {
            log_warn("failed to send renderer command: renderer worker is gone");
        }
    }
}

// Public desktop facade: thin typed wrappers over the internal command channel so
// an out-of-crate harness (the winit `desktop` example) can drive the renderer
// without touching the internal `RenderCommand`/`SurfaceSource` types. Off-Android
// only — the Android path drives the same channel through `jni_bridge`.
#[cfg(not(target_os = "android"))]
impl AndroidMapRenderer {
    /// Attach a desktop window/display handle as the render surface.
    pub fn surface_created(&self, window: Box<dyn DesktopWindowHandle>) {
        self.send(RenderCommand::SurfaceCreated {
            window: SurfaceSource::Desktop(window),
        });
    }

    /// Update the surface size (physical pixels) and display density.
    pub fn resize(&self, width_px: u32, height_px: u32, density: f64) {
        self.send(RenderCommand::Resize {
            width_px,
            height_px,
            density,
        });
    }

    /// Update the map camera (center, zoom, bearing, pitch).
    pub fn set_camera(&self, camera: MapCamera) {
        self.send(RenderCommand::SetCamera(camera));
    }

    /// Set content insets (physical px) carving the visible region out of the full
    /// surface — e.g. an opaque HUD panel overlapping the surface. The map centers
    /// and rotates about the visible region; rendering still covers the whole
    /// surface. Persisted across resizes until changed.
    pub fn set_content_insets(&self, left: f64, top: f64, right: f64, bottom: f64) {
        self.send(RenderCommand::SetContentInsets {
            left,
            top,
            right,
            bottom,
        });
    }

    /// Latest per-frame telemetry snapshot (cloned out of the shared mutex).
    pub fn latest_stats(&self) -> TelemetrySnapshot {
        self.stats
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Install a frame overlay composited into every map frame (single submit).
    pub fn set_overlay(&self, overlay: Box<dyn FrameOverlay>) {
        self.send(RenderCommand::SetOverlay(overlay));
    }

    /// Drop all RAM/GPU tile caches and purge the on-disk tile cache.
    pub fn clear_cache(&self) {
        self.send(RenderCommand::ClearCache);
    }

    /// Enable/disable tile prefetch. When disabled, only tiles in the current
    /// visible set are requested and uploaded (no periphery/look-ahead/child).
    pub fn set_prefetch_enabled(&self, enabled: bool) {
        self.send(RenderCommand::SetPrefetchEnabled(enabled));
    }

    /// Inject an artificial per-tile network delay (milliseconds; 0 disables it)
    /// applied on the tile-loader thread before each fetch. Debug/testing aid.
    pub fn set_simulated_latency_ms(&self, ms: u64) {
        self.latency_ms.store(ms, Ordering::Relaxed);
    }
}

// Marker facade: typed wrappers over the command channel, mirroring `set_camera`.
// Gated on `marker-render` (not `not(target_os = "android")`) so markers are
// drivable on BOTH GPU builds — desktop and android-renderer — and absent from a
// `mobile`-only build.
#[cfg(feature = "marker-render")]
impl AndroidMapRenderer {
    /// Insert-or-replace markers in the shared marker store.
    pub fn upsert_markers(&self, markers: Vec<Marker>) {
        self.send(RenderCommand::UpsertMarkers(markers));
    }

    /// Add or replace a marker layer (matched by its `LayerId`).
    pub fn set_marker_layer(&self, layer: MarkerLayer) {
        self.send(RenderCommand::SetMarkerLayer(layer));
    }

    /// Select or deselect a marker by id.
    pub fn set_marker_selected(&self, id: MarkerId, selected: bool) {
        self.send(RenderCommand::Select { id, selected });
    }

    /// Toggle a marker's selection (marker-tap). Enqueues a command the worker applies
    /// against the authoritative store, so the caller needn't know the current state.
    /// Fire-and-forget over the same channel as `set_marker_selected`.
    pub fn toggle_marker_selection(&self, id: MarkerId) {
        self.send(RenderCommand::ToggleMarkerSelection(id));
    }

    /// Hit-test a screen point (physical px, `x` right / `y` down) against the markers
    /// and cluster representatives of the last committed rebuild, returning the
    /// top-most [`HitTarget`] under the point or `None` (empty space / no surface yet).
    ///
    /// Runs on the CALLER thread off a cross-thread snapshot: it locks `hit_state` only
    /// long enough to clone the model `Arc` and copy the camera/viewport, releases the
    /// lock, then runs the pure `osm_renderer::hit_test`. Returns `None` before the
    /// first `Resize` (no viewport) or if the transform rejects the inputs.
    ///
    /// Hit-testing is suppressed (returns `None`) during a cluster break-apart/merge
    /// tween — the GPU shows interpolated positions the published snapshot doesn't
    /// track (I4 may add live-position hit-testing).
    pub fn hit_test_at(&self, screen_point: (f64, f64)) -> Option<HitTarget> {
        let (model, camera, viewport) = {
            let published = self.hit_state.lock().ok()?;
            if published.transition_active {
                return None;
            }
            (
                published.model.clone(),
                published.camera,
                published.viewport?,
            )
        };
        let candidates = model.candidates();
        osm_renderer::hit_test(&candidates, camera, viewport, screen_point)
            .ok()
            .flatten()
    }

    /// The zoom at which the tapped cluster (`members`) breaks apart when its whole
    /// claiming layer is re-clustered — the target zoom for an animated dissolve-zoom.
    /// Runs on the CALLER thread off the published snapshot (same lock discipline as
    /// [`hit_test_at`](Self::hit_test_at)): lock, clone the model `Arc`, release, then
    /// scan. `None` when no clustering layer owns the members (empty slice, stale ids,
    /// or the owning layer no longer clusters). Not suppressed during a transition —
    /// it reads only geo positions + grouping params, not interpolated screen state.
    pub fn cluster_dissolve_zoom(&self, members: &[MarkerId]) -> Option<u32> {
        let model = {
            let published = self.hit_state.lock().ok()?;
            published.model.clone()
        };
        model.dissolve_zoom_for(members)
    }

    /// The tapped cluster's geo centroid + its dissolve zoom, resolved together in ONE
    /// lookup — the target for an animated fly-to-and-zoom that centers the cluster.
    /// Same lock discipline as [`cluster_dissolve_zoom`](Self::cluster_dissolve_zoom)
    /// (lock, clone the model `Arc`, release, then look up). `None` when no cluster/
    /// layer owns the members (empty slice, stale ids, or no snapshot yet).
    pub fn cluster_focus_target(
        &self,
        members: &[MarkerId],
    ) -> Option<(osm_renderer::GeoPoint, u32)> {
        let model = {
            let published = self.hit_state.lock().ok()?;
            published.model.clone()
        };
        model.cluster_focus_target(members)
    }

    /// Update a marker's authoritative stored position (AC-8). Flows through the
    /// same `RenderCommand` channel as the other marker mutators; the worker
    /// bumps the store generation so the AC-25 dirty gate rebuilds once next
    /// frame (Conservative — no separate position channel). lat/lon are
    /// validated up front (mirroring `Marker::new`), returning the existing
    /// [`TileError`] on an invalid coordinate — no panic, no silent clamp
    /// (AC-15). An unknown/removed id is a silent no-op on the worker.
    ///
    /// Unlike `MarkerStore::set_position` (which returns `Result<bool, TileError>`
    /// where `false` = unknown-id no-op), this facade returns `Result<(), TileError>`
    /// and does NOT surface the no-op/unknown-id signal: the update is dispatched
    /// fire-and-forget over the async `RenderCommand` channel, so whether the id
    /// existed cannot be reported synchronously here.
    pub fn set_marker_position(&self, id: MarkerId, lat: f64, lon: f64) -> Result<(), TileError> {
        validate_latitude(lat)?;
        validate_longitude(lon)?;
        self.send(RenderCommand::SetMarkerPosition { id, lat, lon });
        Ok(())
    }

    /// Batch form of [`Self::set_marker_position`] (AC-8): one channel send and
    /// one coalesced rebuild for the whole slice — load-bearing for the AC-13
    /// bench (N moves ≠ N sends). Every entry's lat/lon is validated first, so
    /// any invalid coordinate rejects the whole call before sending (no partial
    /// send). On the worker it is best-effort partial success — unknown ids are
    /// skipped and a duplicate id → last write wins (AC-15).
    ///
    /// Like [`Self::set_marker_position`], the returned `Result<(), TileError>`
    /// carries only the up-front validation outcome, NOT the worker's per-id
    /// applied/no-op result: the batch is dispatched fire-and-forget over the
    /// async `RenderCommand` channel and cannot synchronously report which ids
    /// existed.
    pub fn set_marker_positions(
        &self,
        positions: &[(MarkerId, f64, f64)],
    ) -> Result<(), TileError> {
        for &(_, lat, lon) in positions {
            validate_latitude(lat)?;
            validate_longitude(lon)?;
        }
        self.send(RenderCommand::SetMarkerPositions(positions.to_vec()));
        Ok(())
    }

    /// Remove all markers from the shared marker store. Needed because
    /// `upsert_markers` only inserts/replaces and can never shrink the set — a
    /// caller respawning a smaller set (or clearing entirely) must clear first,
    /// otherwise stale markers linger. Thin wrapper over `MarkerStore::clear`.
    pub fn clear_markers(&self) {
        self.send(RenderCommand::ClearMarkers);
    }

    /// Remove specific markers by id (bulk). Complements `clear_markers` (which drops
    /// everything) — the caller keeps the rest of the set. Unknown ids are silently
    /// skipped on the worker. Fire-and-forget over the same channel as
    /// `upsert_markers`; the store bump arms exactly one rebuild.
    pub fn remove_markers(&self, ids: Vec<MarkerId>) {
        self.send(RenderCommand::RemoveMarkers(ids));
    }

    /// Remove a single marker by id — convenience over [`Self::remove_markers`].
    pub fn remove_marker(&self, id: MarkerId) {
        self.send(RenderCommand::RemoveMarkers(vec![id]));
    }

    /// Set the central cluster break-apart / merge animation config at runtime — one
    /// toggle for ALL clusters (Phase C). Fire-and-forget over the same
    /// `RenderCommand` channel as the other setters (mirroring `set_camera`); the
    /// worker stores it and applies it on the next rebuild. Flip `enabled` to switch
    /// between animated transitions and the instant cluster swap.
    pub fn set_cluster_animation_config(&self, config: ClusterAnimationConfig) {
        self.send(RenderCommand::SetClusterAnimationConfig(config));
    }

    /// Set the global marker feed position-interpolation config at runtime — the
    /// default for markers whose `MarkerOptions::interpolate` is `None`. Fire-and-forget
    /// over the same channel as `set_cluster_animation_config`; the worker stores it and
    /// applies it to the NEXT position update (in-flight glides are not retargeted).
    pub fn set_marker_interpolation_config(&self, config: MarkerInterpolationConfig) {
        self.send(RenderCommand::SetMarkerInterpolationConfig(config));
    }
}

impl Drop for AndroidMapRenderer {
    fn drop(&mut self) {
        log_info("dropping Android renderer");
        let _ = self.commands.send(RenderCommand::Shutdown);
        let _ = self.tile_requests.send(TileLoaderRequest::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Some(tile_loader) = self.tile_loader.take() {
            let _ = tile_loader.join();
        }
    }
}
