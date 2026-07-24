package yegor.cheprasov.osmtileengine

import android.animation.Animator
import android.animation.AnimatorListenerAdapter
import android.animation.ValueAnimator
import android.os.Handler
import android.os.Looper
import android.view.Surface
import android.view.animation.DecelerateInterpolator
import androidx.annotation.Keep
import java.lang.ref.WeakReference
import kotlin.math.PI
import kotlin.math.atan
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sinh

internal const val DEFAULT_CACHE_DIR = "tile-cache"
internal const val TILE_SIZE_PX = 256.0
internal const val MIN_LAT = -85.05112878
internal const val MAX_LAT = 85.05112878
internal const val MIN_ZOOM = 0.0
internal const val MAX_ZOOM = 30.0
internal const val MAX_TRANSIENT_ZOOM_OVERSHOOT = 1.0
internal const val MAX_PITCH = 85.0

/**
 * Default per-tile-layer max zoom. Equal to the engine ceiling ([MAX_ZOOM]), so a layer that
 * does not set its own value keeps the historical behavior (interactive zoom capped at 30, no
 * prefetch cap). Set a lower value per source (e.g. 19 for OSM.org) to stop the user zooming
 * past the deepest tiles the source serves.
 */
const val DEFAULT_TILE_MAX_ZOOM: Int = 30

@Keep
data class OsmCoordinate(
    val lat: Double,
    val lon: Double,
)

@Keep
data class OsmBounds(
    val south: Double,
    val west: Double,
    val north: Double,
    val east: Double,
)

@Keep
data class OsmCamera(
    val centerLat: Double = 0.0,
    val centerLon: Double = 0.0,
    val zoom: Double = 0.0,
    val bearing: Double = 0.0,
    val pitch: Double = 0.0,
)

/**
 * Snapshot of the engine's live render telemetry, surfaced for a debug FPS/frame-time HUD.
 * Mirrors the fixed `double[]` layout produced by the native `nativeGetTelemetry` bridge.
 */
@Keep
data class TelemetrySnapshotData(
    val fps: Double,
    val frameMs: Double,
    val renderMs: Double,
    val visibleTiles: Int,
    val drawnTiles: Int,
    /** Worst single frame time (ms) within the current ~1s engine interval. */
    val maxFrameMs: Double,
) {
    /**
     * Minimum instantaneous fps for the current interval (`1000 / maxFrameMs`), i.e. the fps of
     * the worst frame. `0.0` when idle (no frame produced yet). Derived, not part of the wire
     * layout — the session minimum is tracked separately in [OsmMapController.getSessionMinFps].
     */
    val minFps: Double get() = if (maxFrameMs > 0.0) 1000.0 / maxFrameMs else 0.0

    companion object {
        val EMPTY = TelemetrySnapshotData(0.0, 0.0, 0.0, 0, 0, 0.0)
    }
}

@Keep
enum class CameraChangeReason {
    GESTURE,
    PROGRAMMATIC,
    RESTORE,
}

@Keep
enum class MinimumZoomMode {
    COVER_VIEWPORT,
    FIT_WIDTH,
}

@Keep
data class ZoomLimitConfig(
    val minimumMode: MinimumZoomMode = MinimumZoomMode.COVER_VIEWPORT,
    val rubberBandZoom: Double = 0.35,
)

@Keep
fun interface OnCameraChangedListener {
    fun onCameraChanged(camera: OsmCamera, reason: CameraChangeReason)
}

/**
 * Subscription for live render telemetry. The controller adapts the engine's polled data into
 * push-style callbacks (mirrors [OnCameraChangedListener]); a future Compose layer wraps this in
 * a Flow. Callbacks arrive on the main thread at the controller's telemetry cadence.
 */
@Keep
fun interface OnTelemetryListener {
    fun onTelemetryChanged(telemetry: TelemetrySnapshotData)
}

private data class TileLayerState(
    val layerId: String,
    val urlTemplate: String?,
    val zIndex: Int,
    val opacity: Float,
    val visible: Boolean,
    val maxZoom: Int,
)

private data class PendingFitBoundsRequest(
    val bounds: OsmBounds,
    val paddingDp: Float,
    val durationMs: Long,
)

internal object OsmNativeLibrary {
    @Volatile private var loaded = false

    fun ensureLoaded() {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            System.loadLibrary("osm_tile_engine")
            loaded = true
        }
    }
}

internal fun wrapLongitude(value: Double): Double {
    var lon = value
    while (lon < -180.0) lon += 360.0
    while (lon > 180.0) lon -= 360.0
    return lon
}

internal fun wrapWorldCoordinate(value: Double, worldSize: Double): Double {
    if (worldSize <= 0.0) return 0.0
    var wrapped = value % worldSize
    if (wrapped < 0.0) {
        wrapped += worldSize
    }
    return wrapped
}

internal fun worldSizePx(zoom: Double): Double = TILE_SIZE_PX * 2.0.pow(zoom)

internal fun nearestZoomLevel(zoom: Double): Double =
    floor(zoom + 0.5).coerceIn(MIN_ZOOM, MAX_ZOOM)

internal fun nearestZoomLevel(zoom: Double, minZoom: Double, maxZoom: Double): Double =
    floor(zoom + 0.5).coerceIn(minZoom, maxZoom)

internal fun OsmCoordinate.normalized(): OsmCoordinate {
    require(lat.isFinite()) { "Coordinate latitude must be finite" }
    require(lon.isFinite()) { "Coordinate longitude must be finite" }
    require(lat in -90.0..90.0) { "Coordinate latitude must be in -90..90" }
    return copy(
        lat = lat.coerceIn(MIN_LAT, MAX_LAT),
        lon = wrapLongitude(lon),
    )
}

internal fun OsmBounds.normalized(): OsmBounds {
    require(south.isFinite() && north.isFinite()) { "Bounds latitude must be finite" }
    require(west.isFinite() && east.isFinite()) { "Bounds longitude must be finite" }
    require(south in -90.0..90.0) { "Bounds south must be in -90..90" }
    require(north in -90.0..90.0) { "Bounds north must be in -90..90" }
    require(south <= north) { "Bounds south must be less than or equal to north" }

    return copy(
        south = south.coerceIn(MIN_LAT, MAX_LAT),
        north = north.coerceIn(MIN_LAT, MAX_LAT),
        west = wrapLongitude(west),
        east = wrapLongitude(east),
    )
}

internal fun OsmCamera.normalized(): OsmCamera =
    copy(
        centerLat = centerLat.coerceIn(MIN_LAT, MAX_LAT),
        centerLon = wrapLongitude(centerLon),
        zoom = zoom.coerceIn(
            MIN_ZOOM - MAX_TRANSIENT_ZOOM_OVERSHOOT,
            MAX_ZOOM + MAX_TRANSIENT_ZOOM_OVERSHOOT,
        ),
        pitch = pitch.coerceIn(0.0, MAX_PITCH),
    )

internal fun longitudeToNormalizedX(value: Double): Double = (wrapLongitude(value) + 180.0) / 360.0

internal fun latitudeToNormalizedY(value: Double): Double {
    val clamped = value.coerceIn(MIN_LAT, MAX_LAT)
    val sinLat = sin(clamped * PI / 180.0)
    return 0.5 - ln((1.0 + sinLat) / (1.0 - sinLat)) / (4.0 * PI)
}

internal fun normalizedXToLongitude(value: Double): Double {
    val wrapped = value - floor(value)
    return wrapLongitude(wrapped * 360.0 - 180.0)
}

internal fun normalizedYToLatitude(value: Double): Double {
    val clamped = value.coerceIn(0.0, 1.0)
    val mercator = PI * (1.0 - 2.0 * clamped)
    return atan(sinh(mercator)) * 180.0 / PI
}

@Keep
class OsmMapController private constructor(
    private var engine: OsmTileEngine,
    private val ownsEngine: Boolean,
    private var defaultTileUrlTemplate: String?,
    private var cacheDir: String?,
    // Max zoom of the primary ("base") tile layer created at native-renderer construction.
    // Feeds the native prefetch cap and participates in effectiveMaxZoom() for the interactive clamp.
    private var defaultTileMaxZoom: Int,
) : AutoCloseable {
    private var cameraAnimator: ValueAnimator? = null
    private var pendingFitBounds: PendingFitBoundsRequest? = null
    private var nativeHandle = 0L
    private var camera = OsmCamera().normalized()
    private var surfaceReady = false
    private var surfaceWidthPx = 0
    private var surfaceHeightPx = 0
    private var surfaceDensity = 1f
    private var settledMinZoom = MIN_ZOOM
    private var zoomLimitConfig = ZoomLimitConfig()
    private var attachedSurface: Surface? = null
    private var attachedView: WeakReference<OsmMapView>? = null
    private var destroyed = false

    private val tileLayers = LinkedHashMap<String, TileLayerState>()
    private val internalObservers = LinkedHashMap<Any, (OsmCamera, CameraChangeReason) -> Unit>()
    private var cameraChangedListener: OnCameraChangedListener? = null

    // Telemetry subscription: the engine is a data source polled on a fixed ~4Hz Handler timer
    // while any subscriber is registered; each tick is pushed to subscribers (external listener +
    // the view's internal observer), mirroring the camera-observer split.
    private val internalTelemetryObservers = LinkedHashMap<Any, (TelemetrySnapshotData) -> Unit>()
    private var telemetryListener: OnTelemetryListener? = null
    // Largest worst-frame time (ms) seen across the session; `getSessionMinFps` derives 1000/this.
    private var sessionWorstFrameMs = 0.0
    private var telemetryPollScheduled = false
    private val telemetryHandler = Handler(Looper.getMainLooper())
    private val telemetryRunnable = Runnable { stepTelemetry() }

    init {
        validateTileMaxZoom(defaultTileMaxZoom)
        OsmNativeLibrary.ensureLoaded()
        nativeHandle = nativeCreateRendererFromEngine(engine.uniffiCloneHandle(), defaultTileMaxZoom)
        check(nativeHandle != 0L) { "Failed to create native renderer for OsmMapController" }
        pushCameraToNative()
    }

    constructor(
        tileUrlTemplate: String,
        cacheDir: String,
        maxZoom: Int = DEFAULT_TILE_MAX_ZOOM,
    ) : this(
        engine = OsmTileEngine(tileUrlTemplate, cacheDir),
        ownsEngine = true,
        defaultTileUrlTemplate = tileUrlTemplate,
        cacheDir = cacheDir,
        defaultTileMaxZoom = maxZoom,
    )

    constructor(engine: OsmTileEngine) : this(
        engine = engine,
        ownsEngine = false,
        defaultTileUrlTemplate = null,
        cacheDir = null,
        defaultTileMaxZoom = DEFAULT_TILE_MAX_ZOOM,
    )

    fun getCamera(): OsmCamera = camera

    fun getEngine(): OsmTileEngine = engine

    /**
     * Latest render telemetry from the native engine for a debug HUD. Best-effort: returns
     * [TelemetrySnapshotData.EMPTY] when the native renderer is gone or the bridge yields no
     * data, so it is safe to poll (e.g. from the ~4Hz Handler timer) without lifecycle checks.
     */
    fun getTelemetry(): TelemetrySnapshotData {
        if (nativeHandle == 0L) return TelemetrySnapshotData.EMPTY
        val values = nativeGetTelemetry(nativeHandle) ?: return TelemetrySnapshotData.EMPTY
        if (values.size < 6) return TelemetrySnapshotData.EMPTY
        return TelemetrySnapshotData(
            fps = values[0],
            frameMs = values[1],
            renderMs = values[2],
            visibleTiles = values[3].toInt(),
            drawnTiles = values[4].toInt(),
            maxFrameMs = values[5],
        )
    }

    /**
     * Registers the [OnTelemetryListener] subscription for live render telemetry. Passing a
     * listener starts the polling cadence; `null` stops it (unless an internal observer remains).
     * Follows the single-external-listener contract of [setOnCameraChangedListener].
     */
    fun setOnTelemetryListener(listener: OnTelemetryListener?) {
        ensureNotDestroyed()
        telemetryListener = listener
        syncTelemetryPolling()
    }

    /**
     * Session-minimum instantaneous fps: the fps of the worst frame seen since the last
     * [resetMinFps] (`1000 / largest max_frame_ms`). `0.0` before any frame is produced.
     */
    fun getSessionMinFps(): Double =
        if (sessionWorstFrameMs > 0.0) 1000.0 / sessionWorstFrameMs else 0.0

    /** Clears the tracked session-minimum fps so it re-accumulates from the next telemetry tick. */
    fun resetMinFps() {
        sessionWorstFrameMs = 0.0
    }

    fun setZoomLimitConfig(config: ZoomLimitConfig) {
        ensureNotDestroyed()
        validateZoomLimitConfig(config)
        if (zoomLimitConfig == config) return

        zoomLimitConfig = config
        refreshViewportZoomLimits()
        reconcileCameraWithSettledBounds(CameraChangeReason.RESTORE)
    }

    fun getZoomLimitConfig(): ZoomLimitConfig = zoomLimitConfig

    fun getSettledMinZoom(): Double = settledMinZoom

    fun getSettledMaxZoom(): Double = effectiveMaxZoom()

    /**
     * Deepest zoom the user can settle at: the max `maxZoom` across the primary tile layer and any
     * added tile layers (the deepest source available), falling back to [MAX_ZOOM] when none set a
     * lower value. Recomputed on demand so layer add/remove/URL changes take effect immediately.
     */
    internal fun effectiveMaxZoom(): Double {
        val deepest = tileLayers.values.fold(defaultTileMaxZoom) { acc, layer ->
            maxOf(acc, layer.maxZoom)
        }
        return deepest.toDouble()
    }

    internal fun clampSettledZoom(zoom: Double): Double =
        zoom.coerceIn(settledMinZoom, effectiveMaxZoom())

    internal fun clampGestureZoom(zoom: Double): Double {
        val overshoot = zoomLimitConfig.rubberBandZoom
        val minGestureZoom = when (zoomLimitConfig.minimumMode) {
            MinimumZoomMode.COVER_VIEWPORT -> settledMinZoom
            MinimumZoomMode.FIT_WIDTH -> settledMinZoom - overshoot
        }
        // Keep the rubber-band overshoot ABOVE the source cap so the gesture still feels elastic;
        // the post-gesture snap settles back down to effectiveMaxZoom().
        return zoom.coerceIn(
            minGestureZoom,
            effectiveMaxZoom() + overshoot,
        )
    }

    internal fun nearestSettledZoomLevel(zoom: Double): Double =
        nearestZoomLevel(zoom, settledMinZoom, effectiveMaxZoom())

    fun setCamera(
        camera: OsmCamera,
        reason: CameraChangeReason = CameraChangeReason.PROGRAMMATIC,
    ) {
        ensureNotDestroyed()
        applyCamera(camera, reason, cancelAnimation = true)
    }

    fun setOnCameraChangedListener(listener: OnCameraChangedListener?) {
        ensureNotDestroyed()
        cameraChangedListener = listener
    }

    fun moveCamera(camera: OsmCamera) {
        setCamera(camera, CameraChangeReason.PROGRAMMATIC)
    }

    fun animateCamera(
        camera: OsmCamera,
        durationMs: Long = 300L,
    ) {
        animateCamera(camera, durationMs, CameraChangeReason.PROGRAMMATIC)
    }

    internal fun animateCamera(
        camera: OsmCamera,
        durationMs: Long,
        reason: CameraChangeReason,
    ) {
        ensureNotDestroyed()

        if (durationMs <= 0L) {
            applyCamera(camera, reason, cancelAnimation = true)
            return
        }

        val startCamera = this.camera
        val endCamera = normalizeCameraForReason(camera, reason)
        if (startCamera == endCamera) {
            applyCamera(endCamera, reason, cancelAnimation = true)
            return
        }

        cameraAnimator?.cancel()
        val animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = durationMs
            interpolator = DecelerateInterpolator()
            addUpdateListener { valueAnimator ->
                val fraction = valueAnimator.animatedValue as Float
                val interpolated = interpolateCamera(startCamera, endCamera, fraction)
                applyCamera(
                    interpolated,
                    reason,
                    cancelAnimation = false,
                )
            }
            addListener(object : AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: Animator) {
                    if (cameraAnimator === animation) {
                        cameraAnimator = null
                    }
                }

                override fun onAnimationCancel(animation: Animator) {
                    if (cameraAnimator === animation) {
                        cameraAnimator = null
                    }
                }
            })
        }

        cameraAnimator = animator
        animator.start()
    }

    fun fitBounds(
        bounds: OsmBounds,
        paddingDp: Float = 0f,
    ) {
        fitBounds(bounds, paddingDp, durationMs = 0L)
    }

    fun fitBounds(
        bounds: OsmBounds,
        paddingDp: Float = 0f,
        durationMs: Long,
    ) {
        ensureNotDestroyed()
        val normalizedBounds = bounds.normalized()
        val nonNegativePadding = paddingDp.coerceAtLeast(0f)

        if (surfaceWidthPx <= 0 || surfaceHeightPx <= 0) {
            pendingFitBounds = PendingFitBoundsRequest(
                bounds = normalizedBounds,
                paddingDp = nonNegativePadding,
                durationMs = durationMs,
            )
            return
        }

        val fittedCamera = computeCameraForBounds(normalizedBounds, nonNegativePadding)
        pendingFitBounds = null
        if (durationMs > 0L) {
            animateCamera(fittedCamera, durationMs)
        } else {
            moveCamera(fittedCamera)
        }
    }

    fun fitBounds(
        coordinates: Iterable<OsmCoordinate>,
        paddingDp: Float = 0f,
    ) {
        fitBounds(boundsFromCoordinates(coordinates), paddingDp, durationMs = 0L)
    }

    fun fitBounds(
        coordinates: Iterable<OsmCoordinate>,
        paddingDp: Float = 0f,
        durationMs: Long,
    ) {
        fitBounds(boundsFromCoordinates(coordinates), paddingDp, durationMs)
    }

    fun fitBounds(
        markers: List<MobileMarker>,
        paddingDp: Float = 0f,
    ) {
        fitBounds(boundsFromCoordinates(markers.asSequence().map { OsmCoordinate(it.lat, it.lon) }.asIterable()), paddingDp, durationMs = 0L)
    }

    fun fitBounds(
        markers: List<MobileMarker>,
        paddingDp: Float = 0f,
        durationMs: Long,
    ) {
        fitBounds(boundsFromCoordinates(markers.asSequence().map { OsmCoordinate(it.lat, it.lon) }.asIterable()), paddingDp, durationMs)
    }

    fun stopAnimation() {
        ensureNotDestroyed()
        pendingFitBounds = null
        cameraAnimator?.cancel()
        cameraAnimator = null
    }

    fun snapZoom(durationMs: Long = 180L) {
        snapZoom(durationMs, CameraChangeReason.PROGRAMMATIC)
    }

    internal fun snapZoom(
        durationMs: Long,
        reason: CameraChangeReason,
    ) {
        ensureNotDestroyed()
        require(durationMs >= 0L) { "Zoom snap duration must be non-negative" }

        val targetZoom = nearestSettledZoomLevel(camera.zoom)
        if (kotlin.math.abs(targetZoom - camera.zoom) < 0.000_001) return

        val targetCamera = camera.copy(zoom = targetZoom)
        if (durationMs == 0L) {
            applyCamera(targetCamera, reason, cancelAnimation = true)
        } else {
            animateCamera(targetCamera, durationMs, reason)
        }
    }

    fun addTileLayer(
        layerId: String,
        urlTemplate: String? = null,
        zIndex: Int = 0,
        opacity: Float = 1f,
        maxZoom: Int = DEFAULT_TILE_MAX_ZOOM,
    ) {
        ensureNotDestroyed()
        validateTileMaxZoom(maxZoom)
        val layerState = TileLayerState(
            layerId = layerId,
            urlTemplate = urlTemplate,
            zIndex = zIndex,
            opacity = opacity.coerceIn(0f, 1f),
            visible = tileLayers[layerId]?.visible ?: true,
            maxZoom = maxZoom,
        )
        tileLayers[layerId] = layerState
        if (nativeHandle != 0L) {
            nativeAddTileLayer(
                nativeHandle,
                layerId,
                resolveUrlTemplate(layerState),
                zIndex,
                layerState.opacity,
                maxZoom,
            )
            if (!layerState.visible) {
                nativeSetLayerVisible(nativeHandle, layerId, false)
            }
        }
        // Adding/replacing a layer can change effectiveMaxZoom(); pull the camera back if it now
        // sits above the deepest available source.
        reconcileCameraWithSettledBounds(CameraChangeReason.RESTORE)
    }

    fun removeLayer(layerId: String) {
        ensureNotDestroyed()
        tileLayers.remove(layerId)
        if (nativeHandle != 0L) {
            nativeRemoveLayer(nativeHandle, layerId)
        }
        // Removing a layer can lower effectiveMaxZoom(); reconcile the camera against the new cap.
        reconcileCameraWithSettledBounds(CameraChangeReason.RESTORE)
    }

    fun setLayerVisible(layerId: String, visible: Boolean) {
        ensureNotDestroyed()
        tileLayers[layerId]?.let { state ->
            tileLayers[layerId] = state.copy(visible = visible)
        }
        if (nativeHandle != 0L) {
            nativeSetLayerVisible(nativeHandle, layerId, visible)
        }
    }

    fun setLayerOpacity(layerId: String, opacity: Float) {
        ensureNotDestroyed()
        val clampedOpacity = opacity.coerceIn(0f, 1f)
        tileLayers[layerId]?.let { state ->
            tileLayers[layerId] = state.copy(opacity = clampedOpacity)
        }
        if (nativeHandle != 0L) {
            nativeSetLayerOpacity(nativeHandle, layerId, clampedOpacity)
        }
    }

    override fun close() {
        destroy()
    }

    fun destroy() {
        if (destroyed) return
        cameraAnimator?.cancel()
        cameraAnimator = null
        pendingFitBounds = null

        if (surfaceReady && nativeHandle != 0L) {
            nativeSurfaceDestroyed(nativeHandle)
        }
        if (nativeHandle != 0L) {
            nativeDestroyRenderer(nativeHandle)
            nativeHandle = 0L
        }

        destroyed = true
        attachedSurface = null
        surfaceReady = false
        cameraChangedListener = null
        internalObservers.clear()
        stopTelemetryPolling()
        telemetryListener = null
        internalTelemetryObservers.clear()
        attachedView?.get()?.onControllerDestroyed(this)
        attachedView = null
        if (ownsEngine) {
            engine.destroy()
        }
    }

    internal fun attachToView(view: OsmMapView) {
        ensureNotDestroyed()
        val existing = attachedView?.get()
        require(existing == null || existing === view) {
            "OsmMapController is already attached to another OsmMapView"
        }
        attachedView = WeakReference(view)
    }

    internal fun detachFromView(view: OsmMapView) {
        if (attachedView?.get() === view) {
            attachedView = null
        }
    }

    internal fun addInternalCameraObserver(
        owner: Any,
        observer: (OsmCamera, CameraChangeReason) -> Unit,
    ) {
        ensureNotDestroyed()
        internalObservers[owner] = observer
    }

    internal fun removeInternalCameraObserver(owner: Any) {
        internalObservers.remove(owner)
    }

    internal fun addInternalTelemetryObserver(
        owner: Any,
        observer: (TelemetrySnapshotData) -> Unit,
    ) {
        ensureNotDestroyed()
        internalTelemetryObservers[owner] = observer
        syncTelemetryPolling()
    }

    internal fun removeInternalTelemetryObserver(owner: Any) {
        internalTelemetryObservers.remove(owner)
        syncTelemetryPolling()
    }

    internal fun onSurfaceCreated(surface: Surface) {
        ensureNotDestroyed()
        surfaceReady = true
        attachedSurface = surface
        if (nativeHandle != 0L && surface.isValid) {
            nativeSurfaceCreated(nativeHandle, surface)
            pushResizeIfReady()
            pushCameraToNative()
        }
        dispatchCameraChanged(camera, CameraChangeReason.RESTORE)
    }

    internal fun onSurfaceChanged(widthPx: Int, heightPx: Int, density: Float) {
        ensureNotDestroyed()
        surfaceWidthPx = widthPx
        surfaceHeightPx = heightPx
        surfaceDensity = density
        refreshViewportZoomLimits()
        pushResizeIfReady()
        reconcileCameraWithSettledBounds(CameraChangeReason.RESTORE)
        applyPendingFitBoundsIfPossible()
    }

    internal fun onSurfaceDestroyed() {
        if (destroyed) return
        surfaceReady = false
        attachedSurface = null
        if (nativeHandle != 0L) {
            nativeSurfaceDestroyed(nativeHandle)
        }
    }

    internal fun updateRendererConfig(
        tileUrlTemplate: String,
        cacheDir: String,
        maxZoom: Int = DEFAULT_TILE_MAX_ZOOM,
    ) {
        ensureNotDestroyed()
        check(ownsEngine) {
            "updateRendererConfig is only supported for controllers that own their OsmTileEngine"
        }
        validateTileMaxZoom(maxZoom)
        if (defaultTileUrlTemplate == tileUrlTemplate &&
            this.cacheDir == cacheDir &&
            defaultTileMaxZoom == maxZoom
        ) {
            return
        }
        defaultTileUrlTemplate = tileUrlTemplate
        this.cacheDir = cacheDir
        defaultTileMaxZoom = maxZoom
        recreateNativeRenderer()
    }

    private fun recreateNativeRenderer() {
        cameraAnimator?.cancel()
        cameraAnimator = null
        if (surfaceReady && nativeHandle != 0L) {
            nativeSurfaceDestroyed(nativeHandle)
        }
        if (nativeHandle != 0L) {
            nativeDestroyRenderer(nativeHandle)
        }

        if (ownsEngine) {
            engine.destroy()
            engine = OsmTileEngine(
                requireNotNull(defaultTileUrlTemplate),
                requireNotNull(cacheDir),
            )
        }
        nativeHandle = nativeCreateRendererFromEngine(engine.uniffiCloneHandle(), defaultTileMaxZoom)
        check(nativeHandle != 0L) { "Failed to recreate native renderer for OsmMapController" }
        replayLayerState()
        // The new primary max zoom may be lower than before; clamp the retained camera against the
        // updated effectiveMaxZoom() before pushing it to the freshly-created native renderer.
        this.camera = normalizeCameraForReason(this.camera, CameraChangeReason.RESTORE)

        val surface = attachedSurface
        if (surfaceReady && surface != null && surface.isValid && nativeHandle != 0L) {
            nativeSurfaceCreated(nativeHandle, surface)
            pushResizeIfReady()
        }
        pushCameraToNative()
        dispatchCameraChanged(camera, CameraChangeReason.RESTORE)
        applyPendingFitBoundsIfPossible()
    }

    private fun replayLayerState() {
        if (nativeHandle == 0L) return

        for (layerState in tileLayers.values) {
            nativeAddTileLayer(
                nativeHandle,
                layerState.layerId,
                resolveUrlTemplate(layerState),
                layerState.zIndex,
                layerState.opacity,
                layerState.maxZoom,
            )
            if (!layerState.visible) {
                nativeSetLayerVisible(nativeHandle, layerState.layerId, false)
            }
        }
    }

    private fun resolveUrlTemplate(layerState: TileLayerState): String =
        layerState.urlTemplate ?: requireNotNull(defaultTileUrlTemplate) {
            "A urlTemplate is required for extra tile layers when OsmMapController is created from an external OsmTileEngine"
        }

    private fun pushResizeIfReady() {
        if (!surfaceReady || nativeHandle == 0L || surfaceWidthPx <= 0 || surfaceHeightPx <= 0) {
            return
        }
        nativeSurfaceChanged(nativeHandle, surfaceWidthPx, surfaceHeightPx, surfaceDensity)
    }

    private fun pushCameraToNative(camera: OsmCamera = this.camera) {
        if (nativeHandle == 0L) return
        nativeSetCamera(
            nativeHandle,
            camera.centerLat,
            camera.centerLon,
            camera.zoom,
            camera.bearing,
            camera.pitch,
        )
    }

    private fun applyCamera(
        camera: OsmCamera,
        reason: CameraChangeReason,
        cancelAnimation: Boolean,
    ) {
        if (cancelAnimation) {
            cameraAnimator?.cancel()
            cameraAnimator = null
        }
        pendingFitBounds = null
        val normalized = normalizeCameraForReason(camera, reason)
        this.camera = normalized
        // All camera updates — gesture, programmatic, and restore — push to native
        // synchronously. Gesture updates previously deferred to the next
        // Choreographer frame, which added up to one vsync (~16.67ms) of input lag.
        // The defer is removed: pan and zoom are mutually exclusive per touch event
        // and Android batches touch history into one MotionEvent per vsync, so at
        // most one gesture camera arrives per input event — a synchronous JNI push
        // per event is cheap (µs) and bounded by the touch event rate.
        pushCameraToNative(normalized)
        dispatchCameraChanged(normalized, reason)
    }

    private fun computeCameraForBounds(bounds: OsmBounds, paddingDp: Float): OsmCamera {
        val paddingPx = paddingDp * surfaceDensity
        val usableWidthPx = (surfaceWidthPx - paddingPx * 2f).coerceAtLeast(1f).toDouble()
        val usableHeightPx = (surfaceHeightPx - paddingPx * 2f).coerceAtLeast(1f).toDouble()

        val westX = longitudeToNormalizedX(bounds.west)
        val eastX = longitudeToNormalizedX(bounds.east)
        val spanX = if (bounds.west > bounds.east) {
            (eastX + 1.0) - westX
        } else {
            eastX - westX
        }.coerceAtLeast(0.0)
        val centerX = westX + spanX / 2.0

        val northY = latitudeToNormalizedY(bounds.north)
        val southY = latitudeToNormalizedY(bounds.south)
        val spanY = (southY - northY).coerceAtLeast(0.0)
        val centerY = northY + spanY / 2.0

        val zoomX = zoomToFitSpan(spanX, usableWidthPx)
        val zoomY = zoomToFitSpan(spanY, usableHeightPx)
        val targetZoom = minOf(zoomX, zoomY).coerceIn(settledMinZoom, effectiveMaxZoom())

        return OsmCamera(
            centerLat = normalizedYToLatitude(centerY),
            centerLon = normalizedXToLongitude(centerX),
            zoom = targetZoom,
            bearing = camera.bearing,
            pitch = camera.pitch,
        ).normalized()
    }

    private fun zoomToFitSpan(span: Double, usableSizePx: Double): Double {
        if (span <= 0.0) {
            return MAX_ZOOM
        }
        val scale = usableSizePx / (TILE_SIZE_PX * span)
        if (!scale.isFinite() || scale <= 0.0) {
            return MIN_ZOOM
        }
        return kotlin.math.log2(scale)
    }

    private fun normalizeCameraForReason(
        camera: OsmCamera,
        reason: CameraChangeReason,
    ): OsmCamera {
        val normalized = camera.normalized()
        val zoom = when (reason) {
            CameraChangeReason.GESTURE -> clampGestureZoom(normalized.zoom)
            CameraChangeReason.PROGRAMMATIC,
            CameraChangeReason.RESTORE -> clampSettledZoom(normalized.zoom)
        }
        return clampCameraCenterForViewport(normalized.copy(zoom = zoom))
    }

    private fun clampCameraCenterForViewport(camera: OsmCamera): OsmCamera {
        if (surfaceHeightPx <= 0) {
            return camera
        }

        val worldSize = worldSizePx(camera.zoom)
        if (!worldSize.isFinite() || worldSize <= 0.0) {
            return camera
        }

        val halfViewportHeight = surfaceHeightPx.toDouble() / 2.0
        val centerY = latitudeToNormalizedY(camera.centerLat) * worldSize
        val clampedCenterY = if (worldSize <= surfaceHeightPx.toDouble()) {
            worldSize / 2.0
        } else {
            centerY.coerceIn(halfViewportHeight, worldSize - halfViewportHeight)
        }

        if (kotlin.math.abs(clampedCenterY - centerY) < 0.000_001) {
            return camera
        }

        return camera.copy(centerLat = normalizedYToLatitude(clampedCenterY / worldSize))
    }

    private fun refreshViewportZoomLimits() {
        settledMinZoom = computeViewportMinZoom()
    }

    private fun computeViewportMinZoom(): Double {
        if (surfaceWidthPx <= 0 || surfaceHeightPx <= 0) {
            return MIN_ZOOM
        }

        val viewportSizePx = when (zoomLimitConfig.minimumMode) {
            MinimumZoomMode.COVER_VIEWPORT -> maxOf(surfaceWidthPx, surfaceHeightPx)
            MinimumZoomMode.FIT_WIDTH -> surfaceWidthPx
        }.toDouble()

        val scale = viewportSizePx / TILE_SIZE_PX
        if (!scale.isFinite() || scale <= 0.0) {
            return MIN_ZOOM
        }
        return kotlin.math.log2(scale).coerceIn(MIN_ZOOM, MAX_ZOOM)
    }

    private fun reconcileCameraWithSettledBounds(reason: CameraChangeReason) {
        val targetCamera = normalizeCameraForReason(
            camera.copy(zoom = clampSettledZoom(camera.zoom)),
            reason,
        )
        if (camerasAreClose(targetCamera, camera)) return

        applyCamera(
            targetCamera,
            reason,
            cancelAnimation = true,
        )
    }

    private fun camerasAreClose(left: OsmCamera, right: OsmCamera): Boolean =
        kotlin.math.abs(left.centerLat - right.centerLat) < 0.000_001 &&
            kotlin.math.abs(left.centerLon - right.centerLon) < 0.000_001 &&
            kotlin.math.abs(left.zoom - right.zoom) < 0.000_001 &&
            kotlin.math.abs(left.bearing - right.bearing) < 0.000_001 &&
            kotlin.math.abs(left.pitch - right.pitch) < 0.000_001

    private fun validateTileMaxZoom(maxZoom: Int) {
        require(maxZoom in MIN_ZOOM.toInt()..MAX_ZOOM.toInt()) {
            "Tile layer maxZoom must be in ${MIN_ZOOM.toInt()}..${MAX_ZOOM.toInt()}"
        }
    }

    private fun validateZoomLimitConfig(config: ZoomLimitConfig) {
        require(config.rubberBandZoom.isFinite()) { "Rubber-band zoom must be finite" }
        require(config.rubberBandZoom >= 0.0) { "Rubber-band zoom must be non-negative" }
        require(config.rubberBandZoom <= MAX_TRANSIENT_ZOOM_OVERSHOOT) {
            "Rubber-band zoom must be at most $MAX_TRANSIENT_ZOOM_OVERSHOOT"
        }
    }

    private fun boundsFromCoordinates(coordinates: Iterable<OsmCoordinate>): OsmBounds {
        val normalizedCoordinates = coordinates.map { it.normalized() }.toList()
        require(normalizedCoordinates.isNotEmpty()) { "At least one coordinate is required to fit bounds" }

        val south = normalizedCoordinates.minOf { it.lat }
        val north = normalizedCoordinates.maxOf { it.lat }
        val normalizedLongitudes = normalizedCoordinates
            .map { longitudeToNormalizedDegrees(it.lon) }
            .sorted()

        if (normalizedLongitudes.size == 1) {
            val lon = normalizedCoordinates.first().lon
            return OsmBounds(
                south = south,
                west = lon,
                north = north,
                east = lon,
            )
        }

        var largestGap = -1.0
        var largestGapIndex = 0
        for (index in normalizedLongitudes.indices) {
            val current = normalizedLongitudes[index]
            val next = if (index == normalizedLongitudes.lastIndex) {
                normalizedLongitudes.first() + 360.0
            } else {
                normalizedLongitudes[index + 1]
            }
            val gap = next - current
            if (gap > largestGap) {
                largestGap = gap
                largestGapIndex = index
            }
        }

        val westNormalized =
            normalizedLongitudes[(largestGapIndex + 1) % normalizedLongitudes.size]
        val eastNormalized = normalizedLongitudes[largestGapIndex]

        return OsmBounds(
            south = south,
            west = normalizedDegreesToLongitude(westNormalized),
            north = north,
            east = normalizedDegreesToLongitude(eastNormalized),
        )
    }

    private fun interpolateCamera(
        start: OsmCamera,
        end: OsmCamera,
        fraction: Float,
    ): OsmCamera {
        val t = fraction.toDouble().coerceIn(0.0, 1.0)
        val startX = longitudeToNormalizedX(start.centerLon)
        val endX = longitudeToNormalizedX(end.centerLon)
        var deltaX = endX - startX
        if (deltaX > 0.5) deltaX -= 1.0
        if (deltaX < -0.5) deltaX += 1.0

        val startY = latitudeToNormalizedY(start.centerLat)
        val endY = latitudeToNormalizedY(end.centerLat)

        return OsmCamera(
            centerLat = normalizedYToLatitude(lerp(startY, endY, t)),
            centerLon = normalizedXToLongitude(startX + deltaX * t),
            zoom = lerp(start.zoom, end.zoom, t),
            bearing = lerpAngleDegrees(start.bearing, end.bearing, t),
            pitch = lerp(start.pitch, end.pitch, t),
        )
    }

    private fun lerp(start: Double, end: Double, t: Double): Double = start + (end - start) * t

    private fun lerpAngleDegrees(start: Double, end: Double, t: Double): Double {
        var delta = (end - start) % 360.0
        if (delta > 180.0) delta -= 360.0
        if (delta < -180.0) delta += 360.0
        return start + delta * t
    }

    private fun applyPendingFitBoundsIfPossible() {
        val request = pendingFitBounds ?: return
        if (surfaceWidthPx <= 0 || surfaceHeightPx <= 0) {
            return
        }
        pendingFitBounds = null
        fitBounds(request.bounds, request.paddingDp, request.durationMs)
    }

    private fun longitudeToNormalizedDegrees(lon: Double): Double =
        (wrapLongitude(lon) + 360.0) % 360.0

    private fun normalizedDegreesToLongitude(value: Double): Double {
        val wrapped = value % 360.0
        return wrapLongitude(if (wrapped < 0.0) wrapped + 360.0 else wrapped)
    }

    private fun dispatchCameraChanged(camera: OsmCamera, reason: CameraChangeReason) {
        val externalListener = cameraChangedListener
        val observers = internalObservers.values.toList()
        externalListener?.onCameraChanged(camera, reason)
        for (observer in observers) {
            observer(camera, reason)
        }
    }

    private fun hasTelemetrySubscribers(): Boolean =
        telemetryListener != null || internalTelemetryObservers.isNotEmpty()

    private fun syncTelemetryPolling() {
        if (!destroyed && hasTelemetrySubscribers()) {
            startTelemetryPolling()
        } else {
            stopTelemetryPolling()
        }
    }

    private fun startTelemetryPolling() {
        if (telemetryPollScheduled) return
        telemetryPollScheduled = true
        telemetryHandler.postDelayed(telemetryRunnable, TELEMETRY_POLL_INTERVAL_MS)
    }

    private fun stopTelemetryPolling() {
        if (!telemetryPollScheduled) return
        telemetryPollScheduled = false
        telemetryHandler.removeCallbacks(telemetryRunnable)
    }

    private fun stepTelemetry() {
        if (destroyed || !hasTelemetrySubscribers()) {
            telemetryPollScheduled = false
            return
        }
        dispatchTelemetry(getTelemetry())
        telemetryHandler.postDelayed(telemetryRunnable, TELEMETRY_POLL_INTERVAL_MS)
    }

    private fun dispatchTelemetry(telemetry: TelemetrySnapshotData) {
        // The engine already excludes idle pauses and the startup warmup from maxFrameMs,
        // so every tick's worst frame is a real rendered frame — accumulate directly.
        if (telemetry.maxFrameMs > sessionWorstFrameMs) {
            sessionWorstFrameMs = telemetry.maxFrameMs
        }
        val externalListener = telemetryListener
        val observers = internalTelemetryObservers.values.toList()
        externalListener?.onTelemetryChanged(telemetry)
        for (observer in observers) {
            observer(telemetry)
        }
    }

    private fun ensureNotDestroyed() {
        check(!destroyed) { "OsmMapController has already been destroyed" }
    }

    private companion object {
        // ~4 Hz telemetry push — a readable HUD cadence that also bounds the JNI read frequency.
        private const val TELEMETRY_POLL_INTERVAL_MS = 250L

        @JvmStatic
        private external fun nativeCreateRendererFromEngine(
            engineHandle: Long,
            maxZoom: Int,
        ): Long

        @JvmStatic
        private external fun nativeSurfaceCreated(ptr: Long, surface: Surface)

        @JvmStatic
        private external fun nativeSurfaceChanged(
            ptr: Long,
            widthPx: Int,
            heightPx: Int,
            density: Float,
        )

        @JvmStatic
        private external fun nativeSetCamera(
            ptr: Long,
            centerLat: Double,
            centerLon: Double,
            zoom: Double,
            bearing: Double,
            pitch: Double,
        )

        @JvmStatic
        private external fun nativeSurfaceDestroyed(ptr: Long)

        @JvmStatic
        private external fun nativeDestroyRenderer(ptr: Long)

        @JvmStatic
        private external fun nativeAddTileLayer(
            ptr: Long,
            layerId: String,
            urlTemplate: String,
            zIndex: Int,
            opacity: Float,
            maxZoom: Int,
        )

        @JvmStatic
        private external fun nativeRemoveLayer(ptr: Long, layerId: String)

        @JvmStatic
        private external fun nativeSetLayerVisible(ptr: Long, layerId: String, visible: Boolean)

        @JvmStatic
        private external fun nativeSetLayerOpacity(ptr: Long, layerId: String, opacity: Float)

        // Returns the packed telemetry snapshot; null on a failed JNI allocation. Layout must match
        // the Rust `native_get_telemetry`: [fps, frameMs, renderMs, visibleTiles, drawnTiles,
        // maxFrameMs].
        @JvmStatic
        private external fun nativeGetTelemetry(ptr: Long): DoubleArray?
    }
}
