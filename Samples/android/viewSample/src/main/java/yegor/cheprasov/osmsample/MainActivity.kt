package yegor.cheprasov.osmsample

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import yegor.cheprasov.osmtileengine.OsmMapView

/**
 * Minimal host activity for the Rust-backed [OsmMapView]. Points the renderer at the
 * host machine's local tile server (10.0.2.2 is the emulator's alias for the host loopback
 * address) so tiles served by `docker` on the dev machine are reachable from the emulator.
 */
class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val mapView = findViewById<OsmMapView>(R.id.osmMapView)
        mapView.setCacheDir(cacheDir.absolutePath)
        // OSM.org serves tiles only up to z19; cap interactive zoom there to avoid blurry
        // over-zoom (the local Docker dev server below serves up to z20 — use maxZoom = 20 for it).
        // TEMP (perf baseline on USB device): local Docker tile server via `adb reverse tcp:8080 tcp:8080`.
        mapView.setTileUrlTemplate(DEV_TILE_URL_TEMPLATE, maxZoom = 20)
        mapView.setZoomOverlayEnabled(enabled = true)
        mapView.setCenterCoordinatesOverlayEnabled(enabled = true)
        mapView.setFpsOverlayEnabled(enabled = true)
        mapView.setCamera(
            centerLat = MINSK_LAT,
            centerLon = MINSK_LON,
            zoom = DEFAULT_ZOOM,
        )
    }

    private companion object {
        // Public OSM tile server (HTTPS, no API key), reachable from a real device — unlike the
        // local Docker server below (emulator-only via the 10.0.2.2 loopback alias). Global
        // coverage, so any camera works. The engine sends a valid User-Agent (osm-tile-engine/0.1),
        // which tile.openstreetmap.org requires. NOTE: caps at z19 (z20+ → 404) and is subject to
        // the OSM tile usage policy — fine for interactive device testing, not bulk use.
        const val OSM_TILE_URL_TEMPLATE = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        // Local Docker tile server (Belarus OSM extract, osm-belarus container) — emulator-only via
        // the 10.0.2.2 host-loopback alias. Swap the setTileUrlTemplate arg above to use it.
        // TEMP: 127.0.0.1 (not 10.0.2.2) — USB device reaches the host via `adb reverse`.
        const val DEV_TILE_URL_TEMPLATE = "http://127.0.0.1:8080/tile/{z}/{x}/{y}.png"
        // Minsk default camera (works on either source; the Belarus dev extract only has data here).
        const val MINSK_LAT = 53.9006
        const val MINSK_LON = 27.5590
        const val DEFAULT_ZOOM = 12.0
    }
}
