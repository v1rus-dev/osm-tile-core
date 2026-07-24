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
        mapView.setTileUrlTemplate(DEV_TILE_URL_TEMPLATE)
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
        // Emulator-only loopback alias for the host machine; matches the desktop harness's
        // local Docker tile server (see local-tile-servers dev setup).
        const val DEV_TILE_URL_TEMPLATE = "http://10.0.2.2:8080/tile/{z}/{x}/{y}.png"
        // Minsk — the dev tile server serves a Belarus OSM extract (osm-belarus container),
        // so the default camera must sit over Belarus to render non-empty tiles.
        const val MINSK_LAT = 53.9006
        const val MINSK_LON = 27.5590
        const val DEFAULT_ZOOM = 12.0
    }
}
