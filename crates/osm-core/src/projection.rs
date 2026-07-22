use crate::{CoreError, GeoPoint, zoom::validate_zoom_level, zoom::world_size_px_at_level};

pub const WEB_MERCATOR_MAX_LAT: f64 = 85.051_128_78;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapProjection {
    WebMercator,
}

impl MapProjection {
    pub fn project_to_world_pixels(
        self,
        point: GeoPoint,
        zoom: u32,
    ) -> Result<(f64, f64), CoreError> {
        point.validate()?;
        validate_zoom_level(zoom)?;

        match self {
            Self::WebMercator => project_web_mercator_to_world_pixels(point, zoom),
        }
    }

    /// Inverse of [`project_to_world_pixels`](Self::project_to_world_pixels):
    /// maps a world-pixel coordinate `(x, y)` at the given integer `zoom` back to
    /// a [`GeoPoint`].
    ///
    /// Longitude is normalized into `[-180, 180)` so a cursor dragged past the
    /// antimeridian yields a valid `lon` (the map wraps horizontally). Latitude is
    /// clamped to `±WEB_MERCATOR_MAX_LAT`, matching the forward transform's clamp.
    /// Because the forward transform also clamps latitude, round-trips of points
    /// with `|lat|` beyond the Web Mercator limit are not exact — that is expected.
    pub fn unproject_from_world_pixels(
        self,
        x: f64,
        y: f64,
        zoom: u32,
    ) -> Result<GeoPoint, CoreError> {
        validate_zoom_level(zoom)?;

        match self {
            Self::WebMercator => unproject_web_mercator_from_world_pixels(x, y, zoom),
        }
    }
}

fn project_web_mercator_to_world_pixels(
    point: GeoPoint,
    zoom: u32,
) -> Result<(f64, f64), CoreError> {
    let lat = point.lat.clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT);
    let world_size = world_size_px_at_level(zoom)?;
    let x = (point.lon + 180.0) / 360.0 * world_size;
    let lat_rad = lat.to_radians();
    let y = (1.0 - ((lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI)) / 2.0
        * world_size;

    Ok((x, y))
}

fn unproject_web_mercator_from_world_pixels(
    x: f64,
    y: f64,
    zoom: u32,
) -> Result<GeoPoint, CoreError> {
    let world_size = world_size_px_at_level(zoom)?;
    let raw_lon = x / world_size * 360.0 - 180.0;
    // Wrap longitude into [-180, 180): a cursor past the antimeridian must still
    // yield a valid lon, since the map repeats horizontally.
    let lon = (raw_lon + 180.0).rem_euclid(360.0) - 180.0;
    let lat_rad = (std::f64::consts::PI * (1.0 - 2.0 * y / world_size))
        .sinh()
        .atan();
    // Clamp to the Mercator limit to stay inside GeoPoint's valid range and match
    // the forward transform's clamp.
    let lat = lat_rad
        .to_degrees()
        .clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT);

    GeoPoint::new(lat, lon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TileId;

    #[test]
    fn projects_origin_to_middle_of_world_at_zero_zoom() {
        let point = GeoPoint::new(0.0, 0.0).unwrap();
        let (x, y) = MapProjection::WebMercator
            .project_to_world_pixels(point, 0)
            .unwrap();

        assert!((x - 128.0).abs() < f64::EPSILON);
        assert!((y - 128.0).abs() < f64::EPSILON);
    }

    #[test]
    fn rejects_projection_zoom_above_supported_range() {
        let point = GeoPoint::new(0.0, 0.0).unwrap();

        assert!(matches!(
            MapProjection::WebMercator.project_to_world_pixels(point, TileId::MAX_ZOOM + 1),
            Err(CoreError::InvalidZoom { .. })
        ));
    }

    #[test]
    fn unprojects_middle_of_world_to_origin_at_zero_zoom() {
        let point = MapProjection::WebMercator
            .unproject_from_world_pixels(128.0, 128.0, 0)
            .unwrap();

        assert!((point.lat - 0.0).abs() < 1e-9, "lat = {}", point.lat);
        assert!((point.lon - 0.0).abs() < 1e-9, "lon = {}", point.lon);
    }

    #[test]
    fn round_trips_project_then_unproject() {
        let samples = [
            GeoPoint::new(0.0, 0.0).unwrap(),
            GeoPoint::new(51.5, -0.12).unwrap(),
            GeoPoint::new(-33.9, 151.2).unwrap(),
            GeoPoint::new(55.75, 37.6).unwrap(),
        ];

        for zoom in [0_u32, 3, 14] {
            for point in samples {
                let (x, y) = MapProjection::WebMercator
                    .project_to_world_pixels(point, zoom)
                    .unwrap();
                let recovered = MapProjection::WebMercator
                    .unproject_from_world_pixels(x, y, zoom)
                    .unwrap();

                assert!(
                    (recovered.lat - point.lat).abs() < 1e-6,
                    "lat {} vs {} at zoom {zoom}",
                    recovered.lat,
                    point.lat
                );
                assert!(
                    (recovered.lon - point.lon).abs() < 1e-6,
                    "lon {} vs {} at zoom {zoom}",
                    recovered.lon,
                    point.lon
                );
            }
        }
    }

    #[test]
    fn rejects_unprojection_zoom_above_supported_range() {
        assert!(matches!(
            MapProjection::WebMercator.unproject_from_world_pixels(128.0, 128.0, TileId::MAX_ZOOM + 1),
            Err(CoreError::InvalidZoom { .. })
        ));
    }
}
