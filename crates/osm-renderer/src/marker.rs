use osm_core::{GeoPoint, TileId, validate_latitude, validate_longitude, validate_zoom_level};

use crate::{Anchor, MarkerAnimation, MarkerIcon, MarkerLabel, TileError};

pub type MarkerId = u64;

/// Per-marker configuration carried alongside the geo coordinate.
///
/// `kind` lives here (config-carried classification) so `MarkerFilter::ByKind`
/// and the mobile round-trip keep working; the geo position stays as flat
/// `lat`/`lon` fields on [`Marker`] itself.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerOptions {
    /// Domain-specific classification (for example `cafe`, `hotel`, `vehicle`).
    pub kind: String,
    /// Which normalized point of the marker touches the geo coordinate.
    pub anchor: Anchor,
    /// What the marker draws (procedural default point or a registered icon).
    pub icon: MarkerIcon,
    /// Optional text label attached to the marker.
    pub label: Option<MarkerLabel>,
    /// Whether the marker is pinned (drawn on top, exempt from clustering).
    pub pinned: bool,
    /// Whether the marker may be absorbed into a cluster. Distinct from
    /// `pinned`: this is a pure clustering opt-out and does not affect
    /// draw-on-top or visibility. `false` keeps the marker rendered
    /// individually regardless of clustering.
    pub clusterable: bool,
    /// First zoom level at which the marker is visible.
    pub min_zoom: u32,
    /// Last zoom level at which the marker is visible.
    pub max_zoom: u32,
    /// Screen-space rotation applied to the marker in radians.
    pub screen_rotation: f32,
    /// Optional animation descriptor (runtime tick is a later phase).
    pub animation: Option<MarkerAnimation>,
    /// Per-marker override for feed position-interpolation: `Some(true)`/`Some(false)`
    /// forces it on/off for this marker; `None` (default) defers to the engine's global
    /// [`MarkerInterpolationConfig`](crate::MarkerInterpolationConfig). Smooths a
    /// marker's motion between external position updates.
    pub interpolate: Option<bool>,
}

impl Default for MarkerOptions {
    fn default() -> Self {
        Self {
            kind: String::new(),
            anchor: Anchor::default(),
            icon: MarkerIcon::default(),
            label: None,
            pinned: false,
            clusterable: true,
            min_zoom: 0,
            max_zoom: TileId::MAX_ZOOM,
            screen_rotation: 0.0,
            animation: None,
            interpolate: None,
        }
    }
}

impl MarkerOptions {
    pub fn validate(self) -> Result<Self, TileError> {
        validate_marker_zoom(self.min_zoom)?;
        validate_marker_zoom(self.max_zoom)?;

        if self.min_zoom > self.max_zoom {
            return Err(TileError::InvalidMarkerZoomRange {
                min_zoom: self.min_zoom,
                max_zoom: self.max_zoom,
            });
        }

        if !self.screen_rotation.is_finite() {
            return Err(TileError::InvalidMarkerRotation {
                rotation: self.screen_rotation,
            });
        }

        let Self {
            kind,
            anchor,
            icon,
            label,
            pinned,
            clusterable,
            min_zoom,
            max_zoom,
            screen_rotation,
            animation,
            interpolate,
        } = self;

        let anchor = anchor.validate()?;
        let icon = icon.validate()?;
        let label = label.map(MarkerLabel::validate).transpose()?;
        let animation = animation.map(MarkerAnimation::validate).transpose()?;

        Ok(Self {
            kind,
            anchor,
            icon,
            label,
            pinned,
            clusterable,
            min_zoom,
            max_zoom,
            screen_rotation,
            animation,
            interpolate,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Marker {
    pub id: MarkerId,
    pub lat: f64,
    pub lon: f64,
    pub options: MarkerOptions,
}

impl Marker {
    pub fn new(id: MarkerId, point: GeoPoint, options: MarkerOptions) -> Result<Self, TileError> {
        let point = point.validate()?;
        let options = options.validate()?;

        Ok(Self {
            id,
            lat: point.lat,
            lon: point.lon,
            options,
        })
    }

    pub fn validate(self) -> Result<Self, TileError> {
        validate_latitude(self.lat)?;
        validate_longitude(self.lon)?;

        let Self {
            id,
            lat,
            lon,
            options,
        } = self;
        let options = options.validate()?;

        Ok(Self {
            id,
            lat,
            lon,
            options,
        })
    }

    pub fn kind(&self) -> &str {
        &self.options.kind
    }

    pub fn point(&self) -> GeoPoint {
        GeoPoint {
            lat: self.lat,
            lon: self.lon,
        }
    }

    pub fn is_visible_at_zoom(&self, zoom: u32) -> bool {
        self.options.min_zoom <= zoom && zoom <= self.options.max_zoom
    }

    /// Whether this marker may be absorbed into a cluster: it opted in
    /// (`clusterable`), is not `pinned`, and is not currently `selected`. The
    /// single clustering-eligibility policy, shared by the GPU pipeline (which
    /// passes the store's selection state) and `MapState` clustering (which has no
    /// selection concept and passes `false`).
    pub fn is_clusterable(&self, selected: bool) -> bool {
        self.options.clusterable && !self.options.pinned && !selected
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MarkerRenderItem {
    Marker(Marker),
    Cluster(MarkerCluster),
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarkerCluster {
    pub id: String,
    pub lat: f64,
    pub lon: f64,
    pub count: usize,
    pub marker_ids: Vec<MarkerId>,
}

fn validate_marker_zoom(zoom: u32) -> Result<(), TileError> {
    validate_zoom_level(zoom).map_err(TileError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use osm_core::TileId;

    fn options(kind: &str, min_zoom: u32, max_zoom: u32) -> MarkerOptions {
        MarkerOptions {
            kind: kind.to_owned(),
            min_zoom,
            max_zoom,
            ..MarkerOptions::default()
        }
    }

    #[test]
    fn validates_marker_fields() {
        let marker = Marker::new(
            1,
            GeoPoint::new(53.9023, 27.5619).unwrap(),
            options("cafe", 10, 18),
        )
        .unwrap();

        assert_eq!(marker.id, 1);
        assert_eq!(marker.kind(), "cafe");
        assert_eq!(marker.point(), GeoPoint::new(53.9023, 27.5619).unwrap());
        assert!(marker.is_visible_at_zoom(12));
        assert!(!marker.is_visible_at_zoom(9));
    }

    #[test]
    fn default_marker_options_are_clusterable() {
        assert!(MarkerOptions::default().clusterable);
    }

    #[test]
    fn default_marker_options_defer_interpolation() {
        // `None` = defer to the engine's global MarkerInterpolationConfig (additive
        // API default; existing callers are unaffected).
        assert_eq!(MarkerOptions::default().interpolate, None);
    }

    #[test]
    fn rejects_invalid_marker_zoom_range() {
        assert!(matches!(
            Marker::new(
                1,
                GeoPoint::new(53.0, 27.0).unwrap(),
                options("cafe", 18, 10)
            ),
            Err(TileError::InvalidMarkerZoomRange { .. })
        ));
        assert!(matches!(
            Marker::new(
                1,
                GeoPoint::new(53.0, 27.0).unwrap(),
                options("cafe", 0, TileId::MAX_ZOOM + 1),
            ),
            Err(TileError::InvalidZoom { .. })
        ));
    }
}
