//! Pure screen-space marker hit-testing (foundation for Phase-3 interaction).
//!
//! This module lays the AC-19/AC-29 base: resolve each candidate marker's
//! rendered footprint through the shared [`project_geo_to_screen`] transform
//! (so rotation-about-focal and content insets are honored), then scan the
//! deterministic AC-29 stacking order **in reverse** (top-most first) and return
//! the first footprint that contains the screen point. Full tap-event wiring is
//! Phase 3; this is intentionally minimal but real — it computes containment
//! through the same transform the renderer uses.
//!
//! Pure and GPU-free: inputs are markers + their resolved layer `z_index` /
//! selection state + the camera/viewport + a screen point. There is no geo
//! inverse (screen-space only, per the spec).

use std::collections::HashMap;

use crate::camera::project_geo_to_screen;
use crate::marker_store::{StackingEntry, stacking_order};
use crate::marker_style::{DefaultPointStyle, MarkerIcon};
use crate::{MapCamera, Marker, MarkerId, RenderError, RenderViewport};

/// One marker offered to [`hit_test`], paired with the layer state that resolves
/// its stacking key: the `z_index` it is emitted under and whether it is
/// selected (selection folds into `on_top` alongside `pinned`, per AC-29).
#[derive(Debug, Clone, Copy)]
pub struct HitCandidate<'a> {
    pub marker: &'a Marker,
    pub z_index: i32,
    pub is_selected: bool,
}

impl<'a> HitCandidate<'a> {
    pub fn new(marker: &'a Marker, z_index: i32, is_selected: bool) -> Self {
        Self {
            marker,
            z_index,
            is_selected,
        }
    }
}

/// The result of a successful hit-test: the top-most marker whose footprint
/// contains the tested point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitTarget {
    pub id: MarkerId,
}

/// A marker's rendered screen footprint: an axis-aligned square of `size_px`
/// device pixels, positioned so its anchor point lands on the marker's geo
/// coordinate (resolved through the full camera transform).
///
/// The quad extent and anchor/pixel offset are applied in **screen space after**
/// the rotation transform (AC-4 billboard rule): the anchored screen point comes
/// from [`project_geo_to_screen`] (which already applied rotation-about-focal),
/// and the square is then laid out on the screen axes. Per-marker
/// `screen_rotation` is not applied to the footprint box in this Phase-0
/// foundation (documented simplification; the box stays screen-axis-aligned).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerFootprint {
    pub id: MarkerId,
    /// Anchored screen point (what touches the geo coordinate), incl. the
    /// anchor's pixel offset. In physical px, `x` right / `y` down.
    pub anchor_screen: (f64, f64),
    /// Top-left corner of the footprint square, in physical px.
    pub min: (f64, f64),
    /// Side length of the (square) footprint, in physical px.
    pub size_px: f64,
}

impl MarkerFootprint {
    /// Resolve a marker's footprint through the shared camera transform.
    pub fn for_marker(
        marker: &Marker,
        camera: MapCamera,
        viewport: RenderViewport,
    ) -> Result<Self, RenderError> {
        let anchored = project_geo_to_screen(camera, viewport, marker.point())?;
        let [off_x, off_y] = marker.options.anchor.pixel_offset;
        let anchor_screen = (anchored.0 + off_x as f64, anchored.1 + off_y as f64);

        let size_px = marker_size_px(marker);
        // The anchor sits at normalized (nx, ny) within the size×size quad, so the
        // top-left corner is the anchored point shifted back by that fraction.
        let [nx, ny] = marker.options.anchor.resolve();
        let min = (
            anchor_screen.0 - nx as f64 * size_px,
            anchor_screen.1 - ny as f64 * size_px,
        );

        Ok(Self {
            id: marker.id,
            anchor_screen,
            min,
            size_px,
        })
    }

    /// Whether the given screen point (physical px) falls within this footprint
    /// (inclusive of the edges).
    pub fn contains(&self, point: (f64, f64)) -> bool {
        let (px, py) = point;
        px >= self.min.0
            && px <= self.min.0 + self.size_px
            && py >= self.min.1
            && py <= self.min.1 + self.size_px
    }
}

/// Screen size (side length in device px) of a marker's footprint.
///
/// A `MarkerIcon::Icon` has no atlas in Phase 0 and falls back to the
/// default-point rendering, so it is sized with the default-point extent here
/// too (never invisible), matching the renderer's Phase-0 fallback policy.
fn marker_size_px(marker: &Marker) -> f64 {
    match marker.options.icon {
        MarkerIcon::Default(style) => style.size_px as f64,
        MarkerIcon::Icon(_) => DefaultPointStyle::default().size_px as f64,
    }
}

/// Hit-test a screen point against the candidate markers.
///
/// Builds the deterministic AC-29 stacking order from the candidates, then scans
/// it **in reverse** (top-most first) and returns the first marker whose
/// footprint contains `screen_point`, or `None` if the point hits no marker.
/// Each footprint is resolved through [`project_geo_to_screen`], so rotation and
/// content insets are honored (AC-19).
pub fn hit_test(
    candidates: &[HitCandidate<'_>],
    camera: MapCamera,
    viewport: RenderViewport,
    screen_point: (f64, f64),
) -> Result<Option<HitTarget>, RenderError> {
    let camera = camera.validate()?;
    let viewport = viewport.validate()?;

    let mut footprints: HashMap<MarkerId, MarkerFootprint> =
        HashMap::with_capacity(candidates.len());
    let mut entries: Vec<StackingEntry> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        footprints.insert(
            candidate.marker.id,
            MarkerFootprint::for_marker(candidate.marker, camera, viewport)?,
        );
        entries.push(StackingEntry::new(
            candidate.marker,
            candidate.z_index,
            // Opacity is irrelevant to hit-testing (it never touches the stacking
            // key); the footprint scan only needs the ordering, so pass 1.0.
            1.0,
            candidate.is_selected,
        ));
    }

    // `stacking_order` is draw order (index 0 bottom, last top). The hit-test
    // scans it in reverse so the visually top-most marker is returned first.
    let ordered = stacking_order(entries);
    for entry in ordered.iter().rev() {
        if let Some(footprint) = footprints.get(&entry.id)
            && footprint.contains(screen_point)
        {
            return Ok(Some(HitTarget { id: entry.id }));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MarkerOptions;
    use crate::marker_style::{Anchor, AnchorPoint, NamedAnchor};
    use osm_core::GeoPoint;

    fn marker_at(id: MarkerId, lat: f64, lon: f64, size_px: f32) -> Marker {
        Marker::new(
            id,
            GeoPoint::new(lat, lon).unwrap(),
            MarkerOptions {
                icon: MarkerIcon::Default(DefaultPointStyle {
                    size_px,
                    ..DefaultPointStyle::default()
                }),
                ..MarkerOptions::default()
            },
        )
        .unwrap()
    }

    // Camera + viewport used by the overlap tests: center (0,0), z2 (scale 1),
    // north-up, 256×256 no insets ⇒ focal (128, 128), 1 world px = 1 screen px.
    fn flat_camera() -> (MapCamera, RenderViewport) {
        (
            MapCamera::new(0.0, 0.0, 2.0).unwrap(),
            RenderViewport::new(256, 256, 1.0).unwrap(),
        )
    }

    #[test]
    fn hit_test_returns_top_most_of_two_overlapping_footprints() {
        // A at lon 0 → screen (128,128); B at lon 7.03125 → world_x 532 → screen
        // (148,128). Both size 40 centered ⇒ A covers x∈[108,148], B x∈[128,168];
        // overlap x∈[128,148]. B has the higher z_index, so it draws on top and
        // the reverse-scan must return B for a point in the overlap.
        let (camera, viewport) = flat_camera();
        let a = marker_at(1, 0.0, 0.0, 40.0);
        let b = marker_at(2, 0.0, 7.031_25, 40.0);
        let candidates = [
            HitCandidate::new(&a, 0, false),
            HitCandidate::new(&b, 1, false),
        ];

        // Inside the overlap ⇒ top-most (B).
        assert_eq!(
            hit_test(&candidates, camera, viewport, (140.0, 128.0)).unwrap(),
            Some(HitTarget { id: 2 })
        );
        // Inside A only (x=115 < 128, outside B) ⇒ A.
        assert_eq!(
            hit_test(&candidates, camera, viewport, (115.0, 128.0)).unwrap(),
            Some(HitTarget { id: 1 })
        );
        // Outside both ⇒ None.
        assert_eq!(
            hit_test(&candidates, camera, viewport, (10.0, 10.0)).unwrap(),
            None
        );
    }

    #[test]
    fn hit_test_selection_puts_marker_on_top_at_equal_z() {
        // Same z_index and location: the SELECTED marker gains pinned-for-ordering
        // semantics (AC-29) and must win the overlap.
        let (camera, viewport) = flat_camera();
        let a = marker_at(1, 0.0, 0.0, 40.0);
        let b = marker_at(2, 0.0, 0.0, 40.0);
        let candidates = [
            HitCandidate::new(&a, 0, false),
            HitCandidate::new(&b, 0, true), // selected ⇒ on top
        ];
        assert_eq!(
            hit_test(&candidates, camera, viewport, (128.0, 128.0)).unwrap(),
            Some(HitTarget { id: 2 })
        );
    }

    #[test]
    fn hit_test_empty_candidates_is_none() {
        let (camera, viewport) = flat_camera();
        assert_eq!(
            hit_test(&[], camera, viewport, (128.0, 128.0)).unwrap(),
            None
        );
    }

    #[test]
    fn footprint_resolves_through_rotated_inset_transform() {
        // AC-19: the footprint must be resolved through the full transform incl.
        // rotation & insets. The anchored screen point (center anchor) is the
        // footprint center, so it is contained; a point a whole footprint away is
        // not.
        let camera = MapCamera {
            bearing: 30.0,
            ..MapCamera::new(0.0, 0.0, 3.0).unwrap()
        };
        let viewport = RenderViewport::new(400, 300, 1.0)
            .unwrap()
            .with_content_insets(80.0, 40.0, 0.0, 0.0)
            .unwrap();
        let marker = marker_at(7, 40.0, 30.0, 24.0);

        let footprint = MarkerFootprint::for_marker(&marker, camera, viewport).unwrap();
        let anchor = project_geo_to_screen(camera, viewport, marker.point()).unwrap();

        // Center anchor ⇒ the anchored point equals the footprint center.
        assert_eq!(footprint.anchor_screen, anchor);
        assert!(footprint.contains(anchor));
        assert!(!footprint.contains((anchor.0 + 100.0, anchor.1 + 100.0)));
    }

    #[test]
    fn footprint_honors_non_center_anchor_and_pixel_offset() {
        // A Bottom anchor with a pixel offset shifts the square: the anchored
        // point sits at the bottom-center of the box, and the offset moves it.
        let (camera, viewport) = flat_camera();
        let marker = Marker::new(
            9,
            GeoPoint::new(0.0, 0.0).unwrap(),
            MarkerOptions {
                icon: MarkerIcon::Default(DefaultPointStyle {
                    size_px: 20.0,
                    ..DefaultPointStyle::default()
                }),
                anchor: Anchor {
                    point: AnchorPoint::Named(NamedAnchor::Bottom),
                    pixel_offset: [4.0, -6.0],
                },
                ..MarkerOptions::default()
            },
        )
        .unwrap();

        let footprint = MarkerFootprint::for_marker(&marker, camera, viewport).unwrap();
        // Geo (0,0) → screen (128,128); + offset (4,-6) ⇒ anchored (132,122).
        assert_eq!(footprint.anchor_screen, (132.0, 122.0));
        // Bottom-center anchor (nx=0.5, ny=1.0), size 20 ⇒ min = (132-10, 122-20).
        assert_eq!(footprint.min, (122.0, 102.0));
        assert!(footprint.contains((132.0, 122.0)));
        // Just below the anchored bottom edge ⇒ outside.
        assert!(!footprint.contains((132.0, 123.0)));
    }

    #[test]
    fn footprint_icon_variant_falls_back_to_default_size() {
        let (camera, viewport) = flat_camera();
        let marker = Marker::new(
            3,
            GeoPoint::new(0.0, 0.0).unwrap(),
            MarkerOptions {
                icon: MarkerIcon::Icon(crate::marker_style::IconId(1)),
                ..MarkerOptions::default()
            },
        )
        .unwrap();
        let footprint = MarkerFootprint::for_marker(&marker, camera, viewport).unwrap();
        assert_eq!(
            footprint.size_px,
            DefaultPointStyle::default().size_px as f64
        );
    }
}
