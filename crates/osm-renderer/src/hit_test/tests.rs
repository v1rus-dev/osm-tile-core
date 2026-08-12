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
        HitCandidate::marker(&a, 0, false),
        HitCandidate::marker(&b, 1, false),
    ];

    // Inside the overlap ⇒ top-most (B).
    assert_eq!(
        hit_test(&candidates, camera, viewport, (140.0, 128.0)).unwrap(),
        Some(HitTarget::Marker(2))
    );
    // Inside A only (x=115 < 128, outside B) ⇒ A.
    assert_eq!(
        hit_test(&candidates, camera, viewport, (115.0, 128.0)).unwrap(),
        Some(HitTarget::Marker(1))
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
        HitCandidate::marker(&a, 0, false),
        HitCandidate::marker(&b, 0, true), // selected ⇒ on top
    ];
    assert_eq!(
        hit_test(&candidates, camera, viewport, (128.0, 128.0)).unwrap(),
        Some(HitTarget::Marker(2))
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

#[test]
fn hit_test_inside_cluster_footprint_returns_cluster_members() {
    // Cluster centroid (0,0) → screen (128,128), size 40 centre-anchored ⇒
    // box x,y ∈ [108,148]. A tap inside returns the cluster with its members.
    let (camera, viewport) = flat_camera();
    let candidates = [HitCandidate::cluster(
        GeoPoint::new(0.0, 0.0).unwrap(),
        40.0,
        vec![5, 3, 9],
        0,
        false,
    )];
    assert_eq!(
        hit_test(&candidates, camera, viewport, (128.0, 128.0)).unwrap(),
        Some(HitTarget::Cluster {
            members: vec![5, 3, 9]
        })
    );
}

#[test]
fn hit_test_outside_cluster_footprint_is_none() {
    // The same cluster box [108,148]²; a tap in empty space misses it.
    let (camera, viewport) = flat_camera();
    let candidates = [HitCandidate::cluster(
        GeoPoint::new(0.0, 0.0).unwrap(),
        40.0,
        vec![1, 2],
        0,
        false,
    )];
    assert_eq!(
        hit_test(&candidates, camera, viewport, (10.0, 10.0)).unwrap(),
        None
    );
}

#[test]
fn hit_test_marker_above_cluster_wins_reverse_scan() {
    // Marker and cluster overlap at (0,0). The marker's higher z_index draws
    // it on top, so the reverse scan returns the marker.
    let (camera, viewport) = flat_camera();
    let marker = marker_at(1, 0.0, 0.0, 40.0);
    let candidates = [
        HitCandidate::cluster(GeoPoint::new(0.0, 0.0).unwrap(), 40.0, vec![7, 8], 0, false),
        HitCandidate::marker(&marker, 1, false),
    ];
    assert_eq!(
        hit_test(&candidates, camera, viewport, (128.0, 128.0)).unwrap(),
        Some(HitTarget::Marker(1))
    );
}

#[test]
fn hit_test_cluster_above_marker_wins_reverse_scan() {
    // Same overlap, but now the cluster's higher z_index draws it on top, so
    // the reverse scan returns the cluster.
    let (camera, viewport) = flat_camera();
    let marker = marker_at(1, 0.0, 0.0, 40.0);
    let candidates = [
        HitCandidate::marker(&marker, 0, false),
        HitCandidate::cluster(GeoPoint::new(0.0, 0.0).unwrap(), 40.0, vec![7, 8], 1, false),
    ];
    assert_eq!(
        hit_test(&candidates, camera, viewport, (128.0, 128.0)).unwrap(),
        Some(HitTarget::Cluster {
            members: vec![7, 8]
        })
    );
}
