use crate::{GeoBounds, Viewport};

use super::*;

fn marker(id: MarkerId, lat: f64, lon: f64, min_zoom: u32, max_zoom: u32) -> Marker {
    Marker::new(
        id,
        crate::GeoPoint::new(lat, lon).unwrap(),
        crate::MarkerOptions {
            kind: "poi".to_owned(),
            min_zoom,
            max_zoom,
            ..Default::default()
        },
    )
    .unwrap()
}

fn minsk_viewport(zoom: u32) -> Viewport {
    Viewport::new(GeoBounds::new(53.0, 27.0, 54.5, 28.5).unwrap(), zoom).unwrap()
}

#[test]
fn manages_marker_store_operations() {
    let mut state = MapState::new();

    state
        .replace_markers(vec![
            marker(1, 53.9, 27.5, 0, 18),
            marker(1, 54.0, 27.6, 0, 18),
        ])
        .unwrap();
    assert_eq!(state.marker_count(), 1);

    state
        .upsert_markers(vec![marker(2, 53.91, 27.51, 0, 18)])
        .unwrap();
    assert_eq!(state.marker_count(), 2);

    assert_eq!(state.remove_marker(1).unwrap().id, 1);
    assert_eq!(state.marker_count(), 1);

    state.clear_markers();
    assert_eq!(state.marker_count(), 0);
}

#[test]
fn visible_markers_require_viewport() {
    let state = MapState::new();

    assert!(matches!(
        state.visible_markers(),
        Err(TileError::MissingViewport)
    ));
    assert!(matches!(
        state.clustered_markers(),
        Err(TileError::MissingViewport)
    ));
}

#[test]
fn visible_markers_filter_by_bounds_zoom_and_sort_by_id() {
    let mut state = MapState::new();
    state.set_viewport(minsk_viewport(12)).unwrap();
    state
        .replace_markers(vec![
            marker(3, 53.92, 27.56, 0, 18),
            marker(1, 53.91, 27.55, 0, 18),
            marker(2, 52.0, 27.55, 0, 18),
            marker(4, 53.93, 27.57, 13, 18),
        ])
        .unwrap();

    let ids = state
        .visible_markers()
        .unwrap()
        .into_iter()
        .map(|marker| marker.id)
        .collect::<Vec<_>>();

    assert_eq!(ids, vec![1, 3]);
}

#[test]
fn clustered_markers_cluster_visible_markers_only() {
    let mut state = MapState::new();
    state.set_viewport(minsk_viewport(14)).unwrap();
    state.set_cluster_radius_px(128.0).unwrap();
    state
        .replace_markers(vec![
            marker(1, 53.9000, 27.5600, 0, 18),
            marker(2, 53.9001, 27.5601, 0, 18),
            marker(3, 53.0, 28.4, 0, 18),
            marker(4, 52.0, 27.5, 0, 18),
        ])
        .unwrap();

    let items = state.clustered_markers().unwrap();

    assert!(items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Cluster(cluster)
            if cluster.count == 2 && cluster.marker_ids == vec![1, 2]
    )));
    assert!(items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Marker(marker) if marker.id == 3
    )));
    assert!(!items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Marker(marker) if marker.id == 4
    )));
}

#[test]
fn clustered_all_ignores_viewport_but_respects_zoom() {
    let mut state = MapState::new();
    state.set_viewport(minsk_viewport(14)).unwrap();
    state.set_cluster_radius_px(128.0).unwrap();
    state
        .replace_markers(vec![
            marker(1, 53.9000, 27.5600, 0, 18),
            marker(2, 53.9001, 27.5601, 0, 18),
            marker(3, 52.0, 27.5, 0, 18),
            marker(4, 53.9, 27.56, 15, 18),
        ])
        .unwrap();

    let items = state.clustered_all(14).unwrap();
    let visible_ids = items
        .iter()
        .flat_map(|item| match item {
            MarkerRenderItem::Marker(marker) => vec![marker.id],
            MarkerRenderItem::Cluster(cluster) => cluster.marker_ids.clone(),
        })
        .collect::<Vec<_>>();

    assert!(visible_ids.contains(&3));
    assert!(!visible_ids.contains(&4));
}

fn marker_flags(id: MarkerId, lat: f64, lon: f64, pinned: bool, clusterable: bool) -> Marker {
    Marker::new(
        id,
        crate::GeoPoint::new(lat, lon).unwrap(),
        crate::MarkerOptions {
            kind: "poi".to_owned(),
            min_zoom: 0,
            max_zoom: 18,
            pinned,
            clusterable,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn pinned_marker_is_not_absorbed_into_cluster() {
    // Three markers in the same radius: 1 and 2 cluster; 3 is pinned, so it is
    // excluded from clustering and returned as its own marker (was absorbed
    // before this refactor — disclosed intentional AC-17 delta).
    let mut state = MapState::new();
    state.set_viewport(minsk_viewport(14)).unwrap();
    state.set_cluster_radius_px(128.0).unwrap();
    state
        .replace_markers(vec![
            marker_flags(1, 53.9000, 27.5600, false, true),
            marker_flags(2, 53.9001, 27.5601, false, true),
            marker_flags(3, 53.9002, 27.5602, true, true),
        ])
        .unwrap();

    let items = state.clustered_markers().unwrap();

    assert!(items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Cluster(cluster)
            if cluster.count == 2 && cluster.marker_ids == vec![1, 2]
    )));
    assert!(items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Marker(marker) if marker.id == 3
    )));
    assert!(!items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Cluster(cluster) if cluster.marker_ids.contains(&3)
    )));
}

#[test]
fn non_clusterable_marker_is_not_absorbed_into_cluster() {
    // Same as above but marker 3 opts out via `clusterable = false`.
    let mut state = MapState::new();
    state.set_viewport(minsk_viewport(14)).unwrap();
    state.set_cluster_radius_px(128.0).unwrap();
    state
        .replace_markers(vec![
            marker_flags(1, 53.9000, 27.5600, false, true),
            marker_flags(2, 53.9001, 27.5601, false, true),
            marker_flags(3, 53.9002, 27.5602, false, false),
        ])
        .unwrap();

    let items = state.clustered_markers().unwrap();

    assert!(items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Cluster(cluster)
            if cluster.count == 2 && cluster.marker_ids == vec![1, 2]
    )));
    assert!(items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Marker(marker) if marker.id == 3
    )));
    assert!(!items.iter().any(|item| matches!(
        item,
        MarkerRenderItem::Cluster(cluster) if cluster.marker_ids.contains(&3)
    )));
}

#[test]
fn cluster_id_preserves_frozen_format() {
    // Guards the `cluster:{zoom}:{cell_x}:{cell_y}` id regression. The expected
    // cell is derived through the same public projection the impl uses, so the
    // assertion pins the format template + cell-derivation, not a magic string.
    let zoom = 14;
    let radius_px = 128.0;
    let mut state = MapState::new();
    state.set_viewport(minsk_viewport(zoom)).unwrap();
    state.set_cluster_radius_px(radius_px).unwrap();
    state
        .replace_markers(vec![
            marker(1, 53.9000, 27.5600, 0, 18),
            marker(2, 53.9001, 27.5601, 0, 18),
        ])
        .unwrap();

    let items = state.clustered_markers().unwrap();

    let cluster = items
        .iter()
        .find_map(|item| match item {
            MarkerRenderItem::Cluster(cluster) => Some(cluster),
            _ => None,
        })
        .expect("markers 1 and 2 form a cluster at this zoom/radius");

    // Min-id member (id 1) is the cell anchor, matching the impl.
    let (world_x, world_y) = MapProjection::WebMercator
        .project_to_world_pixels(crate::GeoPoint::new(53.9000, 27.5600).unwrap(), zoom)
        .unwrap();
    let cell_x = (world_x / radius_px).floor() as i64;
    let cell_y = (world_y / radius_px).floor() as i64;

    assert_eq!(cluster.id, format!("cluster:{zoom}:{cell_x}:{cell_y}"));
    assert_eq!(cluster.marker_ids, vec![1, 2]);
}

#[test]
fn rejects_invalid_cluster_radius() {
    let mut state = MapState::new();

    assert!(matches!(
        state.set_cluster_radius_px(0.0),
        Err(TileError::InvalidClusterRadius { .. })
    ));
}
