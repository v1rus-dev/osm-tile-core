use std::collections::HashMap;

use crate::clustering::{self, ClusterParams, ClusterPoint};
use crate::{
    ClusterAlgorithm, MapProjection, Marker, MarkerCluster, MarkerId, MarkerRenderItem, TileError,
    Viewport,
};
use osm_core::validate_zoom_level;

pub const DEFAULT_CLUSTER_RADIUS_PX: f64 = 64.0;
#[derive(Debug, Clone)]
pub struct MapState {
    viewport: Option<Viewport>,
    markers: HashMap<MarkerId, Marker>,
    cluster_radius_px: f64,
}

impl Default for MapState {
    fn default() -> Self {
        Self::new()
    }
}

impl MapState {
    pub fn new() -> Self {
        Self {
            viewport: None,
            markers: HashMap::new(),
            cluster_radius_px: DEFAULT_CLUSTER_RADIUS_PX,
        }
    }

    pub fn viewport(&self) -> Option<Viewport> {
        self.viewport
    }

    pub fn marker_count(&self) -> usize {
        self.markers.len()
    }

    pub fn cluster_radius_px(&self) -> f64 {
        self.cluster_radius_px
    }

    pub fn set_viewport(&mut self, viewport: Viewport) -> Result<(), TileError> {
        self.viewport = Some(viewport.validate()?);
        Ok(())
    }

    pub fn set_cluster_radius_px(&mut self, radius_px: f64) -> Result<(), TileError> {
        validate_cluster_radius(radius_px)?;
        self.cluster_radius_px = radius_px;
        Ok(())
    }

    pub fn replace_markers(
        &mut self,
        markers: impl IntoIterator<Item = Marker>,
    ) -> Result<(), TileError> {
        let mut next_markers = HashMap::new();

        for marker in markers {
            let marker = marker.validate()?;
            next_markers.insert(marker.id, marker);
        }

        self.markers = next_markers;
        Ok(())
    }

    pub fn upsert_markers(
        &mut self,
        markers: impl IntoIterator<Item = Marker>,
    ) -> Result<(), TileError> {
        let markers = markers
            .into_iter()
            .map(Marker::validate)
            .collect::<Result<Vec<_>, _>>()?;

        for marker in markers {
            self.markers.insert(marker.id, marker);
        }

        Ok(())
    }

    pub fn remove_marker(&mut self, id: MarkerId) -> Option<Marker> {
        self.markers.remove(&id)
    }

    pub fn clear_markers(&mut self) {
        self.markers.clear();
    }

    pub fn visible_markers(&self) -> Result<Vec<Marker>, TileError> {
        let viewport = self.viewport.ok_or(TileError::MissingViewport)?;

        Ok(self.visible_markers_for_viewport(viewport))
    }

    pub fn clustered_markers(&self) -> Result<Vec<MarkerRenderItem>, TileError> {
        let viewport = self.viewport.ok_or(TileError::MissingViewport)?;
        let markers = self.visible_markers_for_viewport(viewport);

        cluster_markers(markers, viewport.zoom, self.cluster_radius_px)
    }

    pub fn clustered_all(&self, zoom: u32) -> Result<Vec<MarkerRenderItem>, TileError> {
        validate_zoom(zoom)?;
        let markers = self.markers_visible_at_zoom(zoom);

        cluster_markers(markers, zoom, self.cluster_radius_px)
    }

    pub fn clustered_markers_with_radius(
        &self,
        radius_px: f64,
    ) -> Result<Vec<MarkerRenderItem>, TileError> {
        validate_cluster_radius(radius_px)?;
        let viewport = self.viewport.ok_or(TileError::MissingViewport)?;
        let markers = self.visible_markers_for_viewport(viewport);

        cluster_markers(markers, viewport.zoom, radius_px)
    }

    pub fn clustered_all_with_radius(
        &self,
        zoom: u32,
        radius_px: f64,
    ) -> Result<Vec<MarkerRenderItem>, TileError> {
        validate_zoom(zoom)?;
        validate_cluster_radius(radius_px)?;
        let markers = self.markers_visible_at_zoom(zoom);

        cluster_markers(markers, zoom, radius_px)
    }

    fn visible_markers_for_viewport(&self, viewport: Viewport) -> Vec<Marker> {
        let mut markers = self
            .markers
            .values()
            .filter(|marker| marker.is_visible_at_zoom(viewport.zoom))
            .filter(|marker| viewport.bounds.contains(marker.point()))
            .cloned()
            .collect::<Vec<_>>();

        markers.sort_by_key(|marker| marker.id);
        markers
    }

    fn markers_visible_at_zoom(&self, zoom: u32) -> Vec<Marker> {
        let mut markers = self
            .markers
            .values()
            .filter(|marker| marker.is_visible_at_zoom(zoom))
            .cloned()
            .collect::<Vec<_>>();

        markers.sort_by_key(|marker| marker.id);
        markers
    }
}

fn cluster_markers(
    markers: Vec<Marker>,
    zoom: u32,
    radius_px: f64,
) -> Result<Vec<MarkerRenderItem>, TileError> {
    validate_zoom(zoom)?;
    validate_cluster_radius(radius_px)?;

    // Project each marker to world pixels at the target zoom (same projection the
    // old grid code used) and build the grouping input. `clusterable` honours both
    // the per-marker opt-out and the pinned exemption (AC-17 clause a): a pinned or
    // opted-out marker is never absorbed into a cluster. Selection is native-only —
    // `MapState` has no selection concept — so it is intentionally absent here.
    let mut by_id = HashMap::<MarkerId, Marker>::with_capacity(markers.len());
    let mut points = Vec::with_capacity(markers.len());
    for marker in markers {
        let world_px = MapProjection::WebMercator.project_to_world_pixels(marker.point(), zoom)?;
        points.push(ClusterPoint {
            id: marker.id,
            world_px,
            // `MapState` has no selection concept — pass `false`.
            clusterable: marker.is_clusterable(false),
        });
        by_id.insert(marker.id, marker);
    }

    // Mobile stays on `Grid` (NOT the `Radial` default): it preserves the frozen
    // grid output and keeps every group inside a single world-pixel cell, so the
    // `cluster:{zoom}:{cell_x}:{cell_y}` id below is well-defined. `min_points: 2`
    // reproduces the old "cell of one → individual marker" rule. `cluster` returns
    // groups sorted by min member id with members sorted by id — matching the old
    // cell ordering (cells sorted by min marker id, members sorted by id).
    let groups = clustering::cluster(
        &points,
        &ClusterParams {
            radius_px,
            min_points: 2,
            algorithm: ClusterAlgorithm::Grid,
        },
    );

    let mut items = Vec::with_capacity(groups.len());

    for group in groups {
        if group.member_ids.len() == 1 {
            let marker = by_id
                .remove(&group.member_ids[0])
                .expect("group member id originates from the input markers");
            items.push(MarkerRenderItem::Marker(marker));
            continue;
        }

        let count = group.member_ids.len();
        let members = group
            .member_ids
            .iter()
            .map(|id| {
                by_id
                    .get(id)
                    .expect("group member id originates from the input markers")
            })
            .collect::<Vec<_>>();

        let lat = members.iter().map(|marker| marker.lat).sum::<f64>() / count as f64;
        let lon = members.iter().map(|marker| marker.lon).sum::<f64>() / count as f64;

        // Re-derive the cell from the min-id member's projection to reconstruct the
        // frozen id. Under `Grid` every member shares one cell, so any member gives
        // the same cell; the min-id member (member_ids are sorted ascending) is used
        // for determinism.
        let (world_x, world_y) =
            MapProjection::WebMercator.project_to_world_pixels(members[0].point(), zoom)?;
        let cell_x = (world_x / radius_px).floor() as i64;
        let cell_y = (world_y / radius_px).floor() as i64;

        items.push(MarkerRenderItem::Cluster(MarkerCluster {
            id: format!("cluster:{zoom}:{cell_x}:{cell_y}"),
            lat,
            lon,
            count,
            marker_ids: group.member_ids,
        }));
    }

    Ok(items)
}

fn validate_zoom(zoom: u32) -> Result<(), TileError> {
    validate_zoom_level(zoom).map_err(TileError::from)
}

fn validate_cluster_radius(radius: f64) -> Result<(), TileError> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(TileError::InvalidClusterRadius { radius });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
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
}
