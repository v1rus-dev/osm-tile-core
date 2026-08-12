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
mod tests;
