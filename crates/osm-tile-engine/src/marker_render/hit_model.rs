//! Owned, GPU-free snapshot of the markers/clusters a rebuild placed, captured so
//! screen-space hit-testing can run off the render thread.
//!
//! The pure [`osm_renderer::hit_test`] borrows a slice of [`HitCandidate`]s tied to
//! live [`Marker`]s. Those markers live in the worker's [`MarkerStore`], which the
//! caller thread cannot touch. This snapshot owns everything hit-testing needs — a
//! cloned [`Marker`] per individual (it carries all footprint inputs:
//! point/anchor/icon/size) and the resolved geo centroid + on-screen size + members
//! per cluster — so it can be published cross-thread behind an `Arc` and queried
//! (through [`Self::candidates`]) on the caller thread with no store access.
//!
//! It is built by [`build_marker_instances`] at the SAME emission points as the GPU
//! instances (no second clustering pass), so it reproduces the exact render grouping:
//! same first-match-wins claiming, same singleton/rep split, same centroid/size/z.
//!
//! [`build_marker_instances`]: super::pipeline::build_marker_instances
//! [`MarkerStore`]: osm_renderer::MarkerStore

use osm_renderer::{
    ClusterAlgorithm, ClusterParams, ClusterPoint, ClusterRadius, GeoPoint, HitCandidate,
    MapProjection, Marker, MarkerId, TileId, cluster, members_separated,
};

use super::pipeline::resolve_cluster_radius_px;

/// One individual (non-clustered) marker as it was emitted, owning a clone of the
/// backing [`Marker`] so the footprint (point/anchor/icon/size) can be resolved
/// without the store.
#[derive(Debug, Clone)]
struct HitMarker {
    marker: Marker,
    z_index: i32,
    is_selected: bool,
}

/// One cluster representative as it was emitted: its geo centroid (unprojected from
/// the z0 world-pixel centroid the GPU rep uses), on-screen size, and the members it
/// stands for. `on_top` mirrors the GPU pipeline's synthetic stacking key — a cluster
/// only ever absorbs non-pinned / non-selected markers, so it is always `false`.
#[derive(Debug, Clone)]
pub(crate) struct HitCluster {
    centroid: GeoPoint,
    size_px: f64,
    member_ids: Vec<MarkerId>,
    z_index: i32,
    on_top: bool,
}

/// Per-clustering-layer context captured during a rebuild so the cluster
/// dissolve-zoom (the zoom at which a tapped cluster breaks apart) can be computed
/// LAZILY on tap — re-clustering the WHOLE layer at trial zooms — instead of eagerly
/// per rebuild for every cluster.
///
/// `points_z0` holds EVERY claimed marker of the layer (not just one cluster's
/// members) at its UN-scaled zoom-0 world-pixel position, because a grid re-bucket
/// re-partitions all of them: the tapped members separate only relative to the rest.
#[derive(Debug, Clone)]
pub(crate) struct LayerClusterContext {
    /// All claimed markers of the layer: `(id, un-scaled z0 world-px, clusterable)`.
    points_z0: Vec<(MarkerId, (f64, f64), bool)>,
    radius: ClusterRadius,
    algorithm: ClusterAlgorithm,
    min_points: usize,
    /// `ClusterOptions::max_zoom` — clustering stops above this.
    cluster_max_zoom: u32,
    /// `MarkerLayer::max_zoom` — the layer stops contributing above this.
    layer_max_zoom: u32,
    /// Reference latitude captured at rebuild, for `Meters`-radius resolution.
    focal_lat: f64,
    /// Snapped zoom at capture; the dissolve scan starts at `from_zoom + 1`.
    from_zoom: u32,
}

impl LayerClusterContext {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        points_z0: Vec<(MarkerId, (f64, f64), bool)>,
        radius: ClusterRadius,
        algorithm: ClusterAlgorithm,
        min_points: usize,
        cluster_max_zoom: u32,
        layer_max_zoom: u32,
        focal_lat: f64,
        from_zoom: u32,
    ) -> Self {
        Self {
            points_z0,
            radius,
            algorithm,
            min_points,
            cluster_max_zoom,
            layer_max_zoom,
            focal_lat,
            from_zoom,
        }
    }

    fn contains(&self, id: MarkerId) -> bool {
        self.points_z0.iter().any(|(pid, _, _)| *pid == id)
    }
}

/// The zoom at which the `tapped` cluster members are no longer all in ONE group when
/// the whole layer is re-clustered — a PURE scan, unit-testable without the worker.
///
/// Linear scan (NOT binary) `z` in `from_zoom+1 ..= cap`, where `cap = min(cluster/
/// layer max_zoom) + 1` clamped to [`TileId::MAX_ZOOM`] (both gate `clusters_at`, so
/// above either ceiling the layer no longer clusters ⇒ dissolved). For each `z`, every
/// point is projected to `z0 · 2^z` world-px (matching the pipeline's grouping scale),
/// re-clustered, and tested with [`members_separated`]. Returns the first separating
/// `z`, else the cap. Binary search would be wrong: a `Meters` radius is
/// zoom-invariant, so the grouping is flat and only "separates" at the cap.
pub(crate) fn dissolve_zoom(ctx: &LayerClusterContext, tapped: &[MarkerId]) -> u32 {
    let ceiling = ctx.cluster_max_zoom.min(ctx.layer_max_zoom);
    let cap = (ceiling + 1).min(TileId::MAX_ZOOM);
    let mut z = ctx.from_zoom + 1;
    while z <= cap {
        // world(p, z) = world(p, 0) · 2^z — the same scale the pipeline uses for the
        // grouping distance test (z ≤ MAX_ZOOM = 30, so 1u64<<z fits exactly).
        let zoom_scale = (1u64 << z) as f64;
        let points: Vec<ClusterPoint> = ctx
            .points_z0
            .iter()
            .map(|&(id, (x, y), clusterable)| ClusterPoint {
                id,
                world_px: (x * zoom_scale, y * zoom_scale),
                clusterable,
            })
            .collect();
        let radius_px = resolve_cluster_radius_px(ctx.radius, ctx.focal_lat, z);
        let groups = cluster(
            &points,
            &ClusterParams {
                radius_px,
                min_points: ctx.min_points,
                algorithm: ctx.algorithm,
            },
        );
        if members_separated(&groups, tapped) {
            return z;
        }
        z += 1;
    }
    cap
}

/// An owned snapshot of one rebuild's individual markers + cluster representatives,
/// publishable cross-thread and convertible to borrowed [`HitCandidate`]s for the
/// pure [`osm_renderer::hit_test`].
#[derive(Debug, Clone, Default)]
pub(crate) struct HitModelSnapshot {
    markers: Vec<HitMarker>,
    clusters: Vec<HitCluster>,
    /// One entry per clustering layer, for the lazy cluster dissolve-zoom.
    layer_contexts: Vec<LayerClusterContext>,
}

impl HitModelSnapshot {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Like [`new`](Self::new) but pre-sizes the individual-marker `Vec` for `n`
    /// markers, mirroring the sibling `pairs` allocation in `build_marker_instances`
    /// so a rebuild avoids reallocation churn. Clusters collapse many markers into
    /// few reps, so only the marker vector is hinted.
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            markers: Vec::with_capacity(n),
            clusters: Vec::new(),
            layer_contexts: Vec::new(),
        }
    }

    /// Record one clustering layer's dissolve-zoom context (see [`LayerClusterContext`]).
    pub(crate) fn push_layer_context(&mut self, ctx: LayerClusterContext) {
        self.layer_contexts.push(ctx);
    }

    /// Dissolve zoom for a tapped cluster: find the clustering layer whose captured
    /// point set contains `members[0]`, then scan for the zoom at which those members
    /// no longer share one group. `None` when `members` is empty or no layer owns them.
    pub(crate) fn dissolve_zoom_for(&self, members: &[MarkerId]) -> Option<u32> {
        let first = members.first().copied()?;
        let ctx = self.layer_contexts.iter().find(|c| c.contains(first))?;
        Some(dissolve_zoom(ctx, members))
    }

    /// Geo centroid of the captured cluster containing `id` (a marker belongs to at
    /// most one cluster). `None` if no cluster owns it.
    fn cluster_centroid_of(&self, id: MarkerId) -> Option<GeoPoint> {
        self.clusters
            .iter()
            .find(|cluster| cluster.member_ids.contains(&id))
            .map(|cluster| cluster.centroid)
    }

    /// Combined focus target for a tapped cluster: its geo centroid + the dissolve
    /// zoom (where re-clustering the whole layer splits the members) — resolved in ONE
    /// lookup so the facade takes a single lock. `None` when `members` is empty or no
    /// cluster/layer owns them.
    pub(crate) fn cluster_focus_target(&self, members: &[MarkerId]) -> Option<(GeoPoint, u32)> {
        let first = members.first().copied()?;
        let centroid = self.cluster_centroid_of(first)?;
        let zoom = self.dissolve_zoom_for(members)?;
        Some((centroid, zoom))
    }

    /// Record an individual marker exactly as emitted (a clone of the store marker
    /// plus its resolved layer `z_index` and selection state).
    pub(crate) fn push_marker(&mut self, marker: &Marker, z_index: i32, is_selected: bool) {
        self.markers.push(HitMarker {
            marker: marker.clone(),
            z_index,
            is_selected,
        });
    }

    /// Record a cluster representative. `centroid_z0` is the rep's centroid in
    /// **zoom-0 world pixels** (the exact value the GPU rep stores), so it is
    /// unprojected back to a [`GeoPoint`] at zoom 0. A projection failure (not
    /// reachable for finite z0 inputs at zoom 0) drops the cluster defensively,
    /// mirroring the pipeline's "drop a marker that fails to project" policy.
    /// `on_top` is fixed `false`: clusters never absorb selected/pinned markers.
    pub(crate) fn push_cluster(
        &mut self,
        centroid_z0: (f64, f64),
        size_px: f64,
        member_ids: Vec<MarkerId>,
        z_index: i32,
    ) {
        let Ok(centroid) =
            MapProjection::WebMercator.unproject_from_world_pixels(centroid_z0.0, centroid_z0.1, 0)
        else {
            return;
        };
        self.clusters.push(HitCluster {
            centroid,
            size_px,
            member_ids,
            z_index,
            on_top: false,
        });
    }

    /// Borrow the snapshot as [`HitCandidate`]s for the pure [`osm_renderer::hit_test`].
    /// Marker candidates borrow the owned [`Marker`] (tied to `&self`); cluster
    /// candidates clone their `member_ids` (the pure fn takes them by value).
    pub(crate) fn candidates(&self) -> Vec<HitCandidate<'_>> {
        let mut candidates = Vec::with_capacity(self.markers.len() + self.clusters.len());
        for hit_marker in &self.markers {
            candidates.push(HitCandidate::marker(
                &hit_marker.marker,
                hit_marker.z_index,
                hit_marker.is_selected,
            ));
        }
        for cluster in &self.clusters {
            candidates.push(HitCandidate::cluster(
                cluster.centroid,
                cluster.size_px,
                cluster.member_ids.clone(),
                cluster.z_index,
                cluster.on_top,
            ));
        }
        candidates
    }

    /// Number of individual markers captured (test/instrumentation).
    #[cfg(test)]
    pub(crate) fn marker_count(&self) -> usize {
        self.markers.len()
    }

    /// The captured clusters (test/instrumentation).
    #[cfg(test)]
    pub(crate) fn clusters(&self) -> &[HitCluster] {
        &self.clusters
    }
}

#[cfg(test)]
impl HitCluster {
    pub(crate) fn member_ids(&self) -> &[MarkerId] {
        &self.member_ids
    }

    pub(crate) fn size_px(&self) -> f64 {
        self.size_px
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Marker z0 world-pixel position for the fixtures.
    fn z0(lat: f64, lon: f64) -> (f64, f64) {
        MapProjection::WebMercator
            .project_to_world_pixels(GeoPoint::new(lat, lon).unwrap(), 0)
            .unwrap()
    }

    #[test]
    fn dissolve_zoom_pixels_radius_returns_separation_zoom() {
        // Three markers at lon 0.0 / 0.5 / 1.0 (lat 0) captured while clustered at
        // from_zoom 3 with a Pixels radius. As zoom rises, world-px separation grows
        // (× 2^z) against the FIXED pixel radius, so the group must split at some
        // higher zoom; assert `dissolve_zoom` finds it and it is > from_zoom.
        let ctx = LayerClusterContext::new(
            vec![
                (1, z0(0.0, 0.0), true),
                (2, z0(0.0, 0.5), true),
                (3, z0(0.0, 1.0), true),
            ],
            ClusterRadius::Pixels(60.0),
            ClusterAlgorithm::Radial,
            2,
            20, // cluster_max_zoom
            20, // layer_max_zoom
            0.0,
            3, // from_zoom
        );
        let tapped = [1, 2, 3];
        // Sanity: still one group at from_zoom (they were captured clustered).
        assert!(!members_separated_at(&ctx, &tapped, ctx.from_zoom));
        let z = dissolve_zoom(&ctx, &tapped);
        assert!(z > 3, "must separate above from_zoom, got {z}");
        assert!(z <= 21, "within the cap");
        // At the returned zoom the members really are separated, and NOT at z-1.
        assert!(members_separated_at(&ctx, &tapped, z));
        assert!(!members_separated_at(&ctx, &tapped, z - 1));
    }

    #[test]
    fn dissolve_zoom_meters_radius_returns_cap() {
        // A Meters radius is zoom-invariant (points and radius both scale by 2^z), so
        // the grouping never changes with zoom → the scan never separates and returns
        // the cap = min(cluster_max_zoom, layer_max_zoom) + 1.
        let ctx = LayerClusterContext::new(
            vec![
                (1, z0(10.0, 20.0), true),
                (2, z0(10.0, 20.0005), true),
            ],
            ClusterRadius::Meters(500.0),
            ClusterAlgorithm::Radial,
            2,
            12, // cluster_max_zoom
            15, // layer_max_zoom
            10.0,
            4, // from_zoom
        );
        assert_eq!(dissolve_zoom(&ctx, &[1, 2]), 13, "cap = min(12,15)+1");
    }

    #[test]
    fn cluster_focus_target_returns_centroid_and_dissolve_zoom() {
        let mut model = HitModelSnapshot::new();
        let p1 = z0(0.0, 0.0);
        let p2 = z0(0.0, 0.5);
        // The clustering layer context for the dissolve-zoom scan.
        model.push_layer_context(LayerClusterContext::new(
            vec![(1, p1, true), (2, p2, true)],
            ClusterRadius::Pixels(60.0),
            ClusterAlgorithm::Radial,
            2,
            20,
            20,
            0.0,
            3,
        ));
        // The captured cluster candidate, centered at the members' z0 centroid.
        let centroid_z0 = ((p1.0 + p2.0) / 2.0, (p1.1 + p2.1) / 2.0);
        model.push_cluster(centroid_z0, 40.0, vec![1, 2], 0);

        let expected_centroid = MapProjection::WebMercator
            .unproject_from_world_pixels(centroid_z0.0, centroid_z0.1, 0)
            .unwrap();
        // Lookup by ANY member id resolves the same cluster.
        let (centroid, zoom) = model.cluster_focus_target(&[2, 1]).expect("focus target");
        assert!((centroid.lat - expected_centroid.lat).abs() < 1e-9);
        assert!((centroid.lon - expected_centroid.lon).abs() < 1e-9);
        assert_eq!(
            zoom,
            model.dissolve_zoom_for(&[1, 2]).unwrap(),
            "combined query returns the dissolve zoom"
        );
        // A non-member id owns no cluster → None.
        assert!(model.cluster_focus_target(&[999]).is_none());
    }

    // Test helper mirroring one scan step, so the assertions above can check a
    // specific zoom without exposing the internals.
    fn members_separated_at(ctx: &LayerClusterContext, tapped: &[MarkerId], z: u32) -> bool {
        let zoom_scale = (1u64 << z) as f64;
        let points: Vec<ClusterPoint> = ctx
            .points_z0
            .iter()
            .map(|&(id, (x, y), clusterable)| ClusterPoint {
                id,
                world_px: (x * zoom_scale, y * zoom_scale),
                clusterable,
            })
            .collect();
        let radius_px = resolve_cluster_radius_px(ctx.radius, ctx.focal_lat, z);
        let groups = cluster(
            &points,
            &ClusterParams {
                radius_px,
                min_points: ctx.min_points,
                algorithm: ctx.algorithm,
            },
        );
        members_separated(&groups, tapped)
    }
}
