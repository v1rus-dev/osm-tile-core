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

use osm_renderer::{GeoPoint, HitCandidate, MapProjection, Marker, MarkerId};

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

/// An owned snapshot of one rebuild's individual markers + cluster representatives,
/// publishable cross-thread and convertible to borrowed [`HitCandidate`]s for the
/// pure [`osm_renderer::hit_test`].
#[derive(Debug, Clone, Default)]
pub(crate) struct HitModelSnapshot {
    markers: Vec<HitMarker>,
    clusters: Vec<HitCluster>,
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
        }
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
