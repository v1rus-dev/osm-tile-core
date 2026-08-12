//! Pure screen-space marker hit-testing (foundation for Phase-3 interaction).
//!
//! This module lays the AC-19/AC-29 base: resolve each candidate's rendered
//! footprint (a real marker, or a cluster representative) through the shared
//! [`project_geo_to_screen`] transform (so rotation-about-focal and content
//! insets are honored), then scan the deterministic AC-29 stacking order **in
//! reverse** (top-most first) and return the first footprint that contains the
//! screen point. Full tap-event wiring and the native cluster-candidate source
//! are Phase 3; this is intentionally minimal but real — it computes containment
//! through the same transform the renderer uses.
//!
//! Pure and GPU-free: inputs are marker/cluster candidates + their resolved
//! layer `z_index` / selection state + the camera/viewport + a screen point.
//! There is no geo inverse (screen-space only, per the spec).

use crate::camera::project_geo_to_screen;
use crate::marker_store::{StackingEntry, stacking_cmp};
use crate::marker_style::{DefaultPointStyle, MarkerIcon};
use crate::{GeoPoint, MapCamera, Marker, MarkerId, RenderError, RenderViewport};

/// One candidate offered to [`hit_test`], paired with the layer state that
/// resolves its stacking key.
///
/// A candidate is either a real [`Marker`] (with the `z_index` it is emitted
/// under and whether it is selected — selection folds into `on_top` alongside
/// `pinned`, per AC-29) or a **cluster representative** described by its
/// centroid, on-screen size, and the members it stands for. The cluster variant
/// carries a `Vec<MarkerId>`, so this enum is `Clone` but **not `Copy`**
/// (disclosed Phase-2 API change; the pre-clustering struct was `Copy`).
///
/// This phase only delivers the pure function + its input/footprint types; the
/// native worker cluster-candidate source is Phase 3.
#[derive(Debug, Clone)]
pub enum HitCandidate<'a> {
    /// A real marker, resolved to its footprint via [`MarkerFootprint::for_marker`].
    Marker {
        marker: &'a Marker,
        z_index: i32,
        is_selected: bool,
    },
    /// A cluster representative, resolved via [`MarkerFootprint::for_cluster`].
    /// `on_top` mirrors the synthetic stacking key the GPU pipeline builds for a
    /// cluster (a cluster only ever absorbs non-pinned / non-selected markers,
    /// so it is `false` in practice); the pure fn takes it as given input.
    Cluster {
        centroid: GeoPoint,
        size_px: f64,
        member_ids: Vec<MarkerId>,
        z_index: i32,
        on_top: bool,
    },
}

impl<'a> HitCandidate<'a> {
    /// A marker candidate (mirrors the pre-clustering `HitCandidate::new`).
    pub fn marker(marker: &'a Marker, z_index: i32, is_selected: bool) -> Self {
        Self::Marker {
            marker,
            z_index,
            is_selected,
        }
    }

    /// A cluster candidate standing for `member_ids`, drawn at `centroid` with
    /// side length `size_px`.
    pub fn cluster(
        centroid: GeoPoint,
        size_px: f64,
        member_ids: Vec<MarkerId>,
        z_index: i32,
        on_top: bool,
    ) -> Self {
        Self::Cluster {
            centroid,
            size_px,
            member_ids,
            z_index,
            on_top,
        }
    }
}

/// The result of a successful hit-test: the top-most footprint (marker or
/// cluster) whose footprint contains the tested point.
///
/// A cluster carries the `MarkerId`s of its members but **no cluster id** this
/// phase: the pure [`hit_test`] has the camera but not the cell/radius, so it
/// cannot form the `cluster:{zoom}:{cell}` id — Phase 3 re-associates
/// members → id at the call site. The member `Vec` makes this `Clone + PartialEq`
/// but **not `Copy`/`Eq`** (disclosed Phase-2 API adjustment).
#[derive(Debug, Clone, PartialEq)]
pub enum HitTarget {
    Marker(MarkerId),
    Cluster { members: Vec<MarkerId> },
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
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerFootprint {
    /// The [`HitTarget`] this footprint resolves to (marker or cluster). Carried
    /// on the footprint so the reverse stacking scan returns marker-or-cluster
    /// directly, without a post-sort `HashMap<MarkerId, _>` lookup (a cluster has
    /// no `MarkerId` to key by).
    pub target: HitTarget,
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
            target: HitTarget::Marker(marker.id),
            anchor_screen,
            min,
            size_px,
        })
    }

    /// Resolve a cluster representative's footprint through the shared camera
    /// transform. Mirrors [`for_marker`](Self::for_marker) but anchors at the
    /// `centroid`: a cluster is centre-anchored (`nx = ny = 0.5`) with no pixel
    /// offset, so the anchored screen point is the box centre. The resolved
    /// [`HitTarget::Cluster`] carries `member_ids`.
    pub fn for_cluster(
        centroid: GeoPoint,
        size_px: f64,
        member_ids: Vec<MarkerId>,
        camera: MapCamera,
        viewport: RenderViewport,
    ) -> Result<Self, RenderError> {
        let anchor_screen = project_geo_to_screen(camera, viewport, centroid)?;
        // Centre-anchor (0.5, 0.5), no pixel offset: shift back half the extent.
        let min = (
            anchor_screen.0 - 0.5 * size_px,
            anchor_screen.1 - 0.5 * size_px,
        );

        Ok(Self {
            target: HitTarget::Cluster {
                members: member_ids,
            },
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

/// Hit-test a screen point against the candidate markers and clusters.
///
/// Pairs each candidate's [`StackingEntry`] with its resolved [`MarkerFootprint`]
/// in a `Vec<(StackingEntry, MarkerFootprint)>`, sorts by the public AC-29
/// [`stacking_cmp`] key, then scans **in reverse** (top-most first) and returns
/// the first footprint's [`HitTarget`] that contains `screen_point`, or `None`
/// if the point hits nothing. Each footprint is resolved through
/// [`project_geo_to_screen`], so rotation and content insets are honored (AC-19).
///
/// A cluster candidate has no backing store `Marker`, so the correlation is done
/// through the paired footprint directly (no post-sort `HashMap<MarkerId, _>`
/// lookup): its synthetic `StackingEntry` uses the given `z_index`/`on_top`, the
/// centroid latitude, and `id = min(member_ids)` as the deterministic tiebreak
/// (matching the GPU pipeline's cluster-representative key).
pub fn hit_test(
    candidates: &[HitCandidate<'_>],
    camera: MapCamera,
    viewport: RenderViewport,
    screen_point: (f64, f64),
) -> Result<Option<HitTarget>, RenderError> {
    let camera = camera.validate()?;
    let viewport = viewport.validate()?;

    let mut pairs: Vec<(StackingEntry, MarkerFootprint)> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        match candidate {
            HitCandidate::Marker {
                marker,
                z_index,
                is_selected,
            } => {
                let footprint = MarkerFootprint::for_marker(marker, camera, viewport)?;
                // Opacity is irrelevant to hit-testing (it never touches the
                // stacking key); the scan only needs the ordering, so pass 1.0.
                let entry = StackingEntry::new(marker, *z_index, 1.0, *is_selected);
                pairs.push((entry, footprint));
            }
            HitCandidate::Cluster {
                centroid,
                size_px,
                member_ids,
                z_index,
                on_top,
            } => {
                let footprint = MarkerFootprint::for_cluster(
                    *centroid,
                    *size_px,
                    member_ids.clone(),
                    camera,
                    viewport,
                )?;
                // Synthetic stacking key: centroid latitude drives the
                // descending-lat tiebreak (never the world-px-Y, which would
                // invert north/south); `id = min(member_ids)` is the group's
                // canonical, deterministic tiebreak — never a store lookup.
                let entry = StackingEntry {
                    z_index: *z_index,
                    on_top: *on_top,
                    opacity: 1.0,
                    lat: centroid.lat,
                    id: member_ids.iter().copied().min().unwrap_or(0),
                };
                pairs.push((entry, footprint));
            }
        }
    }

    // `stacking_cmp` yields draw order (index 0 bottom, last top). The hit-test
    // scans it in reverse so the visually top-most footprint is returned first.
    pairs.sort_by(|a, b| stacking_cmp(&a.0, &b.0));
    for (_, footprint) in pairs.iter().rev() {
        if footprint.contains(screen_point) {
            return Ok(Some(footprint.target.clone()));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests;
