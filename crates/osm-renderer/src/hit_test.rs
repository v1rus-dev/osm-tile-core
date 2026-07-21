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
}
