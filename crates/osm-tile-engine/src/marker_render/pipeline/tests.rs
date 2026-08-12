use std::collections::BTreeSet;

use super::*;
use osm_core::GeoPoint;
use osm_renderer::{
    ClusterSizeBucket, HitCandidate, HitTarget, IconId, LayerId, MapCamera, MarkerFilter,
    MarkerIcon, MarkerOptions, RenderViewport, hit_test, project_geo_to_screen,
};

/// Test shim: run the full rebuild and take just the ordered instance list, so
/// the existing instance-focused assertions stay unchanged after
/// `build_marker_instances` grew a `MarkerBuildOutput` return. Uses the default
/// (animations-enabled) config; the instance/order output is identical either way.
fn build_instances_for_test(state: &RenderState, origin: (f64, f64)) -> Vec<MarkerInstance> {
    build_marker_instances(state, origin, &ClusterAnimationConfig::default()).instances
}

fn marker_with(id: u64, icon: MarkerIcon) -> Marker {
    Marker::new(
        id,
        GeoPoint::new(53.9, 27.56).unwrap(),
        MarkerOptions {
            icon,
            ..MarkerOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn instance_layout_is_96_bytes() {
    assert_eq!(std::mem::size_of::<MarkerInstance>(), MARKER_INSTANCE_SIZE);
    assert_eq!(
        std::mem::size_of::<MarkerUniform>() as u64,
        MARKER_UNIFORM_SIZE
    );
}

#[test]
fn shape_discriminants_match_shader() {
    assert_eq!(shape_to_u32(MarkerShape::Circle), 0);
    assert_eq!(shape_to_u32(MarkerShape::Square), 1);
    assert_eq!(shape_to_u32(MarkerShape::Triangle), 2);
    assert_eq!(shape_to_u32(MarkerShape::Pin), 3);
}

#[test]
fn build_emits_one_instance_per_marker_with_z0_positions() {
    let mut state = RenderState::new();
    for id in 1..=5u64 {
        state
            .markers_mut()
            .upsert(marker_with(id, MarkerIcon::default()));
    }
    // Origin (0,0) → `rel_offset_z0` equals the absolute z0 world position.
    let instances = build_instances_for_test(&state, (0.0, 0.0));

    // M markers -> M instances.
    assert_eq!(instances.len(), 5);
    // With origin (0,0) the stored offset IS the z0 world position, so it stays
    // within the zoom-0 world size (256).
    for instance in &instances {
        let [x, y] = instance.rel_offset_z0;
        assert!((0.0..=256.0).contains(&x), "x {x} outside z0 world");
        assert!((0.0..=256.0).contains(&y), "y {y} outside z0 world");
    }
}

#[test]
fn icon_variant_falls_back_to_default_point() {
    let mut state = RenderState::new();
    state
        .markers_mut()
        .upsert(marker_with(1, MarkerIcon::Icon(IconId(42))));
    let instances = build_instances_for_test(&state, (0.0, 0.0));

    assert_eq!(instances.len(), 1);
    let default = DefaultPointStyle::default();
    // The Icon marker rendered the default-point style (never invisible).
    assert_eq!(instances[0].shape, shape_to_u32(default.shape));
    assert_eq!(instances[0].size_px, default.size_px);
    assert_eq!(instances[0].color, rgba_to_f32(default.color));
}

#[test]
fn empty_store_builds_no_instances() {
    let state = RenderState::new();
    assert!(build_instances_for_test(&state, (0.0, 0.0)).is_empty());
}

// --- T-10: markers × layers resolution (first-match-wins, AC-5/27) -------

/// A marker whose `kind` classifies it and whose default-point `size_px`
/// makes it identifiable in the built instance list.
fn styled_marker(id: u64, kind: &str, size_px: f32) -> Marker {
    Marker::new(
        id,
        GeoPoint::new(53.9, 27.56).unwrap(),
        MarkerOptions {
            kind: kind.to_owned(),
            icon: MarkerIcon::Default(DefaultPointStyle {
                size_px,
                ..DefaultPointStyle::default()
            }),
            ..MarkerOptions::default()
        },
    )
    .unwrap()
}

fn add_marker_layer(
    state: &mut RenderState,
    id: &str,
    z_index: i32,
    opacity: f32,
    filter: MarkerFilter,
) {
    let mut layer = MarkerLayer::new(LayerId::new(id).unwrap(), z_index);
    layer.common.opacity = opacity;
    layer.filter = filter;
    state
        .layers_mut()
        .add_or_replace(MapLayer::Marker(layer))
        .unwrap();
}

#[test]
fn marker_matching_two_layers_emits_once_under_first_in_z_order() {
    let mut state = RenderState::new();
    // Both layers' filters match the marker; the lowest-`z_index` layer wins.
    add_marker_layer(&mut state, "low", 0, 0.25, MarkerFilter::All);
    add_marker_layer(&mut state, "high", 10, 0.75, MarkerFilter::All);
    state.markers_mut().upsert(styled_marker(1, "cafe", 16.0));

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    // First-match-wins: exactly one instance (AC-2 single draw), under "low".
    assert_eq!(instances.len(), 1);
    assert_eq!(
        instances[0].alpha, 0.25,
        "claimed by the first-in-z-order layer"
    );
}

#[test]
fn marker_matching_no_visible_layer_is_not_emitted() {
    let mut state = RenderState::new();
    // A visible layer whose filter excludes the marker's kind...
    add_marker_layer(
        &mut state,
        "cafes",
        0,
        1.0,
        MarkerFilter::ByKind(BTreeSet::from(["cafe".to_owned()])),
    );
    // ...plus an all-matching layer that is toggled invisible.
    let mut hidden = MarkerLayer::new(LayerId::new("hidden").unwrap(), 5);
    hidden.common.visible = false;
    state
        .layers_mut()
        .add_or_replace(MapLayer::Marker(hidden))
        .unwrap();
    state.markers_mut().upsert(styled_marker(1, "hotel", 16.0));

    assert!(
        build_instances_for_test(&state, (0.0, 0.0)).is_empty(),
        "a marker accepted by no visible/matching layer is not drawn"
    );
}

#[test]
fn layers_paint_in_z_index_order() {
    let mut state = RenderState::new();
    add_marker_layer(
        &mut state,
        "bottom",
        0,
        1.0,
        MarkerFilter::ByKind(BTreeSet::from(["low".to_owned()])),
    );
    add_marker_layer(
        &mut state,
        "top",
        10,
        1.0,
        MarkerFilter::ByKind(BTreeSet::from(["high".to_owned()])),
    );
    // Each marker matches exactly one layer; size distinguishes them.
    state.markers_mut().upsert(styled_marker(1, "high", 20.0));
    state.markers_mut().upsert(styled_marker(2, "low", 10.0));

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(instances.len(), 2);
    // Draw order = ascending layer z_index: bottom (z 0) first, top (z 10) last
    // so the higher-z layer paints on top (AC-27).
    assert_eq!(instances[0].size_px, 10.0, "lower-z layer paints first");
    assert_eq!(instances[1].size_px, 20.0, "higher-z layer paints on top");
}

#[test]
fn layer_opacity_is_baked_into_instance_alpha() {
    let mut state = RenderState::new();
    add_marker_layer(&mut state, "pins", 0, 0.4, MarkerFilter::All);
    state.markers_mut().upsert(styled_marker(1, "cafe", 16.0));

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(instances.len(), 1);
    assert_eq!(instances[0].alpha, 0.4);
}

#[test]
fn no_marker_layers_falls_back_to_implicit_default() {
    let mut state = RenderState::new();
    state.markers_mut().upsert(styled_marker(1, "cafe", 16.0));
    state.markers_mut().upsert(styled_marker(2, "hotel", 16.0));

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    // Every marker drawn under the implicit default layer, fully opaque.
    assert_eq!(instances.len(), 2);
    assert!(instances.iter().all(|instance| instance.alpha == 1.0));
}

#[test]
fn layer_zoom_range_gates_on_snapped_zoom() {
    let mut state = RenderState::new();
    // Layer only active at snapped zoom 10..=20.
    let mut layer = MarkerLayer::new(LayerId::new("mid").unwrap(), 0);
    layer.min_zoom = 10;
    layer.max_zoom = 20;
    state
        .layers_mut()
        .add_or_replace(MapLayer::Marker(layer))
        .unwrap();
    state.markers_mut().upsert(styled_marker(1, "cafe", 16.0));

    // Camera at zoom 5 → layer out of range → nothing drawn.
    state
        .set_camera(MapCamera::new(0.0, 0.0, 5.0).unwrap())
        .unwrap();
    assert!(
        build_instances_for_test(&state, (0.0, 0.0)).is_empty(),
        "a layer out of its zoom range contributes nothing"
    );

    // Camera at zoom 15 → layer in range → the marker is emitted.
    state
        .set_camera(MapCamera::new(0.0, 0.0, 15.0).unwrap())
        .unwrap();
    assert_eq!(build_instances_for_test(&state, (0.0, 0.0)).len(), 1);
}

// --- T-6: GPU cluster collapse (pure builder, no GPU adapter needed) ------

/// A default marker at `(lat, lon)`, clusterable, not pinned. Distinct
/// positions let a test control whether markers fall within `radius_px`.
fn marker_at(id: u64, lat: f64, lon: f64) -> Marker {
    cluster_marker(id, lat, lon, false, true)
}

/// A marker at `(lat, lon)` with explicit `pinned`/`clusterable` flags.
fn cluster_marker(id: u64, lat: f64, lon: f64, pinned: bool, clusterable: bool) -> Marker {
    Marker::new(
        id,
        GeoPoint::new(lat, lon).unwrap(),
        MarkerOptions {
            pinned,
            clusterable,
            ..MarkerOptions::default()
        },
    )
    .unwrap()
}

/// A `ClusterStyle` whose backing point uses a distinctive `size_px`, so a
/// cluster-representative instance is identifiable in the built list (real
/// markers keep the default 16.0). `size_buckets` is cleared so `cluster_size_px`
/// falls back to this exact `point.size_px` — the default style now ships
/// count-driven tiers (AC-1) that would otherwise override it.
fn cluster_style_sized(size_px: f32) -> ClusterStyle {
    ClusterStyle {
        point: DefaultPointStyle {
            size_px,
            ..DefaultPointStyle::default()
        },
        size_buckets: Vec::new(),
        ..ClusterStyle::default()
    }
}

fn add_cluster_layer(
    state: &mut RenderState,
    id: &str,
    cluster: Option<ClusterOptions>,
    cluster_style: ClusterStyle,
) {
    let mut layer = MarkerLayer::new(LayerId::new(id).unwrap(), 0);
    layer.cluster = cluster;
    layer.cluster_style = cluster_style;
    state
        .layers_mut()
        .add_or_replace(MapLayer::Marker(layer))
        .unwrap();
}

#[test]
fn cluster_size_px_picks_largest_matching_bucket() {
    let style = ClusterStyle {
        point: DefaultPointStyle {
            size_px: 12.0,
            ..DefaultPointStyle::default()
        },
        size_buckets: vec![
            ClusterSizeBucket {
                min_count: 2,
                size_px: 30.0,
            },
            ClusterSizeBucket {
                min_count: 10,
                size_px: 60.0,
            },
        ],
        ..ClusterStyle::default()
    };
    assert_eq!(
        cluster_size_px(&style, 1),
        12.0,
        "below all buckets → point"
    );
    assert_eq!(cluster_size_px(&style, 5), 30.0, "≥2 but <10");
    assert_eq!(cluster_size_px(&style, 10), 60.0, "≥10 wins over ≥2");
    assert_eq!(cluster_size_px(&style, 100), 60.0);
    // Empty buckets → the backing point size (the default style now ships
    // tiers, so build an explicitly bucket-free style for this fallback).
    let empty = ClusterStyle {
        size_buckets: Vec::new(),
        ..ClusterStyle::default()
    };
    assert_eq!(cluster_size_px(&empty, 50), empty.point.size_px);
}

#[test]
fn default_cluster_style_sizes_exceed_regular_marker_and_are_monotonic() {
    // AC-1/AC-3a: with the default ClusterStyle, cluster_size_px(count) is
    // strictly greater than a regular marker (16 px) for all counts, and
    // monotonically non-decreasing across the default bucket thresholds.
    let style = ClusterStyle::default();
    let regular = DefaultPointStyle::default().size_px; // 16.0
    let mut prev = 0.0_f32;
    for count in [1usize, 2, 3, 9, 10, 30, 50, 100, 1000] {
        let size = cluster_size_px(&style, count);
        assert!(
            size > regular,
            "count {count}: cluster size {size} must exceed regular {regular}"
        );
        assert!(size >= prev, "count {count}: size must be non-decreasing");
        prev = size;
    }
}

#[test]
fn cluster_size_bucket_updates_on_membership_change_at_fixed_zoom() {
    // AC-2: at a FIXED zoom, changing the member count across a bucket
    // threshold changes the rep's size bucket. No dynamic-position path.
    let mut state = RenderState::new();
    let style = ClusterStyle {
        size_buckets: vec![
            ClusterSizeBucket {
                min_count: 2,
                size_px: 30.0,
            },
            ClusterSizeBucket {
                min_count: 5,
                size_px: 60.0,
            },
        ],
        ..ClusterStyle::default()
    };
    add_cluster_layer(&mut state, "c", Some(ClusterOptions::default()), style);
    // Fixed zoom for the whole fixture.
    state
        .set_camera(MapCamera::new(0.0, 0.0, 0.0).unwrap())
        .unwrap();

    // 3 tightly-packed markers → one cluster in the min_count=2 tier.
    for id in 1..=3u64 {
        state
            .markers_mut()
            .upsert(marker_at(id, 10.0, 20.0 + (id as f64) * 0.0001));
    }
    let three = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(three.len(), 1);
    assert_eq!(three[0].size_px, 30.0, "count 3 → min_count=2 tier");

    // Add two more (count 5) crossing the min_count=5 threshold → larger tier.
    for id in 4..=5u64 {
        state
            .markers_mut()
            .upsert(marker_at(id, 10.0, 20.0 + (id as f64) * 0.0001));
    }
    let five = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(five.len(), 1);
    assert_eq!(five[0].size_px, 60.0, "count 5 crosses into the min_count=5 tier");

    // Remove one (count 4) → back below the threshold → smaller tier again.
    state.markers_mut().remove(5);
    let four = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(four.len(), 1);
    assert_eq!(
        four[0].size_px, 30.0,
        "dropping a member falls back to the lower tier"
    );
}

#[test]
fn meters_radius_groups_are_zoom_invariant() {
    // AC-5: the same points clustered under a Meters radius at zoom z and z+2
    // yield identical group membership. Exercises the caller/GPU conversion
    // seam (push_clustered_layer → resolve_cluster_radius_px → ClusterParams).
    let style = cluster_style_sized(40.0);
    let opts = ClusterOptions {
        radius: ClusterRadius::Meters(500.0),
        max_zoom: 30,
        ..ClusterOptions::default()
    };

    let build_at = |zoom: f64| -> Vec<MarkerInstance> {
        let mut state = RenderState::new();
        add_cluster_layer(&mut state, "c", Some(opts), style.clone());
        // focal_lat = camera center lat = the markers' latitude.
        state
            .set_camera(MapCamera::new(10.0, 20.0, zoom).unwrap())
            .unwrap();
        // Two tight pairs one degree apart + a far loner ⇒ 2 clusters + 1
        // singleton at both zooms (radius/px and world/px both scale by 2^z).
        state.markers_mut().upsert(marker_at(1, 10.0, 20.0));
        state.markers_mut().upsert(marker_at(2, 10.0, 20.0005));
        state.markers_mut().upsert(marker_at(3, 10.0, 21.0));
        state.markers_mut().upsert(marker_at(4, 10.0, 21.0005));
        state.markers_mut().upsert(marker_at(5, 10.0, 25.0));
        build_instances_for_test(&state, (0.0, 0.0))
    };

    let at_z = build_at(6.0);
    let at_z2 = build_at(8.0);
    // rel_offset_z0 is zoom-independent, so identical membership ⇒ identical
    // instance lists (positions + count-driven sizes).
    assert_eq!(at_z.len(), 3, "2 clusters + 1 singleton");
    assert_eq!(
        at_z, at_z2,
        "Meters grouping is invariant across zoom (AC-5)"
    );
}

#[test]
fn cluster_layer_collapses_group_and_keeps_leftover() {
    let mut state = RenderState::new();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    // Five markers packed together (well within the 60px radius at snapped
    // zoom 0) → one cluster; a sixth far away stays individual.
    for id in 1..=5u64 {
        state
            .markers_mut()
            .upsert(marker_at(id, 10.0, 20.0 + (id as f64) * 0.0001));
    }
    state.markers_mut().upsert(marker_at(6, 10.0, 150.0));

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    // One cluster rep + one leftover individual — the cluster is NOT dropped.
    assert_eq!(instances.len(), 2);
    assert_eq!(
        instances.iter().filter(|i| i.size_px == 40.0).count(),
        1,
        "exactly one cluster-representative instance"
    );
    assert_eq!(
        instances.iter().filter(|i| i.size_px == 16.0).count(),
        1,
        "the far marker stays individual"
    );
}

#[test]
fn cluster_none_layer_renders_every_marker_individually() {
    let mut state = RenderState::new();
    add_cluster_layer(&mut state, "c", None, cluster_style_sized(40.0));
    for id in 1..=5u64 {
        state
            .markers_mut()
            .upsert(marker_at(id, 10.0, 20.0 + (id as f64) * 0.0001));
    }

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    // No clustering → N instances, none using the cluster style size.
    assert_eq!(instances.len(), 5);
    assert!(instances.iter().all(|i| i.size_px == 16.0));
}

#[test]
fn snapped_zoom_above_cluster_max_zoom_disables_clustering() {
    let mut state = RenderState::new();
    // Clustering only up to zoom 5; the layer itself spans 0..=30.
    let opts = ClusterOptions {
        max_zoom: 5,
        ..ClusterOptions::default()
    };
    add_cluster_layer(&mut state, "c", Some(opts), cluster_style_sized(40.0));
    // Two markers close enough to cluster at zoom 10 if clustering were active.
    state.markers_mut().upsert(marker_at(1, 0.0, 20.0));
    state.markers_mut().upsert(marker_at(2, 0.0, 20.0005));

    // Snapped zoom 10 > max_zoom 5 → clustering off → both individual.
    state
        .set_camera(MapCamera::new(0.0, 0.0, 10.0).unwrap())
        .unwrap();
    let above = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(above.len(), 2, "no clustering past opts.max_zoom");
    assert!(above.iter().all(|i| i.size_px == 16.0));

    // Contrast: raise the clustering ceiling → the same pair collapses.
    let opts_hi = ClusterOptions {
        max_zoom: 16,
        ..ClusterOptions::default()
    };
    add_cluster_layer(&mut state, "c", Some(opts_hi), cluster_style_sized(40.0));
    let within = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(within.len(), 1, "clustering active at/below max_zoom");
    assert_eq!(within[0].size_px, 40.0);
}

#[test]
fn pinned_selected_and_opted_out_markers_excluded_from_cluster() {
    let mut state = RenderState::new();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    // Two clusterable markers close together → one cluster.
    state.markers_mut().upsert(marker_at(1, 10.0, 20.0));
    state.markers_mut().upsert(marker_at(2, 10.0, 20.0001));
    // Right on top of them but excluded: pinned, selected, and opt-out.
    state
        .markers_mut()
        .upsert(cluster_marker(3, 10.0, 20.0, true, true)); // pinned
    state
        .markers_mut()
        .upsert(cluster_marker(4, 10.0, 20.0, false, true)); // selected below
    state
        .markers_mut()
        .upsert(cluster_marker(5, 10.0, 20.0, false, false)); // !clusterable
    state.markers_mut().select(4);

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    // 1 cluster (ids 1,2) + 3 excluded individuals = 4 instances.
    assert_eq!(instances.len(), 4);
    assert_eq!(
        instances.iter().filter(|i| i.size_px == 40.0).count(),
        1,
        "only the two clusterable markers collapse"
    );
    assert_eq!(
        instances.iter().filter(|i| i.size_px == 16.0).count(),
        3,
        "pinned + selected + !clusterable each rendered individually"
    );
}

#[test]
fn cluster_size_bucket_selected_by_member_count() {
    let mut state = RenderState::new();
    let style = ClusterStyle {
        size_buckets: vec![
            ClusterSizeBucket {
                min_count: 2,
                size_px: 30.0,
            },
            ClusterSizeBucket {
                min_count: 5,
                size_px: 60.0,
            },
        ],
        ..ClusterStyle::default()
    };
    add_cluster_layer(&mut state, "c", Some(ClusterOptions::default()), style);
    // Group A: 3 markers near lon -100 → bucket (min_count 2) → 30px.
    for id in 1..=3u64 {
        state
            .markers_mut()
            .upsert(marker_at(id, 10.0, -100.0 + (id as f64) * 0.0001));
    }
    // Group B: 5 markers near lon 100 (far from A) → bucket (min_count 5) → 60px.
    for id in 4..=8u64 {
        state
            .markers_mut()
            .upsert(marker_at(id, 10.0, 100.0 + (id as f64) * 0.0001));
    }

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(instances.len(), 2, "two separate clusters");
    assert!(
        instances.iter().any(|i| i.size_px == 30.0),
        "count-3 cluster uses the min_count=2 bucket"
    );
    assert!(
        instances.iter().any(|i| i.size_px == 60.0),
        "count-5 cluster uses the min_count=5 bucket"
    );
}

#[test]
fn cluster_rep_is_unconditionally_shader_visible() {
    let mut state = RenderState::new();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    // Members carry a RESTRICTED zoom range; the cluster rep must still span
    // the full range (the CPU already gated whether it exists).
    for id in 1..=2u64 {
        let marker = Marker::new(
            id,
            GeoPoint::new(10.0, 20.0 + (id as f64) * 0.0001).unwrap(),
            MarkerOptions {
                min_zoom: 10,
                max_zoom: 15,
                ..MarkerOptions::default()
            },
        )
        .unwrap();
        state.markers_mut().upsert(marker);
    }

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(instances.len(), 1);
    assert_eq!(instances[0].min_zoom, 0.0);
    assert_eq!(instances[0].max_zoom, TileId::MAX_ZOOM as f32);
}

#[test]
fn cluster_orders_by_centroid_latitude_not_world_y() {
    let mut state = RenderState::new();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    // A lone northern real marker (lat 80) and a southern cluster (lat 20).
    // Descending-latitude stacking → the northern marker draws FIRST (bottom),
    // the southern cluster draws LAST (on top). In Web Mercator a higher
    // latitude maps to a SMALLER world-Y, so a bug that fed world-Y into the
    // stacking `lat` would reverse this order.
    state.markers_mut().upsert(marker_at(1, 80.0, 20.0));
    state.markers_mut().upsert(marker_at(2, 20.0, 150.0));
    state.markers_mut().upsert(marker_at(3, 20.0, 150.0001));

    let instances = build_instances_for_test(&state, (0.0, 0.0));
    assert_eq!(instances.len(), 2);
    assert_eq!(
        instances[0].size_px, 16.0,
        "northern real marker (higher lat) drawn first"
    );
    assert_eq!(
        instances[1].size_px, 40.0,
        "southern cluster (lower lat) drawn on top — lat-ordered, not world-Y"
    );
}

// AC-2: a SINGLE instanced draw regardless of marker count, exercised on a
// real (headless) device when one is available; skipped gracefully otherwise.
#[test]
fn single_instanced_draw_call_regardless_of_count() {
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let Some(gpu) =
        runtime.block_on(super::super::create_headless_device(wgpu::Features::empty()))
    else {
        log::info!("single_instanced_draw_call: no GPU adapter, skipping");
        return;
    };
    let (device, queue) = (gpu.device, gpu.queue);

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut pipeline = MarkerPipeline::new(&device, format);

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("osm-marker-ac2-target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let uniform = MarkerUniform {
        // Origin == camera center (rebased) and instance offset 0 → the marker
        // lands on the focal point; this test only asserts the draw-call count.
        origin_minus_center: [0.0, 0.0],
        focal_px: [32.0, 32.0],
        viewport_px: [64.0, 64.0],
        focal_ndc: [0.0, 0.0],
        rot: [1.0, 0.0, 0.0, 1.0],
        scale: 1.0,
        zoom: 0.0,
        _pad: [0.0, 0.0],
    };
    pipeline.write_uniform(&queue, &uniform);

    let sample = MarkerInstance {
        rel_offset_z0: [0.0, 0.0],
        size_px: 16.0,
        screen_rotation: 0.0,
        color: [0.2, 0.5, 1.0, 1.0],
        stroke_color: [1.0, 1.0, 1.0, 1.0],
        anchor_norm: [0.5, 0.5],
        pixel_offset: [0.0, 0.0],
        stroke_width_px: 2.0,
        alpha: 1.0,
        min_zoom: 0.0,
        max_zoom: 30.0,
        shape: 0,
        _pad: [0, 0, 0],
    };

    for count in [1usize, 5, 1000] {
        pipeline.upload_instances(&device, &queue, &vec![sample; count]);
        assert_eq!(pipeline.instance_count(), count as u32);
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Clear once so LoadOp::Load in the marker pass reads defined content.
        {
            let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("osm-marker-ac2-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let draws = pipeline.encode(&mut encoder, &view);
        assert_eq!(draws, 1, "one instanced draw for {count} markers");
        queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}

// --- Phase C foundation: slot-map + grouping snapshot (T-1 / T-2) -------

// PC-4: the tween's targeted 8-byte position write stores `world_z0 - R` as
// f32 — byte-identical to what a full rebuild's `instance_from_z0` puts in the
// position field. CPU-level, no GPU readback.
#[test]
fn targeted_slot_write_is_byte_identical_to_full_rebuild() {
    let origin = (5.0, 3.0);
    let mut state = RenderState::new();
    state
        .set_camera(MapCamera::new(40.0, 10.0, 4.0).unwrap())
        .unwrap();
    // Same marker built twice: one goes into the store, one is kept for the
    // independent projection (Marker need not be Clone).
    let probe = marker_at(1, 41.0, 11.0);
    state.markers_mut().upsert(marker_at(1, 41.0, 11.0));

    let full = build_instances_for_test(&state, origin);
    assert_eq!(full.len(), 1);

    // The bytes a targeted position write would emit == the seed instance's
    // position field (`instance_from_z0` is what both the rebuild and the tween
    // seed go through).
    let world_z0 = MapProjection::WebMercator
        .project_to_world_pixels(probe.point(), 0)
        .unwrap();
    let seeded = instance_from_z0(&probe, world_z0, 1.0, origin);
    assert_eq!(
        seeded.rel_offset_z0, full[0].rel_offset_z0,
        "targeted position write must be byte-identical to the full rebuild"
    );
}

// PC-3 foundation: the grouping snapshot is built ONLY when animations are
// enabled, and captures ONLY multi-member (`count >= 2`) groups — the far
// singleton is never snapshotted.
#[test]
fn grouping_snapshot_only_when_enabled_and_multimember() {
    let mut state = RenderState::new();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    state
        .set_camera(MapCamera::new(10.0, 20.0, 4.0).unwrap())
        .unwrap();
    // 3 tight markers → one cluster rep; 1 far marker → an un-snapshotted singleton.
    for id in 1..=3u64 {
        state
            .markers_mut()
            .upsert(marker_at(id, 10.0, 20.0 + id as f64 * 0.0001));
    }
    state.markers_mut().upsert(marker_at(9, 10.0, 40.0));

    // Disabled → no snapshot at all (zero added allocation).
    let disabled = ClusterAnimationConfig {
        enabled: false,
        ..ClusterAnimationConfig::default()
    };
    let out_off = build_marker_instances(&state, (0.0, 0.0), &disabled);
    assert!(
        out_off.groupings.is_none(),
        "disabled config must build no grouping snapshot"
    );

    // Enabled → snapshot captures only the multi-member group.
    let out_on = build_marker_instances(&state, (0.0, 0.0), &ClusterAnimationConfig::default());
    let groupings = out_on
        .groupings
        .expect("enabled config must build a grouping snapshot");
    assert_eq!(groupings.len(), 1, "one clustered layer with a multi-member group");
    assert_eq!(
        groupings[0].groups.len(),
        1,
        "only the 3-member cluster is snapshotted; the far singleton is not"
    );
    let g = &groupings[0].groups[0];
    assert_eq!(g.member_ids.len(), 3);
    let mut ids = g.member_ids.clone();
    ids.sort_unstable();
    assert_eq!(ids, vec![1, 2, 3]);
}

// PC-3 (arch M-3): the rep's position comes from the SHARED `cluster_centroid`
// helper, so `push_clustered_layer` and the (future) diff can never diverge.
#[test]
fn push_clustered_layer_uses_shared_centroid() {
    let origin = (0.0, 0.0);
    let mut state = RenderState::new();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    state
        .set_camera(MapCamera::new(10.0, 20.0, 4.0).unwrap())
        .unwrap();
    let m1 = marker_at(1, 10.0, 20.0);
    let m2 = marker_at(2, 10.0, 20.0005);
    state.markers_mut().upsert(marker_at(1, 10.0, 20.0));
    state.markers_mut().upsert(marker_at(2, 10.0, 20.0005));

    let out = build_marker_instances(&state, origin, &ClusterAnimationConfig::default());
    assert_eq!(out.instances.len(), 1, "two tight markers form one rep");
    let rep_off = out.instances[0].rel_offset_z0;

    let w1 = MapProjection::WebMercator
        .project_to_world_pixels(m1.point(), 0)
        .unwrap();
    let w2 = MapProjection::WebMercator
        .project_to_world_pixels(m2.point(), 0)
        .unwrap();
    let (centroid, _lat) = cluster_centroid([(w1, 10.0), (w2, 10.0)]);
    let expected = [
        (centroid.0 - origin.0) as f32,
        (centroid.1 - origin.1) as f32,
    ];
    assert_eq!(
        rep_off, expected,
        "rep centroid must come from the shared cluster_centroid helper"
    );
}

// --- I2: hit-test model snapshot capture ---------------------------------

#[test]
fn hit_model_individual_markers_match_emitted_instances() {
    // No clustering layer → the implicit default layer emits every marker
    // individually; the hit model must hold exactly those markers, no clusters,
    // with ids matching the emitted instances' slot owners.
    let mut state = RenderState::new();
    for id in 1..=4u64 {
        state.markers_mut().upsert(marker_at(id, 10.0, 20.0 + id as f64));
    }
    let out = build_marker_instances(&state, (0.0, 0.0), &ClusterAnimationConfig::default());

    assert_eq!(out.hit_model.marker_count(), out.instances.len());
    assert!(out.hit_model.clusters().is_empty());

    let cands = out.hit_model.candidates();
    let mut hit_ids: Vec<MarkerId> = cands
        .iter()
        .filter_map(|c| match c {
            HitCandidate::Marker { marker, .. } => Some(marker.id),
            HitCandidate::Cluster { .. } => None,
        })
        .collect();
    hit_ids.sort_unstable();
    let mut slot_ids: Vec<MarkerId> = out
        .slots
        .iter()
        .map(|s| match s {
            SlotOwner::Marker(id) | SlotOwner::Rep(id) => *id,
        })
        .collect();
    slot_ids.sort_unstable();
    assert_eq!(hit_ids, slot_ids, "hit-model marker ids == emitted instances");
}

#[test]
fn hit_model_cluster_matches_group_members_and_size() {
    // Two tight markers → one cluster; a far marker stays individual. The cluster
    // candidate must carry that group's members and the count-driven size.
    let mut state = RenderState::new();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    state
        .set_camera(MapCamera::new(10.0, 25.0, 4.0).unwrap())
        .unwrap();
    state.markers_mut().upsert(marker_at(1, 10.0, 20.0));
    state.markers_mut().upsert(marker_at(2, 10.0, 20.0002));
    state.markers_mut().upsert(marker_at(3, 10.0, 30.0));

    let out = build_marker_instances(&state, (0.0, 0.0), &ClusterAnimationConfig::default());
    let clusters = out.hit_model.clusters();
    assert_eq!(clusters.len(), 1, "one count>=2 group");
    let mut members = clusters[0].member_ids().to_vec();
    members.sort_unstable();
    assert_eq!(members, vec![1, 2]);
    assert_eq!(
        clusters[0].size_px(),
        cluster_size_px(&cluster_style_sized(40.0), 2) as f64,
        "cluster size matches cluster_size_px"
    );
    assert_eq!(out.hit_model.marker_count(), 1, "the far marker is individual");
}

#[test]
fn hit_model_candidates_resolve_marker_and_cluster_hits() {
    // Feed the captured candidates into the pure hit_test at real projected screen
    // points: the individual marker's own point resolves to it, and the cluster
    // centroid (mean of member screen points — world->screen is affine) resolves
    // to the cluster with its members.
    let camera = MapCamera::new(10.0, 25.0, 4.0).unwrap();
    let viewport = RenderViewport::new(600, 400, 1.0).unwrap();
    let mut state = RenderState::new();
    state.set_camera(camera).unwrap();
    add_cluster_layer(
        &mut state,
        "c",
        Some(ClusterOptions::default()),
        cluster_style_sized(40.0),
    );
    state.markers_mut().upsert(marker_at(1, 10.0, 20.0));
    state.markers_mut().upsert(marker_at(2, 10.0, 20.0002));
    state.markers_mut().upsert(marker_at(3, 10.0, 30.0));

    let out = build_marker_instances(&state, (0.0, 0.0), &ClusterAnimationConfig::default());
    let cands = out.hit_model.candidates();

    // Individual marker 3 at its own projected point.
    let m3 = project_geo_to_screen(camera, viewport, GeoPoint::new(10.0, 30.0).unwrap()).unwrap();
    assert_eq!(
        hit_test(&cands, camera, viewport, m3).unwrap(),
        Some(HitTarget::Marker(3))
    );

    // Cluster centroid = mean of the two members' screen points.
    let s1 = project_geo_to_screen(camera, viewport, GeoPoint::new(10.0, 20.0).unwrap()).unwrap();
    let s2 =
        project_geo_to_screen(camera, viewport, GeoPoint::new(10.0, 20.0002).unwrap()).unwrap();
    let centroid = ((s1.0 + s2.0) / 2.0, (s1.1 + s2.1) / 2.0);
    match hit_test(&cands, camera, viewport, centroid).unwrap() {
        Some(HitTarget::Cluster { mut members }) => {
            members.sort_unstable();
            assert_eq!(members, vec![1, 2]);
        }
        other => panic!("expected a cluster hit, got {other:?}"),
    }
}
