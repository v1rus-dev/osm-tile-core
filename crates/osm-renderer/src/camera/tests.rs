use super::*;

#[test]
fn visible_tiles_selects_tiles_around_camera() {
    let camera = MapCamera::new(0.0, 0.0, 1.0).unwrap();
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let tiles = visible_tiles(camera, viewport)
        .unwrap()
        .into_iter()
        .map(|tile| tile.id)
        .collect::<Vec<_>>();

    assert_eq!(tiles.len(), 4);
    assert!(tiles.contains(&TileId::new(1, 0, 0).unwrap()));
    assert!(tiles.contains(&TileId::new(1, 1, 0).unwrap()));
    assert!(tiles.contains(&TileId::new(1, 0, 1).unwrap()));
    assert!(tiles.contains(&TileId::new(1, 1, 1).unwrap()));
}

#[test]
fn visible_tiles_bearing_zero_matches_axis_aligned() {
    // Bearing 0 must reduce exactly to the historical axis-aligned selection.
    let camera = MapCamera::new(0.0, 0.0, 1.0).unwrap();
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let ids = visible_tiles(camera, viewport)
        .unwrap()
        .into_iter()
        .map(|tile| tile.id)
        .collect::<std::collections::HashSet<_>>();

    let expected = [
        TileId::new(1, 0, 0).unwrap(),
        TileId::new(1, 1, 0).unwrap(),
        TileId::new(1, 0, 1).unwrap(),
        TileId::new(1, 1, 1).unwrap(),
    ]
    .into_iter()
    .collect::<std::collections::HashSet<_>>();
    assert_eq!(ids, expected);
}

#[test]
fn visible_tiles_rotated_is_strict_superset_of_north_up() {
    // Camera centered on the tile (4,4) center at z3 (lon 22.5 puts center_x
    // exactly on a tile boundary midpoint). A 45° bearing rotates the square
    // viewport's footprint so its AABB grows on every axis, pulling in the
    // corner tiles — a strict superset of the north-up selection.
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let north_up = MapCamera::new(-21.943_046, 22.5, 3.0).unwrap();
    let rotated = MapCamera {
        bearing: 45.0,
        ..north_up
    };

    let north_ids = visible_tiles(north_up, viewport)
        .unwrap()
        .into_iter()
        .map(|tile| tile.id)
        .collect::<std::collections::HashSet<_>>();
    let rotated_ids = visible_tiles(rotated, viewport)
        .unwrap()
        .into_iter()
        .map(|tile| tile.id)
        .collect::<std::collections::HashSet<_>>();

    assert!(
        north_ids.is_subset(&rotated_ids),
        "north-up tiles must remain selected when rotated"
    );
    assert!(
        rotated_ids.len() > north_ids.len(),
        "rotation must pull in extra corner tiles (north={}, rotated={})",
        north_ids.len(),
        rotated_ids.len()
    );
}

#[test]
fn rotate_pins_sign_convention() {
    // Direction pin: the coverage `rotate` helper is counter-clockwise in a
    // y-up frame, so +90° sends +x to +y and −90° sends +x to −y. This
    // guards against a silent sign flip that the symmetric-AABB coverage
    // tests cannot detect.
    let (x_pos, y_pos) = rotate(1.0, 0.0, std::f64::consts::FRAC_PI_2);
    assert!((x_pos - 0.0).abs() < 1e-9, "x_pos = {x_pos}");
    assert!((y_pos - 1.0).abs() < 1e-9, "y_pos = {y_pos}");

    let (x_neg, y_neg) = rotate(1.0, 0.0, -std::f64::consts::FRAC_PI_2);
    assert!((x_neg - 0.0).abs() < 1e-9, "x_neg = {x_neg}");
    assert!((y_neg - (-1.0)).abs() < 1e-9, "y_neg = {y_neg}");
}

#[test]
fn visible_tiles_wraps_x_at_antimeridian() {
    let camera = MapCamera::new(0.0, 179.9, 2.0).unwrap();
    let viewport = RenderViewport::new(512, 256, 1.0).unwrap();
    let tiles = visible_tiles(camera, viewport).unwrap();

    assert!(tiles.iter().any(|tile| tile.id.x == 0));
    assert!(tiles.iter().any(|tile| tile.id.x == 3));
}

#[test]
fn fractional_zoom_uses_lower_tile_zoom_and_scaled_viewport() {
    let camera = MapCamera::new(0.0, 0.0, 3.5).unwrap();
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let tiles = visible_tiles(camera, viewport).unwrap();

    assert_eq!(camera.lower_tile_zoom(), 3);
    assert!(tiles.iter().all(|tile| tile.id.z == 3));
    assert!(!tiles.is_empty());
}

#[test]
fn transient_zoom_below_min_uses_min_tile_zoom_with_smaller_scale() {
    let camera = MapCamera::new(0.0, 0.0, -0.25).unwrap();
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let tiles = visible_tiles(camera, viewport).unwrap();

    assert_eq!(camera.lower_tile_zoom(), MIN_ZOOM);
    assert!(tiles.iter().all(|tile| tile.id.z == MIN_ZOOM));
    assert!(tiles.iter().all(|tile| tile.size_px < 256.0));
}

#[test]
fn transient_zoom_above_max_uses_max_tile_zoom_with_larger_scale() {
    let camera = MapCamera::new(0.0, 0.0, MAX_ZOOM as f64 + 0.25).unwrap();
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let tiles = visible_tiles(camera, viewport).unwrap();

    assert_eq!(camera.lower_tile_zoom(), MAX_ZOOM);
    assert!(tiles.iter().all(|tile| tile.id.z == MAX_ZOOM));
    assert!(tiles.iter().all(|tile| tile.size_px > 256.0));
}

#[test]
fn position_tile_projects_any_zoom_level() {
    let camera = MapCamera::new(0.0, 0.0, 3.5).unwrap();
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let tile = position_tile(camera, viewport, TileId::new(2, 2, 2).unwrap()).unwrap();

    assert_eq!(tile.id, TileId::new(2, 2, 2).unwrap());
    assert!(tile.size_px > 256.0);
}

#[test]
fn focal_px_defaults_to_surface_center() {
    let viewport = RenderViewport::new(400, 300, 1.0).unwrap();
    assert_eq!(viewport.focal_px(), (200.0, 150.0));
}

#[test]
fn content_inset_shifts_focal_anchor() {
    // Right inset 160 on a 400-wide surface puts the visible-region center at
    // focal x = (0 + (400 - 160)) / 2 = 120 (vs 200 with no inset). The camera
    // center anchors at the focal point, so a projected tile shifts left by
    // exactly 200 - 120 = 80 px relative to the zero-inset viewport.
    let camera = MapCamera::new(0.0, 0.0, 1.0).unwrap();
    let baseline = RenderViewport::new(400, 400, 1.0).unwrap();
    let inset = baseline.with_content_insets(0.0, 0.0, 160.0, 0.0).unwrap();
    assert_eq!(inset.focal_px().0, 120.0);

    let tile = TileId::new(1, 0, 0).unwrap();
    let base_pos = position_tile(camera, baseline, tile).unwrap();
    let inset_pos = position_tile(camera, inset, tile).unwrap();

    assert!(
        (inset_pos.screen_x_px - (base_pos.screen_x_px - 80.0)).abs() < 1e-3,
        "expected inset anchor shifted left by 80 px: base={}, inset={}",
        base_pos.screen_x_px,
        inset_pos.screen_x_px
    );
    // The vertical inset is zero, so the y anchor is unchanged.
    assert!((inset_pos.screen_y_px - base_pos.screen_y_px).abs() < 1e-3);
}

#[test]
fn content_inset_coverage_still_spans_full_surface() {
    // Even with a large right inset, the selected tiles must cover the WHOLE
    // surface (0..width, 0..height) — rendering fills the panel-covered region
    // too, only the anchor/focal shifts.
    let camera = MapCamera::new(0.0, 0.0, 3.0).unwrap();
    let viewport = RenderViewport::new(400, 400, 1.0)
        .unwrap()
        .with_content_insets(0.0, 0.0, 160.0, 0.0)
        .unwrap();
    let tiles = visible_tiles(camera, viewport).unwrap();
    assert!(!tiles.is_empty());

    let min_x = tiles
        .iter()
        .map(|tile| tile.screen_x_px)
        .fold(f32::INFINITY, f32::min);
    let max_x = tiles
        .iter()
        .map(|tile| tile.screen_x_px + tile.size_px)
        .fold(f32::NEG_INFINITY, f32::max);
    let min_y = tiles
        .iter()
        .map(|tile| tile.screen_y_px)
        .fold(f32::INFINITY, f32::min);
    let max_y = tiles
        .iter()
        .map(|tile| tile.screen_y_px + tile.size_px)
        .fold(f32::NEG_INFINITY, f32::max);

    assert!(
        min_x <= 0.0 && max_x >= 400.0,
        "x coverage {min_x}..{max_x}"
    );
    assert!(
        min_y <= 0.0 && max_y >= 400.0,
        "y coverage {min_y}..{max_y}"
    );
}

#[test]
fn rejects_degenerate_content_insets() {
    let viewport = RenderViewport::new(400, 400, 1.0).unwrap();
    // left + right must stay below the width.
    assert!(matches!(
        viewport.with_content_insets(200.0, 0.0, 200.0, 0.0),
        Err(RenderError::InvalidContentInsets { .. })
    ));
    // Negative insets are rejected.
    assert!(matches!(
        viewport.with_content_insets(0.0, 0.0, -1.0, 0.0),
        Err(RenderError::InvalidContentInsets { .. })
    ));
}

#[test]
fn project_geo_to_screen_bearing_zero_matches_unrotated_projection() {
    // Bearing 0 must reduce exactly to the same `(world − center)·scale + focal`
    // projection the tile path uses (fast path, no trig).
    let camera = MapCamera::new(0.0, 0.0, 2.0).unwrap();
    let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
    let point = GeoPoint::new(0.0, 45.0).unwrap();

    let zoom = camera.lower_tile_zoom();
    let scale = 2_f64.powf(camera.zoom - zoom as f64);
    let (center_x, center_y) = MapProjection::WebMercator
        .project_to_world_pixels(GeoPoint::new(0.0, 0.0).unwrap(), zoom)
        .unwrap();
    let (world_x, world_y) = MapProjection::WebMercator
        .project_to_world_pixels(point, zoom)
        .unwrap();
    let (focal_x, focal_y) = viewport.focal_px();
    let expected = (
        (world_x - center_x) * scale + focal_x,
        (world_y - center_y) * scale + focal_y,
    );

    let got = project_geo_to_screen(camera, viewport, point).unwrap();
    assert!(
        (got.0 - expected.0).abs() < 1e-9,
        "x {} vs {}",
        got.0,
        expected.0
    );
    assert!(
        (got.1 - expected.1).abs() < 1e-9,
        "y {} vs {}",
        got.1,
        expected.1
    );
}

#[test]
fn ac3_bearing_ninety_inset_camera_maps_geo_to_predicted_pixel() {
    // AC-3 (hardcoded sign anchor). bearing 90° (sin=1, cos=0) sends the +x
    // world offset onto −screen-y (UP / north) via the forward rotation (V)
    // `y' = −x·sin + y·cos`; a bug flipping the rotation sign back to the
    // coverage (inverse) direction would land at 298, not 42, so this pins the
    // convention against a mirrored-formula regression. lat 0 keeps the
    // mercator-y at the world center (dy = 0) so the pixel is exact integers.
    //
    // viewport 400×300, insets left 80 / top 40 ⇒ focal = ((80+400)/2,
    // (40+300)/2) = (240, 170). At z2 (scale 1) center (0,0) → world (512,512),
    // point (0, 45) → world (640, 512) ⇒ dx = 128, dy = 0. Rotated by 90° via
    // (V): (rx, ry) = (dx·cos + dy·sin, −dx·sin + dy·cos) = (0, −128) ⇒
    // screen = (240, 170 − 128) = (240, 42).
    let camera = MapCamera {
        bearing: 90.0,
        ..MapCamera::new(0.0, 0.0, 2.0).unwrap()
    };
    let viewport = RenderViewport::new(400, 300, 1.0)
        .unwrap()
        .with_content_insets(80.0, 40.0, 0.0, 0.0)
        .unwrap();
    let point = GeoPoint::new(0.0, 45.0).unwrap();

    let (sx, sy) = project_geo_to_screen(camera, viewport, point).unwrap();
    assert!((sx - 240.0).abs() <= 1.0, "screen x = {sx}, expected 240");
    assert!((sy - 42.0).abs() <= 1.0, "screen y = {sy}, expected 42");
}

#[test]
fn ac3_rotated_inset_camera_maps_geo_to_predicted_pixel() {
    // AC-3 (load-bearing). A known lat/lon maps to the camera-predicted screen
    // pixel within ≤1 px under a NON-ZERO bearing AND non-zero content insets.
    // The expected pixel is derived INDEPENDENTLY — the world-pixel primitive
    // (`project_to_world_pixels`, a distinct, separately-tested function) plus
    // hand-applied scale, rotation-about-focal, and focal/inset offset — never
    // by calling `project_geo_to_screen`. A general 30° bearing keeps both dx
    // and dy non-zero so the rotation genuinely mixes the axes; this is the
    // real check of the transform assembly (the single riskiest coupling).
    let camera = MapCamera {
        bearing: 30.0,
        ..MapCamera::new(0.0, 0.0, 2.0).unwrap()
    };
    let viewport = RenderViewport::new(400, 300, 1.0)
        .unwrap()
        .with_content_insets(80.0, 40.0, 0.0, 0.0)
        .unwrap();
    let point = GeoPoint::new(45.0, 45.0).unwrap();

    // --- independent expected-pixel derivation ---
    let zoom = camera.lower_tile_zoom();
    let scale = 2_f64.powf(camera.zoom - zoom as f64);
    let (center_x, center_y) = MapProjection::WebMercator
        .project_to_world_pixels(GeoPoint::new(0.0, 0.0).unwrap(), zoom)
        .unwrap();
    let (world_x, world_y) = MapProjection::WebMercator
        .project_to_world_pixels(point, zoom)
        .unwrap();
    let dx = (world_x - center_x) * scale;
    let dy = (world_y - center_y) * scale;
    let angle = 30.0_f64.to_radians();
    let (sin, cos) = angle.sin_cos();
    // Forward rotation (V) — same direction as the displayed tile content
    // (engine `ViewRotation`), the inverse of `visible_tiles`' coverage sign.
    let rx = dx * cos + dy * sin;
    let ry = -dx * sin + dy * cos;
    let (focal_x, focal_y) = viewport.focal_px();
    let expected = (focal_x + rx, focal_y + ry);

    let (sx, sy) = project_geo_to_screen(camera, viewport, point).unwrap();
    assert!(
        (sx - expected.0).abs() <= 1.0 && (sy - expected.1).abs() <= 1.0,
        "screen ({sx}, {sy}) vs expected ({}, {})",
        expected.0,
        expected.1
    );
}

/// Cameras × viewports × zooms exercised by the inverse-projection tests:
/// {bearing 0, 30, 90} × {zero insets, left 80 / top 40} × {zoom 3, 3.5}.
fn inverse_test_matrix() -> Vec<(MapCamera, RenderViewport)> {
    let base_viewport = RenderViewport::new(400, 300, 1.0).unwrap();
    let inset_viewport = base_viewport
        .with_content_insets(80.0, 40.0, 0.0, 0.0)
        .unwrap();
    let mut cases = Vec::new();
    for bearing in [0.0, 30.0, 90.0] {
        for viewport in [base_viewport, inset_viewport] {
            for zoom in [3.0, 3.5] {
                let camera = MapCamera {
                    bearing,
                    ..MapCamera::new(45.0, 5.0, zoom).unwrap()
                };
                cases.push((camera, viewport));
            }
        }
    }
    cases
}

#[test]
fn screen_to_geo_round_trips_geo_through_projection() {
    // A geo point → screen → geo recovers the original within ~1e-6 deg across
    // the full bearing/inset/zoom matrix.
    let point = GeoPoint::new(48.0, 9.0).unwrap();
    for (camera, viewport) in inverse_test_matrix() {
        let screen = project_geo_to_screen(camera, viewport, point).unwrap();
        let recovered = screen_to_geo(camera, viewport, screen).unwrap();
        assert!(
            (recovered.lat - point.lat).abs() < 1e-6
                && (recovered.lon - point.lon).abs() < 1e-6,
            "recovered ({}, {}) vs ({}, {}) bearing={} zoom={}",
            recovered.lat,
            recovered.lon,
            point.lat,
            point.lon,
            camera.bearing,
            camera.zoom
        );
    }
}

#[test]
fn screen_to_geo_round_trips_screen_point() {
    // A screen point → geo → screen returns within ≤1e-3 px.
    let screen = (250.0, 130.0);
    for (camera, viewport) in inverse_test_matrix() {
        let geo = screen_to_geo(camera, viewport, screen).unwrap();
        let back = project_geo_to_screen(camera, viewport, geo).unwrap();
        assert!(
            (back.0 - screen.0).abs() <= 1e-3 && (back.1 - screen.1).abs() <= 1e-3,
            "screen ({}, {}) vs ({}, {}) bearing={} zoom={}",
            back.0,
            back.1,
            screen.0,
            screen.1,
            camera.bearing,
            camera.zoom
        );
    }
}

#[test]
fn screen_to_geo_focal_pixel_maps_to_camera_center() {
    for (camera, viewport) in inverse_test_matrix() {
        let focal = viewport.focal_px();
        let geo = screen_to_geo(camera, viewport, focal).unwrap();
        assert!(
            (geo.lat - camera.center_lat).abs() < 1e-6
                && (geo.lon - camera.center_lon).abs() < 1e-6,
            "focal geo ({}, {}) vs center ({}, {})",
            geo.lat,
            geo.lon,
            camera.center_lat,
            camera.center_lon
        );
    }
}

#[test]
fn zoomed_about_pins_geo_under_cursor() {
    // The geo point under the cursor before the zoom must project back to the
    // same screen pixel after the zoom, within ≤1e-2 px — for zoom-in and
    // zoom-out, bearing 0 and 45, with and without insets.
    let base_viewport = RenderViewport::new(400, 300, 1.0).unwrap();
    let inset_viewport = base_viewport
        .with_content_insets(80.0, 40.0, 0.0, 0.0)
        .unwrap();
    let screen_point = (280.0, 110.0);

    for bearing in [0.0, 45.0] {
        for viewport in [base_viewport, inset_viewport] {
            for new_zoom in [5.5, 2.0] {
                let camera = MapCamera {
                    bearing,
                    ..MapCamera::new(45.0, 5.0, 4.0).unwrap()
                };
                let pinned = screen_to_geo(camera, viewport, screen_point).unwrap();
                let zoomed = camera.zoomed_about(viewport, screen_point, new_zoom).unwrap();

                assert!(
                    (zoomed.zoom - new_zoom).abs() < 1e-12,
                    "zoom {} vs {}",
                    zoomed.zoom,
                    new_zoom
                );

                let back = project_geo_to_screen(zoomed, viewport, pinned).unwrap();
                assert!(
                    (back.0 - screen_point.0).abs() <= 1e-2
                        && (back.1 - screen_point.1).abs() <= 1e-2,
                    "pin drifted to ({}, {}) from ({}, {}) bearing={bearing} new_zoom={new_zoom}",
                    back.0,
                    back.1,
                    screen_point.0,
                    screen_point.1
                );
            }
        }
    }
}

#[test]
fn lerp_endpoints_and_midpoint_zoom() {
    let from = MapCamera::new(10.0, 20.0, 4.0).unwrap();
    let to = MapCamera {
        bearing: 90.0,
        ..MapCamera::new(30.0, 60.0, 8.0).unwrap()
    };
    let at0 = MapCamera::lerp(from, to, 0.0);
    let at1 = MapCamera::lerp(from, to, 1.0);
    assert!((at0.center_lat - from.center_lat).abs() < 1e-9);
    assert!((at0.center_lon - from.center_lon).abs() < 1e-9);
    assert!((at0.zoom - from.zoom).abs() < 1e-9);
    assert!((at1.center_lat - to.center_lat).abs() < 1e-9);
    assert!((at1.center_lon - to.center_lon).abs() < 1e-9);
    assert!((at1.zoom - to.zoom).abs() < 1e-9);
    assert!((at1.bearing - to.bearing).abs() < 1e-9);
    // Midpoint zoom is the mean.
    let mid = MapCamera::lerp(from, to, 0.5);
    assert!((mid.zoom - 6.0).abs() < 1e-9, "mid zoom {}", mid.zoom);
}

#[test]
fn lerp_bearing_takes_short_way_forward_through_zero() {
    // 350° → 10° must sweep forward through 0° (short, +20°), not backward
    // through 180°. At t=0.5 that is 0° (≡ 360°), NOT 180°.
    let from = MapCamera {
        bearing: 350.0,
        ..MapCamera::new(0.0, 0.0, 3.0).unwrap()
    };
    let to = MapCamera {
        bearing: 10.0,
        ..MapCamera::new(0.0, 0.0, 3.0).unwrap()
    };
    let mid = MapCamera::lerp(from, to, 0.5);
    // 0° or 360° both acceptable representations of the midpoint.
    let d0 = mid.bearing;
    let d360 = (mid.bearing - 360.0).abs();
    assert!(
        d0.min(d360) < 1e-9,
        "bearing midpoint {} should be ~0/360 (short way), not 180",
        mid.bearing
    );
}

#[test]
fn camera_animation_flyto_samples_endpoints() {
    let viewport = RenderViewport::new(400, 300, 1.0).unwrap();
    let from = MapCamera::new(10.0, 20.0, 4.0).unwrap();
    let to = MapCamera::new(30.0, 60.0, 8.0).unwrap();
    let anim = CameraAnimation::FlyTo { from, to };
    let s0 = anim.sample(viewport, 0.0).unwrap();
    let s1 = anim.sample(viewport, 1.0).unwrap();
    assert!((s0.center_lat - from.center_lat).abs() < 1e-9 && (s0.zoom - from.zoom).abs() < 1e-9);
    assert!((s1.center_lat - to.center_lat).abs() < 1e-9 && (s1.zoom - to.zoom).abs() < 1e-9);
}

#[test]
fn camera_animation_zoomabout_pins_anchor_at_every_t() {
    // The geo point under the anchor before the animation must keep projecting to
    // the anchor pixel at every sampled t (drift-free pin), and t=1 reaches to_zoom.
    let viewport = RenderViewport::new(400, 300, 1.0).unwrap();
    let from = MapCamera {
        bearing: 30.0,
        ..MapCamera::new(45.0, 5.0, 4.0).unwrap()
    };
    let anchor_px = (280.0, 110.0);
    let to_zoom = 7.0;
    let anim = CameraAnimation::ZoomAbout {
        from,
        anchor_px,
        to_zoom,
    };
    let pinned = screen_to_geo(from, viewport, anchor_px).unwrap();

    for &t in &[0.0, 0.25, 0.5, 0.75, 1.0] {
        let cam = anim.sample(viewport, t).unwrap();
        let back = project_geo_to_screen(cam, viewport, pinned).unwrap();
        assert!(
            (back.0 - anchor_px.0).abs() <= 1e-2 && (back.1 - anchor_px.1).abs() <= 1e-2,
            "pin drifted at t={t}: ({}, {}) vs ({}, {})",
            back.0,
            back.1,
            anchor_px.0,
            anchor_px.1
        );
    }
    // t=1 reaches to_zoom; t=0 leaves zoom unchanged (equals `from`).
    assert!((anim.sample(viewport, 1.0).unwrap().zoom - to_zoom).abs() < 1e-9);
    let at0 = anim.sample(viewport, 0.0).unwrap();
    assert!((at0.zoom - from.zoom).abs() < 1e-9);
    assert!(
        (at0.center_lat - from.center_lat).abs() < 1e-6
            && (at0.center_lon - from.center_lon).abs() < 1e-6,
        "t=0 should equal `from`"
    );
}

#[test]
fn rejects_invalid_viewport_and_camera() {
    assert!(matches!(
        RenderViewport::new(0, 256, 1.0),
        Err(RenderError::InvalidRenderViewport { .. })
    ));
    assert!(matches!(
        MapCamera::new(0.0, 0.0, TileId::MAX_ZOOM as f64 + 2.0),
        Err(RenderError::InvalidCameraZoom { .. })
    ));
    assert!(matches!(
        MapCamera::new(0.0, 0.0, MIN_ZOOM as f64 - 2.0),
        Err(RenderError::InvalidCameraZoom { .. })
    ));
}
