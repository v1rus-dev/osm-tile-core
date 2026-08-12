use super::*;

fn tile(z: u32, x: u32, y: u32) -> TileId {
    TileId::new(z, x, y).unwrap()
}

fn visible(id: TileId) -> VisibleTile {
    VisibleTile {
        id,
        screen_x_px: 0.0,
        screen_y_px: 0.0,
        size_px: 256.0,
    }
}

#[test]
fn planner_keeps_visible_tiles_at_top_priority() {
    let plan = plan_tile_loads(&[visible(tile(3, 4, 4))], TilePlanOptions::default());

    assert_eq!(
        plan.priority_for(tile(3, 4, 4)),
        Some(TilePlanPriority::Visible)
    );
}

#[test]
fn planner_adds_adaptive_periphery_buffer() {
    let plan = plan_tile_loads(
        &[
            visible(tile(5, 10, 10)),
            visible(tile(5, 11, 10)),
            visible(tile(5, 12, 10)),
            visible(tile(5, 10, 11)),
            visible(tile(5, 11, 11)),
            visible(tile(5, 12, 11)),
            visible(tile(5, 10, 12)),
            visible(tile(5, 11, 12)),
            visible(tile(5, 12, 12)),
            visible(tile(5, 10, 13)),
            visible(tile(5, 11, 13)),
            visible(tile(5, 12, 13)),
            visible(tile(5, 10, 14)),
            visible(tile(5, 11, 14)),
            visible(tile(5, 12, 14)),
            visible(tile(5, 10, 15)),
            visible(tile(5, 11, 15)),
            visible(tile(5, 12, 15)),
        ],
        TilePlanOptions::default(),
    );

    assert_eq!(
        plan.priority_for(tile(5, 5, 10)),
        Some(TilePlanPriority::Periphery)
    );
    assert_eq!(
        plan.priority_for(tile(5, 17, 10)),
        Some(TilePlanPriority::Periphery)
    );
    assert_eq!(
        plan.priority_for(tile(5, 10, 1)),
        Some(TilePlanPriority::Periphery)
    );
    assert_eq!(
        plan.priority_for(tile(5, 10, 24)),
        Some(TilePlanPriority::Periphery)
    );
    assert_eq!(plan.priority_for(tile(5, 4, 10)), None);
    assert_eq!(plan.priority_for(tile(5, 10, 0)), None);
}

#[test]
fn planner_adds_look_ahead_from_velocity() {
    let plan = plan_tile_loads(
        &[visible(tile(4, 8, 8))],
        TilePlanOptions {
            moving: true,
            velocity_tiles_per_sec: (2.0, 0.0),
            ..TilePlanOptions::default()
        },
    );

    assert_eq!(
        plan.priority_for(tile(4, 9, 8)),
        Some(TilePlanPriority::LookAhead)
    );
}

#[test]
fn planner_adds_parent_fallbacks_and_idle_children() {
    let plan = plan_tile_loads(&[visible(tile(4, 8, 8))], TilePlanOptions::default());

    assert_eq!(
        plan.priority_for(tile(3, 4, 4)),
        Some(TilePlanPriority::Fallback)
    );
    assert_eq!(
        plan.priority_for(tile(2, 2, 2)),
        Some(TilePlanPriority::Fallback)
    );
    assert_eq!(
        plan.priority_for(tile(1, 1, 1)),
        Some(TilePlanPriority::Fallback)
    );
    assert_eq!(
        plan.priority_for(tile(0, 0, 0)),
        Some(TilePlanPriority::Fallback)
    );
    assert_eq!(
        plan.priority_for(tile(5, 16, 16)),
        Some(TilePlanPriority::Child)
    );
}

#[test]
fn planner_keeps_parent_fallbacks_higher_than_prefetch_tiles() {
    let plan = plan_tile_loads(
        &[visible(tile(4, 8, 8))],
        TilePlanOptions {
            moving: true,
            zoom_fraction: 0.9,
            ..TilePlanOptions::default()
        },
    );

    assert!(
        plan.priority_for(tile(3, 4, 4)).unwrap() < plan.priority_for(tile(5, 16, 16)).unwrap()
    );
    assert!(
        plan.priority_for(tile(3, 4, 4)).unwrap() < plan.priority_for(tile(4, 7, 8)).unwrap()
    );
}

#[test]
fn planner_skips_children_while_moving() {
    let plan = plan_tile_loads(
        &[visible(tile(4, 8, 8))],
        TilePlanOptions {
            moving: true,
            ..TilePlanOptions::default()
        },
    );

    assert_eq!(plan.priority_for(tile(5, 16, 16)), None);
}

#[test]
fn planner_prefetches_next_zoom_children_near_zoom_transition() {
    let plan = plan_tile_loads(
        &[visible(tile(4, 8, 8))],
        TilePlanOptions {
            moving: true,
            zoom_fraction: 0.8,
            ..TilePlanOptions::default()
        },
    );

    assert_eq!(
        plan.priority_for(tile(5, 16, 16)),
        Some(TilePlanPriority::LookAhead)
    );
}

#[test]
fn planner_truncates_to_cap_dropping_lowest_priority_first() {
    let visible_tile = tile(4, 8, 8);
    let untruncated = plan_tile_loads(&[visible(visible_tile)], TilePlanOptions::default());
    let cap = 10;
    // The cap must actually bite for the test to mean anything.
    assert!(untruncated.tiles().len() > cap);

    let plan = plan_tile_loads(
        &[visible(visible_tile)],
        TilePlanOptions {
            max_plan_tiles: Some(cap),
            ..TilePlanOptions::default()
        },
    );

    assert_eq!(plan.tiles().len(), cap);
    // Visible + all parent fallbacks are the highest priority, so they must
    // survive truncation.
    assert_eq!(
        plan.priority_for(visible_tile),
        Some(TilePlanPriority::Visible)
    );
    for parent in [tile(3, 4, 4), tile(2, 2, 2), tile(1, 1, 1), tile(0, 0, 0)] {
        assert_eq!(plan.priority_for(parent), Some(TilePlanPriority::Fallback));
    }
    // The dropped tiles are the lowest priority: children (present untruncated)
    // are gone, and no Child-priority tile survives.
    assert_eq!(
        untruncated.priority_for(tile(5, 16, 16)),
        Some(TilePlanPriority::Child)
    );
    assert_eq!(plan.priority_for(tile(5, 16, 16)), None);
    assert!(
        plan.tiles()
            .iter()
            .all(|planned| planned.priority != TilePlanPriority::Child)
    );
}

#[test]
fn planner_never_truncates_visible_or_fallback_below_cap() {
    // A cap deliberately smaller than the must-have (Visible + Fallback)
    // count must NOT drop any must-have tile — the floor keeps them all.
    let visible_tiles = [
        visible(tile(4, 8, 8)),
        visible(tile(4, 9, 8)),
        visible(tile(4, 8, 9)),
        visible(tile(4, 9, 9)),
    ];
    let uncapped = plan_tile_loads(&visible_tiles, TilePlanOptions::default());
    let must_have: Vec<PlannedTile> = uncapped
        .tiles()
        .iter()
        .copied()
        .filter(|planned| {
            matches!(
                planned.priority,
                TilePlanPriority::Visible | TilePlanPriority::Fallback
            )
        })
        .collect();
    // The cap must be strictly below the must-have count for the test to bite.
    let cap = must_have.len() - 1;
    assert!(cap >= 1, "expected at least two must-have tiles");

    let plan = plan_tile_loads(
        &visible_tiles,
        TilePlanOptions {
            max_plan_tiles: Some(cap),
            ..TilePlanOptions::default()
        },
    );

    // Every Visible + Fallback tile survives despite the cap being smaller.
    for planned in &must_have {
        assert_eq!(plan.priority_for(planned.id), Some(planned.priority));
    }
    // The plan is floored at exactly the must-have count: no prefetch tier
    // (Periphery/LookAhead/Child) leaked past the cap.
    assert_eq!(plan.tiles().len(), must_have.len());
    assert!(plan.tiles().iter().all(|planned| matches!(
        planned.priority,
        TilePlanPriority::Visible | TilePlanPriority::Fallback
    )));
}

#[test]
fn planner_caps_prefetch_at_source_max_zoom() {
    let cap = 5;
    let visible_tile = tile(cap, 16, 16);

    // Idle path: children would be z=cap+1 and must be dropped.
    let idle = plan_tile_loads(
        &[visible(visible_tile)],
        TilePlanOptions {
            source_max_zoom: cap,
            ..TilePlanOptions::default()
        },
    );
    // The visible tile at the cap is still planned (visible/direct tiles are
    // never capped).
    assert_eq!(
        idle.priority_for(visible_tile),
        Some(TilePlanPriority::Visible)
    );
    // No planned tile exceeds the source's max zoom.
    assert!(idle.tiles().iter().all(|planned| planned.id.z <= cap));
    // The child one zoom past the cap is absent, while periphery at the
    // visible zoom (<= cap) still populates the plan.
    assert_eq!(idle.priority_for(tile(cap + 1, 32, 32)), None);
    assert!(
        idle.tiles()
            .iter()
            .any(|planned| planned.priority == TilePlanPriority::Periphery)
    );

    // Moving zoom-transition path: the look-ahead children (z=cap+1) are also
    // capped.
    let moving = plan_tile_loads(
        &[visible(visible_tile)],
        TilePlanOptions {
            moving: true,
            zoom_fraction: 0.9,
            source_max_zoom: cap,
            ..TilePlanOptions::default()
        },
    );
    assert!(moving.tiles().iter().all(|planned| planned.id.z <= cap));
    assert_eq!(moving.priority_for(tile(cap + 1, 32, 32)), None);
}

#[test]
fn planner_wraps_x_and_clamps_y_at_edges() {
    let plan = plan_tile_loads(
        &[visible(tile(2, 3, 1)), visible(tile(2, 0, 1))],
        TilePlanOptions::default(),
    );

    assert!(plan.contains(tile(2, 3, 1)));
    assert!(plan.contains(tile(2, 0, 1)));
    assert!(plan.contains(tile(2, 2, 1)));
    assert!(plan.contains(tile(2, 1, 1)));
    assert!(plan.tiles().iter().all(|planned| planned.id.y < 4));
}

#[test]
fn planner_stays_inside_zoom_range() {
    let plan = plan_tile_loads(
        &[visible(tile(TileId::MAX_ZOOM, 0, 0))],
        TilePlanOptions::default(),
    );

    assert!(
        plan.tiles()
            .iter()
            .all(|planned| planned.id.z <= TileId::MAX_ZOOM)
    );
}
