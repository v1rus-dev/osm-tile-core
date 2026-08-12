use super::*;

fn tile(z: u32, x: u32, y: u32) -> TileId {
    TileId::new(z, x, y).unwrap()
}

fn request(id: TileId, generation: u64, priority: f32) -> TileLoadRequest {
    lane_request(
        id,
        generation,
        priority,
        TileRequestLane::VisibleCurrentZoom,
        TilePlanPriority::Visible,
    )
}

fn lane_request(
    id: TileId,
    generation: u64,
    priority: f32,
    lane: TileRequestLane,
    plan_priority: TilePlanPriority,
) -> TileLoadRequest {
    TileLoadRequest {
        id,
        metadata: TileRequestMetadata { generation },
        lane,
        plan_priority,
        priority,
    }
}

#[test]
fn queue_tile_request_keeps_best_request_per_tile() {
    let id = tile(4, 8, 8);
    let mut queued = BinaryHeap::new();
    let mut queued_best = HashMap::new();

    queue_tile_request(&mut queued, &mut queued_best, request(id, 1, 1_000.0));
    queue_tile_request(&mut queued, &mut queued_best, request(id, 1, 5_000.0));
    queue_tile_request(&mut queued, &mut queued_best, request(id, 2, 3_000.0));

    assert!(same_tile_request(
        *queued_best.get(&id).unwrap(),
        request(id, 1, 5_000.0)
    ));
}

#[test]
fn queue_tile_request_replaces_equal_priority_with_newer_generation() {
    let id = tile(4, 8, 8);
    let mut queued = BinaryHeap::new();
    let mut queued_best = HashMap::new();

    queue_tile_request(&mut queued, &mut queued_best, request(id, 1, 5_000.0));
    queue_tile_request(&mut queued, &mut queued_best, request(id, 2, 5_000.0));

    assert!(same_tile_request(
        *queued_best.get(&id).unwrap(),
        request(id, 2, 5_000.0)
    ));
}

#[test]
fn prune_queued_requests_removes_tiles_outside_current_plan() {
    let retained = tile(4, 8, 8);
    let stale = tile(4, 9, 8);
    let mut queued_best = HashMap::new();
    queued_best.insert(retained, request(retained, 1, 5_000.0));
    queued_best.insert(stale, request(stale, 1, 5_000.0));

    prune_queued_requests(&mut queued_best, &HashSet::from([retained]));

    assert!(queued_best.contains_key(&retained));
    assert!(!queued_best.contains_key(&stale));
}

#[test]
fn rebuild_queued_requests_drops_stale_heap_entries() {
    let retained = tile(4, 8, 8);
    let stale = tile(4, 9, 8);
    let mut queued = BinaryHeap::new();
    let mut queued_best = HashMap::new();

    queue_tile_request(&mut queued, &mut queued_best, request(retained, 1, 5_000.0));
    queue_tile_request(&mut queued, &mut queued_best, request(stale, 1, 4_000.0));
    prune_queued_requests(&mut queued_best, &HashSet::from([retained]));
    rebuild_queued_requests(&mut queued, &queued_best);

    assert_eq!(queued.len(), 1);
    assert_eq!(queued.pop().unwrap().0.id, retained);
}

#[test]
fn scheduler_prefers_visible_current_zoom_over_child_prefetch() {
    let visible = tile(4, 8, 8);
    let child = tile(5, 16, 16);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.retain_plan(4, HashSet::from([visible, child]));

    scheduler.queue(lane_request(
        child,
        1,
        50_000.0,
        TileRequestLane::ChildPrefetch,
        TilePlanPriority::Child,
    ));
    scheduler.queue(lane_request(
        visible,
        1,
        1.0,
        TileRequestLane::VisibleCurrentZoom,
        TilePlanPriority::Visible,
    ));

    assert_eq!(scheduler.pop_next(&HashSet::new()).unwrap().id, visible);
}

#[test]
fn scheduler_prefers_fallback_parent_over_periphery() {
    let fallback = tile(2, 2, 2);
    let periphery = tile(4, 9, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.retain_plan(4, HashSet::from([fallback, periphery]));

    scheduler.queue(lane_request(
        periphery,
        1,
        50_000.0,
        TileRequestLane::PeripheryCurrentZoom,
        TilePlanPriority::Periphery,
    ));
    scheduler.queue(lane_request(
        fallback,
        1,
        1.0,
        TileRequestLane::FallbackParent,
        TilePlanPriority::Fallback,
    ));

    assert_eq!(scheduler.pop_next(&HashSet::new()).unwrap().id, fallback);
}

#[test]
fn scheduler_rebuilds_fragmented_queue_and_reports_empty() {
    let id = tile(4, 8, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.retain_plan(4, HashSet::from([id]));

    for priority in 1..=40 {
        scheduler.queue(lane_request(
            id,
            40,
            priority as f32,
            TileRequestLane::LookAheadCurrentZoom,
            TilePlanPriority::LookAhead,
        ));
    }

    scheduler.rebuild_if_fragmented();

    assert!(!scheduler.is_empty());
    assert_eq!(
        scheduler
            .pop_next(&HashSet::new())
            .unwrap()
            .metadata
            .generation,
        40
    );
    assert!(scheduler.is_empty());
}

#[test]
fn scheduler_retain_plan_prunes_requests_outside_current_plan() {
    let retained = tile(4, 8, 8);
    let stale = tile(4, 9, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.queue(request(retained, 1, 5_000.0));
    scheduler.queue(request(stale, 1, 5_000.0));

    let pruned = scheduler.retain_plan(4, HashSet::from([retained]));

    assert_eq!(pruned, 1);
    assert_eq!(scheduler.pop_next(&HashSet::new()).unwrap().id, retained);
    assert!(scheduler.pop_next(&HashSet::new()).is_none());
}

// A retained tile's queued request must survive generation bumps: during a
// fling the plan generation moves several times per second while the tile
// stays wanted, and dropping the request here was the request treadmill.
#[test]
fn scheduler_keeps_retained_request_across_generation_bumps() {
    let id = tile(4, 8, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.queue(request(id, 1, 5_000.0));
    scheduler.retain_plan(4, HashSet::from([id]));

    let popped = scheduler.pop_next(&HashSet::new()).unwrap();
    assert_eq!(popped.id, id);
    assert_eq!(popped.metadata.generation, 1);
    assert_eq!(scheduler.drain_stats().queued_stale_skipped, 0);
}

#[test]
fn scheduler_queue_accepts_older_generation_for_retained_tile() {
    let id = tile(4, 8, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.retain_plan(4, HashSet::from([id]));

    scheduler.queue(request(id, 3, 5_000.0));

    assert_eq!(
        scheduler
            .pop_next(&HashSet::new())
            .unwrap()
            .metadata
            .generation,
        3
    );
}

#[test]
fn scheduler_keeps_newer_active_tile_request_for_later() {
    let id = tile(4, 8, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.retain_plan(4, HashSet::from([id]));
    scheduler.queue(request(id, 1, 4_000.0));
    let first = scheduler.pop_next(&HashSet::new()).unwrap();
    assert_eq!(first.id, id);

    scheduler.retain_plan(4, HashSet::from([id]));
    scheduler.queue(request(id, 2, 5_000.0));
    assert!(scheduler.pop_next(&HashSet::from([id])).is_none());
    assert_eq!(scheduler.drain_stats().queued_active_deferred, 1);

    // Nothing was delivered (fetch failed) → the deferred duplicate is a
    // meaningful retry and goes back onto the heap.
    assert!(scheduler.settle_completed_fetch(id, false));
    assert!(same_tile_request(
        scheduler.pop_next(&HashSet::new()).unwrap(),
        request(id, 2, 5_000.0)
    ));
}

// Review regression (duplicate fetch): the request deferred while a fetch was
// active must be DROPPED once that fetch delivered the tile — replaying it
// would start a second network fetch for a tile already in `loaded_tiles`,
// burning a fetch slot and a decode slot.
#[test]
fn scheduler_drops_deferred_request_after_successful_delivery() {
    let id = tile(4, 8, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.retain_plan(4, HashSet::from([id]));
    scheduler.queue(request(id, 1, 4_000.0));
    assert_eq!(scheduler.pop_next(&HashSet::new()).unwrap().id, id);

    // A duplicate Load arrives while the fetch is active → deferred.
    scheduler.queue(request(id, 2, 5_000.0));
    assert!(scheduler.pop_next(&HashSet::from([id])).is_none());
    assert_eq!(scheduler.drain_stats().queued_active_deferred, 1);

    assert!(!scheduler.settle_completed_fetch(id, true));
    assert!(scheduler.pop_next(&HashSet::new()).is_none());
    assert_eq!(scheduler.queued_len(), 0);
}

#[test]
fn scheduler_prefers_newer_generation_for_equal_lane_and_priority() {
    let older = tile(4, 8, 8);
    let newer = tile(4, 9, 8);
    let mut scheduler = TileRequestScheduler::new();
    scheduler.retain_plan(4, HashSet::from([older, newer]));
    scheduler.queue(request(older, 1, 5_000.0));
    scheduler.queue(request(newer, 2, 5_000.0));

    assert_eq!(scheduler.pop_next(&HashSet::new()).unwrap().id, newer);
}
