use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use osm_core::TileId;
use osm_renderer::TilePlanPriority;

const MAX_NON_FALLBACK_ZOOM_DISTANCE: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TileRequestMetadata {
    /// Monotonic sequence tag of the plan the request was emitted under. Used ONLY
    /// as a heap tie-break (prefer the newer of two otherwise-equal requests) and
    /// to correlate pipeline events / logs.
    ///
    /// NOT a validity token: never filter or reject a request or a result by
    /// comparing it against the current generation. Staleness is membership in the
    /// retained plan (`retain_plan` here, `pending_tile_loads` in the renderer) —
    /// generation-based filtering is what caused the fling treadmill, where every
    /// in-flight result was dropped after a plan bump.
    pub(crate) generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum TileRequestLane {
    ChildPrefetch = 0,
    PeripheryCurrentZoom = 1,
    LookAheadCurrentZoom = 2,
    FallbackParent = 3,
    VisibleCurrentZoom = 4,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TileLoadRequest {
    pub(crate) id: TileId,
    pub(crate) metadata: TileRequestMetadata,
    pub(crate) lane: TileRequestLane,
    pub(crate) plan_priority: TilePlanPriority,
    pub(crate) priority: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PrioritizedTileRequest(pub(crate) TileLoadRequest);

impl PartialEq for PrioritizedTileRequest {
    fn eq(&self, other: &Self) -> bool {
        same_tile_request(self.0, other.0)
    }
}

impl Eq for PrioritizedTileRequest {}

impl PartialOrd for PrioritizedTileRequest {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PrioritizedTileRequest {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .lane
            .cmp(&other.0.lane)
            .then_with(|| {
                // TilePlanPriority is ordered with smaller values being more urgent.
                other.0.plan_priority.cmp(&self.0.plan_priority)
            })
            .then_with(|| self.0.priority.total_cmp(&other.0.priority))
            .then_with(|| self.0.metadata.generation.cmp(&other.0.metadata.generation))
            .then_with(|| self.0.id.z.cmp(&other.0.id.z))
            .then_with(|| self.0.id.y.cmp(&other.0.id.y))
            .then_with(|| self.0.id.x.cmp(&other.0.id.x))
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TileRequestSchedulerStats {
    pub(crate) queued_stale_skipped: u64,
    pub(crate) queued_active_deferred: u64,
}

#[derive(Debug, Default)]
pub(crate) struct TileRequestScheduler {
    queued: BinaryHeap<PrioritizedTileRequest>,
    queued_best: HashMap<TileId, TileLoadRequest>,
    retained_tiles: HashSet<TileId>,
    current_zoom: Option<u32>,
    stats: TileRequestSchedulerStats,
}

impl TileRequestScheduler {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn queue(&mut self, request: TileLoadRequest) {
        // No generation gate here: staleness is membership in the retained plan
        // (`retain_plan` / `is_request_retained`), not a generation comparison.
        // The old gate was also dead in practice — Load and RetainPlan for a
        // frame travel the same FIFO channel, so a Load with a generation older
        // than the latest applied plan cannot arrive.
        queue_tile_request(&mut self.queued, &mut self.queued_best, request);
    }

    // No generation parameter: the scheduler does not track a generation at all —
    // plan membership is the only staleness source. The caller keeps the
    // `RetainPlan` generation for its own logs / pipeline events.
    pub(crate) fn retain_plan(&mut self, current_zoom: u32, tile_ids: HashSet<TileId>) -> usize {
        self.current_zoom = Some(current_zoom);
        self.retained_tiles = tile_ids;

        let previous_len = self.queued_best.len();
        prune_queued_requests(&mut self.queued_best, &self.retained_tiles);
        let pruned = previous_len.saturating_sub(self.queued_best.len());
        rebuild_queued_requests(&mut self.queued, &self.queued_best);
        pruned
    }

    pub(crate) fn pop_next(&mut self, active_fetches: &HashSet<TileId>) -> Option<TileLoadRequest> {
        loop {
            let request = self.queued.pop()?.0;
            if self
                .queued_best
                .get(&request.id)
                .map(|best| !same_tile_request(*best, request))
                .unwrap_or(true)
            {
                self.stats.queued_stale_skipped += 1;
                continue;
            }

            // Staleness = membership in the retained plan; the generation filter
            // was removed here — it guaranteed dropping results of in-flight
            // fetches during motion (every plan bump made queued requests stale
            // even though the tile was still wanted), the fling treadmill.
            if !self.is_request_retained(request) {
                self.queued_best.remove(&request.id);
                self.stats.queued_stale_skipped += 1;
                continue;
            }

            if active_fetches.contains(&request.id) {
                self.stats.queued_active_deferred += 1;
                continue;
            }

            self.queued_best.remove(&request.id);
            return Some(request);
        }
    }

    /// Resolve the deferred duplicate request of a tile whose fetch just finished.
    ///
    /// A `Load` that arrived while the tile's fetch was active stays in
    /// `queued_best` — `pop_next` defers it instead of starting a second fetch.
    /// Once the fetch resolves, that entry goes back onto the heap ONLY when the
    /// tile was **not** delivered: a delivered tile is already in the renderer's
    /// `loaded_tiles`, so replaying it means a second network fetch plus a decode
    /// slot spent on a tile nobody is waiting for. On an error / empty result a
    /// retry is meaningful, so the entry is replayed.
    ///
    /// Returns whether the deferred request was replayed.
    pub(crate) fn settle_completed_fetch(&mut self, id: TileId, delivered: bool) -> bool {
        if delivered {
            // Drop the duplicate. Any stale heap entry for it is skipped by
            // `pop_next` (its `queued_best` lookup now misses).
            self.queued_best.remove(&id);
            return false;
        }
        let Some(request) = self.queued_best.get(&id).copied() else {
            return false;
        };
        self.queued.push(PrioritizedTileRequest(request));
        true
    }

    pub(crate) fn rebuild_if_fragmented(&mut self) {
        if self.queued.len() > self.queued_best.len().saturating_mul(4).saturating_add(32) {
            rebuild_queued_requests(&mut self.queued, &self.queued_best);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }

    /// Number of distinct tiles currently queued (deduplicated), for the HUD
    /// `queued` stage count. Uses `queued_best` (the dedup map) rather than the
    /// heap, which may hold stale duplicates awaiting `rebuild_if_fragmented`.
    pub(crate) fn queued_len(&self) -> usize {
        self.queued_best.len()
    }

    pub(crate) fn drain_stats(&mut self) -> TileRequestSchedulerStats {
        let stats = self.stats;
        self.stats = TileRequestSchedulerStats::default();
        stats
    }

    fn is_request_retained(&self, request: TileLoadRequest) -> bool {
        self.current_zoom.is_none()
            || (self.retained_tiles.contains(&request.id)
                && (request.lane == TileRequestLane::FallbackParent
                    || request
                        .id
                        .z
                        .abs_diff(self.current_zoom.unwrap_or(request.id.z))
                        <= MAX_NON_FALLBACK_ZOOM_DISTANCE))
    }
}

pub(crate) fn queue_tile_request(
    queued: &mut BinaryHeap<PrioritizedTileRequest>,
    queued_best: &mut HashMap<TileId, TileLoadRequest>,
    request: TileLoadRequest,
) {
    let should_queue = queued_best
        .get(&request.id)
        .map(|existing| should_replace_queued_tile(*existing, request))
        .unwrap_or(true);
    if should_queue {
        queued_best.insert(request.id, request);
        queued.push(PrioritizedTileRequest(request));
    }
}

pub(crate) fn prune_queued_requests(
    queued_best: &mut HashMap<TileId, TileLoadRequest>,
    retained_tiles: &HashSet<TileId>,
) {
    queued_best.retain(|tile_id, _| retained_tiles.contains(tile_id));
}

pub(crate) fn rebuild_queued_requests(
    queued: &mut BinaryHeap<PrioritizedTileRequest>,
    queued_best: &HashMap<TileId, TileLoadRequest>,
) {
    queued.clear();
    queued.extend(queued_best.values().copied().map(PrioritizedTileRequest));
}

pub(crate) fn same_tile_request(left: TileLoadRequest, right: TileLoadRequest) -> bool {
    left.id == right.id
        && left.metadata == right.metadata
        && left.lane == right.lane
        && left.plan_priority == right.plan_priority
        && left.priority.to_bits() == right.priority.to_bits()
}

fn should_replace_queued_tile(existing: TileLoadRequest, candidate: TileLoadRequest) -> bool {
    candidate.lane > existing.lane
        || (candidate.lane == existing.lane && candidate.plan_priority < existing.plan_priority)
        || (candidate.lane == existing.lane
            && candidate.plan_priority == existing.plan_priority
            && candidate.priority > existing.priority)
        || (candidate.lane == existing.lane
            && candidate.plan_priority == existing.plan_priority
            && candidate.priority == existing.priority
            && candidate.metadata.generation > existing.metadata.generation)
}

#[cfg(test)]
mod tests {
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
}
