use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::{Duration, Instant};

use osm_core::TileId;
use osm_loader::{CachedTileSource, HttpTileSource, TileDecoder, TileSource};

use crate::tile_request_queue::TileRequestScheduler;

use super::cache::cpu_tile_from_content;
use super::command::{DecodedTileResult, FetchedTile, RenderCommand, TileLoaderRequest};
use super::logging::{log_debug, log_error, log_info, log_warn};
use super::telemetry::{PipelineTelemetry, TilePipelineStage};

/// Result of trying to hand a completed fetch to the decode pool (C1).
enum DecodeHandoff {
    /// Enqueued to the decode channel, or stashed in `pending_decode` for retry.
    Continue,
    /// The decode channel is disconnected — the loader must stop.
    PoolGone,
}

/// Route one reaped fetch result toward the decode pool WITHOUT ever blocking.
///
/// C1: the pre-C code used a blocking `decode_tx.send`, which stalled the entire
/// control loop whenever the 2 decode workers saturated the 32-slot channel
/// (fetches stopped being reaped, slots stopped refilling, and RetainPlan/Load
/// intake stalled). Here we `try_send`; on `Full` the result is stashed in
/// `pending_decode` and retried at the top of the next turn (see the caller),
/// so intake and reaping keep running. The `decode_queue` gauge and
/// `decodes_in_flight` are bumped only on a *successful* send (an item that is
/// actually in the channel), never on a stash.
fn route_fetch_result(
    join_result: Result<FetchedTile, tokio::task::JoinError>,
    decode_tx: &mpsc::SyncSender<FetchedTile>,
    pending_decode: &mut VecDeque<FetchedTile>,
    abort_handles: &mut HashMap<TileId, tokio::task::AbortHandle>,
    decodes_in_flight: &mut usize,
    pipeline: &PipelineTelemetry,
) -> DecodeHandoff {
    match join_result {
        Ok(fetched) => {
            abort_handles.remove(&fetched.request.id);
            // B1: fetch finished — mark the decode stage once, here at reap time
            // (fetch_elapsed is final now), whether the item enters the channel
            // immediately or is stashed for a later retry. A retry does NOT
            // re-emit this event.
            pipeline.push_event(
                fetched.request.id,
                TilePipelineStage::Decoding,
                fetched.fetch_elapsed.as_millis() as u32,
                fetched.request.metadata.generation,
            );
            match decode_tx.try_send(fetched) {
                Ok(()) => {
                    pipeline.mark_decode_enqueued();
                    *decodes_in_flight += 1;
                    DecodeHandoff::Continue
                }
                Err(mpsc::TrySendError::Full(fetched)) => {
                    // C1: channel saturated — stash and retry next turn instead of
                    // blocking. Bounded by MAX_CONCURRENT_FETCHES because the
                    // caller gates new dispatch on `pending_decode.is_empty()`.
                    pending_decode.push_back(fetched);
                    DecodeHandoff::Continue
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    log_warn("decode queue disconnected");
                    DecodeHandoff::PoolGone
                }
            }
        }
        // A1: aborted stale fetch — its active_fetches/abort_handles entries were
        // already dropped at abort time, so skip it (not an error, not a decode).
        Err(join_error) if join_error.is_cancelled() => DecodeHandoff::Continue,
        Err(_) => {
            log_warn("tile fetch task failed to join");
            DecodeHandoff::Continue
        }
    }
}

/// Apply one incoming loader request (Load / RetainPlan / ClearDiskCache /
/// Shutdown). Factored out so it can run both from the non-blocking intake drain
/// and from the blocking idle wait at the bottom of the turn.
// Threads the loader's working state; intentionally passed as discrete refs
// rather than a state struct to keep the change contained to `tile_loader_loop`.
#[allow(clippy::too_many_arguments)]
fn apply_loader_request(
    request: TileLoaderRequest,
    scheduler: &mut TileRequestScheduler,
    active_fetches: &mut HashSet<TileId>,
    abort_handles: &mut HashMap<TileId, tokio::task::AbortHandle>,
    source: &CachedTileSource<HttpTileSource>,
    runtime: &tokio::runtime::Runtime,
    pipeline: &PipelineTelemetry,
    queued_pruned: &mut u64,
    shutting_down: &mut bool,
) {
    match request {
        TileLoaderRequest::Load(request) => {
            scheduler.queue(request);
        }
        TileLoaderRequest::RetainPlan {
            generation,
            current_zoom,
            tile_ids,
        } => {
            // A1: cancel any in-flight fetch whose tile is no longer in the plan,
            // freeing its slot at once so the next pop_next picks a current-
            // viewport tile instead of waiting on a stale fetch.
            let stale_in_flight: Vec<TileId> = active_fetches
                .iter()
                .filter(|id| !tile_ids.contains(*id))
                .copied()
                .collect();
            for id in stale_in_flight {
                // Only a fetch that is genuinely still running may leave
                // `active_fetches`. Aborting an already-finished task is a no-op —
                // its `FetchedTile` is still travelling to the decode pool — so
                // dropping the entry here would break the "at most one in-flight
                // fetch per tile" invariant the worker's unconditional pending
                // clear relies on: `pop_next` would stop deferring the queued
                // duplicate, a second fetch would start, and the first result would
                // clear the pending entry belonging to that second fetch. For a
                // finished (or already reaped — no abort handle) task the entry is
                // cleared by `apply_decoded_result` on delivery instead.
                // Residual: a task finishing between the check and `abort()` is
                // still mis-cleared, but that window is nanoseconds wide instead of
                // the full fetch-to-decode span.
                let std::collections::hash_map::Entry::Occupied(entry) = abort_handles.entry(id)
                else {
                    continue;
                };
                if entry.get().is_finished() {
                    continue;
                }
                entry.remove().abort();
                active_fetches.remove(&id);
                // B1: `generation` is the plan generation that superseded this
                // fetch (the original request's generation is not retained here).
                pipeline.push_event(id, TilePipelineStage::Cancelled, 0, generation);
            }
            let pruned = scheduler.retain_plan(current_zoom, tile_ids);
            *queued_pruned += pruned as u64;
            // Runs every render_frame (~60Hz); only log when something was actually
            // pruned. The count is aggregated into `queued_pruned` telemetry above.
            if pruned > 0 {
                log_debug(format!(
                    "tile loader pruned queued requests generation={} current_zoom={} pruned={}",
                    generation, current_zoom, pruned
                ));
            }
        }
        #[cfg(not(target_os = "android"))]
        TileLoaderRequest::ClearDiskCache => {
            log_info("clearing on-disk tile cache");
            if let Err(error) = runtime.block_on(source.cache().clear()) {
                log_warn(format!("failed to clear on-disk tile cache: {error}"));
            }
        }
        TileLoaderRequest::Shutdown => {
            log_info("tile loader shutdown requested");
            *shutting_down = true;
        }
    }
}

/// Forward one decoded tile result to the renderer worker and update pipeline
/// bookkeeping. Factored out so it runs both from the non-blocking decoded drain
/// and from the blocking decode-park wait.
#[allow(clippy::too_many_arguments)]
fn apply_decoded_result(
    result: DecodedTileResult,
    commands: &Sender<RenderCommand>,
    scheduler: &mut TileRequestScheduler,
    active_fetches: &mut HashSet<TileId>,
    source: &CachedTileSource<HttpTileSource>,
    runtime: &tokio::runtime::Runtime,
    decodes_in_flight: &mut usize,
    pipeline: &PipelineTelemetry,
) {
    // Decode pipeline emptied by one — the counterpart of the increment on a
    // successful `try_send` in `route_fetch_result`.
    *decodes_in_flight = decodes_in_flight.saturating_sub(1);
    active_fetches.remove(&result.id);
    // The duplicate Load deferred while this fetch was active is replayed only if
    // nothing was delivered; otherwise it would start a second fetch for a tile
    // that is already on its way into `loaded_tiles`.
    scheduler.settle_completed_fetch(result.id, result.tile.is_some());
    // B1: decode finished — Loaded on success, Failed on decode error.
    pipeline.push_event(
        result.id,
        if result.tile.is_some() {
            TilePipelineStage::Loaded
        } else {
            TilePipelineStage::Failed
        },
        result.decode_elapsed.as_millis() as u32,
        result.metadata.generation,
    );
    if result.tile.is_none() {
        let cache = source.cache().clone();
        if let Err(error) = runtime.block_on(cache.remove(result.id)) {
            log_warn(format!(
                "failed to remove undecodable cached tile z={} x={} y={}: {}",
                result.id.z, result.id.x, result.id.y, error
            ));
        }
    }
    if commands
        .send(RenderCommand::TileLoaded {
            id: result.id,
            tile: result.tile,
            error: result.error,
            fetch_elapsed: result.fetch_elapsed,
            decode_elapsed: result.decode_elapsed,
        })
        .is_err()
    {
        log_warn("failed to send decoded tile to renderer worker");
    }
}

pub(crate) fn tile_loader_loop(
    source: CachedTileSource<HttpTileSource>,
    commands: Sender<RenderCommand>,
    receiver: Receiver<TileLoaderRequest>,
    decoder: Arc<dyn TileDecoder>,
    // Simulated per-tile network latency in ms (0 = off). Harmless on Android;
    // only ever set non-zero through the desktop facade.
    latency_ms: Arc<AtomicU64>,
    // B1: shared pipeline telemetry — this thread writes stage counts + events;
    // the decode pool decrements `decode_queue` as it drains the channel.
    pipeline: PipelineTelemetry,
) {
    const MAX_CONCURRENT_FETCHES: usize = 8;
    const DECODE_QUEUE_BOUND: usize = 32;

    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(error) => {
            log_error(format!(
                "failed to create tile loader async runtime: {error}"
            ));
            return;
        }
    };

    // Decode is CPU-bound and bursts during pan/zoom, so leave >=2 cores free for
    // the render worker, this loader thread, the tokio runtime, JNI/UI, and the
    // GPU driver: `cpus - 2`, but never more than half the cores and at least one
    // worker. 1-core->1, 2-core->1, 4-core->2, 8-core->4.
    let decode_workers = std::thread::available_parallelism()
        .map(|cpus| {
            cpus.get()
                .saturating_sub(2)
                .clamp(1, (cpus.get() / 2).max(1))
        })
        .unwrap_or(2);
    let (decode_tx, decode_rx) = mpsc::sync_channel::<FetchedTile>(DECODE_QUEUE_BOUND);
    let (decoded_tx, decoded_rx) = mpsc::channel::<DecodedTileResult>();

    let decode_rx = std::sync::Arc::new(std::sync::Mutex::new(decode_rx));
    let mut decode_threads = Vec::with_capacity(decode_workers);
    for _ in 0..decode_workers {
        let rx = decode_rx.clone();
        let tx = decoded_tx.clone();
        let decoder = decoder.clone();
        // B1: decode-queue depth is incremented on send (below) and decremented
        // here the moment a worker takes an item off the channel.
        let worker_pipeline = pipeline.clone();
        decode_threads.push(std::thread::spawn(move || {
            loop {
                let fetched = {
                    let guard = rx.lock().expect("decode queue lock poisoned");
                    guard.recv()
                };
                let Ok(fetched) = fetched else { break };
                worker_pipeline.mark_decode_dequeued();
                let decode_started = Instant::now();
                // Tessellate (for vector) here on the decode pool, not the
                // render thread — see `cpu_tile_from_content`.
                let (tile, error) = match fetched.bytes {
                    Ok(bytes) => match decoder.decode(bytes) {
                        Ok(content) => (Some(cpu_tile_from_content(content)), None),
                        Err(error) => (None, Some(error.to_string())),
                    },
                    Err(error) => (None, Some(error)),
                };
                let _ = tx.send(DecodedTileResult {
                    id: fetched.request.id,
                    metadata: fetched.request.metadata,
                    tile,
                    error,
                    fetch_elapsed: fetched.fetch_elapsed,
                    decode_elapsed: decode_started.elapsed(),
                });
            }
        }));
    }

    let mut scheduler = TileRequestScheduler::new();
    let mut active_fetches = HashSet::new();
    // A1: abort handle per in-flight fetch, so a fetch whose tile drops out of
    // the plan can be cancelled to free its slot immediately.
    let mut abort_handles: HashMap<TileId, tokio::task::AbortHandle> = HashMap::new();
    let mut in_flight_fetches = tokio::task::JoinSet::new();
    // C1: completed fetches that could not be handed to the decode pool because
    // its channel was full. Retried at the TOP of each turn; new fetch dispatch
    // is gated on this being empty, so it never exceeds MAX_CONCURRENT_FETCHES.
    let mut pending_decode: VecDeque<FetchedTile> = VecDeque::new();
    // C: items handed to the decode pool (sitting in the channel or being
    // decoded by a worker) that have not yet come back on `decoded_rx`. Distinct
    // from `pipeline.decode_queue` (channel depth only); this drives the wait
    // strategy so the loop parks on `decoded_rx` while decodes are in flight
    // instead of falling into the long idle sleep and delaying the last tiles.
    let mut decodes_in_flight: usize = 0;
    let mut shutting_down = false;
    // Per-report stats. Accumulated across turns and reset only after a report is
    // actually sent, so a RetainPlan prune applied during a blocking wait is not
    // lost from the next report.
    let mut queued_pruned = 0_u64;
    let mut tile_requests_started = 0_u64;

    // Wait budgets — used only when a turn did no work (see the wait-selection
    // block at the bottom of the loop). None of these is an unconditional sleep.
    const IDLE_WAIT: Duration = Duration::from_millis(100);
    const FETCH_PARK_WAIT: Duration = Duration::from_millis(10);
    const DECODE_WAIT: Duration = Duration::from_millis(10);

    'main: loop {
        // C2: whether this turn made any progress. If it did, we loop again with
        // no wait (more work may already be ready); if not, we fall into exactly
        // ONE blocking wait at the bottom. This is what makes the loop event-
        // driven — there is no fixed per-iteration sleep and no busy spin.
        let mut did_work = false;

        // (a) C1: retry fetch results stashed when the decode channel was full.
        // Done first, and it gates dispatch below, so the stash stays bounded.
        while let Some(fetched) = pending_decode.pop_front() {
            match decode_tx.try_send(fetched) {
                Ok(()) => {
                    pipeline.mark_decode_enqueued();
                    decodes_in_flight += 1;
                    did_work = true;
                }
                Err(mpsc::TrySendError::Full(fetched)) => {
                    // Still full — put it back and stop retrying this turn.
                    pending_decode.push_front(fetched);
                    break;
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    log_warn("decode queue disconnected");
                    break 'main;
                }
            }
        }

        // (b) Drain ALL pending incoming messages, non-blocking, so RetainPlan /
        // staleness is always current before dispatch and reap (C1 fixed the old
        // behavior where a blocked decode handoff starved this intake).
        while let Ok(request) = receiver.try_recv() {
            did_work = true;
            apply_loader_request(
                request,
                &mut scheduler,
                &mut active_fetches,
                &mut abort_handles,
                &source,
                &runtime,
                &pipeline,
                &mut queued_pruned,
                &mut shutting_down,
            );
        }

        // (c) Dispatch fetches — ONLY while `pending_decode` is empty. This gate
        // is what bounds the stash: with no new fetch started while a completed
        // one is still awaiting the decode channel, at most MAX_CONCURRENT_FETCHES
        // results can ever be outstanding (in flight + stashed).
        if pending_decode.is_empty() {
            while in_flight_fetches.len() < MAX_CONCURRENT_FETCHES {
                let Some(request) = scheduler.pop_next(&active_fetches) else {
                    break;
                };
                let request_id = request.id;
                let request_generation = request.metadata.generation;
                let source = source.clone();
                let latency_ms = latency_ms.clone();
                active_fetches.insert(request_id);
                tile_requests_started += 1;
                did_work = true;
                // B1: fetch dispatched — no elapsed yet (latency 0).
                pipeline.push_event(
                    request_id,
                    TilePipelineStage::Fetching,
                    0,
                    request_generation,
                );
                let abort_handle = in_flight_fetches.spawn_on(
                    async move {
                        let fetch_started = Instant::now();
                        let cache_path = source.cache().tile_path(request.id);
                        let remote_url = source.source().tile_url(request.id);
                        // Debug/testing aid: inject artificial network latency before
                        // the load so slow-network behavior can be exercised on demand.
                        let latency = latency_ms.load(Ordering::Relaxed);
                        if latency > 0 {
                            tokio::time::sleep(Duration::from_millis(latency)).await;
                        }
                        let bytes = source
                            .load_tile(request.id)
                            .await
                            .map_err(|error| error.to_string());
                        if let Err(error) = &bytes {
                            log_warn(format!(
                                "tile z={} x={} y={} fetch failed in {}ms cache_path={} remote_url={}: {}",
                                request.id.z,
                                request.id.x,
                                request.id.y,
                                fetch_started.elapsed().as_millis(),
                                cache_path.display(),
                                remote_url,
                                error
                            ));
                        }
                        FetchedTile {
                            request,
                            bytes,
                            fetch_elapsed: fetch_started.elapsed(),
                        }
                    },
                    runtime.handle(),
                );
                abort_handles.insert(request_id, abort_handle);
            }
        }

        // (d) C2: reap ALL fetches ready right now (not one), routing each to the
        // decode pool via try_send-or-stash. `try_join_next` is a synchronous,
        // non-blocking poll of the JoinSet (no runtime, no timer): `Some` = a
        // finished task to route, `None` = nothing ready this instant → stop.
        while let Some(join_result) = in_flight_fetches.try_join_next() {
            did_work = true;
            match route_fetch_result(
                join_result,
                &decode_tx,
                &mut pending_decode,
                &mut abort_handles,
                &mut decodes_in_flight,
                &pipeline,
            ) {
                DecodeHandoff::Continue => {}
                DecodeHandoff::PoolGone => break 'main,
            }
        }

        // (e) Drain all decoded results and forward them to the renderer worker.
        loop {
            match decoded_rx.try_recv() {
                Ok(result) => {
                    did_work = true;
                    apply_decoded_result(
                        result,
                        &commands,
                        &mut scheduler,
                        &mut active_fetches,
                        &source,
                        &runtime,
                        &mut decodes_in_flight,
                        &pipeline,
                    );
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }

        scheduler.rebuild_if_fragmented();
        // B1: publish the live per-stage counts for the HUD (cheap, once per
        // loop turn). `decode_queue` is maintained via inc/dec at the channel.
        pipeline
            .queued
            .store(scheduler.queued_len(), Ordering::Relaxed);
        pipeline
            .fetching
            .store(active_fetches.len(), Ordering::Relaxed);
        let scheduler_stats = scheduler.drain_stats();
        if queued_pruned > 0
            || scheduler_stats.queued_stale_skipped > 0
            || scheduler_stats.queued_active_deferred > 0
            || tile_requests_started > 0
        {
            let _ = commands.send(RenderCommand::TileQueueStats {
                queued_pruned,
                queued_stale_skipped: scheduler_stats.queued_stale_skipped,
                queued_active_deferred: scheduler_stats.queued_active_deferred,
                tile_requests_started,
            });
            queued_pruned = 0;
            tile_requests_started = 0;
        }

        if shutting_down
            && scheduler.is_empty()
            && in_flight_fetches.is_empty()
            && active_fetches.is_empty()
        {
            break;
        }

        // Wait selection (C2, anti-busy-loop). Exactly one blocking wait per idle
        // turn, chosen by what is actually outstanding, so the CPU is ~0 when
        // idle and there is never a busy spin nor a fixed unconditional sleep.
        if did_work {
            // Progress was made — more may be ready right now; loop with no wait.
            // Bounded: `did_work` only trips on real progress (a finite amount
            // drains each turn), so the loop goes idle and blocks once it stops.
            continue;
        }

        // `pending_decode` non-empty implies the decode channel is full, which
        // implies decodes are in flight; either way the decode pool is busy.
        let decodes_outstanding = decodes_in_flight > 0 || !pending_decode.is_empty();

        if !in_flight_fetches.is_empty() {
            // Only async fetches to wait on: park on the next completion (bounded
            // by FETCH_PARK_WAIT so a RetainPlan/Load arriving mid-wait is still
            // seen promptly), routing the result rather than discarding it.
            if let Ok(Some(join_result)) = runtime.block_on(async {
                tokio::time::timeout(FETCH_PARK_WAIT, in_flight_fetches.join_next()).await
            }) {
                match route_fetch_result(
                    join_result,
                    &decode_tx,
                    &mut pending_decode,
                    &mut abort_handles,
                    &mut decodes_in_flight,
                    &pipeline,
                ) {
                    DecodeHandoff::Continue => {}
                    DecodeHandoff::PoolGone => break 'main,
                }
            }
        } else if decodes_outstanding {
            // Fetches done, decode workers still busy. We cannot select on both
            // channels at once, so park briefly on `decoded_rx` to forward
            // finished tiles without delay; new requests wait at most DECODE_WAIT.
            match decoded_rx.recv_timeout(DECODE_WAIT) {
                Ok(result) => apply_decoded_result(
                    result,
                    &commands,
                    &mut scheduler,
                    &mut active_fetches,
                    &source,
                    &runtime,
                    &mut decodes_in_flight,
                    &pipeline,
                ),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break 'main,
            }
        } else {
            // Fully idle: nothing queued, in flight, decoding, or stashed. Block
            // until a request arrives (wakes immediately on send); the timeout
            // only bounds how often an idle thread re-checks, keeping CPU ~0.
            match receiver.recv_timeout(IDLE_WAIT) {
                Ok(request) => apply_loader_request(
                    request,
                    &mut scheduler,
                    &mut active_fetches,
                    &mut abort_handles,
                    &source,
                    &runtime,
                    &pipeline,
                    &mut queued_pruned,
                    &mut shutting_down,
                ),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break 'main,
            }
        }
    }

    drop(decode_tx);
    for handle in decode_threads {
        let _ = handle.join();
    }
    log_info("tile loader thread stopped");
}
