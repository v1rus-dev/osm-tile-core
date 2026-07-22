use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use osm_core::{validate_latitude, validate_longitude};

use crate::{Marker, MarkerId, TileError};

/// Single-source-of-truth store for markers and their selection state.
///
/// Holds markers keyed by [`MarkerId`] plus an independent selection set, and
/// exposes a pure (wgpu-free) mutation API.
///
/// # Generation counter — load-bearing invariant
///
/// `MarkerStore` keeps a private monotonic `generation: u64`. **Every mutator
/// bumps it; every read accessor leaves it unchanged.** This counter is the
/// bypass-proof source for the engine's `markers_dirty` gate (AC-25): the worker
/// compares `generation()` deltas to decide whether to rebuild the instance
/// buffer, so a mutation that skipped the bump would be silently lost.
///
/// Bump semantics are **bump-on-change**: a mutator increments the generation
/// only when it actually changed stored state (e.g. `remove` of an absent id, or
/// `select` of an already-selected id, does not bump). This keeps the counter a
/// tight signal — a delta always means the marker set or selection really moved.
#[derive(Debug, Clone, Default)]
pub struct MarkerStore {
    markers: HashMap<MarkerId, Marker>,
    selected: HashSet<MarkerId>,
    generation: u64,
}

impl MarkerStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a marker, or overwrite the existing one with the same id.
    ///
    /// Always a change (new entry or a replacement), so it always bumps.
    pub fn upsert(&mut self, marker: Marker) {
        self.markers.insert(marker.id, marker);
        self.generation += 1;
    }

    /// Insert or overwrite many markers, bumping the generation **once**.
    ///
    /// No-op (and no bump) when the iterator yields nothing.
    pub fn upsert_many(&mut self, markers: impl IntoIterator<Item = Marker>) {
        let mut changed = false;
        for marker in markers {
            self.markers.insert(marker.id, marker);
            changed = true;
        }
        if changed {
            self.generation += 1;
        }
    }

    /// Remove a marker by id, returning it if present.
    ///
    /// Also drops the marker from the selection set so a removed-while-selected id
    /// cannot linger (a ghost that `is_selected`/`selected_ids` would leak forever).
    /// Bumps only when a marker was actually removed (bump-on-change); the selection
    /// cleanup rides along with that bump — it does not add a second bump, and an
    /// absent id changes nothing and does not bump.
    pub fn remove(&mut self, id: MarkerId) -> Option<Marker> {
        let removed = self.markers.remove(&id);
        if removed.is_some() {
            self.selected.remove(&id);
            self.generation += 1;
        }
        removed
    }

    /// Remove all markers, and with them all selection state (a stale selected id must
    /// not survive its marker). Bumps only when the store was non-empty.
    pub fn clear(&mut self) {
        if !self.markers.is_empty() {
            self.markers.clear();
            self.selected.clear();
            self.generation += 1;
        }
    }

    /// Mark a marker as selected. Bumps only when it was not already selected.
    pub fn select(&mut self, id: MarkerId) {
        if self.selected.insert(id) {
            self.generation += 1;
        }
    }

    /// Clear a marker's selection. Bumps only when it was selected.
    pub fn deselect(&mut self, id: MarkerId) {
        if self.selected.remove(&id) {
            self.generation += 1;
        }
    }

    /// Flip a marker's `clusterable` flag at runtime. Returns true if the marker existed
    /// and the value changed (bumping generation); false otherwise.
    pub fn set_clusterable(&mut self, id: MarkerId, clusterable: bool) -> bool {
        let Some(marker) = self.markers.get_mut(&id) else {
            return false;
        };
        if marker.options.clusterable == clusterable {
            return false;
        }
        marker.options.clusterable = clusterable;
        self.generation += 1;
        true
    }

    /// Update a marker's geographic position, **re-validating lat/lon only**
    /// (not the full [`Marker::validate`] — kind/zoom/rotation are unchanged, so
    /// re-checking them would be wasted work). Mirrors the structural mutators:
    /// on a real update the `generation` bumps **exactly like `upsert`** (a set
    /// is always treated as a change, never a bump-on-equal-value no-op), so the
    /// engine's AC-25 dirty gate coalesces N same-frame moves into one rebuild.
    ///
    /// Returns `Ok(true)` when the marker existed and was updated; `Ok(false)`
    /// for an unknown/removed id — a silent no-op (mirroring `remove` /
    /// `set_clusterable`). Invalid lat/lon takes the existing
    /// `validate_latitude` / `validate_longitude` error path (`Err`) — no panic,
    /// no silent clamp (AC-15).
    pub fn set_position(&mut self, id: MarkerId, lat: f64, lon: f64) -> Result<bool, TileError> {
        validate_latitude(lat)?;
        validate_longitude(lon)?;
        let Some(marker) = self.markers.get_mut(&id) else {
            return Ok(false);
        };
        marker.lat = lat;
        marker.lon = lon;
        self.generation += 1;
        Ok(true)
    }

    /// Batch position update — **best-effort partial success** (AC-15). Every
    /// entry's lat/lon is re-validated FIRST: an invalid coordinate rejects the
    /// whole call with `Err` before any write (atomic-on-validation — no partial
    /// mutation, no silent clamp). Then each known id is applied (unknown ids
    /// skipped) and `generation` bumps **once** (mirroring `upsert_many`). A
    /// duplicate id within the slice → last write wins (later entries overwrite).
    ///
    /// Returns `Ok(applied)` — the **deduped** ids that existed and were written
    /// (one entry per moved marker even if the slice repeated an id), so the
    /// caller can run its per-mover post-processing (the AC-12 rebase check)
    /// exactly once against each marker's FINAL persisted position, never a
    /// stale duplicate. Empty when nothing matched (no bump). Preserves the
    /// invalid-coord `Err` path unchanged.
    pub fn set_positions(
        &mut self,
        positions: &[(MarkerId, f64, f64)],
    ) -> Result<Vec<MarkerId>, TileError> {
        for &(_, lat, lon) in positions {
            validate_latitude(lat)?;
            validate_longitude(lon)?;
        }
        let mut applied: Vec<MarkerId> = Vec::new();
        let mut seen: HashSet<MarkerId> = HashSet::new();
        for &(id, lat, lon) in positions {
            if let Some(marker) = self.markers.get_mut(&id) {
                marker.lat = lat;
                marker.lon = lon;
                // Dedup so a repeated id yields one applied entry (last write
                // already won above); keeps this O(batch), not O(batch²).
                if seen.insert(id) {
                    applied.push(id);
                }
            }
        }
        if !applied.is_empty() {
            self.generation += 1;
        }
        Ok(applied)
    }

    /// Whether the given id is currently selected.
    pub fn is_selected(&self, id: MarkerId) -> bool {
        self.selected.contains(&id)
    }

    /// Borrow a marker by id, if present.
    pub fn get(&self, id: MarkerId) -> Option<&Marker> {
        self.markers.get(&id)
    }

    /// Iterate over the stored markers in arbitrary order.
    pub fn iter(&self) -> impl Iterator<Item = &Marker> {
        self.markers.values()
    }

    /// Number of stored markers.
    pub fn len(&self) -> usize {
        self.markers.len()
    }

    /// Whether the store holds no markers.
    pub fn is_empty(&self) -> bool {
        self.markers.is_empty()
    }

    /// Iterate over the currently selected ids in arbitrary order.
    pub fn selected_ids(&self) -> impl Iterator<Item = MarkerId> + '_ {
        self.selected.iter().copied()
    }

    /// Monotonic mutation counter — see the type-level invariant.
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

/// Resolved ordering-key inputs for one renderable marker (AC-29).
///
/// A pure, GPU-free carrier: each entry pairs a marker's identity/latitude with
/// the layer `z_index` it was emitted under, the claiming layer's `opacity`, and
/// whether it draws on top (`pinned` OR selected — selection counts as
/// pinned-for-ordering). Kept deliberately small so the stacking order can be
/// computed and tested without any screen/GPU types.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StackingEntry {
    /// Layer `z_index` the marker was emitted under (lower drawn first).
    pub z_index: i32,
    /// Whether the marker draws on top of its peers — `pinned` OR selected.
    pub on_top: bool,
    /// Claiming layer's opacity in `0..=1`, carried through the stacking sort so
    /// the consumer reads it straight off the reordered entry (no side lookup).
    pub opacity: f32,
    /// Geographic latitude, used for the descending-latitude tiebreak.
    pub lat: f64,
    /// Stable final tiebreak.
    pub id: MarkerId,
}

impl StackingEntry {
    /// Build an entry from a marker plus its resolved layer `z_index`, that
    /// layer's `opacity`, and the marker's selection state. `on_top` folds
    /// `pinned` and selection together per AC-29 (a selected marker gains
    /// pinned-for-ordering semantics).
    pub fn new(marker: &Marker, z_index: i32, opacity: f32, is_selected: bool) -> Self {
        Self {
            z_index,
            on_top: marker.options.pinned || is_selected,
            opacity,
            lat: marker.lat,
            id: marker.id,
        }
    }
}

/// Total order for the AC-29 deterministic stacking key. Ascending = drawn
/// first (bottom); later entries paint on top (no depth test).
///
/// Ordering, most-significant first:
/// 1. layer `z_index` ascending,
/// 2. `on_top` (`pinned`/selected) ascending — `false` before `true`, so
///    pinned/selected markers sort **last** (painted on top),
/// 3. **descending** latitude — northern markers (higher latitude) draw first,
///    southern markers (lower latitude) draw on top. In Web Mercator a higher
///    latitude projects to a smaller screen-Y (nearer the top), so this equals
///    the ascending screen-Y "à la Google" order in AC-29: markers lower on
///    screen paint in front. `total_cmp` gives a total order over `f64`,
///    keeping the sort deterministic even for non-finite/degenerate latitudes.
/// 4. `MarkerId` ascending — the stable final tiebreak.
///
/// Public so callers holding `(StackingEntry, T)` pairs (e.g. the GPU pipeline's
/// `(StackingEntry, MarkerInstance)` pairs and the hit-test's
/// `(StackingEntry, MarkerFootprint)` pairs) can sort by the AC-29 key directly
/// without round-tripping through [`stacking_order`] — some of those `T` payloads
/// (a cluster representative) have no backing store `Marker` to re-look-up.
pub fn stacking_cmp(left: &StackingEntry, right: &StackingEntry) -> Ordering {
    left.z_index
        .cmp(&right.z_index)
        .then_with(|| left.on_top.cmp(&right.on_top))
        .then_with(|| right.lat.total_cmp(&left.lat))
        .then_with(|| left.id.cmp(&right.id))
}

/// Order entries by the AC-29 stacking key (see [`stacking_cmp`]).
///
/// The returned `Vec` is in **draw order**: index `0` is drawn first (bottom),
/// the last element is drawn last (top-most). The hit-test (AC-19) scans this
/// exact order **in reverse** so the first hit is the visually top-most marker.
/// Deterministic and stable frame-to-frame: the same input set always yields
/// the same output (the `MarkerId` tiebreak makes the key total for distinct
/// markers).
pub fn stacking_order(entries: impl IntoIterator<Item = StackingEntry>) -> Vec<StackingEntry> {
    let mut entries: Vec<StackingEntry> = entries.into_iter().collect();
    entries.sort_by(stacking_cmp);
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MarkerOptions;
    use osm_core::GeoPoint;

    fn marker(id: MarkerId, kind: &str) -> Marker {
        Marker::new(
            id,
            GeoPoint::new(53.9, 27.56).unwrap(),
            MarkerOptions {
                kind: kind.to_owned(),
                ..MarkerOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn upsert_inserts_new_marker() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "cafe"));

        assert_eq!(store.len(), 1);
        assert_eq!(store.get(1).unwrap().kind(), "cafe");
    }

    #[test]
    fn upsert_overwrites_same_id() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "cafe"));
        store.upsert(marker(1, "hotel"));

        assert_eq!(store.len(), 1);
        assert_eq!(store.get(1).unwrap().kind(), "hotel");
    }

    #[test]
    fn upsert_many_inserts_all() {
        let mut store = MarkerStore::new();
        store.upsert_many([marker(1, "a"), marker(2, "b"), marker(3, "c")]);

        assert_eq!(store.len(), 3);
    }

    #[test]
    fn remove_returns_some_then_none() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "cafe"));

        assert!(store.remove(1).is_some());
        assert!(store.remove(1).is_none());
        assert!(store.is_empty());
    }

    #[test]
    fn clear_empties_store() {
        let mut store = MarkerStore::new();
        store.upsert_many([marker(1, "a"), marker(2, "b")]);
        store.clear();

        assert!(store.is_empty());
    }

    #[test]
    fn select_deselect_is_selected_idempotent() {
        let mut store = MarkerStore::new();

        assert!(!store.is_selected(1));
        store.select(1);
        store.select(1);
        assert!(store.is_selected(1));

        store.deselect(1);
        store.deselect(1);
        assert!(!store.is_selected(1));
    }

    #[test]
    fn selected_ids_reports_selection() {
        let mut store = MarkerStore::new();
        store.select(1);
        store.select(2);

        let mut ids: Vec<MarkerId> = store.selected_ids().collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2]);
    }

    #[test]
    fn remove_and_clear_drop_selection_state() {
        // Removing (or clearing) a SELECTED marker must not leave a ghost id in the
        // selection set — `is_selected`/`selected_ids` would otherwise leak it forever.
        let mut store = MarkerStore::new();
        store.upsert_many([marker(1, "a"), marker(2, "b")]);
        store.select(1);
        store.select(2);

        // remove drops that id's selection.
        assert!(store.remove(1).is_some());
        assert!(!store.is_selected(1), "removed marker must not stay selected");
        assert_eq!(store.selected_ids().collect::<Vec<_>>(), vec![2]);

        // clear empties the whole selection set.
        store.clear();
        assert!(!store.is_selected(2));
        assert_eq!(store.selected_ids().count(), 0);
    }

    #[test]
    fn every_mutator_bumps_generation_on_change() {
        let mut store = MarkerStore::new();
        assert_eq!(store.generation(), 0);

        let mut expected = 0;
        let assert_bump = |store: &MarkerStore, expected: &mut u64| {
            *expected += 1;
            assert_eq!(store.generation(), *expected);
        };

        store.upsert(marker(1, "a"));
        assert_bump(&store, &mut expected);

        store.upsert(marker(1, "b")); // overwrite is a change
        assert_bump(&store, &mut expected);

        store.upsert_many([marker(2, "c"), marker(3, "d")]); // bumps once
        assert_bump(&store, &mut expected);

        store.remove(2);
        assert_bump(&store, &mut expected);

        store.select(1);
        assert_bump(&store, &mut expected);

        store.deselect(1);
        assert_bump(&store, &mut expected);

        store.clear();
        assert_bump(&store, &mut expected);
    }

    #[test]
    fn no_op_mutators_do_not_bump_generation() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));
        store.select(1);
        let before = store.generation();

        store.remove(99); // absent id
        store.deselect(99); // not selected
        store.select(1); // already selected
        store.upsert_many(std::iter::empty()); // nothing to insert

        assert_eq!(store.generation(), before);

        store.clear();
        let before = store.generation();
        store.clear(); // already empty
        assert_eq!(store.generation(), before);
    }

    #[test]
    fn set_clusterable_toggles_flag_and_bumps_on_change() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));
        assert!(store.get(1).unwrap().options.clusterable); // default true
        let before = store.generation();

        // Real change: flip to false, returns true and bumps.
        assert!(store.set_clusterable(1, false));
        assert!(!store.get(1).unwrap().options.clusterable);
        assert_eq!(store.generation(), before + 1);
    }

    #[test]
    fn set_clusterable_no_op_does_not_bump() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a")); // clusterable defaults to true
        let before = store.generation();

        // Same value → no change, no bump, returns false.
        assert!(!store.set_clusterable(1, true));
        // Missing id → no change, no bump, returns false.
        assert!(!store.set_clusterable(99, false));
        assert_eq!(store.generation(), before);
    }

    // --- AC-15: set_position / set_positions error & edge contract ---------

    #[test]
    fn set_position_updates_known_marker_and_bumps() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));
        let before = store.generation();

        assert!(store.set_position(1, 10.0, 20.0).unwrap());
        assert_eq!(store.generation(), before + 1);
        let m = store.get(1).unwrap();
        assert_eq!((m.lat, m.lon), (10.0, 20.0));
    }

    #[test]
    fn set_position_unknown_id_is_silent_no_op() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));
        let before = store.generation();

        // Unknown id → Ok(false), no bump, no state change.
        assert!(!store.set_position(99, 10.0, 20.0).unwrap());
        assert_eq!(store.generation(), before);
    }

    #[test]
    fn set_position_invalid_lat_lon_errors_without_mutating() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));
        let (lat0, lon0) = {
            let m = store.get(1).unwrap();
            (m.lat, m.lon)
        };
        let before = store.generation();

        assert!(matches!(
            store.set_position(1, 91.0, 0.0),
            Err(TileError::InvalidLatitude { .. })
        ));
        assert!(matches!(
            store.set_position(1, 0.0, 181.0),
            Err(TileError::InvalidLongitude { .. })
        ));
        // Validation happens before the write: no mutation, no bump.
        let m = store.get(1).unwrap();
        assert_eq!((m.lat, m.lon), (lat0, lon0));
        assert_eq!(store.generation(), before);
    }

    #[test]
    fn set_positions_is_best_effort_partial_success_and_bumps_once() {
        let mut store = MarkerStore::new();
        store.upsert_many([marker(1, "a"), marker(2, "b")]);
        let before = store.generation();

        // Unknown id 99 is skipped; 1 and 2 are applied; one bump for the call.
        let mut applied = store
            .set_positions(&[(1, 10.0, 20.0), (99, 1.0, 2.0), (2, 30.0, 40.0)])
            .unwrap();
        applied.sort_unstable();
        assert_eq!(applied, vec![1, 2], "only the known ids are reported applied");
        assert_eq!(store.generation(), before + 1);
        assert_eq!(
            (store.get(1).unwrap().lat, store.get(1).unwrap().lon),
            (10.0, 20.0)
        );
        assert_eq!(
            (store.get(2).unwrap().lat, store.get(2).unwrap().lon),
            (30.0, 40.0)
        );
        assert!(store.get(99).is_none());
    }

    #[test]
    fn set_positions_duplicate_id_last_write_wins() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));

        // A repeated id is reported once (deduped), and the LAST write is what
        // persists — so a caller's per-mover check sees only the final position.
        let applied = store
            .set_positions(&[(1, 10.0, 20.0), (1, 50.0, 60.0)])
            .unwrap();
        assert_eq!(applied, vec![1], "a duplicate id is reported exactly once");
        let m = store.get(1).unwrap();
        assert_eq!((m.lat, m.lon), (50.0, 60.0));
    }

    #[test]
    fn set_positions_invalid_entry_rejects_whole_batch_atomically() {
        let mut store = MarkerStore::new();
        store.upsert_many([marker(1, "a"), marker(2, "b")]);
        let before = store.generation();

        // Second entry is invalid → the whole call errors, nothing is written.
        assert!(matches!(
            store.set_positions(&[(1, 10.0, 20.0), (2, 999.0, 0.0)]),
            Err(TileError::InvalidLatitude { .. })
        ));
        assert_eq!(store.generation(), before);
        // Marker 1 keeps its original (validated-at-construction) coordinate.
        let m = store.get(1).unwrap();
        assert_eq!((m.lat, m.lon), (53.9, 27.56));
    }

    #[test]
    fn set_positions_no_known_ids_does_not_bump() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));
        let before = store.generation();

        assert!(store.set_positions(&[(99, 1.0, 2.0)]).unwrap().is_empty());
        assert_eq!(store.generation(), before);
    }

    #[test]
    fn read_accessors_do_not_bump_generation() {
        let mut store = MarkerStore::new();
        store.upsert(marker(1, "a"));
        store.select(1);
        let before = store.generation();

        let _ = store.get(1);
        let _ = store.iter().count();
        let _ = store.len();
        let _ = store.is_empty();
        let _ = store.is_selected(1);
        let _ = store.selected_ids().count();
        let _ = store.generation();

        assert_eq!(store.generation(), before);
    }

    fn entry(z_index: i32, on_top: bool, lat: f64, id: MarkerId) -> StackingEntry {
        StackingEntry {
            z_index,
            on_top,
            opacity: 1.0,
            lat,
            id,
        }
    }

    fn ids(entries: &[StackingEntry]) -> Vec<MarkerId> {
        entries.iter().map(|entry| entry.id).collect()
    }

    #[test]
    fn stacking_order_is_deterministic_across_calls() {
        // Distinct-in-every-field markers plus a shuffled input order: two
        // independent sorts must agree (stable frame-to-frame).
        let make = || {
            vec![
                entry(0, false, 10.0, 4),
                entry(10, true, 50.0, 1),
                entry(0, true, 50.0, 3),
                entry(0, false, 60.0, 2),
                entry(10, false, 50.0, 5),
            ]
        };
        let first = stacking_order(make());
        let second = stacking_order(make());
        assert_eq!(first, second);
    }

    #[test]
    fn stacking_order_input_permutation_yields_same_output() {
        let base = vec![
            entry(0, false, 60.0, 2),
            entry(0, false, 10.0, 4),
            entry(0, true, 50.0, 3),
            entry(10, true, 50.0, 1),
        ];
        let mut shuffled = base.clone();
        shuffled.reverse();

        assert_eq!(stacking_order(base), stacking_order(shuffled));
    }

    #[test]
    fn pinned_sorts_after_non_pinned_peer_at_equal_z_and_lat() {
        // Equal z_index and latitude: the pinned/selected marker must draw last
        // (on top of) the non-pinned peer.
        let ordered = stacking_order([entry(0, true, 42.0, 1), entry(0, false, 42.0, 2)]);
        assert_eq!(ids(&ordered), vec![2, 1]);
    }

    #[test]
    fn higher_z_index_sorts_after_lower() {
        let ordered = stacking_order([
            entry(5, false, 10.0, 1),
            entry(0, false, 10.0, 2),
            entry(2, false, 10.0, 3),
        ]);
        assert_eq!(ids(&ordered), vec![2, 3, 1]);
    }

    #[test]
    fn descending_latitude_within_equal_z_and_pinned() {
        // Northern (higher latitude) draws first, southern (lower) draws on top.
        let ordered = stacking_order([
            entry(0, false, 10.0, 1),
            entry(0, false, 60.0, 2),
            entry(0, false, 35.0, 3),
        ]);
        assert_eq!(ids(&ordered), vec![2, 3, 1]);
    }

    #[test]
    fn equal_everything_falls_back_to_marker_id() {
        let ordered = stacking_order([
            entry(0, false, 42.0, 30),
            entry(0, false, 42.0, 10),
            entry(0, false, 42.0, 20),
        ]);
        assert_eq!(ids(&ordered), vec![10, 20, 30]);
    }

    #[test]
    fn reverse_iteration_yields_top_most_first() {
        // The hit-test contract: scanning the draw order in reverse returns the
        // visually top-most marker first.
        let ordered = stacking_order([
            entry(0, false, 60.0, 1),  // bottom (northern)
            entry(0, false, 10.0, 2),  // middle (southern)
            entry(10, false, 40.0, 3), // top (higher layer)
        ]);
        assert_eq!(ids(&ordered), vec![1, 2, 3]);

        let top_most = ordered.iter().rev().map(|entry| entry.id).next();
        assert_eq!(top_most, Some(3));
    }

    #[test]
    fn stacking_entry_new_folds_pinned_and_selection() {
        let mut opts = MarkerOptions {
            kind: "cafe".to_owned(),
            ..MarkerOptions::default()
        };
        opts.pinned = true;
        let pinned = Marker::new(1, GeoPoint::new(53.9, 27.56).unwrap(), opts).unwrap();
        let plain = marker(2, "shop");

        // pinned == true regardless of selection
        assert!(StackingEntry::new(&pinned, 0, 1.0, false).on_top);
        // selection alone flips on_top for a non-pinned marker
        assert!(StackingEntry::new(&plain, 0, 1.0, true).on_top);
        // neither pinned nor selected
        assert!(!StackingEntry::new(&plain, 0, 1.0, false).on_top);

        let e = StackingEntry::new(&plain, 7, 0.4, false);
        assert_eq!(e.z_index, 7);
        assert_eq!(e.opacity, 0.4);
        assert_eq!(e.id, 2);
        assert_eq!(e.lat, plain.lat);
    }
}
