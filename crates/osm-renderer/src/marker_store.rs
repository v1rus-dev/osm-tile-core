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
mod tests;
