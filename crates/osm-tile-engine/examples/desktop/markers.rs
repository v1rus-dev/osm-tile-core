//! Demo marker fixtures: the per-group spawn/layer config, the user-pin layer,
//! and the group lifecycle operations driven from the HUD.

use std::collections::BTreeSet;

use osm_renderer::{
    ClusterOptions, ClusterRadius, DefaultPointStyle, GeoPoint, LayerId, Marker, MarkerFilter,
    MarkerIcon, MarkerId, MarkerLayer, MarkerOptions, MarkerShape, RgbaColor,
};

use crate::app::DesktopMap;
use crate::config::MAX_MERCATOR_LAT;

// Cap on the number of independent marker groups the HUD exposes.
pub(crate) const MARKER_GROUP_CAP: usize = 8;

// Default fill colors cycled per group ordinal so freshly added groups read as
// visually distinct out of the box.
const MARKER_GROUP_COLORS: [[u8; 3]; 4] =
    [[66, 133, 244], [219, 68, 55], [15, 157, 88], [244, 180, 0]];

// Marker default-point size slider bounds (device px).
pub(crate) const MARKER_SIZE_RANGE: std::ops::RangeInclusive<f32> = 4.0..=48.0;
// Marker stroke-width slider bounds (device px).
pub(crate) const MARKER_STROKE_RANGE: std::ops::RangeInclusive<f32> = 0.0..=8.0;
// Per-marker zoom slider bounds (matches the tile pyramid; MarkerOptions accepts
// up to TileId::MAX_ZOOM = 30, but 22 covers every zoom the demo reaches).
pub(crate) const MARKER_ZOOM_MAX: u32 = 22;

// User-pins layer (long-press drop/remove). A dedicated layer + kind kept separate
// from the demo groups: its `ByKind(["pin"])` filter renders exactly the pins, never
// clusters them, and draws them above the group layers.
const PIN_LAYER_ID: &str = "user-pins";
const PIN_KIND: &str = "pin";
// z-index above every group layer (groups use z = ordinal, 1-based) so pins draw on top.
const PIN_LAYER_Z: i32 = 1_000;

/// How demo markers are scattered relative to the camera center.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum MarkerDistribution {
    /// A near-square grid (with light jitter) spanning roughly the viewport.
    Spread,
    /// A tight jittered blob around the center.
    Clustered,
}

/// One independent, named batch of demo markers with its own spawn config,
/// render layer, and live marker set. Groups are visually isolated: every marker
/// in a group is tagged `kind = name` and the group's `MarkerLayer` filters
/// `ByKind([name])`, so groups z-order, toggle, and fade independently (this is
/// what now drives the AC-27 z-order and AC-28 ByKind-filter demonstrations,
/// per-group).
#[derive(Debug, Clone)]
pub(crate) struct MarkerGroupConfig {
    /// Auto-assigned ("group-1", "group-2", …). Doubles as the render `LayerId`
    /// and the marker `kind` tag; not user-editable. Uniqueness is guaranteed by
    /// the monotonic ordinal it is minted from.
    pub(crate) name: String,
    // --- spawn config ---
    pub(crate) count: usize,
    pub(crate) distribution: MarkerDistribution,
    pub(crate) shape: MarkerShape,
    // sRGB fill color for the color picker ([r, g, b]); alpha is fixed opaque.
    pub(crate) color: [u8; 3],
    pub(crate) size_px: f32,
    pub(crate) stroke_px: f32,
    pub(crate) min_zoom: u32,
    pub(crate) max_zoom: u32,
    // --- layer config ---
    pub(crate) visible: bool,
    pub(crate) opacity: f32,
    pub(crate) z_index: i32,
    // Clustering (AC-14/AC-16 visual check): when enabled the group's layer carries
    // `cluster: Some(ClusterOptions{ radius_px, .. })`, collapsing nearby markers to
    // one cluster representative; disabled ⇒ `cluster: None` (every marker drawn).
    pub(crate) cluster_enabled: bool,
    pub(crate) cluster_radius_px: f64,
    // --- runtime state ---
    // The group's currently-live markers: the source of truth for its positions
    // and ids. Operations on OTHER groups never recompute these against the
    // current camera, so previously-spawned groups keep their world position and
    // ids intact.
    pub(crate) spawned: Vec<Marker>,
}

impl MarkerGroupConfig {
    // Sensible defaults for a freshly added group; `ordinal` drives the name, the
    // z-index, and the cycled default color.
    pub(crate) fn new(ordinal: usize) -> Self {
        Self {
            name: format!("group-{ordinal}"),
            count: 100,
            distribution: MarkerDistribution::Spread,
            shape: MarkerShape::Circle,
            color: MARKER_GROUP_COLORS[(ordinal - 1) % MARKER_GROUP_COLORS.len()],
            size_px: 16.0,
            stroke_px: 2.0,
            min_zoom: 0,
            max_zoom: MARKER_ZOOM_MAX,
            visible: true,
            opacity: 1.0,
            z_index: ordinal as i32,
            cluster_enabled: false,
            cluster_radius_px: 60.0,
            spawned: Vec::new(),
        }
    }

    // Build this group's render layer. The id is the group name and the filter is
    // `ByKind([name])`, so the layer renders exactly this group's markers (every
    // one is tagged `kind = name`) — visually isolating and independently
    // z-ordering the group.
    fn to_layer(&self) -> Option<MarkerLayer> {
        let layer_id = match LayerId::new(self.name.clone()) {
            Ok(id) => id,
            Err(error) => {
                log::warn!("invalid marker layer id {:?}: {error}", self.name);
                return None;
            }
        };
        let mut layer = MarkerLayer::new(layer_id, self.z_index);
        layer.common.visible = self.visible;
        layer.common.opacity = self.opacity;
        layer.filter = MarkerFilter::ByKind(BTreeSet::from([self.name.clone()]));
        // Clustering toggle (AC-14/AC-16 visual check). `max_zoom` is lifted to the
        // demo's zoom ceiling so the collapse stays visible across the whole range.
        if self.cluster_enabled {
            layer.cluster = Some(ClusterOptions {
                radius: ClusterRadius::Pixels(self.cluster_radius_px as f32),
                max_zoom: MARKER_ZOOM_MAX,
                ..ClusterOptions::default()
            });
        }
        Some(layer)
    }
}

/// A per-group button press, deferred out of the egui `iter_mut` loop so the
/// group vec can be borrowed mutably for the widgets and then mutated by the
/// action handlers afterwards.
pub(crate) enum GroupAction {
    Respawn(usize),
    Spam(usize),
    Clear(usize),
    Remove(usize),
}

impl DesktopMap {
    // Whether `id` is one of the user-dropped pins (vs a group marker).
    pub(crate) fn is_user_pin(&self, id: MarkerId) -> bool {
        self.user_pins.iter().any(|marker| marker.id == id)
    }

    // Drop a user pin at `geo`: build a distinct-styled `kind = "pin"` marker with a
    // fresh id, upsert it (renders immediately under the pins layer) and track it in
    // `user_pins` (so `rebuild_all_markers` preserves it). Returns the new id, or
    // `None` if the marker fails to build (logged, never panics).
    pub(crate) fn drop_pin(&mut self, geo: GeoPoint) -> Option<MarkerId> {
        let id = self.next_marker_id;
        self.next_marker_id += 1;
        // Distinct look vs the demo groups: a magenta pin with a white stroke.
        let style = DefaultPointStyle {
            shape: MarkerShape::Pin,
            color: RgbaColor([230, 30, 120, 255]),
            size_px: 24.0,
            stroke_width_px: 2.0,
            stroke_color: RgbaColor::WHITE,
        };
        let options = MarkerOptions {
            kind: PIN_KIND.to_owned(),
            icon: MarkerIcon::Default(style),
            min_zoom: 0,
            max_zoom: MARKER_ZOOM_MAX,
            ..MarkerOptions::default()
        };
        let marker = match Marker::new(id, geo, options) {
            Ok(marker) => marker,
            Err(error) => {
                log::warn!("failed to build pin {id}: {error}");
                return None;
            }
        };
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.upsert_markers(vec![marker.clone()]);
        }
        self.user_pins.push(marker);
        Some(id)
    }

    // Remove a user pin by id from both the tracking collection and the store.
    pub(crate) fn remove_pin(&mut self, id: MarkerId) {
        self.user_pins.retain(|marker| marker.id != id);
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.remove_marker(id);
        }
    }

    // Build a batch of `count` markers for group `group_index` at the CURRENT
    // camera center. Fresh ids are allocated from `next_marker_id` (never reused),
    // each marker is tagged `kind = group.name` and carries the group's
    // default-point style and zoom range. Placement reuses the Spread/Clustered
    // math; jitter is seeded from the marker's global id so a given marker always
    // lands in the same spot regardless of which batch built it.
    fn build_group_batch(&mut self, group_index: usize) -> Vec<Marker> {
        // Copy the config out first: the immutable borrow of `self.marker_groups`
        // must end before the loop mutates `self.next_marker_id`.
        let group = &self.marker_groups[group_index];
        let count = group.count;
        if count == 0 {
            return Vec::new();
        }
        let kind = group.name.clone();
        let distribution = group.distribution;
        let [r, g, b] = group.color;
        let style = DefaultPointStyle {
            shape: group.shape,
            color: RgbaColor([r, g, b, 255]),
            size_px: group.size_px,
            stroke_width_px: group.stroke_px,
            stroke_color: RgbaColor::WHITE,
        };
        // The zoom sliders keep min <= max, but clamp defensively so a bad pair
        // never makes Marker::new reject every marker.
        let min_zoom = group.min_zoom.min(group.max_zoom);
        let max_zoom = group.max_zoom.max(group.min_zoom);
        let center_lat = self.center_lat;
        let center_lon = self.center_lon;

        // Half-extent (deg) sized so a grid roughly fills the viewport at the
        // current zoom; the cluster uses a small fraction of it.
        let viewport_half_deg = (720.0 / 2_f64.powf(self.zoom)).clamp(0.01, 80.0);
        let half_deg = match distribution {
            MarkerDistribution::Spread => viewport_half_deg,
            MarkerDistribution::Clustered => viewport_half_deg * 0.05,
        };

        let cols = (count as f64).sqrt().ceil().max(1.0) as usize;
        let rows = count.div_ceil(cols).max(1);
        let mut markers = Vec::with_capacity(count);
        for index in 0..count {
            // Allocate a fresh global id for this marker; seed jitter from it so
            // placement is deterministic per marker across batches.
            let id = self.next_marker_id;
            self.next_marker_id += 1;
            let (fx, fy) = match distribution {
                MarkerDistribution::Spread => {
                    let col = index % cols;
                    let row = index / cols;
                    let base_x = if cols > 1 {
                        col as f64 / (cols - 1) as f64
                    } else {
                        0.5
                    };
                    let base_y = if rows > 1 {
                        row as f64 / (rows - 1) as f64
                    } else {
                        0.5
                    };
                    // Jitter under half a grid cell so overlaps read as a scatter,
                    // not a rigid lattice.
                    let jx = jitter(id * 2) / (2.0 * cols as f64);
                    let jy = jitter(id * 2 + 1) / (2.0 * rows as f64);
                    (base_x + jx, base_y + jy)
                }
                MarkerDistribution::Clustered => {
                    (0.5 + jitter(id * 2) * 0.5, 0.5 + jitter(id * 2 + 1) * 0.5)
                }
            };
            let lon = (center_lon + (fx * 2.0 - 1.0) * half_deg).clamp(-180.0, 180.0);
            let lat = (center_lat + (fy * 2.0 - 1.0) * half_deg)
                .clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
            let point = match GeoPoint::new(lat, lon) {
                Ok(point) => point,
                Err(error) => {
                    log::warn!("skipping marker {id}: {error}");
                    continue;
                }
            };
            let options = MarkerOptions {
                kind: kind.clone(),
                icon: MarkerIcon::Default(style),
                min_zoom,
                max_zoom,
                ..MarkerOptions::default()
            };
            match Marker::new(id, point, options) {
                Ok(marker) => markers.push(marker),
                Err(error) => log::warn!("skipping marker {id}: {error}"),
            }
        }
        markers
    }

    // Clear the store and re-upsert every group's live markers. Required for any
    // operation that removes or shrinks the set: `upsert_markers` only
    // inserts/replaces and can never shrink, so stale ids would linger unless we
    // clear first (the same reason the old single-group respawn cleared first).
    fn rebuild_all_markers(&self) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        renderer.clear_markers();
        // Groups + user pins go through the SAME store, so both must be re-upserted
        // here — otherwise a rebuild (zoom/cluster change, group respawn) would erase
        // the pins. This is the anti-clobber fix for long-press-dropped pins.
        let all: Vec<Marker> = self
            .marker_groups
            .iter()
            .flat_map(|group| group.spawned.iter().cloned())
            .chain(self.user_pins.iter().cloned())
            .collect();
        renderer.upsert_markers(all);
    }

    // Push every group's marker layer plus the user-pins layer to the renderer.
    // `set_marker_layer` is add-or-replace (matched by LayerId), so re-sending is
    // idempotent.
    pub(crate) fn sync_marker_layers(&self) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        for group in &self.marker_groups {
            if let Some(layer) = group.to_layer() {
                renderer.set_marker_layer(layer);
            }
        }
        if let Some(layer) = Self::pins_layer() {
            renderer.set_marker_layer(layer);
        }
    }

    // The dedicated user-pins layer: `ByKind(["pin"])` so it renders exactly the
    // long-press pins, no clustering (pins stay individual), z above the groups. Pins
    // carry their own distinct point style on each Marker (built in `drop_pin`).
    fn pins_layer() -> Option<MarkerLayer> {
        let layer_id = match LayerId::new(PIN_LAYER_ID) {
            Ok(id) => id,
            Err(error) => {
                log::warn!("invalid pins layer id: {error}");
                return None;
            }
        };
        let mut layer = MarkerLayer::new(layer_id, PIN_LAYER_Z);
        layer.filter = MarkerFilter::ByKind(BTreeSet::from([PIN_KIND.to_owned()]));
        // No `layer.cluster` set → pins are never clustered.
        Some(layer)
    }

    // Spawn / respawn one group: a fresh batch at the current camera replaces its
    // live set. Respawn may shrink, so the store must be rebuilt (clear + upsert).
    pub(crate) fn respawn_group(&mut self, group_index: usize) {
        let batch = self.build_group_batch(group_index);
        log::info!(
            "respawning group {:?}: {} marker(s) ({:?})",
            self.marker_groups[group_index].name,
            batch.len(),
            self.marker_groups[group_index].distribution
        );
        self.marker_groups[group_index].spawned = batch;
        self.sync_marker_layers();
        self.rebuild_all_markers();
    }

    // Spam: append another batch of `count` markers at the current camera with
    // fresh ids. Pure add (no clear), so repeated clicks accumulate cheaply.
    pub(crate) fn spam_group(&mut self, group_index: usize) {
        let batch = self.build_group_batch(group_index);
        if batch.is_empty() {
            return;
        }
        log::info!(
            "spamming group {:?}: +{} marker(s)",
            self.marker_groups[group_index].name,
            batch.len()
        );
        if let Some(renderer) = self.renderer.as_ref() {
            renderer.upsert_markers(batch.clone());
        }
        self.marker_groups[group_index].spawned.extend(batch);
    }

    // Clear one group's markers but keep its row and layer so it can be respawned.
    pub(crate) fn clear_group(&mut self, group_index: usize) {
        self.marker_groups[group_index].spawned.clear();
        self.rebuild_all_markers();
    }

    // Remove a group entirely. Its layer lingers in the renderer (the facade has
    // no remove-layer), but it now matches no markers so it renders nothing —
    // acceptable for this debug tool.
    pub(crate) fn remove_group(&mut self, group_index: usize) {
        self.marker_groups.remove(group_index);
        self.rebuild_all_markers();
    }

    // Rebuild every group's batch at the current camera and re-sync layers.
    pub(crate) fn respawn_all_groups(&mut self) {
        for index in 0..self.marker_groups.len() {
            let batch = self.build_group_batch(index);
            self.marker_groups[index].spawned = batch;
        }
        log::info!("respawning all {} group(s)", self.marker_groups.len());
        self.sync_marker_layers();
        self.rebuild_all_markers();
    }

    // Clear every group's markers (keeps the group rows and their layers). User pins
    // are NOT a group, so they survive — rebuild from the (now empty) groups + pins.
    pub(crate) fn clear_all_groups(&mut self) {
        for group in &mut self.marker_groups {
            group.spawned.clear();
        }
        self.rebuild_all_markers();
    }

    // Add a new group with an auto name from `next_group_ordinal` and register
    // its (empty) layer so it is immediately controllable.
    pub(crate) fn add_group(&mut self) {
        let ordinal = self.next_group_ordinal;
        self.next_group_ordinal += 1;
        self.marker_groups.push(MarkerGroupConfig::new(ordinal));
        self.sync_marker_layers();
    }
}

// --- Marker demo helpers -------------------------------------------------
// Placement, spawning, and layer wiring live on `DesktopMap` (they read the HUD
// control state); these free helpers are the stateless bits.

// Parse MARKER_COUNT; `None` (unset / invalid / 0) means the demo starts off.
// Used only to seed the initial marker count — the HUD slider takes over after.
pub(crate) fn marker_demo_count() -> Option<usize> {
    std::env::var("MARKER_COUNT")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
}

// Deterministic pseudo-random jitter in [-1.0, 1.0) from a seed — a SplitMix64
// finalizer, so the demo needs no rng dependency and a given index always lands
// in the same spot for a given config.
fn jitter(seed: u64) -> f64 {
    let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Top 32 bits -> [0, 1) -> [-1, 1).
    ((z >> 32) as f64 / (u32::MAX as f64 + 1.0)) * 2.0 - 1.0
}
