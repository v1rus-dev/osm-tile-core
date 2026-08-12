//! Deterministic bench fixtures: the scripted camera path, the per-frame uniform,
//! the generated marker sets and the CPU clustering point fixtures.

use crate::marker_render::MarkerUniform;
use osm_renderer::{
    ClusterOptions, ClusterPoint, GeoPoint, LayerId, MapCamera, MapLayer, MapProjection, Marker,
    MarkerId, MarkerLayer, MarkerOptions, RenderState,
};

use super::config::{
    BOX_CENTER_LAT, BOX_CENTER_LON, CLUSTER_RADIUS_PX, DENSE_CELL_CAP, Distribution,
    PATH_PERIOD_FRAMES, VIEWPORT_H, VIEWPORT_W,
};

/// Install a single clustering-enabled marker layer (`MarkerFilter::All` default)
/// claiming `count` markers in `distribution` into `state`, clearing any prior
/// markers. Shared by [`MarkerBench::prepare_clustered`],
/// [`MarkerBench::prepare_position`], and [`CpuPositionBench`].
pub(super) fn install_clustered_markers(state: &mut RenderState, count: usize, distribution: Distribution) {
    state.markers_mut().clear();
    let mut layer = MarkerLayer::new(
        LayerId::new("cluster-bench").expect("static bench layer id is valid"),
        0,
    );
    layer.cluster = Some(ClusterOptions::default());
    let _ = state.layers_mut().add_or_replace(MapLayer::Marker(layer));
    if count > 0 {
        state
            .markers_mut()
            .upsert_many(generate_markers(count, distribution));
    }
}

/// Apply one deterministic drift step to the `movers` and commit it through the
/// **real** batch mutator `MarkerStore::set_positions` (one `generation` bump for
/// the whole slice — the exact coalescing the Conservative
/// `RenderCommand::SetMarkerPositions` handler relies on). Each mover steps by a
/// small fixed delta whose sign varies by id, so movers spread and some cross the
/// cluster radius over a run while staying within valid lat/lon; the CPU rebuild
/// cost is dominated by processing all N regardless of how far movers travel.
pub(super) fn apply_position_drift(state: &mut RenderState, movers: &[MarkerId]) {
    if movers.is_empty() {
        return;
    }
    // ~0.0001° ≈ 11 m at this latitude; a mover crosses a 60 px (~1.5 km @ z12)
    // cluster radius over ~130 frames, so real de-clustering happens across a run.
    const STEP_DEG: f64 = 0.0001;
    let mut batch: Vec<(MarkerId, f64, f64)> = Vec::with_capacity(movers.len());
    for &id in movers {
        if let Some(marker) = state.markers().get(id) {
            let dlat = if id % 2 == 0 { STEP_DEG } else { -STEP_DEG };
            let dlon = if id % 3 == 0 { STEP_DEG } else { -STEP_DEG };
            batch.push((id, marker.lat + dlat, marker.lon + dlon));
        }
    }
    // Best-effort partial success; one generation bump. Err only on invalid coords
    // (unreachable for these bounded deltas) — treated as a no-op for the bench.
    let _ = state.markers_mut().set_positions(&batch);
}

/// Scripted camera at frame `i`: a pan (circular), zoom (10..14), and continuous
/// bearing rotation (two turns per loop). Pure function of `i` so warm-up and
/// measured frames lie on the same continuous path.
pub(super) fn camera_at(i: u64) -> MapCamera {
    let t = (i % PATH_PERIOD_FRAMES) as f64 / PATH_PERIOD_FRAMES as f64;
    let angle = t * std::f64::consts::TAU;
    MapCamera {
        center_lat: BOX_CENTER_LAT + 0.02 * angle.sin(),
        center_lon: BOX_CENTER_LON + 0.02 * angle.cos(),
        // 10..14 — inside the local demo zoom range, markers stay on-screen.
        zoom: 12.0 + 2.0 * (angle * 0.5).sin(),
        bearing: (t * 720.0) % 360.0,
        pitch: 0.0,
    }
}

/// Build the per-frame marker uniform for `camera` (no content insets → focal is
/// the surface center). Mirrors `android_renderer::render_markers`' uniform
/// assembly; the rotation terms reproduce `ViewRotation::new` (see
/// [`view_rotation_terms`]). `origin_z0` is the instance buffer's floating-origin
/// reference `R`; the uniform carries `R − camera_center` (f64-computed).
pub(super) fn build_uniform(camera: MapCamera, origin_z0: (f64, f64)) -> MarkerUniform {
    let width = VIEWPORT_W as f32;
    let height = VIEWPORT_H as f32;
    let center_z0 = GeoPoint::new(camera.center_lat, camera.center_lon)
        .ok()
        .and_then(|center| {
            MapProjection::WebMercator
                .project_to_world_pixels(center, 0)
                .ok()
        })
        .unwrap_or((0.0, 0.0));
    let origin_minus_center = (origin_z0.0 - center_z0.0, origin_z0.1 - center_z0.1);
    // Zero insets: focal is the surface center → NDC (0, 0), px (w/2, h/2).
    let focal_ndc = (0.0_f32, 0.0_f32);
    let focal_px = (width * 0.5, height * 0.5);
    let rot = view_rotation_terms(camera.bearing_radians(), width, height);
    MarkerUniform {
        origin_minus_center: [origin_minus_center.0 as f32, origin_minus_center.1 as f32],
        focal_px: [focal_px.0, focal_px.1],
        viewport_px: [width, height],
        focal_ndc: [focal_ndc.0, focal_ndc.1],
        rot,
        scale: 2.0_f32.powf(camera.zoom as f32),
        zoom: camera.zoom as f32,
        _pad: [0.0, 0.0],
    }
}

/// The `ViewRotation` NDC linear terms `[a, b, d, e]` for a bearing — a numeric
/// copy of `android_renderer::ViewRotation::new` (which is private to that module).
/// The bench measures COST, not placement fidelity, so an exact match is not
/// load-bearing here; kept faithful anyway so a captured frame looks correct.
fn view_rotation_terms(bearing_rad: f64, width: f32, height: f32) -> [f32; 4] {
    if bearing_rad == 0.0 {
        return [1.0, 0.0, 0.0, 1.0];
    }
    let (sin, cos) = bearing_rad.sin_cos();
    let (sin, cos) = (sin as f32, cos as f32);
    [cos, -sin * (height / width), sin * (width / height), cos]
}

/// Generate `count` default-point markers as a near-square grid within the box for
/// `distribution` (centered on `BOX_CENTER`). Default `MarkerOptions` (full zoom
/// range, default point style), so every marker is drawn.
pub(super) fn generate_markers(count: usize, distribution: Distribution) -> Vec<Marker> {
    let half = distribution.half_deg();
    let cols = (count as f64).sqrt().ceil().max(1.0) as usize;
    let rows = count.div_ceil(cols).max(1);
    let mut markers = Vec::with_capacity(count);
    for index in 0..count {
        let col = index % cols;
        let row = index / cols;
        // Map grid cell to [-half, +half] around the box center.
        let fx = if cols > 1 {
            col as f64 / (cols - 1) as f64
        } else {
            0.5
        };
        let fy = if rows > 1 {
            row as f64 / (rows - 1) as f64
        } else {
            0.5
        };
        let lon = BOX_CENTER_LON + (fx * 2.0 - 1.0) * half;
        let lat = BOX_CENTER_LAT + (fy * 2.0 - 1.0) * half;
        let point = GeoPoint::new(lat, lon).expect("bench marker coords are valid");
        let marker = Marker::new(index as u64, point, MarkerOptions::default())
            .expect("default marker options are valid");
        markers.push(marker);
    }
    markers
}

// ---------------------------------------------------------------------------
// AC-18 clustering recompute bench — CPU fixtures + Phase-2 report section.
// ---------------------------------------------------------------------------

/// `splitmix64` — a tiny, dependency-free deterministic PRNG. Used to derive the
/// uniform fixture's positions from the point index (NO `rand` dependency, per
/// task constraints); the same seed always yields the same layout.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Which CPU clustering fixture a `cluster()` recompute is measured against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterFixture {
    /// Deterministic pseudo-random spread over a wide world-px area (~2 points
    /// per spatial-hash cell) — the realistic recompute workload.
    Uniform,
    /// Adversarial: a dense hotspot cell packed past `DENSE_CELL_CAP` (forces the
    /// cap fallback) plus a large grid at spacing 0.75·radius (many pairs straddle
    /// the radius → the greedy pairwise scans run under genuine pressure).
    AdversarialDense,
    /// Red-team worst case for the greedy pairwise scan: a block of MANY *adjacent*
    /// radius-sized cells, each packed just UNDER `DENSE_CELL_CAP` so the O(1)
    /// wholesale-bucket fast path never fires and every surviving seed scans a full
    /// 3×3 neighbourhood of ~9·245 candidates. See
    /// [`adjacent_dense_cluster_points`].
    AdjacentDenseGrid,
}

impl ClusterFixture {
    pub fn label(self) -> &'static str {
        match self {
            ClusterFixture::Uniform => "uniform",
            ClusterFixture::AdversarialDense => "dense",
            ClusterFixture::AdjacentDenseGrid => "adjacent-dense",
        }
    }

    /// Build `count` `ClusterPoint`s in world pixels directly (no projection).
    pub fn points(self, count: usize) -> Vec<ClusterPoint> {
        match self {
            ClusterFixture::Uniform => uniform_cluster_points(count),
            ClusterFixture::AdversarialDense => adversarial_dense_cluster_points(count),
            ClusterFixture::AdjacentDenseGrid => adjacent_dense_cluster_points(count),
        }
    }
}

/// Uniform (deterministic pseudo-random) spread of `count` clusterable points over
/// a square world-px area sized for ~2 points per `radius_px` cell — dense enough
/// to form real groups, sparse enough to exercise many spatial-hash cells.
pub fn uniform_cluster_points(count: usize) -> Vec<ClusterPoint> {
    if count == 0 {
        return Vec::new();
    }
    // area_side² / radius² cells, ~2 points/cell ⇒ side = sqrt(count/2)·radius.
    let side = (count as f64 / 2.0).max(1.0).sqrt() * CLUSTER_RADIUS_PX;
    let mut seed = 0xC0FF_EE00_u64 ^ (count as u64).wrapping_mul(0x9E37_79B9);
    (0..count)
        .map(|i| {
            let hx = splitmix64(&mut seed);
            let hy = splitmix64(&mut seed);
            let x = (hx as f64 / u64::MAX as f64) * side;
            let y = (hy as f64 / u64::MAX as f64) * side;
            ClusterPoint {
                id: i as MarkerId,
                world_px: (x, y),
                clusterable: true,
            }
        })
        .collect()
}

/// Adversarial-dense fixture (red-team, perf-critical). Two regions in ONE point
/// set so BOTH `Radial` hot paths run under pressure:
///
/// - **Dense hotspot** — `DENSE_CELL_CAP + 100` points packed into a single
///   `radius_px`-sized cell (spacing radius/20), so the cell's live count exceeds
///   the cap and the O(1) grid-bucket **cap fallback** fires (the safety valve
///   that guarantees the O(n) ceiling on a genuine hotspot).
/// - **Straddle grid** — the remaining points on a square grid at spacing
///   0.75·`radius_px`, placed far from the hotspot. At that spacing a seed's
///   radius-disc catches its immediate neighbours while diagonal pairs fall just
///   outside, so **many pairs straddle the radius** and the greedy pairwise scans
///   run at full 3×3-neighbourhood cost — the worst case for the pairwise path.
///
/// Note on the spec's "spacing 0.6–0.9·radius packed past DENSE_CELL_CAP": those
/// two clauses cannot co-hold in one cell — the spatial-hash cell IS `radius_px`
/// wide, so at 0.75·radius spacing a cell holds at most ~4 points, never >256.
/// The fixture therefore splits them: the hotspot region (tight spacing) trips the
/// cap, the straddle region (0.75·radius) drives the pairwise scans. Both branches
/// are exercised by one 1k / 10k recompute.
pub fn adversarial_dense_cluster_points(count: usize) -> Vec<ClusterPoint> {
    let mut points: Vec<ClusterPoint> = Vec::with_capacity(count);

    // Dense hotspot: > DENSE_CELL_CAP points inside a single (0,0) cell.
    let core = (DENSE_CELL_CAP + 100).min(count);
    let core_spacing = CLUSTER_RADIUS_PX / 20.0; // 3 px ⇒ 20 columns fit in a 60 px cell
    let core_cols = 20usize;
    for i in 0..core {
        let col = i % core_cols;
        let row = i / core_cols;
        // Offset by +1 px so every point stays strictly inside cell (0,0).
        let x = 1.0 + col as f64 * core_spacing;
        let y = 1.0 + row as f64 * core_spacing;
        points.push(ClusterPoint {
            id: i as MarkerId,
            world_px: (x, y),
            clusterable: true,
        });
    }

    // Straddle/pairwise grid for the remainder, offset far from the hotspot so it
    // occupies disjoint cells.
    let rest = count - core;
    if rest > 0 {
        let spacing = 0.75 * CLUSTER_RADIUS_PX; // 45 px
        let side = (rest as f64).sqrt().ceil().max(1.0) as usize;
        let (ox, oy) = (100_000.0_f64, 100_000.0_f64);
        for i in 0..rest {
            let col = i % side;
            let row = i / side;
            let x = ox + col as f64 * spacing;
            let y = oy + row as f64 * spacing;
            points.push(ClusterPoint {
                id: (core + i) as MarkerId,
                world_px: (x, y),
                clusterable: true,
            });
        }
    }

    points
}

/// Points per cell for [`adjacent_dense_cluster_points`] — just UNDER
/// `DENSE_CELL_CAP` (256) so the `> cap` wholesale-bucket fast path never triggers
/// and the cell is instead driven through the full greedy pairwise scan.
const ADJACENT_DENSE_PER_CELL: usize = 245;

/// Adjacent-dense worst-case fixture (red-team, `NEEDS-VERIFICATION`). Targets the
/// exact gap the single-hotspot `AdversarialDense` fixture leaves un-benched: MANY
/// *adjacent* spatial-hash cells each packed just under `DENSE_CELL_CAP`, so the
/// O(1) wholesale-bucket fast path does NOT fire for any of them, and every seed
/// that runs must iterate its full 3×3 neighbourhood — up to ~9·245 ≈ 2200
/// candidates. This maximises the greedy pairwise path's per-seed candidate scan
/// across the whole block (`AdversarialDense` has ONE over-cap cell that IS
/// wholesale-bucketed, surrounded by empty space, so its 3×3 scans stay cheap).
///
/// Layout: a √×√ block of adjacent `radius_px`-sized cells so every interior cell
/// has a fully-populated 3×3 neighbourhood; inside each cell the points sit on a
/// fine sub-grid (`sub × sub ≥ 245`, step `radius_px / (sub + 1)`) placed strictly
/// inside the cell, so `cell_of` maps every one of a cell's points to that single
/// cell and the live count lands at 245 (< 256 → fast path stays OFF).
///
/// Note on "points mutually > radius apart": that clause of the red-team scenario
/// is geometrically unrealisable *together with* near-cap density — a cell is only
/// `radius_px` wide, so 245 points inside it are necessarily mostly within radius of
/// one another (max in-cell separation is the diagonal ≈ 1.41·radius). Any two
/// *seeds* are provably > radius apart (an earlier seed absorbs every unassigned
/// point within radius), so dense cells force heavy collapse → few seeds. This
/// fixture therefore drives the *other* lever the concern names — maximal per-seed
/// 3×3 candidate iteration at just-under-cap density — which is the realisable worst
/// case for the pairwise scan.
pub fn adjacent_dense_cluster_points(count: usize) -> Vec<ClusterPoint> {
    if count == 0 {
        return Vec::new();
    }
    // √×√ block of adjacent cells so interior cells have full 3×3 neighbourhoods.
    let cells = count.div_ceil(ADJACENT_DENSE_PER_CELL);
    let block = (cells as f64).sqrt().ceil().max(1.0) as usize;
    // Sub-grid inside each cell: sub×sub ≥ PER_CELL slots (16×16 = 256 ≥ 245).
    let sub = (ADJACENT_DENSE_PER_CELL as f64).sqrt().ceil() as usize;
    // +1 in the denominator keeps every point strictly inside [0, radius_px) so it
    // stays in its own cell (no point lands on the cell boundary).
    let step = CLUSTER_RADIUS_PX / (sub as f64 + 1.0);

    let mut points = Vec::with_capacity(count);
    let mut id: MarkerId = 0;
    'outer: for cy in 0..block {
        for cx in 0..block {
            let cell_ox = cx as f64 * CLUSTER_RADIUS_PX;
            let cell_oy = cy as f64 * CLUSTER_RADIUS_PX;
            for k in 0..ADJACENT_DENSE_PER_CELL {
                if id as usize >= count {
                    break 'outer;
                }
                let sx = (k % sub) as f64;
                let sy = (k / sub) as f64;
                let x = cell_ox + (sx + 1.0) * step;
                let y = cell_oy + (sy + 1.0) * step;
                points.push(ClusterPoint {
                    id,
                    world_px: (x, y),
                    clusterable: true,
                });
                id += 1;
            }
        }
    }

    points
}
