//! Instanced marker pipeline + WGSL (Phase 0: procedural SDF default points).
//!
//! One unit-quad vertex buffer (`step_mode Vertex`) + a per-instance buffer
//! (`step_mode Instance`) drive a single `draw_indexed(0..6, 0, 0..N)` — the
//! codebase's first instanced draw (AC-2). The vertex shader applies the per-frame
//! camera transform from raw scalars in a small uniform, so a camera-only move is
//! one uniform write with zero CPU instance work (AC-25); the instance buffer is
//! rebuilt only when the marker set/selection/layer changes.
//!
//! The fragment shader draws the [`DefaultPointStyle`] with a procedural SDF
//! (shape/color/size/stroke, antialiased, premultiplied alpha) — no atlas, no
//! rasterizer (AC-7).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use super::HitModelSnapshot;
use osm_core::meters_per_pixel;
use osm_renderer::{
    ClusterAnimationConfig, ClusterOptions, ClusterParams, ClusterPoint, ClusterRadius,
    ClusterStyle, DefaultPointStyle, GroupSnapshot, LayerGrouping, MapLayer, MapProjection, Marker,
    MarkerIcon, MarkerId, MarkerLayer, MarkerShape, MarkerStore, RenderState, RgbaColor,
    StackingEntry, TileId, cluster, cluster_centroid, stacking_cmp, topology_fingerprint,
};

/// Reinterpret a slice of plain `Copy`, `#[repr(C)]` data as raw bytes for
/// `queue.write_buffer`. Mirrors `android_renderer::bytes_of` (kept local so this
/// module stays self-contained).
fn as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    // SAFETY: `T` is `#[repr(C)]` plain-old-data (f32/u32 fields only), so every
    // byte of its layout is initialized and valid to read as `u8`.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

/// Create an immutable GPU buffer initialized with `bytes` via `mapped_at_creation`
/// (no queue / no `util::DeviceExt` needed) — used for the static quad + index
/// buffers.
fn create_init_buffer(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage,
        mapped_at_creation: true,
    });
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .expect("freshly mapped buffer slice")
        .copy_from_slice(bytes);
    buffer.unmap();
    buffer
}

/// One marker as a per-instance GPU record (`step_mode Instance`).
///
/// # Position storage — the floating-origin f32-precision scheme (plan §Decisions)
///
/// `rel_offset_z0` is the marker's Web-Mercator world-pixel position at the
/// **zoom-0 reference space** (`project_to_world_pixels(point, 0)`) **minus a
/// per-buffer reference origin `R`** (also in z0 space), the subtraction done in
/// `f64` on the CPU before the small residual is cast to `f32`. `R` is re-based to
/// the camera center whenever the instance buffer is rebuilt, so a marker near the
/// camera has `rel_offset_z0 ≈ 0` — an `f32` holds it to ~1e-7 z0-unit precision
/// regardless of the marker's absolute longitude.
///
/// This is what actually fixes AC-3 at high zoom. Storing the *absolute* z0
/// position (magnitude up to 256) and subtracting the camera center **in the
/// shader** loses bits to catastrophic cancellation: two near-equal ~150-magnitude
/// `f32` values differ in their low mantissa bits, and the `· 2^zoom` scale
/// amplifies that error to whole pixels above ~z16 (f32 relative precision is
/// scale-invariant, so z0 storage does NOT help). Splitting the subtraction into
/// two small operands computed in f64 — `rel_offset_z0 = world − R` here and
/// `origin_minus_center = R − camera_center` in the uniform — keeps both f32
/// operands tiny, so their sum (`= world − camera_center`, the same value as
/// before) is precise. See [`MarkerUniform::origin_minus_center`] and the shader.
///
/// # Layout
///
/// `#[repr(C)]`, tightly packed (every field is 4-byte aligned in declaration
/// order), so the [`MARKER_INSTANCE_ATTRS`] `vertex_attr_array!` offsets (which sum
/// the preceding formats' sizes) line up 1:1 with the field offsets. Colors are
/// `[f32; 4]` (converted from `RgbaColor` u8 on the CPU) for shader simplicity —
/// no in-shader `unpack4x8unorm`. `shape` is the [`MarkerShape`] discriminant
/// (`Circle=0, Square=1, Triangle=2, Pin=3`, see [`shape_to_u32`]). Size is asserted
/// against [`MARKER_INSTANCE_SIZE`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MarkerInstance {
    /// Web-Mercator world pixels at zoom 0, **relative to the buffer's reference
    /// origin `R`** (`world_z0 − R`, computed in f64 then cast to f32 — small, so
    /// f32-precise). Offset 0.
    pub rel_offset_z0: [f32; 2],
    /// Marker box extent in device px. Offset 8.
    pub size_px: f32,
    /// Per-marker screen-space rotation in radians (billboard heading). Offset 12.
    pub screen_rotation: f32,
    /// Fill color, straight (non-premultiplied) RGBA in `0..=1`. Offset 16.
    pub color: [f32; 4],
    /// Stroke color, straight RGBA in `0..=1`. Offset 32.
    pub stroke_color: [f32; 4],
    /// Normalized anchor `[x, y]` in `[0,1]²` — the point that touches the geo
    /// coordinate. Offset 48.
    pub anchor_norm: [f32; 2],
    /// Screen-space pixel offset `[dx, dy]` applied after anchoring. Offset 56.
    pub pixel_offset: [f32; 2],
    /// Stroke width in device px (`0.0` = no stroke). Offset 64.
    pub stroke_width_px: f32,
    /// Combined layer/animation alpha in `0..=1`. Offset 68.
    pub alpha: f32,
    /// First visible snapped zoom (inclusive), as f32. Offset 72.
    pub min_zoom: f32,
    /// Last visible snapped zoom (inclusive), as f32. Offset 76.
    pub max_zoom: f32,
    /// [`MarkerShape`] discriminant (see [`shape_to_u32`]). Offset 80.
    pub shape: u32,
    /// Padding to a 16-byte multiple (96); never read by the shader. Offset 84.
    pub _pad: [u32; 3],
}

/// Byte size of one [`MarkerInstance`] — the instance-buffer stride.
pub(crate) const MARKER_INSTANCE_SIZE: usize = 96;
const _: () = assert!(std::mem::size_of::<MarkerInstance>() == MARKER_INSTANCE_SIZE);

/// Identity that owns one final buffer slot (a post-AC-29-sort instance index).
///
/// The engine builds its tweenable `HashMap<MarkerId, u32>` slot map from
/// [`SlotOwner::Marker`] entries only, so synthetic cluster representatives are
/// excluded **by construction** (arch n-1): a member's real id never resolves to a
/// rep's slot, and a rep's slot is never a per-frame tween target while the group is
/// collapsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotOwner {
    /// A real store marker (a singleton or non-clustered marker), keyed by its id.
    Marker(MarkerId),
    /// A synthetic cluster representative, keyed by its members' `min` id.
    Rep(MarkerId),
}

/// Return value of [`build_marker_instances`]: the AC-29-ordered instance buffer, the
/// per-slot owner tags (SAME order, index-aligned with `instances`), and — only when
/// cluster animations are enabled — the per-layer multi-member grouping snapshot the
/// transition-diff consumes.
///
/// `groupings` is `Some(..)` iff the passed [`ClusterAnimationConfig::enabled`] is
/// `true`; on the disabled (common) path it is `None` and no snapshot is built, so
/// the rebuild stays exactly its pre-Phase-C cost.
pub(crate) struct MarkerBuildOutput {
    pub instances: Vec<MarkerInstance>,
    pub slots: Vec<SlotOwner>,
    pub groupings: Option<Vec<LayerGrouping>>,
    /// Owned, GPU-free snapshot of the individual markers + cluster representatives
    /// this rebuild placed — captured at the SAME emission points as `instances`, so
    /// it mirrors the exact render grouping. Published cross-thread and fed to the
    /// pure `osm_renderer::hit_test` (see [`HitModelSnapshot`]). Unconditional (unlike
    /// `groupings`): hit-testing does not depend on the animation config.
    pub hit_model: HitModelSnapshot,
}

/// Per-instance vertex attributes (`step_mode Instance`), locations `1..=12`
/// (location `0` is the unit-quad corner). Tightly-packed offsets match the
/// `#[repr(C)]` field offsets of [`MarkerInstance`].
const MARKER_INSTANCE_ATTRS: [wgpu::VertexAttribute; 12] = wgpu::vertex_attr_array![
    1 => Float32x2, // rel_offset_z0  @ 0
    2 => Float32,   // size_px        @ 8
    3 => Float32,   // screen_rotation@ 12
    4 => Float32x4, // color          @ 16
    5 => Float32x4, // stroke_color   @ 32
    6 => Float32x2, // anchor_norm    @ 48
    7 => Float32x2, // pixel_offset   @ 56
    8 => Float32,   // stroke_width_px@ 64
    9 => Float32,   // alpha          @ 68
    10 => Float32,  // min_zoom       @ 72
    11 => Float32,  // max_zoom       @ 76
    12 => Uint32,   // shape          @ 80
];

/// Unit-quad corner attribute (`step_mode Vertex`), location `0`.
const MARKER_QUAD_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];

/// Unit-quad corners in `[0,1]²` (top-left origin, matching screen px). The vertex
/// shader offsets each corner by `(corner − anchor_norm) · size_px`, so the
/// `anchor_norm` point lands on the geo coordinate.
const MARKER_QUAD_VERTICES: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
/// Two triangles for the quad (no back-face culling, so winding is irrelevant).
const MARKER_QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

/// Per-frame camera uniform (std140-compatible `#[repr(C)]`, 64 bytes).
///
/// All rotation math reuses the engine's `ViewRotation` terms (`rot = [a, b, d,
/// e]`), applied in NDC about `focal_ndc` exactly as the tile/vector path does —
/// one rotation implementation, guaranteed to match `project_geo_to_screen`
/// (verified by the pure↔`ViewRotation` equivalence test).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MarkerUniform {
    /// `R − camera_center` in the zoom-0 world-pixel space, computed in f64 on the
    /// CPU each frame and cast to f32 — the floating-origin residual (`R` is the
    /// instance buffer's reference origin, kept near the camera, so this stays
    /// small and f32-precise). The shader adds it to each instance's
    /// `rel_offset_z0` so the sum equals `world_z0 − camera_center` without the
    /// catastrophic cancellation of an in-shader absolute subtraction. Offset 0.
    pub origin_minus_center: [f32; 2],
    /// Focal point in physical px (visible-region center). Offset 8.
    pub focal_px: [f32; 2],
    /// Viewport size in physical px. Offset 16.
    pub viewport_px: [f32; 2],
    /// Focal point in NDC — the rotation pivot. Offset 24.
    pub focal_ndc: [f32; 2],
    /// `ViewRotation` linear terms `[a, b, d, e]`. Offset 32 (vec4, 16-aligned).
    pub rot: [f32; 4],
    /// `2^camera.zoom` — the continuous-zoom world→screen scale. Offset 48.
    pub scale: f32,
    /// Continuous camera zoom; the shader snaps it (`floor`) for AC-5 gating.
    /// Offset 52.
    pub zoom: f32,
    /// Padding to 16-byte alignment. Offset 56..64.
    pub _pad: [f32; 2],
}

/// Byte size of the per-frame uniform.
pub(crate) const MARKER_UNIFORM_SIZE: u64 = 64;
const _: () = assert!(std::mem::size_of::<MarkerUniform>() as u64 == MARKER_UNIFORM_SIZE);

/// [`MarkerShape`] → shader discriminant. Kept in lockstep with the fragment
/// shader's `switch` (`Circle=0, Square=1, Triangle=2, Pin=3`).
pub(crate) fn shape_to_u32(shape: MarkerShape) -> u32 {
    match shape {
        MarkerShape::Circle => 0,
        MarkerShape::Square => 1,
        MarkerShape::Triangle => 2,
        MarkerShape::Pin => 3,
    }
}

fn rgba_to_f32(color: RgbaColor) -> [f32; 4] {
    let [r, g, b, a] = color.0;
    [
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    ]
}

/// Whether the "icons are Phase 1" fallback warning has already been logged, so it
/// fires at most once (never invisible, never a panic — spec runtime-asset policy).
static ICON_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

fn warn_icon_fallback_once() {
    if !ICON_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
        log::warn!(
            "marker icon (IconId) is not supported in Phase 0 (no atlas yet); \
             rendering the default-point style instead"
        );
    }
}

/// Build one [`MarkerInstance`] for a marker under the given layer opacity, or
/// `None` if its geo position cannot be projected (already validated, so this is
/// defensive). A `MarkerIcon::Icon` falls back to the default-point style + a
/// once-only warning (AC-7 / runtime-asset policy).
///
/// `origin_z0` is the buffer's floating-origin reference `R` (z0 world pixels);
/// the stored `rel_offset_z0 = world_z0 − R` is computed here in **f64**, so only
/// the small residual is cast to f32 (see [`MarkerInstance`] for why).
fn marker_to_instance(
    marker: &Marker,
    layer_opacity: f32,
    origin_z0: (f64, f64),
) -> Option<MarkerInstance> {
    let world_z0 = MapProjection::WebMercator
        .project_to_world_pixels(marker.point(), 0)
        .ok()?;
    Some(instance_from_z0(marker, world_z0, layer_opacity, origin_z0))
}

/// Build one [`MarkerInstance`] from a marker and its **precomputed** z0 world-pixel
/// position (`project_to_world_pixels(marker.point(), 0)`). Factored out of
/// [`marker_to_instance`] so the clustering singleton path can reuse a z0 it already
/// projected instead of re-projecting the same marker (a WebMercator projection per
/// singleton). The `Icon`→default-point fallback + once-only warning live here so
/// both callers share them.
fn instance_from_z0(
    marker: &Marker,
    world_z0: (f64, f64),
    layer_opacity: f32,
    origin_z0: (f64, f64),
) -> MarkerInstance {
    let style = match marker.options.icon {
        MarkerIcon::Default(style) => style,
        MarkerIcon::Icon(_) => {
            warn_icon_fallback_once();
            DefaultPointStyle::default()
        }
    };
    let anchor = marker.options.anchor;
    MarkerInstance {
        // f64 subtraction; only the small residual is cast to f32 (avoids the
        // shader-side catastrophic cancellation that broke AC-3 above ~z16).
        rel_offset_z0: [
            (world_z0.0 - origin_z0.0) as f32,
            (world_z0.1 - origin_z0.1) as f32,
        ],
        size_px: style.size_px,
        screen_rotation: marker.options.screen_rotation,
        color: rgba_to_f32(style.color),
        stroke_color: rgba_to_f32(style.stroke_color),
        anchor_norm: anchor.resolve(),
        pixel_offset: anchor.pixel_offset,
        stroke_width_px: style.stroke_width_px,
        alpha: layer_opacity,
        min_zoom: marker.options.min_zoom as f32,
        max_zoom: marker.options.max_zoom as f32,
        shape: shape_to_u32(style.shape),
        _pad: [0, 0, 0],
    }
}

/// Build the marker instance list from the shared [`MarkerStore`], resolving the
/// markers × marker-layers assignment and emitting the instances in AC-29
/// stacking order (later instances paint on top).
///
/// **markers × layers — first-match-wins (plan §Decisions, AC-2 vs AC-27).** Each
/// marker is assigned to at most ONE marker layer, so exactly one instance is
/// emitted per drawn marker and the pass keeps its single `draw_indexed` (AC-2).
/// The marker layers are walked in the stack's z-order (`LayerStack::layers()` is
/// already sorted ascending by `z_index`, lower first); a marker is claimed by the
/// FIRST layer in that order whose gating accepts it — i.e. the lowest-`z_index`
/// accepting layer wins. Layer-level **gating** is `visible` AND the snapped zoom
/// within the layer's `[min_zoom, max_zoom]` AND `filter.matches(kind, zoom)`. A
/// marker accepted by no layer is not drawn. The claiming layer's `opacity` becomes
/// the instance `alpha` and its `z_index` feeds the AC-29 stacking key (so layers
/// with a higher `z_index` paint on top — AC-27).
///
/// **No marker layers ⇒ implicit default layer.** With no `MarkerLayer` in the
/// stack, every stored marker is drawn under an implicit default layer (`z_index`
/// 0, opacity 1.0, filter `All`). This is the least-surprising fallback: a consumer
/// that only `upsert`s markers without registering a `MarkerLayer` still sees them
/// (and it preserves T-9's original single-default-layer behavior + tests).
///
/// **Clustering (AC-14/16).** A claiming layer with `cluster: Some(opts)` AND
/// `snapped_zoom <= opts.max_zoom` collapses its clusterable claimed markers
/// (`clusterable && !pinned && !selected`) that fall within `radius_px` (world-px
/// at the snapped zoom) into ONE cluster-representative instance per group, styled
/// from `cluster_style` (see [`push_clustered_layer`]). A layer with `cluster:
/// None`, or a snapped zoom past `opts.max_zoom`, renders every claimed marker
/// individually. Both real markers and cluster reps flow through the same
/// `(StackingEntry, MarkerInstance)` pair list, so the pass keeps its single
/// `draw_indexed` — a cluster rep is just one more instance in the buffer.
///
/// **AC-25 note — the snapped zoom is sampled at rebuild time, not per frame.**
/// Layer-level gating (including a `ByZoom` filter or the layer zoom range) is
/// resolved on the CPU only when the instance buffer is rebuilt, which happens
/// solely on a marker/layer change (`markers_dirty`). A camera-only zoom does NOT
/// reach this function, so it never triggers a rebuild — precise per-marker
/// `[min_zoom, max_zoom]` visibility is handled in the shader (T-9) instead.
///
/// `origin_z0` is the floating-origin reference `R` (z0 world pixels) the caller
/// re-based to the camera center for this rebuild; every instance stores its
/// position relative to it (see [`MarkerInstance`]).
///
/// [`MarkerStore`]: osm_renderer::MarkerStore
pub(crate) fn build_marker_instances(
    state: &RenderState,
    origin_z0: (f64, f64),
    anim_config: &ClusterAnimationConfig,
) -> MarkerBuildOutput {
    const DEFAULT_LAYER_Z: i32 = 0;
    const DEFAULT_LAYER_OPACITY: f32 = 1.0;

    let store = state.markers();
    // Snapped (floor + clamped) integer zoom — matches the shader's AC-5 gate and
    // `MarkerFilter::matches`' `zoom` argument. See the AC-25 note above.
    let snapped_zoom = state.camera().lower_tile_zoom();
    // One reference latitude per layer set (the viewport/layer center) drives any
    // meters→px cluster-radius conversion — screen-consistent, not geodesic (AC-7).
    let focal_lat = state.camera().center_lat;

    // Marker layers in ascending-`z_index` order (first-match-wins walks this).
    let marker_layers: Vec<&MarkerLayer> = state
        .layers()
        .layers()
        .iter()
        .filter_map(|layer| match layer {
            MapLayer::Marker(marker_layer) => Some(marker_layer),
            _ => None,
        })
        .collect();

    // Each renderable — a real marker OR a cluster representative — is carried as a
    // `(StackingEntry, MarkerInstance, SlotOwner)` triple so the AC-29 sort can
    // reorder by the stacking key WITHOUT a post-sort `store.get(id)` (a cluster rep
    // is not a store `Marker`, so a store-keyed re-lookup would silently drop it),
    // and so the final buffer index → owner mapping survives the sort.
    let mut pairs: Vec<(StackingEntry, MarkerInstance, SlotOwner)> =
        Vec::with_capacity(state.markers().len());

    // Owned hit-test snapshot, filled at the SAME emission points as `pairs` so it
    // reproduces the render grouping 1:1 (no second clustering pass). Returned in
    // `MarkerBuildOutput` and published cross-thread for `hit_test_at`. Sized like
    // `pairs` to avoid rebuild reallocation churn.
    let mut hit_model = HitModelSnapshot::with_capacity(state.markers().len());

    // Per-layer multi-member grouping snapshot, built ONLY when cluster animations
    // are enabled (arch n-2 / perf MAJOR): on the disabled path this stays `None` and
    // no snapshot work happens, so the rebuild keeps its pre-Phase-C cost.
    let mut groupings: Option<Vec<LayerGrouping>> =
        if anim_config.enabled { Some(Vec::new()) } else { None };

    if marker_layers.is_empty() {
        // No marker layers ⇒ implicit default layer (never clusters — no config).
        for marker in store.iter() {
            if let Some(instance) = marker_to_instance(marker, DEFAULT_LAYER_OPACITY, origin_z0) {
                let is_selected = store.is_selected(marker.id);
                let entry =
                    StackingEntry::new(marker, DEFAULT_LAYER_Z, DEFAULT_LAYER_OPACITY, is_selected);
                pairs.push((entry, instance, SlotOwner::Marker(marker.id)));
                // (a) implicit-default-layer emission: one individual per marker.
                hit_model.push_marker(marker, DEFAULT_LAYER_Z, is_selected);
            }
        }
    } else {
        // Group each marker under its FIRST-match-wins claiming layer (lowest
        // `z_index` accepting layer, ascending walk), so a whole layer's claimed set
        // can be clustered together before ordering.
        let mut claimed: Vec<Vec<&Marker>> = vec![Vec::new(); marker_layers.len()];
        for marker in store.iter() {
            let claiming = marker_layers.iter().position(|layer| {
                let common = &layer.common;
                let in_zoom_range =
                    layer.min_zoom <= snapped_zoom && snapped_zoom <= layer.max_zoom;
                common.visible && in_zoom_range && layer.filter.matches(marker.kind(), snapped_zoom)
            });
            if let Some(index) = claiming {
                claimed[index].push(marker);
            }
        }

        for (layer_idx, (layer, markers)) in marker_layers.iter().zip(claimed).enumerate() {
            if markers.is_empty() {
                continue;
            }
            let z_index = layer.common.z_index;
            let opacity = layer.common.opacity;
            // `clusters_at` is the shared "layer clusters at this zoom" predicate
            // (the layer is already visible + in-range here, having claimed markers,
            // so this reduces to `cluster.is_some() && snapped <= opts.max_zoom`).
            if layer.clusters_at(snapped_zoom) {
                // Clustering active for this layer at this zoom: collapse groups.
                let opts = layer
                    .cluster
                    .expect("clusters_at true implies cluster.is_some()");
                // Collect this layer's `count >= 2` snapshots only when animations are
                // enabled; the empty `Vec` never allocates until pushed into.
                let mut layer_groups: Vec<GroupSnapshot> = Vec::new();
                push_clustered_layer(
                    &markers,
                    &layer.cluster_style,
                    opts,
                    layer.max_zoom,
                    z_index,
                    opacity,
                    snapped_zoom,
                    focal_lat,
                    origin_z0,
                    store,
                    &mut pairs,
                    &mut hit_model,
                    groupings.is_some(),
                    &mut layer_groups,
                );
                if let Some(groupings) = groupings.as_mut()
                    && !layer_groups.is_empty()
                {
                    groupings.push(LayerGrouping {
                        layer_idx,
                        groups: layer_groups,
                    });
                }
            } else {
                // `cluster: None`, or snapped zoom past `max_zoom`: every marker
                // renders individually (the unchanged per-marker path).
                for marker in markers {
                    if let Some(instance) = marker_to_instance(marker, opacity, origin_z0) {
                        let is_selected = store.is_selected(marker.id);
                        let entry = StackingEntry::new(marker, z_index, opacity, is_selected);
                        pairs.push((entry, instance, SlotOwner::Marker(marker.id)));
                        // (b) non-clustered layer emission: one individual per marker.
                        hit_model.push_marker(marker, z_index, is_selected);
                    }
                }
            }
        }
    }

    // AC-29 stacking order over the pairs (later paints on top); emit the built
    // instances directly — no store-keyed re-lookup (see the pairs comment above).
    // The stacking key's final tiebreak is a unique marker/stacking id, so a stable
    // sort adds nothing over an unstable one.
    pairs.sort_unstable_by(|a, b| stacking_cmp(&a.0, &b.0));
    let mut instances = Vec::with_capacity(pairs.len());
    let mut slots = Vec::with_capacity(pairs.len());
    for (_, instance, owner) in pairs {
        instances.push(instance);
        slots.push(owner);
    }
    MarkerBuildOutput {
        instances,
        slots,
        groupings,
        hit_model,
    }
}

/// Resolve a [`ClusterRadius`] to a world-pixel radius at the snapped zoom for the
/// grouping distance test (AC-4). `Pixels` passes through unchanged (behavior-
/// preserving). `Meters` converts via [`meters_per_pixel`] at the focal reference
/// latitude and the SAME snapped zoom the cluster points are projected into, so
/// the ratio `world_px / radius_px` is zoom-invariant (AC-5, AC-7).
///
/// `radius` is already validated finite & strictly positive by
/// `ClusterOptions::validate` (AC-6), and `focal_lat`/`snapped_zoom` come from a
/// validated camera, so the `meters_per_pixel` inputs are in range.
pub(crate) fn resolve_cluster_radius_px(
    radius: ClusterRadius,
    focal_lat: f64,
    snapped_zoom: u32,
) -> f64 {
    match radius {
        ClusterRadius::Pixels(px) => px as f64,
        ClusterRadius::Meters(m) => {
            let m_per_px = meters_per_pixel(focal_lat, snapped_zoom as f64)
                .expect("focal_lat and snapped_zoom come from a validated camera");
            m as f64 / m_per_px
        }
    }
}

/// Pick a cluster representative's `size_px` from the style's size buckets by
/// member `count`: the bucket with the greatest `min_count` that is still
/// `<= count` (larger clusters render larger). Falls back to the backing point's
/// `size_px` when no bucket matches (AC-16).
fn cluster_size_px(style: &ClusterStyle, count: usize) -> f32 {
    style
        .size_buckets
        .iter()
        .filter(|bucket| bucket.min_count <= count)
        .max_by_key(|bucket| bucket.min_count)
        .map_or(style.point.size_px, |bucket| bucket.size_px)
}

/// Cluster one claiming layer's markers and push a `(StackingEntry,
/// MarkerInstance)` pair per resulting group: a `len == 1` group emits its member
/// as a normal marker (the unchanged path), a `len >= 2` group emits ONE synthetic
/// cluster-representative pair.
///
/// Projection space matches [`marker_to_instance`]: each marker is projected to z0
/// world pixels and scaled to the snapped zoom (`z0 · 2^snapped_zoom`) for the
/// grouping distance test; the representative's position is converted back to a z0
/// `rel_offset_z0` by averaging the members' z0 world positions and subtracting
/// `origin_z0` — the exact offset convention `marker_to_instance` uses.
///
/// `focal_lat` is the viewport/layer center latitude, used only to convert a
/// `ClusterRadius::Meters` radius to world pixels at `snapped_zoom` (AC-4/AC-7).
/// The pure `clustering` module only ever sees the resolved pixel radius.
#[allow(clippy::too_many_arguments)]
fn push_clustered_layer(
    markers: &[&Marker],
    cluster_style: &ClusterStyle,
    opts: ClusterOptions,
    // The claiming layer's `max_zoom` — captured into the dissolve-zoom context (with
    // `opts.max_zoom`, both gate `clusters_at`), NOT used for the emit at `snapped_zoom`.
    layer_max_zoom: u32,
    z_index: i32,
    opacity: f32,
    snapped_zoom: u32,
    focal_lat: f64,
    origin_z0: (f64, f64),
    store: &MarkerStore,
    pairs: &mut Vec<(StackingEntry, MarkerInstance, SlotOwner)>,
    // Hit-test snapshot, filled in lockstep with `pairs`: a singleton pushes an
    // individual marker, a `count >= 2` group pushes a cluster candidate carrying the
    // SAME centroid/size/members/z the rep instance uses.
    hit_model: &mut HitModelSnapshot,
    // When `true`, push a `GroupSnapshot` per `count >= 2` group into `snapshots`
    // (cluster-animation path). When `false`, `snapshots` is left untouched.
    capture_snapshot: bool,
    snapshots: &mut Vec<GroupSnapshot>,
) {
    // world(p, z) = world(p, 0) · 2^z, so scale the z0 projection by the integer
    // factor (snapped_zoom ≤ MAX_ZOOM = 30 ⇒ fits an f64 exactly).
    let zoom_scale = (1u64 << snapped_zoom) as f64;
    let mut points: Vec<ClusterPoint> = Vec::with_capacity(markers.len());
    // z0 world position + the `&Marker` for each id that projected, in ONE map (one
    // alloc / one hash per marker) — keyed lookups for centroid/lat averaging and
    // singleton re-emit.
    let mut by_id: HashMap<MarkerId, (f64, f64, &Marker)> = HashMap::with_capacity(markers.len());
    // ALL claimed markers at UN-scaled z0 world-px + clusterable, for the lazy
    // dissolve-zoom re-clustering (which re-buckets the whole layer at trial zooms).
    let mut points_z0: Vec<(MarkerId, (f64, f64), bool)> = Vec::with_capacity(markers.len());
    for &marker in markers {
        // Defensive: validated markers always project, so a failure just drops it
        // (same as `marker_to_instance` returning `None`).
        let Ok((z0_x, z0_y)) =
            MapProjection::WebMercator.project_to_world_pixels(marker.point(), 0)
        else {
            continue;
        };
        let clusterable = marker.is_clusterable(store.is_selected(marker.id));
        points.push(ClusterPoint {
            id: marker.id,
            world_px: (z0_x * zoom_scale, z0_y * zoom_scale),
            clusterable,
        });
        by_id.insert(marker.id, (z0_x, z0_y, marker));
        points_z0.push((marker.id, (z0_x, z0_y), clusterable));
    }

    // Capture this layer's dissolve-zoom context (all claimed markers, the grouping
    // params, and both ceilings) so a tap can lazily re-cluster the whole layer to
    // find where the tapped cluster splits — without re-running this per rebuild.
    hit_model.push_layer_context(super::hit_model::LayerClusterContext::new(
        points_z0,
        opts.radius,
        opts.algorithm,
        opts.min_points,
        opts.max_zoom,
        layer_max_zoom,
        focal_lat,
        snapped_zoom,
    ));

    // Meters→px conversion lives HERE, at the caller, so `clustering` stays
    // pixel-only (AC-7). Both the points (world_px) and the radius scale with
    // `2^snapped_zoom`, so `world_px / radius_px` is constant across zoom and the
    // grouping is zoom-invariant (AC-5).
    let radius_px = resolve_cluster_radius_px(opts.radius, focal_lat, snapped_zoom);
    let groups = cluster(
        &points,
        &ClusterParams {
            radius_px,
            min_points: opts.min_points,
            algorithm: opts.algorithm,
        },
    );

    for group in groups {
        if group.member_ids.len() == 1 {
            // Singleton (incl. every non-clusterable / pinned / selected marker):
            // emit as a normal marker with its real stacking entry. Reuse the z0
            // projected above — the marker is already in `by_id` (projection
            // succeeded), so no re-projection (FIX 2).
            let (z0_x, z0_y, marker) = by_id[&group.member_ids[0]];
            let is_selected = store.is_selected(marker.id);
            let instance = instance_from_z0(marker, (z0_x, z0_y), opacity, origin_z0);
            let entry = StackingEntry::new(marker, z_index, opacity, is_selected);
            pairs.push((entry, instance, SlotOwner::Marker(marker.id)));
            // (c-singleton) a `len == 1` group emits its member individually.
            hit_model.push_marker(marker, z_index, is_selected);
            continue;
        }

        // Cluster representative (≥ 2 members). Centroid = mean of member z0 world
        // positions; stacking `lat` = mean of member `Marker.lat` computed
        // INDEPENDENTLY — reusing the world-Y mean would invert north/south in
        // `stacking_cmp` (higher lat → smaller screen-Y). Both come from the SHARED
        // `cluster_centroid` helper so the settle-rep and the animation's
        // `to`-centroid can never diverge (arch M-3). Plan §3.
        let count = group.member_ids.len();
        // Stream `(world_z0, lat)` straight from `by_id` into the shared centroid helper
        // — no intermediate `Vec<(MarkerId, ..)>` collected per rep per rebuild (the
        // helper takes an `IntoIterator`). The two-pass-safe mean is unchanged.
        let (centroid_z0, lat) = cluster_centroid(group.member_ids.iter().map(|&id| {
            let (z0_x, z0_y, marker) = by_id[&id];
            ((z0_x, z0_y), marker.lat)
        }));
        let min_id = group
            .member_ids
            .iter()
            .copied()
            .min()
            .expect("group has ≥ 2 members");

        // Capture the grouping snapshot for the transition-diff — only multi-member
        // groups, and only when animations are enabled (gated by the caller).
        if capture_snapshot {
            snapshots.push(GroupSnapshot {
                member_ids: group.member_ids.clone(),
                centroid_z0,
                // Order-independent topology hash — cheap (a per-id integer mix over the
                // members we already have), lets the engine short-circuit the diff when a
                // cluster's membership is unchanged frame-to-frame.
                topology_fingerprint: topology_fingerprint(&group.member_ids),
            });
        }

        // Appearance from `cluster_style.point` — the same DefaultPointStyle→instance
        // field mapping `marker_to_instance` uses for a Default-point marker — but
        // centre-anchored/unoffset/unrotated, size from the count bucket, and
        // UNCONDITIONALLY shader-visible (`[0, MAX_ZOOM]`): the CPU already gated
        // whether this cluster exists at this zoom.
        let point = &cluster_style.point;
        let size_px = cluster_size_px(cluster_style, count);
        let instance = MarkerInstance {
            rel_offset_z0: [
                (centroid_z0.0 - origin_z0.0) as f32,
                (centroid_z0.1 - origin_z0.1) as f32,
            ],
            size_px,
            screen_rotation: 0.0,
            color: rgba_to_f32(point.color),
            stroke_color: rgba_to_f32(point.stroke_color),
            anchor_norm: [0.5, 0.5],
            pixel_offset: [0.0, 0.0],
            stroke_width_px: point.stroke_width_px,
            alpha: opacity,
            min_zoom: 0.0,
            max_zoom: TileId::MAX_ZOOM as f32,
            shape: shape_to_u32(point.shape),
            _pad: [0, 0, 0],
        };
        // Synthetic entry: a cluster only ever absorbs non-pinned/non-selected
        // markers, so `on_top = false`; `id = min(member_ids)` (never a store key).
        let entry = StackingEntry {
            z_index,
            on_top: false,
            opacity,
            lat,
            id: min_id,
        };
        pairs.push((entry, instance, SlotOwner::Rep(min_id)));
        // (c-cluster) a `count >= 2` group emits ONE cluster candidate carrying the
        // rep's z0 centroid, count-driven size, and members — matched to the rep
        // instance above so a tap resolves to the same footprint that is drawn.
        hit_model.push_cluster(centroid_z0, size_px as f64, group.member_ids, z_index);
    }
}

/// CPU mirror of the vertex shader's world→screen **anchor** projection, used by
/// the pure↔`ViewRotation` equivalence test and as the executable spec for the
/// shader. Operates in `f64` (the coupling under test is the transform assembly +
/// rotation direction, not f32 rounding).
///
/// Steps (identical to the shader): unrotated screen offset `(rel_offset_z0 +
/// origin_minus_center)·scale` from `focal_px` → NDC → rotate about `focal_ndc`
/// with the `ViewRotation` terms `rot = (a, b, d, e)` → back to px. The two small
/// operands sum to `world_z0 − camera_center` (the floating-origin split), matching
/// the shader; this is the forward world→screen rotation, matching the engine's
/// tile display and the (fixed) `osm_renderer::project_geo_to_screen`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_marker_anchor_px(
    rel_offset_z0: (f64, f64),
    origin_minus_center: (f64, f64),
    scale: f64,
    focal_px: (f64, f64),
    viewport_px: (f64, f64),
    focal_ndc: (f64, f64),
    rot: (f64, f64, f64, f64),
) -> (f64, f64) {
    let (w, h) = viewport_px;
    let off_x = (rel_offset_z0.0 + origin_minus_center.0) * scale;
    let off_y = (rel_offset_z0.1 + origin_minus_center.1) * scale;
    let unrot_px = (focal_px.0 + off_x, focal_px.1 + off_y);
    let unrot_ndc = (unrot_px.0 / w * 2.0 - 1.0, 1.0 - unrot_px.1 / h * 2.0);
    let p = (unrot_ndc.0 - focal_ndc.0, unrot_ndc.1 - focal_ndc.1);
    let (a, b, d, e) = rot;
    let rot_ndc = (
        a * p.0 + b * p.1 + focal_ndc.0,
        d * p.0 + e * p.1 + focal_ndc.1,
    );
    ((rot_ndc.0 + 1.0) * 0.5 * w, (1.0 - rot_ndc.1) * 0.5 * h)
}

/// The instanced marker pipeline plus its persistent GPU resources.
///
/// Device-only (no window surface) so it is usable both from the windowed
/// `GpuSurface` and from headless tests/benches via `create_headless_device`.
pub(crate) struct MarkerPipeline {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    quad_vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity_bytes: u64,
    instance_count: u32,
    // CPU-side mirror of the exact instance bytes last uploaded to `instance_buffer`,
    // index-aligned with the GPU buffer and the worker's slot map. Retained so per-tick
    // cluster-animation position writes can be coalesced into ONE `queue.write_buffer`
    // (see `write_marker_slot_positions`) instead of one call per tween. Refreshed on
    // every `upload_instances`, so a rebuild/settle re-syncs it. Memory ≈ N × 96 B.
    instance_shadow: Vec<MarkerInstance>,
}

impl MarkerPipeline {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("osm-marker-uniform-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                // Only the vertex shader reads the camera uniform; the fragment SDF
                // uses interpolated per-instance varyings, so no FRAGMENT visibility.
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(MARKER_UNIFORM_SIZE),
                },
                count: None,
            }],
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-marker-uniform-buffer"),
            size: MARKER_UNIFORM_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("osm-marker-uniform-bind-group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("osm-marker-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("osm-marker-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}{}", srgb_encode_prelude(format.is_srgb()), MARKER_SHADER).into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("osm-marker-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[
                    // slot 0: unit quad (per-vertex)
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 2]>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &MARKER_QUAD_ATTRS,
                    }),
                    // slot 1: per-instance record
                    Some(wgpu::VertexBufferLayout {
                        array_stride: MARKER_INSTANCE_SIZE as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &MARKER_INSTANCE_ATTRS,
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    // The fragment outputs premultiplied alpha (rgb already scaled
                    // by coverage·alpha), so composite with premultiplied blending.
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let quad_vertex_buffer = create_init_buffer(
            device,
            "osm-marker-quad-vertex-buffer",
            as_bytes(&MARKER_QUAD_VERTICES),
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = create_init_buffer(
            device,
            "osm-marker-index-buffer",
            as_bytes(&MARKER_QUAD_INDICES),
            wgpu::BufferUsages::INDEX,
        );
        // Start with room for one instance; grown via `next_power_of_two` on upload.
        let instance_capacity_bytes = MARKER_INSTANCE_SIZE as u64;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("osm-marker-instance-buffer"),
            size: instance_capacity_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            quad_vertex_buffer,
            index_buffer,
            instance_buffer,
            instance_capacity_bytes,
            instance_count: 0,
            instance_shadow: Vec::new(),
        }
    }

    /// Number of instances currently in the buffer (test/instrumentation).
    #[cfg(test)]
    pub(crate) fn instance_count(&self) -> u32 {
        self.instance_count
    }

    /// Upload the instance list, growing the buffer (`next_power_of_two`) only when
    /// it outgrows capacity — mirrors the vector transform-buffer growth. This is
    /// the ONLY marker CPU→GPU write gated by `markers_dirty`; the per-frame uniform
    /// write is separate and cheap.
    pub(crate) fn upload_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[MarkerInstance],
    ) {
        self.instance_count = instances.len() as u32;
        // Refresh the CPU shadow with the exact bytes being uploaded (clear+extend reuses
        // the allocation across rebuilds). Kept index-aligned with the GPU buffer so a
        // later coalesced tween write patches the right slots over correct base bytes.
        self.instance_shadow.clear();
        self.instance_shadow.extend_from_slice(instances);
        if instances.is_empty() {
            return;
        }
        let bytes = as_bytes(instances);
        let needed = bytes.len() as u64;
        if needed > self.instance_capacity_bytes {
            let capacity = needed.next_power_of_two();
            self.instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-marker-instance-buffer"),
                size: capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instance_capacity_bytes = capacity;
        }
        queue.write_buffer(&self.instance_buffer, 0, bytes);
    }

    /// Targeted **8-byte, position-only** write to one instance slot: overwrite just
    /// the `rel_offset_z0` field (offset 0 of the 96-byte record) at buffer index
    /// `slot`, leaving the rest of the instance (size / color / stroke / alpha /
    /// style) exactly as the seed rebuild established it.
    ///
    /// The runtime tween loop now coalesces its per-tick writes via
    /// [`write_marker_slot_positions`](Self::write_marker_slot_positions); this
    /// single-slot form is retained only as the bench's "individual write" baseline for
    /// the before/after hitch evidence, hence the `desktop` gate (where the bench lives).
    ///
    /// The caller guarantees `slot < instance_count` and that the buffer layout and the
    /// floating origin `R` are unchanged since the seed rebuild (a rebase / rebuild
    /// re-derives the slot map first).
    #[cfg(feature = "desktop")]
    pub(crate) fn write_marker_slot_position(
        &self,
        queue: &wgpu::Queue,
        slot: u32,
        rel_offset_z0: [f32; 2],
    ) {
        queue.write_buffer(
            &self.instance_buffer,
            slot as u64 * MARKER_INSTANCE_SIZE as u64,
            as_bytes(&rel_offset_z0[..]),
        );
    }

    /// Coalesced position-only write for a **batch** of tween slots: patch each
    /// `(slot, rel_offset_z0)` into the retained CPU shadow, then issue **ONE**
    /// `queue.write_buffer` covering the contiguous `min..=max` touched-slot range —
    /// regardless of how many slots (K) are updated, even when they are scattered.
    ///
    /// This replaces the per-slot [`write_marker_slot_position`] storm in the cluster
    /// break-apart / merge tween loop: a K≈N de-cluster went from K individual 8-byte
    /// `write_buffer` calls per frame (linear per-call staging-belt overhead, ~81 ms at
    /// K=9000 debug) down to a single range write (~1 ms). Only the `rel_offset_z0`
    /// column of each patched slot changes; every other field stays exactly as the seed
    /// rebuild left it, because the shadow holds the full last-uploaded instance bytes.
    ///
    /// The caller guarantees each `slot < instance_count` (they come from the current
    /// rebuild's slot map) and that the buffer layout + floating origin `R` are unchanged
    /// since the seed rebuild.
    pub(crate) fn write_marker_slot_positions(
        &mut self,
        queue: &wgpu::Queue,
        updates: &[(u32, [f32; 2])],
    ) {
        if updates.is_empty() {
            return;
        }
        let mut min = u32::MAX;
        let mut max = 0u32;
        for &(slot, rel_offset_z0) in updates {
            // Pins the "slot valid while the buffer is stable" contract the doc above
            // states: a resolved slot must index inside the last-uploaded shadow. Zero
            // cost in release; catches a stale/out-of-range slot in debug before it
            // silently writes past the shadow.
            debug_assert!(
                (slot as usize) < self.instance_shadow.len(),
                "marker slot {slot} out of shadow bounds (len {})",
                self.instance_shadow.len()
            );
            self.instance_shadow[slot as usize].rel_offset_z0 = rel_offset_z0;
            min = min.min(slot);
            max = max.max(slot);
        }
        let min = min as usize;
        let max = max as usize;
        queue.write_buffer(
            &self.instance_buffer,
            (min * MARKER_INSTANCE_SIZE) as u64,
            as_bytes(&self.instance_shadow[min..=max]),
        );
    }

    /// Write the per-frame camera uniform (called every frame; no rebuild).
    pub(crate) fn write_uniform(&self, queue: &wgpu::Queue, uniform: &MarkerUniform) {
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            as_bytes(std::slice::from_ref(uniform)),
        );
    }

    /// Encode the marker pass into `encoder` against `view` (`LoadOp::Load`, so it
    /// composites over the tile/vector passes). Returns the number of draw calls
    /// issued: **exactly one** `draw_indexed(0..6, 0, 0..N)` regardless of `N`
    /// (AC-2), or `0` when there are no instances.
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) -> u32 {
        if self.instance_count == 0 {
            return 0;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("osm-marker-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.record_pass(&mut pass);
        1
    }

    /// Encode the marker pass bracketed by GPU timestamp writes (beginning/end of
    /// pass) — the AC-6 benchmark's GPU-timeline measurement. Requires the device
    /// to have `Features::TIMESTAMP_QUERY`.
    ///
    /// Unlike [`encode`](Self::encode) (which skips an empty pass on the shipped
    /// path), this ALWAYS opens the render pass, even at zero instances: the bench
    /// needs the empty pass to run so the `frame(0)` baseline measures the pass's
    /// fixed begin/end overhead (`added-cost = frame(N) − frame(0)`). At zero
    /// instances it opens the pass and issues no draw. Bench-only — gated on
    /// `desktop` (the bench's feature) so `android-renderer` doesn't carry it.
    #[cfg(feature = "desktop")]
    pub(crate) fn encode_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        timestamp_writes: wgpu::RenderPassTimestampWrites<'_>,
    ) -> u32 {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("osm-marker-pass-timed"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(timestamp_writes),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if self.instance_count == 0 {
            return 0;
        }
        self.record_pass(&mut pass);
        1
    }

    /// Bind the pipeline/buffers and issue the single instanced
    /// `draw_indexed(0..6, 0, 0..N)` (AC-2). Caller guarantees `instance_count > 0`.
    fn record_pass(&self, pass: &mut wgpu::RenderPass<'_>) {
        let instance_bytes = self.instance_count as u64 * MARKER_INSTANCE_SIZE as u64;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.quad_vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..instance_bytes));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 0, 0..self.instance_count);
    }
}

/// Marker WGSL. Vertex: camera transform from raw scalars (reusing the NDC
/// `ViewRotation` terms) → billboard quad in screen space after rotation → NDC;
/// per-instance `[min_zoom, max_zoom]` gating collapses out-of-range instances to a
// sRGB-encode prelude injected ahead of the marker fragment shader. Colors are in
// LINEAR space; a desktop sRGB render target hardware-encodes linear->sRGB on store
// (identity variant here), while the Android GL backend has only NON-sRGB swapchain
// formats and no SURFACE_VIEW_FORMATS support, so the OETF variant reproduces the
// missing encode in-shader. Alpha passes through (hardware sRGB targets encode RGB
// only). Kept local to this module so a `marker-render`-only build (without the
// `android_renderer` module) still compiles; mirrors the copy in `android_renderer`.
const SRGB_ENCODE_OETF: &str = r#"
fn encode_srgb(color: vec4<f32>) -> vec4<f32> {
    let rgb = max(color.rgb, vec3<f32>(0.0));
    let lo = rgb * 12.92;
    let hi = 1.055 * pow(rgb, vec3<f32>(1.0 / 2.4)) - 0.055;
    let cutoff = rgb <= vec3<f32>(0.0031308);
    return vec4<f32>(select(hi, lo, cutoff), color.a);
}
"#;
const SRGB_ENCODE_IDENTITY: &str = r#"
fn encode_srgb(color: vec4<f32>) -> vec4<f32> { return color; }
"#;

/// The `encode_srgb` WGSL prelude for the marker pipeline's target format: identity
/// when the target is sRGB (hardware encodes), the sRGB OETF when it is not.
fn srgb_encode_prelude(target_is_srgb: bool) -> &'static str {
    if target_is_srgb {
        SRGB_ENCODE_IDENTITY
    } else {
        SRGB_ENCODE_OETF
    }
}

/// degenerate offscreen quad (AC-5). Fragment: procedural SDF (circle/square/
/// triangle/pin) with fill + stroke + antialiased edge, output premultiplied.
const MARKER_SHADER: &str = r#"
struct MarkerUniform {
    origin_minus_center: vec2<f32>,   // R - camera_center (z0), f64-computed on CPU
    focal_px: vec2<f32>,
    viewport_px: vec2<f32>,
    focal_ndc: vec2<f32>,
    rot: vec4<f32>,   // a, b, d, e — ViewRotation NDC linear terms
    scale: f32,       // 2^camera.zoom
    zoom: f32,        // continuous zoom (snapped for gating)
    pad: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> u: MarkerUniform;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,        // box-centered [-1,1] for the SDF
    @location(1) color: vec4<f32>,
    @location(2) stroke_color: vec4<f32>,
    @location(3) params: vec4<f32>,       // size_px, stroke_width_px, alpha, shape
}

@vertex
fn vs_main(
    @location(0) quad: vec2<f32>,
    @location(1) rel_offset_z0: vec2<f32>,
    @location(2) size_px: f32,
    @location(3) screen_rotation: f32,
    @location(4) color: vec4<f32>,
    @location(5) stroke_color: vec4<f32>,
    @location(6) anchor_norm: vec2<f32>,
    @location(7) pixel_offset: vec2<f32>,
    @location(8) stroke_width_px: f32,
    @location(9) alpha: f32,
    @location(10) min_zoom: f32,
    @location(11) max_zoom: f32,
    @location(12) shape: u32,
) -> VertexOutput {
    var out: VertexOutput;
    out.local = (quad - vec2<f32>(0.5, 0.5)) * 2.0;
    out.color = color;
    out.stroke_color = stroke_color;
    out.params = vec4<f32>(size_px, stroke_width_px, alpha, f32(shape));

    // AC-5: snapped (floor) integer zoom outside [min, max] -> collapse to a
    // zero-area offscreen quad (hidden without any CPU instance-buffer rebuild).
    let snapped = floor(u.zoom);
    if (snapped < min_zoom || snapped > max_zoom) {
        out.position = vec4<f32>(-2.0, -2.0, 0.0, 1.0);
        out.params.z = 0.0;
        return out;
    }

    let w = u.viewport_px.x;
    let h = u.viewport_px.y;

    // 1) Unrotated screen-pixel offset of the anchor. Floating origin: the CPU
    //    split `rel_offset_z0 = world_z0 - R` and `origin_minus_center = R -
    //    camera_center` (both f64-computed, cast small) sum here to `world_z0 -
    //    camera_center` — WITHOUT the catastrophic f32 cancellation of subtracting
    //    two near-equal ~150-magnitude absolute positions in-shader (that error,
    //    amplified by *2^zoom, broke AC-3 above ~z16). Both operands are tiny, so
    //    the sum is f32-precise. world(p,z)=world(p,0)*2^z ⇒ factor is 2^zoom =
    //    u.scale (no extra 256 — baked into z0 world).
    let off = (rel_offset_z0 + u.origin_minus_center) * u.scale;
    let unrot_px = u.focal_px + off;

    // 2) Map rotation about the focal point, applied in NDC with the ViewRotation
    //    terms (the same operator as the tile/vector path), then back to pixels.
    let unrot_ndc = vec2<f32>(unrot_px.x / w * 2.0 - 1.0, 1.0 - unrot_px.y / h * 2.0);
    let p = unrot_ndc - u.focal_ndc;
    let rot_ndc = vec2<f32>(
        u.rot.x * p.x + u.rot.y * p.y,
        u.rot.z * p.x + u.rot.w * p.y,
    ) + u.focal_ndc;
    let anchor_px = vec2<f32>((rot_ndc.x + 1.0) * 0.5 * w, (1.0 - rot_ndc.y) * 0.5 * h);

    // 3) Billboard quad in SCREEN space AFTER the map rotation: box corner offset
    //    from the anchor, per-marker screen rotation, then the pixel offset. The
    //    quad stays screen-upright and screen-pixel-sized under map zoom/bearing.
    let corner = (quad - anchor_norm) * size_px;
    let cs = cos(screen_rotation);
    let sn = sin(screen_rotation);
    let rotated = vec2<f32>(corner.x * cs - corner.y * sn, corner.x * sn + corner.y * cs);
    let vertex_px = anchor_px + rotated + pixel_offset;

    // 4) Screen pixels -> NDC.
    out.position = vec4<f32>(vertex_px.x / w * 2.0 - 1.0, 1.0 - vertex_px.y / h * 2.0, 0.0, 1.0);
    return out;
}

fn sd_circle(p: vec2<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sd_box(p: vec2<f32>, r: f32) -> f32 {
    let d = abs(p) - vec2<f32>(r, r);
    return length(max(d, vec2<f32>(0.0, 0.0))) + min(max(d.x, d.y), 0.0);
}

// iq equilateral triangle (apex up), sized to radius r; negative inside.
fn sd_triangle(p_in: vec2<f32>, r: f32) -> f32 {
    let k = sqrt(3.0);
    var p = vec2<f32>(p_in.x, -p_in.y); // flip so the apex points up on screen
    p.x = abs(p.x) - r;
    p.y = p.y + r / k;
    if (p.x + k * p.y > 0.0) {
        p = vec2<f32>(p.x - k * p.y, -k * p.x - p.y) / 2.0;
    }
    p.x = p.x - clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}

// Phase-0 approximate map pin: a disc body unioned with a downward tip. Documented
// as approximate (SDF quality is a Phase-0 open question).
fn sd_pin(p: vec2<f32>, r: f32) -> f32 {
    let body = sd_circle(p - vec2<f32>(0.0, -0.25 * r), 0.7 * r);
    let tip = sd_triangle(vec2<f32>(p.x, -p.y - 0.35 * r) * 1.6, 0.9 * r);
    return min(body, tip);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let size_px = in.params.x;
    let stroke_px = in.params.y;
    let alpha = in.params.z;
    let shape = u32(in.params.w + 0.5);

    let half = max(size_px * 0.5, 1.0);
    let aa_units = 1.0 / half;          // ~1 px in box-normalized units
    let radius = 1.0 - aa_units;        // leave a 1 px AA margin inside the box

    var sd: f32;
    switch shape {
        case 1u: { sd = sd_box(in.local, radius); }
        case 2u: { sd = sd_triangle(in.local, radius); }
        case 3u: { sd = sd_pin(in.local, radius); }
        default: { sd = sd_circle(in.local, radius); }
    }
    // Convert the box-normalized distance to pixels for uniform AA.
    let sd_px = sd * half;

    // Whole-shape coverage (outer stroke edge at sd_px = 0), 1 px feather.
    let coverage = 1.0 - smoothstep(-0.5, 0.5, sd_px);
    // Fill vs stroke: fill where sd_px < -stroke_px.
    let stroke_mix = select(0.0, smoothstep(-stroke_px - 0.5, -stroke_px + 0.5, sd_px), stroke_px > 0.0);
    let rgb = mix(in.color.rgb, in.stroke_color.rgb, stroke_mix);
    let a = mix(in.color.a, in.stroke_color.a, stroke_mix);

    let out_a = coverage * a * alpha;
    // encode_srgb (injected prelude) is the identity on an sRGB target (desktop, the
    // hardware encodes) and the sRGB OETF on a non-sRGB target (Android GL). It
    // encodes the premultiplied RGB — the same value a hardware sRGB target would
    // encode on store — so the two paths match.
    return encode_srgb(vec4<f32>(rgb * out_a, out_a)); // premultiplied
}
"#;

#[cfg(test)]
mod tests {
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
}
