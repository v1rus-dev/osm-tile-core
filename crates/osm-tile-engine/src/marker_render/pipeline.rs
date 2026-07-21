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

use std::sync::atomic::{AtomicBool, Ordering};

use osm_renderer::{
    DefaultPointStyle, MapLayer, MapProjection, Marker, MarkerIcon, MarkerLayer, MarkerShape,
    RenderState, RgbaColor, StackingEntry, stacking_order,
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
    let style = match marker.options.icon {
        MarkerIcon::Default(style) => style,
        MarkerIcon::Icon(_) => {
            warn_icon_fallback_once();
            DefaultPointStyle::default()
        }
    };
    let (world_x, world_y) = MapProjection::WebMercator
        .project_to_world_pixels(marker.point(), 0)
        .ok()?;
    let anchor = marker.options.anchor;
    Some(MarkerInstance {
        // f64 subtraction; only the small residual is cast to f32 (avoids the
        // shader-side catastrophic cancellation that broke AC-3 above ~z16).
        rel_offset_z0: [
            (world_x - origin_z0.0) as f32,
            (world_y - origin_z0.1) as f32,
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
    })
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
) -> Vec<MarkerInstance> {
    const DEFAULT_LAYER_Z: i32 = 0;
    const DEFAULT_LAYER_OPACITY: f32 = 1.0;

    let store = state.markers();
    // Snapped (floor + clamped) integer zoom — matches the shader's AC-5 gate and
    // `MarkerFilter::matches`' `zoom` argument. See the AC-25 note above.
    let snapped_zoom = state.camera().lower_tile_zoom();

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

    // Resolve each marker to its claiming layer's `(z_index, opacity)`, or drop it
    // when no layer accepts it. The claiming layer's opacity is carried on the
    // `StackingEntry` itself, so it survives the stacking sort (which reorders by
    // id) with no side lookup afterward.
    let mut entries = Vec::new();
    for marker in store.iter() {
        let resolved = if marker_layers.is_empty() {
            Some((DEFAULT_LAYER_Z, DEFAULT_LAYER_OPACITY))
        } else {
            marker_layers.iter().find_map(|layer| {
                let common = &layer.common;
                let in_zoom_range =
                    layer.min_zoom <= snapped_zoom && snapped_zoom <= layer.max_zoom;
                (common.visible
                    && in_zoom_range
                    && layer.filter.matches(marker.kind(), snapped_zoom))
                .then_some((common.z_index, common.opacity))
            })
        };
        if let Some((z_index, opacity)) = resolved {
            entries.push(StackingEntry::new(
                marker,
                z_index,
                opacity,
                store.is_selected(marker.id),
            ));
        }
    }

    let ordered = stacking_order(entries);
    let mut instances = Vec::with_capacity(ordered.len());
    for entry in ordered {
        let Some(marker) = store.get(entry.id) else {
            continue;
        };
        // The claiming layer's opacity (from the entry); multiplied with any
        // per-marker alpha inside `marker_to_instance` (per-marker alpha is 1.0
        // until animation, Phase 4).
        if let Some(instance) = marker_to_instance(marker, entry.opacity, origin_z0) {
            instances.push(instance);
        }
    }
    instances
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
            source: wgpu::ShaderSource::Wgsl(MARKER_SHADER.into()),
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
    return vec4<f32>(rgb * out_a, out_a); // premultiplied
}
"#;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use osm_core::GeoPoint;
    use osm_renderer::{IconId, LayerId, MapCamera, MarkerFilter, MarkerIcon, MarkerOptions};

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
        let instances = build_marker_instances(&state, (0.0, 0.0));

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
        let instances = build_marker_instances(&state, (0.0, 0.0));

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
        assert!(build_marker_instances(&state, (0.0, 0.0)).is_empty());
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

        let instances = build_marker_instances(&state, (0.0, 0.0));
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
            build_marker_instances(&state, (0.0, 0.0)).is_empty(),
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

        let instances = build_marker_instances(&state, (0.0, 0.0));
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

        let instances = build_marker_instances(&state, (0.0, 0.0));
        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].alpha, 0.4);
    }

    #[test]
    fn no_marker_layers_falls_back_to_implicit_default() {
        let mut state = RenderState::new();
        state.markers_mut().upsert(styled_marker(1, "cafe", 16.0));
        state.markers_mut().upsert(styled_marker(2, "hotel", 16.0));

        let instances = build_marker_instances(&state, (0.0, 0.0));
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
            build_marker_instances(&state, (0.0, 0.0)).is_empty(),
            "a layer out of its zoom range contributes nothing"
        );

        // Camera at zoom 15 → layer in range → the marker is emitted.
        state
            .set_camera(MapCamera::new(0.0, 0.0, 15.0).unwrap())
            .unwrap();
        assert_eq!(build_marker_instances(&state, (0.0, 0.0)).len(), 1);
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
}
