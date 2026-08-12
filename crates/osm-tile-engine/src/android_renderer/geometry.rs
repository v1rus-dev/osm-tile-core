use osm_renderer::RenderViewport;

#[cfg(feature = "vector")]
use super::shaders::TILE_TRANSFORM_SIZE;

/// One vertex of the static unit quad (`quad_uv` in [0,1]^2). Six of these form
/// the two triangles every raster tile instance is drawn over.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct TileQuadVertex {
    quad_uv: [f32; 2],
}

/// The six unit-quad vertices (two triangles), ordered bl, br, tr, bl, tr, tl so
/// `quad_uv.x` runs left→right and `quad_uv.y` runs bottom→top — matching the UV
/// convention the instance's `uv_rect` and NDC basis are built against.
pub(crate) const TILE_UNIT_QUAD: [TileQuadVertex; 6] = [
    TileQuadVertex { quad_uv: [0.0, 0.0] },
    TileQuadVertex { quad_uv: [1.0, 0.0] },
    TileQuadVertex { quad_uv: [1.0, 1.0] },
    TileQuadVertex { quad_uv: [0.0, 0.0] },
    TileQuadVertex { quad_uv: [1.0, 1.0] },
    TileQuadVertex { quad_uv: [0.0, 1.0] },
];

/// Per-instance raster-tile data. `origin`/`edge_u`/`edge_v` place the unit quad in
/// NDC (`origin + u*edge_u + v*edge_v`) with the map rotation already baked in;
/// `uv_rect` is (uv offset.xy, uv scale.zw) for ancestor sub-UV sampling; `layer`
/// is the texture-array layer. All fields are `f32`/`u32`; size is 44 B (a multiple
/// of 4, every offset 4-aligned), so `bytes_of` is sound with no padding.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct TileInstanceRaw {
    origin: [f32; 2],
    edge_u: [f32; 2],
    edge_v: [f32; 2],
    uv_rect: [f32; 4],
    pub(crate) layer: u32,
}

/// GPU buffers for one tessellated mesh chunk (triangle-list, u16 indices).
#[cfg(feature = "vector")]
pub(crate) struct GpuMeshChunk {
    pub(crate) vertex_buffer: wgpu::Buffer,
    pub(crate) index_buffer: wgpu::Buffer,
    pub(crate) index_count: u32,
}

/// A vector tile uploaded to the GPU: its mesh chunks. Byte size is tracked by
/// the enclosing `SizedLruCache`, so it is not duplicated here.
#[cfg(feature = "vector")]
pub(crate) struct UploadedVectorTile {
    pub(crate) chunks: Vec<GpuMeshChunk>,
}

/// Per-tile vertex transform written into the dynamic-offset uniform buffer.
///
/// Laid out to match the WGSL `struct { matrix: vec4<f32>, offset: vec2<f32> }`
/// uniform: the column-major 2x2 is packed into a single `vec4` as
/// `(m00, m10, m01, m11)` at offset 0 (16 B), the `vec2` offset sits at byte 16,
/// and the struct is padded to its 16-byte alignment (32 B total). A `vec4`
/// carries the same 16-byte layout under every backend's uniform rules, so this
/// sidesteps the `mat2x2` column-stride ambiguity. All fields are `f32` with
/// zero-filled padding, so `bytes_of` is sound.
#[cfg(feature = "vector")]
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct TileTransform {
    pub(crate) matrix: [f32; 4],
    pub(crate) offset: [f32; 2],
    pub(crate) _pad: [f32; 2],
}

// The CPU struct must match the uniform slot size the shader reads.
#[cfg(feature = "vector")]
const _: () = assert!(std::mem::size_of::<TileTransform>() as u64 == TILE_TRANSFORM_SIZE);

/// Builds the dynamic-offset bind group for the vector transform uniform buffer.
/// Recreated whenever the buffer is recreated (grown).
#[cfg(feature = "vector")]
pub(crate) fn create_vector_transform_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("osm-map-renderer-vector-transform-bind-group"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: std::num::NonZeroU64::new(TILE_TRANSFORM_SIZE),
            }),
        }],
    })
}

pub(crate) struct TileDraw {
    // Texture-array layer holding this tile's pixels.
    pub(crate) layer: u32,
    pub(crate) uv_left: f32,
    pub(crate) uv_right: f32,
    pub(crate) uv_top: f32,
    pub(crate) uv_bottom: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TileQuad {
    pub(crate) screen_x_px: f32,
    pub(crate) screen_y_px: f32,
    pub(crate) size_px: f32,
    pub(crate) uv_left: f32,
    pub(crate) uv_right: f32,
    pub(crate) uv_top: f32,
    pub(crate) uv_bottom: f32,
}

/// Aspect-corrected screen-center rotation, precomputed once per frame from
/// `camera.bearing` and the surface dimensions and shared by the raster and
/// vector draw paths so they stay aligned. Applied to an NDC vec2 about the
/// focal point (`pivot`): `R_aspect·(p - pivot) + pivot` where
/// `R_aspect = S⁻¹·R(θ)·S` with `S = diag(halfW_px, halfH_px)` is a true visual
/// rotation once the aspect ratio is undone. The pivot is the visible region's
/// center in NDC — `(0, 0)` (surface center) when there are no content insets,
/// so the historical origin-pivot behavior is preserved. Identity at bearing 0
/// (pivot then irrelevant).
///
/// Marker contract: map rotation lives **only** in this tile-geometry stage and
/// is applied about the focal point. The CPU projection (osm-renderer) stays
/// north-up, so a future marker/overlay layer computes its anchor with the
/// north-up projection, then reuses **this** transform to rotate the anchor
/// **point only** — the marker sprite itself is drawn upright and never inherits
/// the tile rotation.
#[derive(Clone, Copy)]
pub(crate) struct ViewRotation {
    // NDC linear part (row form): x' = a*x + b*y, y' = d*x + e*y.
    pub(crate) a: f32,
    pub(crate) b: f32,
    pub(crate) d: f32,
    pub(crate) e: f32,
    // Rotation pivot in NDC (the focal point). The affine `apply` rotates about
    // it; `apply_linear` ignores it.
    pivot_x: f32,
    pivot_y: f32,
}

impl ViewRotation {
    fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            d: 0.0,
            e: 1.0,
            pivot_x: 0.0,
            pivot_y: 0.0,
        }
    }

    pub(crate) fn new(bearing_rad: f64, width: f32, height: f32, pivot_x: f32, pivot_y: f32) -> Self {
        if bearing_rad == 0.0 {
            return Self::identity();
        }
        let (sin, cos) = bearing_rad.sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        // hh/hw = height/width, hw/hh = width/height (the S⁻¹·R·S aspect terms).
        // The aspect uses the full surface dims; only the pivot shifts with the
        // content insets.
        Self {
            a: cos,
            b: -sin * (height / width),
            d: sin * (width / height),
            e: cos,
            pivot_x,
            pivot_y,
        }
    }

    /// Pure linear part `R_aspect·p` (no pivot translation). Used for the vector
    /// path's matrix columns, where the pivot's translation is folded into the
    /// separate `offset` term instead.
    #[inline]
    pub(crate) fn apply_linear(self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x + self.b * y, self.d * x + self.e * y)
    }

    /// Affine rotation about the pivot: `R_aspect·(p - pivot) + pivot`. Used for
    /// points (raster NDC corners, vector offset). Identity at bearing 0.
    #[inline]
    pub(crate) fn apply(self, x: f32, y: f32) -> (f32, f32) {
        let px = x - self.pivot_x;
        let py = y - self.pivot_y;
        (
            self.a * px + self.b * py + self.pivot_x,
            self.d * px + self.e * py + self.pivot_y,
        )
    }
}

/// Precompute the bearing's `(sin, cos)` for `tile_intersects_viewport`, hoisted
/// out of per-tile loops. `None` at bearing 0 selects the axis-aligned fast path.
pub(crate) fn viewport_rotation_trig(bearing_rad: f64) -> Option<(f32, f32)> {
    if bearing_rad == 0.0 {
        return None;
    }
    let (sin, cos) = bearing_rad.sin_cos();
    Some((sin as f32, cos as f32))
}

/// Tests whether a tile's screen rect overlaps the viewport. `rotation` carries
/// the precomputed `(sin, cos)` of the bearing so callers iterating over many
/// tiles compute the trig once; `None` means bearing 0 and takes the cheap
/// axis-aligned fast path.
pub(crate) fn tile_intersects_viewport(
    tile: &osm_renderer::VisibleTile,
    viewport: RenderViewport,
    rotation: Option<(f32, f32)>,
) -> bool {
    let width = viewport.width_px as f32;
    let height = viewport.height_px as f32;
    let Some((sin, cos)) = rotation else {
        return tile.screen_x_px + tile.size_px > 0.0
            && tile.screen_x_px < width
            && tile.screen_y_px + tile.size_px > 0.0
            && tile.screen_y_px < height;
    };

    // Rotate the tile's screen-rect corners about the focal point, then test the
    // rotated AABB against the viewport, so tiles that swing into view under
    // rotation are not culled. In pixel space the aspect-corrected GPU rotation
    // is a pure rotation about the focal point (the S⁻¹·R·S aspect scaling
    // cancels when mapping pixel -> NDC -> pixel), so we rotate raw pixel offsets
    // here. The focal point is the surface center at zero insets.
    let (focal_x, focal_y) = viewport.focal_px();
    let center_x = focal_x as f32;
    let center_y = focal_y as f32;
    let corners = [
        (tile.screen_x_px, tile.screen_y_px),
        (tile.screen_x_px + tile.size_px, tile.screen_y_px),
        (
            tile.screen_x_px + tile.size_px,
            tile.screen_y_px + tile.size_px,
        ),
        (tile.screen_x_px, tile.screen_y_px + tile.size_px),
    ];
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (px, py) in corners {
        let dx = px - center_x;
        let dy = py - center_y;
        let rotated_x = cos * dx + sin * dy + center_x;
        let rotated_y = -sin * dx + cos * dy + center_y;
        min_x = min_x.min(rotated_x);
        max_x = max_x.max(rotated_x);
        min_y = min_y.min(rotated_y);
        max_y = max_y.max(rotated_y);
    }
    max_x > 0.0 && min_x < width && max_y > 0.0 && min_y < height
}

/// Builds one raster-tile instance from a screen-space quad, baking the per-frame
/// map rotation into the NDC basis. The unit quad `(u, v)` maps to NDC as
/// `origin + u*edge_u + v*edge_v`, which is identical to rotating the four
/// axis-aligned NDC corners (the previous `tile_vertices` path): `origin` is the
/// bottom-left corner via the affine `apply` (rotation about the focal pivot), and
/// `edge_u`/`edge_v` are the rect's width/height vectors through the linear part
/// only (`apply_linear`), so the translation is carried once by `origin`. Identity
/// at bearing 0. `uv_rect` packs (uv offset.xy, uv scale.zw) for ancestor sub-UV.
pub(crate) fn tile_instance(
    quad: TileQuad,
    config: &wgpu::SurfaceConfiguration,
    rotation: ViewRotation,
    layer: u32,
) -> TileInstanceRaw {
    let width = config.width as f32;
    let height = config.height as f32;
    let left = quad.screen_x_px / width * 2.0 - 1.0;
    let right = (quad.screen_x_px + quad.size_px) / width * 2.0 - 1.0;
    let top = 1.0 - quad.screen_y_px / height * 2.0;
    let bottom = 1.0 - (quad.screen_y_px + quad.size_px) / height * 2.0;

    let origin = rotation.apply(left, bottom);
    let edge_u = rotation.apply_linear(right - left, 0.0);
    let edge_v = rotation.apply_linear(0.0, top - bottom);

    TileInstanceRaw {
        origin: [origin.0, origin.1],
        edge_u: [edge_u.0, edge_u.1],
        edge_v: [edge_v.0, edge_v.1],
        uv_rect: [
            quad.uv_left,
            quad.uv_bottom,
            quad.uv_right - quad.uv_left,
            quad.uv_top - quad.uv_bottom,
        ],
        layer,
    }
}

pub(crate) fn bytes_of<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}
