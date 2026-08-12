pub(crate) const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.02,
    g: 0.05,
    b: 0.12,
    a: 1.0,
};
// Raster tile pass: ONE instanced draw over a texture-2d-array. The per-vertex
// buffer is a static unit quad (`quad_uv` in [0,1]^2); every drawn tile — direct,
// ancestor sub-UV, child, or stale base — is ONE instance carrying its rotated NDC
// placement (`origin` + `edge_u`/`edge_v` basis vectors), a `uv_rect`
// (offset.xy + scale.zw) for ancestor sub-UV sampling, and the array `layer`. The
// map rotation is baked into the instance basis CPU-side (see `tile_instance`), so
// the shader stays a single mad; no per-frame uniform is needed.
pub(crate) const TILE_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    // Integer layer cannot be interpolated — flat-qualify it.
    @location(1) @interpolate(flat) layer: u32,
}

@group(0) @binding(0)
var tile_texture: texture_2d_array<f32>;

@group(0) @binding(1)
var tile_sampler: sampler;

@vertex
fn vs_main(
    @location(0) quad_uv: vec2<f32>,
    @location(1) origin: vec2<f32>,
    @location(2) edge_u: vec2<f32>,
    @location(3) edge_v: vec2<f32>,
    @location(4) uv_rect: vec4<f32>,
    @location(5) layer: u32,
) -> VertexOutput {
    var out: VertexOutput;
    // NDC placement: origin + u*edge_u + v*edge_v maps the unit quad onto the
    // (already rotation-baked) tile rect. See `tile_instance` for the CPU math.
    out.position = vec4<f32>(origin + quad_uv.x * edge_u + quad_uv.y * edge_v, 0.0, 1.0);
    // uv_rect.xy = uv offset, uv_rect.zw = uv scale (sub-UV for ancestor fallback).
    out.uv = uv_rect.xy + quad_uv * uv_rect.zw;
    out.layer = layer;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // encode_srgb (injected prelude) is the identity on an sRGB target (desktop, the
    // hardware encodes) and the sRGB OETF on a non-sRGB target (Android GL).
    return encode_srgb(textureSample(tile_texture, tile_sampler, in.uv, in.layer));
}
"#;
// The static unit-quad vertex layout: one `vec2<f32>` (`quad_uv`) at location 0.
pub(crate) const TILE_QUAD_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 1] =
    wgpu::vertex_attr_array![0 => Float32x2];
// Per-instance layout (step_mode Instance): origin, edge_u, edge_v (rotated NDC
// basis), uv_rect (sub-UV), and the array layer as a `u32`.
pub(crate) const TILE_INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    1 => Float32x2,
    2 => Float32x2,
    3 => Float32x2,
    4 => Float32x4,
    5 => Uint32,
];

// Vector render path: draws tessellated geometry with a per-tile transform
// (normalized tile-local -> clip space) supplied as a dynamic-offset uniform.
#[cfg(feature = "vector")]
pub(crate) const VECTOR_SHADER: &str = r#"
// `matrix` packs the column-major 2x2 as a vec4 (m00, m10, m01, m11). A vec4 has
// an unambiguous 16-byte layout across every backend's uniform rules, unlike a
// `mat2x2<f32>` whose column stride differs between std140 and WGSL/scalar
// layouts — so we reconstruct the multiply by hand.
struct TileTransform {
    matrix: vec4<f32>,
    offset: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> tile_transform: TileTransform;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    let m = tile_transform.matrix;
    let rotated = vec2<f32>(
        m.x * position.x + m.z * position.y,
        m.y * position.x + m.w * position.y,
    );
    out.position = vec4<f32>(rotated + tile_transform.offset, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // See TILE_SHADER: identity on an sRGB target, sRGB OETF on a non-sRGB target.
    return encode_srgb(in.color);
}
"#;
#[cfg(feature = "vector")]
pub(crate) const VECTOR_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4];
// Size of one `TileTransform` uniform: a `vec4<f32>` matrix (16 B) followed by a
// `vec2<f32>` offset at byte 16, padded to the struct's 16-byte alignment (32 B).
// Verified against naga's uniform layout for the shader's `TileTransform`.
#[cfg(feature = "vector")]
pub(crate) const TILE_TRANSFORM_SIZE: u64 = 32;

// sRGB-encode prelude injected ahead of every fragment shader. All shader colors are
// authored/sampled in LINEAR space, so the render target must re-encode linear->sRGB
// on store to look correct. A desktop sRGB surface format does this in hardware — the
// reference path — so there `encode_srgb` is the identity to avoid a double encode.
// The Android GL backend exposes only NON-sRGB swapchain formats and does not support
// the SURFACE_VIEW_FORMATS downlevel flag, so neither an sRGB surface nor an sRGB view
// of the swapchain is available; the OETF variant reproduces the missing hardware
// encode. Alpha is passed through (hardware sRGB targets encode RGB only). Which
// variant is prepended is chosen per pipeline from its target format's `is_srgb()`.
// (Blending on the non-sRGB path happens in sRGB space rather than the desktop's
// linear space; for opaque raster tiles this is a no-op, and only marker AA edges
// differ sub-perceptibly.)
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

/// The `encode_srgb` WGSL prelude for a pipeline whose target `is_srgb` state is
/// given: identity when the target is sRGB (hardware encodes), the sRGB OETF when it
/// is not (Android GL). Prepended to each fragment shader's source.
pub(crate) fn srgb_encode_prelude(target_is_srgb: bool) -> &'static str {
    if target_is_srgb {
        SRGB_ENCODE_IDENTITY
    } else {
        SRGB_ENCODE_OETF
    }
}

/// Apply the sRGB OETF to a clear color's RGB (alpha untouched), matching the
/// in-shader `encode_srgb` for the clear pass, which bypasses the fragment shader.
/// Used only on the non-sRGB (Android GL) path.
pub(crate) fn srgb_encode_color(color: wgpu::Color) -> wgpu::Color {
    fn encode(c: f64) -> f64 {
        let c = c.max(0.0);
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }
    wgpu::Color {
        r: encode(color.r),
        g: encode(color.g),
        b: encode(color.b),
        a: color.a,
    }
}
