//! In-house wgpu renderer for egui's tessellated output (replaces egui-wgpu).

use std::borrow::Cow;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::ops::Range;

// --- In-house egui renderer (replaces egui-wgpu) --------------------------
// A faithful port of the subset of egui-wgpu 0.35's `Renderer` (matching our
// pinned egui) that the HUD needs, running on the ENGINE's own wgpu so the
// overlay never pins a wgpu version of its own. Covers mesh primitives with
// scissor clipping and egui-managed textures (font atlas + partial updates).
// Deliberate omissions vs egui-wgpu, all safe because the HUD never exercises
// them: `Primitive::Callback` (skipped, not panicked on — the HUD emits only
// meshes); user/native textures (the HUD uses only egui-managed textures); and
// the dithering / predictable-texture-filtering shader paths (both are always
// off here). sRGB/gamma handling and premultiplied-alpha blending are preserved
// exactly.

// egui vertex/fragment WGSL, ported from egui-wgpu 0.35's `egui.wgsl`. The vertex
// stage maps a position in points → NDC via the `screen_size` uniform and unpacks
// the packed-u32 gamma-space color. Two fragment entry points mirror egui: the
// gamma-framebuffer one (selected for a NON-sRGB target, our case) writes gamma
// colors straight out; the linear-framebuffer one (sRGB target) converts gamma →
// linear so the target's sRGB OETF cancels it back. Premultiplied alpha is done
// by the pipeline blend state, not the shader.
const EGUI_SHADER: &str = r#"
struct VertexOutput {
    @location(0) tex_coord: vec2<f32>,
    @location(1) color: vec4<f32>, // gamma 0-1, premultiplied
    @builtin(position) position: vec4<f32>,
};

struct Locals {
    screen_size: vec2<f32>, // in points
    _padding: vec2<u32>,    // pad to 16 bytes (uniform layout)
};
@group(0) @binding(0) var<uniform> r_locals: Locals;

// 0-1 linear from 0-1 sRGB gamma.
fn linear_from_gamma_rgb(srgb: vec3<f32>) -> vec3<f32> {
    let cutoff = srgb < vec3<f32>(0.04045);
    let lower = srgb / vec3<f32>(12.92);
    let higher = pow((srgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    return select(higher, lower, cutoff);
}

// [u8; 4] sRGB packed as u32 -> [r, g, b, a] in 0..1.
fn unpack_color(color: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(color & 255u),
        f32((color >> 8u) & 255u),
        f32((color >> 16u) & 255u),
        f32((color >> 24u) & 255u),
    ) / 255.0;
}

fn position_from_screen(screen_pos: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(
        2.0 * screen_pos.x / r_locals.screen_size.x - 1.0,
        1.0 - 2.0 * screen_pos.y / r_locals.screen_size.y,
        0.0,
        1.0,
    );
}

@vertex
fn vs_main(
    @location(0) a_pos: vec2<f32>,
    @location(1) a_tex_coord: vec2<f32>,
    @location(2) a_color: u32,
) -> VertexOutput {
    var out: VertexOutput;
    out.tex_coord = a_tex_coord;
    out.color = unpack_color(a_color);
    out.position = position_from_screen(a_pos);
    return out;
}

@group(1) @binding(0) var r_tex_color: texture_2d<f32>;
@group(1) @binding(1) var r_tex_sampler: sampler;

// sRGB (linear-aware) target: convert gamma -> linear.
@fragment
fn fs_main_linear_framebuffer(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_gamma = textureSample(r_tex_color, r_tex_sampler, in.tex_coord);
    let out_color_gamma = in.color * tex_gamma;
    let out_color_linear = linear_from_gamma_rgb(out_color_gamma.rgb);
    return vec4<f32>(out_color_linear, out_color_gamma.a);
}

// Non-sRGB ("gamma") target: write gamma colors directly (egui's preferred path).
@fragment
fn fs_main_gamma_framebuffer(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_gamma = textureSample(r_tex_color, r_tex_sampler, in.tex_coord);
    return in.color * tex_gamma;
}
"#;

// Matches egui-wgpu's initial dynamic-buffer sizes (1024 verts, 1024 triangles).
const VERTEX_BUFFER_START_CAPACITY: u64 =
    (std::mem::size_of::<egui::epaint::Vertex>() * 1024) as u64;
const INDEX_BUFFER_START_CAPACITY: u64 = (std::mem::size_of::<u32>() * 1024 * 3) as u64;

/// Screen geometry for a frame — mirrors egui-wgpu's `ScreenDescriptor`.
pub(crate) struct ScreenDescriptor {
    /// Framebuffer size in physical pixels.
    pub(crate) size_in_pixels: [u32; 2],
    /// High-DPI scale factor (physical pixels per logical point).
    pub(crate) pixels_per_point: f32,
}

impl ScreenDescriptor {
    fn screen_size_in_points(&self) -> [f32; 2] {
        [
            self.size_in_pixels[0] as f32 / self.pixels_per_point,
            self.size_in_pixels[1] as f32 / self.pixels_per_point,
        ]
    }
}

/// A GPU texture + its bind group, keyed by `egui::TextureId`. Only egui-managed
/// textures are stored (the HUD registers no native/user textures), so both
/// fields are always present.
struct TextureEntry {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    options: egui::epaint::textures::TextureOptions,
}

pub(crate) struct EguiPaintRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    textures: HashMap<egui::TextureId, TextureEntry>,
    samplers: HashMap<egui::epaint::textures::TextureOptions, wgpu::Sampler>,

    vertex_buffer: wgpu::Buffer,
    vertex_capacity: u64,
    index_buffer: wgpu::Buffer,
    index_capacity: u64,
    // Reused per-frame scratch: concatenated vertex/index bytes plus the per-mesh
    // byte sub-ranges into each buffer (kept so `render` can bind slices).
    vertex_scratch: Vec<u8>,
    index_scratch: Vec<u8>,
    vertex_slices: Vec<Range<usize>>,
    index_slices: Vec<Range<usize>>,
    // Last uploaded screen size, to skip redundant uniform writes (egui does this).
    prev_screen_size: [f32; 2],
}

impl EguiPaintRenderer {
    pub(crate) fn new(device: &wgpu::Device, output_color_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("egui"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(EGUI_SHADER)),
        });

        // Uniform buffer is 16 bytes (vec2<f32> screen_size + 8 bytes padding),
        // zero-initialized (wgpu zeroes new buffers, matching the shader default).
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui_uniform_buffer"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("egui_uniform_bind_group_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                        ty: wgpu::BufferBindingType::Uniform,
                    },
                    count: None,
                }],
            });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("egui_uniform_bind_group"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: None,
                }),
            }],
        });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("egui_texture_bind_group_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("egui_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&texture_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("egui_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    // 2xf32 pos, 2xf32 uv, 4xu8 unorm color packed as u32 = 20 bytes.
                    array_stride: 5 * 4,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Uint32],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::default(),
                // egui is not winding-consistent, so backface culling stays off.
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::default(),
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if output_color_format.is_srgb() {
                    "fs_main_linear_framebuffer"
                } else {
                    "fs_main_gamma_framebuffer"
                }),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_color_format,
                    // Premultiplied-alpha blend, identical to egui-wgpu.
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_buffer,
            uniform_bind_group,
            texture_bind_group_layout,
            textures: HashMap::new(),
            samplers: HashMap::new(),
            vertex_buffer: create_vertex_buffer(device, VERTEX_BUFFER_START_CAPACITY),
            vertex_capacity: VERTEX_BUFFER_START_CAPACITY,
            index_buffer: create_index_buffer(device, INDEX_BUFFER_START_CAPACITY),
            index_capacity: INDEX_BUFFER_START_CAPACITY,
            vertex_scratch: Vec::new(),
            index_scratch: Vec::new(),
            vertex_slices: Vec::new(),
            index_slices: Vec::new(),
            // Buffers start zeroed, so the "previous" size is [0, 0] — the first
            // real frame differs and triggers the initial uniform write.
            prev_screen_size: [0.0, 0.0],
        }
    }

    /// Apply one egui texture delta (font atlas at `TextureId::Managed(0)` or a
    /// partial `pos` patch). Mirrors egui-wgpu's `Renderer::update_texture`.
    pub(crate) fn update_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: egui::TextureId,
        delta: &egui::epaint::ImageDelta,
    ) {
        let width = delta.image.width() as u32;
        let height = delta.image.height() as u32;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let pixels = match &delta.image {
            egui::epaint::ImageData::Color(image) => &image.pixels,
        };
        // SAFETY: `Color32` is `#[repr(C)]` over `[u8; 4]` (POD, every bit pattern
        // valid), so viewing a `&[Color32]` as raw bytes is sound. Native-endian
        // matches the GPU on this (little-endian) desktop target, as egui's own
        // bytemuck cast also assumes.
        let data: &[u8] = unsafe { pod_bytes(pixels) };

        let (texture, origin, reuse_bind_group) = if let Some(pos) = delta.pos {
            // Partial update: reuse the existing texture; reuse its bind group too
            // unless the sampler options changed.
            let entry = self
                .textures
                .remove(&id)
                .expect("egui overlay: partial update of an unallocated texture");
            let origin = wgpu::Origin3d {
                x: pos[0] as u32,
                y: pos[1] as u32,
                z: 0,
            };
            let reuse = if delta.options == entry.options {
                Some(entry.bind_group)
            } else {
                None
            };
            (entry.texture, origin, reuse)
        } else {
            // Full update: (re)create the texture at exactly the delta's size, or
            // glyph UVs (normalized by the CPU atlas size) would sample wrong rows.
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("egui_texture"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
            });
            (texture, wgpu::Origin3d::ZERO, None)
        };

        let bind_group = reuse_bind_group.unwrap_or_else(|| {
            let sampler = self
                .samplers
                .entry(delta.options)
                .or_insert_with(|| create_sampler(delta.options, device));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("egui_texture_bind_group"),
                layout: &self.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &texture.create_view(&wgpu::TextureViewDescriptor::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            size,
        );

        self.textures.insert(
            id,
            TextureEntry {
                texture,
                bind_group,
                options: delta.options,
            },
        );
    }

    /// Free a texture. Called AFTER rendering (egui's ordering) so a freed texture
    /// is never referenced mid-pipeline.
    pub(crate) fn free_texture(&mut self, id: &egui::TextureId) {
        if let Some(entry) = self.textures.remove(id) {
            entry.texture.destroy();
        }
    }

    /// Upload uniform + vertex + index data. Must be called before `render`.
    /// Uses `queue.write_buffer`, which the queue orders ahead of the caller's
    /// subsequent `submit`, so the overlay pass reads fresh data.
    pub(crate) fn update_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        paint_jobs: &[egui::ClippedPrimitive],
        screen: &ScreenDescriptor,
    ) {
        let screen_size = screen.screen_size_in_points();
        if screen_size != self.prev_screen_size {
            // 16-byte uniform: screen_size (2xf32) then 8 bytes of padding left 0.
            let mut bytes = [0u8; 16];
            bytes[0..4].copy_from_slice(&screen_size[0].to_ne_bytes());
            bytes[4..8].copy_from_slice(&screen_size[1].to_ne_bytes());
            queue.write_buffer(&self.uniform_buffer, 0, &bytes);
            self.prev_screen_size = screen_size;
        }

        self.vertex_scratch.clear();
        self.index_scratch.clear();
        self.vertex_slices.clear();
        self.index_slices.clear();

        for egui::ClippedPrimitive { primitive, .. } in paint_jobs {
            // Only meshes contribute buffer data; callbacks are skipped so the
            // slice iterators in `render` stay aligned with the mesh primitives.
            if let egui::epaint::Primitive::Mesh(mesh) = primitive {
                let v_start = self.vertex_scratch.len();
                // SAFETY: `epaint::Vertex` is `#[repr(C)]` POD (2xPos2 + Color32,
                // 20 bytes, no padding), sound to view as bytes; same native-endian
                // assumption as egui's bytemuck cast.
                self.vertex_scratch
                    .extend_from_slice(unsafe { pod_bytes(&mesh.vertices) });
                self.vertex_slices.push(v_start..self.vertex_scratch.len());

                let i_start = self.index_scratch.len();
                // SAFETY: `&[u32]` -> `&[u8]`, POD, native-endian as above.
                self.index_scratch
                    .extend_from_slice(unsafe { pod_bytes(&mesh.indices) });
                self.index_slices.push(i_start..self.index_scratch.len());
            }
        }

        if !self.index_scratch.is_empty() {
            let needed = self.index_scratch.len() as u64;
            if self.index_capacity < needed {
                // Grow by doubling (min needed), matching egui-wgpu.
                self.index_capacity = (self.index_capacity * 2).max(needed);
                self.index_buffer = create_index_buffer(device, self.index_capacity);
            }
            queue.write_buffer(&self.index_buffer, 0, &self.index_scratch);
        }
        if !self.vertex_scratch.is_empty() {
            let needed = self.vertex_scratch.len() as u64;
            if self.vertex_capacity < needed {
                self.vertex_capacity = (self.vertex_capacity * 2).max(needed);
                self.vertex_buffer = create_vertex_buffer(device, self.vertex_capacity);
            }
            queue.write_buffer(&self.vertex_buffer, 0, &self.vertex_scratch);
        }
    }

    /// Draw the tessellated primitives into an existing render pass. `render_pass`
    /// is `'static` (via `forget_lifetime`); wgpu keeps referenced resources alive.
    /// `update_buffers` MUST have been called first.
    pub(crate) fn render(
        &self,
        render_pass: &mut wgpu::RenderPass<'static>,
        paint_jobs: &[egui::ClippedPrimitive],
        screen: &ScreenDescriptor,
    ) {
        let pixels_per_point = screen.pixels_per_point;
        let size_in_pixels = screen.size_in_pixels;

        let mut index_slices = self.index_slices.iter();
        let mut vertex_slices = self.vertex_slices.iter();
        let mut needs_reset = true;

        for egui::ClippedPrimitive {
            clip_rect,
            primitive,
        } in paint_jobs
        {
            if needs_reset {
                render_pass.set_viewport(
                    0.0,
                    0.0,
                    size_in_pixels[0] as f32,
                    size_in_pixels[1] as f32,
                    0.0,
                    1.0,
                );
                render_pass.set_pipeline(&self.pipeline);
                render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                needs_reset = false;
            }

            match primitive {
                egui::epaint::Primitive::Mesh(mesh) => {
                    // Advance both iterators regardless of scissor, keeping them
                    // aligned with the per-mesh slices recorded in update_buffers.
                    let index_slice = index_slices
                        .next()
                        .expect("egui overlay: update_buffers must run before render");
                    let vertex_slice = vertex_slices
                        .next()
                        .expect("egui overlay: update_buffers must run before render");

                    let rect = ScissorRect::new(clip_rect, pixels_per_point, size_in_pixels);
                    if rect.width == 0 || rect.height == 0 {
                        // Skip zero-sized clip areas (nothing visible).
                        continue;
                    }
                    render_pass.set_scissor_rect(rect.x, rect.y, rect.width, rect.height);

                    if let Some(entry) = self.textures.get(&mesh.texture_id) {
                        render_pass.set_bind_group(1, &entry.bind_group, &[]);
                        render_pass.set_index_buffer(
                            self.index_buffer
                                .slice(index_slice.start as u64..index_slice.end as u64),
                            wgpu::IndexFormat::Uint32,
                        );
                        render_pass.set_vertex_buffer(
                            0,
                            self.vertex_buffer
                                .slice(vertex_slice.start as u64..vertex_slice.end as u64),
                        );
                        render_pass.draw_indexed(0..mesh.indices.len() as u32, 0, 0..1);
                    } else {
                        log::warn!("egui overlay: missing texture {:?}", mesh.texture_id);
                    }
                }
                // The HUD emits no paint callbacks; skip gracefully (no panic).
                egui::epaint::Primitive::Callback(_) => {}
            }
        }

        render_pass.set_scissor_rect(0, 0, size_in_pixels[0], size_in_pixels[1]);
    }
}

/// View a slice of `#[repr(C)]` plain-old-data as raw bytes for GPU upload.
///
/// # Safety
/// `T` must be `#[repr(C)]` POD with no padding and no invalid bit patterns
/// (used here only for `epaint::Vertex`, `Color32`, and `u32`). Byte order is
/// native-endian, matching the little-endian desktop target and egui's own cast.
unsafe fn pod_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

fn create_sampler(
    options: egui::epaint::textures::TextureOptions,
    device: &wgpu::Device,
) -> wgpu::Sampler {
    use egui::epaint::textures::{TextureFilter, TextureWrapMode};
    let convert = |filter: TextureFilter| match filter {
        TextureFilter::Nearest => wgpu::FilterMode::Nearest,
        TextureFilter::Linear => wgpu::FilterMode::Linear,
    };
    let address_mode = match options.wrap_mode {
        TextureWrapMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        TextureWrapMode::Repeat => wgpu::AddressMode::Repeat,
        TextureWrapMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("egui_sampler"),
        mag_filter: convert(options.magnification),
        min_filter: convert(options.minification),
        address_mode_u: address_mode,
        address_mode_v: address_mode,
        ..Default::default()
    })
}

fn create_vertex_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("egui_vertex_buffer"),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        size,
        mapped_at_creation: false,
    })
}

fn create_index_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("egui_index_buffer"),
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        size,
        mapped_at_creation: false,
    })
}

/// A clip rectangle in physical pixels. Ported from egui-wgpu's `ScissorRect`.
struct ScissorRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl ScissorRect {
    fn new(clip_rect: &egui::epaint::Rect, pixels_per_point: f32, target_size: [u32; 2]) -> Self {
        // Scale to physical pixels, round, then clamp to the framebuffer.
        let clip_min_x = (pixels_per_point * clip_rect.min.x).round() as u32;
        let clip_min_y = (pixels_per_point * clip_rect.min.y).round() as u32;
        let clip_max_x = (pixels_per_point * clip_rect.max.x).round() as u32;
        let clip_max_y = (pixels_per_point * clip_rect.max.y).round() as u32;

        let clip_min_x = clip_min_x.clamp(0, target_size[0]);
        let clip_min_y = clip_min_y.clamp(0, target_size[1]);
        let clip_max_x = clip_max_x.clamp(clip_min_x, target_size[0]);
        let clip_max_y = clip_max_y.clamp(clip_min_y, target_size[1]);

        Self {
            x: clip_min_x,
            y: clip_min_y,
            width: clip_max_x - clip_min_x,
            height: clip_max_y - clip_min_y,
        }
    }
}
