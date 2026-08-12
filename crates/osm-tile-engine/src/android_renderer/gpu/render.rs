use osm_core::TileId;
use osm_loader::TileFormat;

use super::super::geometry::{TileDraw, TileInstanceRaw, TileQuad, ViewRotation, tile_instance};
#[cfg(feature = "vector")]
use super::super::geometry::{TileTransform, bytes_of, create_vector_transform_bind_group};
use super::super::logging::log_error;
use super::super::shaders::{CLEAR_COLOR, srgb_encode_color};
#[cfg(feature = "vector")]
use super::super::shaders::TILE_TRANSFORM_SIZE;
use super::super::telemetry::RenderStats;
use super::GpuSurface;

impl GpuSurface {
    // The map render entry point: tile/vector/marker passes share one encoder +
    // per-frame camera scalars, so a wide parameter list is inherent here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render(
        &mut self,
        visible_tiles: Option<&[osm_renderer::VisibleTile]>,
        stale_tiles: &[osm_renderer::VisibleTile],
        mode: TileFormat,
        bearing_rad: f64,
        focal_ndc: (f32, f32),
        // Continuous camera zoom + camera center in the zoom-0 world-pixel space:
        // the marker pass needs them to build its per-frame uniform (the tile/vector
        // paths pre-bake positions CPU-side and don't). Cheap to thread even when
        // the marker pass is inactive.
        zoom: f64,
        center_z0: (f64, f64),
    ) -> Option<RenderStats> {
        self.config.as_ref()?;

        // Aspect-corrected rotation about the focal point (NDC), computed once and
        // shared by both draw paths so raster and vector stay aligned. Identity at
        // bearing 0; focal `(0, 0)` = surface center when there are no insets.
        let rotation = {
            let config = self
                .config
                .as_ref()
                .expect("surface configuration should exist");
            ViewRotation::new(
                bearing_rad,
                config.width as f32,
                config.height as f32,
                focal_ndc.0,
                focal_ndc.1,
            )
        };

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                if let Some(config) = self.config.clone() {
                    self.surface.configure(&self.device, &config);
                }
                return None;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return None;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log_error("Android wgpu surface returned a validation error");
                return None;
            }
        };

        // The map renders straight into the swapchain's own format. On desktop that
        // format is sRGB, so the hardware performs the linear->sRGB encode. On Android
        // (GL) it is non-sRGB and the fragment shaders do the encode themselves (see
        // `encode_srgb`) — the swapchain format could not be an sRGB one nor viewed as
        // sRGB (no SURFACE_VIEW_FORMATS on the GL backend).
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // The clear color is authored in linear space (like every color the shaders
        // emit). A desktop sRGB render target hardware-encodes it linear->sRGB; a
        // non-sRGB target (Android GL) stores it raw, which would show a too-dark
        // background. Match desktop by pre-encoding the clear color on the non-sRGB
        // path (mirrors the in-shader `encode_srgb`, which the clear pass bypasses).
        let clear_color = if self.surface_is_srgb {
            CLEAR_COLOR
        } else {
            srgb_encode_color(CLEAR_COLOR)
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("osm-map-renderer-clear-encoder"),
            });
        {
            let _render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("osm-map-renderer-clear-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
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

        let mut stats = visible_tiles
            .map(|tiles| RenderStats {
                visible_tiles: tiles.len(),
                ..Default::default()
            })
            .unwrap_or_default();

        match mode {
            // Raster path — one texture-2d-array bind + a single instanced draw over
            // all quads. Every quad (stale base, direct, ancestor sub-UV, child) is
            // one `TileInstanceRaw`; instance order IS paint order (no depth buffer,
            // opaque tiles, ALPHA_BLENDING), so stale/ancestor are pushed first and
            // current tiles later paint over them — matching the old per-tile loop.
            TileFormat::Raster => {
                let config = self
                    .config
                    .as_ref()
                    .expect("surface configuration should exist")
                    .clone();
                let mut instances: Vec<TileInstanceRaw> = Vec::new();

                for stale_tile in stale_tiles {
                    let Some(tile_draw) = self.resolve_tile_draw(stale_tile.id) else {
                        continue;
                    };
                    instances.push(tile_instance(
                        TileQuad {
                            screen_x_px: stale_tile.screen_x_px,
                            screen_y_px: stale_tile.screen_y_px,
                            size_px: stale_tile.size_px,
                            uv_left: tile_draw.uv_left,
                            uv_right: tile_draw.uv_right,
                            uv_top: tile_draw.uv_top,
                            uv_bottom: tile_draw.uv_bottom,
                        },
                        &config,
                        rotation,
                        tile_draw.layer,
                    ));
                }

                if let Some(visible_tiles) = visible_tiles {
                    let mut missing_tiles = 0_usize;

                    for visible_tile in visible_tiles {
                        let has_direct_tile = self.uploaded_tiles.contains_key(&visible_tile.id);
                        if let Some(tile_draw) = self.resolve_tile_draw(visible_tile.id) {
                            instances.push(tile_instance(
                                TileQuad {
                                    screen_x_px: visible_tile.screen_x_px,
                                    screen_y_px: visible_tile.screen_y_px,
                                    size_px: visible_tile.size_px,
                                    uv_left: tile_draw.uv_left,
                                    uv_right: tile_draw.uv_right,
                                    uv_top: tile_draw.uv_top,
                                    uv_bottom: tile_draw.uv_bottom,
                                },
                                &config,
                                rotation,
                                tile_draw.layer,
                            ));
                            if has_direct_tile {
                                stats.drawn_visible_tile_ids.push(visible_tile.id);
                            }
                            continue;
                        }

                        let child_draws = self.resolve_child_tile_draws(visible_tile.id);
                        if child_draws.is_empty() {
                            missing_tiles += 1;
                            continue;
                        }

                        let child_size_px = visible_tile.size_px * 0.5;
                        for (quadrant_x, quadrant_y, tile_draw) in child_draws {
                            instances.push(tile_instance(
                                TileQuad {
                                    screen_x_px: visible_tile.screen_x_px
                                        + quadrant_x as f32 * child_size_px,
                                    screen_y_px: visible_tile.screen_y_px
                                        + quadrant_y as f32 * child_size_px,
                                    size_px: child_size_px,
                                    uv_left: tile_draw.uv_left,
                                    uv_right: tile_draw.uv_right,
                                    uv_top: tile_draw.uv_top,
                                    uv_bottom: tile_draw.uv_bottom,
                                },
                                &config,
                                rotation,
                                tile_draw.layer,
                            ));
                        }
                    }

                    stats.missing_tiles = missing_tiles;
                }

                if !instances.is_empty() {
                    stats.drawn_tiles = instances.len();
                    self.ensure_tile_instance_buffer_capacity(
                        (instances.len() * std::mem::size_of::<TileInstanceRaw>()) as u64,
                    );
                    self.write_tile_instances(&instances);
                    let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("osm-map-renderer-tile-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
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
                    render_pass.set_pipeline(&self.quad_pipeline);
                    // One bind group (the whole texture array + sampler), the static
                    // unit quad, the per-frame instance buffer — then a SINGLE draw of
                    // all instances (was ~72+ draws, one per tile).
                    render_pass.set_bind_group(0, &self.tile_array_bind_group, &[]);
                    render_pass.set_vertex_buffer(0, self.tile_unit_quad_buffer.slice(..));
                    let instance_bytes =
                        (instances.len() * std::mem::size_of::<TileInstanceRaw>()) as u64;
                    render_pass
                        .set_vertex_buffer(1, self.tile_instance_buffer.slice(0..instance_bytes));
                    render_pass.draw(0..6, 0..instances.len() as u32);
                }
            }
            // Vector path — tessellated geometry with per-tile transform uniforms.
            // No missing-tile/child fallback (MVP): a tile draws only once its
            // mesh is uploaded. When `vector` is off there are no vector tiles, so
            // only the clear pass above runs.
            TileFormat::Vector => {
                #[cfg(feature = "vector")]
                self.render_vector(
                    &view,
                    &mut encoder,
                    visible_tiles,
                    stale_tiles,
                    rotation,
                    &mut stats,
                );
            }
        }

        // Marker pass — an explicit step after the tile/vector pass (`LoadOp::Load`,
        // same encoder, before overlay + the single submit). This interim explicit
        // ordering IS the Phase-0 form (spec §Layer-stack integration); the full
        // data-driven `Tile < Vector < Marker` layer walk is T-10. The instance
        // buffer was (re)uploaded before this call only if `markers_dirty`; here we
        // just refresh the per-frame camera uniform and issue the single draw.
        #[cfg(feature = "marker-render")]
        self.render_markers(&view, &mut encoder, rotation, focal_ndc, zoom, center_z0);

        // Composite the desktop overlay (if any) into the same frame, using the
        // same encoder + swapchain view, so it lands in the single submit below.
        // Take/put-back avoids borrowing `self.overlay` while also borrowing
        // `self.device`/`self.queue`/`self.config`.
        #[cfg(not(target_os = "android"))]
        if let Some(mut overlay) = self.overlay.take() {
            let config = self
                .config
                .as_ref()
                .expect("surface configuration should exist");
            // Composite egui into a non-sRGB view of the same swapchain texture so
            // its premultiplied-alpha output isn't gamma-corrected a second time
            // (configure() whitelisted this view format). The map already drew into
            // the sRGB `view`; when the surface isn't sRGB the stripped format
            // equals the surface format, so this degrades to a plain view.
            let overlay_view = if config.format.is_srgb() {
                frame.texture.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(config.format.remove_srgb_suffix()),
                    ..Default::default()
                })
            } else {
                frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            overlay.paint(
                &self.device,
                &self.queue,
                &mut encoder,
                &overlay_view,
                config,
            );
            self.overlay = Some(overlay);
        }

        self.queue.submit(Some(encoder.finish()));
        // wgpu 30 moved SurfaceTexture::present() onto the queue.
        self.queue.present(frame);
        Some(stats)
    }

    /// Encode the marker pass into the shared frame encoder. Refreshes the per-frame
    /// camera uniform from the SHARED `ViewRotation` (one rotation impl — the vertex
    /// shader reproduces `project_geo_to_screen` from these terms, guarded by the
    /// pure↔`ViewRotation` equivalence test), then issues the single instanced draw.
    #[cfg(feature = "marker-render")]
    fn render_markers(
        &mut self,
        view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
        rotation: ViewRotation,
        // Inset-aware focal point (NDC) that `render` computed from
        // `viewport.focal_px()` — the SAME anchor the tile/vector paths and
        // `project_geo_to_screen` use. Threaded in directly instead of recovered
        // from `rotation.pivot`: at bearing 0 `ViewRotation::new` returns identity
        // with `pivot = (0, 0)` (full-surface center), which discards the content
        // insets and offsets markers from their geo point. `rotation` is used only
        // for the linear terms (a, b, d, e); its pivot must not drive the anchor.
        focal_ndc: (f32, f32),
        zoom: f64,
        center_z0: (f64, f64),
    ) {
        let Some(config) = self.config.as_ref() else {
            return;
        };
        let width = config.width as f32;
        let height = config.height as f32;
        // Floating-origin residual: `R − camera_center` in f64, cast small. Summed
        // with each instance's `rel_offset_z0` in the shader (see MarkerUniform).
        let origin_minus_center = (
            self.marker_origin_z0.0 - center_z0.0,
            self.marker_origin_z0.1 - center_z0.1,
        );
        let uniform = Self::build_marker_uniform(
            rotation,
            focal_ndc,
            width,
            height,
            origin_minus_center,
            zoom,
        );
        self.markers.write_uniform(&self.queue, &uniform);
        self.markers.encode(encoder, view);
    }

    /// Pure builder for the per-frame `MarkerUniform` (no GPU/`self`), extracted so
    /// the anchor math is unit-testable without a device. `focal_ndc` is the
    /// inset-aware focal `render` passes through; `focal_px` is derived from it (NOT
    /// from `rotation.pivot`, which is `(0, 0)` at bearing 0 and would ignore content
    /// insets). `rotation` contributes only the linear terms `(a, b, d, e)`.
    #[cfg(feature = "marker-render")]
    pub(crate) fn build_marker_uniform(
        rotation: ViewRotation,
        focal_ndc: (f32, f32),
        width: f32,
        height: f32,
        origin_minus_center: (f64, f64),
        zoom: f64,
    ) -> crate::marker_render::MarkerUniform {
        let focal_px = (
            (focal_ndc.0 + 1.0) * 0.5 * width,
            (1.0 - focal_ndc.1) * 0.5 * height,
        );
        crate::marker_render::MarkerUniform {
            origin_minus_center: [origin_minus_center.0 as f32, origin_minus_center.1 as f32],
            focal_px: [focal_px.0, focal_px.1],
            viewport_px: [width, height],
            focal_ndc: [focal_ndc.0, focal_ndc.1],
            rot: [rotation.a, rotation.b, rotation.d, rotation.e],
            scale: 2.0_f32.powf(zoom as f32),
            zoom: zoom as f32,
            _pad: [0.0, 0.0],
        }
    }

    /// Draws the uploaded vector meshes for the current camera. Packs one
    /// `TileTransform` per drawn tile into the persistent dynamic-offset uniform
    /// buffer (grown only when the tile count outstrips capacity — no per-frame
    /// allocation), then issues one indexed draw per mesh chunk. Iterates stale
    /// tiles then visible tiles to match the raster draw order.
    #[cfg(feature = "vector")]
    fn render_vector(
        &mut self,
        view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
        visible_tiles: Option<&[osm_renderer::VisibleTile]>,
        stale_tiles: &[osm_renderer::VisibleTile],
        rotation: ViewRotation,
        stats: &mut RenderStats,
    ) {
        let Some(config) = self.config.as_ref() else {
            return;
        };
        let width = config.width as f32;
        let height = config.height as f32;

        // Each transform occupies one dynamic-offset slot, padded to the device's
        // minimum uniform-buffer offset alignment (typically 256 bytes).
        let alignment = self
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(TILE_TRANSFORM_SIZE as u32) as u64;

        // Collect the tiles that have an uploaded mesh, in draw order, touching
        // the LRU as we go. `visible` marks the ones that count as drawn.
        let mut draws: Vec<(TileId, TileTransform, bool)> = Vec::new();
        let push_tile = |tile: &osm_renderer::VisibleTile, visible: bool| {
            // North-up per-tile scale/offset (unchanged), then folded through the
            // aspect-corrected rotation about the focal point. The displayed
            // position is R·(north_up_ndc - pivot) + pivot, and north_up_ndc =
            // diag(scaleX, scaleY)·p + offset_unrot, so:
            //   matrix = R_aspect·diag(scaleX, scaleY)  (pure linear part)
            //   offset = R_aspect·(offset_unrot - pivot) + pivot
            // This is the SAME formula the raster path applies to its NDC corners
            // (`rotation.apply` on a point), so raster and vector pivot about the
            // identical focal NDC. At bearing 0 R_aspect is identity and the pivot
            // is irrelevant, reproducing the previous axis-aligned transform.
            let scale_x = tile.size_px / width * 2.0;
            let scale_y = -(tile.size_px / height * 2.0);
            let offset_x = tile.screen_x_px / width * 2.0 - 1.0;
            let offset_y = 1.0 - tile.screen_y_px / height * 2.0;
            // Columns of R_aspect·diag(scaleX, scaleY), packed as (m00, m10, m01,
            // m11). Linear-only (no pivot) — the pivot translation lives in offset.
            let (col0_x, col0_y) = rotation.apply_linear(scale_x, 0.0);
            let (col1_x, col1_y) = rotation.apply_linear(0.0, scale_y);
            // Offset is a point, so it rotates about the focal pivot.
            let (offset_rot_x, offset_rot_y) = rotation.apply(offset_x, offset_y);
            let transform = TileTransform {
                matrix: [col0_x, col0_y, col1_x, col1_y],
                offset: [offset_rot_x, offset_rot_y],
                _pad: [0.0, 0.0],
            };
            (tile.id, transform, visible)
        };
        for stale_tile in stale_tiles {
            if self
                .uploaded_vector_tiles
                .get_ref_touch(&stale_tile.id)
                .is_some()
            {
                draws.push(push_tile(stale_tile, false));
            }
        }
        if let Some(visible_tiles) = visible_tiles {
            for visible_tile in visible_tiles {
                if self
                    .uploaded_vector_tiles
                    .get_ref_touch(&visible_tile.id)
                    .is_some()
                {
                    draws.push(push_tile(visible_tile, true));
                }
            }
        }
        if draws.is_empty() {
            return;
        }

        // Pack the transforms into the persistent uniform buffer, one aligned
        // slot each. Grow (recreate) the buffer + bind group only when the drawn
        // tile count outgrows the current capacity.
        let stride = alignment as usize;
        let mut uniform_bytes = vec![0_u8; stride * draws.len()];
        for (index, (_, transform, _)) in draws.iter().enumerate() {
            let slot = &[*transform];
            uniform_bytes[index * stride..index * stride + TILE_TRANSFORM_SIZE as usize]
                .copy_from_slice(bytes_of(slot));
        }
        if uniform_bytes.len() as u64 > self.vector_transform_buffer_capacity_bytes {
            let capacity = (uniform_bytes.len() as u64).next_power_of_two();
            self.vector_transform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-vector-transform-buffer"),
                size: capacity,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vector_transform_buffer_capacity_bytes = capacity;
            self.vector_transform_bind_group = create_vector_transform_bind_group(
                &self.device,
                &self.vector_transform_layout,
                &self.vector_transform_buffer,
            );
        }
        self.queue
            .write_buffer(&self.vector_transform_buffer, 0, &uniform_bytes);

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("osm-map-renderer-vector-pass"),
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
        render_pass.set_pipeline(&self.vector_pipeline);

        let mut drawn = 0_usize;
        for (index, (tile_id, _, visible)) in draws.iter().enumerate() {
            let Some(uploaded) = self.uploaded_vector_tiles.entries.get(tile_id) else {
                continue;
            };
            if uploaded.value.chunks.is_empty() {
                continue;
            }
            let offset = (index * stride) as u32;
            render_pass.set_bind_group(0, &self.vector_transform_bind_group, &[offset]);
            for chunk in &uploaded.value.chunks {
                render_pass.set_vertex_buffer(0, chunk.vertex_buffer.slice(..));
                render_pass
                    .set_index_buffer(chunk.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                render_pass.draw_indexed(0..chunk.index_count, 0, 0..1);
            }
            drawn += 1;
            if *visible {
                stats.drawn_visible_tile_ids.push(*tile_id);
            }
        }
        stats.drawn_tiles = drawn;
    }

    fn resolve_tile_draw(&mut self, tile_id: TileId) -> Option<TileDraw> {
        if let Some(layer) = self.uploaded_tiles.layer_touch(&tile_id) {
            return Some(TileDraw {
                layer,
                uv_left: 0.0,
                uv_right: 1.0,
                uv_top: 0.0,
                uv_bottom: 1.0,
            });
        }

        let mut ancestor = tile_id;
        let mut scale_divisor = 1_u32;
        let mut child_offset_x = 0_u32;
        let mut child_offset_y = 0_u32;

        while ancestor.z > 0 {
            child_offset_x += (ancestor.x & 1) * scale_divisor;
            child_offset_y += (ancestor.y & 1) * scale_divisor;
            scale_divisor *= 2;
            ancestor = TileId {
                z: ancestor.z - 1,
                x: ancestor.x / 2,
                y: ancestor.y / 2,
            };

            if let Some(layer) = self.uploaded_tiles.layer_touch(&ancestor) {
                let factor = scale_divisor as f32;
                let uv_left = child_offset_x as f32 / factor;
                let uv_right = (child_offset_x + 1) as f32 / factor;
                let uv_top = child_offset_y as f32 / factor;
                let uv_bottom = (child_offset_y + 1) as f32 / factor;
                return Some(TileDraw {
                    layer,
                    uv_left,
                    uv_right,
                    uv_top,
                    uv_bottom,
                });
            }
        }

        None
    }

    fn resolve_child_tile_draws(&mut self, tile_id: TileId) -> Vec<(u8, u8, TileDraw)> {
        let Some(child_zoom) = tile_id.z.checked_add(1) else {
            return Vec::new();
        };
        if child_zoom > TileId::MAX_ZOOM {
            return Vec::new();
        }

        let mut draws = Vec::with_capacity(4);
        for quadrant_y in 0_u8..2 {
            for quadrant_x in 0_u8..2 {
                let Ok(child) = TileId::new(
                    child_zoom,
                    tile_id.x * 2 + u32::from(quadrant_x),
                    tile_id.y * 2 + u32::from(quadrant_y),
                ) else {
                    continue;
                };
                if let Some(layer) = self.uploaded_tiles.layer_touch(&child) {
                    draws.push((
                        quadrant_x,
                        quadrant_y,
                        TileDraw {
                            layer,
                            uv_left: 0.0,
                            uv_right: 1.0,
                            uv_top: 0.0,
                            uv_bottom: 1.0,
                        },
                    ));
                }
            }
        }
        draws
    }
}
