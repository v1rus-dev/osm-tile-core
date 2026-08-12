//! The worker-thread `FrameOverlay` that composites the egui HUD onto the map
//! frame, plus the `Send` paint payload the main thread ships to it.

use std::sync::mpsc::Receiver;

use osm_tile_engine::android_renderer::FrameOverlay;

use crate::egui_renderer::{EguiPaintRenderer, ScreenDescriptor};

// --- Cross-thread egui paint payload -------------------------------------
// Produced on the main thread, consumed on the worker thread. Everything here
// is `Send` (egui's tessellated output + texture deltas are plain data), so it
// crosses the mpsc channel cleanly.
pub(crate) struct EguiPaint {
    pub(crate) primitives: Vec<egui::ClippedPrimitive>,
    pub(crate) textures_delta: egui::TexturesDelta,
    pub(crate) pixels_per_point: f32,
}

// --- Worker-thread overlay ------------------------------------------------
// Implements the engine's `FrameOverlay` seam. Created on the MAIN thread with
// only a `Receiver` + `None` renderer (so it is trivially `Send` when moved to
// the worker via `set_overlay`); the `EguiPaintRenderer` is built lazily on
// the first `paint` call, on the worker thread, where the `wgpu::Device` lives.
pub(crate) struct EguiOverlay {
    rx: Receiver<EguiPaint>,
    renderer: Option<EguiPaintRenderer>,
    // Most-recent tessellated primitives + scale, retained so the HUD is
    // redrawn even on frames where the map re-rendered without a new paint.
    primitives: Vec<egui::ClippedPrimitive>,
    pixels_per_point: f32,
}

impl EguiOverlay {
    pub(crate) fn new(rx: Receiver<EguiPaint>) -> Self {
        Self {
            rx,
            renderer: None,
            primitives: Vec::new(),
            pixels_per_point: 1.0,
        }
    }
}

impl FrameOverlay for EguiOverlay {
    fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        config: &wgpu::SurfaceConfiguration,
    ) {
        // Lazy construction on the worker thread. The renderer is single-sampled
        // with no depth (egui needs none), matching the LoadOp::Load pass below.
        // The color target uses the non-sRGB (stripped) format because the engine
        // composites the overlay into a non-sRGB view of the swapchain to avoid
        // double gamma correction; `remove_srgb_suffix` is a no-op on an already-
        // non-sRGB format, so this is correct for both surface kinds. The renderer
        // selects the gamma-vs-linear fragment path from `is_srgb()` on this format
        // exactly as egui-wgpu did, so a non-sRGB target gets the gamma path.
        let renderer = self.renderer.get_or_insert_with(|| {
            EguiPaintRenderer::new(device, config.format.remove_srgb_suffix())
        });

        // Drain ALL pending paints, preserving egui's per-frame set→(render)→free
        // atomicity across the batched drain rather than accumulating every
        // message's frees to the end. Each message's `free`s are held in
        // `pending_frees` and applied lazily, just BEFORE the NEXT message's `set`s
        // — so if a later message re-`set`s a `TextureId` that an earlier message
        // freed (egui's `TextureManager` recycles freed Managed ids), that set wins
        // and the stale free never destroys the recreated texture. The LAST drained
        // message's frees stay in `pending_frees` and are applied AFTER rendering
        // below, so no texture referenced by the drawn frame is freed mid-pass.
        // Primitives are only ever overwritten, never dropped (dropping one would
        // lose incremental egui texture deltas and corrupt the atlas).
        let mut pending_frees: Vec<egui::TextureId> = Vec::new();
        while let Ok(paint) = self.rx.try_recv() {
            for id in pending_frees.drain(..) {
                renderer.free_texture(&id);
            }
            for (id, delta) in &paint.textures_delta.set {
                renderer.update_texture(device, queue, *id, delta);
            }
            pending_frees = paint.textures_delta.free;
            self.primitives = paint.primitives;
            self.pixels_per_point = paint.pixels_per_point;
        }

        if self.primitives.is_empty() {
            // Flush the last message's deferred frees before bailing out so they
            // are not leaked to the next paint.
            for id in &pending_frees {
                renderer.free_texture(id);
            }
            return;
        }

        let screen = ScreenDescriptor {
            size_in_pixels: [config.width, config.height],
            pixels_per_point: self.pixels_per_point,
        };

        // Upload vertex/index/uniform data via `queue.write_buffer`, which the
        // wgpu queue orders ahead of the engine's own `queue.submit(encoder)` that
        // follows this call — so the overlay pass reads fresh data. (Our renderer
        // emits no callbacks, hence no separate command buffers to submit.)
        renderer.update_buffers(device, queue, &self.primitives, &screen);

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    // LoadOp::Load composites over the map frame already drawn into
                    // this swapchain view (egui uses premultiplied alpha).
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
            renderer.render(&mut pass.forget_lifetime(), &self.primitives, &screen);
        }

        // Apply the rendered frame's frees only now — after the pass — so no
        // texture the draw referenced is destroyed mid-pipeline.
        for id in &pending_frees {
            renderer.free_texture(id);
        }
    }
}
