//! Linux desktop harness for the raster/vector tile renderer, with an egui
//! debug overlay (HUD + control buttons + simulations).
//!
//! Opens a winit window (X11) and drives the shared GPU renderer through the
//! public desktop facade (`AndroidMapRenderer::{new, surface_created, resize,
//! set_camera, set_overlay, latest_stats, clear_cache, set_prefetch_enabled,
//! set_simulated_latency_ms}`). Renders raster/vector tiles from a local server
//! with mouse-drag pan and scroll zoom, and composites an egui HUD on top.
//!
//! Threading model (research Option A): the winit event loop + egui UI run on
//! the MAIN thread (which owns the `AndroidMapRenderer` handle, so control
//! callbacks call the facade directly); the map renders on the engine's WORKER
//! thread. Each frame the main thread tessellates egui and ships an `EguiPaint`
//! (Send) over an mpsc channel to the `EguiOverlay` (which lives on the worker
//! thread and owns the `wgpu`-side `EguiPaintRenderer` — an in-house renderer for
//! egui's tessellated output, so the overlay tracks the engine's wgpu with no
//! `egui-wgpu` dependency).
//!
//! Run with:
//!   cargo run -p osm-tile-engine --example desktop --features desktop

#[path = "desktop/app.rs"]
mod app;
#[path = "desktop/camera.rs"]
mod camera;
#[path = "desktop/config.rs"]
mod config;
#[path = "desktop/egui_renderer.rs"]
mod egui_renderer;
#[path = "desktop/gestures.rs"]
mod gestures;
#[path = "desktop/hud.rs"]
mod hud;
#[path = "desktop/markers.rs"]
mod markers;
#[path = "desktop/overlay.rs"]
mod overlay;

use winit::event_loop::{ControlFlow, EventLoop};

use crate::app::DesktopMap;

fn main() {
    // Route the renderer's `log` output (and ours) to the terminal.
    env_logger::init();

    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            log::error!("failed to create event loop: {error}");
            return;
        }
    };
    // Redraw-driven: about_to_wait requests a redraw and re-arms a bounded wait
    // each cycle, so the egui HUD animates at ~60 fps.
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = DesktopMap::new();
    if let Err(error) = event_loop.run_app(&mut app) {
        log::error!("event loop terminated with error: {error}");
    }
}
