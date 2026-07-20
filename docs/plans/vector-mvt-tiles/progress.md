# Progress: Raster + Vector (MVT) tile format branching

> Plan: ./plan.md · Tasks: ./tasks.md

## Status
- [x] T-1 — New `desktop` feature: decouple GPU core from Android FFI
- [ ] T-2 — winit desktop harness driving the RenderCommand channel
- [ ] T-3 — Characterization test for `decode_tile_bytes` (baseline)
- [ ] T-4 — `osm-loader::content` module + `image` isolation
- [ ] T-5 — `RasterDecoder` (feature `raster-decode`) replaces `decode_tile_bytes`
- [ ] T-6 — MVT reader dependency gate + `MvtDecoder` (feature `vector`)
- [ ] T-6b — Thread `TileContent` + content-kind through cache and command channel
- [ ] T-7 — Per-layer content negotiation by URL template
- [ ] T-8 — Tile-local → screen transform (single source, shader-consumed)
- [ ] T-9a — Vector color pipeline + shader-uniform transform
- [ ] T-9b — Layer-stack draw iteration
- [ ] T-9c — Decode-pool tessellation + `TessellatedTile` cache + budget
- [ ] T-9d — Integrate: draw cached tessellated vector tiles
- [ ] T-9e — Engine `AddVectorLayer` API + harness/JNI entry
- [ ] T-10 — Local `VectorStyle` (layer → fill/line color + width)

## Learnings
- T-1: two-level cfg — `target_os="android"` gates ONLY FFI (#[link], __android_log_write, NativeWindow, jni_bridge); `any(feature="desktop", feature="android-renderer")` gates the shared GPU core. Logging shim routes to `log` crate off-Android. `SurfaceSource` enum {Android(NativeWindow) | Desktop(Box<dyn HasWindowHandle+HasDisplayHandle+Send>)} — desktop branch already fully implemented (no winit dep), so T-2 only constructs `SurfaceSource::Desktop(winit_window)`. Builds green (desktop + mobile,android-renderer smoke on Linux); 36/36 tests green. ~51 dead-code warnings expected until T-2 wires a caller. Not committed. Pre-existing note: mobile.rs still uses eprintln! (logging-policy nit, out of T-1 scope).
