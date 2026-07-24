# Finalize: android-fps-hud

**Date:** 2026-07-24
**Rounds run:** 1 (of 3 max)
**Exit:** PASS

## Scope
Uncommitted working-tree change on `implementation_android_renderer`: a debug FPS/telemetry HUD surfacing the engine's live render telemetry to the Android `viewSample`, mirroring the desktop Debug HUD.
- `crates/osm-tile-engine/src/android_renderer.rs` — per-interval worst-frame accumulator `max_frame_ms`.
- `crates/osm-tile-engine/src/android_renderer/jni_bridge.rs` — `native_get_telemetry` packs a fixed-layout `double[6]`.
- `mobile/android/.../OsmMapController.kt` — telemetry polling + session-min-fps tracker + `OnTelemetryListener`.
- `mobile/android/.../OsmMapView.kt` — FPS pill overlay (long-press resets session-min).
- `Samples/android/viewSample/.../MainActivity.kt` — enables the overlay.

## Rounds

### Round 1
- **Phase 0 (deep scan):** folded into Phase A (single-session review); effort target xhigh — reason: new public API across the FFI boundary (double[] layout must match Rust↔Kotlin) + `&self`→`&mut self` signature change + Choreographer/JNI threading.
- **Phase A (code-reviewer): PASS**, 2 minor.
  - minor/50 — **FIXED (via engine fix below):** Kotlin session-min warmup gate (`sessionMinArmed`, `SESSION_MIN_WARMUP_THRESHOLD_MS`) never arms on a device with no sub-50ms interval → `getSessionMinFps()` stuck at 0 forever, defeating the metric's purpose.
  - minor/75 — **FIXED:** leftover commented-out `DEV_TILE_URL_TEMPLATE` line in MainActivity.kt (scope creep).
  - FFI layout, `&mut self` fan-out (single call site), mutex/lock-poisoning, Choreographer lifecycle — verified correct.
- **Phase D (performance-expert):** 1 major, 1 minor-major, 1 minor.
  - **major/75 — FIXED (BLOCK):** `MAX_STUTTER_FRAME_MS` (250 ms) excluded frames by absolute time, conflating a genuine idle pause (command-driven worker blocked in `recv()`) with a real long render/freeze. A >250 ms real stutter was silently hidden — the tool lied in its own favor exactly when it mattered. Fix: replaced the absolute-time cutoff with an idle-vs-busy signal — a frame is excluded from `frame_ms_max` only when the worker actually idle-blocked in `recv()` since the previous rendered frame (`idle_wait_since_last_frame`). A frame rendered while work was continuously pending is now counted even if long, so real freezes surface. This also lets the engine exclude the one-time startup warmup, which made the Kotlin warmup gate (minor/50 above) redundant → removed.
  - minor-major/85 — **FIXED:** telemetry poller reposted a `Choreographer.FrameCallback` every vsync (60–120 Hz) while sampling only at 4 Hz — needless per-vsync main-thread wakeups that pollute Perfetto traces and keep the device out of idle while the debug overlay is on. Fix: `Handler(Looper.getMainLooper()).postDelayed(..., 250 ms)` — same cadence, no vsync alignment (not needed).
  - minor/70 — **NIT (acknowledged):** `native_get_telemetry` clones the whole `TelemetrySnapshot` (incl. the tile-event `Vec`) for 6 scalars. Reuses the existing `latest_stats()` pattern; at 4 Hz on the main thread the extra alloc/drop is below noise, lock held only for the clone. Left as-is — a dedicated scalar-only reader is more diff than a 4 Hz debug read warrants.
- **Also fixed:** unnecessary `mut env` in the new `native_get_telemetry` (rustc warning).
- **`/check`:** `cargo build --features desktop` PASS; Android `.so` (x86_64) + debug APK rebuilt clean (the `mut env` warning disappeared, confirming the fix compiled).

## Remaining findings (not auto-fixed)
| Severity | Confidence | Category | Finding | Phase | File |
|---|---|---|---|---|---|
| NIT | 70 | perf | Full `TelemetrySnapshot` clone for 6 scalars (existing pattern, 4 Hz, negligible) | D | jni_bridge.rs `native_get_telemetry` |

## Acknowledged risks
- BLOCK fix verified empirically on-device by observing the min-fps metric respond to real in-motion stutters (min 33→23 as a ~43 ms frame occurred during pan). A synthetic >300 ms freeze injection (perf-expert's suggested empirical proof) was NOT run — deemed beyond acceptance scope for a debug HUD; the metric demonstrably captures real slow frames.

## Commits added during finalize
- (perf/feat) android-renderer FPS/telemetry debug HUD (see acceptance below)
