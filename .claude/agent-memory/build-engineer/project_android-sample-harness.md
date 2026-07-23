---
name: project_android-sample-harness
description: New standalone Gradle root Samples/android/ hosts OsmMapView for emulator/device testing of the Rust renderer
metadata:
  type: project
---

`Samples/android/` is a self-contained Gradle root (own `settings.gradle.kts`, wrapper, version
catalog) created as an additive test harness — it does NOT live under `mobile/`. It includes the
existing library module in place rather than copying it:

```kotlin
include(":osmtileengine")
project(":osmtileengine").projectDir = file("../../mobile/android")
```

So any future rebuild of the `.so` / UniFFI bindings in `mobile/android/` flows straight into the
sample without edits here. `viewSample` is a minimal View/XML `com.android.application` module
(`MainActivity` + `activity_main.xml` hosting `<yegor.cheprasov.osmtileengine.OsmMapView>`),
pointed at the emulator-host tile server (`http://10.0.2.2:8080/tile/{z}/{x}/{y}.png` — see
[[local-tile-servers]]) with cleartext traffic enabled and zoom/center overlays turned on.

Verified 2026-07-23: `./gradlew :viewSample:assembleDebug` green, APK bundles
`lib/{arm64-v8a,x86_64}/libosm_tile_engine.so`.

**Why:** requested as a runnable harness to exercise the (already complete) Android renderer
library on a real emulator/device, separate from the desktop interaction work tracked in
[[project_desktop-interaction-roadmap]].

**How to apply:** for any future Android-renderer-facing work (manual verification, screenshots,
perf checks on device) — this is the app to build/install, not something to scaffold again. See
also [[project_agp9-built-in-kotlin-gotcha]] for the toolchain quirk this project's build files
work around.
