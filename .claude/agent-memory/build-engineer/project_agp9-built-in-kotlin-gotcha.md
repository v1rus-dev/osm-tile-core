---
name: project_agp9-built-in-kotlin-gotcha
description: AGP 9.0+ has built-in Kotlin support — applying org.jetbrains.kotlin.android plugin fails against the new DSL
metadata:
  type: project
---

Empirically confirmed 2026-07-23 while scaffolding [[project_android-sample-harness]]: with AGP
9.x, applying `org.jetbrains.kotlin.android` in a module that also applies
`com.android.application`/`com.android.library` fails immediately:

```
Failed to apply plugin 'org.jetbrains.kotlin.android'
⛔ The 'org.jetbrains.kotlin.android' plugin is no longer required for Kotlin support since AGP 9.0.
```

(source: https://kotl.in/gradle/agp-built-in-kotlin — Gradle min version for AGP 9.0 is 9.1.0,
default 9.1.0; JDK min 17.)

The existing `mobile/android/build.gradle.kts` already guards against this correctly:
```kotlin
if (extensions.findByName("kotlin") == null) {
    apply(plugin = "org.jetbrains.kotlin.android")
}
```
AGP 9's built-in Kotlin support registers its own `kotlin` extension, so the guard's `findByName`
check evaluates true and the (now-incompatible) plugin never gets applied. `Samples/android/viewSample`
does not apply the Kotlin plugin at all and just relies on AGP 9 built-in Kotlin + `compileOptions`
Java 17 — compiles fine.

**Why:** this repo pins AGP 9.3.0 (per [[project_android-sample-harness]] scaffold instructions),
so this gotcha is live for every module in the tree that touches Kotlin, not just the new sample.

**How to apply:** never add a bare `alias(libs.plugins.kotlin.android)` / `apply(plugin =
"org.jetbrains.kotlin.android")` to a new Android module in this repo without the same
`extensions.findByName("kotlin") == null` guard (or omitting the plugin entirely, as the sample
does) — it will break the build under AGP 9.
