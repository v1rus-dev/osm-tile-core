---
name: reference_local-gradle-cache
description: Gradle 9.5.0 distribution is already cached under ~/.gradle/wrapper/dists on this machine
metadata:
  type: reference
---

`~/.gradle/wrapper/dists/gradle-9.5.0-bin/<hash>/gradle-9.5.0/bin/gradle` is a real Gradle 9.5.0
binary already unpacked on this machine (as of 2026-07-23) — found while bootstrapping a wrapper
for [[project_android-sample-harness]] with no `gradle` on `PATH` and no wrapper yet in the target
project. Prefer running this cached binary directly for `gradle wrapper --gradle-version 9.5.0`
bootstrap instead of downloading a distribution zip from services.gradle.org — saves the download
on any future from-scratch Gradle project setup on this machine. Verify the hash-suffixed directory
still exists before relying on it; it can be evicted by Gradle's own cache cleanup.
