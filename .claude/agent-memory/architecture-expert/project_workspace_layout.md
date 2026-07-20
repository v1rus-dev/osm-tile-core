---
name: project-workspace-layout
description: osm-tile-engine crate graph, dependency direction, and where heavy deps (image/wgpu/lyon) are isolated
metadata:
  type: project
---

Rust 2024 workspace, 4 crates, strictly linear inward dependency graph (verified against Cargo.toml files):

`osm-core` ← `osm-loader` ← `osm-renderer` ← `osm-tile-engine`

**Why:** Clean layering per AGENTS.md — core = pure math/types (only `thiserror`, no I/O/GPU); loader = I/O (reqwest/tokio/async-trait); renderer = map-state + render-prep (depends on core+loader; NO image/GPU deps); engine = UniFFI facade + wgpu renderer.

**How to apply:**
- `image`, `jni`, `wgpu` are isolated in `osm-tile-engine` behind the `android-renderer` feature. Neither core, loader, nor renderer depends on `image` today — preserve this.
- `osm-renderer` is misleadingly named: the actual GPU/decode/render happens in `osm-tile-engine/src/android_renderer.rs`, not in the renderer crate. The renderer crate only does render-prep (`visible_tiles`, layer stack, camera).
- Never add a dep to core. Any new heavy dep goes to loader (I/O-adjacent) or engine (GPU), feature-gated.

Related: [[project-tile-format-seam]]
