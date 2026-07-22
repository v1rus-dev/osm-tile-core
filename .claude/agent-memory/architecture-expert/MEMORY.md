# Architecture Expert Memory

- [Workspace layout & dependency direction](project_workspace_layout.md) — 4-crate linear graph core←loader←renderer←engine; where image/wgpu live.
- [Tile-format seam decision](project_tile-format-seam.md) — raster+vector support; Axis A decode seam recommended in osm-loader.
- [Marker subsystem placement](project_marker-subsystem-placement.md) — where marker model/GPU/text lives; mobile story C; layer-walk not FrameOverlay.
- [Clustering design](project_clustering-design.md) — unify GPU+mobile on one pure grouping module; AC-25-safe snapped-zoom recompute gate.
- [Marker GPU buffer model](project_marker-gpu-buffer-model.md) — full-rebuild, stacking-ordered, single-R f32 buffer; constraints for Phase-4 dynamic position updates.
- [Cluster animation runtime](project_cluster-animation-runtime.md) — Phase C: pure diff in renderer, slot-keyed tweens engine-side, two-map member/rep split, direction-gated buffer strategy.
