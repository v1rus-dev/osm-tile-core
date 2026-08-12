use std::collections::HashSet;

use osm_core::TileId;
use osm_loader::content::RasterTile;

use super::super::budget::TILE_ARRAY_TILE_SIZE_PX;
use super::super::geometry::{TileInstanceRaw, bytes_of};
#[cfg(feature = "vector")]
use super::super::geometry::{GpuMeshChunk, UploadedVectorTile};
use super::super::logging::log_warn;
use super::super::telemetry::TileTelemetry;
use super::GpuSurface;

impl GpuSurface {
    pub(crate) fn upload_tile(
        &mut self,
        tile_id: TileId,
        tile: &RasterTile,
        telemetry: &mut TileTelemetry,
        protected: &HashSet<TileId>,
    ) {
        let upload_started = std::time::Instant::now();
        // The texture array has fixed 256×256 layers and ALL engine tile geometry is
        // built on `osm_core::TILE_SIZE_PX` (256) — a non-256 tile can't be placed
        // correctly anywhere in the engine, not just this array. 256px is therefore
        // an engine-wide invariant: standard OSM raster tiles are 256px, so this only
        // ever trips on a misconfigured tile source. That is a source-config error,
        // not a runtime-recoverable case — reject the tile rather than corrupt a
        // layer. (A non-256 source keeps getting retried+rejected each frame; fix the
        // source config, don't try to rescale here.)
        if tile.width != TILE_ARRAY_TILE_SIZE_PX || tile.height != TILE_ARRAY_TILE_SIZE_PX {
            log_warn(format!(
                "skipping raster tile {:?}: size {}x{} != required {}px",
                tile_id, tile.width, tile.height, TILE_ARRAY_TILE_SIZE_PX
            ));
            return;
        }
        // Allocate (or reuse) the array layer for this tile, then write the pixels
        // into that layer via `origin.z = layer`.
        let texture_size_bytes = tile.width as usize * tile.height as usize * 4;
        let layer = self
            .uploaded_tiles
            .allocate(tile_id, texture_size_bytes, protected);
        let size = wgpu::Extent3d {
            width: tile.width,
            height: tile.height,
            depth_or_array_layers: 1,
        };
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.tile_array_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &tile.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tile.width * 4),
                rows_per_image: Some(tile.height),
            },
            size,
        );
        telemetry.record_upload(upload_started.elapsed());
    }

    /// Uploads a tessellated mesh as per-chunk vertex/index buffers. Uses the
    /// same `create_buffer` + `write_buffer` pattern as the raster path (no new
    /// wgpu util feature).
    #[cfg(feature = "vector")]
    pub(crate) fn upload_vector_tile(
        &mut self,
        tile_id: TileId,
        mesh: &crate::vector_mesh::TileMesh,
        telemetry: &mut TileTelemetry,
    ) {
        let upload_started = std::time::Instant::now();
        let mut chunks = Vec::with_capacity(mesh.chunks.len());
        let mut size_bytes = 0_usize;
        for chunk in &mesh.chunks {
            if chunk.vertices.is_empty() || chunk.indices.is_empty() {
                continue;
            }
            let vertex_bytes = bytes_of(&chunk.vertices);
            let vertex_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-vector-vertex-buffer"),
                size: vertex_bytes.len() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&vertex_buffer, 0, vertex_bytes);
            // Pad the u16 index data up to wgpu's 4-byte COPY_BUFFER_ALIGNMENT;
            // an odd triangle count makes the raw byte length a non-multiple of
            // 4, which `write_buffer` rejects. `index_count` stays the real count
            // so the trailing pad indices are never drawn.
            let index_bytes = bytes_of(&chunk.indices);
            let padded_index_len = crate::vector_mesh::padded_index_bytes_len(&chunk.indices);
            let mut padded_index_bytes = index_bytes.to_vec();
            padded_index_bytes.resize(padded_index_len, 0);
            let index_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-vector-index-buffer"),
                size: padded_index_len as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&index_buffer, 0, &padded_index_bytes);
            size_bytes += vertex_bytes.len() + padded_index_len;
            chunks.push(GpuMeshChunk {
                vertex_buffer,
                index_buffer,
                index_count: chunk.indices.len() as u32,
            });
        }
        self.uploaded_vector_tiles
            .insert(tile_id, UploadedVectorTile { chunks }, size_bytes);
        telemetry.record_upload(upload_started.elapsed());
    }

    /// Rebuild + re-upload the marker instance buffer. Called only when
    /// `markers_dirty` is set (AC-25) — a camera-only move never reaches here.
    /// `origin_z0` is the floating-origin reference `R` the instances were built
    /// against; recorded so the per-frame uniform can carry `R − camera_center`.
    #[cfg(feature = "marker-render")]
    pub(crate) fn upload_marker_instances(
        &mut self,
        instances: &[crate::marker_render::MarkerInstance],
        origin_z0: (f64, f64),
    ) {
        self.marker_origin_z0 = origin_z0;
        self.markers
            .upload_instances(&self.device, &self.queue, instances);
    }

    /// Coalesced, position-only write for a batch of marker slots — the Phase-C tween's
    /// per-tick GPU write (T-5). Mirrors [`upload_marker_instances`] as the thin
    /// `GpuSurface` seam over [`MarkerPipeline::write_marker_slot_positions`]: it moves
    /// each `(slot, rel_offset_z0)` in `updates` via a single `queue.write_buffer` over
    /// the touched slot range, without a full buffer rebuild. The caller guarantees the
    /// slots were produced by the current rebuild's slot map and the origin `R` is
    /// unchanged.
    #[cfg(feature = "marker-render")]
    pub(crate) fn write_marker_slot_positions(&mut self, updates: &[(u32, [f32; 2])]) {
        self.markers
            .write_marker_slot_positions(&self.queue, updates);
    }

    pub(super) fn ensure_tile_instance_buffer_capacity(&mut self, required_bytes: u64) {
        if required_bytes > self.tile_instance_buffer_capacity_bytes {
            let capacity = required_bytes.next_power_of_two();
            self.tile_instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("osm-map-renderer-tile-instance-buffer"),
                size: capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.tile_instance_buffer_capacity_bytes = capacity;
        }
    }

    pub(super) fn write_tile_instances(&self, instances: &[TileInstanceRaw]) {
        let instance_bytes = bytes_of(instances);
        self.queue
            .write_buffer(&self.tile_instance_buffer, 0, instance_bytes);
    }
}
