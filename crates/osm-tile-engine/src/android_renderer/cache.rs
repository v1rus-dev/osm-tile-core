use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use osm_core::TileId;
use osm_loader::content::{RasterDecoder, RasterTile};
use osm_loader::{TileContent, TileDecoder, TileFormat};

#[derive(Debug)]
pub(crate) struct SizedLruCache<T> {
    pub(crate) entries: HashMap<TileId, CacheEntry<T>>,
    pub(crate) current_size_bytes: usize,
    pub(crate) size_limit_bytes: usize,
    access_tick: u64,
}

#[derive(Debug)]
pub(crate) struct CacheEntry<T> {
    pub(crate) value: T,
    pub(crate) size_bytes: usize,
    last_used_tick: u64,
}

impl<T> SizedLruCache<T> {
    pub(crate) fn new(size_limit_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            current_size_bytes: 0,
            size_limit_bytes,
            access_tick: 0,
        }
    }

    pub(crate) fn contains_key(&self, key: &TileId) -> bool {
        self.entries.contains_key(key)
    }

    pub(crate) fn insert(&mut self, key: TileId, value: T, size_bytes: usize) {
        let tick = self.next_access_tick();
        if let Some(previous) = self.entries.insert(
            key,
            CacheEntry {
                value,
                size_bytes,
                last_used_tick: tick,
            },
        ) {
            self.current_size_bytes = self.current_size_bytes.saturating_sub(previous.size_bytes);
        }
        self.current_size_bytes = self.current_size_bytes.saturating_add(size_bytes);
    }

    // Used by the vector tile pass (`uploaded_vector_tiles`) and the cache tests;
    // the raster pass now uses `TileArrayCache`, so a raster-only build without the
    // `vector` feature has no non-test caller.
    #[cfg_attr(not(feature = "vector"), allow(dead_code))]
    pub(crate) fn get_ref_touch(&mut self, key: &TileId) -> Option<&T> {
        let tick = self.next_access_tick();
        self.entries.get_mut(key).map(|entry| {
            entry.last_used_tick = tick;
            &entry.value
        })
    }

    pub(crate) fn with_ref_touch<R>(&mut self, key: &TileId, f: impl FnOnce(&T) -> R) -> Option<R> {
        let tick = self.next_access_tick();
        self.entries.get_mut(key).map(|entry| {
            entry.last_used_tick = tick;
            f(&entry.value)
        })
    }

    pub(crate) fn remove(&mut self, key: &TileId) -> Option<T> {
        let entry = self.entries.remove(key)?;
        self.current_size_bytes = self.current_size_bytes.saturating_sub(entry.size_bytes);
        Some(entry.value)
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.current_size_bytes = 0;
    }

    pub(crate) fn evict_one(&mut self, visible_tiles: &HashSet<TileId>) -> Option<TileId> {
        let candidate = self
            .entries
            .iter()
            .filter(|(tile_id, _)| !visible_tiles.contains(tile_id))
            .min_by_key(|(_, entry)| entry.last_used_tick)
            .map(|(tile_id, _)| *tile_id)
            .or_else(|| {
                self.entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_tick)
                    .map(|(tile_id, _)| *tile_id)
            })?;

        self.remove(&candidate)?;
        Some(candidate)
    }

    fn next_access_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.saturating_add(1);
        self.access_tick
    }
}

/// Upload-ready CPU tile artifact, one variant per tile format. Raster keeps the
/// decoded RGBA pixels; vector keeps the tessellated mesh (built on the decode
/// pool, see [`cpu_tile_from_content`]) rather than the raw geometry.
#[derive(Debug)]
pub(crate) enum CpuTile {
    Raster(RasterTile),
    // Only constructed under the `vector` feature (raster-only builds still need
    // the variant for the `cpu_tile_from_content` match arm and the cache type).
    #[cfg_attr(not(feature = "vector"), allow(dead_code))]
    Vector(crate::vector_mesh::TileMesh),
}

impl CpuTile {
    /// Approximate in-memory size in bytes, used for RAM-cache budgeting.
    pub(crate) fn size_bytes(&self) -> usize {
        match self {
            CpuTile::Raster(raster) => raster.rgba.len(),
            CpuTile::Vector(mesh) => mesh.size_bytes(),
        }
    }
}

/// Converts decoded tile content into the upload-ready [`CpuTile`]. For vector
/// tiles this tessellates on the calling thread — invoked on the decode-worker
/// pool so meshing never runs on the render thread. The raw `VectorTile`
/// geometry is dropped after tessellation (V-4 will re-decode from the on-disk
/// tile cache when re-tessellating on a style change).
pub(crate) fn cpu_tile_from_content(content: TileContent) -> CpuTile {
    match content {
        TileContent::Raster(raster) => CpuTile::Raster(raster),
        TileContent::Vector(vector_tile) => {
            #[cfg(feature = "vector")]
            {
                CpuTile::Vector(crate::vector_mesh::tessellate(&vector_tile))
            }
            #[cfg(not(feature = "vector"))]
            {
                // `build_decoder` refuses the vector format without this feature,
                // so a Vector content can never reach here.
                let _ = vector_tile;
                unreachable!("vector decode requires the `vector` feature")
            }
        }
    }
}

/// Builds the decoder for the configured tile format. Raster decoding is always
/// available (this module only compiles with `desktop`/`android-renderer`, both
/// of which enable `osm-loader/raster-decode`); vector decoding needs the
/// engine's `vector` feature.
pub(crate) fn build_decoder(format: TileFormat) -> Result<Arc<dyn TileDecoder>, String> {
    match format {
        TileFormat::Raster => Ok(Arc::new(RasterDecoder::new())),
        TileFormat::Vector => {
            #[cfg(feature = "vector")]
            {
                Ok(Arc::new(osm_loader::content::MvtDecoder::new()))
            }
            #[cfg(not(feature = "vector"))]
            {
                Err("vector tile format requires the `vector` feature".to_owned())
            }
        }
    }
}

/// LRU cache mapping a raster `TileId` to a layer of the shared texture-2d-array
/// (see `GpuSurface::tile_array_texture`). Replaces the per-tile texture+bind-group
/// cache: instead of one GPU texture per tile it hands out a layer index into ONE
/// array, so the whole raster pass binds a single texture and draws in one
/// instanced call.
///
/// Eviction is layer-count LRU (each layer is a fixed 256×256×4 slot, so counting
/// layers and counting bytes are equivalent — `size_bytes`/`size_limit_bytes` keep
/// the existing byte-accounting shape for the `enforce_cache_limits` call sites,
/// while `free_layers` is the authority on which array slots are reusable). Every
/// removal path (`remove`, `evict_one`, `clear`) returns the freed layer to
/// `free_layers`, keeping allocation coherent.
pub(crate) struct TileArrayCache {
    pub(crate) entries: HashMap<TileId, TileLayerEntry>,
    // Free array-layer indices available for the next allocation (a stack).
    free_layers: Vec<u32>,
    // Fixed number of layers in the backing texture array. Read only by `clear`,
    // which is reachable solely via the desktop-only `ClearCache` command, so the
    // field is dead on Android (matches `SizedLruCache::clear`).
    #[cfg_attr(target_os = "android", allow(dead_code))]
    capacity: u32,
    pub(crate) current_size_bytes: usize,
    pub(crate) size_limit_bytes: usize,
    access_tick: u64,
}

pub(crate) struct TileLayerEntry {
    pub(crate) layer: u32,
    pub(crate) size_bytes: usize,
    last_used_tick: u64,
}

impl TileArrayCache {
    pub(crate) fn new(capacity: u32, size_limit_bytes: usize) -> Self {
        // Seed the free list with every layer (reverse so allocation hands out
        // 0, 1, 2, … first, which keeps early frames using low layer indices).
        let free_layers = (0..capacity).rev().collect();
        Self {
            entries: HashMap::new(),
            free_layers,
            capacity,
            current_size_bytes: 0,
            size_limit_bytes,
            access_tick: 0,
        }
    }

    pub(crate) fn contains_key(&self, key: &TileId) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns the tile's array layer, marking it most-recently-used.
    pub(crate) fn layer_touch(&mut self, key: &TileId) -> Option<u32> {
        let tick = self.next_access_tick();
        self.entries.get_mut(key).map(|entry| {
            entry.last_used_tick = tick;
            entry.layer
        })
    }

    /// Allocates (or reuses) the array layer a tile will be written into and
    /// records it as most-recently-used. If the tile is already resident its
    /// existing layer is overwritten in place; otherwise a free layer is taken,
    /// evicting an entry to reclaim one when the array is full. When forced to
    /// evict, a tile in `protected` (the current frame's visible + protected set)
    /// is never chosen unless every resident tile is protected — mirroring
    /// `evict_one`, so a tile drawn this frame can't have its layer reclaimed.
    pub(crate) fn allocate(&mut self, key: TileId, size_bytes: usize, protected: &HashSet<TileId>) -> u32 {
        let tick = self.next_access_tick();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_tick = tick;
            self.current_size_bytes = self
                .current_size_bytes
                .saturating_sub(entry.size_bytes)
                .saturating_add(size_bytes);
            entry.size_bytes = size_bytes;
            return entry.layer;
        }
        let layer = self.free_layers.pop().unwrap_or_else(|| {
            // Array full: evict the LRU tile that is NOT protected (visible/plan)
            // to reclaim a layer, falling back to the global LRU only if every
            // resident tile is protected (the working set genuinely can't fit —
            // prevented by the adaptive layer capacity). Mirrors `evict_one`.
            let victim = self
                .entries
                .iter()
                .filter(|(tile_id, _)| !protected.contains(tile_id))
                .min_by_key(|(_, entry)| entry.last_used_tick)
                .map(|(id, _)| *id)
                .or_else(|| {
                    self.entries
                        .iter()
                        .min_by_key(|(_, entry)| entry.last_used_tick)
                        .map(|(id, _)| *id)
                });
            if let Some(victim) = victim {
                self.remove(&victim);
            }
            // After a removal a layer is free; fall back to 0 only if the cache was
            // somehow empty (capacity 0), which the PLAN_TILE_FLOOR guard prevents.
            self.free_layers.pop().unwrap_or(0)
        });
        self.entries.insert(
            key,
            TileLayerEntry {
                layer,
                size_bytes,
                last_used_tick: tick,
            },
        );
        self.current_size_bytes = self.current_size_bytes.saturating_add(size_bytes);
        layer
    }

    pub(crate) fn remove(&mut self, key: &TileId) -> Option<u32> {
        let entry = self.entries.remove(key)?;
        self.current_size_bytes = self.current_size_bytes.saturating_sub(entry.size_bytes);
        self.free_layers.push(entry.layer);
        Some(entry.layer)
    }

    // Reachable only via the desktop-only `ClearCache` command; dead on Android
    // (mirrors `SizedLruCache::clear`).
    #[cfg_attr(target_os = "android", allow(dead_code))]
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.current_size_bytes = 0;
        self.free_layers = (0..self.capacity).rev().collect();
    }

    /// Evicts one entry (preferring a non-`visible_tiles` one, else the global LRU),
    /// reclaiming its layer. Mirrors `SizedLruCache::evict_one`.
    pub(crate) fn evict_one(&mut self, visible_tiles: &HashSet<TileId>) -> Option<TileId> {
        let candidate = self
            .entries
            .iter()
            .filter(|(tile_id, _)| !visible_tiles.contains(tile_id))
            .min_by_key(|(_, entry)| entry.last_used_tick)
            .map(|(tile_id, _)| *tile_id)
            .or_else(|| {
                self.entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_tick)
                    .map(|(tile_id, _)| *tile_id)
            })?;
        self.remove(&candidate)?;
        Some(candidate)
    }

    fn next_access_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.saturating_add(1);
        self.access_tick
    }
}
