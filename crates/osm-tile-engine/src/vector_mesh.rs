//! CPU-side tessellated geometry for the vector (MVT) render path.
//!
//! Tessellation runs on the engine's decode-worker pool (not the render thread):
//! a decoded [`VectorTile`](osm_loader::content::VectorTile) is turned into a
//! [`TileMesh`] of triangle-list vertex/index chunks here, and only the
//! upload-ready mesh reaches the renderer. Positions are stored **normalized
//! tile-local** (`[0,1]`, y-down); the per-tile transform to screen space is a
//! GPU uniform built from the camera each frame, never baked into the vertices.
//! Color is baked per feature for V-3 (V-4 will make it style-driven). A
//! consequence of normalized units is that apparent line width scales with zoom
//! — an accepted MVP trade-off; line width is fixed in normalized units.
//!
//! The plain data types ([`VectorVertex`], [`MeshChunk`], [`TileMesh`]) are
//! always compiled — they carry no lyon type. Only [`tessellate`] and its
//! helpers pull in lyon, behind the `vector` feature.

/// A tessellated vertex: normalized tile-local position (`[0,1]`, y-down) and a
/// baked RGBA color. `#[repr(C)]` so it maps directly to the GPU vertex layout.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct VectorVertex {
    pub position: [f32; 2],
    pub color: [f32; 4],
}

/// A single triangle-list chunk: a vertex buffer plus `u16` indices into it.
/// A tile is split into chunks so every chunk stays within the `u16` index
/// range (≤ 65_535 vertices).
#[derive(Debug, Default)]
pub struct MeshChunk {
    pub vertices: Vec<VectorVertex>,
    pub indices: Vec<u16>,
}

/// A fully tessellated vector tile: zero or more triangle-list chunks.
#[derive(Debug, Default)]
pub struct TileMesh {
    pub chunks: Vec<MeshChunk>,
}

impl TileMesh {
    /// Rough heap-size estimate (bytes) for cache accounting: the vertex and
    /// index storage summed across all chunks.
    pub fn size_bytes(&self) -> usize {
        self.chunks
            .iter()
            .map(|chunk| {
                chunk.vertices.len() * std::mem::size_of::<VectorVertex>()
                    + chunk.indices.len() * std::mem::size_of::<u16>()
            })
            .sum()
    }
}

// Stroke line width in normalized tile-local units (~1.5px on a 256px tile).
#[cfg(feature = "vector")]
const DEFAULT_LINE_WIDTH: f32 = 1.5 / 256.0;
// Baked line/fill colors for V-3 (V-4 replaces these with a style lookup).
#[cfg(feature = "vector")]
const DEFAULT_LINE_COLOR: [f32; 4] = [0.85, 0.87, 0.95, 1.0];
#[cfg(feature = "vector")]
const DEFAULT_FILL_COLOR: [f32; 4] = [0.30, 0.45, 0.65, 0.35];
// Per-chunk vertex ceiling; kept below the u16 index max so appending one
// feature's tessellation (itself capped at u16 by lyon) never overflows.
#[cfg(feature = "vector")]
const MAX_CHUNK_VERTICES: usize = 60_000;

/// Byte length to allocate and upload for a chunk's `u16` index data, padded up
/// to wgpu's `COPY_BUFFER_ALIGNMENT` (4 bytes). Triangle-list index counts are
/// multiples of 3, so the raw byte length (`len * 2`) is a multiple of 4 only
/// when the triangle count is even; `write_buffer` rejects a non-multiple-of-4
/// size. Trailing pad bytes are never read — `draw_indexed` uses the real
/// `index_count`.
#[cfg(feature = "vector")]
pub(crate) fn padded_index_bytes_len(indices: &[u16]) -> usize {
    std::mem::size_of_val(indices).next_multiple_of(4)
}

/// Vertex constructor that bakes a fixed color onto every tessellated vertex.
#[cfg(feature = "vector")]
struct WithColor([f32; 4]);

#[cfg(feature = "vector")]
impl lyon::tessellation::FillVertexConstructor<VectorVertex> for WithColor {
    fn new_vertex(&mut self, vertex: lyon::tessellation::FillVertex) -> VectorVertex {
        VectorVertex {
            position: vertex.position().to_array(),
            color: self.0,
        }
    }
}

#[cfg(feature = "vector")]
impl lyon::tessellation::StrokeVertexConstructor<VectorVertex> for WithColor {
    fn new_vertex(&mut self, vertex: lyon::tessellation::StrokeVertex) -> VectorVertex {
        VectorVertex {
            position: vertex.position().to_array(),
            color: self.0,
        }
    }
}

/// Tessellates a decoded vector tile into GPU-ready triangle-list chunks.
///
/// Lines become stroked geometry, polygons become filled geometry; points are
/// skipped (see the `Points` arm). Each feature is tessellated into a temporary
/// buffer and appended to the current chunk, rebasing indices; a new chunk is
/// started before the current one would exceed [`MAX_CHUNK_VERTICES`] so `u16`
/// indices stay valid.
#[cfg(feature = "vector")]
pub fn tessellate(tile: &osm_loader::content::VectorTile) -> TileMesh {
    use lyon::math::point;
    use lyon::path::Path;
    use lyon::tessellation::{
        BuffersBuilder, FillOptions, FillTessellator, StrokeOptions, StrokeTessellator,
        VertexBuffers,
    };
    use osm_loader::content::VectorGeometry;

    let mut mesh = TileMesh::default();
    let mut current = MeshChunk::default();
    let mut fill_tessellator = FillTessellator::new();
    let mut stroke_tessellator = StrokeTessellator::new();
    let stroke_options = StrokeOptions::default().with_line_width(DEFAULT_LINE_WIDTH);
    let fill_options = FillOptions::default();

    for layer in &tile.layers {
        // Guard against a degenerate extent — normalization divides by it.
        if layer.extent == 0 {
            continue;
        }
        let inv_extent = 1.0 / layer.extent as f32;

        for feature in &layer.features {
            let mut temp: VertexBuffers<VectorVertex, u16> = VertexBuffers::new();

            match &feature.geometry {
                VectorGeometry::Lines(lines) => {
                    let mut builder = Path::builder();
                    let mut has_segment = false;
                    for line in lines {
                        if line.len() < 2 {
                            continue;
                        }
                        let mut points = line
                            .iter()
                            .map(|p| point(p.x as f32 * inv_extent, p.y as f32 * inv_extent));
                        let first = points.next().expect("line has >= 2 points");
                        builder.begin(first);
                        for next in points {
                            builder.line_to(next);
                        }
                        builder.end(false);
                        has_segment = true;
                    }
                    let path = builder.build();
                    if !has_segment {
                        continue;
                    }
                    if let Err(error) = stroke_tessellator.tessellate_path(
                        &path,
                        &stroke_options,
                        &mut BuffersBuilder::new(&mut temp, WithColor(DEFAULT_LINE_COLOR)),
                    ) {
                        // Never panic: a bad feature must not poison the decode
                        // pool. Skip it and keep tessellating the rest.
                        log::warn!(
                            "stroke tessellation failed for layer '{}' feature {:?}: {error}",
                            layer.name,
                            feature.id
                        );
                    }
                }
                VectorGeometry::Polygons(polygons) => {
                    let mut builder = Path::builder();
                    let mut has_ring = false;
                    for polygon in polygons {
                        // Exterior + holes as closed rings; the fill tessellator
                        // resolves winding/holes across the whole path.
                        if polygon.exterior.len() >= 3 {
                            let mut points = polygon
                                .exterior
                                .iter()
                                .map(|p| point(p.x as f32 * inv_extent, p.y as f32 * inv_extent));
                            let first = points.next().expect("exterior has >= 3 points");
                            builder.begin(first);
                            for next in points {
                                builder.line_to(next);
                            }
                            builder.end(true);
                            has_ring = true;
                        }
                        for hole in &polygon.interiors {
                            if hole.len() < 3 {
                                continue;
                            }
                            let mut points = hole
                                .iter()
                                .map(|p| point(p.x as f32 * inv_extent, p.y as f32 * inv_extent));
                            let first = points.next().expect("hole has >= 3 points");
                            builder.begin(first);
                            for next in points {
                                builder.line_to(next);
                            }
                            builder.end(true);
                        }
                    }
                    let path = builder.build();
                    if !has_ring {
                        continue;
                    }
                    let _ = fill_tessellator.tessellate_path(
                        &path,
                        &fill_options,
                        &mut BuffersBuilder::new(&mut temp, WithColor(DEFAULT_FILL_COLOR)),
                    );
                }
                // V-3: points are skipped — the target layer (planet_osm_line)
                // has no point geometry, and points need a marker/quad path that
                // is out of scope here.
                VectorGeometry::Points(_) => continue,
            }

            if temp.vertices.is_empty() {
                continue;
            }
            // Flush the current chunk before it would exceed the u16 vertex
            // budget; `temp` is itself capped at u16 by lyon, so a fresh chunk
            // can always hold it.
            if !current.vertices.is_empty()
                && current.vertices.len() + temp.vertices.len() > MAX_CHUNK_VERTICES
            {
                mesh.chunks.push(std::mem::take(&mut current));
            }
            let base = current.vertices.len() as u16;
            current.vertices.extend_from_slice(&temp.vertices);
            current
                .indices
                .extend(temp.indices.iter().map(|index| index + base));
        }
    }

    if !current.vertices.is_empty() {
        mesh.chunks.push(current);
    }
    mesh
}

#[cfg(all(test, feature = "vector"))]
mod tests {
    use super::*;
    use osm_loader::content::{
        TilePoint, TilePolygon, VectorFeature, VectorGeometry, VectorLayer, VectorTile,
    };
    use std::collections::HashMap;

    fn feature(geometry: VectorGeometry) -> VectorFeature {
        VectorFeature {
            id: None,
            geometry,
            tags: HashMap::new(),
        }
    }

    fn tile(geometry: VectorGeometry) -> VectorTile {
        VectorTile {
            layers: vec![VectorLayer {
                name: "roads".to_owned(),
                extent: 4096,
                features: vec![feature(geometry)],
            }],
        }
    }

    // Asserts the mesh is drawable: at least one chunk, non-empty geometry,
    // triangle-list indices, and every index within its chunk's vertex count
    // (u16 validity).
    fn assert_drawable(mesh: &TileMesh) {
        assert!(!mesh.chunks.is_empty(), "expected at least one chunk");
        for chunk in &mesh.chunks {
            assert!(!chunk.vertices.is_empty(), "chunk has no vertices");
            assert!(!chunk.indices.is_empty(), "chunk has no indices");
            assert_eq!(chunk.indices.len() % 3, 0, "indices are not triangles");
            let vertex_count = chunk.vertices.len();
            for &index in &chunk.indices {
                assert!(
                    (index as usize) < vertex_count,
                    "index {index} out of range for {vertex_count} vertices"
                );
            }
        }
    }

    #[test]
    fn tessellates_line_feature_into_valid_chunks() {
        let line = vec![
            TilePoint { x: 100, y: 100 },
            TilePoint { x: 2000, y: 500 },
            TilePoint { x: 3000, y: 3000 },
        ];
        let mesh = tessellate(&tile(VectorGeometry::Lines(vec![line])));
        assert_drawable(&mesh);
    }

    #[test]
    fn tessellates_polygon_feature_into_valid_chunks() {
        let exterior = vec![
            TilePoint { x: 0, y: 0 },
            TilePoint { x: 2000, y: 0 },
            TilePoint { x: 2000, y: 2000 },
            TilePoint { x: 0, y: 2000 },
        ];
        let polygon = TilePolygon {
            exterior,
            interiors: Vec::new(),
        };
        let mesh = tessellate(&tile(VectorGeometry::Polygons(vec![polygon])));
        assert_drawable(&mesh);
    }

    // Feeds enough geometry to overflow MAX_CHUNK_VERTICES so the mesh is split
    // across multiple chunks, guarding both the u16 index rebase and the GPU
    // index-upload padding invariant (finding #1).
    #[test]
    fn splits_into_multiple_u16_valid_chunks() {
        // Many zigzag polylines; together their stroked vertices exceed the
        // per-chunk budget and force a split. Deterministic: fixed inputs.
        let mut features = Vec::new();
        for feature_index in 0..200 {
            let mut points = Vec::with_capacity(500);
            for point_index in 0..500 {
                let x = 50 + point_index * 7;
                // Alternate y so segments are non-collinear (real join geometry).
                let y = 100 + feature_index * 15 + (point_index % 2) * 30;
                points.push(TilePoint { x, y });
            }
            features.push(feature(VectorGeometry::Lines(vec![points])));
        }
        let vector_tile = VectorTile {
            layers: vec![VectorLayer {
                name: "roads".to_owned(),
                extent: 4096,
                features,
            }],
        };

        let mesh = tessellate(&vector_tile);
        assert!(
            mesh.chunks.len() > 1,
            "expected the mesh to split into multiple chunks, got {}",
            mesh.chunks.len()
        );
        assert_drawable(&mesh);

        for chunk in &mesh.chunks {
            // Every chunk must stay within the u16 range across the rebase.
            assert!(
                chunk.vertices.len() <= u16::MAX as usize + 1,
                "chunk exceeds u16 vertex range"
            );
            // The padded index-upload length is what reaches the GPU: it must be
            // 4-byte aligned, and never drop real index bytes.
            let raw = chunk.indices.len() * std::mem::size_of::<u16>();
            let padded = padded_index_bytes_len(&chunk.indices);
            assert_eq!(padded % 4, 0, "index upload length is not 4-byte aligned");
            assert!(padded >= raw, "padding must not shrink the index data");
            assert!(padded - raw < 4, "padding must be minimal");
        }
    }
}
