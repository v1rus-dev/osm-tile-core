//! Decoded tile content and the decoder abstraction.
//!
//! A tile is supplied EITHER as raster (PNG/WebP/JPEG) OR as vector (MVT); the
//! whole map instance runs one format, selected by [`TileFormat`]. Decoding is
//! synchronous — it runs on the engine's CPU decode-worker pool, never on an
//! async runtime — behind the [`TileDecoder`] trait, producing [`TileContent`].
//!
//! The public content types ([`TileContent`], [`RasterTile`], [`VectorTile`])
//! are always available. The concrete decoders are feature-gated so their heavy
//! dependencies stay out of downstream graphs: `RasterDecoder` behind
//! `raster-decode` (owns `image`), `MvtDecoder` behind `vector` (owns
//! `mvt-reader`/`geo-types`).

use thiserror::Error;

/// Tile delivery format for a single map instance.
///
/// This is a per-instance MODE, not a per-tile flag: an instance serves either
/// raster or vector tiles, and the engine picks the decoder and the HTTP
/// `Accept` header from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileFormat {
    /// Raster tiles (PNG/WebP/JPEG).
    Raster,
    /// Vector tiles (Mapbox Vector Tile / MVT protobuf).
    Vector,
}

impl TileFormat {
    /// HTTP `Accept` header value appropriate for this tile format.
    pub fn accept_header(self) -> &'static str {
        match self {
            TileFormat::Raster => "image/webp,image/png,image/jpeg,*/*;q=0.8",
            TileFormat::Vector => "application/x-protobuf",
        }
    }
}

/// A decoded raster tile as flat, tightly-packed RGBA8 pixels.
///
/// Deliberately free of any `image` crate type so the raster decoder's optional
/// `image` dependency never leaks into this crate's public API.
#[derive(Debug, Clone)]
pub struct RasterTile {
    /// Tile width in pixels.
    pub width: u32,
    /// Tile height in pixels.
    pub height: u32,
    /// Row-major RGBA8 pixels; length is `width * height * 4`.
    pub rgba: Vec<u8>,
}

/// A single point in tile-local integer coordinates (0..extent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilePoint {
    pub x: i32,
    pub y: i32,
}

/// A polygon in tile-local coordinates: one exterior ring plus zero or more
/// interior (hole) rings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilePolygon {
    pub exterior: Vec<TilePoint>,
    pub interiors: Vec<Vec<TilePoint>>,
}

/// Tile-local geometry of a vector feature.
///
/// Multi-geometries are flattened into the corresponding list variant, so a
/// `Point`/`MultiPoint` both land in `Points`, a `LineString`/`MultiLineString`
/// in `Lines`, and a `Polygon`/`MultiPolygon` in `Polygons`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorGeometry {
    Points(Vec<TilePoint>),
    Lines(Vec<Vec<TilePoint>>),
    Polygons(Vec<TilePolygon>),
}

/// A property value attached to a vector feature (a tile "tag" value).
#[derive(Debug, Clone, PartialEq)]
pub enum FeatureValue {
    String(String),
    Float(f64),
    Int(i64),
    Uint(u64),
    Bool(bool),
    Null,
}

/// A single decoded vector feature: geometry plus its property tags.
#[derive(Debug, Clone)]
pub struct VectorFeature {
    /// Optional feature id from the tile.
    pub id: Option<u64>,
    /// Tile-local geometry.
    pub geometry: VectorGeometry,
    /// Feature property tags (key -> value).
    pub tags: std::collections::HashMap<String, FeatureValue>,
}

/// A decoded vector layer.
#[derive(Debug, Clone)]
pub struct VectorLayer {
    /// Layer name as declared in the tile.
    pub name: String,
    /// The layer coordinate extent (tile-local units per tile edge). Read from
    /// the tile — not hardcoded to 4096.
    pub extent: u32,
    /// Features in the layer.
    pub features: Vec<VectorFeature>,
}

/// A decoded vector tile: tile-local geometry only, no tessellation.
#[derive(Debug, Clone, Default)]
pub struct VectorTile {
    pub layers: Vec<VectorLayer>,
}

impl VectorTile {
    /// Rough heap-size estimate (bytes) for cache accounting.
    fn size_bytes(&self) -> usize {
        let mut total = 0usize;
        for layer in &self.layers {
            total += layer.name.len();
            for feature in &layer.features {
                total += match &feature.geometry {
                    VectorGeometry::Points(points) => {
                        points.len() * std::mem::size_of::<TilePoint>()
                    }
                    VectorGeometry::Lines(lines) => lines
                        .iter()
                        .map(|line| line.len() * std::mem::size_of::<TilePoint>())
                        .sum(),
                    VectorGeometry::Polygons(polygons) => polygons
                        .iter()
                        .map(|polygon| {
                            let exterior = polygon.exterior.len();
                            let interiors: usize =
                                polygon.interiors.iter().map(|ring| ring.len()).sum();
                            (exterior + interiors) * std::mem::size_of::<TilePoint>()
                        })
                        .sum(),
                };
                for (key, value) in &feature.tags {
                    total += key.len();
                    total += match value {
                        FeatureValue::String(text) => text.len(),
                        _ => std::mem::size_of::<FeatureValue>(),
                    };
                }
            }
        }
        total
    }
}

/// Decoded tile payload: exactly one format per instance.
#[derive(Debug, Clone)]
pub enum TileContent {
    Raster(RasterTile),
    Vector(VectorTile),
}

impl TileContent {
    /// Approximate in-memory size in bytes, used for RAM-cache budgeting.
    pub fn size_bytes(&self) -> usize {
        match self {
            TileContent::Raster(raster) => raster.rgba.len(),
            TileContent::Vector(vector) => vector.size_bytes(),
        }
    }
}

/// Error produced when decoding raw tile bytes fails.
#[derive(Debug, Error)]
pub enum DecodeError {
    /// Raster (image) decoding failed. The message is preserved verbatim from
    /// the raster decoder so existing raster diagnostics are unchanged.
    #[error("{0}")]
    Raster(String),
    /// Vector (MVT) decoding failed.
    #[error("{0}")]
    Vector(String),
}

/// Synchronous tile decoder.
///
/// Implementations run on the engine's CPU decode-worker pool (a plain thread
/// pool), so `decode` is intentionally synchronous and must never block on an
/// async runtime.
pub trait TileDecoder: Send + Sync {
    fn decode(&self, bytes: Vec<u8>) -> Result<TileContent, DecodeError>;
}

// --- Raster decoder --------------------------------------------------------

/// Magic prefix identifying the engine's pre-decoded raw-RGBA cache format.
#[cfg(feature = "raster-decode")]
const RAW_RGBA_CACHE_MAGIC: &[u8; 8] = b"OSMRGBA1";

/// Decodes raster tiles (PNG/WebP/JPEG, plus the raw-RGBA cache fast-path) into
/// [`RasterTile`].
#[cfg(feature = "raster-decode")]
#[derive(Debug, Clone, Copy, Default)]
pub struct RasterDecoder;

#[cfg(feature = "raster-decode")]
impl RasterDecoder {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(feature = "raster-decode")]
impl TileDecoder for RasterDecoder {
    fn decode(&self, bytes: Vec<u8>) -> Result<TileContent, DecodeError> {
        decode_raster_bytes(bytes)
            .map(TileContent::Raster)
            .map_err(DecodeError::Raster)
    }
}

// Body moved verbatim from the engine's former `decode_tile_bytes`; behavior is
// preserved 1:1 (including the `OSMRGBA1` fast-path and error message text).
#[cfg(feature = "raster-decode")]
fn decode_raster_bytes(bytes: Vec<u8>) -> Result<RasterTile, String> {
    use image::GenericImageView;

    // Pre-decoded-RGBA cache format: tiles the engine previously wrote back to
    // disk as raw RGBA (8-byte magic + u32 width + u32 height + pixels), decoded
    // here without going through the image codec path.
    if bytes.len() > 16 && &bytes[..8] == RAW_RGBA_CACHE_MAGIC {
        let width = u32::from_le_bytes(
            bytes[8..12]
                .try_into()
                .map_err(|_| "raw RGBA tile width header is invalid".to_owned())?,
        );
        let height = u32::from_le_bytes(
            bytes[12..16]
                .try_into()
                .map_err(|_| "raw RGBA tile height header is invalid".to_owned())?,
        );
        let rgba = bytes[16..].to_vec();
        let expected = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| "raw RGBA tile dimensions overflow".to_owned())?
            as usize;
        if rgba.len() == expected {
            return Ok(RasterTile {
                width,
                height,
                rgba,
            });
        }
        return Err(format!(
            "raw RGBA tile has {} bytes, expected {} for {}x{}",
            rgba.len(),
            expected,
            width,
            height
        ));
    }

    let image = image::load_from_memory(&bytes).map_err(|error| {
        format!(
            "failed to decode tile bytes: {error}; len={} first_bytes={}",
            bytes.len(),
            first_bytes_hex(&bytes)
        )
    })?;
    let (width, height) = image.dimensions();
    Ok(RasterTile {
        width,
        height,
        rgba: image.to_rgba8().into_raw(),
    })
}

#[cfg(feature = "raster-decode")]
fn first_bytes_hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .take(16)
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

// --- Vector (MVT) decoder --------------------------------------------------

/// Decodes Mapbox Vector Tile (MVT) protobuf bytes into [`VectorTile`] using
/// `mvt-reader`. Coordinates are requested as `i32` so geometry is kept in
/// native tile-local integer units.
#[cfg(feature = "vector")]
#[derive(Debug, Clone, Copy, Default)]
pub struct MvtDecoder;

#[cfg(feature = "vector")]
impl MvtDecoder {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(feature = "vector")]
impl TileDecoder for MvtDecoder {
    fn decode(&self, bytes: Vec<u8>) -> Result<TileContent, DecodeError> {
        use mvt_reader::Reader;

        let reader = Reader::new(bytes).map_err(|error| DecodeError::Vector(error.to_string()))?;
        let metadata = reader
            .get_layer_metadata()
            .map_err(|error| DecodeError::Vector(error.to_string()))?;

        let mut layers = Vec::with_capacity(metadata.len());
        for layer in &metadata {
            let features_raw = reader
                .get_features_as::<i32>(layer.layer_index)
                .map_err(|error| DecodeError::Vector(error.to_string()))?;
            let mut features = Vec::with_capacity(features_raw.len());
            for feature in features_raw {
                let Some(geometry) = convert_geometry(&feature.geometry) else {
                    // Geometry kinds MVT never emits (GeometryCollection, Line,
                    // Rect, Triangle) are skipped rather than failing the tile.
                    continue;
                };
                features.push(VectorFeature {
                    id: feature.id,
                    geometry,
                    tags: convert_tags(feature.properties),
                });
            }
            layers.push(VectorLayer {
                name: layer.name.clone(),
                extent: layer.extent,
                features,
            });
        }

        Ok(TileContent::Vector(VectorTile { layers }))
    }
}

#[cfg(feature = "vector")]
fn convert_geometry(geometry: &geo_types::Geometry<i32>) -> Option<VectorGeometry> {
    use geo_types::Geometry;

    match geometry {
        Geometry::Point(point) => Some(VectorGeometry::Points(vec![coord_to_point(&point.0)])),
        Geometry::MultiPoint(points) => Some(VectorGeometry::Points(
            points
                .0
                .iter()
                .map(|point| coord_to_point(&point.0))
                .collect(),
        )),
        Geometry::LineString(line) => {
            Some(VectorGeometry::Lines(vec![line_string_to_points(line)]))
        }
        Geometry::MultiLineString(lines) => Some(VectorGeometry::Lines(
            lines.0.iter().map(line_string_to_points).collect(),
        )),
        Geometry::Polygon(polygon) => {
            Some(VectorGeometry::Polygons(vec![polygon_to_tile(polygon)]))
        }
        Geometry::MultiPolygon(polygons) => Some(VectorGeometry::Polygons(
            polygons.0.iter().map(polygon_to_tile).collect(),
        )),
        _ => None,
    }
}

#[cfg(feature = "vector")]
fn coord_to_point(coord: &geo_types::Coord<i32>) -> TilePoint {
    TilePoint {
        x: coord.x,
        y: coord.y,
    }
}

#[cfg(feature = "vector")]
fn line_string_to_points(line: &geo_types::LineString<i32>) -> Vec<TilePoint> {
    line.0.iter().map(coord_to_point).collect()
}

#[cfg(feature = "vector")]
fn polygon_to_tile(polygon: &geo_types::Polygon<i32>) -> TilePolygon {
    TilePolygon {
        exterior: line_string_to_points(polygon.exterior()),
        interiors: polygon
            .interiors()
            .iter()
            .map(line_string_to_points)
            .collect(),
    }
}

#[cfg(feature = "vector")]
fn convert_tags(
    properties: Option<std::collections::HashMap<String, mvt_reader::feature::Value>>,
) -> std::collections::HashMap<String, FeatureValue> {
    use mvt_reader::feature::Value;

    let Some(properties) = properties else {
        return std::collections::HashMap::new();
    };
    properties
        .into_iter()
        .map(|(key, value)| {
            let value = match value {
                Value::String(text) => FeatureValue::String(text),
                Value::Float(number) => FeatureValue::Float(f64::from(number)),
                Value::Double(number) => FeatureValue::Float(number),
                Value::Int(number) | Value::SInt(number) => FeatureValue::Int(number),
                Value::UInt(number) => FeatureValue::Uint(number),
                Value::Bool(flag) => FeatureValue::Bool(flag),
                Value::Null => FeatureValue::Null,
            };
            (key, value)
        })
        .collect()
}

#[cfg(all(test, feature = "vector"))]
mod tests {
    use super::*;

    // A minimal hand-crafted MVT: one layer "roads" (extent 4096) with a single
    // LineString feature (2 points). Built as raw protobuf bytes so no real tile
    // fixture is committed. Wire format (vector_tile.proto):
    //   Tile.layers = field 3 (message)
    //   Layer.version = field 15 (varint), .name = 1 (string),
    //        .features = 2 (message), .extent = 5 (varint)
    //   Feature.type = 3 (enum: 2 = LINESTRING), .geometry = 4 (packed uint32)
    // Geometry for a 2-point line: MoveTo(1) + (dx,dy), LineTo(1) + (dx,dy)
    //   command = (count << 3) | id; params are zigzag-encoded.
    fn minimal_line_tile() -> Vec<u8> {
        // geometry: MoveTo count=1 -> (1<<3)|1 = 9; params zigzag(5)=10, zigzag(6)=12
        //           LineTo count=1 -> (1<<3)|2 = 10; params zigzag(10)=20, zigzag(0)=0
        let geometry: [u8; 6] = [9, 10, 12, 10, 20, 0];

        let mut feature = Vec::new();
        // field 3 (type), varint, LINESTRING = 2
        feature.push((3 << 3) | 0);
        feature.push(2);
        // field 4 (geometry), packed uint32 -> length-delimited
        feature.push((4 << 3) | 2);
        feature.push(geometry.len() as u8);
        feature.extend_from_slice(&geometry);

        let mut layer = Vec::new();
        // field 15 (version) = 2
        layer.push((15 << 3) | 0);
        layer.push(2);
        // field 1 (name) = "roads"
        layer.push((1 << 3) | 2);
        layer.push(5);
        layer.extend_from_slice(b"roads");
        // field 2 (features) = feature message
        layer.push((2 << 3) | 2);
        layer.push(feature.len() as u8);
        layer.extend_from_slice(&feature);
        // field 5 (extent) = 4096
        layer.push((5 << 3) | 0);
        // 4096 as varint: 0x80 0x20
        layer.push(0x80);
        layer.push(0x20);

        let mut tile = Vec::new();
        // field 3 (layers) = layer message
        tile.push((3 << 3) | 2);
        tile.push(layer.len() as u8);
        tile.extend_from_slice(&layer);
        tile
    }

    #[test]
    fn mvt_decoder_decodes_layer_features_and_geometry() {
        let decoder = MvtDecoder::new();
        let content = decoder.decode(minimal_line_tile()).expect("decode ok");

        let TileContent::Vector(tile) = content else {
            panic!("expected vector content");
        };
        assert_eq!(tile.layers.len(), 1);
        let layer = &tile.layers[0];
        assert_eq!(layer.name, "roads");
        assert_eq!(layer.extent, 4096);
        assert_eq!(layer.features.len(), 1);

        match &layer.features[0].geometry {
            VectorGeometry::Lines(lines) => {
                assert_eq!(lines.len(), 1);
                // MoveTo (5,6) then LineTo delta (10,0) -> absolute (15,6).
                assert_eq!(
                    lines[0],
                    vec![TilePoint { x: 5, y: 6 }, TilePoint { x: 15, y: 6 }]
                );
            }
            other => panic!("expected line geometry, got {other:?}"),
        }
    }
}
