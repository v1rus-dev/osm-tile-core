//! Public marker configuration value objects.
//!
//! Every type here is plain data (`Debug + Clone + PartialEq`), free of any
//! `wgpu`/`image`/font/GPU dependency, so the whole marker *contract* stays
//! usable from the mobile facade over UniFFI. Constrained types expose a
//! consume-and-return-`Self` `validate()` smart-constructor matching the rest of
//! the crate (`MapCamera::validate`, `LayerCommon::validate`).
//!
//! This module defines the full public API surface for all marker phases; only
//! the *behavior* of later phases is unimplemented — the types compile and
//! validate now so the public contract never breaks between phases.

use std::collections::BTreeSet;

use osm_core::validate_zoom_level;

use crate::RenderError;

/// Non-premultiplied 8-bit sRGBA color, component order `[r, g, b, a]`.
///
/// Every `u8` combination is valid, so this type carries no `validate()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RgbaColor(pub [u8; 4]);

impl RgbaColor {
    /// Opaque black.
    pub const BLACK: Self = Self([0, 0, 0, 255]);
    /// Opaque white.
    pub const WHITE: Self = Self([255, 255, 255, 255]);
    /// Fully transparent.
    pub const TRANSPARENT: Self = Self([0, 0, 0, 0]);
}

/// Closed set of procedural default-point shapes (AC-7).
///
/// Exhaustive on purpose: consumers get compile-time completeness when they
/// `match` on it. Adding a shape would be a deliberate breaking change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MarkerShape {
    #[default]
    Circle,
    Square,
    Triangle,
    Pin,
}

/// Appearance of a procedural default-point marker (shape/color/size/stroke),
/// rendered via an in-shader SDF fill — no atlas, no rasterizer (AC-7).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefaultPointStyle {
    pub shape: MarkerShape,
    pub color: RgbaColor,
    /// Diameter/extent in device-independent pixels; must be positive & finite.
    pub size_px: f32,
    /// Outline width in pixels; must be non-negative & finite (`0.0` = no stroke).
    pub stroke_width_px: f32,
    pub stroke_color: RgbaColor,
}

impl Default for DefaultPointStyle {
    fn default() -> Self {
        Self {
            shape: MarkerShape::Circle,
            color: RgbaColor([66, 133, 244, 255]),
            size_px: 16.0,
            stroke_width_px: 2.0,
            stroke_color: RgbaColor::WHITE,
        }
    }
}

impl DefaultPointStyle {
    pub fn validate(self) -> Result<Self, RenderError> {
        if !self.size_px.is_finite() || self.size_px <= 0.0 {
            return Err(RenderError::InvalidMarkerSize { size: self.size_px });
        }
        if !self.stroke_width_px.is_finite() || self.stroke_width_px < 0.0 {
            return Err(RenderError::InvalidStrokeWidth {
                width: self.stroke_width_px,
            });
        }
        Ok(self)
    }
}

/// Opaque handle to a host-registered icon; assigned by the engine's atlas
/// (Phase 1). A plain newtype so it stays FFI-friendly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IconId(pub u64);

/// Source of a marker icon. Carries only bytes/path/id — **never** a decoded
/// image or GPU texture (that stays in the engine crate).
///
/// `#[non_exhaustive]`: future sources (e.g. a named resource) can be added
/// without breaking downstream `match`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum IconSource {
    /// Raw encoded (PNG/SVG) bytes.
    Bytes(Vec<u8>),
    /// Filesystem path to an encoded asset.
    Path(String),
    /// A previously registered icon.
    Id(IconId),
}

/// What a marker draws: either a procedural default point or a registered icon.
///
/// Exhaustive — the closed choice between the default and an icon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarkerIcon {
    Default(DefaultPointStyle),
    Icon(IconId),
}

impl Default for MarkerIcon {
    fn default() -> Self {
        Self::Default(DefaultPointStyle::default())
    }
}

impl MarkerIcon {
    pub fn validate(self) -> Result<Self, RenderError> {
        match self {
            Self::Default(style) => Ok(Self::Default(style.validate()?)),
            Self::Icon(id) => Ok(Self::Icon(id)),
        }
    }
}

/// Minimal style wrapper carrying the marker's icon. Kept intentionally small;
/// per-marker placement/label live in `MarkerOptions` (T-2).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MarkerStyle {
    pub icon: MarkerIcon,
}

impl MarkerStyle {
    pub fn validate(self) -> Result<Self, RenderError> {
        Ok(Self {
            icon: self.icon.validate()?,
        })
    }
}

/// Named anchor position, resolving to a normalized point where `x` runs
/// left→right (`0.0`→`1.0`) and `y` runs top→bottom (`0.0`→`1.0`).
///
/// Exhaustive closed set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NamedAnchor {
    Center,
    Top,
    Bottom,
    Left,
    Right,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl NamedAnchor {
    /// Resolves this named position to a normalized `[x, y]` point in `[0,1]²`.
    pub fn to_normalized(self) -> [f32; 2] {
        match self {
            Self::Center => [0.5, 0.5],
            Self::Top => [0.5, 0.0],
            Self::Bottom => [0.5, 1.0],
            Self::Left => [0.0, 0.5],
            Self::Right => [1.0, 0.5],
            Self::TopLeft => [0.0, 0.0],
            Self::TopRight => [1.0, 0.0],
            Self::BottomLeft => [0.0, 1.0],
            Self::BottomRight => [1.0, 1.0],
        }
    }
}

/// How a marker's anchor point is expressed: a named position or an explicit
/// normalized `[0,1]²` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnchorPoint {
    Named(NamedAnchor),
    /// Explicit normalized point; each component must be finite in `0.0..=1.0`.
    Normalized([f32; 2]),
}

/// Marker anchor: the normalized point that touches the geo coordinate, plus an
/// additional screen-space pixel offset (AC-8).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anchor {
    pub point: AnchorPoint,
    /// Screen-space pixel offset `[dx, dy]` applied after anchoring.
    pub pixel_offset: [f32; 2],
}

impl Default for Anchor {
    fn default() -> Self {
        Self {
            point: AnchorPoint::Named(NamedAnchor::Center),
            pixel_offset: [0.0, 0.0],
        }
    }
}

impl Anchor {
    /// Resolves the anchor to its normalized `[x, y]` point (ignoring the pixel
    /// offset, which is applied separately in screen space).
    pub fn resolve(&self) -> [f32; 2] {
        match self.point {
            AnchorPoint::Named(named) => named.to_normalized(),
            AnchorPoint::Normalized(point) => point,
        }
    }

    pub fn validate(self) -> Result<Self, RenderError> {
        if let AnchorPoint::Normalized([x, y]) = self.point
            && (!x.is_finite()
                || !y.is_finite()
                || !(0.0..=1.0).contains(&x)
                || !(0.0..=1.0).contains(&y))
        {
            return Err(RenderError::InvalidAnchor { x, y });
        }

        let [dx, dy] = self.pixel_offset;
        if !dx.is_finite() || !dy.is_finite() {
            return Err(RenderError::InvalidAnchor { x: dx, y: dy });
        }

        Ok(self)
    }
}

/// Closed set of font weights (standard CSS numeric weights).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FontWeight {
    Thin,
    ExtraLight,
    Light,
    #[default]
    Regular,
    Medium,
    SemiBold,
    Bold,
    ExtraBold,
    Black,
}

impl FontWeight {
    /// The standard CSS numeric weight (100..=900).
    pub fn to_u16(self) -> u16 {
        match self {
            Self::Thin => 100,
            Self::ExtraLight => 200,
            Self::Light => 300,
            Self::Regular => 400,
            Self::Medium => 500,
            Self::SemiBold => 600,
            Self::Bold => 700,
            Self::ExtraBold => 800,
            Self::Black => 900,
        }
    }
}

/// Per-label text style (AC-11). Plain data — a family *name*, never a resolved
/// font handle.
#[derive(Debug, Clone, PartialEq)]
pub struct TextStyle {
    pub family: String,
    /// Font size in pixels; must be positive & finite.
    pub size_px: f32,
    pub weight: FontWeight,
    pub italic: bool,
    pub color: RgbaColor,
    /// Extra spacing between glyphs in pixels; may be negative but must be finite.
    pub letter_spacing: f32,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            family: String::new(),
            size_px: 12.0,
            weight: FontWeight::Regular,
            italic: false,
            color: RgbaColor::BLACK,
            letter_spacing: 0.0,
        }
    }
}

impl TextStyle {
    pub fn validate(self) -> Result<Self, RenderError> {
        if !self.size_px.is_finite() || self.size_px <= 0.0 {
            return Err(RenderError::InvalidTextStyle {
                field: "size_px",
                value: self.size_px,
            });
        }
        if !self.letter_spacing.is_finite() {
            return Err(RenderError::InvalidTextStyle {
                field: "letter_spacing",
                value: self.letter_spacing,
            });
        }
        Ok(self)
    }
}

/// Where a text label sits relative to its marker. Exhaustive closed set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LabelPosition {
    #[default]
    Below,
    Above,
    Left,
    Right,
    Center,
}

/// Label placement: a closed-set position plus an optional pixel offset (AC-11).
/// Defaults to `Below` with no offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelPlacement {
    pub position: LabelPosition,
    /// Screen-space pixel offset `[dx, dy]`.
    pub pixel_offset: [f32; 2],
}

impl Default for LabelPlacement {
    fn default() -> Self {
        Self {
            position: LabelPosition::Below,
            pixel_offset: [0.0, 0.0],
        }
    }
}

/// A marker's optional text label: the string plus its placement and style
/// (AC-11). Plain data — `Clone + PartialEq` — so it stays FFI-friendly and keeps
/// `MarkerOptions`' derives intact.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerLabel {
    pub text: String,
    pub placement: LabelPlacement,
    pub style: TextStyle,
}

impl MarkerLabel {
    pub fn validate(self) -> Result<Self, RenderError> {
        let style = self.style.validate()?;
        Ok(Self {
            text: self.text,
            placement: self.placement,
            style,
        })
    }
}

/// Declarative, `Clone + PartialEq` per-layer marker filter (AC-28) — never a
/// boxed closure, so `MarkerLayer`/`MapLayer` keep their derives and the filter
/// is FFI-serializable.
///
/// A closed algebra: exhaustive on purpose (adding a combinator is a rare,
/// deliberate breaking change).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum MarkerFilter {
    /// Matches every marker.
    #[default]
    All,
    /// Matches markers whose `kind` is in the set (ordered for clean `PartialEq`).
    ByKind(BTreeSet<String>),
    /// Matches markers whose current zoom is within `[min, max]` inclusive.
    ByZoom { min: u32, max: u32 },
    /// Matches when every sub-filter matches (empty ⇒ matches).
    And(Vec<MarkerFilter>),
    /// Matches when any sub-filter matches (empty ⇒ does not match).
    Or(Vec<MarkerFilter>),
    /// Matches when the inner filter does not.
    Not(Box<MarkerFilter>),
}

impl MarkerFilter {
    /// Evaluates the filter against a marker `kind` at the given `zoom`.
    pub fn matches(&self, kind: &str, zoom: u32) -> bool {
        match self {
            Self::All => true,
            Self::ByKind(kinds) => kinds.contains(kind),
            Self::ByZoom { min, max } => *min <= zoom && zoom <= *max,
            Self::And(filters) => filters.iter().all(|filter| filter.matches(kind, zoom)),
            Self::Or(filters) => filters.iter().any(|filter| filter.matches(kind, zoom)),
            Self::Not(filter) => !filter.matches(kind, zoom),
        }
    }

    pub fn validate(self) -> Result<Self, RenderError> {
        match self {
            Self::ByZoom { min, max } => {
                validate_zoom_level(min).map_err(RenderError::from)?;
                validate_zoom_level(max).map_err(RenderError::from)?;
                if min > max {
                    return Err(RenderError::InvalidMarkerZoomRange {
                        min_zoom: min,
                        max_zoom: max,
                    });
                }
                Ok(Self::ByZoom { min, max })
            }
            Self::And(filters) => Ok(Self::And(
                filters
                    .into_iter()
                    .map(Self::validate)
                    .collect::<Result<_, _>>()?,
            )),
            Self::Or(filters) => Ok(Self::Or(
                filters
                    .into_iter()
                    .map(Self::validate)
                    .collect::<Result<_, _>>()?,
            )),
            Self::Not(filter) => Ok(Self::Not(Box::new(filter.validate()?))),
            other => Ok(other),
        }
    }
}

/// How a cluster radius is expressed (AC-4). `Pixels` is screen-space and
/// reproduces the original pixel-radius behavior exactly; `Meters` is
/// geographic and is converted to a pixel radius **at the caller** (the GPU
/// clustering path), at one focal reference latitude, just before building
/// `ClusterParams` — the pure `clustering` module never sees meters (AC-7).
///
/// Exhaustive closed set: adding a mode is a deliberate breaking change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClusterRadius {
    /// Screen-space grid radius in pixels.
    Pixels(f32),
    /// Geographic radius in meters, converted to pixels at the focal latitude
    /// and snapped zoom by the caller (zoom-invariant grouping, AC-5).
    Meters(f32),
}

impl Default for ClusterRadius {
    /// The historical default radius (60 px), so existing configs are unchanged.
    fn default() -> Self {
        Self::Pixels(60.0)
    }
}

impl ClusterRadius {
    /// The raw magnitude of either variant (px or m), for validation.
    fn magnitude(self) -> f32 {
        match self {
            Self::Pixels(px) => px,
            Self::Meters(m) => m,
        }
    }

    /// Both variants must be finite & strictly positive (AC-6); an invalid value
    /// takes the existing radius-validation error path, never a panic/clamp.
    pub fn validate(self) -> Result<Self, RenderError> {
        let value = self.magnitude();
        if !value.is_finite() || value <= 0.0 {
            return Err(RenderError::InvalidClusterRadius {
                radius: value as f64,
            });
        }
        Ok(self)
    }
}

/// Per-layer clustering configuration (AC-14). Behavior is Phase 2; the type is
/// defined now.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterOptions {
    /// Grid cell radius, in pixels or meters (AC-4); must be positive & finite.
    pub radius: ClusterRadius,
    /// Zoom at/above which clustering stops (individual markers are shown).
    pub max_zoom: u32,
    /// Minimum members for a cluster to form; must be at least 2.
    pub min_points: usize,
    /// Grouping algorithm to use (AC-15). A closed enum — always valid.
    pub algorithm: ClusterAlgorithm,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            radius: ClusterRadius::default(),
            max_zoom: 16,
            min_points: 2,
            algorithm: ClusterAlgorithm::default(),
        }
    }
}

impl ClusterOptions {
    pub fn validate(self) -> Result<Self, RenderError> {
        self.radius.validate()?;
        validate_zoom_level(self.max_zoom).map_err(RenderError::from)?;
        if self.min_points < 2 {
            return Err(RenderError::InvalidClusterMinPoints {
                min_points: self.min_points,
            });
        }
        Ok(self)
    }
}

/// Clustering algorithm selector (AC-15). `Radial` is the default; `Grid` stays
/// selectable (mobile parity).
///
/// `#[non_exhaustive]`: a smart/tree-based algorithm may be added later without
/// breaking downstream `match`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ClusterAlgorithm {
    #[default]
    Radial,
    Grid,
}

/// A cluster size bucket: members `>= min_count` render at `size_px` (AC-16).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterSizeBucket {
    pub min_count: usize,
    /// Rendered size in pixels; must be positive & finite.
    pub size_px: f32,
}

/// Visual style of a rendered cluster: a default-point backing, optional
/// count-bucketed sizing, and the count-label text style (AC-16).
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterStyle {
    pub point: DefaultPointStyle,
    /// Optional count-bucketed sizing; empty ⇒ the backing `point.size_px` is used.
    pub size_buckets: Vec<ClusterSizeBucket>,
    pub count_text: TextStyle,
}

impl Default for ClusterStyle {
    fn default() -> Self {
        Self {
            // Backing base well above `DefaultPointStyle::size_px` (16 px) so a
            // cluster rep is unambiguously larger than a regular marker (AC-1).
            point: DefaultPointStyle {
                size_px: 32.0,
                ..DefaultPointStyle::default()
            },
            // Default count-driven tiers (small/medium/large by member count):
            // denser clusters render larger, monotonically (AC-1). Every tier is
            // > 16 px, so any cluster is larger than a regular marker.
            size_buckets: vec![
                ClusterSizeBucket {
                    min_count: 2,
                    size_px: 32.0,
                },
                ClusterSizeBucket {
                    min_count: 10,
                    size_px: 44.0,
                },
                ClusterSizeBucket {
                    min_count: 50,
                    size_px: 56.0,
                },
            ],
            count_text: TextStyle {
                color: RgbaColor::WHITE,
                ..TextStyle::default()
            },
        }
    }
}

impl ClusterStyle {
    pub fn validate(self) -> Result<Self, RenderError> {
        let point = self.point.validate()?;
        for bucket in &self.size_buckets {
            if !bucket.size_px.is_finite() || bucket.size_px <= 0.0 {
                return Err(RenderError::InvalidMarkerSize {
                    size: bucket.size_px,
                });
            }
        }
        let count_text = self.count_text.validate()?;
        Ok(Self {
            point,
            size_buckets: self.size_buckets,
            count_text,
        })
    }
}

/// Interpolation easing for marker animations. Closed set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Easing {
    #[default]
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
}

/// Pure marker-animation *descriptor* (no runtime state) — the runtime tick is
/// Phase 4 (AC-22/AC-23).
///
/// `#[non_exhaustive]`: more animation kinds may be added without breaking
/// downstream `match`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum MarkerAnimation {
    /// Fade the marker in/out over `duration_ms`.
    Fade { duration_ms: u32, easing: Easing },
    /// Combined size + fade over `duration_ms`.
    SizeFade { duration_ms: u32, easing: Easing },
    /// Move the marker to its target over `duration_ms` (target supplied at
    /// runtime in Phase 4), interpolated in projected space.
    Move { duration_ms: u32, easing: Easing },
}

impl MarkerAnimation {
    /// Duration of this animation in milliseconds.
    pub fn duration_ms(&self) -> u32 {
        match self {
            Self::Fade { duration_ms, .. }
            | Self::SizeFade { duration_ms, .. }
            | Self::Move { duration_ms, .. } => *duration_ms,
        }
    }

    pub fn validate(self) -> Result<Self, RenderError> {
        let duration_ms = self.duration_ms();
        if duration_ms == 0 {
            return Err(RenderError::InvalidAnimationDuration { duration_ms });
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_point_style_happy_path_and_rejects() {
        assert!(DefaultPointStyle::default().validate().is_ok());

        let bad_size = DefaultPointStyle {
            size_px: 0.0,
            ..DefaultPointStyle::default()
        };
        assert!(matches!(
            bad_size.validate(),
            Err(RenderError::InvalidMarkerSize { .. })
        ));

        let nan_size = DefaultPointStyle {
            size_px: f32::NAN,
            ..DefaultPointStyle::default()
        };
        assert!(matches!(
            nan_size.validate(),
            Err(RenderError::InvalidMarkerSize { .. })
        ));

        let bad_stroke = DefaultPointStyle {
            stroke_width_px: -1.0,
            ..DefaultPointStyle::default()
        };
        assert!(matches!(
            bad_stroke.validate(),
            Err(RenderError::InvalidStrokeWidth { .. })
        ));
    }

    #[test]
    fn marker_icon_validates_default_variant() {
        assert!(MarkerIcon::default().validate().is_ok());
        assert!(matches!(
            MarkerIcon::Default(DefaultPointStyle {
                size_px: -3.0,
                ..DefaultPointStyle::default()
            })
            .validate(),
            Err(RenderError::InvalidMarkerSize { .. })
        ));
        assert!(MarkerIcon::Icon(IconId(7)).validate().is_ok());
    }

    #[test]
    fn anchor_named_resolution_and_default() {
        assert_eq!(NamedAnchor::Center.to_normalized(), [0.5, 0.5]);
        assert_eq!(NamedAnchor::TopLeft.to_normalized(), [0.0, 0.0]);
        assert_eq!(NamedAnchor::BottomRight.to_normalized(), [1.0, 1.0]);
        assert_eq!(NamedAnchor::Top.to_normalized(), [0.5, 0.0]);

        let anchor = Anchor::default();
        assert_eq!(anchor.resolve(), [0.5, 0.5]);
        assert_eq!(anchor.pixel_offset, [0.0, 0.0]);

        let explicit = Anchor {
            point: AnchorPoint::Normalized([0.25, 0.75]),
            pixel_offset: [3.0, -4.0],
        };
        assert_eq!(explicit.resolve(), [0.25, 0.75]);
    }

    #[test]
    fn anchor_validate_rejects_out_of_range_and_nan_offset() {
        assert!(Anchor::default().validate().is_ok());
        assert!(
            Anchor {
                point: AnchorPoint::Normalized([0.0, 1.0]),
                pixel_offset: [10.0, 10.0],
            }
            .validate()
            .is_ok()
        );

        assert!(matches!(
            Anchor {
                point: AnchorPoint::Normalized([1.5, 0.5]),
                pixel_offset: [0.0, 0.0],
            }
            .validate(),
            Err(RenderError::InvalidAnchor { .. })
        ));
        assert!(matches!(
            Anchor {
                point: AnchorPoint::Named(NamedAnchor::Center),
                pixel_offset: [f32::INFINITY, 0.0],
            }
            .validate(),
            Err(RenderError::InvalidAnchor { .. })
        ));
    }

    #[test]
    fn text_style_happy_path_and_rejects() {
        assert!(TextStyle::default().validate().is_ok());
        // Negative letter spacing is allowed (tighter tracking).
        assert!(
            TextStyle {
                letter_spacing: -0.5,
                ..TextStyle::default()
            }
            .validate()
            .is_ok()
        );

        assert!(matches!(
            TextStyle {
                size_px: 0.0,
                ..TextStyle::default()
            }
            .validate(),
            Err(RenderError::InvalidTextStyle {
                field: "size_px",
                ..
            })
        ));
        assert!(matches!(
            TextStyle {
                letter_spacing: f32::NAN,
                ..TextStyle::default()
            }
            .validate(),
            Err(RenderError::InvalidTextStyle {
                field: "letter_spacing",
                ..
            })
        ));
    }

    #[test]
    fn font_weight_maps_to_css_numeric() {
        assert_eq!(FontWeight::default(), FontWeight::Regular);
        assert_eq!(FontWeight::Regular.to_u16(), 400);
        assert_eq!(FontWeight::Bold.to_u16(), 700);
        assert_eq!(FontWeight::Thin.to_u16(), 100);
        assert_eq!(FontWeight::Black.to_u16(), 900);
    }

    #[test]
    fn label_placement_defaults_to_below() {
        let placement = LabelPlacement::default();
        assert_eq!(placement.position, LabelPosition::Below);
        assert_eq!(placement, LabelPlacement::default());
        assert_eq!(LabelPosition::default(), LabelPosition::Below);
    }

    #[test]
    fn marker_filter_all_matches_everything() {
        let filter = MarkerFilter::All;
        assert!(filter.matches("cafe", 0));
        assert!(filter.matches("", 30));
        assert!(filter.matches("anything", 15));
    }

    #[test]
    fn marker_filter_by_kind_includes_and_excludes() {
        let filter = MarkerFilter::ByKind(BTreeSet::from(["cafe".to_owned(), "shop".to_owned()]));
        assert!(filter.matches("cafe", 10));
        assert!(filter.matches("shop", 10));
        assert!(!filter.matches("hotel", 10));
    }

    #[test]
    fn marker_filter_by_zoom_in_and_out_of_range() {
        let filter = MarkerFilter::ByZoom { min: 10, max: 18 };
        assert!(filter.matches("cafe", 10));
        assert!(filter.matches("cafe", 18));
        assert!(filter.matches("cafe", 14));
        assert!(!filter.matches("cafe", 9));
        assert!(!filter.matches("cafe", 19));
    }

    #[test]
    fn marker_filter_and_or_not_composition() {
        let and = MarkerFilter::And(vec![
            MarkerFilter::ByKind(BTreeSet::from(["cafe".to_owned()])),
            MarkerFilter::ByZoom { min: 12, max: 20 },
        ]);
        assert!(and.matches("cafe", 15));
        assert!(!and.matches("cafe", 11));
        assert!(!and.matches("shop", 15));

        let or = MarkerFilter::Or(vec![
            MarkerFilter::ByKind(BTreeSet::from(["cafe".to_owned()])),
            MarkerFilter::ByZoom { min: 12, max: 20 },
        ]);
        assert!(or.matches("cafe", 5));
        assert!(or.matches("shop", 15));
        assert!(!or.matches("shop", 5));

        let not = MarkerFilter::Not(Box::new(MarkerFilter::ByKind(BTreeSet::from([
            "cafe".to_owned()
        ]))));
        assert!(not.matches("shop", 10));
        assert!(!not.matches("cafe", 10));

        // Empty combinators: And ⇒ true, Or ⇒ false.
        assert!(MarkerFilter::And(vec![]).matches("x", 1));
        assert!(!MarkerFilter::Or(vec![]).matches("x", 1));
    }

    #[test]
    fn marker_filter_partial_eq() {
        assert_eq!(MarkerFilter::All, MarkerFilter::All);
        assert_eq!(
            MarkerFilter::ByKind(BTreeSet::from(["a".to_owned(), "b".to_owned()])),
            MarkerFilter::ByKind(BTreeSet::from(["b".to_owned(), "a".to_owned()])),
        );
        assert_ne!(
            MarkerFilter::ByZoom { min: 1, max: 2 },
            MarkerFilter::ByZoom { min: 1, max: 3 },
        );
        let filter = MarkerFilter::Not(Box::new(MarkerFilter::All));
        assert_eq!(filter.clone(), filter);
    }

    #[test]
    fn marker_filter_validate_rejects_bad_zoom_range() {
        assert!(MarkerFilter::All.validate().is_ok());
        assert!(MarkerFilter::ByZoom { min: 5, max: 10 }.validate().is_ok());
        assert!(matches!(
            MarkerFilter::ByZoom { min: 18, max: 10 }.validate(),
            Err(RenderError::InvalidMarkerZoomRange { .. })
        ));
        // Nested invalid range is caught.
        assert!(matches!(
            MarkerFilter::And(vec![MarkerFilter::ByZoom { min: 18, max: 10 }]).validate(),
            Err(RenderError::InvalidMarkerZoomRange { .. })
        ));
    }

    #[test]
    fn cluster_options_happy_path_and_rejects() {
        assert!(ClusterOptions::default().validate().is_ok());

        assert!(matches!(
            ClusterOptions {
                radius: ClusterRadius::Pixels(0.0),
                ..ClusterOptions::default()
            }
            .validate(),
            Err(RenderError::InvalidClusterRadius { .. })
        ));
        // AC-6: an invalid Meters radius takes the same radius-validation path.
        assert!(matches!(
            ClusterOptions {
                radius: ClusterRadius::Meters(-1.0),
                ..ClusterOptions::default()
            }
            .validate(),
            Err(RenderError::InvalidClusterRadius { .. })
        ));
        assert!(matches!(
            ClusterOptions {
                min_points: 1,
                ..ClusterOptions::default()
            }
            .validate(),
            Err(RenderError::InvalidClusterMinPoints { .. })
        ));
        assert!(matches!(
            ClusterOptions {
                max_zoom: 99,
                ..ClusterOptions::default()
            }
            .validate(),
            Err(RenderError::InvalidZoom { .. })
        ));
    }

    #[test]
    fn cluster_radius_default_is_pixels_60() {
        // AC-4: Pixels is the default and equals today's default radius (60), so
        // existing configs are behavior-preserving.
        assert_eq!(ClusterRadius::default(), ClusterRadius::Pixels(60.0));
        assert_eq!(ClusterOptions::default().radius, ClusterRadius::Pixels(60.0));
    }

    #[test]
    fn cluster_radius_validate_rejects_non_finite_and_non_positive() {
        // AC-6: both variants validated finite & strictly positive.
        assert!(ClusterRadius::Pixels(60.0).validate().is_ok());
        assert!(ClusterRadius::Meters(250.0).validate().is_ok());

        for bad in [0.0, -5.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                ClusterRadius::Pixels(bad).validate(),
                Err(RenderError::InvalidClusterRadius { .. })
            ));
            assert!(matches!(
                ClusterRadius::Meters(bad).validate(),
                Err(RenderError::InvalidClusterRadius { .. })
            ));
        }
    }

    #[test]
    fn default_cluster_style_is_larger_than_regular_marker() {
        // AC-1: the default backing cluster size is unambiguously larger than a
        // regular marker (DefaultPointStyle::size_px = 16), and default tiers exist.
        let style = ClusterStyle::default();
        assert!(
            style.point.size_px > DefaultPointStyle::default().size_px,
            "default cluster base ({}) must exceed the regular marker size ({})",
            style.point.size_px,
            DefaultPointStyle::default().size_px,
        );
        assert!(
            !style.size_buckets.is_empty(),
            "default cluster style ships count-driven size tiers"
        );
        // Every tier is strictly larger than a regular marker and the thresholds
        // are strictly ascending with non-decreasing sizes (denser ⇒ larger).
        let mut prev_count = 0usize;
        let mut prev_size = 0.0_f32;
        for bucket in &style.size_buckets {
            assert!(bucket.min_count >= 2, "tiers apply to real clusters (≥2)");
            assert!(
                bucket.size_px > DefaultPointStyle::default().size_px,
                "tier {} px must exceed the regular marker size",
                bucket.size_px
            );
            assert!(bucket.min_count > prev_count, "ascending count thresholds");
            assert!(bucket.size_px >= prev_size, "non-decreasing tier sizes");
            prev_count = bucket.min_count;
            prev_size = bucket.size_px;
        }
        assert!(style.validate().is_ok());
    }

    #[test]
    fn cluster_algorithm_default_is_radial() {
        assert_eq!(ClusterAlgorithm::default(), ClusterAlgorithm::Radial);
    }

    #[test]
    fn cluster_options_default_algorithm_is_radial() {
        assert_eq!(
            ClusterOptions::default().algorithm,
            ClusterAlgorithm::Radial
        );
    }

    #[test]
    fn cluster_style_happy_path_and_rejects_bucket() {
        assert!(ClusterStyle::default().validate().is_ok());

        let bad = ClusterStyle {
            size_buckets: vec![ClusterSizeBucket {
                min_count: 10,
                size_px: -2.0,
            }],
            ..ClusterStyle::default()
        };
        assert!(matches!(
            bad.validate(),
            Err(RenderError::InvalidMarkerSize { .. })
        ));
    }

    #[test]
    fn marker_animation_validate_and_duration() {
        let anim = MarkerAnimation::Fade {
            duration_ms: 250,
            easing: Easing::EaseInOut,
        };
        assert_eq!(anim.duration_ms(), 250);
        assert!(anim.validate().is_ok());

        assert!(matches!(
            MarkerAnimation::Move {
                duration_ms: 0,
                easing: Easing::Linear,
            }
            .validate(),
            Err(RenderError::InvalidAnimationDuration { .. })
        ));
        assert_eq!(Easing::default(), Easing::Linear);
    }

    #[test]
    fn marker_style_validates_icon() {
        assert!(MarkerStyle::default().validate().is_ok());
        let style = MarkerStyle {
            icon: MarkerIcon::Default(DefaultPointStyle {
                size_px: f32::NEG_INFINITY,
                ..DefaultPointStyle::default()
            }),
        };
        assert!(matches!(
            style.validate(),
            Err(RenderError::InvalidMarkerSize { .. })
        ));
    }
}
