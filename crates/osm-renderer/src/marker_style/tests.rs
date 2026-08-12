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
