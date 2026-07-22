//! Pure cluster-animation math (Phase C foundation): easing evaluation, zoom-0
//! position interpolation, and the central [`ClusterAnimationConfig`].
//!
//! Everything here is a pure function or a plain value type — no runtime state, no
//! GPU, no `Instant`. The tween runtime that drives cluster break-apart / merge
//! animations consumes these primitives but lives engine-side (`osm-tile-engine`),
//! so the math stays independently unit-testable and shared by the per-tick loop and
//! the interruption path alike (one formula, never two).

use crate::{Easing, RenderError};

/// Evaluate `easing` at normalized progress `t`.
///
/// Contract (checked by tests): `ease(_, 0.0) == 0.0`, `ease(_, 1.0) == 1.0`, and the
/// curve is monotonically non-decreasing on `[0, 1]`. Callers are expected to pass a
/// pre-clamped `t` (`clamp01(elapsed / duration)`); this function itself does not
/// clamp, keeping it a pure algebraic curve.
///
/// - `Linear`    → `t`
/// - `EaseIn`    → `t²` (slow start)
/// - `EaseOut`   → `1 − (1 − t)²` (fast start, slow end)
/// - `EaseInOut` → standard quadratic ease-in-out (symmetric, continuous at `t = 0.5`)
pub fn ease(easing: Easing, t: f32) -> f32 {
    match easing {
        Easing::Linear => t,
        Easing::EaseIn => t * t,
        Easing::EaseOut => {
            let inv = 1.0 - t;
            1.0 - inv * inv
        }
        Easing::EaseInOut => {
            if t < 0.5 {
                2.0 * t * t
            } else {
                // 1 − (−2t + 2)² / 2 — continuous with the first branch at t = 0.5
                // (both give 0.5) and reaching exactly 1.0 at t = 1.0.
                let f = -2.0 * t + 2.0;
                1.0 - 0.5 * f * f
            }
        }
    }
}

/// Componentwise linear interpolation between two zoom-0 world-pixel positions.
///
/// `t = 0.0` returns `from` exactly and `t = 1.0` returns `to` exactly (the
/// `from + (to − from)·t` form, not `from·(1−t) + to·t`, so the endpoints are exact
/// regardless of rounding). Interpolation is done in `f64`; `t` is widened from
/// `f32`.
pub fn lerp_z0(from: (f64, f64), to: (f64, f64), t: f32) -> (f64, f64) {
    let t = t as f64;
    (
        from.0 + (to.0 - from.0) * t,
        from.1 + (to.1 - from.1) * t,
    )
}

/// Central on/off control for cluster break-apart / merge animations — one setting
/// for ALL clusters (not per-marker). Flippable at runtime.
///
/// `Default` is `{ enabled: true, duration_ms: 250, easing: EaseOut }` (the product
/// decision). When `enabled` is `false` the engine falls back to today's instant
/// cluster swap and builds no grouping snapshot (zero added cost on the disabled
/// path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterAnimationConfig {
    /// Master toggle: `false` reproduces the pre-Phase-C instant swap.
    pub enabled: bool,
    /// Transition duration in milliseconds. Must be non-zero when `enabled`.
    pub duration_ms: u32,
    /// Interpolation curve applied to every cluster tween.
    pub easing: Easing,
}

impl Default for ClusterAnimationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            duration_ms: 250,
            easing: Easing::EaseOut,
        }
    }
}

impl ClusterAnimationConfig {
    /// Reject a zero duration while enabled (a zero-length tween has no defined
    /// progress). A disabled config is always valid regardless of `duration_ms`.
    /// Reuses [`RenderError::InvalidAnimationDuration`] (the same error the
    /// per-marker [`crate::MarkerAnimation::validate`] raises).
    pub fn validate(self) -> Result<Self, RenderError> {
        if self.enabled && self.duration_ms == 0 {
            return Err(RenderError::InvalidAnimationDuration {
                duration_ms: self.duration_ms,
            });
        }
        Ok(self)
    }
}

/// Central on/off control for marker FEED position-interpolation — smoothing a
/// marker's motion between external position updates (e.g. a ~1Hz vehicle feed). One
/// global default for ALL markers, overridable per marker via
/// [`MarkerOptions::interpolate`](crate::MarkerOptions::interpolate). Distinct from
/// [`ClusterAnimationConfig`]: the feed is PERPETUAL, not episodic.
///
/// `Default` is `{ enabled: false, duration_ms: 1000 }` — off by default (a position
/// update teleports, today's behavior) with a 1s glide when switched on. `duration_ms`
/// is the time to ease from the previous position to each new update's position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkerInterpolationConfig {
    /// Master toggle: `false` reproduces the instant position teleport.
    pub enabled: bool,
    /// Glide duration in milliseconds. Must be non-zero when `enabled`.
    pub duration_ms: u32,
}

impl Default for MarkerInterpolationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            duration_ms: 1000,
        }
    }
}

impl MarkerInterpolationConfig {
    /// Reject a zero duration while enabled (a zero-length glide has no defined
    /// progress). A disabled config is always valid regardless of `duration_ms`.
    /// Reuses [`RenderError::InvalidAnimationDuration`] — the same error
    /// [`ClusterAnimationConfig::validate`] raises.
    pub fn validate(self) -> Result<Self, RenderError> {
        if self.enabled && self.duration_ms == 0 {
            return Err(RenderError::InvalidAnimationDuration {
                duration_ms: self.duration_ms,
            });
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn easing_endpoints_and_monotonic() {
        for easing in [
            Easing::Linear,
            Easing::EaseIn,
            Easing::EaseOut,
            Easing::EaseInOut,
        ] {
            // Endpoints are exact.
            assert_eq!(ease(easing, 0.0), 0.0, "{easing:?} must map 0→0");
            assert_eq!(ease(easing, 1.0), 1.0, "{easing:?} must map 1→1");

            // Monotonic non-decreasing across a fine sweep of [0, 1].
            let mut prev = ease(easing, 0.0);
            for step in 1..=1000 {
                let t = step as f32 / 1000.0;
                let cur = ease(easing, t);
                assert!(
                    cur >= prev - 1e-6,
                    "{easing:?} not monotonic at t={t}: {cur} < {prev}"
                );
                prev = cur;
            }
        }

        // Spot-check each curve's shape at the midpoint.
        assert!((ease(Easing::Linear, 0.5) - 0.5).abs() < 1e-6);
        assert!((ease(Easing::EaseIn, 0.5) - 0.25).abs() < 1e-6); // 0.5²
        assert!((ease(Easing::EaseOut, 0.5) - 0.75).abs() < 1e-6); // 1 − 0.5²
        assert!((ease(Easing::EaseInOut, 0.5) - 0.5).abs() < 1e-6); // symmetric
    }

    #[test]
    fn lerp_z0_endpoints() {
        let from = (10.0, -4.0);
        let to = (30.0, 6.0);
        assert_eq!(lerp_z0(from, to, 0.0), from);
        assert_eq!(lerp_z0(from, to, 1.0), to);
        // Componentwise midpoint.
        let mid = lerp_z0(from, to, 0.5);
        assert!((mid.0 - 20.0).abs() < 1e-9 && (mid.1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cluster_anim_config_default() {
        let cfg = ClusterAnimationConfig::default();
        assert_eq!(
            cfg,
            ClusterAnimationConfig {
                enabled: true,
                duration_ms: 250,
                easing: Easing::EaseOut,
            }
        );
        assert!(cfg.validate().is_ok());

        // Zero duration is rejected only while enabled.
        let bad = ClusterAnimationConfig {
            duration_ms: 0,
            ..ClusterAnimationConfig::default()
        };
        assert!(matches!(
            bad.validate(),
            Err(RenderError::InvalidAnimationDuration { duration_ms: 0 })
        ));
        let disabled_zero = ClusterAnimationConfig {
            enabled: false,
            duration_ms: 0,
            ..ClusterAnimationConfig::default()
        };
        assert!(disabled_zero.validate().is_ok());
    }

    #[test]
    fn marker_interpolation_config_default_and_validate() {
        let cfg = MarkerInterpolationConfig::default();
        assert_eq!(
            cfg,
            MarkerInterpolationConfig {
                enabled: false,
                duration_ms: 1000,
            }
        );
        assert!(cfg.validate().is_ok());

        // Zero duration is rejected only while enabled.
        let bad = MarkerInterpolationConfig {
            enabled: true,
            duration_ms: 0,
        };
        assert!(matches!(
            bad.validate(),
            Err(RenderError::InvalidAnimationDuration { duration_ms: 0 })
        ));
        let disabled_zero = MarkerInterpolationConfig {
            enabled: false,
            duration_ms: 0,
        };
        assert!(disabled_zero.validate().is_ok());
    }
}
