use osm_core::{
    GeoPoint, MAX_ZOOM, MIN_ZOOM, MapProjection, TILE_SIZE_PX, TileId, tile_count_per_axis,
};

use crate::RenderError;

const CAMERA_ZOOM_OVERSHOOT: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapCamera {
    pub center_lat: f64,
    pub center_lon: f64,
    pub zoom: f64,
    pub bearing: f64,
    pub pitch: f64,
}

impl MapCamera {
    pub fn new(center_lat: f64, center_lon: f64, zoom: f64) -> Result<Self, RenderError> {
        Self {
            center_lat,
            center_lon,
            zoom,
            bearing: 0.0,
            pitch: 0.0,
        }
        .validate()
    }

    pub fn validate(self) -> Result<Self, RenderError> {
        let min_zoom = MIN_ZOOM as f64 - CAMERA_ZOOM_OVERSHOOT;
        let max_zoom = MAX_ZOOM as f64 + CAMERA_ZOOM_OVERSHOOT;
        if !self.zoom.is_finite() || self.zoom < min_zoom || self.zoom > max_zoom {
            return Err(RenderError::InvalidCameraZoom {
                zoom: self.zoom,
                max: MAX_ZOOM,
            });
        }
        if !self.bearing.is_finite() {
            return Err(RenderError::InvalidCameraAngle {
                name: "bearing",
                value: self.bearing,
            });
        }
        if !self.pitch.is_finite() || !(0.0..=85.0).contains(&self.pitch) {
            return Err(RenderError::InvalidCameraAngle {
                name: "pitch",
                value: self.pitch,
            });
        }

        GeoPoint::new(self.center_lat, self.center_lon)?;
        Ok(self)
    }

    pub fn lower_tile_zoom(self) -> u32 {
        self.zoom.floor().clamp(MIN_ZOOM as f64, MAX_ZOOM as f64) as u32
    }

    pub fn tile_zoom(self) -> u32 {
        self.lower_tile_zoom()
    }

    /// Bearing normalized into `[0, 360)` degrees.
    fn normalized_bearing(self) -> f64 {
        self.bearing.rem_euclid(360.0)
    }

    /// Rotation applied to tile geometry, in radians, normalized to `[0, 2π)`.
    pub fn bearing_radians(self) -> f64 {
        self.normalized_bearing().to_radians()
    }

    /// Returns a new camera at `new_zoom` (after `validate`) whose center is
    /// shifted so the geographic point currently under `screen_point` stays under
    /// `screen_point` — the cursor-anchored zoom "pin" invariant. Bearing and
    /// pitch are preserved.
    ///
    /// The pin is solved in closed form: at the target zoom, the new center's
    /// world pixel is `world(pinned) − Rinv(screen − focal) / scale`, where
    /// `pinned` is the geo point under the cursor before zooming, `Rinv` is the
    /// inverse of the forward rotation (V) applied by [`project_geo_to_screen`],
    /// and `scale` is the target zoom's continuous scale. Projecting `pinned`
    /// through the returned camera therefore lands back on `screen_point`.
    pub fn zoomed_about(
        self,
        viewport: RenderViewport,
        screen_point: (f64, f64),
        new_zoom: f64,
    ) -> Result<MapCamera, RenderError> {
        // Geo point under the cursor before the zoom change (validates inputs).
        let pinned = screen_to_geo(self, viewport, screen_point)?;
        // Target camera at the requested zoom, same bearing/pitch/center for now.
        let target = MapCamera {
            zoom: new_zoom,
            ..self
        }
        .validate()?;

        let z = target.lower_tile_zoom();
        let scale = 2_f64.powf(target.zoom - z as f64);
        let (pinned_x, pinned_y) = MapProjection::WebMercator.project_to_world_pixels(pinned, z)?;
        let (focal_x, focal_y) = viewport.focal_px();

        // Cursor offset from the focal pivot, unrotated back into world px — the
        // same inverse rotation (V) as `screen_to_geo`, then divided by scale.
        let rx = screen_point.0 - focal_x;
        let ry = screen_point.1 - focal_y;
        let angle = target.bearing_radians();
        let (dx, dy) = if angle == 0.0 {
            (rx, ry)
        } else {
            let (sin, cos) = angle.sin_cos();
            (rx * cos - ry * sin, rx * sin + ry * cos)
        };
        let center_world_x = pinned_x - dx / scale;
        let center_world_y = pinned_y - dy / scale;

        let center =
            MapProjection::WebMercator.unproject_from_world_pixels(center_world_x, center_world_y, z)?;

        MapCamera {
            center_lat: center.lat,
            center_lon: center.lon,
            zoom: target.zoom,
            ..self
        }
        .validate()
    }

    /// Interpolate between two cameras at progress `t` (clamped to `[0, 1]`), for a
    /// fly-to tween. `center_lat`, `center_lon`, `zoom`, and `pitch` are lerped
    /// linearly; `bearing` follows the SHORTEST angular path — the delta is
    /// normalized into `[-180, 180]` before lerping, then re-wrapped with
    /// `rem_euclid(360)` — so e.g. 350°→10° sweeps forward through 0°, not backward
    /// through 180°. The result is validated.
    ///
    /// The center is lerped in **lat/lon space** (not along a great circle). That is
    /// deliberate: for a short fly-to it is visually fine and keeps the primitive pure
    /// and cheap. Endpoints of two valid cameras always yield a valid interpolant, so
    /// the fallback to `to` on a validation failure is only a defensive guard.
    pub fn lerp(from: MapCamera, to: MapCamera, t: f64) -> MapCamera {
        let t = t.clamp(0.0, 1.0);
        let lin = |a: f64, b: f64| a + (b - a) * t;
        // Shortest-path bearing: normalize the delta to (-180, 180] before lerping.
        let mut delta = (to.bearing - from.bearing).rem_euclid(360.0);
        if delta > 180.0 {
            delta -= 360.0;
        }
        let bearing = (from.bearing + delta * t).rem_euclid(360.0);
        MapCamera {
            center_lat: lin(from.center_lat, to.center_lat),
            center_lon: lin(from.center_lon, to.center_lon),
            zoom: lin(from.zoom, to.zoom),
            bearing,
            pitch: lin(from.pitch, to.pitch),
        }
        .validate()
        .unwrap_or(to)
    }
}

/// A time-parameterised camera motion, sampled by an external driver at already-eased
/// progress `t ∈ [0, 1]`. Pure: holds only endpoints/anchor, no clock — the driver
/// owns timing and easing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CameraAnimation {
    /// Linear fly between two cameras (see [`MapCamera::lerp`]).
    FlyTo { from: MapCamera, to: MapCamera },
    /// Cursor-anchored zoom: keep the geo point under `anchor_px` pinned while the
    /// zoom sweeps `from.zoom → to_zoom`. Sampled ALWAYS from the fixed `from` camera
    /// with the interpolated zoom (never a lerped center), so the pin holds at every
    /// `t` via [`MapCamera::zoomed_about`].
    ZoomAbout {
        from: MapCamera,
        anchor_px: (f64, f64),
        to_zoom: f64,
    },
}

impl CameraAnimation {
    /// Sample the camera at already-eased progress `t` (clamped to `[0, 1]`).
    /// `viewport` is needed only by [`CameraAnimation::ZoomAbout`] (the pin math);
    /// [`CameraAnimation::FlyTo`] ignores it.
    pub fn sample(&self, viewport: RenderViewport, t: f64) -> Result<MapCamera, RenderError> {
        let t = t.clamp(0.0, 1.0);
        match *self {
            CameraAnimation::FlyTo { from, to } => Ok(MapCamera::lerp(from, to, t)),
            CameraAnimation::ZoomAbout {
                from,
                anchor_px,
                to_zoom,
            } => {
                // CRITICAL: sample from the FIXED `from` camera with the interpolated
                // zoom — `zoomed_about` re-solves the center so `anchor_px` stays
                // pinned. Lerping the center independently would drift the pin.
                let zoom = from.zoom + (to_zoom - from.zoom) * t;
                from.zoomed_about(viewport, anchor_px, zoom)
            }
        }
    }
}

impl Default for MapCamera {
    fn default() -> Self {
        Self {
            center_lat: 0.0,
            center_lon: 0.0,
            zoom: 0.0,
            bearing: 0.0,
            pitch: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderViewport {
    pub width_px: u32,
    pub height_px: u32,
    pub density: f64,
    /// Content insets (physical px) carving the *visible* region out of the full
    /// surface — e.g. an opaque HUD panel overlapping the surface. Rendering still
    /// covers the whole surface, but the camera centers and rotates about the
    /// visible region (see `focal_px`). Default 0 on every side, so a viewport
    /// built with `new` is byte-for-byte the historical full-surface viewport.
    pub pad_left: f64,
    pub pad_top: f64,
    pub pad_right: f64,
    pub pad_bottom: f64,
}

impl RenderViewport {
    pub fn new(width_px: u32, height_px: u32, density: f64) -> Result<Self, RenderError> {
        Self {
            width_px,
            height_px,
            density,
            pad_left: 0.0,
            pad_top: 0.0,
            pad_right: 0.0,
            pad_bottom: 0.0,
        }
        .validate()
    }

    /// Returns a copy with the given content insets (physical px). Insets must be
    /// finite, non-negative, and leave a non-degenerate visible region
    /// (`left + right < width`, `top + bottom < height`).
    pub fn with_content_insets(
        self,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
    ) -> Result<Self, RenderError> {
        Self {
            pad_left: left,
            pad_top: top,
            pad_right: right,
            pad_bottom: bottom,
            ..self
        }
        .validate()
    }

    /// Center of the visible region (the surface minus content insets), in
    /// physical px. At zero insets this is exactly the surface center
    /// `(width/2, height/2)`, preserving the historical anchor.
    pub fn focal_px(self) -> (f64, f64) {
        let focal_x = (self.pad_left + (self.width_px as f64 - self.pad_right)) / 2.0;
        let focal_y = (self.pad_top + (self.height_px as f64 - self.pad_bottom)) / 2.0;
        (focal_x, focal_y)
    }

    pub fn validate(self) -> Result<Self, RenderError> {
        if self.width_px == 0
            || self.height_px == 0
            || !self.density.is_finite()
            || self.density <= 0.0
        {
            return Err(RenderError::InvalidRenderViewport {
                width_px: self.width_px,
                height_px: self.height_px,
                density: self.density,
            });
        }

        let insets = [self.pad_left, self.pad_top, self.pad_right, self.pad_bottom];
        let insets_valid = insets
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
            && self.pad_left + self.pad_right < self.width_px as f64
            && self.pad_top + self.pad_bottom < self.height_px as f64;
        if !insets_valid {
            return Err(RenderError::InvalidContentInsets {
                left: self.pad_left,
                top: self.pad_top,
                right: self.pad_right,
                bottom: self.pad_bottom,
                width_px: self.width_px,
                height_px: self.height_px,
            });
        }

        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleTile {
    pub id: TileId,
    pub screen_x_px: f32,
    pub screen_y_px: f32,
    pub size_px: f32,
}

/// World-space coverage math: rotates `(x, y)` about the origin by `angle_rad`
/// (counter-clockwise in a y-up frame). This is NOT the marker/anchor transform
/// — that is `ViewRotation` in osm-tile-engine (aspect-corrected, about the
/// screen center). Kept as the sign-convention reference mirrored by the
/// inlined rotation in `visible_tiles`, and pinned by the `rotate_*` tests.
#[cfg(test)]
fn rotate(x: f64, y: f64, angle_rad: f64) -> (f64, f64) {
    let (sin, cos) = angle_rad.sin_cos();
    (x * cos - y * sin, x * sin + y * cos)
}

pub fn visible_tiles(
    camera: MapCamera,
    viewport: RenderViewport,
) -> Result<Vec<VisibleTile>, RenderError> {
    let camera = camera.validate()?;
    let viewport = viewport.validate()?;
    let zoom = camera.lower_tile_zoom();
    let scale = 2_f64.powf(camera.zoom - zoom as f64);
    let center = GeoPoint::new(camera.center_lat, camera.center_lon)?;
    let (center_x, center_y) = MapProjection::WebMercator.project_to_world_pixels(center, zoom)?;
    let (focal_x, focal_y) = viewport.focal_px();
    let width_px = viewport.width_px as f64;
    let height_px = viewport.height_px as f64;

    // Coverage must span the WHOLE surface (0..width, 0..height), measured as
    // offsets from the (possibly off-center) focal point in world px. The four
    // surface corners are (0,0),(width,0),(width,height),(0,height); each maps to
    // `((corner - focal) / scale)`. At zero insets these are exactly the ±half
    // extents of before.
    let corner_offsets = [
        ((0.0 - focal_x) / scale, (0.0 - focal_y) / scale),
        ((width_px - focal_x) / scale, (0.0 - focal_y) / scale),
        ((width_px - focal_x) / scale, (height_px - focal_y) / scale),
        ((0.0 - focal_x) / scale, (height_px - focal_y) / scale),
    ];

    // Expand the world bbox to the rotated surface footprint: rotate each corner
    // offset by `bearing` (same sign convention as before — do not re-negate) and
    // take min/max. At bearing 0 the fast path skips the trig and takes the
    // axis-aligned min/max of the corner offsets directly. At zero insets +
    // bearing 0 this reduces exactly to the historical ±half-extent bbox.
    let angle = camera.bearing_radians();
    let (min_dx, max_dx, min_dy, max_dy) = if angle == 0.0 {
        // Fast path: no trig, axis-aligned bbox of the corner offsets.
        let mut min_dx = f64::INFINITY;
        let mut max_dx = f64::NEG_INFINITY;
        let mut min_dy = f64::INFINITY;
        let mut max_dy = f64::NEG_INFINITY;
        for (dx, dy) in corner_offsets {
            min_dx = min_dx.min(dx);
            max_dx = max_dx.max(dx);
            min_dy = min_dy.min(dy);
            max_dy = max_dy.max(dy);
        }
        (min_dx, max_dx, min_dy, max_dy)
    } else {
        let (sin, cos) = angle.sin_cos();
        let mut min_dx = f64::INFINITY;
        let mut max_dx = f64::NEG_INFINITY;
        let mut min_dy = f64::INFINITY;
        let mut max_dy = f64::NEG_INFINITY;
        for (corner_x, corner_y) in corner_offsets {
            // Inverse (coverage) rotation direction — this maps screen->world for
            // the covered bbox, so it is the OPPOSITE sign of the forward
            // world->screen rotation in `project_geo_to_screen`. Do not align them.
            let rotated_x = corner_x * cos - corner_y * sin;
            let rotated_y = corner_x * sin + corner_y * cos;
            min_dx = min_dx.min(rotated_x);
            max_dx = max_dx.max(rotated_x);
            min_dy = min_dy.min(rotated_y);
            max_dy = max_dy.max(rotated_y);
        }
        (min_dx, max_dx, min_dy, max_dy)
    };

    let min_tile_x = ((center_x + min_dx) / TILE_SIZE_PX).floor() as i64;
    let max_tile_x = ((center_x + max_dx) / TILE_SIZE_PX).floor() as i64;
    let min_tile_y = ((center_y + min_dy) / TILE_SIZE_PX).floor() as i64;
    let max_tile_y = ((center_y + max_dy) / TILE_SIZE_PX).floor() as i64;
    let limit = i64::from(tile_count_per_axis(zoom)?);
    let mut tiles = Vec::new();
    let tile_size_screen_px = (TILE_SIZE_PX * scale) as f32;

    for y in min_tile_y..=max_tile_y {
        if y < 0 || y >= limit {
            continue;
        }

        for x in min_tile_x..=max_tile_x {
            let wrapped_x = x.rem_euclid(limit);
            let id = TileId::new(zoom, wrapped_x as u32, y as u32)?;
            let tile_world_left_px = x as f64 * TILE_SIZE_PX;
            let tile_world_top_px = y as f64 * TILE_SIZE_PX;
            let screen_x_px = ((tile_world_left_px - center_x) * scale + focal_x) as f32;
            let screen_y_px = ((tile_world_top_px - center_y) * scale + focal_y) as f32;
            tiles.push(VisibleTile {
                id,
                screen_x_px,
                screen_y_px,
                size_px: tile_size_screen_px,
            });
        }
    }

    tiles.sort_by(|left, right| {
        left.screen_y_px
            .total_cmp(&right.screen_y_px)
            .then_with(|| left.screen_x_px.total_cmp(&right.screen_x_px))
    });
    Ok(tiles)
}

pub fn position_tile(
    camera: MapCamera,
    viewport: RenderViewport,
    tile_id: TileId,
) -> Result<VisibleTile, RenderError> {
    let camera = camera.validate()?;
    let viewport = viewport.validate()?;
    let tile_id = tile_id.validate()?;
    let scale = 2_f64.powf(camera.zoom - tile_id.z as f64);
    let center = GeoPoint::new(camera.center_lat, camera.center_lon)?;
    let (center_x, center_y) =
        MapProjection::WebMercator.project_to_world_pixels(center, tile_id.z)?;
    let limit = i64::from(tile_count_per_axis(tile_id.z)?);
    let center_tile_x = center_x / TILE_SIZE_PX;
    let base_x = tile_id.x as i64;
    let wrapped_x = [base_x - limit, base_x, base_x + limit]
        .into_iter()
        .min_by(|left, right| {
            ((*left as f64) - center_tile_x)
                .abs()
                .total_cmp(&((*right as f64) - center_tile_x).abs())
        })
        .unwrap_or(base_x);
    let tile_world_left_px = wrapped_x as f64 * TILE_SIZE_PX;
    let tile_world_top_px = tile_id.y as f64 * TILE_SIZE_PX;
    let (focal_x, focal_y) = viewport.focal_px();

    Ok(VisibleTile {
        id: tile_id,
        screen_x_px: ((tile_world_left_px - center_x) * scale + focal_x) as f32,
        screen_y_px: ((tile_world_top_px - center_y) * scale + focal_y) as f32,
        size_px: (TILE_SIZE_PX * scale) as f32,
    })
}

/// Projects a geographic point to its screen-pixel position under the **full**
/// camera transform — the single source of truth for marker anchor placement and
/// hit-testing (spec §Technical Approach; AC-3).
///
/// Returns `(x, y)` in physical screen pixels with `x` rightward and `y`
/// downward, consistent with [`VisibleTile::screen_x_px`]/`screen_y_px`. The
/// point goes through: world-pixel projection (`project_to_world_pixels`) →
/// continuous-zoom scale → **rotation about `focal_px` by the camera bearing** →
/// content-inset offset (folded into `focal_px`).
///
/// # Rotation direction (must match the displayed tile content, NOT `visible_tiles`)
///
/// Surprising but load-bearing: this forward transform rotates in the **opposite**
/// direction to `visible_tiles`, and that is correct. Markers must stay glued to
/// tile content under rotation (AC-3), and tile content is displayed via the
/// engine's `ViewRotation`, which in pixel space (y-down) is the rotation (V):
/// `x' = x·cos θ + y·sin θ`, `y' = −x·sin θ + y·cos θ`
/// (see `android_renderer::tile_intersects_viewport` — the shipped bearing
/// feature — and `ViewRotation::new`). This forward world->screen mapping must
/// therefore use (V) as well.
///
/// `visible_tiles` uses the opposite sign because it computes tile **coverage**
/// (screen->world, the INVERSE mapping) and legitimately needs the inverse-
/// direction rotation. Do NOT "align" the two to the same sign — they are
/// deliberately inverse.
///
/// Everything else reuses the exact conventions already in this file:
/// * the reference zoom + scale are `lower_tile_zoom()` and
///   `2^(camera.zoom − lower_tile_zoom)` — identical to `visible_tiles`;
/// * the unrotated screen offset is `(world − center) · scale`, then translated
///   by `focal_px` — identical to the per-tile projection in `visible_tiles`
///   (`screen_x_px = (tile_world_left_px − center_x) · scale + focal_x`) and
///   `position_tile`.
///
/// The `bearing == 0` fast path skips the trig and reduces exactly to the
/// unrotated projection (both sign conventions agree at θ = 0). Rotation is
/// scale-invariant, so applying (V) to the post-scale screen offset (here) is
/// equivalent to rotating the pre-scale world offset by the same pivot.
pub fn project_geo_to_screen(
    camera: MapCamera,
    viewport: RenderViewport,
    point: GeoPoint,
) -> Result<(f64, f64), RenderError> {
    let camera = camera.validate()?;
    let viewport = viewport.validate()?;
    let point = point.validate()?;

    let zoom = camera.lower_tile_zoom();
    let scale = 2_f64.powf(camera.zoom - zoom as f64);
    let center = GeoPoint::new(camera.center_lat, camera.center_lon)?;
    let (center_x, center_y) = MapProjection::WebMercator.project_to_world_pixels(center, zoom)?;
    let (world_x, world_y) = MapProjection::WebMercator.project_to_world_pixels(point, zoom)?;
    let (focal_x, focal_y) = viewport.focal_px();

    // Unrotated screen offset from the focal pivot (same formula as the per-tile
    // projection in `visible_tiles`/`position_tile`).
    let offset_x = (world_x - center_x) * scale;
    let offset_y = (world_y - center_y) * scale;

    // Rotate about the focal pivot by the bearing. This forward world->screen
    // transform must match how tile content is actually displayed on screen, so
    // it uses the engine's pixel-space `ViewRotation` direction (V) — the
    // INVERSE of the coverage rotation in `visible_tiles` (see the doc comment).
    let angle = camera.bearing_radians();
    let (rotated_x, rotated_y) = if angle == 0.0 {
        (offset_x, offset_y)
    } else {
        let (sin, cos) = angle.sin_cos();
        (
            offset_x * cos + offset_y * sin,
            -offset_x * sin + offset_y * cos,
        )
    };

    Ok((focal_x + rotated_x, focal_y + rotated_y))
}

/// Inverse of [`project_geo_to_screen`]: maps a physical screen pixel back to the
/// geographic point rendered under it, using the same camera transform in reverse
/// (unrotate about `focal_px` → undo the continuous-zoom scale → inverse Web
/// Mercator).
///
/// The rotation applied here is the matrix inverse of the forward rotation (V) in
/// [`project_geo_to_screen`]: with `[[cos, sin], [-sin, cos]]` forward, the inverse
/// is its transpose `[[cos, -sin], [sin, cos]]`.
///
/// Caveats inherited from [`MapProjection::unproject_from_world_pixels`]: latitude
/// is clamped to the Web Mercator limit and longitude is wrapped into `[-180, 180)`,
/// so a screen point above/below the projectable range or past the antimeridian is
/// snapped to the nearest valid `GeoPoint` rather than rejected.
pub fn screen_to_geo(
    camera: MapCamera,
    viewport: RenderViewport,
    screen_point: (f64, f64),
) -> Result<GeoPoint, RenderError> {
    let camera = camera.validate()?;
    let viewport = viewport.validate()?;

    let zoom = camera.lower_tile_zoom();
    let scale = 2_f64.powf(camera.zoom - zoom as f64);
    let center = GeoPoint::new(camera.center_lat, camera.center_lon)?;
    let (center_x, center_y) = MapProjection::WebMercator.project_to_world_pixels(center, zoom)?;
    let (focal_x, focal_y) = viewport.focal_px();

    let rx = screen_point.0 - focal_x;
    let ry = screen_point.1 - focal_y;

    // Inverse rotation about the focal pivot — the transpose (matrix inverse) of
    // the forward rotation (V) in `project_geo_to_screen`. The `bearing == 0` fast
    // path skips the trig and reduces to the identity.
    let angle = camera.bearing_radians();
    let (dx, dy) = if angle == 0.0 {
        (rx, ry)
    } else {
        let (sin, cos) = angle.sin_cos();
        (rx * cos - ry * sin, rx * sin + ry * cos)
    };

    let world_x = center_x + dx / scale;
    let world_y = center_y + dy / scale;

    Ok(MapProjection::WebMercator.unproject_from_world_pixels(world_x, world_y, zoom)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_tiles_selects_tiles_around_camera() {
        let camera = MapCamera::new(0.0, 0.0, 1.0).unwrap();
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let tiles = visible_tiles(camera, viewport)
            .unwrap()
            .into_iter()
            .map(|tile| tile.id)
            .collect::<Vec<_>>();

        assert_eq!(tiles.len(), 4);
        assert!(tiles.contains(&TileId::new(1, 0, 0).unwrap()));
        assert!(tiles.contains(&TileId::new(1, 1, 0).unwrap()));
        assert!(tiles.contains(&TileId::new(1, 0, 1).unwrap()));
        assert!(tiles.contains(&TileId::new(1, 1, 1).unwrap()));
    }

    #[test]
    fn visible_tiles_bearing_zero_matches_axis_aligned() {
        // Bearing 0 must reduce exactly to the historical axis-aligned selection.
        let camera = MapCamera::new(0.0, 0.0, 1.0).unwrap();
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let ids = visible_tiles(camera, viewport)
            .unwrap()
            .into_iter()
            .map(|tile| tile.id)
            .collect::<std::collections::HashSet<_>>();

        let expected = [
            TileId::new(1, 0, 0).unwrap(),
            TileId::new(1, 1, 0).unwrap(),
            TileId::new(1, 0, 1).unwrap(),
            TileId::new(1, 1, 1).unwrap(),
        ]
        .into_iter()
        .collect::<std::collections::HashSet<_>>();
        assert_eq!(ids, expected);
    }

    #[test]
    fn visible_tiles_rotated_is_strict_superset_of_north_up() {
        // Camera centered on the tile (4,4) center at z3 (lon 22.5 puts center_x
        // exactly on a tile boundary midpoint). A 45° bearing rotates the square
        // viewport's footprint so its AABB grows on every axis, pulling in the
        // corner tiles — a strict superset of the north-up selection.
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let north_up = MapCamera::new(-21.943_046, 22.5, 3.0).unwrap();
        let rotated = MapCamera {
            bearing: 45.0,
            ..north_up
        };

        let north_ids = visible_tiles(north_up, viewport)
            .unwrap()
            .into_iter()
            .map(|tile| tile.id)
            .collect::<std::collections::HashSet<_>>();
        let rotated_ids = visible_tiles(rotated, viewport)
            .unwrap()
            .into_iter()
            .map(|tile| tile.id)
            .collect::<std::collections::HashSet<_>>();

        assert!(
            north_ids.is_subset(&rotated_ids),
            "north-up tiles must remain selected when rotated"
        );
        assert!(
            rotated_ids.len() > north_ids.len(),
            "rotation must pull in extra corner tiles (north={}, rotated={})",
            north_ids.len(),
            rotated_ids.len()
        );
    }

    #[test]
    fn rotate_pins_sign_convention() {
        // Direction pin: the coverage `rotate` helper is counter-clockwise in a
        // y-up frame, so +90° sends +x to +y and −90° sends +x to −y. This
        // guards against a silent sign flip that the symmetric-AABB coverage
        // tests cannot detect.
        let (x_pos, y_pos) = rotate(1.0, 0.0, std::f64::consts::FRAC_PI_2);
        assert!((x_pos - 0.0).abs() < 1e-9, "x_pos = {x_pos}");
        assert!((y_pos - 1.0).abs() < 1e-9, "y_pos = {y_pos}");

        let (x_neg, y_neg) = rotate(1.0, 0.0, -std::f64::consts::FRAC_PI_2);
        assert!((x_neg - 0.0).abs() < 1e-9, "x_neg = {x_neg}");
        assert!((y_neg - (-1.0)).abs() < 1e-9, "y_neg = {y_neg}");
    }

    #[test]
    fn visible_tiles_wraps_x_at_antimeridian() {
        let camera = MapCamera::new(0.0, 179.9, 2.0).unwrap();
        let viewport = RenderViewport::new(512, 256, 1.0).unwrap();
        let tiles = visible_tiles(camera, viewport).unwrap();

        assert!(tiles.iter().any(|tile| tile.id.x == 0));
        assert!(tiles.iter().any(|tile| tile.id.x == 3));
    }

    #[test]
    fn fractional_zoom_uses_lower_tile_zoom_and_scaled_viewport() {
        let camera = MapCamera::new(0.0, 0.0, 3.5).unwrap();
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let tiles = visible_tiles(camera, viewport).unwrap();

        assert_eq!(camera.lower_tile_zoom(), 3);
        assert!(tiles.iter().all(|tile| tile.id.z == 3));
        assert!(!tiles.is_empty());
    }

    #[test]
    fn transient_zoom_below_min_uses_min_tile_zoom_with_smaller_scale() {
        let camera = MapCamera::new(0.0, 0.0, -0.25).unwrap();
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let tiles = visible_tiles(camera, viewport).unwrap();

        assert_eq!(camera.lower_tile_zoom(), MIN_ZOOM);
        assert!(tiles.iter().all(|tile| tile.id.z == MIN_ZOOM));
        assert!(tiles.iter().all(|tile| tile.size_px < 256.0));
    }

    #[test]
    fn transient_zoom_above_max_uses_max_tile_zoom_with_larger_scale() {
        let camera = MapCamera::new(0.0, 0.0, MAX_ZOOM as f64 + 0.25).unwrap();
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let tiles = visible_tiles(camera, viewport).unwrap();

        assert_eq!(camera.lower_tile_zoom(), MAX_ZOOM);
        assert!(tiles.iter().all(|tile| tile.id.z == MAX_ZOOM));
        assert!(tiles.iter().all(|tile| tile.size_px > 256.0));
    }

    #[test]
    fn position_tile_projects_any_zoom_level() {
        let camera = MapCamera::new(0.0, 0.0, 3.5).unwrap();
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let tile = position_tile(camera, viewport, TileId::new(2, 2, 2).unwrap()).unwrap();

        assert_eq!(tile.id, TileId::new(2, 2, 2).unwrap());
        assert!(tile.size_px > 256.0);
    }

    #[test]
    fn focal_px_defaults_to_surface_center() {
        let viewport = RenderViewport::new(400, 300, 1.0).unwrap();
        assert_eq!(viewport.focal_px(), (200.0, 150.0));
    }

    #[test]
    fn content_inset_shifts_focal_anchor() {
        // Right inset 160 on a 400-wide surface puts the visible-region center at
        // focal x = (0 + (400 - 160)) / 2 = 120 (vs 200 with no inset). The camera
        // center anchors at the focal point, so a projected tile shifts left by
        // exactly 200 - 120 = 80 px relative to the zero-inset viewport.
        let camera = MapCamera::new(0.0, 0.0, 1.0).unwrap();
        let baseline = RenderViewport::new(400, 400, 1.0).unwrap();
        let inset = baseline.with_content_insets(0.0, 0.0, 160.0, 0.0).unwrap();
        assert_eq!(inset.focal_px().0, 120.0);

        let tile = TileId::new(1, 0, 0).unwrap();
        let base_pos = position_tile(camera, baseline, tile).unwrap();
        let inset_pos = position_tile(camera, inset, tile).unwrap();

        assert!(
            (inset_pos.screen_x_px - (base_pos.screen_x_px - 80.0)).abs() < 1e-3,
            "expected inset anchor shifted left by 80 px: base={}, inset={}",
            base_pos.screen_x_px,
            inset_pos.screen_x_px
        );
        // The vertical inset is zero, so the y anchor is unchanged.
        assert!((inset_pos.screen_y_px - base_pos.screen_y_px).abs() < 1e-3);
    }

    #[test]
    fn content_inset_coverage_still_spans_full_surface() {
        // Even with a large right inset, the selected tiles must cover the WHOLE
        // surface (0..width, 0..height) — rendering fills the panel-covered region
        // too, only the anchor/focal shifts.
        let camera = MapCamera::new(0.0, 0.0, 3.0).unwrap();
        let viewport = RenderViewport::new(400, 400, 1.0)
            .unwrap()
            .with_content_insets(0.0, 0.0, 160.0, 0.0)
            .unwrap();
        let tiles = visible_tiles(camera, viewport).unwrap();
        assert!(!tiles.is_empty());

        let min_x = tiles
            .iter()
            .map(|tile| tile.screen_x_px)
            .fold(f32::INFINITY, f32::min);
        let max_x = tiles
            .iter()
            .map(|tile| tile.screen_x_px + tile.size_px)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = tiles
            .iter()
            .map(|tile| tile.screen_y_px)
            .fold(f32::INFINITY, f32::min);
        let max_y = tiles
            .iter()
            .map(|tile| tile.screen_y_px + tile.size_px)
            .fold(f32::NEG_INFINITY, f32::max);

        assert!(
            min_x <= 0.0 && max_x >= 400.0,
            "x coverage {min_x}..{max_x}"
        );
        assert!(
            min_y <= 0.0 && max_y >= 400.0,
            "y coverage {min_y}..{max_y}"
        );
    }

    #[test]
    fn rejects_degenerate_content_insets() {
        let viewport = RenderViewport::new(400, 400, 1.0).unwrap();
        // left + right must stay below the width.
        assert!(matches!(
            viewport.with_content_insets(200.0, 0.0, 200.0, 0.0),
            Err(RenderError::InvalidContentInsets { .. })
        ));
        // Negative insets are rejected.
        assert!(matches!(
            viewport.with_content_insets(0.0, 0.0, -1.0, 0.0),
            Err(RenderError::InvalidContentInsets { .. })
        ));
    }

    #[test]
    fn project_geo_to_screen_bearing_zero_matches_unrotated_projection() {
        // Bearing 0 must reduce exactly to the same `(world − center)·scale + focal`
        // projection the tile path uses (fast path, no trig).
        let camera = MapCamera::new(0.0, 0.0, 2.0).unwrap();
        let viewport = RenderViewport::new(256, 256, 1.0).unwrap();
        let point = GeoPoint::new(0.0, 45.0).unwrap();

        let zoom = camera.lower_tile_zoom();
        let scale = 2_f64.powf(camera.zoom - zoom as f64);
        let (center_x, center_y) = MapProjection::WebMercator
            .project_to_world_pixels(GeoPoint::new(0.0, 0.0).unwrap(), zoom)
            .unwrap();
        let (world_x, world_y) = MapProjection::WebMercator
            .project_to_world_pixels(point, zoom)
            .unwrap();
        let (focal_x, focal_y) = viewport.focal_px();
        let expected = (
            (world_x - center_x) * scale + focal_x,
            (world_y - center_y) * scale + focal_y,
        );

        let got = project_geo_to_screen(camera, viewport, point).unwrap();
        assert!(
            (got.0 - expected.0).abs() < 1e-9,
            "x {} vs {}",
            got.0,
            expected.0
        );
        assert!(
            (got.1 - expected.1).abs() < 1e-9,
            "y {} vs {}",
            got.1,
            expected.1
        );
    }

    #[test]
    fn ac3_bearing_ninety_inset_camera_maps_geo_to_predicted_pixel() {
        // AC-3 (hardcoded sign anchor). bearing 90° (sin=1, cos=0) sends the +x
        // world offset onto −screen-y (UP / north) via the forward rotation (V)
        // `y' = −x·sin + y·cos`; a bug flipping the rotation sign back to the
        // coverage (inverse) direction would land at 298, not 42, so this pins the
        // convention against a mirrored-formula regression. lat 0 keeps the
        // mercator-y at the world center (dy = 0) so the pixel is exact integers.
        //
        // viewport 400×300, insets left 80 / top 40 ⇒ focal = ((80+400)/2,
        // (40+300)/2) = (240, 170). At z2 (scale 1) center (0,0) → world (512,512),
        // point (0, 45) → world (640, 512) ⇒ dx = 128, dy = 0. Rotated by 90° via
        // (V): (rx, ry) = (dx·cos + dy·sin, −dx·sin + dy·cos) = (0, −128) ⇒
        // screen = (240, 170 − 128) = (240, 42).
        let camera = MapCamera {
            bearing: 90.0,
            ..MapCamera::new(0.0, 0.0, 2.0).unwrap()
        };
        let viewport = RenderViewport::new(400, 300, 1.0)
            .unwrap()
            .with_content_insets(80.0, 40.0, 0.0, 0.0)
            .unwrap();
        let point = GeoPoint::new(0.0, 45.0).unwrap();

        let (sx, sy) = project_geo_to_screen(camera, viewport, point).unwrap();
        assert!((sx - 240.0).abs() <= 1.0, "screen x = {sx}, expected 240");
        assert!((sy - 42.0).abs() <= 1.0, "screen y = {sy}, expected 42");
    }

    #[test]
    fn ac3_rotated_inset_camera_maps_geo_to_predicted_pixel() {
        // AC-3 (load-bearing). A known lat/lon maps to the camera-predicted screen
        // pixel within ≤1 px under a NON-ZERO bearing AND non-zero content insets.
        // The expected pixel is derived INDEPENDENTLY — the world-pixel primitive
        // (`project_to_world_pixels`, a distinct, separately-tested function) plus
        // hand-applied scale, rotation-about-focal, and focal/inset offset — never
        // by calling `project_geo_to_screen`. A general 30° bearing keeps both dx
        // and dy non-zero so the rotation genuinely mixes the axes; this is the
        // real check of the transform assembly (the single riskiest coupling).
        let camera = MapCamera {
            bearing: 30.0,
            ..MapCamera::new(0.0, 0.0, 2.0).unwrap()
        };
        let viewport = RenderViewport::new(400, 300, 1.0)
            .unwrap()
            .with_content_insets(80.0, 40.0, 0.0, 0.0)
            .unwrap();
        let point = GeoPoint::new(45.0, 45.0).unwrap();

        // --- independent expected-pixel derivation ---
        let zoom = camera.lower_tile_zoom();
        let scale = 2_f64.powf(camera.zoom - zoom as f64);
        let (center_x, center_y) = MapProjection::WebMercator
            .project_to_world_pixels(GeoPoint::new(0.0, 0.0).unwrap(), zoom)
            .unwrap();
        let (world_x, world_y) = MapProjection::WebMercator
            .project_to_world_pixels(point, zoom)
            .unwrap();
        let dx = (world_x - center_x) * scale;
        let dy = (world_y - center_y) * scale;
        let angle = 30.0_f64.to_radians();
        let (sin, cos) = angle.sin_cos();
        // Forward rotation (V) — same direction as the displayed tile content
        // (engine `ViewRotation`), the inverse of `visible_tiles`' coverage sign.
        let rx = dx * cos + dy * sin;
        let ry = -dx * sin + dy * cos;
        let (focal_x, focal_y) = viewport.focal_px();
        let expected = (focal_x + rx, focal_y + ry);

        let (sx, sy) = project_geo_to_screen(camera, viewport, point).unwrap();
        assert!(
            (sx - expected.0).abs() <= 1.0 && (sy - expected.1).abs() <= 1.0,
            "screen ({sx}, {sy}) vs expected ({}, {})",
            expected.0,
            expected.1
        );
    }

    /// Cameras × viewports × zooms exercised by the inverse-projection tests:
    /// {bearing 0, 30, 90} × {zero insets, left 80 / top 40} × {zoom 3, 3.5}.
    fn inverse_test_matrix() -> Vec<(MapCamera, RenderViewport)> {
        let base_viewport = RenderViewport::new(400, 300, 1.0).unwrap();
        let inset_viewport = base_viewport
            .with_content_insets(80.0, 40.0, 0.0, 0.0)
            .unwrap();
        let mut cases = Vec::new();
        for bearing in [0.0, 30.0, 90.0] {
            for viewport in [base_viewport, inset_viewport] {
                for zoom in [3.0, 3.5] {
                    let camera = MapCamera {
                        bearing,
                        ..MapCamera::new(45.0, 5.0, zoom).unwrap()
                    };
                    cases.push((camera, viewport));
                }
            }
        }
        cases
    }

    #[test]
    fn screen_to_geo_round_trips_geo_through_projection() {
        // A geo point → screen → geo recovers the original within ~1e-6 deg across
        // the full bearing/inset/zoom matrix.
        let point = GeoPoint::new(48.0, 9.0).unwrap();
        for (camera, viewport) in inverse_test_matrix() {
            let screen = project_geo_to_screen(camera, viewport, point).unwrap();
            let recovered = screen_to_geo(camera, viewport, screen).unwrap();
            assert!(
                (recovered.lat - point.lat).abs() < 1e-6
                    && (recovered.lon - point.lon).abs() < 1e-6,
                "recovered ({}, {}) vs ({}, {}) bearing={} zoom={}",
                recovered.lat,
                recovered.lon,
                point.lat,
                point.lon,
                camera.bearing,
                camera.zoom
            );
        }
    }

    #[test]
    fn screen_to_geo_round_trips_screen_point() {
        // A screen point → geo → screen returns within ≤1e-3 px.
        let screen = (250.0, 130.0);
        for (camera, viewport) in inverse_test_matrix() {
            let geo = screen_to_geo(camera, viewport, screen).unwrap();
            let back = project_geo_to_screen(camera, viewport, geo).unwrap();
            assert!(
                (back.0 - screen.0).abs() <= 1e-3 && (back.1 - screen.1).abs() <= 1e-3,
                "screen ({}, {}) vs ({}, {}) bearing={} zoom={}",
                back.0,
                back.1,
                screen.0,
                screen.1,
                camera.bearing,
                camera.zoom
            );
        }
    }

    #[test]
    fn screen_to_geo_focal_pixel_maps_to_camera_center() {
        for (camera, viewport) in inverse_test_matrix() {
            let focal = viewport.focal_px();
            let geo = screen_to_geo(camera, viewport, focal).unwrap();
            assert!(
                (geo.lat - camera.center_lat).abs() < 1e-6
                    && (geo.lon - camera.center_lon).abs() < 1e-6,
                "focal geo ({}, {}) vs center ({}, {})",
                geo.lat,
                geo.lon,
                camera.center_lat,
                camera.center_lon
            );
        }
    }

    #[test]
    fn zoomed_about_pins_geo_under_cursor() {
        // The geo point under the cursor before the zoom must project back to the
        // same screen pixel after the zoom, within ≤1e-2 px — for zoom-in and
        // zoom-out, bearing 0 and 45, with and without insets.
        let base_viewport = RenderViewport::new(400, 300, 1.0).unwrap();
        let inset_viewport = base_viewport
            .with_content_insets(80.0, 40.0, 0.0, 0.0)
            .unwrap();
        let screen_point = (280.0, 110.0);

        for bearing in [0.0, 45.0] {
            for viewport in [base_viewport, inset_viewport] {
                for new_zoom in [5.5, 2.0] {
                    let camera = MapCamera {
                        bearing,
                        ..MapCamera::new(45.0, 5.0, 4.0).unwrap()
                    };
                    let pinned = screen_to_geo(camera, viewport, screen_point).unwrap();
                    let zoomed = camera.zoomed_about(viewport, screen_point, new_zoom).unwrap();

                    assert!(
                        (zoomed.zoom - new_zoom).abs() < 1e-12,
                        "zoom {} vs {}",
                        zoomed.zoom,
                        new_zoom
                    );

                    let back = project_geo_to_screen(zoomed, viewport, pinned).unwrap();
                    assert!(
                        (back.0 - screen_point.0).abs() <= 1e-2
                            && (back.1 - screen_point.1).abs() <= 1e-2,
                        "pin drifted to ({}, {}) from ({}, {}) bearing={bearing} new_zoom={new_zoom}",
                        back.0,
                        back.1,
                        screen_point.0,
                        screen_point.1
                    );
                }
            }
        }
    }

    #[test]
    fn lerp_endpoints_and_midpoint_zoom() {
        let from = MapCamera::new(10.0, 20.0, 4.0).unwrap();
        let to = MapCamera {
            bearing: 90.0,
            ..MapCamera::new(30.0, 60.0, 8.0).unwrap()
        };
        let at0 = MapCamera::lerp(from, to, 0.0);
        let at1 = MapCamera::lerp(from, to, 1.0);
        assert!((at0.center_lat - from.center_lat).abs() < 1e-9);
        assert!((at0.center_lon - from.center_lon).abs() < 1e-9);
        assert!((at0.zoom - from.zoom).abs() < 1e-9);
        assert!((at1.center_lat - to.center_lat).abs() < 1e-9);
        assert!((at1.center_lon - to.center_lon).abs() < 1e-9);
        assert!((at1.zoom - to.zoom).abs() < 1e-9);
        assert!((at1.bearing - to.bearing).abs() < 1e-9);
        // Midpoint zoom is the mean.
        let mid = MapCamera::lerp(from, to, 0.5);
        assert!((mid.zoom - 6.0).abs() < 1e-9, "mid zoom {}", mid.zoom);
    }

    #[test]
    fn lerp_bearing_takes_short_way_forward_through_zero() {
        // 350° → 10° must sweep forward through 0° (short, +20°), not backward
        // through 180°. At t=0.5 that is 0° (≡ 360°), NOT 180°.
        let from = MapCamera {
            bearing: 350.0,
            ..MapCamera::new(0.0, 0.0, 3.0).unwrap()
        };
        let to = MapCamera {
            bearing: 10.0,
            ..MapCamera::new(0.0, 0.0, 3.0).unwrap()
        };
        let mid = MapCamera::lerp(from, to, 0.5);
        // 0° or 360° both acceptable representations of the midpoint.
        let d0 = mid.bearing;
        let d360 = (mid.bearing - 360.0).abs();
        assert!(
            d0.min(d360) < 1e-9,
            "bearing midpoint {} should be ~0/360 (short way), not 180",
            mid.bearing
        );
    }

    #[test]
    fn camera_animation_flyto_samples_endpoints() {
        let viewport = RenderViewport::new(400, 300, 1.0).unwrap();
        let from = MapCamera::new(10.0, 20.0, 4.0).unwrap();
        let to = MapCamera::new(30.0, 60.0, 8.0).unwrap();
        let anim = CameraAnimation::FlyTo { from, to };
        let s0 = anim.sample(viewport, 0.0).unwrap();
        let s1 = anim.sample(viewport, 1.0).unwrap();
        assert!((s0.center_lat - from.center_lat).abs() < 1e-9 && (s0.zoom - from.zoom).abs() < 1e-9);
        assert!((s1.center_lat - to.center_lat).abs() < 1e-9 && (s1.zoom - to.zoom).abs() < 1e-9);
    }

    #[test]
    fn camera_animation_zoomabout_pins_anchor_at_every_t() {
        // The geo point under the anchor before the animation must keep projecting to
        // the anchor pixel at every sampled t (drift-free pin), and t=1 reaches to_zoom.
        let viewport = RenderViewport::new(400, 300, 1.0).unwrap();
        let from = MapCamera {
            bearing: 30.0,
            ..MapCamera::new(45.0, 5.0, 4.0).unwrap()
        };
        let anchor_px = (280.0, 110.0);
        let to_zoom = 7.0;
        let anim = CameraAnimation::ZoomAbout {
            from,
            anchor_px,
            to_zoom,
        };
        let pinned = screen_to_geo(from, viewport, anchor_px).unwrap();

        for &t in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            let cam = anim.sample(viewport, t).unwrap();
            let back = project_geo_to_screen(cam, viewport, pinned).unwrap();
            assert!(
                (back.0 - anchor_px.0).abs() <= 1e-2 && (back.1 - anchor_px.1).abs() <= 1e-2,
                "pin drifted at t={t}: ({}, {}) vs ({}, {})",
                back.0,
                back.1,
                anchor_px.0,
                anchor_px.1
            );
        }
        // t=1 reaches to_zoom; t=0 leaves zoom unchanged (equals `from`).
        assert!((anim.sample(viewport, 1.0).unwrap().zoom - to_zoom).abs() < 1e-9);
        let at0 = anim.sample(viewport, 0.0).unwrap();
        assert!((at0.zoom - from.zoom).abs() < 1e-9);
        assert!(
            (at0.center_lat - from.center_lat).abs() < 1e-6
                && (at0.center_lon - from.center_lon).abs() < 1e-6,
            "t=0 should equal `from`"
        );
    }

    #[test]
    fn rejects_invalid_viewport_and_camera() {
        assert!(matches!(
            RenderViewport::new(0, 256, 1.0),
            Err(RenderError::InvalidRenderViewport { .. })
        ));
        assert!(matches!(
            MapCamera::new(0.0, 0.0, TileId::MAX_ZOOM as f64 + 2.0),
            Err(RenderError::InvalidCameraZoom { .. })
        ));
        assert!(matches!(
            MapCamera::new(0.0, 0.0, MIN_ZOOM as f64 - 2.0),
            Err(RenderError::InvalidCameraZoom { .. })
        ));
    }
}
