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
mod tests;
