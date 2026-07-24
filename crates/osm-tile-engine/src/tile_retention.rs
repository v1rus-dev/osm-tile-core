use std::collections::HashSet;

use osm_core::TileId;
use osm_renderer::VisibleTile;

/// Deduped ancestor chain of the current visible tiles, walked from `z-1` down
/// to `z=0` (halving x/y each step). Kept resident so `resolve_tile_draw` always
/// has a coarse upscaled fallback on zoom-in. O(visible × zoom): a few dozen
/// `TileId`s for a full screen of tiles.
pub(crate) fn ancestors_down_to_root(visible: &[VisibleTile]) -> HashSet<TileId> {
    let mut ancestors = HashSet::new();
    for tile in visible {
        let (mut z, mut x, mut y) = (tile.id.z, tile.id.x, tile.id.y);
        while z > 0 {
            z -= 1;
            x /= 2;
            y /= 2;
            ancestors.insert(TileId { z, x, y });
        }
    }
    ancestors
}

pub(crate) fn should_evict_for_zoom(
    tile_id: TileId,
    current_zoom: u32,
    max_zoom_distance_to_keep: u32,
    protected_tile_ids: &HashSet<TileId>,
) -> bool {
    !protected_tile_ids.contains(&tile_id)
        && tile_id.z.abs_diff(current_zoom) > max_zoom_distance_to_keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(z: u32, x: u32, y: u32) -> TileId {
        TileId::new(z, x, y).unwrap()
    }

    fn visible(z: u32, x: u32, y: u32) -> VisibleTile {
        VisibleTile {
            id: tile(z, x, y),
            screen_x_px: 0.0,
            screen_y_px: 0.0,
            size_px: 256.0,
        }
    }

    #[test]
    fn ancestors_walk_from_z_minus_one_down_to_root_with_halving() {
        // z=16 tile → 16 ancestors (z15..z0), each halving x/y.
        let ancestors = ancestors_down_to_root(&[visible(16, 21845, 21845)]);
        assert_eq!(ancestors.len(), 16);
        assert!(ancestors.contains(&tile(15, 10922, 10922)));
        assert!(ancestors.contains(&tile(0, 0, 0)));
        // z=1 down to z=0: 21845 >> 15 == 0.
        assert!(ancestors.contains(&tile(1, 0, 0)));
        // The visible tile itself is not an ancestor.
        assert!(!ancestors.contains(&tile(16, 21845, 21845)));
    }

    #[test]
    fn ancestors_dedup_when_visible_tiles_share_a_parent() {
        // Two sibling z=16 tiles (same z15 parent) → shared ancestor chain, deduped.
        let ancestors = ancestors_down_to_root(&[visible(16, 0, 0), visible(16, 1, 1)]);
        // Both collapse to (15,0,0) at z15 and share everything below — 16 unique ancestors.
        assert_eq!(ancestors.len(), 16);
        assert!(ancestors.contains(&tile(15, 0, 0)));
    }

    #[test]
    fn root_tile_has_no_ancestors() {
        assert!(ancestors_down_to_root(&[visible(0, 0, 0)]).is_empty());
    }

    #[test]
    fn far_ancestor_in_keep_set_is_not_evicted() {
        // A coarse ancestor kept for fallback must survive a fast zoom-in even
        // though it is far outside max_zoom_distance_to_keep.
        let ancestor = tile(2, 1, 1);
        // z10 (256,256) → z2 ancestor (256>>8, 256>>8) = (1,1).
        let keep = ancestors_down_to_root(&[visible(10, 256, 256)]);
        assert!(keep.contains(&ancestor));
        assert!(!should_evict_for_zoom(ancestor, 10, 2, &keep));
    }

    #[test]
    fn protected_fallback_ancestor_is_not_evicted_on_zoom_jump() {
        let fallback = tile(2, 1, 1);
        let protected = HashSet::from([fallback]);

        assert!(!should_evict_for_zoom(fallback, 8, 2, &protected));
    }

    #[test]
    fn unprotected_far_zoom_tile_is_evicted() {
        assert!(should_evict_for_zoom(tile(2, 1, 1), 8, 2, &HashSet::new()));
    }
}
