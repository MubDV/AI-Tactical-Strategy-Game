import itertools

from tactical_game.ui.constants import BOARD_N
from tactical_game.ui.projection import CAM, depth_key, grid_to_screen, screen_to_grid, tile_polygon


def test_round_trip_all_cells():
    for r, c in itertools.product(range(BOARD_N), repeat=2):
        x, y = grid_to_screen(r, c)
        assert screen_to_grid(x, y) == (r, c)


def test_points_just_inside_each_corner_pick_the_same_tile():
    for r, c in itertools.product(range(BOARD_N), repeat=2):
        poly = tile_polygon(r, c)
        cx, cy = grid_to_screen(r, c)
        for px, py in poly:
            x, y = cx + (px - cx) * 0.9, cy + (py - cy) * 0.9
            assert screen_to_grid(x, y) == (r, c), (r, c)


def test_points_outside_the_board_return_none():
    assert screen_to_grid(0, 0) is None
    assert screen_to_grid(1000, 1000) is None
    x, y = grid_to_screen(0, 0)
    assert screen_to_grid(x, y - 40) is None
    x, y = grid_to_screen(7, 7)
    assert screen_to_grid(x, y + 40) is None


def test_polygon_has_four_corners_around_the_centre():
    pts = tile_polygon(3, 4)
    cx, cy = grid_to_screen(3, 4)
    assert len(pts) == 4
    assert min(p[0] for p in pts) < cx < max(p[0] for p in pts)
    assert min(p[1] for p in pts) < cy < max(p[1] for p in pts)


def test_painter_order_draws_far_tiles_first():
    assert depth_key(0, 0) < depth_key(1, 1) < depth_key(7, 7)


def test_directions_on_screen():
    cx, cy = grid_to_screen(4, 4)
    nx, ny = grid_to_screen(3, 4)    # North
    ex, ey = grid_to_screen(4, 5)    # East
    sx, sy = grid_to_screen(5, 4)    # South
    wx, wy = grid_to_screen(4, 3)    # West
    assert nx > cx and ny < cy       # up-right
    assert ex > cx and ey > cy       # down-right
    assert sx < cx and sy > cy       # down-left
    assert wx < cx and wy < cy       # up-left
