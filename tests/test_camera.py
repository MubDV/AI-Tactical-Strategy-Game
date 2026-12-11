"""The 3D camera: exact picking at every setting, and zoom/orbit behave like a real camera."""
import itertools
import math
import random

import pytest

from tactical_game.ui import constants as K
from tactical_game.ui.camera import (HALF, NEAR, PITCH_FRONT, PITCH_ISO, YAW_FRONT, YAW_ISO, ZOOM_FRONT, Camera, diamond_camera,
                                     front_camera)

CAMS = {
    "diamond": diamond_camera(),
    "front": front_camera(),
    "low": Camera(math.radians(200), math.radians(15), 1.3, (0.5, -0.5)),
    "high": Camera(math.radians(-70), math.radians(85), 2.0, (-1.0, 1.0)),
}


@pytest.mark.parametrize("name", CAMS)
def test_inverse_round_trips_every_cell(name):
    cam = CAMS[name]
    for r, c in itertools.product(range(K.BOARD_N), repeat=2):
        x, y = cam.ground(r, c)
        row, col = cam.inverse(x, y)
        assert row == pytest.approx(r, abs=1e-6) and col == pytest.approx(c, abs=1e-6)


@pytest.mark.parametrize("name", CAMS)
def test_points_near_a_cell_centre_stay_in_that_cell(name):
    cam = CAMS[name]
    for r, c in itertools.product(range(K.BOARD_N), repeat=2):
        for dr, dc in ((0.3, 0.3), (-0.3, 0.3), (0.3, -0.3), (-0.3, -0.3)):
            x, y = cam.ground(r + dr, c + dc)
            row, col = cam.inverse(x, y)
            assert (round(row), round(col)) == (r, c)


def test_the_diamond_view_looks_like_the_old_diamond():
    cam = diamond_camera()
    cx, cy = cam.ground(4, 4)
    n, e, s, w = cam.ground(3, 4), cam.ground(4, 5), cam.ground(5, 4), cam.ground(4, 3)
    assert n[0] > cx and n[1] < cy          # North: up-right
    assert e[0] > cx and e[1] > cy          # East: down-right
    assert s[0] < cx and s[1] > cy          # South: down-left
    assert w[0] < cx and w[1] < cy          # West: up-left


def test_the_front_view_has_north_at_the_top_and_east_on_the_right():
    cam = front_camera()
    cx, cy = cam.ground(4, 4)
    assert cam.ground(3, 4)[1] < cy and cam.ground(5, 4)[1] > cy
    assert cam.ground(4, 5)[0] > cx and cam.ground(4, 3)[0] < cx


def test_zoom_scales_the_picture_but_not_its_shape():
    a, b = Camera(YAW_ISO, PITCH_ISO, 1.0), Camera(YAW_ISO, PITCH_ISO, 2.0)
    a0, a1 = a.ground(3, 3), a.ground(4, 5)
    b0, b1 = b.ground(3, 3), b.ground(4, 5)
    cx, cy = K.CAM_CX, K.CAM_CY
    for (p, q) in ((a0, b0), (a1, b1)):
        assert (q[0] - cx) == pytest.approx(2 * (p[0] - cx), rel=1e-6)
        assert (q[1] - cy) == pytest.approx(2 * (p[1] - cy), rel=1e-6)


def test_a_model_keeps_its_shape_when_the_camera_pans():
    """The distance and the angles do not change when panning, so a standing model is drawn at the same size."""
    a, b = Camera(YAW_ISO, PITCH_ISO, 1.0), Camera(YAW_ISO, PITCH_ISO, 1.0, (2.0, 2.0))
    ha = a.ground(2, 2)[1] - a.ground(2, 2, 1.0)[1]
    hb = b.ground(2, 2)[1] - b.ground(2, 2, 1.0)[1]
    assert abs(ha - hb) < 2.0


def test_height_is_up_on_screen():
    cam = diamond_camera()
    assert cam.ground(3, 3, 1.0)[1] < cam.ground(3, 3, 0.0)[1]
    assert cam.height_px(3, 3, 1.0) > 10


def test_points_above_the_horizon_have_no_ground_cell():
    cam = Camera(0.0, math.radians(12), 1.0)
    assert cam.inverse(320, -400) is None


def test_project_matches_ground_and_depth_grows_with_distance():
    cam = diamond_camera()
    sx, sy, zf = cam.project([(1 - HALF, HALF - 2, 0.0)])
    gx, gy = cam.ground(2, 1)
    assert sx[0] == pytest.approx(gx) and sy[0] == pytest.approx(gy)
    near = cam.project([(0.0, 0.0, 0.0)])[2][0]
    far = cam.project([(-10.0, 10.0, 0.0)])[2][0]
    assert far > near > NEAR


def test_painter_order_draws_far_tiles_first():
    cam = diamond_camera()
    assert cam.depth(0, 0) < cam.depth(4, 4) < cam.depth(7, 7)


def test_random_cameras_round_trip():
    rnd = random.Random(3)
    for _ in range(40):
        cam = Camera(rnd.uniform(0, math.tau), rnd.uniform(0.3, 1.5), rnd.uniform(0.6, 3.0), (rnd.uniform(-3, 3), rnd.uniform(-3, 3)))
        r, c = rnd.uniform(0, 7), rnd.uniform(0, 7)
        x, y = cam.ground(r, c)
        row, col = cam.inverse(x, y)
        assert row == pytest.approx(r, abs=1e-5) and col == pytest.approx(c, abs=1e-5)
