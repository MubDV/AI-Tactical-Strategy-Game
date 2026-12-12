"""The finishing touches: colour grade, soft shadows, vignette, bloom, motes, and the renderer's quality switching."""
import time

import numpy as np
import pygame
import pytest

from tactical_game.ui import constants as K
from tactical_game.ui.cpu_render import look as L
from tactical_game.ui import projection as P
from tactical_game.ui.app import App


@pytest.fixture()
def app():
    a = App(human="TSB", ai="TCM")
    yield a
    pygame.quit()


def test_grade_stays_in_range_keeps_order_and_keeps_grey_grey_ish():
    ramp = np.linspace(0, 255, 64)[:, None] * np.ones((1, 3))
    g = L.grade_rgb(ramp)
    assert g.shape == ramp.shape and g.min() >= 0 and g.max() <= 255
    assert (np.diff(g.mean(axis=1)) >= -1e-9).all()                       # brighter in, brighter out
    mid = L.grade_rgb(np.array([128.0, 128.0, 128.0]))
    assert max(mid) - min(mid) < 12                                       # a mid grey is only tinted a little


def test_soft_shadow_darkens_inside_blurs_the_edge_and_leaves_the_rest_alone():
    surf = pygame.Surface((200, 120))
    surf.fill((200, 200, 200))
    L.soft_multiply(surf, [([(60, 40), (140, 40), (140, 80), (60, 80)], L.SHADOW_MUL)], div=6)
    inside, edge, far = surf.get_at((100, 60))[0], surf.get_at((60, 60))[0], surf.get_at((5, 5))[0]
    assert inside < 160 and far == 200                                    # darker inside, untouched far away
    assert inside < edge < far                                            # the edge is a soft ramp, not a step


def test_soft_shadow_fine_mode_also_works_and_empty_is_harmless():
    surf = pygame.Surface((80, 60))
    surf.fill((255, 255, 255))
    L.soft_multiply(surf, [], 4)
    L.soft_multiply(surf, [([(20, 20), (50, 20), (35, 45)], L.SHADOW_MUL)], div=4, fine=True)
    assert surf.get_at((35, 30))[0] < 200


def test_vignette_darkens_the_corners_more_than_the_middle():
    v = L.vignette((320, 180))
    assert v.get_at((160, 90))[0] > v.get_at((2, 2))[0] + 30
    surf = pygame.Surface((320, 180))
    surf.fill((200, 200, 200))
    L.apply_vignette(surf)
    assert surf.get_at((160, 90))[0] > surf.get_at((2, 2))[0]


def test_bloom_spreads_light_from_bright_spots_and_ignores_a_dark_picture():
    dark = pygame.Surface((160, 90))
    dark.fill((40, 40, 40))
    L.bloom(dark)
    assert dark.get_at((80, 45))[:3] == (40, 40, 40)
    lit = pygame.Surface((160, 90))
    lit.fill((40, 40, 40))
    pygame.draw.rect(lit, (255, 255, 255), (70, 35, 20, 20))
    L.bloom(lit)
    assert lit.get_at((95, 45))[0] > 40                                   # light has leaked beside the bright square
    assert lit.get_at((2, 2))[0] == 40                                    # but not to the far corner


def test_motes_draw_something_and_drift_between_frames():
    cam = P.CAM
    a, b = pygame.Surface((640, 360)), pygame.Surface((640, 360))
    m = L.Motes()
    m.draw(a, cam, 1.0, 1.0)
    m.draw(b, cam, 1.0, 4.0)
    assert pygame.mask.from_threshold(a, (0, 0, 0), (1, 1, 1)).count() < 640 * 360
    assert pygame.image.tobytes(a, "RGB") != pygame.image.tobytes(b, "RGB")


def test_quality_is_full_when_still_and_light_while_the_camera_moves(app, monkeypatch):
    r = app.renderer
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    cam = P.CAM
    assert r._quality(cam) is True                                        # first look: nothing has moved
    from tactical_game.ui.camera import Camera
    moved = Camera(cam.yaw + 0.3, cam.pitch, cam.zoom, cam.pan)
    assert r._quality(moved) is False                                     # the camera just moved
    clock[0] += 0.1
    assert r._quality(moved) is False                                     # still settling
    clock[0] += 0.5
    assert r._quality(moved) is True                                      # settled: full quality again


def test_the_world_picture_has_the_output_size_in_both_quality_modes(app):
    app.draw_frame(1.0)
    for hq in (True, False):
        s = app.renderer.render_world(2, hq=hq)
        assert s.get_size() == (K.LOGICAL_W * 2, K.LOGICAL_H * 2)
    full = app.renderer.render_world(3, hq=True)
    assert full.get_size() == (K.LOGICAL_W * 3, K.LOGICAL_H * 3)


def test_supersampling_smooths_polygon_edges(app):
    app.draw_frame(1.0)
    smooth = pygame.surfarray.array3d(app.renderer.render_world(2, hq=True)).astype(int)
    rough = pygame.surfarray.array3d(app.renderer.render_world(2, hq=False)).astype(int)
    # more distinct colours in the supersampled picture: edge pixels are blends, not one of two flat colours
    assert len({tuple(c) for c in smooth.reshape(-1, 3)[::7]}) > len({tuple(c) for c in rough.reshape(-1, 3)[::7]})


def test_the_world_is_drawn_at_about_the_window_size(app):
    for win, expect in (((640, 360), 2.0), ((1280, 720), 2.0), ((1920, 1080), 3.0), ((2560, 1440), 3.0)):
        app.window = pygame.display.set_mode(win)
        app.update_viewport()
        assert app.renderer.out_scale == pytest.approx(expect)
