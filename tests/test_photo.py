"""Photo mode: the free camera, its picking, its controls and the way back to the normal views."""
import math
import os
import random

import pygame
import pytest

from tactical_game.ui import projection as P
from tactical_game.ui.app import App
from tactical_game.ui.camera import Camera, PITCH_ISO, YAW_ISO


@pytest.fixture()
def app():
    a = App(human="TSB", ai="TCM")
    yield a
    pygame.quit()


def run(app, seconds, start=1.0):
    n = int(seconds * 60) + 2
    for i in range(n):
        app.draw_frame(start + i / 60)
    return start + n / 60


def key(app, k):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode=""))


def test_free_camera_picking_round_trips_at_any_angle():
    rnd = random.Random(7)
    for _ in range(60):
        cam = Camera(rnd.uniform(0, math.tau), rnd.uniform(math.radians(12), math.radians(89)), rnd.uniform(0.5, 3.6),
                     (rnd.uniform(-4, 4), rnd.uniform(-4, 4)))
        r, c = rnd.uniform(0, 7), rnd.uniform(0, 7)
        x, y = cam.ground(r, c)
        rc = cam.inverse(x, y)
        assert rc is not None and rc[0] == pytest.approx(r, abs=1e-5) and rc[1] == pytest.approx(c, abs=1e-5)


def test_the_default_camera_is_the_diamond_view():
    cam = Camera()
    assert cam.yaw == pytest.approx(YAW_ISO) and cam.pitch == pytest.approx(PITCH_ISO) and cam.zoom == 1.0


def test_panning_moves_the_look_at_point_to_the_screen_middle():
    from tactical_game.ui import constants as K
    cam = Camera(math.radians(30), math.radians(50), 1.0, (2.0, -1.0))
    x, y = cam.ground(3.5 - (-1.0), 3.5 + 2.0)               # the point (x=2, y=-1) is the centre of the picture
    assert x == pytest.approx(K.CAM_CX, abs=1e-6) and y == pytest.approx(K.CAM_CY, abs=1e-6)


def test_photo_mode_opens_runs_and_leaves_back_to_the_diamond_view(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    assert sc.photo.active
    sc.photo.orbit(dyaw=1.0, dpitch=-0.1)
    t = run(app, 1.5, t)
    assert not P.CAM.is_front and P.CAM.yaw != pytest.approx(YAW_ISO)
    key(app, pygame.K_c)                                      # leave: glides back, then the normal camera takes over
    t = run(app, 2.5, t)
    assert not sc.photo.active
    assert P.CAM.yaw == pytest.approx(YAW_ISO, abs=1e-2) and P.CAM.pitch == pytest.approx(PITCH_ISO, abs=1e-2)


def test_clicks_still_pick_the_right_tile_in_photo_mode(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    sc.photo.tgt = [math.radians(200), math.radians(50), 1.4, 0.5, -0.5]
    t = run(app, 3.0, t)
    for cell in ((0, 0), (3, 4), (7, 7), (6, 1)):
        x, y = P.grid_to_screen(*cell)
        if 0 <= x < 640 and 0 <= y < 360:
            assert P.screen_to_grid(x, y) == cell


def test_v_glides_the_free_camera_between_diamond_and_front(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    key(app, pygame.K_v)
    t = run(app, 2.5, t)
    assert sc.photo.at_front and P.CAM.is_front
    key(app, pygame.K_v)
    t = run(app, 2.5, t)
    assert not sc.photo.at_front and not P.CAM.is_front


def test_leaving_photo_mode_keeps_the_front_view_if_that_is_nearest(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    key(app, pygame.K_v)
    t = run(app, 2.5, t)
    key(app, pygame.K_c)
    t = run(app, 1.0, t)
    assert not sc.photo.active and sc.front_view and P.CAM.is_front


def test_hide_hud_reset_and_limits(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    key(app, pygame.K_h)
    assert sc.photo.hud_hidden
    t = run(app, 0.2, t)                                      # draws without the HUD
    key(app, pygame.K_h)
    assert not sc.photo.hud_hidden
    sc.photo.orbit(dpitch=50.0)
    sc.photo.zoom(1e6)
    assert sc.photo.tgt[1] <= math.radians(89.0) + 1e-9 and sc.photo.tgt[2] <= 3.6 + 1e-9
    sc.photo.orbit(dpitch=-50.0)
    sc.photo.zoom(1e-6)
    assert sc.photo.tgt[1] >= math.radians(12.0) - 1e-9 and sc.photo.tgt[2] >= 0.5 - 1e-9
    key(app, pygame.K_0)
    t = run(app, 3.0, t)
    assert not P.CAM.is_front and P.CAM.zoom == pytest.approx(1.0, abs=1e-2)


def test_right_click_without_a_drag_still_clears_the_selection_and_a_drag_orbits(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    sc.select(sc.human_units()[0].id)
    assert sc.view.selected
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(300, 200)))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=(300, 200)))
    assert sc.view.selected is None
    yaw0 = sc.photo.tgt[0]
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(300, 200)))
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(340, 200), rel=(40, 0), buttons=(0, 0, 1)))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=(340, 200)))
    assert sc.photo.tgt[0] != yaw0
    zoom0 = sc.photo.tgt[2]
    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=2))
    assert sc.photo.tgt[2] > zoom0


def test_drawing_every_kind_of_thing_from_all_sides(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    for yaw in range(0, 360, 45):
        for pitch in (15, 45, 80):
            sc.photo.cur = sc.photo.tgt = [math.radians(yaw), math.radians(pitch), 1.0, 0.0, 0.0]
            t = run(app, 0.1, t)
    sc.photo.cur = sc.photo.tgt = [0.3, 1.0, 3.2, 6.0, 6.0]       # the board mostly off screen
    t = run(app, 0.1, t)


def test_f12_saves_a_screenshot(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run(app, 0.2)
    key(app, pygame.K_F12)
    run(app, 0.1, 2.0)
    files = os.listdir(tmp_path / "screenshots")
    assert len(files) == 1 and files[0].endswith(".png")
