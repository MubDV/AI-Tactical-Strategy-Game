"""Photo mode: the free camera, its picking, its controls and the way back to the normal views."""
import math
import os
import random

import pygame
import pytest

from tactical_game.ui import projection as P
from tactical_game.ui.app import App
from tactical_game.ui.camera import Camera, _PITCH_ISO, _YAW_ISO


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
    for _ in range(200):
        cam = Camera.free_cam(rnd.uniform(-7, 7), math.radians(rnd.uniform(12, 89)), rnd.uniform(0.55, 3.2),
                              (rnd.uniform(-5, 5), rnd.uniform(-5, 5)))
        row, col = rnd.uniform(-0.5, 7.5), rnd.uniform(-0.5, 7.5)
        x, y = cam.ground(row, col)
        back = cam.inverse(x, y)
        assert back is not None
        assert back[0] == pytest.approx(row, abs=1e-6) and back[1] == pytest.approx(col, abs=1e-6)


def test_the_default_free_camera_is_exactly_the_diamond_view():
    cam = Camera.free_cam(_YAW_ISO, _PITCH_ISO)
    assert cam.is_iso and cam.e == 0.0
    ref = Camera(0.0)
    for r, c in ((0, 0), (3, 5), (7, 7)):
        assert cam.ground(r, c) == ref.ground(r, c)


def test_front_pitch_free_camera_matches_the_front_view():
    ref = Camera(1.0)
    cam = Camera.free_cam(0.0, math.radians(70.0))
    for r, c in ((0, 0), (3, 5), (7, 7)):
        assert cam.ground(r, c) == pytest.approx(ref.ground(r, c))


def test_every_side_of_the_slab_can_face_the_viewer():
    assert Camera.free_cam(math.radians(45), 0.6).visible_faces() == ["S", "E"]
    assert Camera.free_cam(math.radians(135), 0.6).visible_faces() == ["N", "E"] or \
        set(Camera.free_cam(math.radians(135), 0.6).visible_faces()) == {"E", "N"}
    assert set(Camera.free_cam(math.radians(225), 0.6).visible_faces()) == {"N", "W"}
    assert set(Camera.free_cam(math.radians(315), 0.6).visible_faces()) == {"S", "W"}


def test_panning_moves_the_look_at_point_to_the_screen_middle():
    cam = Camera.free_cam(0.7, 0.9, 1.5, (2.0, -1.0))
    x, y = cam.ground(3.5 - 1.0, 3.5 + 2.0)                  # row, col of the look-at point
    assert (x, y) == pytest.approx((cam.cx, cam.cy))


def test_photo_mode_opens_runs_and_leaves_back_to_the_diamond_view(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    assert sc.photo.active
    sc.photo.orbit(dyaw=1.0, dpitch=0.3)
    t = run(app, 1.5, t)
    assert P.CAM.free and not P.CAM.is_iso
    key(app, pygame.K_c)                                      # leave: glides back, then the normal camera takes over
    t = run(app, 2.5, t)
    assert not sc.photo.active
    assert P.CAM.is_iso and not P.CAM.free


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
    assert sc.photo.at_front and P.CAM.e == pytest.approx(1.0, abs=1e-3)
    key(app, pygame.K_v)
    t = run(app, 2.5, t)
    assert not sc.photo.at_front and P.CAM.is_iso


def test_leaving_photo_mode_keeps_the_front_view_if_that_is_nearest(app):
    sc = app.scene
    t = run(app, 0.3)
    key(app, pygame.K_c)
    key(app, pygame.K_v)
    t = run(app, 2.5, t)
    key(app, pygame.K_c)
    t = run(app, 1.0, t)
    assert not sc.photo.active and sc.cam_target == 1.0 and P.CAM.e == 1.0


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
    assert sc.photo.tgt[1] <= math.radians(89.0) + 1e-9 and sc.photo.tgt[2] <= 3.2
    sc.photo.orbit(dpitch=-50.0)
    sc.photo.zoom(1e-6)
    assert sc.photo.tgt[1] >= math.radians(12.0) - 1e-9 and sc.photo.tgt[2] >= 0.55
    key(app, pygame.K_0)
    t = run(app, 3.0, t)
    assert P.CAM.is_iso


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
