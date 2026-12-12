"""The free camera (always on): its picking, its mouse and keyboard controls, hiding the HUD, reset."""
import math
import os
import random

import pygame
import pytest

from tactical_game.ui import projection as P
from tactical_game.ui.app import App
from tactical_game.ui.camera import Camera, PITCH_ISO, YAW_ISO, ZOOM_START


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


def test_the_default_camera_looks_from_the_south_east():
    cam = Camera()
    assert cam.yaw == pytest.approx(YAW_ISO) and cam.pitch == pytest.approx(PITCH_ISO) and cam.zoom == 1.0


def test_panning_moves_the_look_at_point_to_the_screen_middle():
    from tactical_game.ui import constants as K
    cam = Camera(math.radians(30), math.radians(50), 1.0, (2.0, -1.0))
    x, y = cam.ground(3.5 - (-1.0), 3.5 + 2.0)               # the point (x=2, y=-1) is the centre of the picture
    assert x == pytest.approx(K.CAM_CX, abs=1e-6) and y == pytest.approx(K.CAM_CY, abs=1e-6)


def mouse(app, kind, button=None, pos=(300, 200), rel=(0, 0)):
    if kind == pygame.MOUSEMOTION:
        app.handle_event(pygame.event.Event(kind, pos=pos, rel=rel, buttons=(0, 0, 0)))
    else:
        app.handle_event(pygame.event.Event(kind, button=button, pos=pos))


def test_the_camera_starts_at_the_start_view_and_stays_there_when_nothing_is_touched(app):
    t = run(app, 0.5)
    assert P.CAM.yaw == pytest.approx(YAW_ISO) and P.CAM.pitch == pytest.approx(PITCH_ISO) and P.CAM.zoom == pytest.approx(ZOOM_START)


def test_there_is_no_view_switch_any_more(app):
    sc = app.scene
    assert not any(b.key in ("photo",) for b in app.hud.buttons(sc.state, sc.view))
    before = list(sc.rig.tgt)
    key(app, pygame.K_v)
    key(app, pygame.K_c)
    assert sc.rig.tgt == before


def test_arrow_keys_orbit_and_tilt_the_camera_all_the_time(app):
    sc = app.scene
    t = run(app, 0.3)
    sc.rig.orbit(dyaw=1.0, dpitch=-0.2)
    t = run(app, 1.5, t)
    assert P.CAM.yaw != pytest.approx(YAW_ISO) and P.CAM.pitch < PITCH_ISO


def test_clicks_pick_the_right_tile_from_any_angle(app):
    sc = app.scene
    t = run(app, 0.3)
    sc.rig.tgt = [math.radians(200), math.radians(50), 1.4, 0.5, -0.5]
    t = run(app, 3.0, t)
    for cell in ((0, 0), (3, 4), (7, 7), (6, 1)):
        x, y = P.grid_to_screen(*cell)
        if 0 <= x < 640 and 0 <= y < 360:
            assert P.screen_to_grid(x, y) == cell


def test_h_hides_and_shows_the_hud_and_the_button_does_too(app):
    sc = app.scene
    run(app, 0.3)
    assert any(b.key == "hud" for b in app.hud.buttons(sc.state, sc.view))
    key(app, pygame.K_h)
    assert sc.rig.hud_hidden
    run(app, 0.2, 2.0)                                        # draws without the HUD
    key(app, pygame.K_h)
    assert not sc.rig.hud_hidden
    button = next(b for b in app.hud.buttons(sc.state, sc.view) if b.key == "hud")
    app.handle_click(*button.rect.center)
    assert sc.rig.hud_hidden


def test_limits_and_reset(app):
    sc = app.scene
    t = run(app, 0.3)
    sc.rig.orbit(dpitch=50.0)
    sc.rig.zoom(1e6)
    assert sc.rig.tgt[1] <= math.radians(89.0) + 1e-9 and sc.rig.tgt[2] <= 3.6 + 1e-9
    sc.rig.orbit(dpitch=-50.0)
    sc.rig.zoom(1e-6)
    assert sc.rig.tgt[1] >= math.radians(10.0) - 1e-9 and sc.rig.tgt[2] >= 0.35 - 1e-9
    sc.rig.pan_world(100, -100)
    assert abs(sc.rig.tgt[3]) <= 9.0 and abs(sc.rig.tgt[4]) <= 9.0
    key(app, pygame.K_0)
    t = run(app, 3.0, t)
    assert P.CAM.yaw == pytest.approx(YAW_ISO, abs=1e-2) and P.CAM.pitch == pytest.approx(PITCH_ISO, abs=1e-2)
    assert P.CAM.zoom == pytest.approx(ZOOM_START, abs=1e-2) and P.CAM.pan == pytest.approx((0.0, 0.0), abs=1e-2)


def test_a_click_selects_on_release_and_a_right_click_without_a_drag_clears(app):
    sc = app.scene
    run(app, 0.3)
    x, y = P.grid_to_screen(3, 1)
    wx, wy = int(x * 2), int(y * 2)
    mouse(app, pygame.MOUSEMOTION, pos=(wx, wy))
    mouse(app, pygame.MOUSEBUTTONDOWN, 1, (wx, wy))
    assert sc.view.selected is None                           # not yet: it could still become a drag
    mouse(app, pygame.MOUSEBUTTONUP, 1, (wx, wy))
    assert sc.view.selected == "H1"
    mouse(app, pygame.MOUSEBUTTONDOWN, 3, (wx, wy))
    mouse(app, pygame.MOUSEBUTTONUP, 3, (wx, wy))
    assert sc.view.selected is None


def test_dragging_pans_so_the_ground_follows_the_pointer_and_does_not_click(app):
    sc = app.scene
    t = run(app, 0.3)
    before = P.CAM.inverse(320, 200)
    mouse(app, pygame.MOUSEMOTION, pos=(640, 400))
    mouse(app, pygame.MOUSEBUTTONDOWN, 1, (640, 400))
    for i in range(1, 11):                                    # drag 100 window pixels to the left
        mouse(app, pygame.MOUSEMOTION, pos=(640 - i * 10, 400), rel=(-10, 0))
        run(app, 0.02, 2.0 + i)
    mouse(app, pygame.MOUSEBUTTONUP, 1, (540, 400))
    assert sc.view.selected is None                           # a drag is not a click
    assert sc.rig.tgt[3] != 0.0 or sc.rig.tgt[4] != 0.0
    after = P.CAM.inverse(270, 200)                           # the ground that was under (320, 200) moved to (270, 200)
    assert after is not None and before is not None
    assert after[0] == pytest.approx(before[0], abs=0.35) and after[1] == pytest.approx(before[1], abs=0.35)


def test_right_drag_orbits_and_the_wheel_zooms(app):
    sc = app.scene
    run(app, 0.3)
    yaw0 = sc.rig.tgt[0]
    mouse(app, pygame.MOUSEBUTTONDOWN, 3, (300, 200))
    mouse(app, pygame.MOUSEMOTION, pos=(340, 200), rel=(40, 0))
    mouse(app, pygame.MOUSEBUTTONUP, 3, (340, 200))
    assert sc.rig.tgt[0] != yaw0
    zoom0 = sc.rig.tgt[2]
    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=2))
    assert sc.rig.tgt[2] > zoom0


def test_drawing_every_kind_of_thing_from_all_sides(app):
    sc = app.scene
    t = run(app, 0.3)
    for yaw in range(0, 360, 45):
        for pitch in (11, 45, 85):
            sc.rig.cur = sc.rig.tgt = [math.radians(yaw), math.radians(pitch), 1.0, 0.0, 0.0]
            t = run(app, 0.1, t)
    sc.rig.cur = sc.rig.tgt = [0.3, 1.0, 3.2, 6.0, 6.0]           # the board mostly off screen
    t = run(app, 0.1, t)
    sc.rig.cur = sc.rig.tgt = [0.3, 0.9, 0.35, 0.0, 0.0]          # zoomed right out: the whole island and the sky
    t = run(app, 0.1, t)


def test_f12_saves_a_screenshot(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run(app, 0.2)
    key(app, pygame.K_F12)
    run(app, 0.1, 2.0)
    files = os.listdir(tmp_path / "screenshots")
    assert len(files) == 1 and files[0].endswith(".png")
