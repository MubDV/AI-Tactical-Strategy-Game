"""The floating island: its outline, body, scenery, sky and clouds, and how they are layered for drawing."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import math

import numpy as np
import pygame
import pytest

from tactical_game.ui.cpu_render import island as isl
from tactical_game.ui.cpu_render import models as M
from tactical_game.ui.camera import Camera, default_camera
from tactical_game.ui.cpu_render.scene3d import Batch, place
from tactical_game.ui.cpu_render.sky import CloudField, render_sky
from tactical_game.ui.cpu_render.world import World


@pytest.fixture(scope="module")
def world():
    pygame.init()
    return World()


def test_the_island_always_reaches_past_the_board_but_stays_small():
    for k in range(720):
        t = math.tau * k / 720
        r = isl.TOP_EDGE * isl.rim_radius(t)
        sq = 4.0 / max(abs(math.cos(t)), abs(math.sin(t)))
        assert r > sq + 0.9                                   # always a margin of grass round the lawn
        assert r < 9.0                                        # and the land does not go on and on


def test_inside_and_clamp_inside_agree():
    assert isl.inside(0.0, 0.0) and not isl.inside(20.0, 0.0)
    x, y = isl.clamp_inside(30.0, -12.0, 0.2)
    assert isl.inside(x, y, 0.19) and math.atan2(y, x) == pytest.approx(math.atan2(-12.0, 30.0))
    assert isl.clamp_inside(1.0, 1.0) == (1.0, 1.0)


def test_the_body_hangs_below_the_playing_surface(world):
    m = world.island.mesh
    assert m.V[:, 2].max() < 2.0 and m.V[:, 2].min() < -8.0
    top = m.V[(m.F[:, 0])][:, 2]
    assert len(m.F) > 1500 and m.E.any() and (m.B > 0).any()  # crystals glow, stones and roots carry a draw bias
    # the top surface faces up and the sides face away from the axis
    up = m.N[:, 2] > 0.95
    assert up.sum() >= 4 * isl.N_SEG * 0.9


def test_the_crystals_have_halos_that_point_out_of_the_island(world):
    assert len(world.island.glows) >= 20
    for tip, n in world.island.glows:
        assert np.linalg.norm(n) == pytest.approx(1.0, abs=1e-6) and tip[2] < -1.0


def test_glowing_faces_are_not_darkened_by_the_lighting():
    b = M.Builder()
    b.add(*M.box_vf(0, 0, 0, 1, 1, 1), (100, 200, 250), emissive=True)
    p = place(b.mesh(), 0, 0, 0, tint=0.0)
    assert p.C.min() >= 100 and (p.C == [100, 200, 250]).all()


def test_a_draw_bias_makes_a_face_paint_after_a_nearer_one():
    surf = pygame.Surface((640, 360))
    cam = Camera(0.0, math.radians(40), 1.0)

    def quad(colour, bias):
        b = M.Builder()
        b.add([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)], colour, double=True, bias=bias)
        return place(b.mesh(), 0, 0, 0)

    plain, biased = quad((255, 0, 0), 0.0), quad((0, 0, 255), 3.0)
    for first, last in ((plain, biased), (biased, plain)):          # whichever order they are added in, the biased face wins
        surf.fill((0, 0, 0))
        batch = Batch()
        batch.add(first)
        batch.add(last)
        batch.draw(surf, cam, 1.0)
        c = surf.get_at((int(cam.cx), int(cam.cy)))
        assert c[2] > c[0]


def test_the_sky_follows_the_view_direction():
    pygame.init()
    up = render_sky(Camera(0.5, math.radians(10), 1.0), 160, 90)
    down = render_sky(Camera(0.5, math.radians(85), 1.0), 160, 90)
    assert up.get_at((80, 5))[:3] != down.get_at((80, 5))[:3]            # looking at the zenith vs down on the clouds
    assert up.get_size() == (160, 90)


def test_clouds_draw_from_every_side_and_in_both_qualities():
    pygame.init()
    cf = CloudField()
    surf = pygame.Surface((320, 180))
    for yaw in range(0, 360, 60):
        for pitch in (10, 45, 89):
            for hq in (True, False):
                surf.fill((200, 150, 120))
                cf.draw(surf, Camera(math.radians(yaw), math.radians(pitch), 0.7), 0.5, hq)


def test_every_scenery_object_is_in_exactly_one_layer(world):
    for cam in (default_camera(), Camera(2.0, math.radians(12), 1.0), Camera(0.0, math.radians(88), 0.5)):
        bg, dyn, back, front, idyn = world._partition(cam)
        assert len(bg.parts) + len(dyn) == len(world.decor)
        assert len(back.parts) + len(front.parts) + len(idyn) == len(world.islets)
        assert len(world.dynamic_parts(cam)) == len(world.props) + len(dyn) + len(idyn)


def test_scenery_and_its_shadows_stay_on_the_island(world):
    for x, y in world.decor_xy:
        assert isl.inside(x, y, 0.0)
    for poly in world.shadows:
        assert all(isl.inside(px, py, -0.01) for px, py in poly)


def test_the_background_draws_from_every_side_without_errors(world):
    surf = pygame.Surface((320, 180))
    for yaw in range(0, 360, 45):
        for pitch in (10, 40, 89):
            for zoom in (0.35, 1.0, 3.0):
                world.draw_background(surf, Camera(math.radians(yaw), math.radians(pitch), zoom, (3.0, -2.0)), 0.5, fine=bool(yaw % 90))


def test_an_islet_behind_the_island_is_never_painted_over_it(world):
    """Whatever the camera, an islet farther away than the island's middle goes into the layer painted before the island."""
    for yaw in range(0, 360, 30):
        for pitch in (10, 30, 60, 88):
            cam = Camera(math.radians(yaw), math.radians(pitch), 1.0)
            back, front, idyn = world._partition(cam)[2:]
            f = np.array([-math.sin(cam.yaw), math.cos(cam.yaw)])
            for part, xy in zip(world.islets, world.islet_xy):
                behind = float(xy @ f) > 0.0
                assert (part in back.parts) == behind
                if behind:
                    assert part not in idyn and part not in front.parts
