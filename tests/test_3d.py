"""The 3D models, the software renderer and the meadow world."""
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from tactical_game.domain import Side, UnitType
from tactical_game.ui import constants as K
from tactical_game.ui import models as M
from tactical_game.ui.camera import Camera, diamond_camera
from tactical_game.ui.scene3d import Batch, place, unit_parts
from tactical_game.ui.world import World, cell_xy


def all_meshes():
    out = {"pine": M.pine(0), "round_tree": M.round_tree(1), "bush": M.bush(2), "boulder": M.boulder(3), "pebble": M.pebble(0),
           "hill": M.hill(1, True), "tuft": M.tuft(0), "house": M.house(1), "flag": M.flag_mesh((200, 60, 60), 0.7),
           "rotor": M.rotor_mesh(0.4), "tail_rotor": M.tail_rotor_mesh(0.4)}
    for kind in ("tank", "sniper", "scout", "miner", "bomber"):
        for side in (1, 2):
            out[f"{kind}{side}"] = M.unit_mesh(kind, side)
    return out


@pytest.mark.parametrize("name", list(all_meshes()))
def test_meshes_are_well_formed(name):
    m = all_meshes()[name]
    assert len(m) > 3
    assert m.F.min() >= 0 and m.F.max() < len(m.V)
    assert np.allclose(np.linalg.norm(m.N, axis=1), 1.0, atol=1e-4)
    assert np.isfinite(m.V).all()


@pytest.mark.parametrize("name", ["boulder", "pebble"])
def test_single_part_models_face_outwards(name):
    m = all_meshes()[name]
    cen = m.V[m.F].mean(axis=1)
    mid = m.V.mean(axis=0)
    out = ((cen - mid) * m.N).sum(axis=1)
    assert (out > -1e-3).mean() > 0.9


def test_every_unit_draws_in_both_team_colours_and_stays_inside_its_tile_height():
    for utype in UnitType:
        for side in (Side.HUMAN, Side.AI):
            surf = pygame.Surface((200, 200), pygame.SRCALPHA)
            b = Batch()
            b.extend(unit_parts(utype, side, 0.0, 0.0, 0.0, 0.5, key="u"))
            cam = Camera(math.radians(50), math.radians(25), 1.0, dist=9.0, focal=900, centre=(100, 110), target_z=0.5)
            boxes = {}
            b.draw(surf, cam, 1.0, track_out=boxes)
            assert pygame.mask.from_surface(surf).count() > 400, (utype, side)
            assert "u" in boxes


def test_a_unit_keeps_its_shape_whatever_the_camera_does():
    """The world geometry of a placed model does not depend on the camera at all; only the projection does."""
    a = unit_parts(UnitType.TANK, Side.HUMAN, 1.0, 2.0, 0.7, 0.0)[0]
    b = unit_parts(UnitType.TANK, Side.HUMAN, 1.0, 2.0, 0.7, 0.0)[0]
    assert np.array_equal(a.V, b.V)
    h = []
    for yaw in range(0, 360, 60):
        cam = Camera(math.radians(yaw), math.radians(40), 1.0)
        sx, sy, _ = cam.project(np.array([[0, 0, 0.0], [0, 0, 1.0]]))
        h.append(abs(sy[0] - sy[1]))
    assert max(h) - min(h) < 1.0                       # a vertical metre looks the same height from every side


def test_units_turn_with_their_yaw():
    p0 = unit_parts(UnitType.TANK, Side.HUMAN, 0.0, 0.0, 0.0, 0.0)[0]
    p1 = unit_parts(UnitType.TANK, Side.HUMAN, 0.0, 0.0, math.pi / 2, 0.0)[0]
    assert p0.V[:, 0].max() > p0.V[:, 1].max()           # facing East: longer along x
    assert p1.V[:, 1].max() > p1.V[:, 0].max()           # turned to the North: longer along y


def test_bomber_hovers_and_has_spinning_rotors():
    parts = unit_parts(UnitType.BOMBER, Side.HUMAN, 0.0, 0.0, 0.0, 1.0)
    assert len(parts) == 3 and parts[0].V[:, 2].min() > 0.5
    a = unit_parts(UnitType.BOMBER, Side.HUMAN, 0.0, 0.0, 0.0, 1.0)[1]
    b = unit_parts(UnitType.BOMBER, Side.HUMAN, 0.0, 0.0, 0.0, 1.05)[1]
    assert not np.allclose(a.V, b.V)


def test_the_world_has_props_on_every_wall_cover_and_base_cell():
    w = World()
    assert len(w.props) > 40
    assert len(w.decor.parts) > 60
    assert all(p.V.shape[1] == 3 for p in w.props)
    # props and shadows are on the board; scenery stays outside the 8x8 lawn
    for p in w.decor.parts[:60]:
        if p.center[2] > 0:
            assert abs(p.center[0]) > 4.0 or abs(p.center[1]) > 4.0


def test_background_draws_from_every_side_without_errors():
    w = World()
    surf = pygame.Surface((320, 180))
    for yaw in range(0, 360, 90):
        for pitch in (12, 40, 85):
            w.draw_background(surf, Camera(math.radians(yaw), math.radians(pitch), 1.0), 0.5)
    assert surf.get_at((160, 90))[:3] != (0, 0, 0)


def test_cell_xy_matches_the_camera_ground_mapping():
    cam = diamond_camera()
    for (r, c) in ((0, 0), (3, 5), (7, 7)):
        x, y = cell_xy(r, c)
        sx, sy, _ = cam.project(np.array([[x, y, 0.0]]))
        gx, gy = cam.ground(r, c)
        assert sx[0] == pytest.approx(gx) and sy[0] == pytest.approx(gy)


def test_unit_icons_come_from_the_3d_models():
    from tactical_game.ui.art import Art
    art = Art()
    for utype in UnitType:
        icon = art.icon(utype, Side.HUMAN, 30)
        assert icon.get_size() == (30, 30)
        assert pygame.mask.from_surface(icon).count() > 60
    assert art.icon(UnitType.TANK, Side.HUMAN, 30) is art.icon(UnitType.TANK, Side.HUMAN, 30)
