"""OBJ models: reading, colouring by material name, the fallback to the code-built models, and writing."""
import os

import numpy as np
import pygame
import pytest

from tactical_game.ui import constants as K
from tactical_game.ui.cpu_render import models as M
from tactical_game.ui.cpu_render import objmodel as O

CUBE = """# a unit cube, one material per half
mtllib cube.mtl
o cube
v -0.5 -0.5 0
v 0.5 -0.5 0
v 0.5 0.5 0
v -0.5 0.5 0
v -0.5 -0.5 1
v 0.5 -0.5 1
v 0.5 0.5 1
v -0.5 0.5 1
usemtl team
f 1 4 3 2
f 1 2 6 5
usemtl Roof.001
f 5 6 7 8
usemtl rare_paint
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"""


@pytest.fixture
def cube(tmp_path):
    (tmp_path / "cube.mtl").write_text("newmtl rare_paint\nKd 0.2 0.4 0.6\n")
    p = tmp_path / "cube.obj"
    p.write_text(CUBE)
    return str(p)


def test_loads_a_mesh_and_triangulates_polygons(tmp_path):
    p = tmp_path / "fan.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 1.5 0\nf 1 2 3 4 5\n")
    m = O.load_obj(str(p), jitter=0)
    assert len(m.F) == 3                                              # a pentagon becomes a fan of triangles
    assert all(f[2] == f[3] for f in m.F)


def test_material_names_pick_the_colours_and_team_follows_the_side(cube):
    blue = O.load_obj(cube, side=1, jitter=0)
    red = O.load_obj(cube, side=2, jitter=0)
    assert tuple(blue.C[0]) == K.HUMAN["main"] and tuple(red.C[0]) == K.AI["main"]
    assert tuple(blue.C[2]) == O.MATERIALS["roof"]                    # 'Roof.001' is the roof material
    assert tuple(blue.C[3]) == (51, 102, 153)                         # an unknown name falls back to the .mtl colour


def test_a_face_with_no_material_is_grey_and_jitter_varies_faces(tmp_path):
    p = tmp_path / "plain.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nf 2 4 3\n")
    flat = O.load_obj(str(p), jitter=0)
    assert tuple(flat.C[0]) == (176, 176, 182)
    varied = O.load_obj(str(p), jitter=0.2)
    assert not np.allclose(varied.C[0], varied.C[1])


def test_y_up_ground_and_height(tmp_path):
    p = tmp_path / "y.obj"
    p.write_text("v 3 5 3\nv 5 5 3\nv 4 9 3\nf 1 2 3\n")              # +Y is up here; the triangle stands 4 high
    m = O.load_obj(str(p), y_up=True, ground=True, jitter=0)
    assert m.V[:, 2].min() == pytest.approx(0.0) and m.V[:, 2].max() == pytest.approx(4.0)
    assert abs(m.V[:, 0].mean()) < 1.0
    h = O.load_obj(str(p), y_up=True, ground=True, height=0.8, jitter=0)
    assert h.top == pytest.approx(0.8)


def test_double_sided_flag_and_negative_indices(tmp_path):
    p = tmp_path / "leaf.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl foliage_2s\nf -3 -2 -1\n")
    m = O.load_obj(str(p), jitter=0)
    assert m.D.all() and tuple(m.C[0]) == O.MATERIALS["foliage"]


def test_fix_winding_turns_an_inside_out_cube_outwards(cube, tmp_path):
    inside_out = CUBE.replace("f 1 4 3 2", "f 1 2 3 4").replace("f 1 2 6 5", "f 1 5 6 2")
    p = tmp_path / "bad.obj"
    p.write_text(inside_out)
    (tmp_path / "cube.mtl").write_text("newmtl rare_paint\nKd 0.2 0.4 0.6\n")
    fixed = O.load_obj(str(p), fix_winding=True, jitter=0)
    centre = fixed.V.mean(axis=0)
    from tactical_game.ui.cpu_render.models import face_normals
    cen = fixed.V[fixed.F].mean(axis=1)
    assert ((cen - centre) * face_normals(fixed.V, fixed.F)).sum(axis=1).min() > 0


def test_a_model_without_a_file_is_none_and_a_missing_geometry_raises(tmp_path):
    assert O.find_model(["no_such_model_xyz"]) is None
    p = tmp_path / "empty.obj"
    p.write_text("# nothing\n")
    with pytest.raises(ValueError):
        O.load_obj(str(p))


def test_export_and_reload_keeps_shape_and_colours(tmp_path):
    src = M.tank(1)
    out = tmp_path / "tank.obj"
    O.write_obj(src, str(out), "tank")
    back = O.load_obj(str(out), jitter=0)
    assert len(back.F) == len(src.F) and len(back.V) == len(src.V)
    want = np.rint(np.clip(src.C, 0, 255))                           # an OBJ colour cannot exceed 255
    assert np.allclose(sorted(map(tuple, np.rint(back.C))), sorted(map(tuple, want)))


def test_an_installed_obj_replaces_the_code_built_model_and_removing_it_restores_it(tmp_path, monkeypatch):
    (tmp_path / "pine.obj").write_text("v 0 0 0\nv 0.2 0 0\nv 0 0.2 0.6\nusemtl foliage\nf 1 2 3\n")
    code_faces = len(M.pine(0))
    monkeypatch.setattr(O, "MODEL_DIR", str(tmp_path))
    M.pine.cache_clear()
    O._find.cache_clear()
    try:
        assert len(M.pine(0)) == 1                                    # the OBJ is used
        assert len(M.pine(2)) == 1                                    # variants fall back to pine.obj
    finally:
        monkeypatch.undo()
        M.pine.cache_clear()
        O._find.cache_clear()
    assert len(M.pine(0)) == code_faces                               # and the code-built pine is back


def test_an_obj_unit_draws_in_both_team_colours(tmp_path, monkeypatch):
    from tactical_game.domain import Side, UnitType
    from tactical_game.ui import projection as P
    from tactical_game.ui.cpu_render.scene3d import Batch, unit_parts
    O.write_obj(M.tank(1), str(tmp_path / "tank.obj"), "tank")
    monkeypatch.setattr(O, "MODEL_DIR", str(tmp_path))
    M.tank.cache_clear()
    O._find.cache_clear()
    try:
        surf = pygame.Surface((320, 180))
        for side in (Side.HUMAN, Side.AI):
            surf.fill((0, 0, 0))
            b = Batch()
            b.extend(unit_parts(UnitType.TANK, side, 0.0, 0.0, 0.0, 0.0, track=False))
            b.draw(surf, P.CAM, 1.0)
            assert pygame.mask.from_threshold(surf, (0, 0, 0), (1, 1, 1)).count() < 320 * 180   # something was drawn
    finally:
        monkeypatch.undo()
        M.tank.cache_clear()
        O._find.cache_clear()
