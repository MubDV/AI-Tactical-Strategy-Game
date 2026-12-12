"""Models from Wavefront OBJ files: colourless shapes with named materials, coloured by the game.

An OBJ model only has to say *which part is what* (a material name such as `team`, `roof`, `stone`, `foliage`); the colours
live in one table here, and `team*` materials take the blue or red of the side that owns the model. The usual workflow is
to model in Blender and export with +Z up, +X forward, one unit = one tile, the model standing on z = 0 and centred on
x = y = 0. See assets/models/README.md for the naming rules and the triangle budget.

`load_obj` reads one file into the renderer's `Mesh`. `find_model` looks a model up by name in assets/models and returns
None when there is no file, so every model keeps its code-built version as the fallback. `python -m
tactical_game.ui.cpu_render.objmodel export DIR` writes the current code-built models out as OBJ files, handy as a starting point.
"""
from __future__ import annotations

import math
import os
import re
import sys
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import constants as K
from ..gfx import hash01

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "models")

# Material name -> colour. `team*` names take the owner's colours (see team_colour).
MATERIALS: Dict[str, Tuple[int, int, int]] = {
    "stone": (146, 144, 148), "stone_dark": (112, 110, 118), "plaster": (226, 208, 172),
    "wood": (104, 68, 40), "wood_light": (150, 98, 54), "wood_dark": (74, 48, 30), "roof": (150, 98, 54), "trunk": (110, 74, 44),
    "foliage": (56, 128, 64), "foliage_dark": (46, 112, 62), "foliage_light": (68, 144, 68), "leaf": (92, 164, 58),
    "grass": (108, 168, 64), "moss": (110, 170, 62), "flower": (230, 70, 80),
    "rock": (150, 150, 156), "rock_dark": (112, 112, 124), "rock_light": (176, 174, 176),
    "metal": (92, 98, 116), "metal_light": (150, 156, 176), "dark": (40, 42, 52), "rubber": (34, 36, 44),
    "glass": (160, 226, 246), "window": (70, 56, 50),
    "skin": (240, 196, 156), "cloth": (54, 58, 80), "boot": (46, 38, 36), "gold": (250, 210, 90), "white": (232, 232, 236),
    "red": (230, 70, 80), "orange": (255, 150, 70),
}
TEAM_KEYS = {"team": "main", "team_main": "main", "team_dark": "dark", "team_light": "light", "team_deep": "deep"}


def team_colour(name: str, side: int) -> Tuple[int, int, int]:
    pal = K.HUMAN if side in (1, "HUMAN") or getattr(side, "name", "") == "HUMAN" else K.AI
    return pal[TEAM_KEYS[name]]


def clean_name(name: str) -> str:
    """`Roof.001` or `ROOF_2s` -> `roof` (Blender adds .001 to duplicated materials; `_2s` is the double-sided flag)."""
    n = re.sub(r"\.\d+$", "", name.strip().lower())
    return n[:-3] if n.endswith("_2s") else n


def _parse_mtl(path: str) -> Dict[str, Tuple[int, int, int]]:
    out: Dict[str, Tuple[int, int, int]] = {}
    if not path or not os.path.isfile(path):
        return out
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "newmtl" and len(p) > 1:
                cur = p[1]
            elif p[0] == "Kd" and cur and len(p) >= 4:
                out[cur] = tuple(int(round(max(0.0, min(1.0, float(v))) * 255)) for v in p[1:4])
    return out


def _tri(idx: List[int]) -> List[Tuple[int, int, int, int]]:
    if len(idx) == 3:
        return [(idx[0], idx[1], idx[2], idx[2])]
    if len(idx) == 4:
        return [tuple(idx)]
    return [(idx[0], idx[i], idx[i + 1], idx[i + 1]) for i in range(1, len(idx) - 1)]


def load_obj(path: str, side: int = 1, jitter: float = 0.05, y_up: bool = False, scale: float = 1.0, ground: bool = False,
             height: Optional[float] = None, fix_winding: bool = False):
    """Read an OBJ file into a `Mesh` coloured for `side`.

    jitter: a little random brightness per face (the hand-painted look of the code-built models), 0 for none.
    y_up: the file has +Y up (the usual OBJ default); it is turned so that +Z is up.
    ground: stand the model on z = 0 and centre it on x = y = 0.   height: scale it to this height afterwards.
    fix_winding: turn every face of each object so that it points away from that object's centre (for meshes whose face
    order is unreliable, such as those made by image-to-3D tools).
    """
    from .models import Mesh
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int, int]] = []
    fmat: List[str] = []
    fgrp: List[int] = []
    mats: Dict[str, Tuple[int, int, int]] = {}
    mat, grp = "", 0
    base = os.path.dirname(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            t = p[0]
            if t == "v" and len(p) >= 4:
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif t == "f" and len(p) >= 4:
                idx = []
                for tok in p[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for q in _tri(idx):
                    faces.append(q)
                    fmat.append(mat)
                    fgrp.append(grp)
            elif t == "usemtl" and len(p) > 1:
                mat = p[1]
            elif t in ("o", "g"):
                grp += 1
            elif t == "mtllib" and len(p) > 1:
                mats.update(_parse_mtl(os.path.join(base, " ".join(p[1:]))))
    if not verts or not faces:
        raise ValueError(f"{path}: no geometry")
    V = np.asarray(verts, dtype=np.float64) * scale
    if y_up:
        V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)
    F = np.asarray(faces, dtype=np.int64)
    G = np.asarray(fgrp)
    if fix_winding:
        for g in np.unique(G):
            sel = np.nonzero(G == g)[0]
            ids = np.unique(F[sel].ravel())
            centre = V[ids].mean(axis=0)
            Fs = F[sel]
            n = np.cross(V[Fs[:, 1]] - V[Fs[:, 0]], V[Fs[:, 2]] - V[Fs[:, 0]])
            out = ((V[Fs].mean(axis=1) - centre) * n).sum(axis=1) < 0
            tri = Fs[:, 2] == Fs[:, 3]
            flip_q, flip_t = out & ~tri, out & tri
            Fs[flip_q] = Fs[flip_q][:, [0, 3, 2, 1]]
            Fs[flip_t] = Fs[flip_t][:, [0, 2, 1, 1]]
            F[sel] = Fs
    if ground:
        lo, hi = V.min(axis=0), V.max(axis=0)
        V = V - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    if height:
        V = V * (height / max(V[:, 2].max(), 1e-9))
    colours, double = [], []
    for i, m in enumerate(fmat):
        key = clean_name(m) if m else "body"
        if key in TEAM_KEYS:
            c = team_colour(key, side)
        elif key in MATERIALS:
            c = MATERIALS[key]
        elif m in mats:
            c = mats[m]
        else:
            c = (176, 176, 182)
        k = 1.0 + (hash01(i, 7, 3) - 0.5) * 2 * jitter if jitter else 1.0
        colours.append((c[0] * k, c[1] * k, c[2] * k))
        double.append(m.lower().endswith("_2s"))
    return Mesh(V, F, np.asarray(colours), np.asarray(double))


# ---------------------------------------------------------------- finding the models that ship with the game
def model_path(name: str) -> Optional[str]:
    p = os.path.join(MODEL_DIR, name + ".obj")
    return p if os.path.isfile(p) else None


@lru_cache(maxsize=None)
def _find(names: Tuple[str, ...], side: int):
    for n in names:
        p = model_path(n)
        if p:
            return load_obj(p, side=side)
    return None


def find_model(names: Sequence[str], side: int = 1):
    """The first of `names` that exists as assets/models/<name>.obj, loaded for `side`; None if there is none."""
    return _find(tuple(names), 1 if side in (1, "HUMAN") or getattr(side, "name", "") == "HUMAN" else 2)


def installed() -> List[str]:
    if not os.path.isdir(MODEL_DIR):
        return []
    return sorted(f[:-4] for f in os.listdir(MODEL_DIR) if f.lower().endswith(".obj"))


# ---------------------------------------------------------------- writing OBJ files
def write_obj(mesh, path: str, name: str = "model"):
    """Write a `Mesh` as OBJ + MTL. The faces are grouped by colour, one material `c_rrggbb` per colour (the colours are a
    starting point: rename the materials to the game's names in Blender before exporting the finished model)."""
    base = os.path.splitext(path)[0]
    keys = [tuple(int(round(v)) for v in c) for c in mesh.C]
    uniq = sorted(set(keys))
    with open(base + ".mtl", "w", encoding="utf-8") as m:
        for c in uniq:
            m.write(f"newmtl c_{c[0]:02x}{c[1]:02x}{c[2]:02x}\nKd {c[0] / 255:.4f} {c[1] / 255:.4f} {c[2] / 255:.4f}\n\n")
    with open(path, "w", encoding="utf-8") as o:
        o.write(f"# {name}: written by tactical_game.ui.cpu_render.objmodel (+Z up, +X forward, 1 unit = 1 tile)\n")
        o.write(f"mtllib {os.path.basename(base)}.mtl\no {name}\n")
        for v in mesh.V:
            o.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for c in uniq:
            o.write(f"usemtl c_{c[0]:02x}{c[1]:02x}{c[2]:02x}\n")
            for i in [j for j, k in enumerate(keys) if k == c]:
                f = [int(x) + 1 for x in mesh.F[i]]
                f = f[:3] if f[2] == f[3] else f
                o.write("f " + " ".join(map(str, f)) + "\n")


def export_all(out_dir: str) -> List[str]:
    """Write the code-built models (not the OBJ overrides) into `out_dir`."""
    from . import models as M
    os.makedirs(out_dir, exist_ok=True)
    items = {"pine": M.pine(0), "round_tree": M.round_tree(0), "bush": M.bush(0), "boulder": M.boulder(0, True),
             "pebble": M.pebble(0), "tuft": M.tuft(0), "house": M.house(1), "tank": M.tank(1), "sniper": M.soldier("sniper", 1),
             "scout": M.soldier("scout", 1), "miner": M.soldier("miner", 1), "bomber": M.soldier("bomber", 1)}
    done = []
    for name, mesh in items.items():
        write_obj(mesh, os.path.join(out_dir, name + ".obj"), name)
        done.append(name)
    return done


def main(argv: Sequence[str]) -> int:
    if len(argv) >= 2 and argv[0] == "export":
        names = export_all(argv[1])
        print(f"wrote {len(names)} models to {argv[1]}: {', '.join(names)}")
        return 0
    print("usage: python -m tactical_game.ui.cpu_render.objmodel export DIR   (writes the code-built models as OBJ files)")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
