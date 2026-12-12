"""Low-poly 3D models, built from code (no model files): trees, bushes, boulders, cabins, the five units.

A model is a `Mesh`: vertices (n, 3) in tiles (x East, y North, z up, built facing East), faces (m, 4) as vertex indices
(a triangle repeats its last index), one base colour per face and a flag for faces that show both sides. Faces are flat
shaded by the renderer (scene3d.py), which is what gives the chunky low-poly look.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable, List, Sequence, Tuple, Union

import numpy as np

from tactical_game.domain import Side

from . import constants as K
from . import objmodel as _obj
from .gfx import hash01

Color = Tuple[float, float, float]


def obj_override(names):
    """Use an OBJ model from assets/models when there is one (`names(*args)` gives the file names to try, and the side);
    otherwise the code-built model below it. Rotors, flags and everything animated are never replaced."""
    def deco(fn):
        @lru_cache(maxsize=None)
        def get(*args):
            cand, side = names(*args)
            m = _obj.find_model(cand, side) if _obj.installed() else None
            return m if m is not None else fn(*args)
        return get
    return deco



class Mesh:
    def __init__(self, V, F, C, D, E=None, B=None):
        """E: faces that glow (drawn in their own colour, unlit). B: a draw-order bias in tiles (a face with bias b is painted as
        if it were b tiles closer to the camera: used for things stuck on a big surface, so they are painted after it)."""
        self.V = np.asarray(V, dtype=np.float32).reshape(-1, 3)
        self.F = np.asarray(F, dtype=np.int32).reshape(-1, 4)
        self.C = np.asarray(C, dtype=np.float32).reshape(-1, 3)
        self.D = np.asarray(D, dtype=bool).reshape(-1)
        self.E = np.zeros(len(self.F), dtype=bool) if E is None else np.asarray(E, dtype=bool).reshape(-1)
        self.B = np.zeros(len(self.F), dtype=np.float32) if B is None else np.asarray(B, dtype=np.float32).reshape(-1)
        self.N = face_normals(self.V, self.F)
        self.top = float(self.V[:, 2].max()) if len(self.V) else 0.0
        self.radius = float(np.abs(self.V[:, :2]).max()) if len(self.V) else 0.0

    def __len__(self):
        return len(self.F)


def face_normals(V, F):
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(ln, 1e-9)).astype(np.float32)


def xf(V, rx=0.0, ry=0.0, rz=0.0, t=(0.0, 0.0, 0.0), s=1.0):
    """Scale, rotate (x, then y, then z, radians) and move vertices."""
    V = np.asarray(V, dtype=np.float64) * s
    if rx:
        c, sn = math.cos(rx), math.sin(rx)
        V = V @ np.array([[1, 0, 0], [0, c, sn], [0, -sn, c]])
    if ry:
        c, sn = math.cos(ry), math.sin(ry)
        V = V @ np.array([[c, 0, -sn], [0, 1, 0], [sn, 0, c]])
    if rz:
        c, sn = math.cos(rz), math.sin(rz)
        V = V @ np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]])
    return V + np.asarray(t, dtype=np.float64)


class Builder:
    """Collects convex parts into one mesh. Every part's faces are turned to point outwards."""

    def __init__(self):
        self.V: List[np.ndarray] = []
        self.F: List[np.ndarray] = []
        self.C: List[np.ndarray] = []
        self.D: List[np.ndarray] = []
        self.E: List[np.ndarray] = []
        self.B: List[np.ndarray] = []
        self.n = 0

    def add(self, V, F, color: Union[Color, Callable], double: bool = False, centre=None, emissive: bool = False, bias: float = 0.0):
        V = np.asarray(V, dtype=np.float64)
        Fa = np.array([tuple(f) + ((f[-1],) if len(f) == 3 else ()) for f in F], dtype=np.int64)
        p0, p1, p2 = V[Fa[:, 0]], V[Fa[:, 1]], V[Fa[:, 2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        cen = V[Fa].mean(axis=1)
        if not double:
            if callable(centre):                                        # a point per face (e.g. the axis at the face's height)
                c = np.asarray(centre(cen), dtype=np.float64)
            else:
                c = V.mean(axis=0) if centre is None else np.asarray(centre, dtype=np.float64)
            flip = (nrm * (cen - c)).sum(axis=1) < 0
            tri = Fa[:, 2] == Fa[:, 3]
            q = Fa[flip & ~tri]
            Fa[flip & ~tri] = q[:, [0, 3, 2, 1]]
            t = Fa[flip & tri]
            Fa[flip & tri] = t[:, [0, 2, 1, 1]]
            nrm = np.where(flip[:, None], -nrm, nrm)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(ln, 1e-9)
        if callable(color):
            C = np.array([color(nrm[i], cen[i], i) for i in range(len(Fa))], dtype=np.float64)
        else:
            C = np.tile(np.asarray(color, dtype=np.float64), (len(Fa), 1))
        D = np.full(len(Fa), bool(double))
        if double:
            rev = Fa.copy()
            tri = Fa[:, 2] == Fa[:, 3]
            rev[~tri] = Fa[~tri][:, [0, 3, 2, 1]]
            rev[tri] = Fa[tri][:, [0, 2, 1, 1]]
            Fa = np.vstack([Fa, rev])
            C = np.vstack([C, C])
            D = np.concatenate([D, D])
        self.V.append(V)
        self.F.append(Fa + self.n)
        self.C.append(C)
        self.D.append(D)
        self.E.append(np.full(len(Fa), bool(emissive)))
        self.B.append(np.full(len(Fa), float(bias)))
        self.n += len(V)
        return self

    def add_mesh(self, mesh: Mesh, yaw: float = 0.0, t=(0.0, 0.0, 0.0), s: float = 1.0, bias: float = 0.0, tint=None):
        """Add a finished mesh as it is (its faces already point outwards), turned about z, scaled and moved."""
        c, sn = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        V = (mesh.V.astype(np.float64) * s) @ R.T + np.asarray(t, dtype=np.float64)
        C = mesh.C.astype(np.float64) if tint is None else mesh.C.astype(np.float64) * np.asarray(tint)
        self.V.append(V)
        self.F.append(mesh.F.astype(np.int64) + self.n)
        self.C.append(C)
        self.D.append(mesh.D.copy())
        self.E.append(mesh.E.copy())
        self.B.append(mesh.B + bias)
        self.n += len(V)
        return self

    def mesh(self) -> Mesh:
        return Mesh(np.vstack(self.V), np.vstack(self.F), np.vstack(self.C), np.concatenate(self.D), np.concatenate(self.E),
                    np.concatenate(self.B))


# ---------------------------------------------------------------- primitives (each returns vertices and faces)
def box_vf(cx, cy, z0, sx, sy, sz):
    hx, hy = sx / 2, sy / 2
    V = [(cx - hx, cy - hy, z0), (cx + hx, cy - hy, z0), (cx + hx, cy + hy, z0), (cx - hx, cy + hy, z0),
         (cx - hx, cy - hy, z0 + sz), (cx + hx, cy - hy, z0 + sz), (cx + hx, cy + hy, z0 + sz), (cx - hx, cy + hy, z0 + sz)]
    F = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return V, F


def taper_vf(cx, cy, z0, hx0, hy0, hx1, hy1, h, ox=0.0, oy=0.0):
    """A box whose top is a different size (and can be shifted): hulls, roofs, torsos."""
    V = [(cx - hx0, cy - hy0, z0), (cx + hx0, cy - hy0, z0), (cx + hx0, cy + hy0, z0), (cx - hx0, cy + hy0, z0),
         (cx + ox - hx1, cy + oy - hy1, z0 + h), (cx + ox + hx1, cy + oy - hy1, z0 + h),
         (cx + ox + hx1, cy + oy + hy1, z0 + h), (cx + ox - hx1, cy + oy + hy1, z0 + h)]
    F = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return V, F


def frustum_vf(cx, cy, z0, r0, r1, h, n=8, rot=0.0, sy=1.0, cap_bottom=False, cap_top=False):
    V, F = [], []
    for i in range(n):
        a = rot + math.tau * i / n
        V.append((cx + r0 * math.cos(a), cy + r0 * sy * math.sin(a), z0))
    if r1 <= 1e-6:
        V.append((cx, cy, z0 + h))
        for i in range(n):
            F.append((i, (i + 1) % n, n))
    else:
        for i in range(n):
            a = rot + math.tau * i / n
            V.append((cx + r1 * math.cos(a), cy + r1 * sy * math.sin(a), z0 + h))
        for i in range(n):
            j = (i + 1) % n
            F.append((i, j, n + j, n + i))
    if cap_bottom:
        V.append((cx, cy, z0))
        c = len(V) - 1
        F += [(i, (i + 1) % n, c) for i in range(n)]
    if cap_top and r1 > 1e-6:
        V.append((cx, cy, z0 + h))
        c = len(V) - 1
        F += [(n + i, n + (i + 1) % n, c) for i in range(n)]
    return V, F


def ellipsoid_vf(cx, cy, cz, rx, ry, rz, nlon=8, nlat=4, jitter=0.0, seed=0, zmin=None):
    """A low-poly ball: `nlat` rings between the poles. `jitter` shakes the vertices (rocks); `zmin` flattens the bottom."""
    V = [(0.0, 0.0, -1.0)]
    for j in range(1, nlat + 1):
        phi = -math.pi / 2 + math.pi * j / (nlat + 1)
        for i in range(nlon):
            a = math.tau * (i + 0.5 * (j % 2)) / nlon
            V.append((math.cos(phi) * math.cos(a), math.cos(phi) * math.sin(a), math.sin(phi)))
    V.append((0.0, 0.0, 1.0))
    V = np.array(V, dtype=np.float64)
    if jitter:
        k = 1.0 + jitter * (np.array([hash01(i, seed, 7) for i in range(len(V))]) - 0.5) * 2
        V = V * k[:, None]
    V = V * np.array([rx, ry, rz]) + np.array([cx, cy, cz])
    if zmin is not None:
        V[:, 2] = np.maximum(V[:, 2], cz + zmin * rz)
    F = []
    last = len(V) - 1
    for i in range(nlon):
        F.append((0, 1 + (i + 1) % nlon, 1 + i))
    for j in range(nlat - 1):
        for i in range(nlon):
            a, b = 1 + j * nlon + i, 1 + j * nlon + (i + 1) % nlon
            F.append((a, b, b + nlon, a + nlon))
    base = 1 + (nlat - 1) * nlon
    for i in range(nlon):
        F.append((base + i, base + (i + 1) % nlon, last))
    return V, F


def cylx_vf(x0, x1, y, z, r0, r1, n=6):
    """A cylinder or cone lying along the x axis (barrels, tail booms)."""
    V, F = [], []
    for i in range(n):
        a = math.tau * i / n
        V.append((x0, y + r0 * math.cos(a), z + r0 * math.sin(a)))
    for i in range(n):
        a = math.tau * i / n
        V.append((x1, y + r1 * math.cos(a), z + r1 * math.sin(a)))
    for i in range(n):
        j = (i + 1) % n
        F.append((i, j, n + j, n + i))
    V.append((x0, y, z))
    V.append((x1, y, z))
    F += [(i, (i + 1) % n, 2 * n) for i in range(n)]
    F += [(n + i, n + (i + 1) % n, 2 * n + 1) for i in range(n)]
    return V, F


def _c(r, g, b):
    return (float(r), float(g), float(b))


def _scale(c, k):
    return (c[0] * k, c[1] * k, c[2] * k)


def _lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _jit(base, amount, seed):
    """A colour callable that varies a base colour a little from face to face (hand-painted look)."""
    def f(n, cen, i):
        k = 1.0 + (hash01(i, seed, 3) - 0.5) * 2 * amount
        return (base[0] * k, base[1] * k, base[2] * k)
    return f


# ---------------------------------------------------------------- scenery
@obj_override(lambda v=0: ([f'pine_{v}', 'pine'], 1))
def pine(variant: int = 0) -> Mesh:
    """A stacked-cone pine like the reference: a trunk and three rounded tiers, lighter towards the top."""
    b = Builder()
    trunk = (110, 74, 44)
    b.add(*frustum_vf(0, 0, 0, 0.065, 0.055, 0.24, 6, cap_top=True), _jit(trunk, 0.08, variant))
    greens = [(46, 112, 62), (56, 128, 64), (68, 144, 68)]
    tiers = [(0.10, 0.36, 0.34), (0.30, 0.29, 0.31), (0.49, 0.21, 0.30)]
    for t, ((z0, r, h), g) in enumerate(zip(tiers, greens)):
        g = _scale(g, 0.96 + 0.05 * (variant % 3))
        b.add(*frustum_vf(0, 0, z0, r, 0.0, h + 0.07, 8, rot=0.2 * t + 0.1 * variant), _jit(g, 0.07, variant * 5 + t))
        b.add(*frustum_vf(0, 0, z0, r * 0.97, r * 0.74, 0.07, 8, rot=0.2 * t + 0.1 * variant), _jit(_scale(g, 0.78), 0.05, variant + t))
    return b.mesh()


@obj_override(lambda v=0: ([f'round_tree_{v}', 'round_tree'], 1))
def round_tree(variant: int = 0) -> Mesh:
    b = Builder()
    b.add(*frustum_vf(0, 0, 0, 0.09, 0.07, 0.42, 6, cap_top=True), _jit((112, 78, 48), 0.08, variant))
    leaf = (92, 164, 58)
    b.add(*ellipsoid_vf(0, 0, 0.62, 0.40, 0.40, 0.34, 8, 3, 0.10, variant), _jit(leaf, 0.07, variant + 11))
    b.add(*ellipsoid_vf(0.14, 0.06, 0.88, 0.28, 0.28, 0.24, 7, 3, 0.10, variant + 3), _jit(_scale(leaf, 1.08), 0.07, variant + 21))
    b.add(*ellipsoid_vf(-0.2, -0.1, 0.8, 0.25, 0.25, 0.22, 7, 3, 0.10, variant + 5), _jit(_scale(leaf, 0.96), 0.07, variant + 31))
    return b.mesh()


@obj_override(lambda v=0: ([f'bush_{v}', 'bush'], 1))
def bush(variant: int = 0) -> Mesh:
    b = Builder()
    leaf = (70, 146, 62)
    b.add(*ellipsoid_vf(0, 0, 0.0, 0.23, 0.21, 0.19, 7, 3, 0.10, variant, zmin=0.0), _jit(leaf, 0.08, variant))
    b.add(*ellipsoid_vf(0.12, 0.1, 0.0, 0.14, 0.14, 0.13, 6, 2, 0.1, variant + 1, zmin=0.0), _jit(_scale(leaf, 1.12), 0.08, variant + 2))
    for i in range(3):
        a = 1.7 * i + variant
        b.add(*box_vf(0.17 * math.cos(a), 0.15 * math.sin(a), 0.14 + 0.03 * i, 0.04, 0.04, 0.04), (230, 70, 80))
    return b.mesh()


@obj_override(lambda v=0, moss=True: ([f"boulder_{'moss' if moss else 'plain'}_{v}", f"boulder_{'moss' if moss else 'plain'}", 'boulder' if moss else 'boulder_plain'], 1))
def boulder(variant: int = 0, moss: bool = True) -> Mesh:
    """A big faceted grey rock, with a grass cap on top like the reference."""
    b = Builder()
    stone = (152, 148, 146)
    cap = (110, 168, 66)

    def col(n, cen, i):
        if moss and n[2] > 0.72 and cen[2] > 0.5:
            return _scale(cap, 0.94 + 0.12 * hash01(i, variant, 9))
        k = 0.86 + 0.28 * hash01(i, variant, 4)
        return (stone[0] * k, stone[1] * k * 0.99, stone[2] * k * 1.02)

    b.add(*ellipsoid_vf(0, 0, 0.30, 0.50, 0.46, 0.50, 8, 3, 0.16, variant, zmin=-0.62), col)
    return b.mesh()


@obj_override(lambda v=0: ([f'pebble_{v}', 'pebble'], 1))
def pebble(variant: int = 0) -> Mesh:
    b = Builder()
    stone = (150, 146, 144)
    b.add(*ellipsoid_vf(0, 0, 0.0, 0.11, 0.09, 0.07, 6, 2, 0.2, variant, zmin=0.0), _jit(stone, 0.12, variant))
    return b.mesh()


@obj_override(lambda v=0, rocky=False: ([f"hill_{'rocky' if rocky else 'soft'}_{v}", f"hill_{'rocky' if rocky else 'soft'}"], 1))
def hill(variant: int = 0, rocky: bool = False) -> Mesh:
    b = Builder()
    grass, stone = (140, 176, 96), (170, 160, 150)
    base = stone if rocky else grass

    def col(n, cen, i):
        k = 0.86 + 0.26 * hash01(i, variant, 6)
        c = _lerp(base, grass, 0.7) if (rocky and n[2] > 0.8 and cen[2] > 0.6) else base
        return (c[0] * k, c[1] * k, c[2] * k)

    b.add(*ellipsoid_vf(0, 0, 0, 1.0, 0.8, 0.55, 9, 3, 0.10, variant, zmin=-0.1), col)
    return b.mesh()


@lru_cache(maxsize=None)
def ruin_arch() -> Mesh:
    """A weathered stone gateway with a broken pillar and rubble, capped with grass: the island's landmark."""
    b = Builder()
    stone, moss = (160, 154, 150), (112, 170, 70)
    b.add(*box_vf(-0.85, 0, 0.0, 0.40, 0.40, 1.9), _jit(stone, 0.10, 1))
    b.add(*box_vf(-0.85, 0, 0.0, 0.50, 0.50, 0.22), _jit(_scale(stone, 0.86), 0.08, 2))
    b.add(*box_vf(0.85, 0, 0.0, 0.40, 0.40, 1.45), _jit(stone, 0.10, 3))
    b.add(*box_vf(0.85, 0, 0.0, 0.50, 0.50, 0.22), _jit(_scale(stone, 0.86), 0.08, 4))
    b.add(*box_vf(-0.25, 0, 1.9, 1.9, 0.42, 0.30), _jit(_scale(stone, 1.04), 0.08, 5))
    b.add(*box_vf(-0.55, 0, 2.2, 1.1, 0.46, 0.08), _jit(moss, 0.10, 6))
    b.add(*box_vf(-0.85, 0, 1.9, 0.44, 0.44, 0.06), _jit(moss, 0.10, 7))
    b.add(*box_vf(0.85, 0, 1.45, 0.44, 0.44, 0.06), _jit(moss, 0.10, 8))
    b.add(*box_vf(1.5, 0.25, 0.0, 0.42, 0.34, 0.30), _jit(stone, 0.12, 9), double=False)
    b.add(*box_vf(0.2, 0.55, 0.0, 0.34, 0.30, 0.22), _jit(_scale(stone, 0.9), 0.12, 10))
    b.add(*ellipsoid_vf(1.15, -0.5, 0.0, 0.22, 0.2, 0.14, 6, 2, 0.15, 3, zmin=0.0), _jit(stone, 0.12, 11))
    return b.mesh()


@obj_override(lambda v=0: ([f'tuft_{v}', 'tuft'], 1))
def tuft(variant: int = 0) -> Mesh:
    b = Builder()
    g = (84, 150, 56)
    for i in range(3):
        a = 2.1 * i + variant
        dx, dy = 0.05 * math.cos(a), 0.05 * math.sin(a)
        lean = 0.07
        V = [(dx - 0.025 * math.sin(a), dy + 0.025 * math.cos(a), 0), (dx + 0.025 * math.sin(a), dy - 0.025 * math.cos(a), 0),
             (dx * 1.5 + lean * math.cos(a), dy * 1.5 + lean * math.sin(a), 0.17 + 0.03 * (i % 2))]
        b.add(V, [(0, 1, 2)], _scale(g, 0.95 + 0.1 * i), double=True)
    return b.mesh()


# ---------------------------------------------------------------- the cabin (headquarters)
@obj_override(lambda side: (['house'], side))
def house(side: int) -> Mesh:
    """A wooden cabin on a stone base with the door on the East side (rotate it for the other team)."""
    b = Builder()
    stone, plaster, wood, roof = (146, 144, 148), (226, 208, 172), (104, 68, 40), (150, 98, 54)
    b.add(*box_vf(0, 0, 0.0, 0.90, 0.78, 0.13), _jit(stone, 0.10, 1))
    b.add(*box_vf(0, 0, 0.13, 0.68, 0.54, 0.34), plaster)
    for sx in (-1, 1):                                              # corner posts
        for sy in (-1, 1):
            b.add(*box_vf(sx * 0.34, sy * 0.27, 0.13, 0.065, 0.065, 0.37), wood)
    b.add(*box_vf(0, 0, 0.30, 0.70, 0.56, 0.05), wood)              # tie beam
    # gable roof along x: ridge above the middle
    hx, hy, z0, rz = 0.50, 0.40, 0.47, 0.33
    Vr = [(-hx, -hy, z0), (hx, -hy, z0), (hx, hy, z0), (-hx, hy, z0), (-hx, 0, z0 + rz), (hx, 0, z0 + rz)]
    b.add(Vr, [(0, 1, 5, 4), (3, 2, 5, 4)], _jit(roof, 0.10, 2), centre=(0, 0, z0 - 0.05))
    b.add(Vr, [(0, 3, 4), (1, 2, 5)], _scale(wood, 1.05), centre=(0, 0, z0 - 0.05))
    b.add(*box_vf(0, 0, z0 + rz - 0.01, 1.0, 0.07, 0.05), _scale(wood, 0.9))      # ridge cap
    b.add(*box_vf(-0.22, 0.12, z0 + 0.1, 0.12, 0.12, 0.30), stone)                # chimney
    b.add(*box_vf(0.352, 0.0, 0.13, 0.04, 0.2, 0.28), _scale(wood, 0.8))        # door
    b.add(*box_vf(0.356, 0.0, 0.13, 0.03, 0.14, 0.24), _scale(wood, 0.62))
    b.add(*box_vf(0.352, 0.17, 0.24, 0.035, 0.11, 0.11), _scale(wood, 0.9))     # windows
    b.add(*box_vf(0.356, 0.17, 0.255, 0.03, 0.075, 0.08), (70, 56, 50))
    b.add(*box_vf(0.352, -0.17, 0.24, 0.035, 0.11, 0.11), _scale(wood, 0.9))
    b.add(*box_vf(0.356, -0.17, 0.255, 0.03, 0.075, 0.08), (70, 56, 50))
    b.add(*box_vf(0.0, 0.29, 0.24, 0.18, 0.035, 0.11), _scale(wood, 0.9))
    b.add(*box_vf(0.0, 0.295, 0.255, 0.12, 0.03, 0.08), (70, 56, 50))
    for k in range(4):                                              # stone path to the door
        b.add(*box_vf(0.52 + 0.12 * k, 0.03 * (-1) ** k, 0.0, 0.1, 0.09, 0.025), _jit(stone, 0.12, k + 5))
    return b.mesh()


FLAG_POLE = (-0.40, -0.36)


@lru_cache(maxsize=None)
def flag_pole() -> Mesh:
    b = Builder()
    b.add(*frustum_vf(FLAG_POLE[0], FLAG_POLE[1], 0.0, 0.025, 0.02, 1.0, 5, cap_top=True), (206, 200, 190))
    b.add(*ellipsoid_vf(FLAG_POLE[0], FLAG_POLE[1], 1.02, 0.045, 0.045, 0.045, 5, 2), (250, 210, 90))
    return b.mesh()


def flag_mesh(color, t: float) -> Mesh:
    """The waving flag of a cabin (rebuilt every frame: a strip of quads that ripples)."""
    n, w, h = 6, 0.50, 0.30
    px, py = FLAG_POLE
    V, F = [], []
    for i in range(n + 1):
        u = i / n
        wave = math.sin(t * 5.0 - u * 3.2) * 0.06 * u + math.sin(t * 3.1 - u * 2.1) * 0.03 * u
        for z in (0.0, 1.0):
            V.append((px + wave, py - u * w, 0.97 - z * h - 0.02 * u * u))
    for i in range(n):
        a = 2 * i
        F.append((a, a + 2, a + 3, a + 1))
    shade_k = [0.90 + 0.12 * math.sin(t * 5.0 - i * 0.6 + 1.0) for i in range(n)]
    cols = [tuple(c * k for c in color) for k in shade_k]
    return Builder().add(V, F, lambda nrm, cen, i: cols[i], double=True).mesh()


# ---------------------------------------------------------------- units
def _team(side_main, side_dark, side_light, side_deep):
    return {"main": side_main, "dark": side_dark, "light": side_light, "deep": side_deep}


def palette(side) -> dict:
    return K.HUMAN if side in (1, Side.HUMAN) else K.AI


SKIN = (240, 196, 156)
TROUSER = (54, 58, 80)
BOOT = (46, 38, 36)
METAL = (92, 98, 116)
DARK = (40, 42, 52)


def _soldier(b: Builder, P, torso_w=0.27, vest=None):
    for sy in (-0.07, 0.07):                                            # boots and legs
        b.add(*box_vf(0.025, sy, 0.0, 0.17, 0.095, 0.06), BOOT)
        b.add(*box_vf(0.0, sy, 0.06, 0.095, 0.095, 0.17), TROUSER)
    main = vest or P["main"]
    b.add(*taper_vf(0, 0, 0.22, 0.095, torso_w / 2, 0.085, torso_w / 2 + 0.01, 0.25), _jit(main, 0.04, 2))
    b.add(*box_vf(0, 0, 0.215, 0.2, torso_w + 0.01, 0.04), (66, 54, 44))     # belt
    b.add(*box_vf(0, 0, 0.455, 0.17, torso_w + 0.05, 0.05), P["light"])      # shoulders
    for sy in (-1, 1):                                                  # arms and hands
        b.add(*box_vf(0.02, sy * (torso_w / 2 + 0.06), 0.27, 0.08, 0.075, 0.23), P["dark"])
        b.add(*box_vf(0.05, sy * (torso_w / 2 + 0.06), 0.235, 0.07, 0.07, 0.05), SKIN)
    b.add(*ellipsoid_vf(0, 0, 0.60, 0.135, 0.135, 0.145, 8, 3, 0.0), SKIN)  # head
    for sy in (-0.05, 0.05):
        b.add(*box_vf(0.125, sy, 0.62, 0.025, 0.03, 0.04), (36, 32, 40))


@obj_override(lambda kind, side: ([kind], side))
def soldier(kind: str, side: int) -> Mesh:
    P = palette(side)
    b = Builder()
    if kind == "sniper":
        _soldier(b, P, 0.25)
        b.add(*frustum_vf(0, 0, 0.71, 0.26, 0.26, 0.025, 10, cap_top=True, cap_bottom=True), P["dark"])     # wide brim
        b.add(*frustum_vf(0, 0, 0.72, 0.13, 0.10, 0.10, 8, cap_top=True), P["main"])
        b.add(*taper_vf(0.07, 0, 0.445, 0.05, 0.14, 0.05, 0.14, 0.06), P["light"])                             # scarf
        rifle = xf(box_vf(0.25, 0, 0.0, 0.78, 0.04, 0.05)[0], ry=-0.22, t=(0.04, -0.14, 0.30))
        b.add(rifle, box_vf(0, 0, 0, 1, 1, 1)[1], DARK)
        b.add(xf(box_vf(0.22, 0, 0.05, 0.22, 0.05, 0.05)[0], ry=-0.22, t=(0.04, -0.14, 0.33)), box_vf(0, 0, 0, 1, 1, 1)[1], METAL)
    elif kind == "scout":
        _soldier(b, P, 0.24)
        b.add(*ellipsoid_vf(0, 0, 0.66, 0.15, 0.15, 0.10, 8, 2, zmin=0.0), P["main"])                        # cap
        b.add(*box_vf(0.14, 0, 0.665, 0.1, 0.2, 0.025), P["dark"])
        b.add(*box_vf(0.14, 0, 0.62, 0.05, 0.22, 0.05), (150, 226, 246))                                        # goggles
        b.add(*box_vf(-0.15, 0, 0.23, 0.12, 0.2, 0.24), (198, 164, 112))                                        # backpack
        b.add(*box_vf(-0.22, -0.06, 0.45, 0.02, 0.02, 0.30), METAL)                                             # antenna
        b.add(*box_vf(-0.22, -0.06, 0.74, 0.04, 0.04, 0.04), (255, 96, 90))
        b.add(*taper_vf(0.04, 0, 0.445, 0.05, 0.13, 0.05, 0.13, 0.06), P["light"])
    elif kind == "miner":
        _soldier(b, P, 0.3, vest=(250, 150, 36))
        b.add(*box_vf(0.1, 0, 0.30, 0.025, 0.3, 0.035), (250, 250, 232))                                        # reflective stripes
        b.add(*box_vf(0.1, 0, 0.38, 0.025, 0.3, 0.035), (250, 250, 232))
        b.add(*ellipsoid_vf(0, 0, 0.66, 0.16, 0.16, 0.12, 8, 2, zmin=0.0), (255, 214, 62))                      # hard hat
        b.add(*frustum_vf(0, 0, 0.665, 0.21, 0.21, 0.02, 9, cap_top=True), (240, 196, 50))
        b.add(*box_vf(0.15, 0, 0.72, 0.04, 0.05, 0.04), (255, 252, 214))                                        # lamp
        b.add(*box_vf(0.06, 0.21, 0.20, 0.04, 0.04, 0.62), (122, 84, 50))                                   # pickaxe
        b.add(*box_vf(0.06, 0.21, 0.78, 0.34, 0.045, 0.06), METAL)
    return b.mesh()


@obj_override(lambda side: (['tank'], side))
def tank(side: int) -> Mesh:
    P = palette(side)
    b = Builder()
    for sy in (-1, 1):                                                  # tracks with wheels
        b.add(*box_vf(0, sy * 0.30, 0.0, 0.84, 0.17, 0.17), (52, 54, 62))
        b.add(*taper_vf(0, sy * 0.30, 0.17, 0.42, 0.085, 0.36, 0.085, 0.045), (70, 72, 82))
        for k in range(4):
            b.add(*box_vf(-0.29 + 0.195 * k, sy * 0.39, 0.03, 0.14, 0.03, 0.12), (84, 86, 98))
    b.add(*taper_vf(0, 0, 0.12, 0.40, 0.25, 0.34, 0.22, 0.17, ox=-0.02), _jit(P["main"], 0.05, 3))          # hull
    b.add(*taper_vf(0.30, 0, 0.17, 0.16, 0.2, 0.05, 0.19, 0.08, ox=0.02), P["light"])                      # glacis plate
    b.add(*box_vf(-0.30, 0, 0.29, 0.2, 0.3, 0.05), P["dark"])                                              # engine deck
    b.add(*frustum_vf(0.02, 0, 0.29, 0.21, 0.16, 0.14, 8, rot=0.39, cap_top=True), _jit(P["light"], 0.05, 4))   # turret
    b.add(*frustum_vf(0.02, 0, 0.43, 0.08, 0.06, 0.04, 6, cap_top=True), P["dark"])                       # hatch
    b.add(*cylx_vf(0.12, 0.74, 0.0, 0.38, 0.045, 0.04, 6), (70, 74, 90))                                    # barrel
    b.add(*cylx_vf(0.70, 0.78, 0.0, 0.38, 0.06, 0.06, 6), DARK)                                             # muzzle
    b.add(*box_vf(-0.1, 0.12, 0.43, 0.02, 0.02, 0.26), METAL)                                               # antenna
    return b.mesh()


@obj_override(lambda side: (['helicopter'], side))
def helicopter(side: int) -> Mesh:
    """The Bomber hovering: built with its skids at z = 0; the renderer lifts it. Rotors are separate (rotor_mesh)."""
    P = palette(side)
    b = Builder()
    z = 0.30
    belly = _scale(P["dark"], 0.8)

    def col(n, cen, i):
        return belly if n[2] < -0.35 else _jit(P["main"], 0.05, 5)(n, cen, i)

    b.add(*ellipsoid_vf(0.0, 0, z + 0.2, 0.44, 0.21, 0.21, 10, 3, 0.0), col)                              # fuselage
    b.add(*ellipsoid_vf(0.22, 0, z + 0.27, 0.24, 0.17, 0.15, 8, 3, 0.0), (160, 226, 246))                 # canopy
    b.add(*cylx_vf(-0.30, -1.08, 0.0, z + 0.26, 0.085, 0.045, 6), _scale(P["dark"], 1.05))               # tail boom
    b.add(*box_vf(-1.02, 0, z + 0.26, 0.14, 0.03, 0.26), P["main"])                                        # fin
    b.add(*box_vf(-0.98, 0, z + 0.30, 0.1, 0.30, 0.025), P["dark"])                                        # stabiliser
    for sy in (-1, 1):                                                                                      # skids and struts
        b.add(*box_vf(0.05, sy * 0.21, 0.0, 0.78, 0.045, 0.04), DARK)
        b.add(*box_vf(0.22, sy * 0.19, 0.04, 0.04, 0.04, z + 0.05), DARK)
        b.add(*box_vf(-0.14, sy * 0.19, 0.04, 0.04, 0.04, z + 0.05), DARK)
        b.add(*box_vf(0.2, sy * 0.27, z + 0.12, 0.34, 0.07, 0.07), (62, 66, 80))                          # missile pods
        b.add(*box_vf(0.38, sy * 0.27, z + 0.13, 0.05, 0.075, 0.075), (255, 110, 90))
    b.add(*frustum_vf(0.0, 0, z + 0.4, 0.05, 0.04, 0.1, 6, cap_top=True), DARK)                           # mast
    return b.mesh()


def rotor_mesh(angle: float) -> Mesh:
    b = Builder()
    for k in range(2):
        a = angle + k * math.pi / 2
        V, F = box_vf(0, 0, 0.0, 1.5, 0.075, 0.018)
        b.add(xf(V, rz=a, t=(0.0, 0.0, 0.0)), F, (40, 44, 58))
        V, F = box_vf(0, 0, 0.0, 1.5, 0.03, 0.02)
        b.add(xf(V, rz=a, t=(0.0, 0.0, 0.012)), F, (150, 156, 176))
    b.add(*frustum_vf(0, 0, -0.01, 0.06, 0.04, 0.04, 6, cap_top=True), (70, 76, 96))
    return b.mesh()


def tail_rotor_mesh(angle: float) -> Mesh:
    b = Builder()
    for k in range(2):
        V, F = box_vf(0, 0, -0.17, 0.02, 0.04, 0.34)
        b.add(xf(V, rx=angle + k * math.pi / 2), F, (60, 64, 80))
    return b.mesh()


UNIT_KINDS = {"TANK": "tank", "SNIPER": "sniper", "SCOUT": "scout", "MINER": "miner", "BOMBER": "bomber"}
UNIT_TOP = {"tank": 0.58, "sniper": 0.86, "scout": 0.82, "miner": 0.86, "bomber": 0.72}   # height of the HP bar anchor above the feet
UNIT_LIFT = {"bomber": 0.78}                                                                   # hovering height of the Bomber


def unit_mesh(kind: str, side: int) -> Mesh:
    if kind == "tank":
        return tank(side)
    if kind == "bomber":
        return helicopter(side)
    return soldier(kind, side)
