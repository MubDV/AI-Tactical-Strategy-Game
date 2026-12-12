"""Low-poly 3D models, built from code (no model files): trees, bushes, boulders, cabins, the five units.

A model is a `Mesh`: vertices (n, 3) in tiles (x East, y North, z up, built facing East), faces (m, 4) as vertex indices
(a triangle repeats its last index), one base colour per face and a flag for faces that show both sides. Faces are flat
shaded by the renderer (scene3d.py), which is what gives the chunky low-poly look.
"""
from __future__ import annotations

import math
import random
from functools import lru_cache
from typing import Callable, List, Sequence, Tuple, Union

import numpy as np

from tactical_game.domain import Side

from .. import constants as K
from . import objmodel as _obj
from ..gfx import hash01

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
def ico_vf(subdiv: int = 1):
    """An icosphere (unit radius): 20 triangles, or 80 with one subdivision. The base of the rocks."""
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [tuple(np.array(v, dtype=np.float64) / np.linalg.norm(v)) for v in V]
    for _ in range(subdiv):
        cache, NF = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (np.array(V[a]) + np.array(V[b])) / 2
                V.append(tuple(m / np.linalg.norm(m)))
                cache[k] = len(V) - 1
            return cache[k]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = NF
    return np.array(V), F


def rock_vf(cx, cy, cz, rx, ry, rz, seed=0, rough=0.16, flat=0.55, subdiv=1):
    """A chunky faceted rock: an icosphere pushed about at random, with the bottom flattened (so it sits on the ground)."""
    V, F = ico_vf(subdiv)
    k = np.array([1.0 + rough * (hash01(int(round(v[0] * 40)), int(round(v[1] * 40)) + int(round(v[2] * 40)) * 97, seed) - 0.5) * 2 for v in V])
    V = V * k[:, None] * np.array([rx, ry, rz])
    V[:, 2] = np.maximum(V[:, 2], -flat * rz)
    return V + np.array([cx, cy, cz]), F


def chunk_vf(cx, cy, cz, rx, ry, rz, seed=0, cuts=9, flat=0.55):
    """A boulder made the way a sculptor blocks one out: a rounded lump with flat planes cut into it, so it has a few big facets."""
    V, F = ico_vf(1)
    V = V.copy()
    rnd = random.Random(seed * 7919 + 13)
    for _ in range(cuts):
        d = np.array([rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-0.35, 1.0)])
        d /= np.linalg.norm(d)
        h = rnd.uniform(0.60, 0.80)
        V -= np.maximum(0.0, V @ d - h)[:, None] * d
    V = V * np.array([rx, ry, rz])
    V[:, 2] = np.maximum(V[:, 2], -flat * rz)
    return V + np.array([cx, cy, cz]), F


def _foliage(base, seed, top=0.28, spread=0.08):
    """Leaf colour: lighter where the face points up, darker underneath, a little random from face to face."""
    def f(n, cen, i):
        k = 0.80 + top * max(0.0, float(n[2])) + 0.10 * float(n[0] * 0.5 + n[1] * 0.3) + (hash01(i, seed, 3) - 0.5) * 2 * spread
        return (min(255.0, base[0] * k), min(255.0, base[1] * k), min(255.0, base[2] * k))
    return f


@obj_override(lambda v=0: ([f'pine_{v}', 'pine'], 1))
def pine(variant: int = 0) -> Mesh:
    """A stacked pine like the reference: four drooping tiers with a scalloped hem, a darker band under each, a brown trunk."""
    b = Builder()
    trunk = (112, 74, 44)
    b.add(*frustum_vf(0, 0, 0, 0.07, 0.055, 0.30, 6, cap_top=True), _jit(trunk, 0.08, variant))
    tiers = [(0.10, 0.37, 0.32), (0.26, 0.31, 0.28), (0.40, 0.24, 0.27), (0.54, 0.17, 0.33)]
    green = (60, 130, 66)
    lobes = 7
    for t, (z0, r, h) in enumerate(tiers):
        g = _scale(green, 0.94 + 0.06 * ((variant + t) % 3) / 2 + 0.03 * t)
        rot = 0.35 * t + 0.4 * variant
        V, F = [], []
        for i in range(2 * lobes):                                   # hem: lobes alternate between out-and-low and in-and-high
            a = rot + math.tau * i / (2 * lobes)
            out = i % 2 == 0
            rr = r * (1.0 if out else 0.84)
            V.append((rr * math.cos(a), rr * math.sin(a), z0 + (0.0 if out else 0.045)))
        for i in range(2 * lobes):                                   # the top edge of the band, a bit inside
            a = rot + math.tau * i / (2 * lobes)
            rr = r * 0.90
            V.append((rr * math.cos(a), rr * math.sin(a), z0 + 0.09))
        V.append((0, 0, z0 + h))
        n = 2 * lobes
        for i in range(n):
            j = (i + 1) % n
            F.append((i, j, n + j, n + i))                           # the band
        top = []
        for i in range(n):
            top.append((n + i, n + (i + 1) % n, 2 * n))              # the cone above the band
        b.add(V, F, lambda nr, cen, i, g=g, s=variant * 7 + t: tuple(c * (0.72 + 0.06 * hash01(i, s, 5)) for c in g), centre=(0, 0, z0 - 0.2))
        b.add(V, top, _foliage(g, variant * 11 + t, 0.30, 0.06), centre=(0, 0, z0 - 0.2))
    return b.mesh()


@obj_override(lambda v=0: ([f'round_tree_{v}', 'round_tree'], 1))
def round_tree(variant: int = 0) -> Mesh:
    b = Builder()
    b.add(*frustum_vf(0, 0, 0, 0.10, 0.07, 0.46, 6, cap_top=True), _jit((112, 78, 48), 0.08, variant))
    b.add(*frustum_vf(0.05, 0.02, 0.28, 0.035, 0.02, 0.28, 5, cap_top=True), _jit((104, 72, 44), 0.08, variant + 4))
    leaf = (92, 168, 58)
    for k, (x, y, z, rr) in enumerate(((0.0, 0.0, 0.66, 0.40), (0.20, 0.08, 0.92, 0.30), (-0.2, -0.1, 0.84, 0.28), (0.04, -0.2, 0.98, 0.22))):
        V, F = rock_vf(x, y, z, rr, rr, rr * 0.88, seed=variant * 5 + k, rough=0.10, flat=0.7, subdiv=1 if k == 0 else 0)
        b.add(V, F, _foliage(_scale(leaf, 0.96 + 0.05 * k), variant + k, 0.34, 0.06), centre=(x, y, z))
    return b.mesh()


@obj_override(lambda v=0: ([f'bush_{v}', 'bush'], 1))
def bush(variant: int = 0) -> Mesh:
    b = Builder()
    leaf = (66, 142, 60)
    for k, (x, y, rr) in enumerate(((0.0, 0.0, 0.23), (0.14, 0.10, 0.16), (-0.12, 0.12, 0.14))):
        V, F = rock_vf(x, y, rr * 0.55, rr, rr, rr * 0.82, seed=variant * 3 + k, rough=0.12, flat=0.55, subdiv=0 if k else 1)
        b.add(V, F, _foliage(_scale(leaf, 1.0 + 0.08 * k), variant + k, 0.38, 0.07), centre=(x, y, rr * 0.55))
    for i in range(2):
        a = 2.4 * i + variant
        b.add(*box_vf(0.17 * math.cos(a), 0.15 * math.sin(a), 0.15 + 0.03 * i, 0.035, 0.035, 0.035), (232, 74, 86))
    return b.mesh()


@obj_override(lambda v=0, moss=True: ([f"boulder_{'moss' if moss else 'plain'}_{v}", f"boulder_{'moss' if moss else 'plain'}", 'boulder' if moss else 'boulder_plain'], 1))
def boulder(variant: int = 0, moss: bool = True) -> Mesh:
    """A big faceted grey rock like the reference: a few large planes, lighter on top, with a grass cap when `moss`."""
    b = Builder()
    stone, cap = (172, 168, 166), (112, 170, 66)
    V, F = chunk_vf(0, 0, 0.30, 0.54, 0.49, 0.50, seed=variant * 13 + 2)

    def col(n, cen, i):
        if moss and n[2] > 0.70 and cen[2] > 0.5:
            return _scale(cap, 0.92 + 0.14 * hash01(i, variant, 9))
        key = (int(round(n[0] * 3)), int(round(n[1] * 3)), int(round(n[2] * 3)))                 # coplanar faces share one colour
        k = 0.84 + 0.18 * max(0.0, float(n[2])) + 0.05 * float(n[0]) + (hash01(key[0] + 7, key[1] + 11, variant * 31 + key[2]) - 0.5) * 0.14
        return (stone[0] * k, stone[1] * k * 0.99, stone[2] * k * 0.98)

    b.add(V, F, col, centre=(0, 0, 0.25))
    return b.mesh()


@obj_override(lambda v=0: ([f'pebble_{v}', 'pebble'], 1))
def pebble(variant: int = 0) -> Mesh:
    b = Builder()
    stone = (156, 152, 154)
    V, F = rock_vf(0, 0, 0.0, 0.12, 0.095, 0.075, seed=variant + 30, rough=0.12, flat=0.0, subdiv=0)
    b.add(V, F, _foliage(stone, variant, 0.30, 0.08), centre=(0, 0, 0.0))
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
def _wall_vf(p0, p1, z0, z1, nx, nz):
    """A vertical wall strip from (x, y) p0 to p1, cut into nx by nz blocks (so every block can have its own colour)."""
    V, F = [], []
    for j in range(nz + 1):
        for i in range(nx + 1):
            t = i / nx
            V.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, z0 + (z1 - z0) * j / nz))
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            F.append((a, a + 1, a + nx + 2, a + nx + 1))
    return V, F


@obj_override(lambda side: (['house'], side))
def house(side: int) -> Mesh:
    """The cabin from the reference: a stone base of separate blocks, plaster between timber framing, a plank roof with swept
    eaves and a little porch roof over the door. The door is on the East side (rotate it for the other team)."""
    b = Builder()
    stone, plaster, wood, plank = (158, 154, 152), (236, 220, 184), (112, 72, 44), (150, 100, 58)
    hx, hy, bz, wz = 0.43, 0.35, 0.13, 0.33                          # half sizes of the walls, top of the stone base, wall height
    ctr = (0.0, 0.0, 0.2)

    # --- the stone base: blocks of slightly different greys on every side
    bx, by = hx + 0.04, hy + 0.04
    for k, (p0, p1, nx) in enumerate((((-bx, -by), (bx, -by), 6), ((bx, -by), (bx, by), 5), ((bx, by), (-bx, by), 6), ((-bx, by), (-bx, -by), 5))):
        V, F = _wall_vf(p0, p1, 0.0, bz, nx, 1)
        b.add(V, F, lambda n, cen, i, k=k: _scale(stone, 0.80 + 0.32 * hash01(i, k, 41)), centre=ctr)
    b.add([(-bx, -by, bz), (bx, -by, bz), (bx, by, bz), (-bx, by, bz)], [(0, 1, 2, 3)], _scale(stone, 1.12), centre=(0, 0, 0.0))
    det = lambda *a, **k: b.add(*a, bias=k.pop('bias', 0.14), **k)
    # --- plaster walls and the timber frame over them
    b.add(*box_vf(0, 0, bz, 2 * hx, 2 * hy, wz), _jit(plaster, 0.05, 2))
    for sx in (-1, 1):
        for sy in (-1, 1):
            det(*box_vf(sx * hx, sy * hy, bz, 0.075, 0.075, wz + 0.03), _jit(wood, 0.08, 3))
    for sy in (-1, 1):
        det(*box_vf(0.0, sy * hy, bz, 0.07, 0.07, wz), _jit(wood, 0.08, 4))                       # middle posts on the long sides
        det(*box_vf(0.0, sy * hy, bz + wz - 0.04, 2 * hx + 0.04, 0.07, 0.05), _jit(wood, 0.08, 5))     # top rails
        det(*box_vf(0.0, sy * hy, bz, 2 * hx + 0.04, 0.07, 0.04), _jit(wood, 0.08, 6))                 # bottom rails
    for sx in (-1, 1):
        det(*box_vf(sx * hx, 0.0, bz + wz - 0.04, 0.07, 2 * hy + 0.04, 0.05), _jit(wood, 0.08, 7))
    # --- the roof: planks running down each slope, swept up at the eaves, overhanging the walls
    z0 = bz + wz + 0.035
    ox, oy = hx + 0.12, hy + 0.14
    rise = 0.27
    nplank = 9
    rows = [(oy, z0 - 0.025), (oy * 0.72, z0 + 0.025), (oy * 0.40, z0 + rise * 0.55), (0.0, z0 + rise)]     # (distance from the ridge, height)
    for side_y in (-1, 1):
        V, F, C = [], [], []
        for r, (d, zz) in enumerate(rows):
            for i in range(nplank + 1):
                V.append((-ox + 2 * ox * i / nplank, side_y * d, zz))
        for r in range(len(rows) - 1):
            for i in range(nplank):
                a = r * (nplank + 1) + i
                F.append((a, a + 1, a + nplank + 2, a + nplank + 1))
        det(V, F, lambda n, cen, i: _scale(plank, 0.80 + 0.30 * hash01(i % nplank, (i // nplank) + 1, 51) + (0.06 if (i % nplank) % 2 else 0.0)),
              centre=(0, 0, z0 - 0.2))
    gy = oy * 0.72
    zz = z0 - 0.04
    for gx, flip in ((hx, 1), (-hx, -1)):                                                              # the plaster gable under the roof
        Vg = [(gx, -hy, zz), (gx, hy, zz), (gx, hy, z0 + 0.0), (gx, oy * 0.40, z0 + rise * 0.55 - 0.035), (gx, 0.0, z0 + rise - 0.035),
              (gx, -oy * 0.40, z0 + rise * 0.55 - 0.035), (gx, -hy, z0 + 0.0)]
        det(Vg, [(0, 1, 2, 6), (6, 2, 3, 5), (5, 3, 4)], _jit(_scale(plaster, 0.96), 0.04, 8), centre=(0, 0, z0 - 0.2))
    det(*box_vf(0, 0, z0 + rise - 0.015, 2 * ox + 0.02, 0.06, 0.04), _scale(wood, 0.85))             # ridge
    prof = [(-oy, z0 - 0.025), (-oy * 0.72, z0 + 0.025), (-oy * 0.40, z0 + rise * 0.55), (0.0, z0 + rise),
            (oy * 0.40, z0 + rise * 0.55), (oy * 0.72, z0 + 0.025), (oy, z0 - 0.025)]
    for gx in (-ox, ox):                                                                                # the board along the edge of each gable
        Vb = [(gx, y, z + 0.012) for y, z in prof] + [(gx, y, z - 0.05) for y, z in prof]
        det(Vb, [(i, i + 1, i + 8, i + 7) for i in range(6)], lambda n, cen, i: _scale(wood, 0.82), double=True)
    # --- the door and its porch roof (East side)
    X = hx + 0.002
    det(*box_vf(X + 0.015, 0.0, bz, 0.04, 0.27, 0.27), _scale(wood, 0.90))                            # frame
    det(*box_vf(X + 0.030, 0.0, bz, 0.03, 0.20, 0.24), (150, 100, 62))                                # door
    det(*box_vf(X + 0.048, 0.055, bz + 0.11, 0.015, 0.03, 0.03), (210, 180, 90))                      # handle
    for sy in (-1, 1):
        det(*box_vf(X + 0.17, sy * 0.15, bz, 0.04, 0.04, 0.25), _scale(wood, 0.95))                   # porch posts
    det([(X, -0.21, bz + 0.31), (X, 0.21, bz + 0.31), (X + 0.27, 0.21, bz + 0.25), (X + 0.27, -0.21, bz + 0.25)], [(0, 1, 2, 3)],
      lambda n, cen, i: _scale(plank, 1.0), double=True)
    det(*box_vf(X + 0.27, 0.0, bz + 0.235, 0.025, 0.44, 0.04), _scale(wood, 0.9))
    # --- windows: a frame, a dark pane with a bar, a sill
    def window(cx, cy, along_x):
        sx, sy = (0.03, 0.16) if along_x else (0.16, 0.03)
        ex, ey = (0.012, 0.0) if along_x else (0.0, 0.012)
        det(*box_vf(cx, cy, bz + 0.10, sx + 0.03, sy + 0.03, 0.18), _scale(wood, 0.92))
        det(*box_vf(cx + ex, cy + ey * (1 if cy > 0 else -1), bz + 0.115, sx, sy, 0.14), (72, 66, 70))
        det(*box_vf(cx + ex, cy + ey * (1 if cy > 0 else -1), bz + 0.18, sx * 1.2 if not along_x else sx, sy * 1.2 if along_x else sy, 0.012), _scale(wood, 0.9))
        det(*box_vf(cx + 1.6 * ex, cy + 1.6 * ey * (1 if cy > 0 else -1), bz + 0.085, sx + 0.05 if not along_x else 0.05, sy + 0.05 if along_x else 0.05, 0.025), _scale(stone, 1.1))
    window(hx + 0.002, 0.28, True)
    window(hx + 0.002, -0.28, True)
    window(-0.20, hy + 0.002, False)
    window(0.20, -hy - 0.002, False)
    for k in range(4):                                              # a few stepping stones to the door
        det(*box_vf(hx + 0.38 + 0.13 * k, 0.035 * (-1) ** k, 0.0, 0.10, 0.09, 0.022), _jit(stone, 0.14, k + 5))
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


def _limb(b, p0, p1, w, color, cuff=None, hand=None):
    """A square-section arm or leg from point p0 to p1 (a cuff band and a hand block at the end if asked)."""
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(d[2], math.hypot(d[0], d[1]))
    mid = (p0 + p1) / 2
    V, F = box_vf(0, 0, -w / 2, L + w * 0.6, w, w)
    b.add(xf(V, ry=-pitch, rz=yaw, t=mid), F, color, centre=mid)
    if cuff is not None:
        V, F = box_vf(0, 0, -w / 2 - 0.008, w * 0.5, w + 0.016, w + 0.016)
        e = p1 - d / max(L, 1e-9) * w * 0.35
        b.add(xf(V, ry=-pitch, rz=yaw, t=e), F, cuff, centre=e)
    if hand is not None:
        V, F = box_vf(0, 0, -w * 0.5, w * 0.95, w * 0.95, w * 0.95)
        h = p1 + d / max(L, 1e-9) * w * 0.3
        b.add(xf(V, ry=-pitch, rz=yaw, t=h), F, hand, centre=h)


def _drill_gun(b, P, y=0.0, z=0.30, x0=0.13):
    """The miner's mechanical drill: grey rear block with glowing cyan strips, a team-coloured gearbox with two gear discs and a
    saw-toothed cone bit that points along +x."""
    GREY, GREY_L, GREY_D = (112, 118, 132), (168, 174, 188), (62, 66, 78)
    CYAN = (120, 246, 255)
    b.add(*box_vf(x0 + 0.04, y, z - 0.05, 0.09, 0.12, 0.11), GREY)                                         # rear block
    b.add(*box_vf(x0 + 0.05, y, z - 0.135, 0.045, 0.05, 0.09), GREY_D)                                     # pistol grip
    b.add(*box_vf(x0 + 0.15, y, z - 0.07, 0.15, 0.17, 0.14), _jit(P["main"], 0.03, 5))                     # gearbox (team colour)
    b.add(*box_vf(x0 + 0.15, y, z + 0.07, 0.17, 0.15, 0.04), GREY_L)                                       # top housing
    b.add(*box_vf(x0 + 0.15, y, z + 0.11, 0.11, 0.1, 0.02), GREY)
    for sy in (-1, 1):
        b.add(*box_vf(x0 + 0.15, y + sy * 0.0775, z + 0.075, 0.12, 0.012, 0.03), CYAN, emissive=True, bias=0.02)   # light strips
        V, F = frustum_vf(0, 0, 0, 0.052, 0.052, 0.02, 8, cap_top=True, cap_bottom=True)
        b.add(xf(V, rx=math.pi / 2 * sy, t=(x0 + 0.15, y + sy * 0.085, z - 0.0)), F, GREY_D, centre=(x0 + 0.15, y, z))   # gear disc
        V, F = frustum_vf(0, 0, 0, 0.026, 0.026, 0.012, 6, cap_top=True)
        b.add(xf(V, rx=math.pi / 2 * sy, t=(x0 + 0.15, y + sy * 0.1, z - 0.0)), F, GREY_L, centre=(x0 + 0.15, y, z))
    b.add(*cylx_vf(x0 + 0.225, x0 + 0.27, y, z - 0.005, 0.085, 0.085, 8), GREY_D)                         # collar
    b.add(*cylx_vf(x0 + 0.245, x0 + 0.265, y, z - 0.005, 0.088, 0.088, 8), CYAN, emissive=True)            # glow ring on the collar
    for k in range(5):                                                                                       # saw-tooth cone bit
        xa = x0 + 0.27 + 0.06 * k
        t0, t1 = 1 - k / 5.2, 1 - (k + 1) / 5.2
        V, F = cylx_vf(0.0, 0.06, 0.0, 0.0, 0.078 * t0, 0.078 * t1 * 0.62, 6)
        b.add(xf(V, rx=0.5 * k, t=(xa, y, z - 0.005)), F, GREY_L if k % 2 == 0 else (92, 98, 114), centre=(xa + 0.03, y, z))


def _miner(b: Builder, P):
    CLOTH, CLOTH_L, CLOTH_D = (146, 108, 56), (172, 130, 70), (110, 80, 42)
    VEST, TROUSER_M, BOOT_M = (54, 46, 42), (46, 48, 56), (66, 50, 42)
    FACE, FACE_D, HAND = (226, 162, 124), (92, 72, 66), (212, 138, 108)
    for sy in (-0.078, 0.078):                                                                              # big boots and short legs
        b.add(*box_vf(0.035, sy, 0.0, 0.215, 0.12, 0.1), _jit(BOOT_M, 0.05, 3))
        b.add(*box_vf(0.045, sy, 0.0, 0.23, 0.13, 0.025), (34, 28, 26))                                     # sole
        b.add(*box_vf(0.0, sy, 0.1, 0.1, 0.1, 0.14), TROUSER_M)
    b.add(*taper_vf(0, 0, 0.22, 0.105, 0.15, 0.1, 0.14, 0.24), _jit(CLOTH, 0.04, 2))                       # jacket
    b.add(*box_vf(0.075, 0, 0.235, 0.05, 0.17, 0.2), VEST)                                                  # vest showing in the front
    for sy in (-1, 1):
        b.add(*box_vf(0.085, sy * 0.115, 0.25, 0.04, 0.085, 0.07), CLOTH_L)                                 # chest pockets... lower
        b.add(*box_vf(0.085, sy * 0.115, 0.34, 0.04, 0.085, 0.07), CLOTH_L)
        b.add(*box_vf(0.075, sy * 0.075, 0.385, 0.05, 0.05, 0.07), CLOTH_L)                                 # open lapels
    b.add(*box_vf(0.0, 0, 0.215, 0.215, 0.3, 0.035), (44, 36, 32))                                         # belt
    b.add(*box_vf(0.108, 0, 0.218, 0.02, 0.05, 0.03), (230, 188, 70))                                      # buckle
    b.add(*box_vf(0.0, 0, 0.45, 0.19, 0.31, 0.04), CLOTH_L)                                                # shoulders / collar
    b.add(*box_vf(-0.095, 0, 0.26, 0.07, 0.17, 0.17), (96, 74, 52))                                        # small pack on his back
    for sy in (-1, 1):                                                                                       # arms holding the drill
        sh = (0.0, sy * 0.178, 0.415)
        el = (0.03, sy * 0.2, 0.285)
        ha = (0.17, -0.09, 0.275) if sy < 0 else (0.29, 0.098, 0.30)
        _limb(b, sh, el, 0.09, _jit(CLOTH, 0.05, 6 + int(sy)))
        _limb(b, el, ha, 0.085, _jit(CLOTH, 0.05, 9 + int(sy)), cuff=CLOTH_D, hand=HAND)
    b.add(*ellipsoid_vf(0, 0, 0.575, 0.158, 0.175, 0.155, 10, 4), FACE)                                     # big head
    for sy in (-1, 1):
        b.add(*ellipsoid_vf(0, sy * 0.172, 0.57, 0.03, 0.025, 0.045, 6, 2), FACE)                           # ears
        b.add(*box_vf(0.136, sy * 0.066, 0.575, 0.016, 0.042, 0.05), (248, 246, 238))                       # eyes: white
        b.add(*box_vf(0.143, sy * 0.062, 0.581, 0.012, 0.024, 0.034), (46, 30, 24))                         # pupil, looking at the front
        b.add(*box_vf(0.132, sy * 0.07, 0.627, 0.022, 0.066, 0.016), (60, 42, 34))                           # thick eyebrows
    b.add(*ellipsoid_vf(0.02, 0, 0.48, 0.1, 0.14, 0.095, 10, 3), FACE)                                       # round full jaw and chin
    b.add(*ellipsoid_vf(0.158, 0, 0.55, 0.04, 0.046, 0.038, 6, 2), (234, 140, 114))                        # round nose
    MOU = (74, 50, 36)
    b.add(*box_vf(0.148, 0, 0.49, 0.03, 0.05, 0.03), MOU)                                                   # bushy moustache, centre
    for sy in (-1, 1):
        V, F = ellipsoid_vf(0, 0, 0, 0.04, 0.065, 0.03, 6, 2)
        b.add(xf(V, rx=sy * 0.32, t=(0.136, sy * 0.062, 0.483)), F, _jit(MOU, 0.08, 5 + sy))                  # the two wings, drooping
        b.add(*box_vf(0.112, sy * 0.113, 0.463, 0.022, 0.03, 0.04), MOU)                                     # curled tips
    HAT, HAT_D = (156, 114, 58), (116, 82, 40)
    hz = -0.005                                                                                              # the hat sits snug on the head
    ry = 0.188 / 0.172
    b.add(*ellipsoid_vf(0, 0, 0.665 + hz, 0.172, 0.188, 0.15, 10, 3, zmin=0.0), _jit(HAT, 0.04, 4))           # hard hat
    b.add(*frustum_vf(0, 0, 0.665 + hz, 0.177, 0.177, 0.032, 10, sy=ry, cap_top=False), P["main"])             # team-colour band
    b.add(*frustum_vf(0, 0, 0.66 + hz, 0.2, 0.2, 0.018, 10, sy=ry, cap_top=True, cap_bottom=True), HAT_D)      # brim
    b.add(*box_vf(-0.01, 0, 0.8 + hz, 0.2, 0.045, 0.025), HAT_D)                                              # ridge on top, sunk into the dome
    b.add(*box_vf(0.17, 0, 0.69 + hz, 0.05, 0.085, 0.085), (206, 150, 52))                                    # lamp housing, bolted on the band
    b.add(*cylx_vf(0.19, 0.205, 0, 0.7325 + hz, 0.034, 0.034, 6), (255, 190, 70), emissive=True)             # lamp glass
    _drill_gun(b, P, 0.0, 0.30, 0.13)


def _camo(a, b_, c, seed):
    """Camouflage: each face picks one of three greens."""
    def f(n, cen, i):
        h = hash01(i, seed, 5)
        return a if h < 0.45 else (b_ if h < 0.78 else c)
    return f


def _trooper(b: Builder, P, kind: str):
    """The shared chibi soldier (camo helmet with a net, big eyes, camo jacket, tan chest rig, camo trousers, big tan boots) with the
    sniper's long rifle or the scout's pistol. The team colour is on the helmet band, the scarf or armband and the weapon."""
    CA, CB, CC = (104, 120, 70), (84, 100, 56), (138, 130, 84)
    TAN, TAN_D, BOOT_T = (194, 156, 90), (150, 118, 66), (156, 128, 84)
    FACE, HAND = (234, 166, 140), (226, 158, 132)
    for sy in (-0.078, 0.078):                                                                              # big boots and short legs
        b.add(*box_vf(0.035, sy, 0.0, 0.215, 0.12, 0.1), _jit(BOOT_T, 0.05, 3))
        b.add(*box_vf(0.045, sy, 0.0, 0.23, 0.13, 0.025), (70, 56, 40))
        b.add(*box_vf(0.0, sy, 0.1, 0.1, 0.1, 0.14), _camo(CA, CB, CC, 4))
    b.add(*taper_vf(0, 0, 0.22, 0.105, 0.15, 0.1, 0.14, 0.24), _camo(CA, CB, CC, 2))                        # camo jacket
    b.add(*box_vf(0.0, 0, 0.215, 0.215, 0.3, 0.035), (62, 52, 40))                                         # belt
    for k, yy in enumerate((-0.075, 0.0, 0.075)):
        b.add(*box_vf(0.108, yy, 0.255, 0.036, 0.056, 0.07), _jit(TAN, 0.05, 6 + k))                        # ammo pouches on the chest rig
    b.add(*box_vf(0.1, 0, 0.325, 0.03, 0.26, 0.022), TAN_D)                                                  # rig strap
    for sy in (-1, 1):
        b.add(*box_vf(0.02, sy * 0.085, 0.4, 0.05, 0.05, 0.07), TAN_D)                                      # shoulder straps
    b.add(*box_vf(0.0, 0, 0.45, 0.19, 0.31, 0.04), _camo(CA, CB, CC, 8))                                    # shoulders
    for sy in (-1, 1):
        _limb_sleeve = _camo(CA, CB, CC, 9 + int(sy))
        sh = (0.0, sy * 0.178, 0.415)
        if kind == "sniper":                                                                                  # rifle up at the shoulder, both hands on it
            el = (0.08, -0.215, 0.32) if sy < 0 else (0.17, 0.1, 0.335)
            ha = (0.25, -0.145, 0.355) if sy < 0 else (0.42, -0.115, 0.375)
        elif sy < 0:                                                                                          # the scout's gun arm is stretched out
            el = (0.1, -0.2, 0.34)
            ha = (0.27, -0.075, 0.37)
        else:                                                                                                 # the other hand rests on the hip
            el = (-0.02, 0.215, 0.295)
            ha = (0.07, 0.16, 0.235)
        _limb(b, sh, el, 0.09, _limb_sleeve)
        _limb(b, el, ha, 0.085, _limb_sleeve, cuff=TAN_D, hand=HAND)
    b.add(*ellipsoid_vf(0, 0, 0.575, 0.158, 0.175, 0.155, 10, 4), FACE)                                    # big head
    b.add(*ellipsoid_vf(0.02, 0, 0.48, 0.1, 0.14, 0.095, 10, 3), FACE)                                     # round jaw
    for sy in (-1, 1):
        b.add(*ellipsoid_vf(0, sy * 0.172, 0.57, 0.03, 0.025, 0.045, 6, 2), FACE)                           # ears
        b.add(*box_vf(0.134, sy * 0.066, 0.575, 0.016, 0.052, 0.06), (250, 248, 242))                       # big round-ish eyes
        b.add(*box_vf(0.142, sy * 0.06, 0.58, 0.012, 0.03, 0.04), (92, 56, 40))                             # brown irises
        b.add(*box_vf(0.146, sy * 0.06, 0.58, 0.008, 0.016, 0.022), (22, 16, 14))
        b.add(*box_vf(0.126, sy * 0.07, 0.636, 0.022, 0.07, 0.016), (64, 44, 36))                           # worried brows
    b.add(*ellipsoid_vf(0.158, 0, 0.55, 0.036, 0.04, 0.034, 6, 2), (238, 142, 120))                         # small round nose
    b.add(*box_vf(0.127, 0, 0.5, 0.012, 0.05, 0.01), (120, 62, 58))                                         # a flat unimpressed mouth
    HEL = _camo((96, 112, 64), (78, 92, 52), (122, 120, 78), 12)
    b.add(*ellipsoid_vf(0, 0, 0.7, 0.185, 0.2, 0.135, 10, 3, zmin=-0.4), HEL)                               # helmet with a camo net
    b.add(*frustum_vf(0, 0, 0.648, 0.2, 0.2, 0.014, 10, sy=1.08, cap_top=True, cap_bottom=True), (70, 84, 48))   # rim
    b.add(*frustum_vf(0, 0, 0.665, 0.178, 0.178, 0.026, 10, sy=1.08), P["main"])                            # team-colour helmet band
    for sy in (-1, 1):
        b.add(*box_vf(0.0, sy * 0.158, 0.55, 0.012, 0.012, 0.1), (60, 50, 40))                              # chin strap
    if kind == "sniper":
        b.add(*taper_vf(0.07, 0, 0.445, 0.055, 0.15, 0.055, 0.15, 0.065), P["main"])                        # team-colour scarf
        for k in range(3):                                                                                    # foliage stuck in the helmet net
            b.add(*box_vf(-0.08 + 0.07 * k, -0.07 + 0.07 * (k % 2), 0.82, 0.05, 0.03, 0.035), (60, 120, 46))
        b.add(*box_vf(0.11, 0, 0.255, 0.03, 0.3, 0.012), (56, 84, 40))
        # --- the sniper rifle, raised to the shoulder: wooden stock, steel receiver, scope with a team ring, long barrel, bipod
        Y, Z = -0.15, 0.12
        b.add(*box_vf(0.1, Y, 0.255 + Z, 0.16, 0.05, 0.1), (126, 80, 46))                                    # stock against the shoulder
        b.add(*box_vf(0.02, Y, 0.275 + Z, 0.05, 0.05, 0.075), (110, 70, 42))                                 # butt
        b.add(*box_vf(0.27, Y, 0.28 + Z, 0.2, 0.05, 0.07), (92, 98, 112))                                    # receiver
        b.add(*box_vf(0.25, Y, 0.225 + Z, 0.04, 0.035, 0.06), (80, 86, 100))                                 # magazine
        b.add(*cylx_vf(0.22, 0.4, Y, 0.358 + Z, 0.03, 0.03, 8), (76, 82, 96))                                # scope tube
        b.add(*cylx_vf(0.215, 0.24, Y, 0.358 + Z, 0.04, 0.04, 8), (150, 156, 170))
        b.add(*cylx_vf(0.38, 0.405, Y, 0.358 + Z, 0.04, 0.04, 8), (150, 156, 170))
        b.add(*cylx_vf(0.28, 0.31, Y, 0.358 + Z, 0.034, 0.034, 8), P["main"])                                # team-colour ring on the scope
        b.add(*box_vf(0.27, Y, 0.318 + Z, 0.03, 0.025, 0.03), (80, 86, 100))                                 # scope mount
        b.add(*cylx_vf(0.37, 0.78, Y, 0.292 + Z, 0.018, 0.014, 6), (76, 82, 96))                             # long barrel
        b.add(*cylx_vf(0.76, 0.8, Y, 0.292 + Z, 0.03, 0.03, 6), (60, 64, 76))                                # muzzle brake
        for sy in (-1, 1):
            V, F = box_vf(0, 0, -0.07, 0.012, 0.012, 0.07)
            b.add(xf(V, rx=sy * 0.5, t=(0.54, Y + sy * 0.012, 0.29 + Z)), F, (92, 98, 112), centre=(0.54, Y, 0.27 + Z))   # bipod legs
    else:                                                                                                     # scout
        b.add(*box_vf(0.1, 0, 0.64, 0.06, 0.28, 0.04), (150, 226, 246))                                      # goggles pushed up on the helmet
        b.add(*box_vf(0.11, 0, 0.675, 0.03, 0.29, 0.022), (60, 70, 44))                                      # goggle strap
        b.add(*box_vf(-0.14, 0, 0.23, 0.12, 0.22, 0.24), (186, 150, 92))                                     # radio backpack
        b.add(*box_vf(-0.2, 0.0, 0.3, 0.03, 0.14, 0.1), (60, 66, 78))
        b.add(*box_vf(-0.2, -0.07, 0.45, 0.016, 0.016, 0.36), (150, 156, 170))                                       # antenna
        b.add(*box_vf(-0.2, -0.07, 0.8, 0.04, 0.04, 0.035), P["main"])                                       # team-colour tip
        b.add(*box_vf(0.0, 0.185, 0.42, 0.06, 0.03, 0.07), P["main"])                                        # team-colour armband
        b.add(*box_vf(0.0, -0.185, 0.42, 0.06, 0.03, 0.07), P["main"])
        # --- the pistol: steel slide, team-colour grip, short barrel
        b.add(*box_vf(0.35, -0.075, 0.37, 0.16, 0.035, 0.045), (104, 110, 124))                                 # slide
        b.add(*box_vf(0.275, -0.075, 0.325, 0.04, 0.036, 0.075), P["main"])                                  # grip
        b.add(*box_vf(0.3, -0.075, 0.352, 0.05, 0.03, 0.02), (80, 86, 100))                                   # frame
        b.add(*cylx_vf(0.43, 0.48, -0.075, 0.385, 0.014, 0.012, 6), (60, 64, 76))                            # barrel tip


def _bomber(b: Builder, P):
    """The Bomber: a stocky soldier in a round green helmet (team-colour band), big black moustache and red nose, yellow gloves,
    crossed tan straps and a bulky shoulder-height missile launcher: green tube, dark square muzzle block, scope with a lid,
    orange pistol grip and a magazine grip with a team-colour band."""
    GREEN, GREEN_D, GREEN_L = (92, 138, 64), (72, 114, 52), (120, 164, 80)
    TAN, TAN_D, GLOVE, SHOE = (200, 168, 104), (154, 122, 70), (200, 184, 70), (112, 128, 118)
    FACE, MOU = (232, 160, 132), (36, 32, 34)
    for sy in (-0.078, 0.078):                                                                              # grey shoes, tan socks, green shorts
        b.add(*box_vf(0.035, sy, 0.0, 0.215, 0.12, 0.085), _jit(SHOE, 0.05, 3))
        b.add(*box_vf(0.045, sy, 0.0, 0.23, 0.13, 0.022), (70, 80, 74))
        b.add(*box_vf(0.0, sy, 0.085, 0.085, 0.085, 0.07), TAN)
        b.add(*box_vf(0.0, sy, 0.15, 0.115, 0.115, 0.1), _jit(GREEN_D, 0.05, 4))
    b.add(*taper_vf(0, 0, 0.22, 0.108, 0.155, 0.1, 0.145, 0.24), _jit(GREEN, 0.05, 2))                      # green jacket
    b.add(*box_vf(0.0, 0, 0.215, 0.22, 0.31, 0.035), (62, 56, 44))                                         # belt
    b.add(*box_vf(0.112, 0, 0.217, 0.02, 0.06, 0.03), (176, 180, 188))                                     # square buckle
    _limb(b, (0.108, -0.11, 0.45), (0.108, 0.11, 0.25), 0.045, TAN_D)                                       # crossed straps
    _limb(b, (0.108, 0.11, 0.45), (0.108, -0.11, 0.25), 0.045, TAN_D)
    b.add(*box_vf(0.0, 0.165, 0.2, 0.09, 0.07, 0.1), _jit(SHOE, 0.05, 6))                                  # grey pouch on the hip
    b.add(*box_vf(0.0, 0, 0.45, 0.19, 0.31, 0.04), _jit(GREEN_L, 0.04, 8))                                  # shoulders
    b.add(*box_vf(-0.1, 0, 0.26, 0.07, 0.2, 0.17), _jit(TAN_D, 0.05, 10))                                  # small pack
    for sy in (-1, 1):                                                                                       # arms: right on the pistol grip, left on the magazine grip
        sh = (0.0, sy * 0.178, 0.415)
        el = (0.06, sy * 0.2, 0.29) if sy < 0 else (0.1, sy * 0.2, 0.28)
        ha = (0.2, -0.045, 0.235) if sy < 0 else (0.4, 0.045, 0.23)
        _limb(b, sh, el, 0.09, _jit(GREEN, 0.05, 11 + int(sy)))
        _limb(b, el, ha, 0.09, _jit(GREEN, 0.05, 14 + int(sy)), cuff=GREEN_D, hand=GLOVE)
    b.add(*ellipsoid_vf(0, 0, 0.575, 0.158, 0.175, 0.155, 10, 4), FACE)                                    # big head
    b.add(*ellipsoid_vf(0.02, 0, 0.48, 0.1, 0.14, 0.095, 10, 3), FACE)                                     # round jaw
    for sy in (-1, 1):
        b.add(*ellipsoid_vf(0, sy * 0.172, 0.57, 0.03, 0.025, 0.045, 6, 2), FACE)                           # ears
        b.add(*box_vf(0.134, sy * 0.066, 0.578, 0.016, 0.046, 0.046), (250, 248, 242))                      # eyes
        b.add(*box_vf(0.143, sy * 0.064, 0.58, 0.012, 0.028, 0.034), (28, 20, 18))
        b.add(*box_vf(0.128, sy * 0.07, 0.628, 0.022, 0.07, 0.018), (40, 32, 30))                           # heavy brows
    b.add(*ellipsoid_vf(0.162, 0, 0.552, 0.05, 0.05, 0.046, 6, 2), (236, 92, 82))                           # big red nose
    b.add(*box_vf(0.14, 0, 0.508, 0.03, 0.11, 0.036), MOU)                                                  # thick black moustache
    for sy in (-1, 1):
        b.add(*box_vf(0.126, sy * 0.062, 0.488, 0.028, 0.045, 0.05), MOU)
    b.add(*box_vf(0.128, 0, 0.455, 0.026, 0.07, 0.05), MOU)                                                 # chin beard
    HEL = _jit((86, 150, 64), 0.05, 12)
    b.add(*ellipsoid_vf(0, 0, 0.7, 0.19, 0.205, 0.14, 10, 3, zmin=-0.4), HEL)                               # round green helmet
    b.add(*frustum_vf(0, 0, 0.648, 0.205, 0.205, 0.016, 10, sy=1.08, cap_top=True, cap_bottom=True), (66, 112, 52))   # rim
    b.add(*frustum_vf(0, 0, 0.66, 0.188, 0.188, 0.045, 10, sy=1.08), P["main"])                             # wide team-colour band
    # --- the launcher
    LG, LD, LDK = (84, 146, 58), (72, 76, 88), (40, 42, 50)
    b.add(*box_vf(0.32, 0, 0.265, 0.36, 0.13, 0.125), _jit(LG, 0.04, 20))                                     # green tube
    b.add(*box_vf(0.36, 0, 0.265, 0.02, 0.133, 0.128), (236, 222, 70))                                       # yellow stripe
    b.add(*box_vf(0.4, 0, 0.265, 0.015, 0.133, 0.128), LDK)
    b.add(*box_vf(0.12, 0, 0.25, 0.07, 0.17, 0.16), LD)                                                    # rear block
    b.add(*box_vf(0.55, 0, 0.245, 0.1, 0.19, 0.175), LD)                                                      # square muzzle block
    b.add(*cylx_vf(0.6, 0.606, 0, 0.33, 0.062, 0.062, 8), (110, 116, 130))                                  # muzzle ring
    b.add(*cylx_vf(0.6, 0.608, 0, 0.33, 0.046, 0.046, 8), (12, 12, 16))                                     # the hole
    for sy in (-1, 1):
        for sz in (-1, 1):
            b.add(*box_vf(0.602, sy * 0.068, 0.33 + sz * 0.06 - 0.0125, 0.012, 0.025, 0.025), (150, 156, 170))   # corner bolts
        b.add(*box_vf(0.12, sy * 0.0, 0.17, 0.012, 0.13, 0.085), LDK) if sy > 0 else None                   # hanging back flap
    b.add(*box_vf(0.545, 0, 0.165, 0.012, 0.15, 0.09), LDK)                                                 # hanging front flap
    b.add(*cylx_vf(0.26, 0.42, 0, 0.405, 0.028, 0.03, 8), LDK)                                              # scope
    b.add(*cylx_vf(0.254, 0.262, 0, 0.405, 0.03, 0.03, 8), (150, 226, 240), emissive=True)                  # lens
    b.add(*cylx_vf(0.415, 0.43, 0, 0.405, 0.036, 0.036, 8), LD)                                             # scope lid
    b.add(*box_vf(0.3, 0, 0.375, 0.05, 0.035, 0.03), LDK)                                                   # scope mount
    b.add(*box_vf(0.2, 0, 0.19, 0.04, 0.045, 0.085), (226, 124, 40))                                        # orange pistol grip
    b.add(*box_vf(0.4, 0, 0.17, 0.05, 0.055, 0.1), _jit(LG, 0.04, 21))                                      # magazine grip
    b.add(*box_vf(0.4, 0, 0.2, 0.052, 0.058, 0.035), P["main"])                                             # team-colour band on it


@obj_override(lambda kind, side: ([kind], side))
def soldier(kind: str, side: int) -> Mesh:
    P = palette(side)
    b = Builder()
    if kind in ("sniper", "scout"):
        _trooper(b, P, kind)
    elif kind == "miner":
        _miner(b, P)
    elif kind == "bomber":
        _bomber(b, P)
    return b.mesh()


def prism_xz(poly, y0, y1):
    """A convex side profile (x, z points) pushed out along y from y0 to y1: tank hulls and tracks."""
    n = len(poly)
    V = [(x, y0, z) for x, z in poly] + [(x, y1, z) for x, z in poly]
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    F += [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    return V, F


def _disc_y(b, x, y, z, r, h, color, n=6, **kw):
    """A flat disc whose axis is the y axis (wheels, badges, smoke launchers), centred on (x, y, z)."""
    V, F = frustum_vf(0, 0, -h / 2, r, r, h, n, cap_top=True, cap_bottom=True)
    b.add(xf(V, rx=math.pi / 2, t=(x, y, z)), F, color, centre=(x, y, z), **kw)


@obj_override(lambda side: (['tank'], side))
def tank(side: int) -> Mesh:
    """A toy-like tank: a huge boxy turret on a short wide hull, interleaved road wheels, a thick barrel with a flared muzzle.
    Charcoal-grey armour; the team colour is on the trim, turret stripes, roundels, muzzle ring, tow hooks and the pennant."""
    P = palette(side)
    TEAM, TEAM_D = P["main"], P["dark"]
    HULL, TURRET, TRACK, RUBBER, STEEL, STEEL_D = (112, 118, 130), (104, 110, 122), (100, 102, 116), (116, 118, 134), (176, 180, 192), (92, 96, 108)
    b = Builder()
    for sy in (-1, 1):                                                                                      # tracks and wheels
        b.add(*prism_xz([(-0.40, 0.02), (0.36, 0.02), (0.45, 0.12), (0.45, 0.20), (0.36, 0.27), (-0.36, 0.27), (-0.45, 0.20), (-0.45, 0.10)],
                        sy * 0.205, sy * 0.375), TRACK)
        for k in range(5):                                                                                    # big interleaved road wheels
            y = sy * (0.384 + 0.010 * (k % 2))
            _disc_y(b, -0.30 + 0.15 * k, y, 0.14, 0.09, 0.02, _jit(RUBBER, 0.05, k + 2 + sy), n=7)
            _disc_y(b, -0.30 + 0.15 * k, y + sy * 0.014, 0.14, 0.048, 0.012, STEEL_D, n=6, bias=0.02)
        for ex, r in ((-0.375, 0.1), (0.375, 0.1)):                                                           # sprocket and idler
            _disc_y(b, ex, sy * 0.392, 0.15, r, 0.02, _scale(TRACK, 0.85), n=8)
            _disc_y(b, ex, sy * 0.406, 0.15, r * 0.5, 0.012, STEEL_D, n=6, bias=0.02)
        b.add(*box_vf(-0.27, sy * 0.275, 0.38, 0.13, 0.11, 0.055), _jit(STEEL_D, 0.05, 4 + sy))             # tool boxes on the fenders
    b.add(*prism_xz([(-0.40, 0.08), (0.40, 0.08), (0.46, 0.14), (0.46, 0.27), (-0.42, 0.27)], -0.215, 0.215), _jit(HULL, 0.04, 3))   # lower hull
    b.add(*prism_xz([(-0.42, 0.25), (0.46, 0.25), (0.46, 0.335), (0.30, 0.38), (-0.40, 0.38), (-0.44, 0.33)], -0.36, 0.36), _jit(HULL, 0.04, 7))   # upper hull
    b.add(*box_vf(0.462, 0, 0.318, 0.02, 0.72, 0.024), TEAM)                                                # front lip trim
    for sy in (-1, 1):
        b.add(*box_vf(-0.0, sy * 0.362, 0.358, 0.86, 0.02, 0.024), TEAM)                                    # side trim along the hull top
        for yy in (0.125, 0.16):                                                                              # tow hooks: two posts and a bar
            b.add(*box_vf(0.472, sy * yy, 0.13, 0.026, 0.022, 0.1), TEAM)
        b.add(*box_vf(0.472, sy * 0.1425, 0.115, 0.026, 0.06, 0.024), TEAM)
        b.add(*box_vf(0.4, sy * 0.28, 0.375, 0.05, 0.065, 0.06), STEEL_D)                                   # headlight housings
        b.add(*box_vf(0.4255, sy * 0.28, 0.384, 0.012, 0.04, 0.04), (240, 230, 176))                         # lenses
        b.add(*cylx_vf(-0.43, -0.50, sy * 0.15, 0.2, 0.036, 0.036, 6), STEEL_D)                              # exhausts
    b.add(*box_vf(-0.26, 0, 0.38, 0.28, 0.44, 0.022), _scale(STEEL_D, 0.85))                                 # engine deck and louvres
    for k in range(3):
        b.add(*box_vf(-0.17 - 0.085 * k, 0, 0.4, 0.03, 0.4, 0.012), _scale(STEEL_D, 1.15))
    b.add(*box_vf(-0.03, 0, 0.38, 0.5, 0.54, 0.2), _jit(TURRET, 0.04, 5))                                    # the big boxy turret
    b.add(*taper_vf(-0.03, 0, 0.58, 0.25, 0.27, 0.225, 0.245, 0.06), _jit(TURRET, 0.04, 6))                  # its roof lip
    b.add(*box_vf(-0.32, 0, 0.385, 0.14, 0.4, 0.19), _jit(STEEL_D, 0.05, 8))                                 # stowage bin at the back of the turret
    b.add(*box_vf(-0.32, 0, 0.575, 0.15, 0.42, 0.015), STEEL_D)
    b.add(*cylx_vf(0.2, 0.26, 0, 0.5, 0.15, 0.15, 10), STEEL_D)                                              # big bolted mantlet ring
    for k in range(6):
        a = math.tau * (k + 0.5) / 6
        b.add(*box_vf(0.264, 0.125 * math.cos(a), 0.5 + 0.125 * math.sin(a) - 0.0125, 0.012, 0.025, 0.025), STEEL)   # bolts
    b.add(*cylx_vf(0.26, 0.31, 0, 0.5, 0.1, 0.1, 8), _scale(STEEL_D, 0.8))                                    # gun base
    b.add(*cylx_vf(0.3, 0.64, 0, 0.5, 0.07, 0.064, 8), (92, 96, 110))                                         # thick barrel
    b.add(*cylx_vf(0.62, 0.72, 0, 0.5, 0.074, 0.098, 8), STEEL_D)                                             # flared muzzle
    b.add(*cylx_vf(0.715, 0.75, 0, 0.5, 0.104, 0.104, 8), TEAM)                                               # team-colour muzzle ring
    b.add(*cylx_vf(0.7505, 0.7525, 0, 0.5, 0.066, 0.066, 8), (14, 14, 18))                                    # dark bore
    for sy in (-1, 1):
        b.add(*box_vf(0.2255, sy * 0.255, 0.38, 0.04, 0.045, 0.2), STEEL)                                    # corner pillars on the turret front
        b.add(*box_vf(0.2255, sy * 0.205, 0.42, 0.013, 0.05, 0.14), TEAM, bias=0.03)                          # team-colour stripes
        b.add(*box_vf(0.1, sy * 0.2705, 0.42, 0.22, 0.012, 0.045), TEAM, bias=0.03)                           # stripe along the turret side
        _disc_y(b, -0.14, sy * 0.275, 0.48, 0.07, 0.012, TEAM_D, n=8, bias=0.03)                              # roundel
        _disc_y(b, -0.14, sy * 0.279, 0.48, 0.038, 0.012, TEAM, n=8, bias=0.05)
        for k in range(2):
            _disc_y(b, 0.14 - 0.075 * k, sy * 0.285, 0.55, 0.032, 0.03, STEEL_D)                            # smoke launchers
    b.add(*frustum_vf(-0.12, -0.1, 0.64, 0.09, 0.08, 0.045, 8, cap_top=True), STEEL_D)                       # commander's cupola
    V, F = frustum_vf(0, 0, -0.007, 0.085, 0.085, 0.014, 8, cap_top=True, cap_bottom=True)
    b.add(xf(V, rx=-1.0, t=(-0.12, -0.1 - 0.085 * math.cos(1.0) - 0.012, 0.68 + 0.085 * math.sin(1.0))), F, STEEL, double=True)   # open hatch lid
    b.add(*frustum_vf(-0.1, 0.13, 0.64, 0.06, 0.055, 0.025, 7, cap_top=True), STEEL_D)                       # loader's hatch
    b.add(*box_vf(0.12, 0.0, 0.64, 0.06, 0.1, 0.035), (58, 62, 74))                                          # sight block
    b.add(*box_vf(-0.3, 0.2, 0.575, 0.014, 0.014, 0.2), STEEL)                                                # antenna
    b.add([(-0.3, 0.2, 0.775), (-0.3, 0.2, 0.7), (-0.4, 0.2, 0.737)], [(0, 1, 2)], TEAM, double=True)         # pennant
    return b.mesh()


UNIT_KINDS = {"TANK": "tank", "SNIPER": "sniper", "SCOUT": "scout", "MINER": "miner", "BOMBER": "bomber"}
UNIT_TOP = {"tank": 0.8, "sniper": 0.86, "scout": 0.82, "miner": 0.86, "bomber": 0.86}   # height of the HP bar anchor above the feet


def unit_mesh(kind: str, side: int) -> Mesh:
    if kind == "tank":
        return tank(side)
    return soldier(kind, side)
