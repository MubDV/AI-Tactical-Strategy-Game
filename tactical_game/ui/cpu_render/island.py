"""The floating island the match is played on: its outline, the layered earth under it, the crystals, the roots and the
small islands drifting around it. Everything is built once, from fixed seeds, so every run looks the same.

World coordinates as everywhere else: x East, y North, z up, one unit = one tile. The playing surface is the plane z = 0; the
island hangs below it. The body is one mesh (so it sorts by faces and its parts hide each other correctly); things that stick
out of it (stones, crystals, roots) carry a small draw-order `bias` so they are painted after the surface they grow from.
"""
from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np

from . import models as M
from ..gamedata import BOARD_N
from ..gfx import hash01
from .models import Builder, Mesh

N_SEG = 64
BOARD_HALF = BOARD_N / 2.0
TOP_EDGE = 0.965                                            # the flat top ends at this fraction of the rim radius
GLOW_COL = (120, 232, 255)

# (radius factor, z) of the rings of the body, top to bottom, then the tip
PROFILE = [(TOP_EDGE, 0.0), (1.00, -0.20), (1.00, -0.90), (0.985, -1.80), (0.96, -2.70), (0.90, -3.60), (0.78, -4.60), (0.60, -5.80),
           (0.36, -7.00), (0.14, -8.20)]
TIP_Z = -9.3
# the colour of the band that lies below each ring: grass lip, topsoil, then brown strata and grey rock
BAND = [(132, 190, 74), (112, 78, 52), (182, 138, 90), (140, 100, 68), (176, 132, 86), (140, 132, 130), (116, 110, 116),
        (100, 96, 106), (92, 90, 104), (84, 82, 98)]
TOP_NEAR, TOP_FAR = (118, 182, 70), (154, 208, 88)


def rim_radius(theta: float) -> float:
    """How far the edge of the island is from the middle, in the direction `theta` (never less than the board plus a margin)."""
    r = (7.0 + 0.50 * math.sin(2 * theta + 1.0) + 0.38 * math.sin(3 * theta + 2.2) + 0.22 * math.sin(5 * theta + 0.4)
         + 0.10 * math.sin(9 * theta + 1.7))
    sq = BOARD_HALF / max(abs(math.cos(theta)), abs(math.sin(theta)))
    return max(r, (sq + 1.05) / TOP_EDGE)


def inside(x: float, y: float, margin: float = 0.0) -> bool:
    return math.hypot(x, y) < TOP_EDGE * rim_radius(math.atan2(y, x)) - margin


def clamp_inside(x: float, y: float, margin: float = 0.25) -> Tuple[float, float]:
    r = math.hypot(x, y)
    lim = TOP_EDGE * rim_radius(math.atan2(y, x)) - margin
    if r <= lim or r < 1e-9:
        return x, y
    return x * lim / r, y * lim / r


def _tris(F, C):
    """Split every quad into two triangles. A jittered quad is not flat, so its single normal can point the wrong way and the face
    gets culled (a hole); a triangle is always flat. The second half is a touch darker so the facets still read."""
    outF, outC = [], []
    for f, c in zip(F, C):
        if len(f) == 4:
            a, b, d, e = f
            outF += [(a, b, d), (a, d, e)]
            outC += [c, tuple(v * 0.965 for v in c)]
        else:
            outF.append(f)
            outC.append(c)
    return outF, outC


def _frame(n):
    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, n)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def _tube(b: Builder, pts, radii, colour, n: int = 5, emissive=False, bias=0.0):
    """A bent, tapering tube along `pts` (used for roots)."""
    pts = [np.asarray(p, dtype=np.float64) for p in pts]
    V, F = [], []
    for k, p in enumerate(pts):
        t = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
        u, v, _ = _frame(t)
        for s in range(n):
            a = math.tau * s / n
            V.append(p + radii[k] * (math.cos(a) * u + math.sin(a) * v))
    for k in range(len(pts) - 1):
        for s in range(n):
            a, c = k * n + s, k * n + (s + 1) % n
            F.append((a, c, c + n, a + n))
    V.append(pts[-1] + 0.02 * (pts[-1] - pts[-2]) / max(1e-6, np.linalg.norm(pts[-1] - pts[-2])))
    tip = len(V) - 1
    for s in range(n):
        F.append(((len(pts) - 1) * n + s, (len(pts) - 1) * n + (s + 1) % n, tip))
    arr = np.array(pts)

    def centre(cen):
        d = ((cen[:, None, :] - arr[None, :, :]) ** 2).sum(axis=2)
        return arr[d.argmin(axis=1)]

    b.add(np.array(V), F, colour, centre=centre, bias=bias, emissive=emissive)


def _crystal(b: Builder, base, n, h, r, seed: int):
    u, v, w = _frame(n)
    base = np.asarray(base, dtype=np.float64)
    V = []
    for z, rr in ((-0.06, r), (0.62 * h, r * 0.92)):
        for s in range(6):
            a = math.tau * s / 6 + 0.35 * seed
            V.append(base + w * z + rr * (math.cos(a) * u + math.sin(a) * v))
    V.append(base + w * h)
    F = [(s, (s + 1) % 6, 6 + (s + 1) % 6, 6 + s) for s in range(6)] + [(6 + s, 6 + (s + 1) % 6, 12) for s in range(6)]
    pal = [(70, 196, 232), (96, 214, 244), (132, 232, 255), (60, 170, 220), (176, 246, 255), (84, 206, 238)]

    def col(nrm, cen, i):
        c = pal[(i * 7 + seed * 3) % len(pal)]
        k = 0.82 + 0.3 * hash01(i, seed, 8)
        return (min(255, c[0] * k), min(255, c[1] * k), min(255, c[2] * k))

    b.add(np.array(V), F, col, centre=base + w * h * 0.4, emissive=True, bias=0.35)
    return base + w * h


class Island:
    def __init__(self):
        self.mesh: Mesh
        self.glows: List[Tuple[np.ndarray, np.ndarray]] = []        # (tip position, outward direction) of the crystals
        self._build()

    # ---------------------------------------------------------------- the body
    def _build(self):
        rnd = random.Random(41)
        N = N_SEG
        th = np.arange(N) * math.tau / N
        R = np.array([rim_radius(t) for t in th])
        rim_j = np.array([(hash01(i, 3, 1) - 0.5) * 2 * 0.035 for i in range(N)])
        cs, sn = np.cos(th), np.sin(th)

        def ring(f, z, j):
            lobes = 1.0 + (0.08 * np.sin(3 * th + 0.8 * j) + 0.05 * np.sin(7 * th + 1.3 * j)) * min(1.0, j / 6.0) if j >= 3 else 1.0
            jit = np.array([(hash01(i, j, 2) - 0.5) * 2 * (0.03 if j < 3 else 0.05 if j < 8 else 0.08) for i in range(N)])
            rr = R * f * lobes * (1.0 + rim_j * 0.5 + jit)
            zz = z + np.array([(hash01(i, j, 5) - 0.5) * 2 * (0.0 if j == 0 else 0.03 if j < 3 else 0.13) for i in range(N)])
            return np.c_[rr * cs, rr * sn, zz]

        bodies = [ring(f, z, j) for j, (f, z) in enumerate(PROFILE)]
        top0 = bodies[0].copy()
        tops = []                                                   # from the board's edge out to the top edge of the rim
        T_STEPS = (0.0, 0.28, 0.55, 0.78, 1.0)
        for t in T_STEPS:
            sq = BOARD_HALF / np.maximum(np.abs(cs), np.abs(sn))
            if t >= 1.0:
                tops.append(top0)
            else:
                r = sq + (np.hypot(top0[:, 0], top0[:, 1]) - sq) * t
                tops.append(np.c_[r * cs, r * sn, np.zeros(N)])
        nt, nb = len(tops), len(bodies)
        V = np.vstack(tops[:-1] + bodies + [np.array([[0.0, 0.0, TIP_Z]])])
        ti = lambda k, i: k * N + i % N                                # noqa: E731
        bi = lambda j, i: (nt - 1 + j) * N + i % N                      # noqa: E731
        tip = (nt - 1 + nb) * N

        b = Builder()
        # --- the top surface (rings of quads, lighter towards the lip)
        F, C = [], []
        for k in range(nt - 1):
            for i in range(N):
                a, c = (ti(k, i), ti(k, i + 1)) if k < nt - 1 else (0, 0)
                d, e = (ti(k + 1, i), ti(k + 1, i + 1)) if k + 1 < nt - 1 else (bi(0, i), bi(0, i + 1))
                F.append((a, c, e, d))
                t = (k + 0.5) / (nt - 1)
                base = tuple(TOP_NEAR[q] + (TOP_FAR[q] - TOP_NEAR[q]) * t ** 1.5 for q in range(3))
                kk = 1.0 + (hash01(i, k, 11) - 0.5) * 0.10 + 0.04 * math.sin(i * 0.9 + k)
                C.append(tuple(v * kk for v in base))
        F, C = _tris(F, C)
        Cn = np.array(C)
        b.add(V, F, lambda n, cen, i: Cn[i], centre=lambda cen: np.c_[cen[:, 0], cen[:, 1], cen[:, 2] - 1.0])
        # --- the layered sides
        F, C = [], []
        for j in range(nb - 1):
            for i in range(N):
                F.append((bi(j, i), bi(j, i + 1), bi(j + 1, i + 1), bi(j + 1, i)))
                streak = 1.0 + (hash01(i // 2, j, 21) - 0.5) * 0.16 + (hash01(i, j, 22) - 0.5) * 0.10
                depth = max(0.0, (j - 3) / 7.0)
                c = BAND[j]
                C.append(tuple(min(255.0, c[q] * streak * (1.0 - 0.18 * depth)) for q in range(3)))
        for i in range(N):                                           # the tip
            F.append((bi(nb - 1, i), bi(nb - 1, i + 1), tip))
            C.append(tuple(v * (1.0 + (hash01(i, 9, 23) - 0.5) * 0.18) for v in BAND[-1]))
        F, C = _tris(F, C)
        Cn = np.array(C)

        def side_col(n, cen, i):                                    # warm light bounced up from the clouds onto the underside
            k = 1.0 + 0.55 * max(0.0, -n[2]) + 0.15 * max(0.0, -n[2]) * hash01(i, 1, 51)
            c = Cn[i]
            return (min(255.0, c[0] * k * 1.10), min(255.0, c[1] * k * 1.0), min(255.0, c[2] * k * 0.9))

        b.add(V, F, side_col, centre=lambda cen: np.c_[np.zeros(len(cen)), np.zeros(len(cen)), cen[:, 2]])

        def surf(j, i, push=0.0):
            p = bodies[j][i % N].copy()
            r = math.hypot(p[0], p[1])
            p[0] += p[0] / r * push
            p[1] += p[1] / r * push
            return p

        # --- stones set into the strata
        for k in range(15):
            i, j = rnd.randrange(N), rnd.choice((2, 3, 3, 4, 4, 5, 5, 6, 7))
            p = surf(j, i, 0.05)
            sc = rnd.uniform(0.55, 1.05) * (1.0 if j < 5 else 0.8)
            b.add_mesh(M.boulder(k % 4, False), yaw=rnd.uniform(0, math.tau), t=(p[0], p[1], p[2] + 0.1), s=sc, bias=0.6)
        # --- grass-capped boulders on the lip
        for k in range(6):
            i = (k * 11 + 3) % N
            p = surf(1, i, -0.15)
            b.add_mesh(M.boulder(k % 4, True), yaw=rnd.uniform(0, math.tau), t=(p[0], p[1], p[2] + 0.12), s=rnd.uniform(0.7, 1.0), bias=0.5)
        # --- glowing crystals on the underside
        for k in range(10):
            i, j = (k * 7 + 5) % N, rnd.choice((5, 6, 6, 7))
            p = surf(j, i, 0.03)
            radial = np.array([p[0], p[1], 0.0]) / max(1e-6, math.hypot(p[0], p[1]))
            for m in range(rnd.choice((2, 3, 3, 4))):
                nrm = radial * rnd.uniform(0.6, 1.1) + np.array([rnd.uniform(-0.35, 0.35), rnd.uniform(-0.35, 0.35), -rnd.uniform(0.35, 0.95)])
                nrm /= np.linalg.norm(nrm)
                base = p + np.array([rnd.uniform(-0.3, 0.3), rnd.uniform(-0.3, 0.3), rnd.uniform(-0.25, 0.25)])
                h = rnd.uniform(0.45, 1.0) * (1.25 if m == 0 else 0.85)
                tip_pos = _crystal(b, base, nrm, h, h * 0.2, k * 5 + m)
                self.glows.append((tip_pos, nrm))
        # --- roots hanging off the strata
        for k in range(13):
            i, j = rnd.randrange(N), rnd.choice((2, 3, 4, 4, 5))
            p = surf(j, i, 0.02)
            out = np.array([p[0], p[1], 0.0]) / max(1e-6, math.hypot(p[0], p[1]))
            pts, cur = [p], p.copy()
            length = rnd.uniform(1.4, 3.4)
            side = np.cross(out, [0, 0, 1.0])
            for s in range(4):
                cur = cur + out * rnd.uniform(0.0, 0.3) + side * rnd.uniform(-0.28, 0.28) + np.array([0, 0, -length / 4])
                pts.append(cur.copy())
            r0 = rnd.uniform(0.14, 0.26)
            _tube(b, pts, [r0, r0 * 0.78, r0 * 0.55, r0 * 0.34, r0 * 0.14], lambda n, cen, i, k=k: tuple(
                c * (0.9 + 0.25 * hash01(i, k, 31)) for c in (140, 98, 62)), bias=0.4)
        # --- little rocks drifting around the island
        for k in range(14):
            a = rnd.uniform(0, math.tau)
            d = rim_radius(a) * rnd.uniform(1.05, 1.5) + rnd.uniform(0.0, 1.5)
            z = rnd.uniform(-10.0, -0.8)
            if k % 3 == 0:
                b.add_mesh(M.boulder(k % 4, k % 2 == 0), yaw=rnd.uniform(0, math.tau), t=(d * math.cos(a), d * math.sin(a), z), s=rnd.uniform(0.3, 0.55))
            else:
                b.add_mesh(M.pebble(k % 3), yaw=rnd.uniform(0, math.tau), t=(d * math.cos(a), d * math.sin(a), z), s=rnd.uniform(2.2, 4.2))
        self.mesh = b.mesh()


def make_islet(seed: int, radius: float) -> Mesh:
    """A small floating island: a grassy top, brown and grey sides, a rocky point and a tree or two on it. Its top is at z = 0."""
    rnd = random.Random(seed)
    N = 14
    b = Builder()
    th = np.arange(N) * math.tau / N
    rj = [1.0 + (hash01(i, seed, 41) - 0.5) * 0.28 for i in range(N)]
    prof = [(0.94, 0.0), (1.0, -0.12), (0.96, -0.4), (0.82, -0.85), (0.58, -1.3), (0.3, -1.7)]
    rings = [np.c_[np.array(rj) * radius * f * np.cos(th), np.array(rj) * radius * f * np.sin(th), np.full(N, z) + (0.0 if k == 0 else 0.06 * np.sin(th * 3 + seed))]
             for k, (f, z) in enumerate(prof)]
    V = np.vstack([np.array([[0.0, 0.0, 0.0]])] + rings + [np.array([[0.0, 0.0, -2.1]])])
    ri = lambda k, i: 1 + k * N + i % N                                 # noqa: E731
    F, C = [], []
    for i in range(N):
        F.append((0, ri(0, i + 1), ri(0, i)))
        C.append(tuple(v * (1.0 + (hash01(i, seed, 42) - 0.5) * 0.12) for v in (132, 192, 76)))
    bands = [(150, 204, 84), (118, 84, 56), (176, 132, 86), (134, 128, 128), (104, 100, 112)]
    for k in range(len(rings) - 1):
        for i in range(N):
            F.append((ri(k, i), ri(k, i + 1), ri(k + 1, i + 1), ri(k + 1, i)))
            C.append(tuple(min(255.0, v * (1.0 + (hash01(i, k, seed) - 0.5) * 0.2)) for v in bands[k]))
    tip = len(V) - 1
    for i in range(N):
        F.append((ri(len(rings) - 1, i), ri(len(rings) - 1, i + 1), tip))
        C.append((92, 90, 104))
    F, C = _tris(F, C)
    Cn = np.array(C)
    top_n = N
    b.add(V, F, lambda n, cen, i: Cn[i], centre=lambda cen: np.c_[np.zeros(len(cen)), np.zeros(len(cen)), np.where(np.arange(len(cen)) < top_n, cen[:, 2] - 1.0, cen[:, 2])])
    kind = seed % 3
    if kind == 0:
        b.add_mesh(M.pine(seed % 3), t=(0.0, 0.0, 0.0), s=rnd.uniform(1.0, 1.3), bias=0.4)
        b.add_mesh(M.bush(1), t=(radius * 0.45, radius * 0.2, 0.0), s=1.1, bias=0.4)
    elif kind == 1:
        b.add_mesh(M.round_tree(seed % 3), t=(-radius * 0.1, 0.0, 0.0), s=rnd.uniform(0.9, 1.2), bias=0.4)
        b.add_mesh(M.boulder(1, False), t=(radius * 0.5, -radius * 0.3, 0.0), s=0.5, bias=0.4)
    else:
        b.add_mesh(M.bush(2), t=(0.0, 0.0, 0.0), s=1.5, bias=0.4)
        b.add_mesh(M.pine(1), t=(-radius * 0.5, radius * 0.25, 0.0), s=0.9, bias=0.4)
        b.add_mesh(M.pebble(2), t=(radius * 0.4, -radius * 0.3, 0.0), s=2.0, bias=0.4)
    return b.mesh()
