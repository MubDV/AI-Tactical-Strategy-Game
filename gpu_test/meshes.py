"""Higher-detail models for the GPU test, built in code. Units are tiles; x east, y north, z up."""
from __future__ import annotations

import math
import random
from functools import lru_cache

import numpy as np


class Geo:
    """Indexed triangles: position, normal, colour (0..1, sRGB) and how much each vertex sways in the wind."""

    def __init__(self, V=None, N=None, C=None, F=None, S=None):
        z = np.zeros((0, 3))
        self.V = z if V is None else np.asarray(V, float).reshape(-1, 3)
        self.F = np.zeros((0, 3), np.int64) if F is None else np.asarray(F, np.int64).reshape(-1, 3)
        self.N = smooth_normals(self.V, self.F) if N is None else np.asarray(N, float).reshape(-1, 3)
        C = (0.5, 0.5, 0.5) if C is None else C
        C = np.asarray(C, float)
        self.C = np.tile(C, (len(self.V), 1)) if C.ndim == 1 else C
        self.S = np.zeros(len(self.V)) if S is None else np.broadcast_to(np.asarray(S, float), len(self.V)).copy()

    def move(self, t=(0, 0, 0), s=1.0, rx=0.0, ry=0.0, rz=0.0):
        R = rot(rx, ry, rz)
        sc = np.broadcast_to(np.asarray(s, float), 3)
        N = (self.N / sc) @ R.T
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        return Geo((self.V * sc) @ R.T + np.asarray(t, float), N, self.C, self.F, self.S)

    def packed(self):
        verts = np.c_[self.V, self.N, self.C, self.S].astype("f4")
        return verts, self.F.astype("i4")


def merge(parts):
    parts = list(parts)
    off = np.cumsum([0] + [len(p.V) for p in parts[:-1]])
    return Geo(np.vstack([p.V for p in parts]), np.vstack([p.N for p in parts]), np.vstack([p.C for p in parts]),
               np.vstack([p.F + o for p, o in zip(parts, off)]), np.concatenate([p.S for p in parts]))


def rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def smooth_normals(V, F):
    N = np.zeros_like(V)
    if len(F):
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        for k in range(3):
            np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(ln > 1e-12, N / np.maximum(ln, 1e-12), [0.0, 0.0, 1.0])


def rgb(r, g, b):
    return np.array([r, g, b], float) / 255.0


def grid_faces(rows, cols, wrap=True):
    F = []
    for i in range(rows - 1):
        for j in range(cols if wrap else cols - 1):
            a, b = i * cols + j, i * cols + (j + 1) % cols
            c, d = a + cols, b + cols
            F += [(a, c, d), (a, d, b)]
    return np.array(F)


def cylinder(x, y, z0, r0, r1, h, col, n=12):
    th = np.arange(n) * math.tau / n
    V = np.vstack([np.c_[x + r * np.cos(th), y + r * np.sin(th), np.full(n, z)] for r, z in ((r1, z0 + h), (r0, z0))])
    V = np.vstack([V, [(x, y, z0 + h)]])
    F = np.vstack([grid_faces(2, n), [(2 * n, j, (j + 1) % n) for j in range(n)]])
    return Geo(V, None, col, F)


@lru_cache(maxsize=None)
def icosphere(sub):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1),
         (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(sub):
        mid, out = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                v = V[a] + V[b]
                mid[k] = len(V)
                V.append(v / np.linalg.norm(v))
            return mid[k]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = out
    return np.array(V), np.array(F)


def rounded_box(sx, sy, sz, r, col, t=(0, 0, 0), jitter=0.0, seed=0, **kw):
    """A box with soft bevelled edges, centred on `t`."""
    h = np.array([sx, sy, sz]) / 2.0
    r = min(r, h.min() * 0.95)
    V, F = [], []
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for sign in (-1, 1):
            cu = [-h[u], -h[u] + r * 0.35, -h[u] + r, h[u] - r, h[u] - r * 0.35, h[u]]
            cv = [-h[v], -h[v] + r * 0.35, -h[v] + r, h[v] - r, h[v] - r * 0.35, h[v]]
            base = len(V)
            for a in cu:
                for b in cv:
                    p = np.zeros(3)
                    p[axis], p[u], p[v] = sign * h[axis], a, b
                    V.append(p)
            f = grid_faces(len(cu), len(cv), wrap=False) + base
            F.append(f if (sign > 0) == (axis == 1) else f[:, ::-1])
    V = np.array(V)
    inner = np.clip(V, -(h - r), h - r)
    d = V - inner
    N = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    P = inner + N * r
    if jitter:
        rnd = np.random.default_rng(seed)
        P = P * (1.0 + rnd.uniform(-jitter, jitter, 3))
    g = Geo(P, N, col, np.vstack(F))
    return g.move(t, **kw) if kw else Geo(g.V + np.asarray(t, float), g.N, g.C, g.F)


# ------------------------------------------------------------------ trees and plants
@lru_cache(maxsize=None)
def pine(variant=0):
    rnd = random.Random(100 + variant)
    parts = [cylinder(0, 0, 0, 0.095, 0.065, 0.40, rgb(122, 80, 46), 10)]
    tiers = 4
    deep, mid, light = rgb(34, 72, 36), rgb(52, 96, 42), rgb(92, 136, 50)
    seg, lobes = 54, 9
    for i in range(tiers):
        k = i / (tiers - 1)
        R = 0.37 - 0.19 * k + rnd.uniform(-0.012, 0.012)
        zb = 0.24 + 0.205 * i
        h = 0.34 - 0.04 * i
        prof = [(0.03, 1.12, 0.0, deep), (0.30, 0.80, 0.15, deep), (0.58, 0.50, 0.45, mid), (0.84, 0.23, 0.8, mid),
                (1.00, 0.04, 1.0, light), (0.97, -0.06, 1.0, light), (0.78, -0.02, 0.7, deep), (0.45, 0.09, 0.3, deep * 0.7),
                (0.12, 0.16, 0.0, deep * 0.6)]
        phase = rnd.uniform(0, math.tau)
        th = np.arange(seg) * math.tau / seg + phase
        lobe = np.abs(np.sin((th - phase) * lobes / 2.0)) ** 0.55
        V, C = [], []
        for rf, zf, w, col in prof:
            rr = R * rf * (1.0 + w * 0.22 * (lobe - 0.62))
            zz = zb + h * zf - w * 0.035 * lobe
            V.append(np.c_[rr * np.cos(th), rr * np.sin(th), zz])
            C.append(col * (0.86 + 0.24 * lobe * w + 0.14 * (1 - w))[:, None])
        parts.append(Geo(np.vstack(V), None, np.vstack(C) * (1.0 + 0.05 * k), grid_faces(len(prof), seg)[:, ::-1]))
    parts.append(Geo(*cone_tip(0, 0, 0.24 + 0.205 * 3 + 0.255, 0.055, 0.17)))
    g = merge(parts)
    g.S = np.clip(g.V[:, 2] - 0.3, 0, None) * 0.016
    return g


def cone_tip(x, y, z, r, h, n=12):
    th = np.arange(n) * math.tau / n
    V = np.vstack([np.c_[x + r * np.cos(th), y + r * np.sin(th), np.full(n, z)], [(x, y, z + h)]])
    F = [(j, (j + 1) % n, n) for j in range(n)]
    return V, None, rgb(80, 122, 46), F


def leaf_blob(centre, radius, count, size, deep, light, seed):
    """A clump of foliage: a dark core covered in small leaves that all share the clump's soft lighting."""
    rnd = np.random.default_rng(seed)
    V0, F0 = icosphere(2)
    core = Geo(V0 * radius * 0.82 + centre, V0, deep * 0.85, F0)
    i = np.arange(count) + 0.5
    zz = 1 - 2 * i / count
    ph = i * math.pi * (3 - 5 ** 0.5)
    n = np.c_[np.sqrt(1 - zz * zz) * np.cos(ph), np.sqrt(1 - zz * zz) * np.sin(ph), zz]
    n = n + rnd.normal(0, 0.14, n.shape)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    a = np.cross(n, [0.31, 0.77, 0.55])
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = np.cross(n, a)
    ang = rnd.uniform(0, math.tau, count)[:, None]
    u, v = a * np.cos(ang) + b * np.sin(ang), -a * np.sin(ang) + b * np.cos(ang)
    p = centre + n * radius * rnd.uniform(0.90, 1.08, count)[:, None]
    s = size * rnd.uniform(0.75, 1.3, count)[:, None]
    q = np.stack([p + u * s, p + v * s * 0.62 + n * s * 0.25, p - u * s, p - v * s * 0.62 + n * s * 0.25], 1).reshape(-1, 3)
    k = np.clip(0.5 + 0.6 * n[:, 2] + rnd.uniform(-0.22, 0.22, count), 0, 1)[:, None]
    col = np.repeat(deep + (light - deep) * k, 4, axis=0)
    base = np.arange(count)[:, None] * 4
    F = np.vstack([base + [0, 1, 2], base + [0, 2, 3]])
    return merge([core, Geo(q, np.repeat(n, 4, axis=0), col, F)])


@lru_cache(maxsize=None)
def round_tree(variant=0):
    rnd = random.Random(200 + variant)
    deep, light = rgb(52, 92, 36), rgb(126, 164, 54)
    parts = [cylinder(0, 0, 0, 0.11, 0.07, 0.52, rgb(116, 76, 44), 10)]
    blobs = [((0, 0, 0.86), 0.34)]
    for i in range(5):
        a = i * math.tau / 5 + rnd.uniform(-0.3, 0.3)
        blobs.append(((0.25 * math.cos(a), 0.25 * math.sin(a), 0.70 + rnd.uniform(-0.06, 0.12)), rnd.uniform(0.20, 0.25)))
    blobs.append(((0.02, 0.03, 1.13), 0.22))
    for j, (c, r) in enumerate(blobs):
        parts.append(leaf_blob(np.array(c), r, int(1500 * r * r) + 30, 0.046, deep, light, variant * 31 + j))
    g = merge(parts)
    g.S = np.clip(g.V[:, 2] - 0.4, 0, None) * 0.012
    return g


@lru_cache(maxsize=None)
def bush(variant=0):
    rnd = random.Random(300 + variant)
    deep, light = rgb(52, 94, 38), rgb(122, 160, 52)
    parts = [leaf_blob(np.array((0, 0, 0.11)), 0.15, 80, 0.036, deep, light, variant)]
    for i in range(3):
        a = i * 2.1 + rnd.uniform(0, 1)
        parts.append(leaf_blob(np.array((0.13 * math.cos(a), 0.13 * math.sin(a), 0.06)), 0.10, 40, 0.032, deep, light,
                               variant * 7 + i + 1))
    g = merge(parts)
    g.S = np.clip(g.V[:, 2], 0, None) * 0.01
    return g


@lru_cache(maxsize=None)
def tuft(variant=0):
    """A clump of curved grass blades, one tile high (instances scale it down). Coloured by the instance."""
    rnd = random.Random(400 + variant)
    V, N, C, F, S = [], [], [], [], []
    for b in range(6):
        a = rnd.uniform(0, math.tau)
        bx, by = rnd.uniform(-0.42, 0.42), rnd.uniform(-0.42, 0.42)
        lean, h, w = rnd.uniform(0.15, 0.6), rnd.uniform(0.65, 1.0), rnd.uniform(0.09, 0.14)
        dx, dy, base = math.cos(a), math.sin(a), len(V)
        for k, (t, wk) in enumerate(((0.0, 1.0), (0.55, 0.7), (1.0, 0.0))):
            c = (bx + dx * lean * t * t, by + dy * lean * t * t, h * (t - 0.18 * t * t * lean))
            for side in ((-1, 1) if wk else (0,)):
                V.append((c[0] - dy * w * wk * side, c[1] + dx * w * wk * side, c[2]))
                N.append((dx * 0.25, dy * 0.25, 1.0))
                C.append((0.86 + 0.34 * t,) * 3)
                S.append(t * t)
        F += [(base, base + 1, base + 3), (base, base + 3, base + 2), (base + 2, base + 3, base + 4)]
    N = np.array(N)
    return Geo(V, N / np.linalg.norm(N, axis=1, keepdims=True), np.array(C), F, np.array(S) * 0.16)


@lru_cache(maxsize=None)
def flower(colour):
    col = np.array(colour, float) / 255.0
    parts = [cylinder(0, 0, 0, 0.006, 0.005, 0.085, rgb(92, 134, 48), 5)]
    for i in range(5):
        a = i * math.tau / 5
        c, s = math.cos(a), math.sin(a)
        V = [(0, 0, 0.088), (0.030 * c + 0.020 * s, 0.030 * s - 0.020 * c, 0.096), (0.058 * c, 0.058 * s, 0.094),
             (0.030 * c - 0.020 * s, 0.030 * s + 0.020 * c, 0.096)]
        parts.append(Geo(V, np.tile((0, 0, 1.0), (4, 1)), col, [(0, 1, 2), (0, 2, 3)]))
    V, F = icosphere(1)
    parts.append(Geo(V * (0.016, 0.016, 0.011) + (0, 0, 0.098), V, rgb(250, 190, 40), F))
    g = merge(parts)
    g.S = np.clip(g.V[:, 2], 0, None) * 0.09
    return g


# ------------------------------------------------------------------ rocks
@lru_cache(maxsize=None)
def boulder(variant=0, sub=4, grass_cap=False):
    """A chiselled rock: a sphere cut by random flat planes, with soft edges."""
    rnd = np.random.default_rng(500 + variant)
    V, F = icosphere(sub)
    V = V.copy()
    cuts = rnd.normal(size=(17, 3))
    cuts /= np.linalg.norm(cuts, axis=1, keepdims=True)
    cuts[0] = (0.04, -0.03, 1.0)
    for n, d in zip(cuts, rnd.uniform(0.70, 0.90, len(cuts))):
        n = n / np.linalg.norm(n)
        over = np.clip(V @ n - d, 0, None)
        V -= over[:, None] * n
    V[:, 2] = np.where(V[:, 2] < -0.45, -0.45 + (V[:, 2] + 0.45) * 0.1, V[:, 2])
    V += (np.sin(V @ (7.1, 3.3, 5.7)) * np.sin(V @ (-4.2, 8.9, 2.1)))[:, None] * V * 0.010
    N = smooth_normals(V, F)
    base = rgb(172, 163, 152)
    tone = 0.95 + 0.07 * np.sin(V @ (9.0, 5.0, 3.0)) * np.sin(V @ (-3.0, 11.0, 7.0))
    low = np.clip((V[:, 2] + 0.45) / 0.5, 0, 1)
    C = base[None, :] * (tone * (0.74 + 0.26 * low))[:, None]
    if grass_cap:
        cap = np.clip((N[:, 2] - 0.80 + 0.06 * np.sin(V[:, 0] * 11) * np.cos(V[:, 1] * 13)) * 14, 0, 1)[:, None]
        C = C * (1 - cap) + rgb(128, 164, 56) * cap
    else:
        moss = (np.clip(1 - (V[:, 2] + 0.45) / 0.28, 0, 1) * 0.5)[:, None]
        C = C * (1 - moss) + rgb(104, 128, 58) * moss
    V = V + (0, 0, 0.45)
    return Geo(V, N, C, F)


# ------------------------------------------------------------------ the cabin
@lru_cache(maxsize=None)
def cabin():
    """Front (the gable with the door) faces -y."""
    rnd = random.Random(7)
    W, D, Hw, rise = 0.74, 0.70, 0.40, 0.34
    base_h = 0.13
    cream, timber, dark = rgb(230, 208, 164), rgb(112, 72, 40), rgb(56, 38, 28)
    parts = []
    for row in range(2):                                                       # stone footing
        z = 0.035 + row * 0.066
        for side, length in ((0, W), (1, D), (2, W), (3, D)):
            x = -length / 2 + (0.05 if row else 0.0)
            while x < length / 2 - 0.02:
                w = rnd.uniform(0.09, 0.15)
                w = min(w, length / 2 - x)
                c = x + w / 2
                pos = [(c, -D / 2, z), (W / 2, c, z), (c, D / 2, z), (-W / 2, c, z)][side]
                size = (w * 0.96, 0.10, 0.064) if side % 2 == 0 else (0.10, w * 0.96, 0.064)
                k = rnd.uniform(0.84, 1.10)
                parts.append(rounded_box(*size, 0.022, rgb(150, 143, 134) * k, pos))
                x += w
    zc = base_h + Hw / 2
    parts.append(rounded_box(W - 0.04, D - 0.04, Hw, 0.012, cream, (0, 0, zc)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(rounded_box(0.075, 0.075, Hw + 0.02, 0.016, timber, (sx * (W / 2 - 0.02), sy * (D / 2 - 0.02), zc)))
    for z in (base_h + 0.02, base_h + Hw):
        for sy in (-1, 1):
            parts.append(rounded_box(W + 0.02, 0.055, 0.055, 0.014, timber, (0, sy * (D / 2 - 0.012), z)))
        for sx in (-1, 1):
            parts.append(rounded_box(0.055, D + 0.02, 0.055, 0.014, timber, (sx * (W / 2 - 0.012), 0, z)))
    top = base_h + Hw
    slope = math.atan2(rise, W / 2 + 0.02)
    for sy in (-1, 1):                                                          # gable ends
        y = sy * (D / 2 - 0.035)
        tri = [(-W / 2 + 0.02, y, top), (W / 2 - 0.02, y, top), (0, y, top + rise - 0.03)]
        f = [(0, 1, 2)] if sy < 0 else [(0, 2, 1)]
        parts.append(Geo(tri, np.tile((0, sy, 0), (3, 1)), cream, f))
        for sx in (-1, 1):
            L = math.hypot(W / 2, rise)
            parts.append(rounded_box(L, 0.05, 0.05, 0.012, timber).move((sx * W / 4, y + sy * 0.012, top + rise / 2 - 0.025), ry=sx * slope))
        parts.append(rounded_box(0.045, 0.045, rise * 0.8, 0.01, timber, (0, y + sy * 0.012, top + rise * 0.4)))
    L = math.hypot(W / 2 + 0.10, rise * (1 + 0.10 / (W / 2)))
    for sx in (-1, 1):                                                          # roof boards
        n_boards, depth = 7, D + 0.20
        for i in range(n_boards):
            y = -depth / 2 + (i + 0.5) * depth / n_boards
            k = rnd.uniform(0.86, 1.12)
            ln = L * rnd.uniform(0.97, 1.04)
            mid = (sx * (ln / 2) * math.cos(slope), y, top + rise + 0.045 - (ln / 2) * math.sin(slope) + rnd.uniform(-0.004, 0.006))
            parts.append(rounded_box(ln, depth / n_boards * 0.93, 0.045, 0.014, rgb(166, 106, 58) * k).move(mid, ry=sx * slope))
        for y in (-(D + 0.20) / 2 - 0.005, (D + 0.20) / 2 + 0.005):              # barge boards
            mid = (sx * (L / 2) * math.cos(slope), y, top + rise + 0.045 - (L / 2) * math.sin(slope))
            parts.append(rounded_box(L + 0.03, 0.04, 0.066, 0.012, timber).move(mid, ry=sx * slope))
    parts.append(rounded_box(0.075, D + 0.26, 0.06, 0.02, rgb(128, 80, 44), (0, 0, top + rise + 0.07)))
    fy = -D / 2 + 0.008                                                         # door and windows on the front
    parts.append(rounded_box(0.22, 0.035, 0.31, 0.01, timber, (0.08, fy, base_h + 0.15)))
    for i in range(3):
        parts.append(rounded_box(0.052, 0.035, 0.27, 0.008, rgb(142, 90, 50) * (0.92 + 0.08 * (i % 2)), (0.024 + i * 0.056, fy - 0.012, base_h + 0.135)))
    parts.append(rounded_box(0.018, 0.02, 0.018, 0.006, rgb(230, 190, 80), (0.14, fy - 0.036, base_h + 0.14)))

    def window(pos, along_x=True):
        x, y, z = pos
        w, t = 0.15, 0.03
        sz = (lambda a, b, c: (a, b, c)) if along_x else (lambda a, b, c: (b, a, c))
        parts.append(rounded_box(*sz(w, t, w), 0.008, dark, pos))
        for dz in (-w / 2, w / 2):
            parts.append(rounded_box(*sz(w + 0.04, t + 0.018, 0.03), 0.008, timber, (x, y, z + dz)))
        for d in (-w / 2, 0.0, w / 2):
            off = (d, 0, 0) if along_x else (0, d, 0)
            parts.append(rounded_box(*sz(0.02 if d == 0 else 0.03, t + 0.016, w), 0.006, timber, (x + off[0], y + off[1], z)))
    window((-0.20, fy, base_h + 0.22))
    window((W / 2 - 0.008, 0.02, base_h + 0.22), False)
    window((-W / 2 + 0.008, 0.02, base_h + 0.22), False)
    parts.append(rounded_box(0.30, 0.13, 0.05, 0.016, rgb(160, 152, 140), (0.08, -D / 2 - 0.09, 0.025)))
    return merge(parts)


def flag_pole():
    V, F = icosphere(2)
    return merge([cylinder(0, 0, 0, 0.022, 0.018, 1.22, rgb(150, 104, 62), 8),
                  Geo(V * 0.042 + (0, 0, 1.25), V, rgb(248, 200, 72), F)])


def flag(colour):
    n, m, w, h = 16, 7, 0.46, 0.27
    V, C, S = [], [], []
    for i in range(n):
        u = i / (n - 1)
        for j in range(m):
            v = j / (m - 1)
            V.append((u * w, 0.0, 1.20 - v * h * (1 - 0.18 * u) - 0.02 * u))
            C.append(np.array(colour, float) / 255.0 * (1.0 + 0.08 * math.sin(u * 9.0)))
            S.append(-u)                                                        # negative sway = cloth
    F = grid_faces(n, m, wrap=False)
    return Geo(V, np.tile((0, -1.0, 0), (n * m, 1)), np.array(C), F, np.array(S))


def from_game(mesh):
    """One of the game's own flat-shaded quad meshes as triangles."""
    V, F = np.asarray(mesh.V, float), np.asarray(mesh.F, int)
    N = np.asarray(mesh.N, float)
    C = np.asarray(mesh.C, float) / 255.0
    P = V[F].reshape(-1, 3)
    base = np.arange(len(F))[:, None] * 4
    T = np.vstack([base + [0, 1, 2], base + [0, 2, 3]])
    return Geo(P, np.repeat(N, 4, axis=0), np.repeat(C, 4, axis=0), T)
