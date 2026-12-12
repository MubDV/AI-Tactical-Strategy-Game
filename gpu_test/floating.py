"""The floating island's underside in high detail: layered rock cliffs, a drooping grass lip, roots and crystals."""
from __future__ import annotations

import math

import numpy as np

from . import meshes as M

# (radius factor, z) down the side of the island, then the tip
PROFILE = [(0.955, -0.06), (0.975, -0.35), (0.985, -0.95), (0.965, -1.8), (0.93, -2.7), (0.86, -3.6), (0.74, -4.6),
           (0.57, -5.8), (0.36, -7.0), (0.16, -8.2), (0.004, -9.3)]
# (depth where the layer ends, colour): topsoil, warm strata, then grey rock
LAYERS = [(-0.80, (108, 76, 52)), (-1.75, (172, 126, 84)), (-2.45, (134, 94, 66)), (-3.55, (164, 120, 84)),
          (-4.70, (140, 126, 122)), (-6.20, (118, 108, 114)), (-99.0, (98, 92, 108))]


def width_at(z):
    """The radius factor at depth z."""
    zs = np.array([p[1] for p in PROFILE])[::-1]
    fs = np.array([p[0] for p in PROFILE])[::-1]
    return np.interp(z, zs, fs)


def layer_colour(z):
    z = np.asarray(z, float)
    out = np.tile(M.rgb(*LAYERS[0][1]), z.shape + (1,))
    for (edge, _), (_, colour) in zip(LAYERS, LAYERS[1:]):
        k = np.clip((edge - z) / 0.22 + 0.5, 0, 1)[..., None]
        out = out * (1 - k) + M.rgb(*colour) * k
    return out


def cliff(rim, depth=1.0, around=240, down=80, inset=0.3):
    """The dark core behind the rocks, seen only in the gaps between them. `rim(theta)` is the radius of the edge,
    `depth` squashes it (1 = the big island)."""
    th = np.arange(around) * math.tau / around
    R = np.array([rim(t) for t in th])
    z = np.linspace(PROFILE[0][1], PROFILE[-1][1], down)
    Z, T = np.meshgrid(z, th, indexing="ij")
    F = width_at(Z)
    rough = 0.09 * np.sin(7 * T + 2.1 * Z) + 0.06 * np.sin(17 * T - 3.3 * Z)
    rad = np.maximum(R[None, :] * F + (rough - inset) * np.clip(F / 0.4, 0, 1) * np.clip(-Z / 0.5, 0, 1), 0.02)
    P = np.stack([rad * np.cos(T), rad * np.sin(T), Z * depth], axis=-1).reshape(-1, 3)
    C = layer_colour(Z + 0.16 * np.sin(3 * T + 0.7)) * 0.55
    return M.Geo(P, None, C.reshape(-1, 3), M.grid_faces(down, around))


def lip(rim, seed=2, scale=1.0, around=720):
    """The thick grass edge that droops over the rock in rounded tongues."""
    rnd = np.random.default_rng(seed)
    th = np.arange(around) * math.tau / around
    R = np.array([rim(t) for t in th])
    n = max(8, int(round(math.tau * R.mean() / (0.42 * scale))))
    s = th / math.tau * n + 0.22 * np.sin(th * 7.0)
    long = rnd.uniform(0.10, 0.46, n)[np.floor(s).astype(int) % n] * scale
    tongue = np.abs(np.sin(math.pi * s)) ** 0.55
    low = -0.20 * scale - long * tongue
    green, deep = M.rgb(116, 132, 40), M.rgb(58, 76, 30)
    out = 0.05 * tongue
    rows = [(-0.04, np.full(around, -0.003), M.rgb(94, 110, 36)),
            (0.10, np.full(around, -0.012), M.rgb(100, 118, 38)),
            (0.22, np.full(around, -0.065 * scale), green),
            (0.28 + out, np.full(around, -0.15 * scale), green),
            (0.26 + out, low * 0.75, green * 0.86),
            (0.20 + out, low, M.rgb(84, 104, 34)),
            (0.09, low + 0.035, deep),
            (-0.08, np.full(around, -0.22 * scale), deep * 0.7)]
    V, C = [], []
    for off, z, colour in rows:
        r = R + off * scale
        V.append(np.c_[r * np.cos(th), r * np.sin(th), z])
        C.append(np.tile(colour, (around, 1)) * (1.0 + 0.05 * np.sin(th * 41.0) + 0.04 * np.sin(th * 97.0))[:, None])
    return M.Geo(np.vstack(V), None, np.vstack(C), M.grid_faces(len(rows), around))


def lawn_disc(rim, around=96):
    """The flat grass top of a small island."""
    th = np.arange(around) * math.tau / around
    R = np.array([rim(t) for t in th])
    V = [np.c_[R * k * np.cos(th), R * k * np.sin(th), np.full(around, -0.003)] for k in (0.02, 0.35, 0.65, 0.86, 1.0)]
    return M.Geo(np.vstack(V), None, M.rgb(94, 110, 36), M.grid_faces(5, around))


def root(start, out, length, radius, seed):
    """A tapering root that leaves the rock, then hangs and curls."""
    rnd = np.random.default_rng(seed)
    t = np.linspace(0, 1, 28)
    side = np.cross(out, (0.0, 0.0, 1.0))
    a, b = rnd.uniform(0.12, 0.30), rnd.uniform(0, math.tau)
    wig = a * np.sin(t * rnd.uniform(5.0, 9.0) + b) * t
    pts = (np.asarray(start) - out * 0.25 + out * (0.85 * np.sin(t * math.pi * 0.55))[:, None]
           + side * wig[:, None] + np.c_[np.zeros_like(t), np.zeros_like(t), -length * t])
    return M.tube(pts, radius * (1.0 - t) ** 0.8 + 0.008, M.rgb(128, 90, 58), 10)


def spike(variant, stretch):
    """A rock that hangs down from its wide end (at z = 0) to a blunt point."""
    g = M.boulder(variant, 4, False)
    V = g.V - (0.0, 0.0, 0.47)
    down = np.clip((V[:, 2] + 0.5) / 1.4, 0, 1)                             # 0 at the root, 1 at the point
    V = np.c_[V[:, :2] * (1.0 - 0.86 * down ** 1.2)[:, None], -(V[:, 2] + 0.3) * stretch]
    F = g.F[:, ::-1]                                                        # mirrored, so turn the triangles back
    return M.Geo(V, None, g.C, F)


def crystal(h, r):
    """A six-sided crystal with a pointed end, standing along +z, flat faces."""
    a = np.arange(6) * math.tau / 6
    low = np.c_[r * np.cos(a), r * np.sin(a), np.zeros(6)]
    top = np.c_[r * 0.90 * np.cos(a), r * 0.90 * np.sin(a), np.full(6, 0.66 * h)]
    tip = np.array([0.0, 0.0, h])
    V, C = [], []
    for i in range(6):
        j = (i + 1) % 6
        for k, tri in enumerate(((low[i], low[j], top[j]), (low[i], top[j], top[i]), (top[i], top[j], tip))):
            V += list(tri)
            shade = (0.78, 0.92, 1.12)[i % 3] * (1.12 if k == 2 else 1.0)
            C += [np.minimum(M.rgb(100, 212, 242) * shade, 1.0)] * 3
    V = np.array(V)
    F = np.arange(len(V)).reshape(-1, 3)
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return M.Geo(V, np.repeat(N, 3, axis=0), np.array(C), F)
