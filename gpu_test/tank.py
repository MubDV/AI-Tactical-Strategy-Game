"""The tank: a chunky toy-like heavy tank with a huge boxy turret on a short wide hull. Built in code.

x is forward, y is its left, z is up; one unit is one board tile. Flat armour with bevelled, slightly worn edges."""
from __future__ import annotations

import math
import random
from functools import lru_cache

import numpy as np

from . import meshes as M

PAINTS = {"blue": ((78, 104, 140), (70, 132, 236)),            # (armour, team markings)
          "red": ((140, 80, 70), (226, 58, 46)),
          "grey": ((100, 106, 112), (196, 70, 54))}


# ------------------------------------------------------------------ shapes
def _hull(P):
    """Triangles of the convex hull of the points (outward)."""
    d = P - P.mean(axis=0)
    a = int(np.argmax((d ** 2).sum(axis=1)))
    b = int(np.argmax(((P - P[a]) ** 2).sum(axis=1)))
    c = int(np.argmax((np.cross(P - P[a], P[b] - P[a]) ** 2).sum(axis=1)))
    n = np.cross(P[b] - P[a], P[c] - P[a])
    e = int(np.argmax(np.abs((P - P[a]) @ n)))
    mid = P[[a, b, c, e]].mean(axis=0)
    F, N, D = [], [], []

    def add(i, j, k):
        nn = np.cross(P[j] - P[i], P[k] - P[i])
        nn = nn / max(np.linalg.norm(nn), 1e-30)
        if nn @ (mid - P[i]) > 0:
            j, k, nn = k, j, -nn
        F.append((i, j, k))
        N.append(nn)
        D.append(nn @ P[i])

    for tri in ((a, b, c), (a, b, e), (a, c, e), (b, c, e)):
        add(*tri)
    for p in range(len(P)):
        if p in (a, b, c, e):
            continue
        seen = np.flatnonzero(np.array(N) @ P[p] - np.array(D) > 1e-11)
        if not len(seen):
            continue
        edges = {(F[s][k], F[s][(k + 1) % 3]) for s in seen for k in range(3)}
        gone = set(seen.tolist())
        F2 = [(f, nn, dd) for s, (f, nn, dd) in enumerate(zip(F, N, D)) if s not in gone]
        F[:], N[:], D[:] = [x[0] for x in F2], [x[1] for x in F2], [x[2] for x in F2]
        for i, j in edges:
            if (j, i) not in edges:
                add(i, j, p)
    return np.array(F)


def solid(points, r, col, wear=0.24):
    """A convex block through `points`, every edge and corner rounded off with radius `r`."""
    pts = np.asarray(points, float)
    rnd = np.random.default_rng(1)
    raw = pts + rnd.uniform(-1e-7, 1e-7, pts.shape)
    flats = []
    for i, j, k in _hull(raw):
        n = np.cross(raw[j] - raw[i], raw[k] - raw[i])
        n /= np.linalg.norm(n)
        if not any(n @ m > 0.9999 for m in flats):
            flats.append(n)
    flats = np.array(flats)
    dirs = np.vstack([M.icosphere(2)[0], flats])
    reach = pts @ dirs.T                                                          # which corner each direction belongs to
    who, which = np.nonzero(reach >= reach.max(axis=0, keepdims=True) - 2e-4)
    V = pts[who] + dirs[which] * r
    N = dirs[which]
    F = _hull(V + rnd.uniform(-1e-8, 1e-8, V.shape))
    used = np.unique(F)
    back = np.zeros(len(V), int)
    back[used] = np.arange(len(used))
    V, N, F = V[used], N[used], back[F]
    edge = np.clip((1.0 - (N @ flats.T).max(axis=1)) * 14.0, 0, 1)                # 0 on a face, 1 on a rounded edge
    C = np.asarray(col, float)[None, :] * (1.0 + wear * edge)[:, None]
    return M.Geo(V, N, C, F)


def box(size, col, at=(0, 0, 0), r=0.008, wear=0.5, **turn):
    g = M.rounded_box(*size, r, col)
    g.C = g.C * (1.0 + wear * (1.0 - np.abs(g.N).max(axis=1)))[:, None]
    return g.move(at, **turn)


def lathe(profile, col, at=(0, 0, 0), axis="z", n=36):
    """Turn a profile of (along, radius) points round an axis. Each step keeps its own normal, so the steps stay crisp."""
    th = np.arange(n) * math.tau / n
    cols = col if isinstance(col, list) else [col] * (len(profile) - 1)
    parts = []
    for (a0, r0), (a1, r1), c in zip(profile, profile[1:], cols):
        na, nr = -(r1 - r0), (a1 - a0)
        length = math.hypot(na, nr) or 1.0
        V = np.vstack([np.c_[r * np.cos(th), r * np.sin(th), np.full(n, a)] for a, r in ((a0, r0), (a1, r1))])
        N = np.tile(np.c_[nr * np.cos(th), nr * np.sin(th), np.full(n, na)] / length, (2, 1))
        parts.append(M.Geo(V, N, c, M.grid_faces(2, n)))
    g = M.merge(parts)
    turn = {"z": {}, "x": {"ry": math.pi / 2}, "y": {"rx": -math.pi / 2}, "-y": {"rx": math.pi / 2}}[axis]
    return g.move(at, **turn)


def bolt(at, col, s=0.012, axis="z"):
    return lathe([(0.0, s), (s * 0.55, s * 0.85), (s * 0.8, 0.0)], col, at, axis, 10)


def pipe(points, r, col, n=8):
    g = M.tube(points, [r] * len(points), col, n)
    g.C[:] = col
    return g


def star(radius, col, at, axis_sign):
    """A five-pointed star lying on a side face (facing +y or -y)."""
    a = np.arange(10) * math.tau / 10 + math.pi / 2
    rr = np.where(np.arange(10) % 2 == 0, radius, radius * 0.44)
    V = np.vstack([np.c_[rr * np.cos(a), np.zeros(10), rr * np.sin(a)], [(0, 0, 0)]]) + at
    F = [(10, i, (i + 1) % 10) for i in range(10)]
    return M.Geo(V, np.tile((0, axis_sign, 0), (11, 1)), col, F)


# ------------------------------------------------------------------ the running gear
def _belt_path():
    """Points (x, z) round the track, then spaced evenly: (position, direction) of every link."""
    pts = [(-0.27, 0.014), (0.27, 0.014)]
    for cx, cz, r, a0, a1 in ((0.335, 0.150, 0.108, -100, 90), (-0.345, 0.142, 0.100, 90, 260)):
        for t in np.linspace(math.radians(a0), math.radians(a1), 14):
            pts.append((cx + r * math.cos(t), cz + r * math.sin(t)))
        if cx > 0:
            pts += [(0.15, 0.247), (0.0, 0.236), (-0.17, 0.246)]                  # the top run sags a little
    pts.append(pts[0])
    pts = np.array(pts)
    seg = np.diff(pts, axis=0)
    ln = np.hypot(*seg.T)
    total = ln.sum()
    count = int(round(total / 0.043))
    out = []
    for s in np.arange(count) * total / count:
        i = int(np.searchsorted(np.cumsum(ln), s, side="right"))
        i = min(i, len(seg) - 1)
        f = (s - ln[:i].sum()) / max(ln[i], 1e-9)
        out.append((pts[i] + seg[i] * f, seg[i] / max(ln[i], 1e-9)))
    return out


def _running_gear(side, rnd):
    steel, pad, rubber, hub = M.rgb(82, 78, 78), M.rgb(120, 112, 104), M.rgb(48, 48, 52), M.rgb(128, 126, 124)
    y = side * 0.285
    axis = "y" if side > 0 else "-y"
    parts = []
    for (x, z), (dx, dz) in _belt_path():
        ang = -math.atan2(dz, dx)
        out = np.array([dz, 0.0, -dx])                                             # away from the wheels
        c = np.array([x, y, z])
        k = rnd.uniform(0.86, 1.12)
        parts.append(box((0.036, 0.165, 0.018), steel * k, c, 0.006, ry=ang))
        parts.append(box((0.016, 0.150, 0.014), pad * k, c + out * 0.013, 0.004, ry=ang))
        parts.append(box((0.016, 0.024, 0.026), steel * k * 0.9, c - out * 0.017, 0.004, ry=ang))
    for i, x in enumerate((-0.215, -0.072, 0.072, 0.215)):                          # road wheels
        face = y + side * (0.004 + 0.012 * (i % 2))
        parts.append(lathe([(-0.055, 0.0), (-0.055, 0.074), (-0.045, 0.084), (0.040, 0.084), (0.050, 0.074), (0.050, 0.064),
                            (0.040, 0.062), (0.030, 0.034), (0.052, 0.030), (0.064, 0.016), (0.064, 0.0)],
                           [rubber] * 5 + [hub * 0.8, hub * 0.9, hub * 0.7, hub * 1.2, hub * 1.2], (x, face, 0.104), axis, 32))
        for k in range(6):
            a = k * math.tau / 6 + i
            parts.append(bolt((x + 0.047 * math.cos(a), face + side * 0.036, 0.104 + 0.047 * math.sin(a)), hub * 1.25, 0.008, axis))
    for x, z, r, teeth in ((0.335, 0.150, 0.082, 13), (-0.345, 0.142, 0.076, 0)):   # drive sprocket and idler
        face = y + side * 0.012
        parts.append(lathe([(-0.05, 0.0), (-0.05, r), (0.048, r), (0.056, r * 0.86), (0.042, r * 0.78), (0.042, r * 0.40),
                            (0.068, r * 0.34), (0.076, r * 0.15), (0.076, 0.0)],
                           [steel, steel * 1.3, hub, hub * 0.7, hub * 0.55, hub * 1.1, hub * 1.2, hub * 1.2], (x, face, z), axis, 32))
        for k in range(teeth):
            a = k * math.tau / teeth
            parts.append(box((0.018, 0.022, 0.020), steel * 1.25, (x + r * 1.04 * math.cos(a), face + side * 0.042, z + r * 1.04 * math.sin(a)),
                             0.004, ry=-a))
        for k in range(5):
            a = k * math.tau / 5 + 0.3
            parts.append(bolt((x + r * 0.6 * math.cos(a), face + side * 0.042, z + r * 0.6 * math.sin(a)), hub * 1.2, 0.008, axis))
    return parts


# ------------------------------------------------------------------ the whole tank
def _sym(x, y, z):
    return [(x, y, z), (x, -y, z)]


@lru_cache(maxsize=None)
def tank(paint="blue"):
    armour, team = (M.rgb(*c) for c in PAINTS[paint])
    dark, black, steel = armour * 0.62, M.rgb(30, 30, 34), M.rgb(118, 116, 114)
    brass, glass, wood = M.rgb(186, 152, 84), M.rgb(214, 232, 240), M.rgb(128, 86, 52)
    cream = M.rgb(236, 226, 196)
    rnd = random.Random(11)
    parts = []
    for side in (-1, 1):
        parts += _running_gear(side, rnd)

    # hull
    parts.append(solid(_sym(-0.385, 0.165, 0.10) + _sym(0.34, 0.165, 0.085) + _sym(0.42, 0.165, 0.18) + _sym(0.40, 0.165, 0.27)
                       + _sym(-0.40, 0.165, 0.27), 0.008, dark))
    parts.append(solid(_sym(-0.415, 0.355, 0.280) + _sym(0.425, 0.355, 0.280) + _sym(0.425, 0.355, 0.300) + _sym(0.335, 0.345, 0.368)
                       + _sym(-0.395, 0.345, 0.368), 0.006, armour))
    for side in (-1, 1):
        # mud guards, with a team stripe along the edge
        parts.append(box((0.085, 0.175, 0.016), armour * 0.9, (0.468, side * 0.285, 0.268), ry=math.radians(28)))
        parts.append(box((0.070, 0.175, 0.016), armour * 0.9, (-0.462, side * 0.285, 0.270), ry=math.radians(-24)))
        parts.append(box((0.74, 0.010, 0.020), team, (-0.015, side * 0.368, 0.322)))
        for x in np.linspace(-0.36, 0.33, 8):
            parts.append(bolt((x, side * 0.367, 0.352), steel, 0.009, "y" if side > 0 else "-y"))
        # headlights
        parts.append(box((0.030, 0.030, 0.035), dark, (0.385, side * 0.275, 0.392)))
        parts.append(lathe([(-0.03, 0.0), (-0.026, 0.022), (0.0, 0.036), (0.030, 0.036), (0.034, 0.029), (0.022, 0.025), (0.026, 0.0)],
                           [dark] * 4 + [steel, glass * 1.25], (0.392, side * 0.275, 0.428), "x", 22))
        # tow loops
        parts.append(pipe([(0.415, side * 0.12, 0.215), (0.462, side * 0.12, 0.212), (0.478, side * 0.12, 0.178), (0.458, side * 0.12, 0.148),
                           (0.405, side * 0.12, 0.150)], 0.011, steel * 0.8))
        # exhausts
        parts.append(lathe([(0.0, 0.0), (0.0, 0.040), (0.15, 0.040), (0.16, 0.047), (0.19, 0.047), (0.195, 0.032), (0.14, 0.028), (0.14, 0.0)],
                           [dark, dark, steel, steel, steel, black, black], (-0.432, side * 0.095, 0.24), "z", 22))
        # tool boxes on the guards, with latches
        parts.append(box((0.155, 0.075, 0.050), dark * 1.15, (-0.245, side * 0.322, 0.402), 0.006))
        for dx in (-0.04, 0.04):
            parts.append(box((0.014, 0.010, 0.030), steel, (-0.245 + dx, side * 0.362, 0.410), 0.003))
    # shovel and crowbar on the right guard
    parts.append(pipe([(-0.08, -0.338, 0.392), (0.17, -0.338, 0.392)], 0.010, wood))
    parts.append(box((0.075, 0.055, 0.012), steel, (0.205, -0.338, 0.390)))
    parts.append(pipe([(-0.06, 0.338, 0.388), (0.22, 0.338, 0.388), (0.25, 0.322, 0.388)], 0.008, steel * 0.75))
    # engine deck louvres
    for k in range(5):
        parts.append(box((0.018, 0.30, 0.012), dark * 0.8, (-0.385 + k * 0.026, 0.0, 0.384), 0.004))
    # front plate: driver's visor, ball gun, spare links
    parts.append(box((0.030, 0.105, 0.045), dark, (0.405, 0.135, 0.318), 0.010, ry=math.radians(-52)))
    parts.append(box((0.010, 0.070, 0.010), black, (0.422, 0.135, 0.326), 0.002, ry=math.radians(-52)))
    parts.append(lathe([(-0.02, 0.046), (0.012, 0.042), (0.030, 0.028), (0.034, 0.0)], armour * 0.9, (0.405, -0.13, 0.310), "x", 24))
    parts.append(lathe([(0.0, 0.012), (0.085, 0.012), (0.085, 0.017), (0.105, 0.017), (0.105, 0.007), (0.085, 0.0)],
                       [steel, steel, steel, steel, black], (0.43, -0.13, 0.312), "x", 14))
    for k in range(3):
        parts.append(box((0.040, 0.062, 0.020), M.rgb(78, 70, 66), (0.437, -0.064 + k * 0.064, 0.214), 0.006, ry=math.radians(8)))
        parts.append(box((0.016, 0.050, 0.012), steel * 0.7, (0.459, -0.064 + k * 0.064, 0.212), 0.003, ry=math.radians(8)))

    # turret ring and turret
    first = len(parts)
    parts.append(lathe([(0.355, 0.245), (0.402, 0.245), (0.412, 0.225), (0.412, 0.0)], dark, (-0.02, 0, 0), "z", 48))
    shape = []
    for z, fx, fy, sx, sy, bx, by in ((0.408, 0.239, 0.190, 0.140, 0.299, -0.314, 0.245), (0.718, 0.239, 0.190, 0.140, 0.299, -0.314, 0.245),
                                      (0.768, 0.208, 0.168, 0.124, 0.268, -0.290, 0.220)):
        shape += _sym(fx, fy, z) + _sym(sx, sy, z) + _sym(-0.262, sy, z) + _sym(bx, by, z)
    parts.append(solid(shape, 0.009, armour))
    roof = len(parts)
    parts.append(box((0.32, 0.36, 0.012), armour * 0.94, (-0.06, 0, 0.750), 0.004))             # roof plate
    for x in (-0.19, -0.06, 0.07):
        for y in (-0.165, 0.165):
            parts.append(bolt((x, y, 0.755), steel, 0.011))
    parts[roof:] = [p.move((0, 0, 0.028)) for p in parts[roof:]]

    # gun: collar, mantlet, stepped barrel and a fat muzzle brake with a bore
    hexagon = [(-0.072, 0.108), (0.072, 0.108), (-0.135, 0.0), (0.135, 0.0), (-0.072, -0.108), (0.072, -0.108)]
    parts.append(solid([(x, y, 0.562 + z) for x in (0.235, 0.280) for y, z in hexagon], 0.006, armour * 0.9))
    for y in (-0.078, 0.078):
        for z in (0.482, 0.642):
            parts.append(bolt((0.286, y, z), steel, 0.012, "x"))
    parts.append(lathe([(0.0, 0.0), (0.0, 0.098), (0.032, 0.098), (0.054, 0.082), (0.078, 0.072), (0.090, 0.051), (0.195, 0.045),
                        (0.203, 0.054), (0.222, 0.054), (0.230, 0.036), (0.338, 0.033), (0.338, 0.054), (0.350, 0.062), (0.410, 0.062),
                        (0.420, 0.054), (0.420, 0.031), (0.352, 0.028), (0.352, 0.0)],
                       [armour * 0.8] * 5 + [armour * 1.08] * 3 + [steel * 0.75] * 3 + [armour * 0.85, armour, armour * 1.1,
                                                                                        steel, black, black], (0.270, 0, 0.562), "x", 36))
    for side in (-1, 1):
        parts.append(box((0.034, 0.010, 0.028), black, (0.648, side * 0.060, 0.562), 0.003))     # slots in the brake
    parts.append(box((0.030, 0.052, 0.026), black, (0.246, 0.140, 0.622), 0.006))                # sight
    parts.append(box((0.046, 0.066, 0.012), armour * 1.1, (0.262, 0.140, 0.642), 0.004))

    # turret sides: roundel with a star, hand rail, port
    for side in (-1, 1):
        y = side * 0.309
        axis = "y" if side > 0 else "-y"
        parts.append(lathe([(0.0, 0.088), (0.012, 0.082), (0.013, 0.0)], [cream, cream], (-0.055, y, 0.566), axis, 40))
        parts.append(lathe([(0.0, 0.070), (0.019, 0.068), (0.020, 0.0)], [team, team], (-0.055, y, 0.566), axis, 40))
        parts.append(star(0.052, cream, (-0.055, side * 0.3305, 0.566), side))
        parts.append(pipe([(-0.22, side * 0.308, 0.665), (-0.215, side * 0.342, 0.668), (0.085, side * 0.342, 0.668), (0.090, side * 0.308, 0.665)],
                          0.008, steel * 0.85))
        parts.append(lathe([(0.0, 0.030), (0.018, 0.027), (0.022, 0.0)], dark, (-0.215, y, 0.515), axis, 20))
        parts.append(box((0.085, 0.008, 0.016), team, (-0.06, side * 0.312, 0.458), 0.003))

    # stowage bin at the back of the turret
    parts.append(box((0.115, 0.375, 0.195), armour * 0.86, (-0.375, 0, 0.562), 0.007))
    parts.append(box((0.130, 0.390, 0.030), armour, (-0.377, 0, 0.668), 0.005))
    for y in (-0.11, 0.11):
        parts.append(box((0.010, 0.026, 0.060), steel, (-0.440, y, 0.618), 0.003))
    parts.append(pipe([(-0.445, -0.19, 0.50), (-0.445, 0.19, 0.50)], 0.008, dark))

    # commander's cupola with its lid standing open, and a second flat hatch
    cx, cy = -0.095, 0.075
    hatches = len(parts)
    parts.append(lathe([(0.750, 0.128), (0.775, 0.122), (0.778, 0.108), (0.832, 0.104), (0.842, 0.112), (0.856, 0.108), (0.860, 0.078),
                        (0.835, 0.072), (0.835, 0.0)], [armour, dark, armour, armour * 1.15, armour * 1.1, steel * 0.7, black, black],
                       (cx, cy, 0), "z", 40))
    for k in range(7):
        a = k * math.tau / 7 + 0.4
        parts.append(box((0.012, 0.042, 0.022), glass * 0.55, (cx + 0.106 * math.cos(a), cy + 0.106 * math.sin(a), 0.806), 0.003, rz=a))
    lid = M.merge([lathe([(-0.014, 0.0), (-0.014, 0.088), (-0.004, 0.096), (0.012, 0.092), (0.016, 0.066), (0.010, 0.060), (0.020, 0.030),
                          (0.022, 0.0)], [armour * 0.9, armour * 1.15, armour, armour * 0.85, dark, armour * 0.9, armour], axis="x"),
                   box((0.012, 0.085, 0.014), steel * 0.8, (0.024, 0, 0), 0.004)])
    parts.append(lid.move((cx - 0.150, cy, 0.950), ry=math.radians(-12)))
    parts.append(box((0.040, 0.060, 0.028), dark, (cx - 0.122, cy, 0.864), 0.008))
    parts.append(lathe([(0.750, 0.078), (0.770, 0.072), (0.780, 0.050), (0.781, 0.0)], [dark, armour, armour * 1.05], (-0.02, -0.12, 0), "z", 32))
    parts.append(box((0.012, 0.050, 0.012), steel, (-0.02, -0.12, 0.792), 0.004))
    parts.append(lathe([(0.750, 0.042), (0.772, 0.040), (0.786, 0.026), (0.792, 0.0)], armour * 0.9, (0.085, -0.02, 0), "z", 24))

    parts[hatches:] = [p.move((-cx, -cy, -0.750)).move(s=(1.14, 1.14, 1.05)).move((cx, cy, 0.778)) for p in parts[hatches:]]

    big = 1.09                                                                    # the turret is meant to look oversized
    parts[first:] = [p.move(s=big).move(((1 - big) * -0.04, 0, (1 - big) * 0.39)) for p in parts[first:]]

    # aerial with a team pennant
    parts.append(lathe([(0.0, 0.022), (0.030, 0.014), (0.032, 0.0)], dark, (-0.245, -0.175, 0.812), "z", 14))
    parts.append(pipe([(-0.245, -0.175, 0.82), (-0.262, -0.178, 1.01), (-0.29, -0.180, 1.18)], 0.0045, steel))
    flag = [(-0.290, -0.180, 1.18), (-0.280, -0.180, 1.095), (-0.405, -0.192, 1.130)]
    parts.append(M.Geo(flag, np.tile((0, -1.0, 0), (3, 1)), team * 1.1, [(0, 1, 2)]))

    g = M.merge(parts)
    g.C = np.clip(g.C * (0.80 + 0.20 * np.clip(g.V[:, 2] / 0.45, 0, 1))[:, None], 0, 1.4)    # grime low down
    return g
