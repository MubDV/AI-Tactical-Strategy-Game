"""The static world: the checkered lawn, the props on the board, the scenery around it, the sky and the hills.

Everything here is built once. `World.draw_background` paints the part that never needs sorting against the units (sky,
ground, shadows, flowers, the scenery outside the board); the props on the board come back as lit parts for the
renderer to sort together with the units. Scenery is placed with a fixed random seed, so every run looks the same.
"""
from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np
import pygame

from tactical_game.domain import Side

from . import constants as K
from . import models as M
from .camera import HALF, Camera
from .gamedata import BASES, BOARD_N, COVER, WALLS
from .gfx import hash01
from .look import CONTACT_MUL, SHADOW_MUL, ellipse_pts, grade_rgb, paint_clouds, soft_mask
from .scene3d import SHADOW_DIR, Batch, Part, place

HAZE = (238, 224, 172)
SKY_TOP, SKY_MID, SKY_LOW = (226, 178, 132), (248, 214, 150), (255, 236, 178)
LAWN_A, LAWN_B = (140, 202, 86), (102, 166, 60)
GRASS_A, GRASS_B = (108, 168, 64), (92, 150, 56)
BOARD_EDGE = (176, 220, 112)
FLOWER_COLORS = [(250, 246, 226), (255, 222, 96), (255, 156, 184), (255, 150, 70), (210, 150, 240), (255, 255, 255)]


def cell_xy(row: float, col: float) -> Tuple[float, float]:
    return col - HALF, HALF - row


def _hull(pts):
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def shadow_polygon(x: float, y: float, r: float, height: float, k: float = 0.7, n: int = 10):
    """Ground outline of a shadow: the foot of the object stretched along the sun's shadow direction."""
    vx, vy = SHADOW_DIR[0] * height * k, SHADOW_DIR[1] * height * k
    pts = []
    for i in range(n):
        a = math.tau * i / n
        pts.append((round(x + r * math.cos(a), 4), round(y + r * math.sin(a), 4)))
        pts.append((round(x + vx + 0.35 * r * math.cos(a), 4), round(y + vy + 0.35 * r * math.sin(a), 4)))
    return _hull(pts)


class World:
    def __init__(self):
        self.shadows: List[list] = []                       # polygons (world x, y) of static shadows
        self.contact: List[tuple] = []                      # (x, y, radius) where something stands on the ground
        self.props: List[Part] = []                         # lit parts on the board: sorted together with the units
        self.decor = Batch()                                # scenery outside the board: painted behind everything
        self._ground = self._build_ground()
        self._flowers = self._build_flowers()
        self._build_props()
        self._build_decor()
        self.shadow_world = [np.array(p, dtype=np.float64) for p in self.shadows]
        self._sky = {}
        self._cache = None

    # ---------------------------------------------------------------- ground
    def _build_ground(self):
        quads, cols, kinds = [], [], []

        def add(x0, y0, x1, y1, col, kind):
            quads.append((x0, y0, x1, y1))
            cols.append(col)
            kinds.append(kind)

        def jit(c, i, j, amt):
            k = 1.0 + (hash01(i, j, 17) - 0.5) * 2 * amt
            return (c[0] * k, c[1] * k, c[2] * k)

        for r in range(BOARD_N):                                    # the 8x8 lawn, each tile in 2x2 patches
            for c in range(BOARD_N):
                base = LAWN_A if (r + c) % 2 == 0 else LAWN_B
                x, y = cell_xy(r, c)
                for a in range(2):
                    for b in range(2):
                        add(x - 0.5 + a * 0.5, y - 0.5 + b * 0.5, x + a * 0.5, y + b * 0.5,
                            jit(base, r * 2 + a, c * 2 + b, 0.035), 0)
        inner = BOARD_N / 2.0
        for size, ext in ((1.0, 9), (2.0, 25), (8.0, 72)):             # rings of ever bigger cells around the lawn
            n = int(2 * ext / size)
            for i in range(n):
                for j in range(n):
                    x0, y0 = -ext + i * size, -ext + j * size
                    if abs(x0 + size / 2) < inner and abs(y0 + size / 2) < inner:
                        continue
                    if size > 1.0:
                        prev = {2.0: 9, 8.0: 25}[size]
                        if abs(x0 + size / 2) < prev and abs(y0 + size / 2) < prev:
                            continue
                    v = 0.5 * hash01(int(x0 * 2), int(y0 * 2), 5) + 0.5 * hash01(int(x0 / 3), int(y0 / 3), 6)
                    base = (GRASS_A[0] + (GRASS_B[0] - GRASS_A[0]) * v, GRASS_A[1] + (GRASS_B[1] - GRASS_A[1]) * v,
                            GRASS_A[2] + (GRASS_B[2] - GRASS_A[2]) * v)
                    add(x0, y0, x0 + size, y0 + size, jit(base, i, j, 0.03), 1)
        Q = np.array(quads)
        return {"q": Q, "c": np.array(cols, dtype=np.float64), "centre": np.c_[(Q[:, 0] + Q[:, 2]) / 2, (Q[:, 1] + Q[:, 3]) / 2]}

    def _build_flowers(self):
        rnd = random.Random(11)
        pts = []
        for _ in range(70):                                           # on and around the lawn
            pts.append((rnd.uniform(-4.4, 4.4), rnd.uniform(-4.4, 4.4)))
        for _ in range(90):
            x, y = rnd.uniform(-14, 14), rnd.uniform(-14, 14)
            if abs(x) > 4.6 or abs(y) > 4.6:
                pts.append((x, y))
        P = np.array(pts)
        cols = np.array([FLOWER_COLORS[rnd.randrange(len(FLOWER_COLORS))] for _ in pts])
        return P, cols

    # ---------------------------------------------------------------- props on the board
    def _shadow(self, x, y, r, h, k=0.7):
        self.shadows.append(shadow_polygon(x, y, r, h, k))
        self.contact.append((x, y, r))

    def _build_props(self):
        rnd = random.Random(5)
        for (r, c) in sorted(WALLS):
            x, y = cell_xy(r, c)
            v = (r * 3 + c) % 4
            sc = 1.0 + 0.1 * (v % 2)
            self.props.append(place(M.boulder(v, True), x, y, 0.0, yaw=rnd.uniform(0, math.tau), scale=sc))
            self._shadow(x, y, 0.45 * sc, 0.86 * sc, 0.8)
            for k, (dx, dy) in enumerate(((0.36, -0.34), (-0.4, 0.28))):
                self.props.append(place(M.pebble(k + v), x + dx, y + dy, 0.0, yaw=rnd.uniform(0, 6.28), scale=1.2))
                self._shadow(x + dx, y + dy, 0.1, 0.1, 0.8)
        for (r, c) in sorted(COVER):
            x, y = cell_xy(r, c)
            spots = [(-0.24, -0.20), (0.24, -0.16), (-0.02, 0.24), (0.26, 0.28)]
            for i, (dx, dy) in enumerate(spots[:3 + ((r + c) % 2)]):
                dx += rnd.uniform(-0.05, 0.05)
                dy += rnd.uniform(-0.05, 0.05)
                sc = rnd.uniform(0.84, 1.08)
                self.props.append(place(M.pine((r + c + i) % 3), x + dx, y + dy, 0.0, yaw=rnd.uniform(0, 6.28), scale=sc))
                self._shadow(x + dx, y + dy, 0.17 * sc, 0.86 * sc, 0.85)
            bx, by = (-0.3, 0.12)
            self.props.append(place(M.bush((r + c) % 3), x + bx, y + by, 0.0, yaw=rnd.uniform(0, 6.28)))
            self._shadow(x + bx, y + by, 0.2, 0.24, 0.6)
        for side, (r, c) in BASES.items():
            x, y = cell_xy(r, c)
            yaw = 0.0 if side == Side.HUMAN else math.pi
            self.props.append(place(M.house(1 if side == Side.HUMAN else 2), x, y, 0.0, yaw=yaw))
            self.props.append(place(M.flag_pole(), x, y, 0.0, yaw=yaw))
            self._shadow(x, y, 0.42, 0.87, 0.7)
        for _ in range(26):                                           # grass tufts and pebbles on the lawn
            x, y = rnd.uniform(-3.9, 3.9), rnd.uniform(-3.9, 3.9)
            if self._near_prop(x, y):
                continue
            self.props.append(place(M.tuft(rnd.randrange(3)), x, y, 0.0, yaw=rnd.uniform(0, 6.28), scale=rnd.uniform(0.8, 1.2)))

    def _near_prop(self, x, y) -> bool:
        for (r, c) in list(WALLS) + list(COVER) + list(BASES.values()):
            cx, cy = cell_xy(r, c)
            if abs(cx - x) < 0.62 and abs(cy - y) < 0.62:
                return True
        return False

    # ---------------------------------------------------------------- scenery outside the board
    def _build_decor(self):
        rnd = random.Random(23)
        placed: List[Tuple[float, float, float]] = []

        def free(x, y, r):
            if abs(x) < 4.9 and abs(y) < 4.9:
                return False
            return all((x - px) ** 2 + (y - py) ** 2 > (r + pr) ** 2 for px, py, pr in placed)

        def fog_for(x, y):
            return (HAZE, max(0.0, min(0.62, (math.hypot(x, y) - 14.0) / 48.0)))

        def put(mesh, x, y, r, yaw, scale, shadow_h=None, fog=True):
            placed.append((x, y, r * scale))
            self.decor.add(place(mesh, x, y, 0.0, yaw=yaw, scale=scale, fog=fog_for(x, y) if fog else None))
            if shadow_h:
                self._shadow(x, y, r * scale * 0.7, shadow_h * scale, 0.85)

        for k in range(7):                                            # big boulders with grass caps, like the reference
            for _ in range(40):
                a = rnd.uniform(0, math.tau)
                d = rnd.uniform(8.0, 14.0)
                x, y = d * math.cos(a), d * math.sin(a)
                sc = rnd.uniform(1.5, 2.4)
                if free(x, y, 0.5 * sc):
                    put(M.boulder(k % 4, True), x, y, 0.5, rnd.uniform(0, 6.28), sc, 0.86)
                    for j in range(2):
                        px, py = x + rnd.uniform(-1, 1) * sc * 0.7, y + rnd.uniform(-1, 1) * sc * 0.7
                        if free(px, py, 0.5):
                            put(M.boulder((k + j + 1) % 4, False), px, py, 0.5, rnd.uniform(0, 6.28), rnd.uniform(0.9, 1.5), 0.86)
                    break
        for _ in range(34):                                           # pines
            for _try in range(30):
                d = rnd.uniform(5.6, 17.0)
                a = rnd.uniform(0, math.tau)
                x, y = d * math.cos(a), d * math.sin(a)
                sc = rnd.uniform(0.95, 1.7)
                if free(x, y, 0.22 * sc):
                    put(M.pine(rnd.randrange(3)), x, y, 0.22, rnd.uniform(0, 6.28), sc, 0.86)
                    break
        for _ in range(8):                                            # round trees
            for _try in range(30):
                d = rnd.uniform(6.2, 15.0)
                a = rnd.uniform(0, math.tau)
                x, y = d * math.cos(a), d * math.sin(a)
                sc = rnd.uniform(1.1, 1.7)
                if free(x, y, 0.4 * sc):
                    put(M.round_tree(rnd.randrange(3)), x, y, 0.4, rnd.uniform(0, 6.28), sc, 1.1)
                    break
        for _ in range(14):                                           # bushes and stones
            for _try in range(30):
                d = rnd.uniform(5.4, 14.0)
                a = rnd.uniform(0, math.tau)
                x, y = d * math.cos(a), d * math.sin(a)
                if free(x, y, 0.25):
                    put(M.bush(rnd.randrange(3)), x, y, 0.22, rnd.uniform(0, 6.28), rnd.uniform(1.0, 1.5), 0.24)
                    break
        for _ in range(34):
            x, y = rnd.uniform(-15, 15), rnd.uniform(-15, 15)
            if free(x, y, 0.12):
                put(M.pebble(rnd.randrange(3)), x, y, 0.1, rnd.uniform(0, 6.28), rnd.uniform(1.0, 2.0))
        for _ in range(80):
            x, y = rnd.uniform(-12, 12), rnd.uniform(-12, 12)
            if free(x, y, 0.05):
                self.decor.add(place(M.tuft(rnd.randrange(3)), x, y, 0.0, yaw=rnd.uniform(0, 6.28), scale=rnd.uniform(0.9, 1.5)))
        for k in range(14):                                           # far hills and rocky peaks on the horizon
            a = math.tau * k / 14 + rnd.uniform(-0.2, 0.2)
            d = rnd.uniform(38, 56)
            x, y = d * math.cos(a), d * math.sin(a)
            sc = rnd.uniform(9.0, 16.0)
            rocky = k % 3 == 1
            self.decor.add(place(M.hill(k % 3, rocky), x, y, -0.5, yaw=rnd.uniform(0, 6.28), scale=sc * (1.1 if rocky else 1.0),
                                 fog=(HAZE, 0.42 + 0.2 * (d - 38) / 18)))

    # ---------------------------------------------------------------- drawing
    def sky(self, w: int, h: int) -> pygame.Surface:
        if (w, h) not in self._sky:
            s = pygame.Surface((w, h))
            for y in range(h):
                t = y / max(1, h - 1)
                a, b, u = (SKY_TOP, SKY_MID, t / 0.55) if t < 0.55 else (SKY_MID, SKY_LOW, (t - 0.55) / 0.45)
                s.fill(tuple(int(a[i] + (b[i] - a[i]) * u) for i in range(3)), (0, y, w, 1))
            glow = pygame.Surface((w, h), pygame.SRCALPHA)
            for i in range(10, 0, -1):                                   # the low sun, a soft glow
                pygame.draw.ellipse(glow, (255, 240, 190, 7), (int(w * 0.72) - i * w // 14, int(h * 0.04) - i * h // 20,
                                                                2 * i * w // 14, 2 * i * h // 20))
            s.blit(glow, (0, 0))
            paint_clouds(s)
            self._sky[(w, h)] = s
        return self._sky[(w, h)]

    def draw_background(self, surf: pygame.Surface, cam: Camera, ws: float, fine: bool = True):
        w, h = surf.get_size()
        surf.blit(self.sky(w, h), (0, 0))
        self._draw_ground(surf, cam, ws)
        self._draw_shadows(surf, cam, ws, fine)
        self._draw_flowers(surf, cam, ws)
        self.decor.draw(surf, cam, ws)

    def _draw_ground(self, surf, cam: Camera, ws: float):
        g = self._ground
        Q, C, ctr = g["q"], g["c"], g["centre"]
        corners = np.stack([Q[:, [0, 1]], Q[:, [2, 1]], Q[:, [2, 3]], Q[:, [0, 3]]], axis=1)      # (n, 4, 2)
        n = len(Q)
        P3 = np.concatenate([corners.reshape(-1, 2), np.zeros((n * 4, 1))], axis=1)
        sx, sy, zf = cam.project(P3, ws)
        sx, sy, zf = sx.reshape(n, 4), sy.reshape(n, 4), zf.reshape(n, 4)
        w, h = surf.get_size()
        vis = (zf.min(axis=1) > 0.5) & (sx.max(axis=1) > 0) & (sx.min(axis=1) < w) & (sy.max(axis=1) > 0) & (sy.min(axis=1) < h)
        d = np.hypot(ctr[:, 0] - cam.pos[0], ctr[:, 1] - cam.pos[1])
        fog = np.clip((d - 20.0) / 55.0, 0.0, 0.85)[:, None]
        col = np.clip(grade_rgb(C) * (1 - fog) + np.array(HAZE) * fog, 0, 255).astype(np.uint8)
        order = np.argsort(-d)                                          # far first (matters only for the huge outer cells)
        pts = np.rint(np.clip(np.nan_to_num(np.stack([sx, sy], axis=-1), nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)).astype(np.int32)
        draw = pygame.draw.polygon
        for i in order[vis[order]].tolist():
            draw(surf, col[i].tolist(), pts[i].tolist())
        edge = 0.07                                                      # a pale rim marks the edge of the lawn
        for (x0, y0, x1, y1) in ((-4, -4, 4, -4 + edge), (-4, 4 - edge, 4, 4), (-4, -4, -4 + edge, 4), (4 - edge, -4, 4, 4)):
            E = np.array([(x0, y0, 0.004), (x1, y0, 0.004), (x1, y1, 0.004), (x0, y1, 0.004)])
            ex, ey, ez = cam.project(E, ws)
            if ez.min() > 0.5:
                draw(surf, BOARD_EDGE, [(int(round(a)), int(round(b))) for a, b in zip(ex, ey)])

    def _draw_shadows(self, surf, cam: Camera, ws: float, fine: bool = True):
        """Soft cast shadows plus a gentle darkening where things meet the ground, multiplied onto the lawn in one go."""
        if not self.shadow_world:
            return
        shapes = []
        for x, y, r in self.contact:                                      # contact shading (drawn first, so shadows lie over it)
            ring = np.array(ellipse_pts(x, y, max(0.16, 1.9 * r), max(0.16, 1.9 * r), 12))
            pts = self._poly(cam, ring, 0.004, ws)
            if pts:
                shapes.append((pts, CONTACT_MUL))
        for poly in self.shadow_world:
            pts = self._poly(cam, poly, 0.006, ws)
            if pts:
                shapes.append((pts, SHADOW_MUL))
        mask = soft_mask(surf.get_size(), shapes, max(4, int(round(2.2 * ws))), fine=fine)
        surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

    @staticmethod
    def _poly(cam: Camera, pts_xy, z: float, ws: float):
        P3 = np.c_[np.asarray(pts_xy, dtype=np.float64), np.full(len(pts_xy), z)]
        sx, sy, zf = cam.project(P3, ws)
        if zf.min() <= 0.5:
            return None
        return [(float(a), float(b)) for a, b in zip(sx, sy)]

    def _draw_flowers(self, surf, cam: Camera, ws: float):
        P, cols = self._flowers
        sx, sy, zf = cam.project(np.c_[P, np.full(len(P), 0.05)], ws)
        w, h = surf.get_size()
        r = max(1, int(round(0.034 * cam.focal / max(zf.mean(), 1.0) * ws)))
        circle = pygame.draw.circle
        for x, y, z, c in zip(sx.tolist(), sy.tolist(), zf.tolist(), cols.tolist()):
            if z > 0.5 and 0 <= x < w and 0 <= y < h:
                circle(surf, c, (int(x), int(y)), r)
                if r >= 2:
                    surf.set_at((int(x), int(y)), (255, 224, 90))
