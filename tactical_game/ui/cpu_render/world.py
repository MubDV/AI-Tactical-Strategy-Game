"""The static world: the checkered lawn, the props on the board, the scenery around it, the sky and the hills.

Everything here is built once. `World.draw_background` paints the part that never needs sorting against the units (sky,
ground, shadows, flowers, the scenery outside the board); the props on the board come back as lit parts for the
renderer to sort together with the units. Scenery is placed with a fixed random seed, so every run looks the same.
"""
from __future__ import annotations

import math
import os
import random
from typing import List, Tuple

import numpy as np
import pygame

from tactical_game.domain import Side

from .. import constants as K
from . import models as M
from ..camera import HALF, Camera
from ..gamedata import BASES, BOARD_N, COVER, WALLS
from ..gfx import hash01
from .look import CONTACT_MUL, SHADOW_MUL, ellipse_pts, grade_rgb, soft_mask
from . import island as isl
from .island import Island, make_islet
from .scene3d import SHADOW_DIR, Batch, Part, place
from .sky import CloudField, render_sky

HAZE = (238, 224, 172)
SKY_TOP, SKY_MID, SKY_LOW = (226, 178, 132), (248, 214, 150), (255, 236, 178)
LAWN_A, LAWN_B = (140, 202, 86), (102, 166, 60)
GRASS_A, GRASS_B = (108, 168, 64), (92, 150, 56)
BOARD_EDGE = (176, 220, 112)
LAWN_SOFT = os.environ.get("GZ_LAWN", "soft") != "flat"                    # soft mown-checker lawn; GZ_LAWN=flat brings back the old one
LAWN_RES = 4                                                          # patches per tile side on the soft lawn
LAWN_SOFT_A, LAWN_SOFT_B, LAWN_MELT = (140, 200, 84), (92, 152, 54), (114, 178, 66)
GLOW_RGB = (70, 190, 230)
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
        self.island = Island()
        self.body = Batch()                                  # the island itself, painted first (sorted by its own faces)
        self.body.add(place(self.island.mesh, 0.0, 0.0, 0.0))
        self.decor: List[Part] = []                          # scenery on the island, outside the board
        self.decor_xy: List[Tuple[float, float]] = []
        self.islets: List[Part] = []                         # the small floating islands
        self.islet_xy: List[Tuple[float, float]] = []
        self._ground = self._build_ground()
        self._flowers = self._build_flowers()
        self._build_props()
        self._build_decor()
        self._build_islets()
        self.decor_xy = np.array(self.decor_xy)
        self.islet_xy = np.array(self.islet_xy)
        self._decor_box = self._extent(self.decor)
        self._islet_box = self._extent(self.islets)
        self.shadow_world = [np.array(p, dtype=np.float64) for p in self.shadows]
        self.clouds = CloudField()
        self._sky = {}
        self._split_key = None
        self._split = None
        self._glow_sprite = None

    # ---------------------------------------------------------------- ground
    def _build_ground(self):
        if LAWN_SOFT:
            return self._build_soft_ground()
        quads, cols = [], []

        def jit(c, i, j, amt):
            k = 1.0 + (hash01(i, j, 17) - 0.5) * 2 * amt
            return (c[0] * k, c[1] * k, c[2] * k)

        for r in range(BOARD_N):                                    # the 8x8 lawn, each tile in 2x2 patches
            for c in range(BOARD_N):
                base = LAWN_A if (r + c) % 2 == 0 else LAWN_B
                x, y = cell_xy(r, c)
                for a in range(2):
                    for b in range(2):
                        quads.append((x - 0.5 + a * 0.5, y - 0.5 + b * 0.5, x + a * 0.5, y + b * 0.5))
                        cols.append(jit(base, r * 2 + a, c * 2 + b, 0.035))
        return {"q": np.array(quads), "c": np.array(cols, dtype=np.float64)}

    def _build_soft_ground(self):
        """The lawn as a soft light/dark checker: tile edges blend into each other, the grass is mottled, long soft shadow
        bands run across it and the outer edge melts into the meadow around it (no hard rim)."""
        n = BOARD_N * LAWN_RES
        step = 1.0 / LAWN_RES
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")           # ii: column, jj: row from the south edge
        x0, y0 = -HALF - 0.5 + ii * step, -HALF - 0.5 + jj * step
        cx, cy = x0 + step / 2, y0 + step / 2
        wave = lambda t: np.tanh(4.0 * np.sin(np.pi * t))                           # a square wave with soft shoulders
        s = 0.5 + 0.5 * wave(cx + HALF + 0.5) * wave(cy + HALF + 0.5) # 1 on light tiles, 0 on dark ones
        s = np.clip(s, 0.0, 1.0)
        # slow mottling plus a little per-patch grain, so the stripes look like mown, uneven grass
        mott = 0.5 * np.sin(cx * 1.7 + cy * 0.9 + 1.3) + 0.5 * np.sin(cx * 0.8 - cy * 2.1 + 0.4)
        grain = np.array([[hash01(int(a), int(b), 29) for b in range(n)] for a in range(n)]) - 0.5
        k = 1.0 + 0.035 * mott + 0.07 * grain
        # soft diagonal shadow bands (as if long shadows of the trees fell across the lawn)
        band = np.sin((cx - cy) * 0.95 + 0.6) * 0.5 + 0.5
        k = k * (1.0 - 0.13 * np.clip((band - 0.55) / 0.45, 0.0, 1.0) ** 1.5)
        light, dark = np.array(LAWN_SOFT_A, dtype=np.float64), np.array(LAWN_SOFT_B, dtype=np.float64)
        col = (dark[None, None, :] + (light - dark)[None, None, :] * s[..., None]) * k[..., None]
        edge = np.minimum.reduce([cx + HALF + 0.5, HALF + 0.5 - cx, cy + HALF + 0.5, HALF + 0.5 - cy])   # distance to the lawn edge
        w = np.clip(1.0 - edge / 0.55, 0.0, 1.0)[..., None] ** 1.4 * 0.75                           # melt the border into the meadow
        col = col * (1.0 - w) + np.array(LAWN_MELT, dtype=np.float64)[None, None, :] * w
        quads = np.stack([x0, y0, x0 + step, y0 + step], axis=-1).reshape(-1, 4)
        return {"q": quads, "c": col.reshape(-1, 3)}

    def _build_flowers(self):
        rnd = random.Random(11)
        pts = []
        for _ in range(70):                                           # on the lawn
            pts.append((rnd.uniform(-4.4, 4.4), rnd.uniform(-4.4, 4.4)))
        while len(pts) < 70 + 110:                                    # and on the grass around it
            x, y = rnd.uniform(-9, 9), rnd.uniform(-9, 9)
            if (abs(x) > 4.6 or abs(y) > 4.6) and isl.inside(x, y, 0.5):
                pts.append((x, y))
        P = np.array(pts)
        cols = np.array([FLOWER_COLORS[rnd.randrange(len(FLOWER_COLORS))] for _ in pts])
        return P, cols

    # ---------------------------------------------------------------- props on the board
    def _shadow(self, x, y, r, h, k=0.7):
        poly = [isl.clamp_inside(px, py, 0.1) for px, py in shadow_polygon(x, y, r, h, k)]      # never out over the edge
        self.shadows.append(poly)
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

    # ---------------------------------------------------------------- scenery on the island, outside the board
    def _build_decor(self):
        rnd = random.Random(23)
        placed: List[Tuple[float, float, float]] = []

        def free(x, y, r):
            if abs(x) < 4.9 and abs(y) < 4.9:
                return False
            if not isl.inside(x, y, 0.35 + r):
                return False
            return all((x - px) ** 2 + (y - py) ** 2 > (r + pr) ** 2 for px, py, pr in placed)

        def put(mesh, x, y, r, yaw, scale, shadow_h=None):
            placed.append((x, y, r * scale))
            self.decor.append(place(mesh, x, y, 0.0, yaw=yaw, scale=scale))
            self.decor_xy.append((x, y))
            if shadow_h:
                self._shadow(x, y, r * scale * 0.7, shadow_h * scale, 0.85)

        def rim_spot(lo, hi):
            a = rnd.uniform(0, math.tau)
            d = isl.TOP_EDGE * isl.rim_radius(a) - rnd.uniform(lo, hi)
            return d * math.cos(a), d * math.sin(a)

        for k in range(5):                                            # big boulders with grass caps in the corners
            for _ in range(60):
                a = math.pi / 4 + k * math.pi / 2 + rnd.uniform(-0.5, 0.5)
                d = rnd.uniform(5.6, 7.0)
                x, y = d * math.cos(a), d * math.sin(a)
                sc = rnd.uniform(1.5, 2.2)
                if free(x, y, 0.5 * sc):
                    put(M.boulder(k % 4, True), x, y, 0.5, rnd.uniform(0, 6.28), sc, 0.86)
                    for j in range(2):
                        px, py = x + rnd.uniform(-1, 1) * sc * 0.8, y + rnd.uniform(-1, 1) * sc * 0.8
                        if free(px, py, 0.4):
                            put(M.boulder((k + j + 1) % 4, False), px, py, 0.5, rnd.uniform(0, 6.28), rnd.uniform(0.7, 1.1), 0.86)
                    break
        for _ in range(56):                                           # the ring of pines round the rim
            for _try in range(40):
                x, y = rim_spot(0.5, 1.9)
                sc = rnd.uniform(1.1, 1.9)
                if free(x, y, 0.2 * sc):
                    put(M.pine(rnd.randrange(3)), x, y, 0.2, rnd.uniform(0, 6.28), sc, 0.86)
                    break
        for _ in range(7):                                            # round trees
            for _try in range(40):
                x, y = rim_spot(0.9, 2.4)
                sc = rnd.uniform(1.1, 1.6)
                if free(x, y, 0.4 * sc):
                    put(M.round_tree(rnd.randrange(3)), x, y, 0.4, rnd.uniform(0, 6.28), sc, 1.1)
                    break
        for _ in range(16):                                           # bushes
            for _try in range(40):
                x, y = rim_spot(0.5, 2.2)
                if free(x, y, 0.25):
                    put(M.bush(rnd.randrange(3)), x, y, 0.22, rnd.uniform(0, 6.28), rnd.uniform(1.0, 1.5), 0.24)
                    break
        for _ in range(26):
            x, y = rnd.uniform(-8, 8), rnd.uniform(-8, 8)
            if free(x, y, 0.12):
                put(M.pebble(rnd.randrange(3)), x, y, 0.1, rnd.uniform(0, 6.28), rnd.uniform(1.0, 2.0))
        for _ in range(60):
            x, y = rnd.uniform(-8, 8), rnd.uniform(-8, 8)
            if free(x, y, 0.05):
                self.decor.append(place(M.tuft(rnd.randrange(3)), x, y, 0.0, yaw=rnd.uniform(0, 6.28), scale=rnd.uniform(0.9, 1.5)))
                self.decor_xy.append((x, y))
        ax, ay = 0.0, 5.5                                            # a stone gateway on the far edge
        if free(ax, ay, 0.75):
            self.decor.append(place(M.ruin_arch(), ax, ay, 0.0, yaw=0.0, scale=1.0))
            self.decor_xy.append((ax, ay))
            self._shadow(ax - 0.7, ay, 0.3, 1.9, 0.85)
            self._shadow(ax + 0.7, ay, 0.3, 1.9, 0.85)

    def _build_islets(self):
        specs = [(125, 12.6, 1.8, 1.5, 3), (205, 11.4, -2.2, 1.2, 4), (300, 12.8, 0.6, 1.7, 5), (350, 11.0, 3.4, 0.9, 6),
                 (80, 13.4, -4.2, 1.1, 7), (250, 14.5, 4.6, 1.4, 8)]
        for a, d, z, r, seed in specs:
            a = math.radians(a)
            x, y = d * math.cos(a), d * math.sin(a)
            self.islets.append(place(make_islet(seed, r), x, y, z, yaw=seed, fog=(HAZE, min(0.3, 0.015 * (d - 9.0)))))
            self.islet_xy.append((x, y))

    # ---------------------------------------------------------------- drawing
    def sky(self, cam: Camera, w: int, h: int, fine: bool = True) -> pygame.Surface:
        key = (round(cam.yaw, 3), round(cam.pitch, 3), round(cam.zoom, 3), w, h, fine)
        if key not in self._sky:
            if len(self._sky) > 6:
                self._sky.clear()
            self._sky[key] = render_sky(cam, w, h, fine)
        return self._sky[key]

    @staticmethod
    def _extent(parts: List[Part]):
        ctr = np.array([(p.V.min(axis=0) + p.V.max(axis=0)) / 2 for p in parts]).reshape(-1, 3)
        ext = np.array([0.5 * np.linalg.norm(p.V.max(axis=0) - p.V.min(axis=0)) for p in parts])
        return ctr, ext

    def _board_hull(self, cam: Camera):
        """The screen outline (convex) of the box in which units and props can ever be: the board, 2.3 tiles high."""
        h = BOARD_N / 2.0 + 0.2
        P3 = np.array([(sx, sy, z) for sx in (-h, h) for sy in (-h, h) for z in (-0.3, 2.3)])
        x, y, _ = cam.project(P3, 1.0)
        pts = _hull([(float(a), float(b)) for a, b in zip(x, y)])
        pts = np.array(pts)
        area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
        return pts if area > 0 else pts[::-1]

    def _touches_board(self, cam: Camera, hull, ctr, ext):
        """For each object: could it overlap (on the screen) something standing on the board? Conservative."""
        sx, sy, zf = cam.project(ctr, 1.0)
        r = ext * cam.focal / np.maximum(zf, 1e-3) + 3.0
        a, bpt = hull, np.roll(hull, -1, axis=0)
        e = bpt - a
        nrm = np.c_[e[:, 1], -e[:, 0]] / np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-9)[:, None]     # outward for a counter-clockwise hull
        d = ((np.c_[sx, sy][:, None, :] - a[None, :, :]) * nrm[None, :, :]).sum(axis=2).max(axis=1)
        return (d <= r) | (zf < 2.0)

    def _partition(self, cam: Camera):
        """What goes into the still background and what must be sorted together with the units (decided from the view).
        Scenery that cannot overlap anything on the board in the picture is painted once into the background."""
        key = cam.key()
        if self._split_key == key:
            return self._split
        hull = self._board_hull(cam)
        tb = self._touches_board(cam, hull, self._decor_box[0], self._decor_box[1]).tolist()
        bg, dyn = Batch(), []
        for p, t in zip(self.decor, tb):
            (dyn.append(p) if t else bg.add(p))
        f = np.array([-math.sin(cam.yaw), math.cos(cam.yaw)])
        ti = self._touches_board(cam, hull, self._islet_box[0], self._islet_box[1]).tolist()
        di = (self.islet_xy @ f).tolist()
        back, front, idyn = Batch(), Batch(), []
        for p, t, d in zip(self.islets, ti, di):
            if d > 0.0:                                             # behind the island: always painted before it, so the island hides it
                back.add(p)
            elif t:                                                 # in front and could overlap a unit: sorted with the units
                idyn.append(p)
            else:
                front.add(p)
        self._split_key, self._split = key, (bg, dyn, back, front, idyn)
        return self._split

    def dynamic_parts(self, cam: Camera) -> List[Part]:
        """Everything that is sorted together with the units each frame: props, plus the scenery that could overlap them."""
        _, dyn, _, _, idyn = self._partition(cam)
        return self.props + dyn + idyn

    def draw_background(self, surf: pygame.Surface, cam: Camera, ws: float, fine: bool = True):
        w, h = surf.get_size()
        bg, _, islets_back, islets_front, _ = self._partition(cam)
        surf.blit(self.sky(cam, w, h, fine), (0, 0))
        self.clouds.draw(surf, cam, ws, fine)
        islets_back.draw(surf, cam, ws)
        self.body.draw(surf, cam, ws)
        self._draw_glows(surf, cam, ws, fine)
        self._draw_ground(surf, cam, ws)
        self._draw_shadows(surf, cam, ws, fine)
        self._draw_flowers(surf, cam, ws)
        bg.draw(surf, cam, ws)
        islets_front.draw(surf, cam, ws)

    def _draw_glows(self, surf, cam: Camera, ws: float, fine: bool = True):
        """A soft cyan halo round every crystal that faces the camera."""
        if self._glow_sprite is None:
            n = 64
            g = np.zeros((n, n, 3))
            yy, xx = np.mgrid[0:n, 0:n]
            r = np.hypot(xx - n / 2 + 0.5, yy - n / 2 + 0.5) / (n / 2)
            f = np.clip(1.0 - r, 0.0, 1.0) ** 2.2
            for k, c in enumerate(GLOW_RGB):
                g[..., k] = f * c
            self._glow_sprite = pygame.surfarray.make_surface(g.astype(np.uint8))
            self._glow_cache = {}
        W, H = surf.get_size()
        for tip, nrm in self.island.glows:
            v = cam.pos - tip
            dist = float(np.linalg.norm(v))
            facing = float(nrm @ v) / dist
            if facing < 0.05:
                continue
            sx, sy, zf = cam.project(tip[None, :], ws)
            if zf[0] < 1.0:
                continue
            size = int(1.5 * cam.focal / zf[0] * ws)
            if size < 6 or not (-size < sx[0] < W + size and -size < sy[0] < H + size):
                continue
            size = min(max(8, (size // 6) * 6), 360)
            key = (size, int(min(facing * 3, 1.0) * 4), fine)
            spr = self._glow_cache.get(key)
            if spr is None:
                spr = (pygame.transform.smoothscale if fine else pygame.transform.scale)(self._glow_sprite, (size, size))
                k = (0.3 + 0.7 * key[1] / 4) * 0.62
                spr.fill((int(255 * k),) * 3, special_flags=pygame.BLEND_RGB_MULT)
                self._glow_cache[key] = spr
            surf.blit(spr, (int(sx[0]) - size // 2, int(sy[0]) - size // 2), special_flags=pygame.BLEND_RGB_ADD)

    def _draw_ground(self, surf, cam: Camera, ws: float):
        g = self._ground
        Q, C = g["q"], g["c"]
        corners = np.stack([Q[:, [0, 1]], Q[:, [2, 1]], Q[:, [2, 3]], Q[:, [0, 3]]], axis=1)      # (n, 4, 2)
        n = len(Q)
        P3 = np.concatenate([corners.reshape(-1, 2), np.zeros((n * 4, 1))], axis=1)
        sx, sy, zf = cam.project(P3, ws)
        sx, sy, zf = sx.reshape(n, 4), sy.reshape(n, 4), zf.reshape(n, 4)
        w, h = surf.get_size()
        vis = (zf.min(axis=1) > 0.5) & (sx.max(axis=1) > 0) & (sx.min(axis=1) < w) & (sy.max(axis=1) > 0) & (sy.min(axis=1) < h)
        col = np.clip(grade_rgb(C), 0, 255).astype(np.uint8)
        pts = np.rint(np.clip(np.nan_to_num(np.stack([sx, sy], axis=-1), nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)).astype(np.int32)
        draw = pygame.draw.polygon
        for i in np.nonzero(vis)[0].tolist():
            draw(surf, col[i].tolist(), pts[i].tolist())
        if LAWN_SOFT:
            return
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
