"""Where everything stands: the game's own board layout, on the game's own floating island."""
from __future__ import annotations

import math
import random

import numpy as np

from tactical_game.config import GameConfig
from tactical_game.ui import island as I
from tactical_game.ui import models as GM

from . import meshes as M

CFG = GameConfig()
HEADING = math.radians(36.0)                  # the camera looks north-west: your base at the back left, the AI's at the front right
FORWARD = np.array([-math.sin(HEADING), math.cos(HEADING)])
RIGHT = np.array([math.cos(HEADING), math.sin(HEADING)])
AO_HALF, AO_SIZE = 9.0, 512

FLOWER_COLOURS = [(244, 128, 176), (250, 246, 236), (252, 144, 58), (252, 204, 60), (190, 140, 236), (238, 86, 70)]
GRASS_PER_TILE = {"low": (22, 26), "medium": (52, 56), "high": (100, 100)}      # (on the board, on the meadow)


def world(p):
    return p.col - 3.5, 3.5 - p.row


def on_board(x, y):
    return max(abs(x), abs(y)) < 4.0


def lawn_colour(x, y):
    """Grass colour of the ground at (x, y), arrays; the same rule as the terrain shader (without its fine noise)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    checker = (np.floor(x + 4) + np.floor(y + 4)) % 2
    lawn = np.where(checker[..., None] > 0.5, M.rgb(138, 164, 72), M.rgb(94, 126, 52))
    meadow = M.rgb(112, 144, 56)
    edge = np.clip((np.maximum(np.abs(x), np.abs(y)) - 3.95) / 0.12, 0, 1)[..., None]
    return lawn * (1 - edge) + meadow * edge


class Scene:
    def __init__(self, seed=11):
        self.meshes = {}                       # name -> Geo
        self.items = {}                        # name -> list of (x, y, z, scale, yaw, r, g, b)
        self.no_shadow = set()
        self.ao = np.ones((AO_SIZE, AO_SIZE), np.float32)
        self.blocked = []                      # (x, y, radius): no grass or flowers inside
        self.rnd = random.Random(seed)
        self._board()
        self._surroundings()
        self._units()
        self._island()

    # ------------------------------------------------------------ helpers
    def add(self, name, geo, x, y, z=0.0, scale=1.0, yaw=0.0, tint=(1, 1, 1), shadow=True):
        self.meshes.setdefault(name, geo)
        self.items.setdefault(name, []).append((x, y, z, scale, yaw, *tint))
        if not shadow:
            self.no_shadow.add(name)

    def darken(self, x, y, radius, strength):
        """Soft contact shadow baked into the ground under something."""
        px = AO_SIZE / (2 * AO_HALF)
        cx, cy, r = (x + AO_HALF) * px, (y + AO_HALF) * px, radius * px
        x0, x1 = int(max(0, cx - 2 * r)), int(min(AO_SIZE, cx + 2 * r + 1))
        y0, y1 = int(max(0, cy - 2 * r)), int(min(AO_SIZE, cy + 2 * r + 1))
        if x0 >= x1 or y0 >= y1:
            return
        xx, yy = np.meshgrid(np.arange(x0, x1) - cx, np.arange(y0, y1) - cy)
        self.ao[y0:y1, x0:x1] *= (1.0 - strength * np.exp(-((xx * xx + yy * yy) / (r * r)) ** 1.3)).astype(np.float32)

    def pine(self, x, y, s=1.0):
        v = self.rnd.randrange(3)
        k = self.rnd.uniform(0.90, 1.10)
        self.add(f"pine{v}", M.pine(v), x, y, 0, s, self.rnd.uniform(0, math.tau), (k, k * self.rnd.uniform(0.97, 1.04), k * 0.95))
        self.darken(x, y, 0.34 * s, 0.55)
        self.blocked.append((x, y, 0.10 * s))

    def tree(self, x, y, s=1.0):
        v = self.rnd.randrange(3)
        self.add(f"tree{v}", M.round_tree(v), x, y, 0, s, self.rnd.uniform(0, math.tau))
        self.darken(x, y, 0.48 * s, 0.5)
        self.blocked.append((x, y, 0.13 * s))

    def bush(self, x, y, s=1.0):
        v = self.rnd.randrange(3)
        self.add(f"bush{v}", M.bush(v), x, y, 0, s, self.rnd.uniform(0, math.tau))
        self.darken(x, y, 0.27 * s, 0.45)
        self.blocked.append((x, y, 0.14 * s))

    def rock(self, x, y, sx, z=0.0, cap=False, tone=1.0):
        v = self.rnd.randrange(4)
        name = f"rock{v}{'c' if cap else ''}"
        self.add(name, M.boulder(v, 4, cap), x, y, z, sx, self.rnd.uniform(0, math.tau), (tone, tone, tone))
        if z <= 0.05:
            self.darken(x, y, sx * 1.15, 0.6)
            self.blocked.append((x, y, sx * 0.72))

    def stone(self, x, y, s):
        v = self.rnd.randrange(3)
        self.add(f"stone{v}", M.boulder(10 + v, 2), x, y, -0.015, s, self.rnd.uniform(0, math.tau))
        self.darken(x, y, s * 1.2, 0.3)
        self.blocked.append((x, y, s * 0.8))

    # ------------------------------------------------------------ the board itself
    def _board(self):
        r = self.rnd
        for p in CFG.WALLS:
            x, y = world(p)
            self.rock(x, y, 0.53)
            self.rock(x + r.choice((-0.36, 0.36)), y - 0.30, 0.15)
        bases = (CFG.HUMAN_BASE, CFG.AI_BASE)
        for p in CFG.COVER:
            if p in bases:
                continue
            x, y = world(p)
            for dx, dy, s in ((-0.22, 0.18, 0.92), (0.24, 0.24, 0.80), (0.05, -0.16, 0.98)):
                self.pine(x + dx + r.uniform(-0.04, 0.04), y + dy + r.uniform(-0.04, 0.04), s)
            self.bush(x - 0.30, y - 0.28, 0.85)
        for p, colour, side in ((CFG.HUMAN_BASE, (54, 112, 214), -1), (CFG.AI_BASE, (214, 46, 40), 1)):
            x, y = world(p)
            yaw = math.radians(28.0 if side < 0 else -8.0)
            cx, cy = x + side * 0.06, y + 0.06
            self.add("cabin", M.cabin(), cx, cy, 0, 1.18, yaw)
            px, py = cx - 0.44, cy + 0.22                                     # taller than the roof, on the far side of it
            self.add("pole", M.flag_pole(), px, py, 0, 1.30)
            name = "flag_blue" if side < 0 else "flag_red"
            self.add(name, M.flag(colour), px, py, 0, 1.30, HEADING)
            self.darken(cx, cy, 0.76, 0.6)
            self.blocked.append((cx, cy, 0.44))
            self.stone(cx + 0.42, cy - 0.44, 0.10)

    # ------------------------------------------------------------ the meadow round the board
    def _free(self, x, y, margin):
        return (not on_board(x, y)) and I.inside(x, y, margin) and all((x - a) ** 2 + (y - b) ** 2 > (r + margin) ** 2
                                                                     for a, b, r in self.blocked)

    def _spot(self, angle_from_forward, out):
        """A point near the rim: angle measured from the camera's view direction (+ to the right), `out` 0..1 board edge..rim."""
        d = math.cos(angle_from_forward) * FORWARD + math.sin(angle_from_forward) * RIGHT
        a = math.atan2(d[1], d[0])
        edge = I.TOP_EDGE * I.rim_radius(a)
        sq = 4.0 / max(abs(d[0]), abs(d[1]))
        rad = sq + (edge - sq) * out
        return d[0] * rad, d[1] * rad

    def _surroundings(self):
        r = self.rnd
        # big grass-capped rock groups at the back left and back right
        for ang, scale in ((-0.95, 1.0), (0.80, 1.15)):
            for da, out, s, z in ((0.0, 0.72, 1.00, 0), (0.17, 0.66, 0.70, 0), (-0.18, 0.62, 0.62, 0), (0.09, 0.80, 0.60, 0),
                                  (0.30, 0.55, 0.30, 0), (-0.30, 0.50, 0.26, 0)):
                x, y = self._spot(ang + da, out)
                self.rock(x, y, s * scale * 0.80, z, cap=s > 0.55)
        # trees: thick at the back and sides, a few big pines in the front corners
        placed = 0
        for _ in range(900):
            ang, out = r.uniform(-2.0, 2.0), r.uniform(0.25, 0.93)
            x, y = self._spot(ang, out)
            if placed < 46 and self._free(x, y, 0.30):
                if abs(ang) < 0.35 and out < 0.55:
                    continue                                                  # keep the middle of the horizon open
                (self.tree if r.random() < 0.24 else self.pine)(x, y, r.uniform(0.78, 1.10))
                placed += 1
        for ang in (-2.45, -2.62, -2.28, 2.40, 2.58, 2.22):
            x, y = self._spot(ang, r.uniform(0.55, 0.85))
            self.pine(x, y, r.uniform(1.15, 1.40))
        for _ in range(400):
            x, y = r.uniform(-8, 8), r.uniform(-8, 8)
            if self._free(x, y, 0.20) and r.random() < 0.20:
                self.bush(x, y, r.uniform(0.6, 1.05))
        for _ in range(500):
            x, y = r.uniform(-8, 8), r.uniform(-8, 8)
            if self._free(x, y, 0.15) and r.random() < 0.17:
                self.stone(x, y, r.uniform(0.07, 0.17))

    def _units(self):
        from tactical_game.domain import Side
        for spawns, letters, side, sd, yaw in ((CFG.HUMAN_SPAWNS, ("tank", "sniper", "bomber"), Side.HUMAN, 1, 0.0),
                                               (CFG.AI_SPAWNS, ("tank", "scout", "miner"), Side.AI, 2, math.pi)):
            for p, kind in zip(spawns, letters):
                x, y = world(p)
                self.add(f"unit_{kind}_{sd}", M.from_game(GM.unit_mesh(kind, sd)), x, y, 0, 1.05, yaw)
                self.darken(x, y, 0.40, 0.5)
                self.blocked.append((x, y, 0.22))

    def _island(self):
        mesh = I.Island().mesh
        top_faces = 4 * I.N_SEG * 2                                           # the game's flat lawn: replaced by ours
        import copy
        sides = copy.copy(mesh)
        sides.F, sides.C, sides.N = mesh.F[top_faces:], mesh.C[top_faces:], mesh.N[top_faces:]
        side_geo = M.from_game(sides)
        green = side_geo.C[:, 1] > side_geo.C[:, 0] * 1.15
        side_geo.C[green] *= (0.82, 0.80, 0.80)
        self.add("island", side_geo, 0, 0, 0)
        for k, (ang, dist, z, rad) in enumerate(((-0.55, 14.5, -2.2, 2.0), (0.42, 16.0, -1.0, 2.4), (-1.25, 12.0, -3.4, 1.3),
                                                  (1.30, 12.5, -2.8, 1.5), (0.05, 24.0, -3.0, 3.0))):
            d = math.cos(ang) * FORWARD + math.sin(ang) * RIGHT
            x, y = d[0] * dist, d[1] * dist
            self.add(f"islet{k}", M.from_game(I.make_islet(k + 3, rad)), x, y, z, tint=(0.78, 0.76, 0.74), shadow=False)

    # ------------------------------------------------------------ ground, grass and flowers
    def terrain(self):
        n_a, n_r = 192, 28
        th = np.arange(n_a) * math.tau / n_a
        edge = np.array([I.TOP_EDGE * I.rim_radius(t) for t in th]) + 0.04
        V = [(0.0, 0.0, 0.0)]
        for i in range(1, n_r + 1):
            rad = edge * i / n_r
            V += list(np.c_[rad * np.cos(th), rad * np.sin(th), np.zeros(n_a)])
        F = [(0, 1 + j, 1 + (j + 1) % n_a) for j in range(n_a)]
        for i in range(n_r - 1):
            a = 1 + i * n_a
            for j in range(n_a):
                k = (j + 1) % n_a
                F += [(a + j, a + n_a + j, a + n_a + k), (a + j, a + n_a + k, a + k)]
        return np.array(V, "f4"), np.array(F, "i4")

    def grass(self, quality):
        """{variant: instance array} and flower instances; same seed every time."""
        rng = np.random.default_rng(5)
        board, meadow = GRASS_PER_TILE[quality]
        half = 7.9
        area = (2 * half) ** 2
        n = int(area * max(board, meadow))
        x, y = rng.uniform(-half, half, n), rng.uniform(-half, half, n)
        theta = np.arctan2(y, x)
        lut = np.array([I.TOP_EDGE * I.rim_radius(t) for t in np.linspace(-math.pi, math.pi, 721)])
        keep = np.hypot(x, y) < np.interp(theta, np.linspace(-math.pi, math.pi, 721), lut) - 0.05
        inb = np.maximum(np.abs(x), np.abs(y)) < 4.0
        keep &= rng.uniform(0, max(board, meadow), n) < np.where(inb, board, meadow)
        for a, b, r in self.blocked:
            keep &= (x - a) ** 2 + (y - b) ** 2 > (r * 0.85) ** 2
        x, y, inb = x[keep], y[keep], inb[keep]
        m = len(x)
        clump = 0.5 + 0.5 * np.sin(x * 2.3 + np.sin(y * 1.7) * 2) * np.sin(y * 2.9 + x * 0.8)
        height = np.where(inb, rng.uniform(0.040, 0.072, m), rng.uniform(0.07, 0.13, m) + 0.10 * clump ** 3)
        col = lawn_colour(x, y) * rng.uniform(0.90, 1.14, (m, 1))
        warm = rng.uniform(0, 1, m) < 0.07
        col[warm] *= (1.16, 1.08, 0.86)
        inst = np.c_[x, y, np.zeros(m), height, rng.uniform(0, math.tau, m), col].astype("f4")
        tufts = {v: inst[v::3] for v in range(3)}

        flowers = {}
        r = random.Random(23)
        for _ in range(230):                                                  # in little groups, mostly off the board
            gx, gy = r.uniform(-7.6, 7.6), r.uniform(-7.6, 7.6)
            if on_board(gx, gy) and r.random() < 0.93:
                continue
            c = r.randrange(len(FLOWER_COLOURS))
            for _ in range(r.randint(2, 9)):
                fx, fy = gx + r.gauss(0, 0.22), gy + r.gauss(0, 0.22)
                if I.inside(fx, fy, 0.1) and all((fx - a) ** 2 + (fy - b) ** 2 > rr * rr for a, b, rr in self.blocked):
                    flowers.setdefault(c, []).append((fx, fy, 0.0, r.uniform(1.1, 1.8), r.uniform(0, math.tau), 1, 1, 1))
        return tufts, {c: np.array(v, "f4") for c, v in flowers.items()}
