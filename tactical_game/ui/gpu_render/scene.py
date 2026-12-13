"""Where everything stands: the game's own board layout, on the game's own floating island."""
from __future__ import annotations

import math
import random

import numpy as np

from tactical_game.config import GameConfig
from tactical_game.ui.cpu_render import island as I

from . import floating as FL
from . import meshes as M
from . import tank as TK
from . import troops as TR

CFG = GameConfig()
HEADING = math.radians(36.0)                  # the camera looks north-west: your base at the back left, the AI's at the front right
FORWARD = np.array([-math.sin(HEADING), math.cos(HEADING)])
RIGHT = np.array([math.cos(HEADING), math.sin(HEADING)])
AO_HALF, AO_SIZE = 9.0, 512

FLOWER_COLOURS = [(244, 128, 176), (250, 246, 236), (252, 144, 58), (252, 204, 60), (190, 140, 236), (238, 86, 70)]
def meadow_height(x, y):
    """The meadow is flat round the board, rolls gently further out and falls away far off, which puts the horizon in view."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.hypot(x, y)
    roll = np.sin(x * 0.42 + 1.3) * np.sin(y * 0.37 - 0.6) + 0.6 * np.sin(x * 0.21 - y * 0.29 + 2.0)
    return roll * 0.30 * np.clip((r - 7.0) / 5.0, 0, 1) - 0.058 * np.clip(r - 7.0, 0, None) ** 2


# The camera fitted to the reference picture (1456 x 819): everything on the meadow is placed by its spot in that picture.
REF_W, REF_H = 1456, 819
REF = dict(yaw=math.radians(43.0), pitch=math.radians(26.1), dist=13.0, fov=math.radians(28.85), target=(-0.42, 0.39, 0.0))
REF_FOCAL = (REF_H / 2) / math.tan(REF["fov"] / 2)


def from_picture(px, py):
    """The ground point seen at pixel (px, py) of the reference picture, and its depth from the camera."""
    yaw, pitch = REF["yaw"], REF["pitch"]
    flat = np.array([-math.sin(yaw), math.cos(yaw)])
    fwd = np.r_[flat * math.cos(pitch), -math.sin(pitch)]
    right = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.cross(right, fwd)
    eye = np.array(REF["target"]) - fwd * REF["dist"]
    ray = fwd + right * (px - REF_W / 2) / REF_FOCAL + up * (REF_H / 2 - py) / REF_FOCAL
    t, step = 1.0, 0.1
    while t < 45.0:
        q = eye + ray * (t + step)
        if q[2] <= meadow_height(q[0], q[1]):
            break
        t += step
    else:
        return None
    for _ in range(18):
        step /= 2
        q = eye + ray * (t + step)
        if q[2] > meadow_height(q[0], q[1]):
            t += step
    q = eye + ray * t
    return float(q[0]), float(q[1]), t


GRASS_PER_TILE = {"low": (20, 24), "medium": (48, 50), "high": (92, 92)}      # (on the board, on the meadow)


def world(p):
    return p.col - 3.5, 3.5 - p.row


def on_board(x, y):
    return max(abs(x), abs(y)) < 4.0


def lawn_colour(x, y):
    """Grass colour of the ground at (x, y), arrays; the same rule as the terrain shader (without its fine noise)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    checker = (np.floor(x + 4) + np.floor(y + 4)) % 2
    lawn = np.where(checker[..., None] > 0.5, M.rgb(122, 134, 56), M.rgb(84, 103, 40))
    meadow = M.rgb(94, 110, 36)
    edge = np.clip((np.maximum(np.abs(x), np.abs(y)) - 3.95) / 0.12, 0, 1)[..., None]
    return lawn * (1 - edge) + meadow * edge


class Scene:
    def __init__(self, mode="meadow", seed=11, game=False):
        self.mode, self.game = mode, game               # game: units come from the match, not from here
        self.meshes = {}                       # name -> Geo
        self.items = {}                        # name -> list of (x, y, z, scale, yaw, r, g, b)
        self.no_shadow = set()
        self.ao = np.ones((AO_SIZE, AO_SIZE), np.float32)
        self.blocked = []                      # (x, y, radius): no grass or flowers inside
        self.rnd = random.Random(seed)
        self._board()
        if mode == "island":
            self._surroundings()
            if not game:
                self._units()
            self._island()
        else:
            self._meadow()
            self._units()

    # ------------------------------------------------------------ helpers
    def add(self, name, geo, x, y, z=0.0, scale=1.0, yaw=0.0, tint=(1, 1, 1), shadow=True):
        self.meshes.setdefault(name, geo)
        if self.mode == "meadow":
            z += float(meadow_height(x, y))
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

    def stone(self, x, y, s, flat=False):
        v = self.rnd.randrange(3)
        name = f"stone{v}{'f' if flat else ''}"
        if name not in self.meshes:
            self.meshes[name] = M.boulder(10 + v, 3).move(s=(1.0, 1.0, 0.45 if flat else 1.0))
        self.add(name, self.meshes[name], x, y, -0.015, s, self.rnd.uniform(0, math.tau))
        self.darken(x, y, s * 1.2, 0.3)
        self.blocked.append((x, y, s * 0.8))

    # ------------------------------------------------------------ the board itself
    def _board(self):
        r = self.rnd
        bases = (CFG.HUMAN_BASE, CFG.AI_BASE)
        # meadow mode places the rocks and trees itself, from the reference picture, on these same cells
        for p in CFG.WALLS if self.mode == "island" else ():
            x, y = world(p)
            self.rock(x, y + 0.04, 0.55, 0.06)
            self.rock(x + 0.24, y - 0.22, 0.30)
            self.rock(x - 0.33, y - 0.20, 0.19)
        for p in CFG.COVER if self.mode == "island" else ():
            if p in bases:
                continue
            x, y = world(p)
            if self.game:                    # in the corners, so a unit can stand in the middle of the trees
                for dx, dy, s in ((-0.33, 0.33, 0.70), (0.34, 0.34, 0.52), (-0.34, -0.33, 0.50)):
                    self.pine(x + dx + r.uniform(-0.02, 0.02), y + dy + r.uniform(-0.02, 0.02), s)
                self.bush(x + 0.34, y - 0.33, 0.66)
                continue
            for dx, dy, s in ((-0.24, 0.22, 0.88), (0.24, 0.27, 0.80), (0.00, -0.02, 1.00), (0.27, -0.24, 0.74)):
                self.pine(x + dx + r.uniform(-0.04, 0.04), y + dy + r.uniform(-0.04, 0.04), s)
            self.bush(x - 0.30, y - 0.28, 0.85)
        for p, colour, side in ((CFG.HUMAN_BASE, (54, 112, 214), -1), (CFG.AI_BASE, (214, 46, 40), 1)):
            x, y = world(p)
            yaw = math.radians((70.0 if side < 0 else -6.0) if self.mode == "meadow" else (28.0 if side < 0 else -8.0))
            cx, cy = x + side * 0.06, y + 0.06
            size = 1.18 if self.mode == "island" else 1.10
            if self.game:                    # small, at the back of its cell: the base is a place a unit stands on
                cx, cy, size = x - 0.20, y + 0.22, 0.62
            self.add("cabin", M.cabin(), cx, cy, 0, size, yaw)
            px, py = cx - 0.44, cy + 0.22                                     # taller than the roof, on the far side of it
            if self.game:                                                     # inside the base's own cell
                px, py = x - 0.36, y - 0.36
            self.add("pole", M.flag_pole(), px, py, 0, 1.30)
            name = "flag_blue" if side < 0 else "flag_red"
            if self.mode == "island":
                self.add(name, M.flag(colour), px, py, 0, 1.30, HEADING)
            else:
                self.add(name, M.flag(colour), px, py, 0.40, 0.95, REF["yaw"])
            self.darken(cx, cy, 0.76 * size / 1.18, 0.6)
            self.blocked.append((cx, cy, 0.44 * size / 1.18))
            if not self.game:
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

    def _at(self, degrees, dist):
        """A point `dist` tiles from the middle, `degrees` to the right of where the camera looks."""
        a = math.radians(degrees)
        d = math.cos(a) * FORWARD + math.sin(a) * RIGHT
        return d[0] * dist, d[1] * dist

    def _spot_at(self, px, py):
        """World position and tiles-per-pixel for a spot of the picture (None above the horizon)."""
        hit = from_picture(px, py)
        return None if hit is None else (hit[0], hit[1], hit[2] / REF_FOCAL)

    def _meadow(self):
        r = self.rnd
        # pines: (x, y of the foot, height) in picture pixels
        pines = [(100, 272, 96), (148, 302, 104), (66, 372, 122), (243, 258, 88), (336, 387, 106), (537, 320, 76),
                 (382, 184, 62), (416, 178, 70), (462, 182, 50), (356, 156, 42), (850, 190, 42), (876, 182, 46), (897, 176, 52),
                 (912, 197, 50), (1056, 182, 56), (1131, 172, 76), (1290, 327, 130), (1337, 366, 136), (548, 196, 36),
                 (615, 170, 30), (642, 168, 28), (1100, 160, 40),
                 (432, 516, 82), (478, 522, 116), (515, 505, 76), (517, 553, 86), (556, 549, 106), (598, 563, 96),
                 (690, 476, 82), (693, 424, 96), (732, 469, 102), (772, 480, 86), (734, 374, 76), (776, 394, 76),
                 (858, 327, 76), (903, 312, 86), (940, 320, 70), (944, 364, 80), (986, 360, 100), (1028, 370, 86),
                 (990, 628, 106), (1170, 540, 106),
                 (56, 818, 256), (166, 856, 222), (1330, 852, 228), (1424, 790, 232)]
        for px, py, h in pines:
            hit = self._spot_at(px, py)
            if hit:
                self.pine(hit[0], hit[1], h * hit[2] / 1.05)
        for px, py, h in ((36, 322, 126), (6, 292, 100), (1422, 376, 142), (1376, 340, 132), (998, 216, 92), (522, 190, 46), (942, 176, 40)):
            hit = self._spot_at(px, py)
            if hit:
                self.tree(hit[0], hit[1], h * hit[2] / 1.28)
        for px, py, w in ((112, 347, 46), (420, 552, 56), (506, 596, 58), (1232, 306, 46), (1134, 262, 50), (852, 362, 50),
                          (930, 395, 40), (942, 618, 46), (1212, 806, 104), (276, 814, 104), (672, 506, 40), (398, 202, 40)):
            hit = self._spot_at(px, py)
            if hit:
                self.bush(hit[0], hit[1], w * hit[2] / 0.43)
        # the great rock piles: (x, y of the foot, width, height, grass on top)
        for px, py, w, h, cap in ((198, 240, 185, 190, True), (62, 232, 170, 110, True), (326, 226, 92, 92, False),
                                  (1242, 248, 215, 215, False), (1392, 252, 160, 130, True), (1086, 240, 112, 92, False),
                                  (1216, 280, 104, 72, False), (1000, 190, 104, 118, True), (574, 168, 82, 52, False),
                                  (850, 166, 52, 36, False), (398, 198, 52, 40, False), (306, 236, 62, 36, False),
                                  (182, 228, 52, 30, False), (190, 262, 56, 28, False),
                                  # the boulders on the board (the game has four walls, the picture shows three)
                                  (727, 356, 142, 112, False), (730, 590, 148, 118, False), (974, 466, 116, 102, False),
                                  (374, 402, 56, 38, False), (562, 346, 46, 30, False), (563, 588, 50, 38, False)):
            hit = self._spot_at(px, py)
            if hit:
                x, y, k = hit
                wide = w * k / 1.86
                self.crag(x, y, wide, h * k / (wide * 1.25), cap)
                if cap and w > 150:
                    v = r.randrange(3)
                    top = h * k * 0.86
                    for dx, size in ((-0.28, 0.62), (0.20, 0.48)):
                        self.add(f"pine{v}", M.pine(v), x + dx * wide, y + dx * wide * 0.6, top, size * wide, r.uniform(0, 6.28))
        x, y = world(CFG.WALLS[2])                                             # the fourth wall
        self.crag(x, y, 0.37, 0.8, False)
        for px, py, w in ((263, 718, 86), (320, 668, 54), (313, 730, 30), (1166, 632, 52), (1168, 666, 30), (1240, 690, 86),
                          (1112, 750, 40), (1256, 630, 36), (152, 354, 30), (1372, 388, 46), (1146, 270, 30), (215, 312, 56),
                          (185, 337, 44), (405, 406, 30), (1040, 612, 30), (470, 392, 24), (492, 404, 22)):
            hit = self._spot_at(px, py)
            if hit:
                self.stone(hit[0], hit[1], w * hit[2] / 1.75, flat=True)
        # further out, for when the camera moves
        placed = 0
        while placed < 70:
            deg, dist = r.uniform(-180, 180), r.uniform(9.0, 13.5)
            x, y = self._at(deg, dist)
            if self._open(x, y, 0.6) and (abs(deg) > 100):
                (self.tree if r.random() < 0.25 else self.pine)(x, y, r.uniform(0.8, 1.3))
                placed += 1

    def crag(self, x, y, wide, tall, cap):
        """A boulder with its own height (`tall` 1 = the usual shape)."""
        v = self.rnd.randrange(4)
        step = min(1.4, max(0.6, round(tall * 5) / 5))
        name = f"rock{v}{'c' if cap else ''}t{step}"
        if name not in self.meshes:
            self.meshes[name] = M.boulder(v, 4, cap).move(s=(1.0, 1.0, step))
        self.add(name, self.meshes[name], x, y, -0.02, wide, self.rnd.uniform(0, math.tau))
        self.darken(x, y, wide * 1.15, 0.6)
        self.blocked.append((x, y, wide * 0.75))

    def _at(self, degrees, dist):
        a = math.radians(degrees)
        d = math.cos(a) * FORWARD + math.sin(a) * RIGHT
        return d[0] * dist, d[1] * dist

    def _open(self, x, y, margin):
        return (not on_board(x, y)) and all((x - a) ** 2 + (y - b) ** 2 > (rr + margin) ** 2 for a, b, rr in self.blocked)

    def _units(self):
        from tactical_game.domain import Side
        for spawns, letters, side, sd, yaw in ((CFG.HUMAN_SPAWNS, ("tank", "sniper", "bomber"), Side.HUMAN, 1, 0.0),
                                               (CFG.AI_SPAWNS, ("tank", "scout", "miner"), Side.AI, 2, math.pi)):
            for p, kind in zip(spawns, letters):
                x, y = world(p)
                if kind == "tank":
                    geo, size = TK.tank("blue" if sd == 1 else "red"), 0.98
                else:
                    geo, size = TR.troop(kind, "blue" if sd == 1 else "red"), 1.05
                self.add(f"unit_{kind}_{sd}", geo, x, y, 0, size, yaw)
                self.darken(x, y, 0.40, 0.5)
                self.blocked.append((x, y, 0.22))

    def _block(self, rnd, x, y, z, size, shade, detail=4, shadow=True):
        """A boulder set into the underside, coloured like the layer it sits in (`shade` is that layer's depth)."""
        v, stretch = rnd.randrange(4), rnd.choice((1.0, 1.3))
        name = f"rock{v}u{int(stretch * 10)}d{detail}{'' if shadow else 'n'}"
        if name not in self.meshes:
            lean = (0.16, -0.18, 0.08, -0.10)[v]
            self.meshes[name] = M.boulder(v, detail, False).move(t=(0, 0, -0.47)).move(s=(1.0, 1.0, stretch), rx=math.pi + lean)
        k = rnd.uniform(0.90, 1.10)
        tint = FL.layer_colour(shade) / M.rgb(146, 134, 128) * k
        self.add(name, self.meshes[name], x, y, z, size, rnd.uniform(0, math.tau), tuple(float(c) for c in tint), shadow)

    def _rock_wall(self, rnd, rim, at=(0.0, 0.0, 0.0), depth=1.0, block=1.55, detail=4, shadow=True):
        """Rows of boulders packed round the core, so the sides are rock all the way down."""
        x0, y0, z0 = at
        z, row = -0.62, 0
        while z > -8.0:
            f = float(FL.width_at(z))
            mean = sum(rim(k * math.tau / 24) for k in range(24)) / 24 * f
            count = max(3, int(round(math.tau * mean / (block * 0.80))))
            for k in range(count):
                t = (k + 0.5 * (row % 2) + rnd.uniform(-0.22, 0.22)) * math.tau / count
                size = block / 1.75 * rnd.uniform(0.82, 1.16)
                zz = z + rnd.uniform(-0.24, 0.24)
                r = max(0.0, rim(t) * f - size * (0.88 if row == 0 else 0.62))      # the top row stays under the grass lip
                low = min(zz * depth, -0.8 * size)                                   # never up through the grass
                self._block(rnd, x0 + r * math.cos(t), y0 + r * math.sin(t), z0 + low, size, zz,
                            detail if zz > -3.4 else 3, shadow)                      # the deep ones are lost in haze anyway
            z, row = z - block * 0.66 / depth, row + 1                               # rows as far apart as they are drawn

    def _island(self):
        rnd = random.Random(41)
        self.add("island_cliff", FL.cliff(I.rim_radius), 0, 0, 0)
        self.add("island_lip", FL.lip(lambda t: I.TOP_EDGE * I.rim_radius(t)), 0, 0, 0)
        self._rock_wall(rnd, I.rim_radius)

        def on_side(t, z, sink):
            r = I.rim_radius(t) * float(FL.width_at(z)) - sink
            return r * math.cos(t), r * math.sin(t)

        def point(x, y, z, size, k):
            name = f"rock{k % 4}p{k % 3}"
            if name not in self.meshes:
                self.meshes[name] = FL.spike(k % 4, (1.6, 2.0, 2.4)[k % 3])
            tint = FL.layer_colour(z - 0.8) / M.rgb(146, 134, 128)
            self.add(name, self.meshes[name], x, y, z, size, rnd.uniform(0, math.tau), tuple(float(c) for c in tint))

        for k in range(11):                                   # long points hanging under the belly
            t, z = k * 2.39996 + 0.7, -4.0 - 3.6 * (k / 11)
            size = rnd.uniform(0.75, 1.15)
            x, y = on_side(t, z, size * 0.55)
            point(x, y, z, size * 1.15, k)
        point(0.0, 0.0, -8.0, 1.3, 11)
        for k in range(16):
            t, z = k * 2.39996 + 1.9, rnd.uniform(-2.6, -0.7)
            x, y = on_side(t, z, -0.22)
            out = np.array([math.cos(t), math.sin(t), 0.0])
            self.add(f"island_root{k}", FL.root((x, y, z), out, rnd.uniform(1.5, 3.6), rnd.uniform(0.10, 0.19), k), 0, 0, 0)
        crystal = FL.crystal(1.0, 0.19)
        for k in range(11):
            t, z = k * 2.39996 + 0.2, rnd.uniform(-6.3, -3.4)
            for m in range(rnd.randint(3, 4)):
                tt, zz = t + rnd.uniform(-0.07, 0.07), z + rnd.uniform(-0.3, 0.3)
                x, y = on_side(tt, zz, -0.10)
                lean = math.radians(rnd.uniform(105, 155))    # outwards and down
                geo = crystal.move(ry=lean, rz=tt + rnd.uniform(-0.4, 0.4))
                self.add(f"island_crystal{k}_{m}", geo, x, y, zz, rnd.uniform(0.60, 1.20), 0.0, (1.3, 1.3, 1.3))

        for k, (ang, dist, z, rad) in enumerate(((-0.55, 14.5, -2.2, 2.0), (0.42, 16.0, -1.0, 2.4), (-1.25, 12.0, -3.4, 1.3),
                                                  (1.30, 12.5, -2.8, 1.5), (0.05, 24.0, -3.0, 3.0))):
            d = math.cos(ang) * FORWARD + math.sin(ang) * RIGHT
            x, y = d[0] * dist, d[1] * dist

            def rim(t, rad=rad, k=k):
                return rad * (1.0 + 0.09 * math.sin(3 * t + k) + 0.05 * math.sin(5 * t + 2.0 * k))

            deep = 0.105 * rad + 0.02
            geo = M.merge([FL.lawn_disc(rim), FL.lip(rim, seed=k + 3, scale=0.75, around=240),
                           FL.cliff(rim, depth=deep, around=96, down=40, inset=0.12)])
            self.add(f"islet{k}", geo, x, y, z, shadow=False)
            self._rock_wall(rnd, rim, (x, y, z), deep, 0.30 * rad + 0.15, detail=3, shadow=False)
            point(x, y, z - 6.3 * deep, 0.34 * rad, k)
            self.add(f"pine{k % 3}", M.pine(k % 3), x - rad * 0.22, y + rad * 0.10, z, 0.55 * rad, rnd.uniform(0, 6.28))
            self.add(f"tree{k % 3}", M.round_tree(k % 3), x + rad * 0.34, y - rad * 0.18, z, 0.34 * rad, rnd.uniform(0, 6.28))

    # ------------------------------------------------------------ ground, grass and flowers
    def terrain(self):
        """Vertices (position, normal) and triangles of the ground."""
        n_a = 256
        th = np.arange(n_a) * math.tau / n_a
        if self.mode == "island":
            edge = np.array([I.TOP_EDGE * I.rim_radius(t) for t in th]) + 0.04
            rings = [edge * i / 28 for i in range(1, 29)]
        else:
            radii = np.r_[np.linspace(0.4, 14, 44), np.linspace(14.6, 46, 40)]
            rings = [np.full(n_a, r) for r in radii]
        V = [np.zeros((1, 3))]
        for rad in rings:
            x, y = rad * np.cos(th), rad * np.sin(th)
            V.append(np.c_[x, y, meadow_height(x, y) if self.mode == "meadow" else 0 * x])
        V = np.vstack(V)
        F = [(0, 1 + j, 1 + (j + 1) % n_a) for j in range(n_a)]
        for i in range(len(rings) - 1):
            a = 1 + i * n_a
            for j in range(n_a):
                k = (j + 1) % n_a
                F += [(a + j, a + n_a + j, a + n_a + k), (a + j, a + n_a + k, a + k)]
        F = np.array(F)
        return np.c_[V, M.smooth_normals(V, F)].astype("f4"), F.astype("i4")

    def grass(self, quality):
        """{variant: instance array} and flower instances; same seed every time."""
        rng = np.random.default_rng(5)
        board, meadow = GRASS_PER_TILE[quality]
        half = 7.9 if self.mode == "island" else 11.0
        area = (2 * half) ** 2
        n = int(area * max(board, meadow))
        x, y = rng.uniform(-half, half, n), rng.uniform(-half, half, n)
        dist = np.hypot(x, y)
        if self.mode == "island":
            angles = np.linspace(-math.pi, math.pi, 721)
            rim = np.array([I.TOP_EDGE * I.rim_radius(t) for t in angles])
            keep = dist < np.interp(np.arctan2(y, x), angles, rim) - 0.05
        else:
            keep = rng.uniform(0, 1, n) < np.clip(1.0 - (dist - 8.0) / 3.0, 0.0, 1.0)
        inb = np.maximum(np.abs(x), np.abs(y)) < 4.0
        keep &= rng.uniform(0, max(board, meadow), n) < np.where(inb, board, meadow)
        for a, b, r in self.blocked:
            keep &= (x - a) ** 2 + (y - b) ** 2 > (r * 0.85) ** 2
        x, y, inb = x[keep], y[keep], inb[keep]
        m = len(x)
        clump = 0.5 + 0.5 * np.sin(x * 2.3 + np.sin(y * 1.7) * 2) * np.sin(y * 2.9 + x * 0.8)
        height = np.where(inb, rng.uniform(0.030, 0.048, m), rng.uniform(0.062, 0.100, m) + 0.065 * clump ** 3)
        col = lawn_colour(x, y) * rng.uniform(0.97, 1.07, (m, 1))
        warm = rng.uniform(0, 1, m) < 0.07
        col[warm] *= (1.07, 1.04, 0.93)
        z = meadow_height(x, y) if self.mode == "meadow" else np.zeros(m)
        inst = np.c_[x, y, z, height, rng.uniform(0, math.tau, m), col].astype("f4")
        tufts = {v: inst[v::3] for v in range(3)}

        flowers = {}
        r = random.Random(23)
        groups = []
        if self.mode == "meadow":
            for px, py in ((70, 540), (132, 590), (178, 602), (372, 690), (366, 742), (416, 756), (466, 772), (498, 800), (566, 776),
                           (1000, 766), (1042, 750), (976, 795), (850, 785), (1115, 682), (1220, 602), (1356, 574), (1392, 530),
                           (980, 232), (1212, 326), (250, 270), (300, 266), (902, 214), (40, 525), (148, 548), (1330, 560)):
                hit = from_picture(px, py)
                if hit:
                    groups.append((hit[0], hit[1], 0.14, 5))
        scatter = 230 if self.mode == "island" else 50
        while scatter:
            gx, gy = r.uniform(-7.6, 7.6), r.uniform(-7.6, 7.6)
            scatter -= 1
            if not (on_board(gx, gy) and r.random() < 0.93):
                groups.append((gx, gy, 0.22, r.randint(2, 9 if self.mode == "island" else 4)))
        for gx, gy, spread, count in groups:
            c = r.randrange(len(FLOWER_COLOURS))
            for _ in range(count):
                fx, fy = gx + r.gauss(0, spread), gy + r.gauss(0, spread)
                if (self.mode == "meadow" or I.inside(fx, fy, 0.1)) and all((fx - a) ** 2 + (fy - b) ** 2 > rr * rr for a, b, rr in self.blocked):
                    fz = float(meadow_height(fx, fy)) if self.mode == "meadow" else 0.0
                    flowers.setdefault(c, []).append((fx, fy, fz, r.uniform(1.1, 1.8) if self.mode == "island" else r.uniform(0.85, 1.25), r.uniform(0, math.tau), 1, 1, 1))
        return tufts, {c: np.array(v, "f4") for c, v in flowers.items()}
