"""A stand to look at the units close up: every unit on the board, the blue side in front and the red behind."""
from __future__ import annotations

import math
import random

import numpy as np

from . import scene as S
from . import tank as TK
from . import troops as TR

# kind, place along the row, which way the blue one faces (the red one mirrors it)
LINE = (("tank", -2.3, -55), ("sniper", -1.15, -48), ("bomber", -0.1, -72), ("miner", 0.9, -80), ("scout", 1.9, -80))


class Showroom(S.Scene):
    def __init__(self):
        self.mode, self.rnd = "meadow", random.Random(1)                 # the meadow's ground, sky and light
        self.meshes, self.items, self.no_shadow, self.blocked = {}, {}, set(), []
        self.ao = np.ones((S.AO_SIZE, S.AO_SIZE), np.float32)
        for paint, y in (("blue", -0.75), ("red", 0.95)):
            for kind, x, yaw in LINE:
                if paint == "red":
                    x, yaw = x + 0.35, -180 - yaw
                tank = kind == "tank"
                geo = TK.tank(paint) if tank else TR.troop(kind, paint)
                self.add(f"{kind}_{paint}", geo, x, y, 0, 1.0 if tank else 1.05, math.radians(yaw))
                self.darken(x, y, 0.45 if tank else 0.32, 0.55)
                self.blocked.append((x, y, 0.45 if tank else 0.34))
