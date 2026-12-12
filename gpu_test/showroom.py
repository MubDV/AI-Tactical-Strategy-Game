"""A stand to look at the units close up: the tank in both team colours on the board."""
from __future__ import annotations

import math
import random

import numpy as np

from . import scene as S
from . import tank as TK


class Showroom(S.Scene):
    def __init__(self):
        self.mode, self.rnd = "meadow", random.Random(1)                 # the meadow's ground, sky and light
        self.meshes, self.items, self.no_shadow, self.blocked = {}, {}, set(), []
        self.ao = np.ones((S.AO_SIZE, S.AO_SIZE), np.float32)
        for paint, x, yaw in (("blue", -0.7, -55), ("red", 0.7, -125)):
            self.add(f"tank_{paint}", TK.tank(paint), x, 0.0, 0, 1.0, math.radians(yaw))
            self.darken(x, 0.0, 0.45, 0.55)
            self.blocked.append((x, 0.0, 0.45))
