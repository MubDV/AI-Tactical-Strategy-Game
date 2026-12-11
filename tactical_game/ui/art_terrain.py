"""Small flat pictures drawn by code: the 48x24 terrain swatches used by the HUD legend and the asset list, and the menu backdrop.
The 3D look of the board lives in models.py, scene3d.py and world.py."""
from __future__ import annotations

import math
import random

import pygame

from . import constants as K
from .gfx import (circle_pts, hash01, iso, iso_box, lerp_pt, mix, new_surface, outline, shade,
                  speckle, tile_distance)

TW, TH = K.TW, K.TH

GROUND_COLORS = {
    "grass": (K.GRASS_A, K.GRASS_B),
    "forest": ((72, 132, 72), (66, 124, 66)),
    "rock": ((118, 114, 110), (108, 104, 102)),
}


# ---------------------------------------------------------------- ground tiles
def make_ground_tile(kind: str, parity: int, variant: int, tint=None, tint_amount: float = 0.0):
    """One 48x24 diamond tile. Pixel-exact so neighbours tile with no gaps."""
    base = GROUND_COLORS[kind][parity]
    if tint is not None:
        base = mix(base, tint, tint_amount)
    s = new_surface(TW, TH)
    seed = variant * 7 + parity + (0 if kind == "grass" else 31)
    rng = random.Random(seed * 13 + 5)
    for y in range(TH):
        for x in range(TW):
            d, a, b = tile_distance(x, y)
            if d > 1:
                continue
            n = hash01(x, y, seed)
            f = 1.0 + (n - 0.5) * 0.10 - (b / 12.0) * 0.035
            c = shade(base, f)
            if d > 0.925:                       # bevelled rim: light on the back edges, dark on the front
                if b < 0:
                    c = shade(base, 1.20 if a < 0 else 1.10)
                else:
                    c = shade(base, 0.74 if a < 0 else 0.64)
            s.set_at((x, y), c)

    def inside(px, py):
        return 0 <= px < TW and 0 <= py < TH and tile_distance(px, py)[0] < 0.78

    if kind == "grass":
        for _ in range(4 + variant % 3):        # grass tufts
            x, y = rng.randrange(8, 40), rng.randrange(6, 19)
            if inside(x, y) and inside(x, y - 2):
                s.set_at((x, y - 2), shade(base, 1.28))
                s.set_at((x, y - 1), shade(base, 1.14))
                s.set_at((x, y), shade(base, 0.78))
                if inside(x + 2, y - 1):
                    s.set_at((x + 2, y - 1), shade(base, 1.18))
                    s.set_at((x + 2, y), shade(base, 0.80))
        if variant in (2, 3):                   # flowers
            for _ in range(2):
                x, y = rng.randrange(10, 38), rng.randrange(7, 18)
                if inside(x, y):
                    col = rng.choice([(250, 246, 220), (255, 224, 120), (255, 170, 190)])
                    s.set_at((x, y), col)
                    s.set_at((x, y + 1), shade(base, 0.75))
    elif kind == "forest":
        for _ in range(7):                      # fallen needles and moss
            x, y = rng.randrange(8, 40), rng.randrange(5, 19)
            if inside(x, y) and inside(x + 1, y):
                col = rng.choice([shade(base, 0.72), (122, 96, 60), shade(base, 1.2)])
                s.set_at((x, y), col)
                s.set_at((x + 1, y), col)
    else:                                       # rock floor: cracks and chips
        for _ in range(6):
            x, y = rng.randrange(8, 40), rng.randrange(5, 19)
            if inside(x, y) and inside(x + 2, y + 1):
                s.set_at((x, y), shade(base, 0.62))
                s.set_at((x + 1, y), shade(base, 0.62))
                s.set_at((x + 2, y + 1), shade(base, 0.62))
    return s


# ---------------------------------------------------------------- plain backdrop (menus)
def make_background() -> pygame.Surface:
    """A soft golden-hour sky gradient for the screens that have no 3D scene behind them."""
    W, H = K.LOGICAL_W, K.LOGICAL_H
    bg = pygame.Surface((W, H))
    top, mid, low = (226, 178, 132), (248, 214, 150), (150, 190, 96)
    for y in range(H):
        t = y / (H - 1)
        c = mix(top, mid, t / 0.6) if t < 0.6 else mix(mid, low, (t - 0.6) / 0.4)
        bg.fill(c, (0, y, W, 1))
    return bg
