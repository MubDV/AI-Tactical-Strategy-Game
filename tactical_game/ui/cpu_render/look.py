"""The finishing touches that turn flat polygons into a picture: soft shadows, ground contact shading, a vignette, a light
bloom, a colour grade for the lit colours and a few drifting motes.

Everything uses pygame's own scaling and blend blits (and numpy for the colour maths), so there is no extra dependency and
the per-frame cost stays small. The colour grade is applied to colours (once, when a model is placed), never to a whole
frame, so props, ground and units always agree.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pygame

LUMA = np.array([0.299, 0.587, 0.114])
SHADOW_MUL = (150, 168, 196)                     # what a cast shadow multiplies the ground by (a cool, soft dark)
CONTACT_MUL = (196, 206, 214)                    # the lighter darkening where an object meets the ground


# ---------------------------------------------------------------- colour grade
def grade_rgb(c):
    """A gentle filmic grade for lit colours (0..255, any shape ending in 3): a soft S-curve, a little more saturation, warm
    highlights and cool shadows."""
    x = np.clip(np.asarray(c, dtype=np.float64) / 255.0, 0.0, 1.0)
    x = 0.70 * x + 0.30 * (x * x * (3.0 - 2.0 * x))
    lum = (x * LUMA).sum(axis=-1, keepdims=True)
    x = lum + (x - lum) * 1.07
    x = x + (lum - 0.5) * np.array([0.05, 0.015, -0.05])
    return np.clip(x, 0.0, 1.0) * 255.0


# ---------------------------------------------------------------- soft shadows
Shape = Tuple[Sequence[Tuple[float, float]], Tuple[int, int, int]]


def soft_mask(size: Tuple[int, int], shapes: Sequence[Shape], div: int = 6, fill=(255, 255, 255), fine: bool = False) -> pygame.Surface:
    """A multiply mask of `size`: white (`fill`) everywhere, the shapes in their colour, all blurred over about `div` pixels.
    The shapes are painted small and scaled up with smoothing; `fine` paints them at twice that size first (smoother edges)."""
    w, h = size
    k = max(1, div // 2) if fine else div
    a = pygame.Surface((max(2, w // k), max(2, h // k)))
    a.fill(fill)
    for pts, col in shapes:
        pygame.draw.polygon(a, col, [(x / k, y / k) for x, y in pts])
    if fine and k != div:
        a = pygame.transform.smoothscale(a, (max(2, w // div), max(2, h // div)))
    return pygame.transform.smoothscale(a, (w, h))


def soft_multiply(dst: pygame.Surface, shapes: Sequence[Shape], div: int = 6, fine: bool = False):
    """Darken `dst` under the shapes with soft edges, touching only the small rectangle they cover."""
    if not shapes:
        return
    xs = [x for pts, _ in shapes for x, _ in pts]
    ys = [y for pts, _ in shapes for _, y in pts]
    m = 2 * div
    W, H = dst.get_size()
    x0, y0 = max(0, int(min(xs)) - m), max(0, int(min(ys)) - m)
    x1, y1 = min(W, int(max(xs)) + m + 1), min(H, int(max(ys)) + m + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    local = [([(x - x0, y - y0) for x, y in pts], col) for pts, col in shapes]
    dst.blit(soft_mask((x1 - x0, y1 - y0), local, div, fine=fine), (x0, y0), special_flags=pygame.BLEND_RGB_MULT)


def ellipse_pts(cx: float, cy: float, rx: float, ry: float, n: int = 14):
    return [(cx + rx * math.cos(math.tau * i / n), cy + ry * math.sin(math.tau * i / n)) for i in range(n)]


# ---------------------------------------------------------------- vignette and bloom
_VIG: Dict[tuple, pygame.Surface] = {}


def vignette(size: Tuple[int, int], strength: float = 0.30) -> pygame.Surface:
    key = (size, strength)
    if key not in _VIG:
        sw, sh = 128, 72
        yy, xx = np.mgrid[0:sh, 0:sw]
        r = np.hypot((xx / (sw - 1) - 0.5) * 2.0 * 0.92, (yy / (sh - 1) - 0.5) * 2.0)
        v = 1.0 - strength * np.clip(r - 0.35, 0.0, None) ** 2 / 0.9
        v = np.clip(v, 0.0, 1.0)
        arr = np.stack([v * 0.97, v * 0.985, v], axis=-1) * 255.0
        small = pygame.surfarray.make_surface(arr.transpose(1, 0, 2).astype(np.uint8))
        _VIG[key] = pygame.transform.smoothscale(small, size)
    return _VIG[key]


def apply_vignette(surf: pygame.Surface, strength: float = 0.30):
    surf.blit(vignette(surf.get_size(), strength), (0, 0), special_flags=pygame.BLEND_RGB_MULT)


def make_glow(surf: pygame.Surface, strength: float = 0.38, threshold: int = 200, tint=(255, 236, 200)) -> pygame.Surface:
    """The warm glow around the brightest parts of `surf`, as a picture to be added back with `add_glow`."""
    w, h = surf.get_size()
    small = pygame.transform.smoothscale(surf, (max(2, w // 4), max(2, h // 4)))
    small.fill((threshold,) * 3, special_flags=pygame.BLEND_RGB_SUB)
    boosted = small.copy()
    for _ in range(2):                                             # x4: the bright pass is faint, lift it
        boosted.blit(small, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        small = boosted.copy()
    tiny = pygame.transform.smoothscale(boosted, (max(2, w // 16), max(2, h // 16)))
    glow = pygame.transform.smoothscale(tiny, (w, h))
    glow.fill(tuple(int(strength * t) for t in tint), special_flags=pygame.BLEND_RGB_MULT)
    return glow


def add_glow(surf: pygame.Surface, glow: pygame.Surface):
    surf.blit(glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def bloom(surf: pygame.Surface, strength: float = 0.38):
    add_glow(surf, make_glow(surf, strength))


# ---------------------------------------------------------------- clouds
def paint_clouds(sky: pygame.Surface, seed: int = 7, count: int = 6):
    """Soft, warm clouds in the sky (warm white on top, pink underneath), blurred by painting small and scaling up."""
    import random
    rnd = random.Random(seed)
    w, h = sky.get_size()
    k = 4
    layer = pygame.Surface((w // k, h // k), pygame.SRCALPHA)
    for i in range(count):
        cx, cy = rnd.uniform(0.05, 0.95) * w / k, rnd.uniform(0.04, 0.42) * h / k
        s = rnd.uniform(0.7, 1.3) * w / k / 7.0
        for j in range(7):
            dx, dy = rnd.uniform(-1.8, 1.8) * s, rnd.uniform(-0.35, 0.35) * s
            rx, ry = rnd.uniform(0.9, 1.7) * s, rnd.uniform(0.45, 0.8) * s
            pygame.draw.ellipse(layer, (255, 196, 170, 70), (cx + dx - rx, cy + dy - ry + 0.28 * s, 2 * rx, 2 * ry))
        for j in range(7):
            dx, dy = rnd.uniform(-1.8, 1.8) * s, rnd.uniform(-0.45, 0.2) * s
            rx, ry = rnd.uniform(0.8, 1.5) * s, rnd.uniform(0.4, 0.75) * s
            pygame.draw.ellipse(layer, (255, 248, 232, 96), (cx + dx - rx, cy + dy - ry, 2 * rx, 2 * ry))
    layer = pygame.transform.smoothscale(layer, (w // 2, h // 2))
    layer = pygame.transform.smoothscale(layer, (w, h))
    sky.blit(layer, (0, 0))


# ---------------------------------------------------------------- motes
class Motes:
    """A few specks of pollen drifting up through the light. World space, so they stay put when the camera moves."""

    def __init__(self, n: int = 46, seed: int = 3, extent: float = 6.5):
        rnd = np.random.default_rng(seed)
        self.p0 = np.c_[rnd.uniform(-extent, extent, n), rnd.uniform(-extent, extent, n), rnd.uniform(0.0, 3.0, n)]
        self.speed = rnd.uniform(0.08, 0.22, n)
        self.phase = rnd.uniform(0, math.tau, n)
        self.size = rnd.uniform(0.6, 1.5, n)

    def draw(self, surf: pygame.Surface, cam, ws: float, now: float):
        t = now
        z = (self.p0[:, 2] + t * self.speed) % 3.2 + 0.15
        x = self.p0[:, 0] + 0.35 * np.sin(t * 0.35 + self.phase)
        y = self.p0[:, 1] + 0.35 * np.cos(t * 0.29 + self.phase * 1.3)
        sx, sy, zf = cam.project(np.c_[x, y, z], ws)
        fade = np.clip(np.minimum(z / 0.8, (3.2 - z) / 0.8), 0.0, 1.0)
        W, H = surf.get_size()
        for px, py, d, f, sz in zip(sx.tolist(), sy.tolist(), zf.tolist(), fade.tolist(), self.size.tolist()):
            if d > 0.5 and 0 <= px < W and 0 <= py < H and f > 0.05:
                r = max(1, int(round(sz * ws * 0.55)))
                c = (int(255 * (0.55 + 0.45 * f)), int(240 * (0.5 + 0.5 * f)), int(196 * (0.4 + 0.6 * f)))
                pygame.draw.circle(surf, c, (int(px), int(py)), r)
