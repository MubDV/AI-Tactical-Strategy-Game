"""The sky and the clouds around the floating island.

The sky is worked out per pixel from the direction each pixel looks in, so it follows the camera when it orbits or tilts: warm
gold at the horizon, dusty rose overhead, a sun glow, and a deeper rose-gold below the horizon where the clouds lie under the island.
The clouds are soft sprites placed in the world (so they slide with parallax when the camera moves).
"""
from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np
import pygame

HORIZON = np.array([255.0, 232.0, 176.0])
MID = np.array([250.0, 214.0, 162.0])
ZENITH = np.array([206.0, 170.0, 166.0])
DEEP = np.array([238.0, 168.0, 140.0])
BELOW = np.array([252.0, 210.0, 164.0])
SUN_DIR = np.array([0.62, 0.52, 0.30])
SUN_DIR = SUN_DIR / np.linalg.norm(SUN_DIR)                  # a low sun, North-East
SUN_RGB = np.array([255.0, 238.0, 184.0])


def render_sky(cam, w: int, h: int, fine: bool = True) -> pygame.Surface:
    """The sky for this camera direction, at size (w, h). Computed on a coarse grid and smoothly scaled up."""
    gw, gh = max(2, w // 10), max(2, h // 10)
    xs = (np.arange(gw) + 0.5) * (640.0 / gw)                  # logical pixel columns / rows of the grid cells
    ys = (np.arange(gh) + 0.5) * (360.0 / gh)
    a = ((xs - cam.cx) / cam.focal)[:, None]
    b = (-(ys - cam.cy) / cam.focal)[None, :]
    d = cam.fwd[None, None, :] + cam.right[None, None, :] * a[..., None] + cam.up[None, None, :] * b[..., None]
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    e = d[..., 2]
    up = np.clip(e / 0.8, 0.0, 1.0) ** 0.8
    col_up = np.where(up[..., None] < 0.4, HORIZON + (MID - HORIZON) * (up[..., None] / 0.4),
                      MID + (ZENITH - MID) * ((up[..., None] - 0.4) / 0.6))
    dn = np.clip(-e / 0.55, 0.0, 1.0)[..., None]
    col_dn = HORIZON + (BELOW - HORIZON) * np.minimum(dn * 2.0, 1.0) + (DEEP - BELOW) * np.clip(dn * 2.0 - 1.0, 0.0, 1.0)
    col = np.where(e[..., None] >= 0, col_up, col_dn)
    band = np.exp(-(e / 0.07) ** 2)[..., None] * 0.30                 # a bright haze on the horizon
    col = col + (np.array([255.0, 244.0, 208.0]) - col) * band
    sd = np.clip((d * SUN_DIR).sum(axis=2), 0.0, 1.0)
    glow = (sd ** 6 * 0.30 + sd ** 40 * 0.55 + sd ** 400 * 0.9)[..., None]
    col = col + (SUN_RGB - col) * np.clip(glow, 0.0, 1.0)
    surf = pygame.surfarray.make_surface(np.clip(col, 0, 255).astype(np.uint8))
    return pygame.transform.smoothscale(surf, (w, h)) if fine else pygame.transform.scale(surf, (w, h))


def _sprite(seed: int, w: int = 96, h: int = 40) -> pygame.Surface:
    """One soft puffy cloud made of blurry blobs: warm white on top, rose underneath. Colour is set everywhere (not only where
    the cloud is) so scaling it never brings in dark fringes."""
    rnd = random.Random(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    xx = (xx + 0.5) / w
    yy = (yy + 0.5) / h
    field = np.zeros((h, w))
    for _ in range(7):
        cx, cy = rnd.uniform(0.22, 0.78), rnd.uniform(0.46, 0.62)
        rx, ry = rnd.uniform(0.12, 0.22), rnd.uniform(0.14, 0.26)
        field += np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) * 1.3)
    field += 0.5 * np.exp(-(((xx - 0.5) / 0.42) ** 2 + ((yy - 0.62) / 0.12) ** 2))        # a flatter base
    alpha = np.clip((field - 0.25) / 0.75, 0.0, 1.0)
    alpha = alpha * alpha * (3 - 2 * alpha)
    t = np.clip((yy - 0.25) / 0.5, 0.0, 1.0)[..., None]                                    # 0 on top .. 1 underneath
    rgb = np.array([255.0, 250.0, 238.0]) * (1 - t) + np.array([250.0, 184.0, 160.0]) * t
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.surfarray.pixels3d(surf)[:] = np.transpose(rgb, (1, 0, 2)).astype(np.uint8)
    pygame.surfarray.pixels_alpha(surf)[:] = (alpha.T * 255).astype(np.uint8)
    return surf


class CloudField:
    """Clouds placed in the world: a sea of them far below the island and a few drifting high up in the distance."""

    def __init__(self, seed: int = 9):
        rnd = random.Random(seed)
        self.sprites = [_sprite(s) for s in range(4)]
        items: List[Tuple[float, float, float, float, int, float]] = []
        for _ in range(52):                                              # below: the cloud sea
            a, d = rnd.uniform(0, math.tau), rnd.uniform(4.0, 52.0)
            items.append((d * math.cos(a), d * math.sin(a), rnd.uniform(-38.0, -16.0), rnd.uniform(16.0, 34.0), rnd.randrange(4), 0.95))
        for _ in range(9):                                               # wisps near the island's underside
            a, d = rnd.uniform(0, math.tau), rnd.uniform(11.0, 24.0)
            items.append((d * math.cos(a), d * math.sin(a), rnd.uniform(-10.0, -4.0), rnd.uniform(6.0, 10.0), rnd.randrange(4), 0.8))
        for _ in range(12):                                              # above: far clouds near the horizon
            a, d = rnd.uniform(0, math.tau), rnd.uniform(60.0, 95.0)
            items.append((d * math.cos(a), d * math.sin(a), rnd.uniform(6.0, 22.0), rnd.uniform(22.0, 40.0), rnd.randrange(4), 0.7))
        self.P = np.array([[x, y, z] for x, y, z, *_ in items])
        self.W = np.array([it[3] for it in items])
        self.kind = [it[4] for it in items]
        self.alpha = np.array([it[5] for it in items])
        self._cache = {}

    def draw(self, surf: pygame.Surface, cam, ws: float, hq: bool = True):
        sx, sy, zf = cam.project(self.P, ws)
        order = np.argsort(-zf)
        W, H = surf.get_size()
        for i in order.tolist():
            if zf[i] < 4.0:
                continue
            wpx = int(self.W[i] * cam.focal / zf[i] * ws)
            if wpx < 6 or wpx > 4 * W:
                continue
            q = int(round(math.log(wpx) / 0.10))                        # sizes in steps of about 10%: far fewer sprites to make
            wq = max(4, int(round(math.exp(q * 0.10))))
            hq_px = max(2, int(wq * 40 / 96))
            x, y = int(sx[i]) - wq // 2, int(sy[i]) - hq_px // 2
            if x > W or x + wq < 0 or y > H or y + hq_px < 0:
                continue
            key = (self.kind[i], q, float(self.alpha[i]), hq)
            spr = self._cache.get(key)
            if spr is None:
                if len(self._cache) > 300:
                    self._cache.clear()
                scale = pygame.transform.smoothscale if hq else pygame.transform.scale
                spr = scale(self.sprites[self.kind[i]], (wq, hq_px))
                spr.set_alpha(int(255 * key[2]))
                self._cache[key] = spr
            surf.blit(spr, (x, y))
