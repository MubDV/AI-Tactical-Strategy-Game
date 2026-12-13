"""The few flat pictures the HUD needs: highlight swatches, the menu backdrop and the unit icons (rendered from the 3D models)."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import pygame

from . import art_terrain as T
from . import constants as K
from .camera import Camera
from .gfx import new_surface, shade, tile_distance
from tactical_game.domain import Direction, Side, UnitType

Sprite = Tuple[pygame.Surface, Tuple[int, int]]


def team_palette(side: Side) -> dict:
    return K.HUMAN if side == Side.HUMAN else K.AI


def make_highlight(color, fill_alpha=64, border_alpha=235, rim=0.90) -> pygame.Surface:
    """Pixel-exact translucent diamond swatch (the legend and the tile art use it)."""
    s = new_surface(K.TW, K.TH)
    light = shade(color, 1.35)
    for y in range(K.TH):
        for x in range(K.TW):
            d, a, b = tile_distance(x, y)
            if d > 1:
                continue
            if d > rim:
                s.set_at((x, y), (*color, border_alpha))
            elif d > rim - 0.07:
                s.set_at((x, y), (*light, min(255, fill_alpha + 70)))
            else:
                s.set_at((x, y), (*color, fill_alpha))
    return s


def render_unit(utype: UnitType, side: Side, size: int, supersample: int = 3) -> pygame.Surface:
    """A unit rendered from its 3D model into a transparent size x size picture (menu icons, the asset list)."""
    from .cpu_render.scene3d import Batch, unit_parts
    S = size * supersample
    yaw_cam = math.radians(52.0) + (math.pi if side == Side.AI else 0.0)
    k = {UnitType.TANK: 7.0}.get(utype, 8.6)
    cam = Camera(yaw_cam, math.radians(24.0), 1.0, dist=9.0, focal=S * k, centre=(S / 2, S * 0.52),
                 target_z=0.40)
    surf = pygame.Surface((S, S), pygame.SRCALPHA)
    batch = Batch()
    batch.extend(unit_parts(utype, side, 0.0, 0.0, math.pi if side == Side.AI else 0.0, now=0.3, track=False))
    batch.draw(surf, cam, 1.0)
    return pygame.transform.smoothscale(surf, (size, size)) if supersample > 1 else surf


class Art:
    def __init__(self):
        self.bg_plain = T.make_background()
        self.hl = {
            "move": make_highlight(K.HL_MOVE, 88),
            "attack": make_highlight(K.HL_ATTACK, 104),
            "burrow": make_highlight(K.HL_BURROW, 96),
            "hover": make_highlight(K.HL_HOVER, 34, 200),
            "select": make_highlight(K.HL_SELECT, 46, 255, 0.84),
            "blocked": make_highlight((255, 90, 90), 40, 200),
        }
        self._icons: Dict[tuple, pygame.Surface] = {}
        self.render = render_unit                       # the GPU renderer puts its own here

    def warm_up(self):
        """Render the 3D icons once at start-up (so the HUD never stalls)."""
        for u in UnitType:
            for s in (Side.HUMAN, Side.AI):
                self.icon(u, s, 30)

    def icon(self, utype: UnitType, side: Side, size: int = 30) -> pygame.Surface:
        key = (utype, side, size)
        if key not in self._icons:
            self._icons[key] = self.render(utype, side, size)
        return self._icons[key]

    def unit(self, utype: UnitType, side: Side, facing: Direction = Direction.E) -> Sprite:
        """A 48x48 picture of a unit and its anchor (the asset list and AssetManager use it)."""
        return self.icon(utype, side, 48), (24, 40)
