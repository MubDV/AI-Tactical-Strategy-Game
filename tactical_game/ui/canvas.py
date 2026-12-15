"""Smooth drawing for the interface: rounded glass shapes and the Fredoka font, at the window's own resolution.

Everything is given in logical units (the 640x360 layout of `constants.py`); a `Canvas` multiplies by `k`, the
number of real pixels per logical unit, so the same layout code is sharp at any window size. Shapes are drawn
three times larger and shrunk once (that is the anti-aliasing) and kept, so a frame is mostly blits.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Sequence, Tuple

import pygame

from . import constants as K

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
FONT_FILES = {500: "Fredoka-Medium.ttf", 600: "Fredoka-SemiBold.ttf", 700: "Fredoka-Bold.ttf"}
SUPER = 3                       # shapes are drawn this many times larger, then shrunk
MEASURE_K = 4                   # text is measured at this scale, so a line wraps the same at every window size
MAX_SHAPES, MAX_TEXTS = 700, 1800

_fonts: Dict[Tuple[int, int], pygame.font.Font] = {}
_shapes: Dict[tuple, pygame.Surface] = {}
_texts: Dict[tuple, pygame.Surface] = {}


def reset():
    """Forget every font and picture made so far. pygame.quit() invalidates the fonts, so the app calls this on start and exit."""
    _fonts.clear()
    _shapes.clear()
    _texts.clear()


def _font(weight: int, px: int) -> pygame.font.Font:
    key = (weight, max(4, px))
    f = _fonts.get(key)
    if f is None:
        if not pygame.font.get_init():
            pygame.font.init()
        try:
            f = pygame.font.Font(os.path.join(FONT_DIR, FONT_FILES.get(weight, FONT_FILES[500])), key[1])
        except (OSError, pygame.error):
            f = pygame.font.Font(None, key[1])                           # a missing file must not stop the game
        _fonts[key] = f
    return f


def text_width(s: str, size: float = 8, weight: int = 500) -> float:
    """Width in logical units."""
    return _font(weight, round(size * MEASURE_K)).size(s)[0] / MEASURE_K


def wrap(s: str, max_width: float, size: float = 8, weight: int = 500) -> List[str]:
    """Greedy word wrap into lines no wider than `max_width` logical units."""
    lines, cur = [], ""
    for word in s.split():
        trial = word if not cur else cur + " " + word
        if text_width(trial, size, weight) <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _keep(cache: dict, limit: int, key, make):
    hit = cache.get(key)
    if hit is None:
        if len(cache) >= limit:
            cache.clear()
        hit = cache[key] = make()
    return hit


def _shrink(big: pygame.Surface, size: Tuple[int, int]) -> pygame.Surface:
    return pygame.transform.smoothscale(big, size)


def _blank(w: int, h: int, color) -> pygame.Surface:
    s = pygame.Surface((max(1, w), max(1, h)), pygame.SRCALPHA)
    s.fill((color[0], color[1], color[2], 0))                            # same colour all over, so shrinking does not darken edges
    return s


def _solid(size, color) -> pygame.Surface:
    s = pygame.Surface(size, pygame.SRCALPHA)
    s.fill(color)
    return s


def _rgba(color) -> tuple:
    return (int(color[0]), int(color[1]), int(color[2]), int(color[3]) if len(color) > 3 else 255)


class Canvas:
    """A surface plus the scale it is drawn at. `Canvas.of(surface)` works out the scale from the surface's width."""

    def __init__(self, surf: pygame.Surface, k: float = None):
        self.surf = surf
        self.k = k if k is not None else surf.get_width() / K.LOGICAL_W

    @staticmethod
    def of(dst) -> "Canvas":
        return dst if isinstance(dst, Canvas) else Canvas(dst)

    # ---------------------------------------------------------------- shapes
    def px(self, x: float, y: float, w: float = 0, h: float = 0) -> pygame.Rect:
        k = self.k
        x0, y0 = round(x * k), round(y * k)
        return pygame.Rect(x0, y0, max(1, round((x + w) * k) - x0), max(1, round((y + h) * k) - y0))

    def rrect(self, rect, color, radius: float = 0, width: float = 0):
        """A filled (or outlined, `width` > 0) rectangle with round corners. `color` may carry an alpha."""
        r = self.px(*rect)
        color = _rgba(color)
        rad, wid = round(radius * self.k * SUPER), round(width * self.k * SUPER) if width else 0
        if width:
            wid = max(1, wid)

        def make():
            big = _blank(r.w * SUPER, r.h * SUPER, color)
            pygame.draw.rect(big, color, big.get_rect(), wid, border_radius=min(rad, r.w * SUPER // 2, r.h * SUPER // 2))
            return _shrink(big, r.size)
        self.surf.blit(_keep(_shapes, MAX_SHAPES, ("r", r.w, r.h, rad, wid, color), make), r.topleft)

    def circle(self, centre, radius: float, color, width: float = 0):
        k = self.k
        r = max(1, round(radius * k))
        cx, cy = round(centre[0] * k), round(centre[1] * k)
        color = _rgba(color)
        wid = max(1, round(width * k * SUPER)) if width else 0
        pad = 1

        def make():
            n = (2 * (r + pad)) * SUPER
            big = _blank(n, n, color)
            pygame.draw.circle(big, color, (n // 2, n // 2), r * SUPER, wid)
            return _shrink(big, (2 * (r + pad), 2 * (r + pad)))
        self.surf.blit(_keep(_shapes, MAX_SHAPES, ("c", r, wid, color), make), (cx - r - pad, cy - r - pad))

    def line(self, a, b, color, width: float = 1):
        k = self.k
        color = _rgba(color)
        pad = max(2, round(width * k) + 1)
        x0, y0 = min(a[0], b[0]) * k - pad, min(a[1], b[1]) * k - pad
        ox, oy = math.floor(x0), math.floor(y0)
        w = math.ceil(max(a[0], b[0]) * k + pad) - ox
        h = math.ceil(max(a[1], b[1]) * k + pad) - oy
        pa = ((a[0] * k - ox) * SUPER, (a[1] * k - oy) * SUPER)
        pb = ((b[0] * k - ox) * SUPER, (b[1] * k - oy) * SUPER)
        wid = max(1, round(width * k * SUPER))

        def make():
            big = _blank(w * SUPER, h * SUPER, color)
            pygame.draw.line(big, color, pa, pb, wid)
            pygame.draw.circle(big, color, pa, wid / 2)                  # round ends
            pygame.draw.circle(big, color, pb, wid / 2)
            return _shrink(big, (w, h))
        key = ("l", w, h, tuple(round(v, 1) for v in pa + pb), wid, color)
        self.surf.blit(_keep(_shapes, MAX_SHAPES, key, make), (ox, oy))

    def poly(self, points: Sequence[Tuple[float, float]], color):
        k = self.k
        color = _rgba(color)
        xs, ys = [p[0] * k for p in points], [p[1] * k for p in points]
        ox, oy = math.floor(min(xs)) - 1, math.floor(min(ys)) - 1
        w, h = math.ceil(max(xs)) + 1 - ox, math.ceil(max(ys)) + 1 - oy
        pts = [((x - ox) * SUPER, (y - oy) * SUPER) for x, y in zip(xs, ys)]

        def make():
            big = _blank(w * SUPER, h * SUPER, color)
            pygame.draw.polygon(big, color, pts)
            return _shrink(big, (w, h))
        key = ("p", w, h, tuple(round(v, 1) for p in pts for v in p), color)
        self.surf.blit(_keep(_shapes, MAX_SHAPES, key, make), (ox, oy))

    def glass(self, rect, fill, edge, radius: float = 12, shadow: bool = True):
        """A soft panel: a faint shadow, the translucent fill and a hairline edge, built once and blitted."""
        r = self.px(*rect)
        pad = round(4 * self.k) if shadow else 0
        fill, edge = _rgba(fill), _rgba(edge)

        def make():
            k = self.k
            pic = pygame.Surface((r.w + 2 * pad, r.h + 2 * pad), pygame.SRCALPHA)
            c = Canvas(pic, k)
            x, y, w, h = pad / k, pad / k, r.w / k, r.h / k
            if shadow:
                for grow, strength in ((3, .25), (2, .35), (1, .5)):
                    c.rrect((x - grow * .6, y - grow * .6 + 2, w + grow * 1.2, h + grow * 1.2),
                            (*K.GLASS_SHADOW, round(255 * .16 * strength)), radius + grow * .6)
            c.rrect((x, y, w, h), fill, radius)
            c.rrect((x + .4, y + .4, w - .8, h - .8), edge, radius, width=.8)
            return pic
        key = ("g", r.w, r.h, pad, round(radius * self.k), fill, edge)
        self.surf.blit(_keep(_shapes, MAX_SHAPES, key, make), (r.x - pad, r.y - pad))

    def image(self, surf: pygame.Surface, x: float, y: float):
        """A picture that is already the right size in real pixels (see `size`)."""
        self.surf.blit(surf, (round(x * self.k), round(y * self.k)))

    def size(self, logical: float) -> int:
        """A logical length in real pixels (for asking `Art.icon` for the right picture size)."""
        return max(1, round(logical * self.k))

    def dim(self, color):
        """Tint everything drawn so far (and the picture under it) with a translucent colour."""
        color = _rgba(color)
        veil = _keep(_shapes, MAX_SHAPES, ("v", self.surf.get_size(), color),
                     lambda: _solid(self.surf.get_size(), color))
        self.surf.blit(veil, (0, 0))

    # ---------------------------------------------------------------- text
    def width(self, s: str, size: float = 8, weight: int = 500) -> float:
        """Width in logical units, as it comes out at this canvas's scale (small letters are fitted to whole pixels)."""
        return _font(weight, max(4, round(size * self.k))).size(s)[0] / self.k

    def wrap(self, s: str, max_width: float, size: float = 8, weight: int = 500) -> List[str]:
        lines, cur = [], ""
        for word in s.split():
            trial = word if not cur else cur + " " + word
            if self.width(trial, size, weight) <= max_width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    def text(self, s: str, x: float, y: float, color=(255, 255, 255), size: float = 8, weight: int = 500,
             anchor: str = "l", halo: bool = False, alpha: int = 255) -> pygame.Rect:
        """`y` is the middle of the line; `anchor` is 'l' (x is the left edge), 'm' (middle) or 'r' (right edge).
        `halo` puts a dark outline round the letters, for text that sits straight on the picture."""
        if not s:
            return pygame.Rect(0, 0, 0, 0)
        px = max(4, round(size * self.k))
        color = tuple(color[:3])
        pic = _keep(_texts, MAX_TEXTS, (s, color, px, weight, halo), lambda: self._render(s, color, px, weight, halo))
        cy = round(y * self.k)
        cx = round(x * self.k)
        if alpha < 255:
            pic = pic.copy()
            pic.set_alpha(alpha)
        rect = pic.get_rect(centery=cy)
        if anchor == "l":
            rect.left = cx
        elif anchor == "m":
            rect.centerx = cx
        else:
            rect.right = cx
        self.surf.blit(pic, rect)
        return rect

    def _render(self, s, color, px, weight, halo) -> pygame.Surface:
        font = _font(weight, px)
        face = font.render(s, True, color)
        if not halo:
            return face
        r = max(1, round(px * 0.16))
        out = pygame.Surface((face.get_width() + 2 * r, face.get_height() + 2 * r), pygame.SRCALPHA)
        dark = font.render(s, True, (16, 20, 26))
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r + 1:
                    out.blit(dark, (r + dx, r + dy))
        out.blit(face, (r, r))
        return out
