"""The loading screen and the main menu (loading -> menu -> lineup -> match).

The logo is drawn by `draw_top` at the window's own resolution, so it stays sharp; everything else goes on the usual
640x360 overlay. Replacing `assets/logo.png` (any size, transparent background) changes the logo on the menu.
"""
from __future__ import annotations

import math
import os
import random

import pygame

from tactical_game.domain import Side, UnitType

from . import constants as K
from .assets import ASSET_DIR
from .camera import Camera
from .canvas import Canvas
from .lineup_scene import LineupScene

LOAD_SECONDS = 2.4
HIT = 0.55                      # seconds after the menu opens when the logo lands
SHAKE = 0.40
LOGO_BOX = (440, 156)           # the logo is fitted inside this (logical px)
LOGO_CENTRE = (320, 86)
RECT_PLAY = pygame.Rect(220, 262, 200, 30)
RECT_OPTIONS = pygame.Rect(220, 302, 96, 30)       # OPTIONS and QUIT share the second row, so the stack stays two rows tall
RECT_QUIT = pygame.Rect(324, 302, 96, 30)


def _ease_out(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return 1.0 - (1.0 - p) ** 3


class Logo:
    """The logo picture, fitted into a box and scaled to whatever size a frame needs."""

    def __init__(self, path: str = os.path.join(ASSET_DIR, "logo.png")):
        self.image = None
        if os.path.isfile(path):
            pic = pygame.image.load(path).convert_alpha()
            self.image = pic.subsurface(pic.get_bounding_rect()).copy()
        self._cache = {}

    def size(self, box=LOGO_BOX):
        if self.image is None:
            return 0, 0
        w, h = self.image.get_size()
        k = min(box[0] / w, box[1] / h)
        return w * k, h * k

    def scaled(self, w: int, h: int) -> pygame.Surface:
        key = (max(1, w), max(1, h))
        if key not in self._cache:
            if len(self._cache) > 40:
                self._cache.clear()
            self._cache[key] = pygame.transform.smoothscale(self.image, key)
        return self._cache[key]


def _puff(radius: int = 40) -> pygame.Surface:
    """A soft round dust sprite."""
    s = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    s.fill((206, 178, 140, 0))              # same colour when clear, so scaling leaves no dark fringe
    for r in range(radius, 0, -2):
        pygame.draw.circle(s, (206, 178, 140, int(40 + 180 * (1 - r / radius))), (radius, radius), r)
    return s


class _Scene:
    """What both screens share: the input hooks the app calls, and the clock that starts on the first frame."""

    def __init__(self, app, logo: Logo = None):
        self.app = app
        self.logo = logo or Logo()
        self.t0 = None
        self.age = 0.0

    def _tick(self, now: float):
        if self.t0 is None:
            self.t0 = now
        self.age = now - self.t0

    def handle_right_click(self):
        pass


class LoadingScene(_Scene):
    """A short intro: a tank drives along the loading bar (no logo, so the menu drop is its first appearance)."""

    def __init__(self, app, logo: Logo = None):
        super().__init__(app, logo)
        self._tank_px = {}                                  # the tank picture at each size it is asked for

    @staticmethod
    def _side_view(utype: UnitType, size: int) -> pygame.Surface:
        from .cpu_render.scene3d import Batch, unit_parts
        S = size * 3
        cam = Camera(math.radians(14.0), math.radians(16.0), 1.0, dist=9.0, focal=S * 7.0, centre=(S / 2, S * 0.55),
                     target_z=0.40)
        surf = pygame.Surface((S, S), pygame.SRCALPHA)
        batch = Batch()
        batch.extend(unit_parts(utype, Side.HUMAN, 0.0, 0.0, 0.0, now=0.3, track=False))
        batch.draw(surf, cam, 1.0)
        return pygame.transform.smoothscale(surf, (size, size))

    def done(self):
        self.app.change_scene(MenuScene(self.app, self.logo))

    def handle_click(self, lx: float, ly: float):
        self.done()

    def handle_key(self, e) -> bool:
        if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            self.done()
            return True
        return False

    def draw(self, dst: pygame.Surface, now: float):
        self._tick(now)
        if self.age >= LOAD_SECONDS + 0.15:
            self.done()

    def draw_ui(self, out: pygame.Surface, k: float, now: float):
        c = Canvas(out, k)
        p = max(0.0, min(1.0, self.age / LOAD_SECONDS))
        fill = p * p * (3 - 2 * p)
        bar = pygame.Rect(140, 196, 360, 10)
        c.rrect(tuple(bar), (0, 0, 0, 110), 5)
        c.rrect((bar.x, bar.y, max(10, bar.w * fill), bar.h), K.GLASS_ACCENT, 5)
        c.rrect(tuple(bar), (255, 255, 255, 60), 5, 0.8)
        x = bar.x + bar.w * fill
        for i in range(4):                                              # dust kicked up behind the tracks
            f = (self.age * 2.4 + i * 0.25) % 1.0
            c.circle((x - 30 - 24 * f, bar.y - 4 - 7 * f), 2 + 3 * f, (150, 128, 100, int(150 * (1 - f))))
        bounce = 0.8 if int(self.age * 12) % 2 and p < 1.0 else 0
        c.image(self._tank_for(c), x - 38, bar.y - 57 - bounce)
        c.text("LOADING" + "." * (1 + int(self.age * 3) % 3), 320, 220, (255, 255, 255), 9, 600, "m", True)

    def _tank_for(self, c: Canvas) -> pygame.Surface:
        size = c.size(76)
        if self._tank_px.get(size) is None:
            side_view = getattr(self.app.renderer, "side_view", self._side_view)
            self._tank_px[size] = side_view(UnitType.TANK, size)
        return self._tank_px[size]


class MenuScene(_Scene):
    """The floating island circling behind the logo, which drops in and lands with dust, pebbles and a shake."""

    uses_world = True

    def __init__(self, app, logo: Logo = None):
        super().__init__(app, logo)
        self.grow = [0.0, 0.0, 0.0]                      # how far each button is in its hover animation
        self._last = None
        self._dim = None
        self._shadow = (None, None)
        self._puff = _puff()
        rng = random.Random(11)
        self.puffs = [(rng.uniform(-0.55, 0.55), rng.uniform(-26, 6), rng.uniform(0.6, 1.3), rng.uniform(0.0, 0.08))
                      for _ in range(26)]
        self.pebbles = [(rng.uniform(-0.5, 0.5), rng.uniform(-110, 110), rng.uniform(-210, -60), rng.uniform(2.0, 5.0),
                         rng.choice([(176, 164, 146), (138, 126, 110), (204, 190, 166)])) for _ in range(22)]

    # ---------------------------------------------------------------- input
    @staticmethod
    def buttons():
        return (("PLAY", RECT_PLAY), ("OPTIONS", RECT_OPTIONS), ("QUIT", RECT_QUIT))

    def play(self):
        self.app.change_scene(LineupScene(self.app))

    def options(self):
        from .options_scene import OptionsScene
        self.app.change_scene(OptionsScene(self.app, self))

    def handle_click(self, lx: float, ly: float):
        if self.age < HIT:                          # a click during the drop skips to the finished menu
            self.t0 -= 2.0
            return
        if RECT_PLAY.collidepoint((int(lx), int(ly))):
            self.play()
        elif RECT_OPTIONS.collidepoint((int(lx), int(ly))):
            self.options()
        elif RECT_QUIT.collidepoint((int(lx), int(ly))):
            self.app.running = False

    def handle_key(self, e) -> bool:
        if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            self.play()
            return True
        if e.key == pygame.K_o:
            self.options()
            return True
        return False

    # ---------------------------------------------------------------- drawing
    def draw(self, dst: pygame.Surface, now: float):
        self._tick(now)
        app, hud = self.app, self.app.hud
        app.renderer.draw_backdrop(now, zoom=0.58, centre=(320.0, 196.0))      # the island sits under the logo
        dt = 0.0 if self._last is None else max(0.0, min(0.1, now - self._last))
        self._last = now
        mouse = (int(app.mouse_logical[0]), int(app.mouse_logical[1])) if app.mouse_logical else None
        for i, (label, rect) in enumerate(self.buttons()):
            p = _ease_out((self.age - HIT - 0.15 - 0.12 * i) / 0.45)
            if p <= 0.0:
                continue
            hover = mouse is not None and rect.collidepoint(mouse)
            self.grow[i] += ((1.0 if hover else 0.0) - self.grow[i]) * min(1.0, dt * 14.0)

    def draw_ui(self, out: pygame.Surface, k: float, now: float):
        c = Canvas(out, k)
        for i, (label, rect) in enumerate(self.buttons()):
            p = _ease_out((self.age - HIT - 0.15 - 0.12 * i) / 0.45)
            if p <= 0.0:
                continue
            g = self.grow[i]
            r = rect.inflate((18 if label == "PLAY" else 10) * g, 4 * g).move(0, (1 - p) * 130)
            play = label == "PLAY"
            hover = g > 0.5
            fill = ((52, 130, 84, 235) if hover else (42, 104, 68, 220)) if play else ((30, 48, 50, 200) if hover else (22, 34, 36, 178))
            edge = ((170, 245, 190, 170) if hover else (120, 200, 140, 120)) if play else ((255, 255, 255, 100) if hover else K.GLASS_EDGE)
            c.glass(tuple(r), fill, edge, r.h / 2)
            c.text(label, r.centerx, r.centery, (255, 255, 255), 13, 700, "m")
        if self.age > HIT + 0.6:
            c.text("ENTER play    O options    F11 fullscreen", 320, 347, (255, 255, 255), 7.8, 500, "m", True)

    def draw_top(self, out: pygame.Surface, k: float, now: float):
        """The logo and its dust, drawn on the finished world picture at `k` window pixels per logical pixel."""
        if self._dim is None or self._dim.get_size() != out.get_size():
            self._dim = pygame.Surface(out.get_size(), pygame.SRCALPHA)
            self._dim.fill((8, 14, 30, 60))
        out.blit(self._dim, (0, 0))                      # quietens the island only: the logo stays at full colour
        if self.logo.image is None:
            return
        age = self.age
        since = age - HIT
        if 0.0 <= since < SHAKE:
            a = 7.0 * (1.0 - since / SHAKE) * k
            out.scroll(int(a * math.sin(since * 90)), int(a * math.cos(since * 71)))
        w, h = self.logo.size()
        cx, cy = LOGO_CENTRE
        sx = sy = 1.0
        alpha = 255
        if since < 0.0:                                                 # falling towards the camera
            p = max(0.0, age / HIT)
            cy -= 210 * (1 - p * p)
            sx = sy = 1.0 + 0.55 * (1 - p * p)
            alpha = int(255 * min(1.0, p * 3))
        else:
            if since < 0.28:                                            # squash, then spring back
                q = math.sin(math.pi * since / 0.28) * (1 - since / 0.28)
                sx, sy = 1.0 + 0.10 * q, 1.0 - 0.16 * q
            cy += 2.5 * math.sin(since * 1.7)
        floor = LOGO_CENTRE[1] + h / 2
        if since >= 0.0:
            self._dust(out, k, since, w, floor)
        pic = self.logo.scaled(round(w * sx * k), round(h * sy * k))
        if alpha < 255:
            pic = pic.copy()
            pic.set_alpha(alpha)
        where = pic.get_rect(center=(cx * k, cy * k))
        if self._shadow[0] is not pic:                   # the same picture while the logo rests: made once
            shadow = pic.copy()
            shadow.fill((0, 0, 0, 110), special_flags=pygame.BLEND_RGBA_MULT)
            self._shadow = (pic, shadow)
        out.blit(self._shadow[1], where.move(int(3 * k), int(5 * k)))
        out.blit(pic, where)
        if since > 0.9:
            self._shine(out, pic, where, (since - 0.9) % 4.0)
        if since >= 0.0:
            self._rubble(out, k, since, w, floor)

    def _dust(self, out, k, since, w, floor):
        for fx, dy, size, delay in self.puffs:
            p = (since - delay) / 1.3
            if not 0.0 <= p < 1.0:
                continue
            r = int((14 + 34 * _ease_out(p)) * size * k)
            s = pygame.transform.smoothscale(self._puff, (r * 2, int(r * 1.5)))
            s.set_alpha(int(235 * (1 - p)))
            x = (LOGO_CENTRE[0] + fx * w * (1 + 0.55 * _ease_out(p))) * k
            out.blit(s, s.get_rect(center=(x, (floor + dy * _ease_out(p)) * k)))

    def _rubble(self, out, k, since, w, floor):
        if since >= 1.2:
            return
        for fx, vx, vy, r, colour in self.pebbles:
            x = LOGO_CENTRE[0] + fx * w + vx * since
            y = floor + vy * since + 260 * since * since
            pts = [(int((x + r * math.cos(a + since * 7)) * k), int((y + r * 0.8 * math.sin(a + since * 7)) * k))
                   for a in (0.0, 1.3, 2.6, 3.9, 5.1)]
            pygame.draw.polygon(out, colour, pts)

    @staticmethod
    def _shine(out, pic, where, t):
        """Every few seconds a soft highlight sweeps across the logo (clipped to its shape)."""
        if t >= 0.7:
            return
        W, H = pic.get_size()
        lean, half = H * 0.5, W * 0.05
        x = -half - lean + (W + 2 * (half + lean)) * (t / 0.7)
        band = pygame.Surface((W, H), pygame.SRCALPHA)
        pygame.draw.polygon(band, (255, 250, 235, 85), [(x - half + lean, 0), (x + half + lean, 0), (x + half, H), (x - half, H)])
        mask = pic.copy()
        mask.fill((255, 255, 255, 0), special_flags=pygame.BLEND_RGBA_MAX)
        band.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        out.blit(band, where)
