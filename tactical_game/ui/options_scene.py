"""The options screen (main menu -> OPTIONS): the graphics quality, low / medium / high (the same setting as the G key).

Quality only exists on the graphics-card renderer. On the CPU renderer the buttons are greyed out and say why.
"""
from __future__ import annotations

import pygame

from . import constants as K
from .canvas import Canvas

QUALITIES = ("low", "medium", "high")
INFO = {
    "low": "Light grass, plain shadows and no edge smoothing. The fastest: pick this on an older laptop.",
    "medium": "Fuller grass, softer shadows and smoothed edges.",
    "high": "Dense grass and flowers, the softest shadows and smoothed edges. The default.",
}
NO_GPU = "Not available: the game is drawing with the CPU renderer. Quality needs a graphics card (OpenGL 3.3 and moderngl)."

PANEL = pygame.Rect(160, 106, 320, 118)
SEG_W, SEG_GAP = 92, 8
SEG_RECTS = [pygame.Rect(PANEL.x + 14 + i * (SEG_W + SEG_GAP), PANEL.y + 24, SEG_W, 22) for i in range(len(QUALITIES))]
PANEL_FILL = (14, 24, 28, 214)                                  # darker than the usual glass: the island is busy behind it
RECT_BACK = pygame.Rect(260, 238, 120, 24)


class OptionsScene:
    uses_world = True                                               # the island backdrop, like the lineup screen

    def __init__(self, app, back):
        self.app = app
        self.back_scene = back                                      # the menu we came from, so its logo does not drop again

    # ---------------------------------------------------------------- state
    @property
    def available(self) -> bool:
        return getattr(self.app.renderer, "gpu", False) and hasattr(self.app.renderer, "set_quality")

    @property
    def quality(self):
        return self.app.renderer.quality if self.available else None

    def set_quality(self, name: str):
        if self.available and name in QUALITIES:
            self.app.renderer.set_quality(name)
            print(f"Graphics quality: {name.upper()}", flush=True)

    def step(self, d: int):
        if self.available:
            self.set_quality(QUALITIES[max(0, min(len(QUALITIES) - 1, QUALITIES.index(self.quality) + d))])

    def back(self):
        self.app.change_scene(self.back_scene)

    # ---------------------------------------------------------------- input
    def handle_click(self, lx: float, ly: float):
        pt = (int(lx), int(ly))
        for rect, name in zip(SEG_RECTS, QUALITIES):
            if rect.collidepoint(pt):
                self.set_quality(name)
                return
        if RECT_BACK.collidepoint(pt):
            self.back()

    def handle_right_click(self):
        self.back()

    def handle_key(self, e) -> bool:
        if e.key == pygame.K_LEFT:
            self.step(-1)
            return True
        if e.key == pygame.K_RIGHT:
            self.step(1)
            return True
        if e.key == pygame.K_ESCAPE and self.app.fullscreen:
            return False                                            # Esc leaves fullscreen first, as everywhere else
        if e.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_BACKSPACE):
            self.back()
            return True
        return False

    # ---------------------------------------------------------------- drawing
    def draw(self, dst: pygame.Surface, now: float):
        self.app.renderer.draw_backdrop(now)
        dim = pygame.Surface((K.LOGICAL_W, K.LOGICAL_H), pygame.SRCALPHA)
        dim.fill((8, 14, 30, 120))
        dst.blit(dim, (0, 0))

    def draw_ui(self, out: pygame.Surface, k: float, now: float):
        app, hud = self.app, self.app.hud
        c = Canvas(out, k)
        mouse = (int(app.mouse_logical[0]), int(app.mouse_logical[1])) if app.mouse_logical else None
        c.text("OPTIONS", K.LOGICAL_W / 2, 80, (255, 255, 255), 15, 700, "m", True)
        c.text("GROUND ZERO", 12, 11, K.GLASS_ACCENT, 8, 700, "l", True)
        hud.panel(c, tuple(PANEL), "GRAPHICS QUALITY", fill=PANEL_FILL)
        on_gpu = self.available
        for rect, name in zip(SEG_RECTS, QUALITIES):
            on = on_gpu and self.quality == name
            hover = on_gpu and mouse is not None and rect.collidepoint(mouse)
            fill = (60, 90, 70, 200) if on else (30, 48, 50, 190) if hover else (22, 34, 36, 150) if on_gpu else (22, 30, 32, 110)
            edge = K.HL_SELECT if on else (255, 255, 255, 80) if hover else K.GLASS_EDGE
            c.glass(tuple(rect), fill, edge, rect.h / 2, False)
            label = (255, 255, 255) if on else K.GLASS_TEXT if on_gpu else (120, 134, 124)
            c.text(name.upper(), rect.centerx, rect.centery, label, 8.5, 600, "m")
        info = INFO[self.quality] if on_gpu else NO_GPU
        for i, line in enumerate(c.wrap(info, PANEL.w - 28, 7.8)[:4]):
            c.text(line, PANEL.x + 14, PANEL.y + 60 + i * 10.5, K.GLASS_DIM, 7.8)
        if on_gpu:
            tris = self.app.renderer.triangles / 1e6
            c.text("TRIANGLES IN THE SCENE", PANEL.x + 14, PANEL.bottom - 12, K.GLASS_DIM, 7.2, 600)
            c.text(f"{tris:.2f} M", PANEL.right - 14, PANEL.bottom - 12, K.GLASS_TEXT, 8, 600, "r")
        back_hover = mouse is not None and RECT_BACK.collidepoint(mouse)
        hud.pill_button(c, tuple(RECT_BACK), "BACK", back_hover, hotkey="ESC")
        c.text("LEFT / RIGHT change quality    G also changes it during a match    ENTER or ESC back    F11 fullscreen",
               K.LOGICAL_W / 2, 351, (232, 240, 255), 6.8, 500, "m", True)
