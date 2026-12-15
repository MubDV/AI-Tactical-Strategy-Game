"""The gear's menu: resume, restart, or leave for the main menu. The match (and the AI) waits while it is open."""
from __future__ import annotations

from typing import Optional

import pygame

from .canvas import Canvas

GEAR_RECT = pygame.Rect(609, 3, 22, 22)                  # around the gear the top bar draws at (620, 14)
PANEL = pygame.Rect(220, 100, 200, 148)
ITEMS = (("resume", "RESUME"), ("restart", "RESTART"), ("menu", "EXIT TO MAIN MENU"))


def button_rects():
    return [(key, label, pygame.Rect(PANEL.x + 16, PANEL.y + 30 + i * 36, PANEL.w - 32, 28))
            for i, (key, label) in enumerate(ITEMS)]


def hit(pt) -> Optional[str]:
    for key, _, rect in button_rects():
        if rect.collidepoint(pt):
            return key
    return None


def draw(dst, hud, mouse):
    c = Canvas.of(dst)
    c.dim((4, 8, 18, 150))
    hud.panel(c, tuple(PANEL), "PAUSED", radius=14)
    for _, label, rect in button_rects():
        hover = mouse is not None and rect.collidepoint(mouse)
        hud.pill_button(c, tuple(rect), label, hover)
