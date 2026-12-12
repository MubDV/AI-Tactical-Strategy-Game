"""The gear's menu: resume, restart, or leave for the main menu. The match (and the AI) waits while it is open."""
from __future__ import annotations

from typing import Optional

import pygame

from . import constants as K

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


def draw(dst: pygame.Surface, hud, mouse):
    dim = pygame.Surface(dst.get_size(), pygame.SRCALPHA)
    dim.fill((4, 8, 18, 150))
    dst.blit(dim, (0, 0))
    hud.panel(dst, tuple(PANEL), "PAUSED")
    for _, label, rect in button_rects():
        hover = mouse is not None and rect.collidepoint(mouse)
        pygame.draw.rect(dst, (36, 52, 96) if hover else (26, 38, 72), rect, border_radius=4)
        pygame.draw.rect(dst, K.ACCENT if hover else K.PANEL_EDGE, rect, 1, border_radius=4)
        hud.text(dst, label, rect.centerx, rect.y + 11, (255, 255, 255) if hover else K.TEXT, anchor="midtop")
