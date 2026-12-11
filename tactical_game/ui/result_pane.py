"""Q10: the end-of-match panel. Drawn over the board when the rules say the match is over."""
from __future__ import annotations

from typing import List, Optional

import pygame

from tactical_game.domain import GameResult, Side
from tactical_game.state import GameState

from . import constants as K
from . import font
from .controller import result_text
from .gfx import new_surface
from .hud import Button, Hud

PANEL = pygame.Rect(170, 78, 300, 172)
HEAD_COLOR = {Side.HUMAN: (140, 235, 160), Side.AI: (255, 150, 136), None: (255, 214, 84)}


class ResultPane:
    def __init__(self):
        self._shade = None

    def buttons(self) -> List[Button]:
        y = PANEL.bottom - 38
        w, gap = 120, 14
        x0 = PANEL.centerx - (2 * w + gap) // 2
        return [Button("again", "PLAY AGAIN", pygame.Rect(x0, y, w, 26), True, "R"),
                Button("lineup", "NEW LINEUP", pygame.Rect(x0 + w + gap, y, w, 26), True, "L")]

    def hit(self, pt) -> Optional[str]:
        for b in self.buttons():
            if b.rect.collidepoint(pt):
                return b.key
        return None

    def draw(self, dst, hud: Hud, result: GameResult, state: GameState, mouse, pressed: bool, now: float):
        if self._shade is None:
            self._shade = new_surface(K.LOGICAL_W, K.LOGICAL_H)
            self._shade.fill((4, 6, 14, 150))
        dst.blit(self._shade, (0, 0))
        accent = K.HUMAN["main"] if result.winner == Side.HUMAN else K.AI["main"] if result.winner == Side.AI else K.ACCENT
        hud.panel(dst, tuple(PANEL), "MATCH OVER", accent)
        head, reason = result_text(result)
        cx = PANEL.centerx
        hud.text(dst, head, cx, PANEL.y + 26, HEAD_COLOR[result.winner], scale=3, anchor="midtop")
        for i, line in enumerate(font.wrap(reason, PANEL.w - 40)):
            hud.text(dst, line, cx, PANEL.y + 62 + i * 10, K.TEXT, anchor="midtop")
        pts = state.points
        hud.text(dst, f"FINAL SCORE   YOU {pts[0]}   AI {pts[1]}", cx, PANEL.y + 92, K.TEXT, anchor="midtop")
        hud.text(dst, f"ACTIONS PLAYED  {state.ply}", cx, PANEL.y + 106, K.TEXT_DIM, anchor="midtop")
        hud.draw_buttons(dst, self.buttons(), mouse, pressed)
