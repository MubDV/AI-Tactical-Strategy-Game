"""Q10: the end-of-match panel. Drawn over the board when the rules say the match is over."""
from __future__ import annotations

from typing import List, Optional

import pygame

from tactical_game.domain import GameResult, Side
from tactical_game.state import GameState

from . import constants as K
from .canvas import Canvas
from .controller import result_text
from .hud import Button, Hud

PANEL = pygame.Rect(170, 78, 300, 172)
HEAD_COLOR = {Side.HUMAN: (140, 235, 160), Side.AI: (255, 150, 136), None: (255, 214, 110)}


class ResultPane:
    def __init__(self):
        pass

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
        c = Canvas.of(dst)
        c.dim((4, 6, 14, 150))
        accent = K.HUMAN["main"] if result.winner == Side.HUMAN else K.AI["main"] if result.winner == Side.AI else K.GLASS_ACCENT
        hud.panel(c, tuple(PANEL), "MATCH OVER", accent, radius=14)
        head, reason = result_text(result)
        cx = PANEL.centerx
        c.text(head, cx, PANEL.y + 34, HEAD_COLOR[result.winner], 22, 700, "m", True)
        for i, line in enumerate(c.wrap(reason, PANEL.w - 40, 8)):
            c.text(line, cx, PANEL.y + 62 + i * 10, K.GLASS_TEXT, 8, 500, "m")
        pts = state.points
        c.text(f"FINAL SCORE   YOU {pts[0]}   AI {pts[1]}", cx, PANEL.y + 96, K.GLASS_TEXT, 8.5, 600, "m")
        c.text(f"ACTIONS PLAYED  {state.ply}", cx, PANEL.y + 110, K.GLASS_DIM, 7.5, 500, "m")
        hud.draw_buttons(c, self.buttons(), mouse, pressed)
