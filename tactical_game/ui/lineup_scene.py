"""Q4: the lineup screen. Pick 3 of the 5 unit types, optionally set a seed and a difficulty, then start.

The lineup order is the order of the clicks: the first unit picked goes to the first spawn slot, and so on
(that is how `state.initial_state` places them). The AI team comes from `state.ai_lineup(seed)`.
"""
from __future__ import annotations

import random
from typing import List, Optional

import pygame

from tactical_game.domain import Side, UnitType
from tactical_game.state import MAX_UNITS, ai_lineup as pick_ai_lineup

from . import constants as K
from .canvas import Canvas
from .gamedata import ATTACK_TEXT, MAX_HP, MOVE, NAMES, ROSTER

DIM = K.GLASS_DIM
TXT = K.GLASS_TEXT
DIFFICULTIES = ("easy", "normal", "hard")
SEED_DIGITS = 9

CARD_W, CARD_H, CARD_GAP = 112, 148, 8
CARDS_X = (K.LOGICAL_W - (len(ROSTER) * CARD_W + (len(ROSTER) - 1) * CARD_GAP)) // 2
CARDS_Y = 56
RECT_AI = pygame.Rect(24, 216, 188, 84)
RECT_SEED = pygame.Rect(220, 216, 200, 84)
RECT_DIFF = pygame.Rect(428, 216, 188, 84)
RECT_SEED_FIELD = pygame.Rect(RECT_SEED.x + 8, RECT_SEED.y + 22, 120, 16)
RECT_SEED_RANDOM = pygame.Rect(RECT_SEED.x + 134, RECT_SEED.y + 22, 58, 16)
RECT_START = pygame.Rect(220, 308, 200, 24)


class LineupScene:
    uses_world = True                                               # the meadow backdrop (see BoardRenderer.draw_backdrop)

    def __init__(self, app, picks: Optional[List[UnitType]] = None, seed_text: str = "", difficulty: str = "hard"):
        self.app = app
        self.picks: List[UnitType] = list(picks or [])
        self.seed_text = seed_text
        self.seed_focus = False
        self.difficulty = difficulty
        self.message = ""
        self.message_t0 = 0.0
        self.rng = random.Random()
        self.card_rects = [pygame.Rect(CARDS_X + i * (CARD_W + CARD_GAP), CARDS_Y, CARD_W, CARD_H) for i in range(len(ROSTER))]
        self.diff_rects = [pygame.Rect(RECT_DIFF.x + 8 + i * 58, RECT_DIFF.y + 22, 54, 18) for i in range(len(DIFFICULTIES))]

    # ---------------------------------------------------------------- state
    @property
    def seed(self) -> Optional[int]:
        return int(self.seed_text) if self.seed_text else None

    @property
    def ready(self) -> bool:
        return len(self.picks) == MAX_UNITS

    def ai_team(self) -> tuple:
        return pick_ai_lineup(self.seed)

    def toggle(self, unit_type: UnitType):
        if unit_type in self.picks:
            self.picks.remove(unit_type)
        elif len(self.picks) < MAX_UNITS:
            self.picks.append(unit_type)
        else:
            self.say(f"Only {MAX_UNITS} units per match. Click a picked card to remove it.")

    def say(self, text: str):
        self.message, self.message_t0 = text, self.app.now()

    def start(self):
        if not self.ready:
            self.say(f"Pick {MAX_UNITS} units first.")
            return
        seed = self.seed if self.seed is not None else 0
        self.app.start_match(tuple(self.picks), self.ai_team(), seed, self.difficulty)

    # ---------------------------------------------------------------- input
    def handle_click(self, lx: float, ly: float):
        pt = (int(lx), int(ly))
        self.seed_focus = RECT_SEED_FIELD.collidepoint(pt)
        for rect, unit_type in zip(self.card_rects, ROSTER):
            if rect.collidepoint(pt):
                self.toggle(unit_type)
                return
        if RECT_SEED_RANDOM.collidepoint(pt):
            self.seed_text = str(self.rng.randint(1, 10 ** SEED_DIGITS - 1))
            return
        for rect, name in zip(self.diff_rects, DIFFICULTIES):
            if rect.collidepoint(pt):
                self.difficulty = name
                return
        if RECT_START.collidepoint(pt):
            self.start()

    def handle_right_click(self):
        if self.picks:
            self.picks.pop()

    def handle_key(self, e) -> bool:
        if self.seed_focus:
            if e.key == pygame.K_BACKSPACE:
                self.seed_text = self.seed_text[:-1]
                return True
            if e.key == pygame.K_ESCAPE:
                self.seed_focus = False
                return True
            ch = getattr(e, "unicode", "")
            if ch.isdigit() and len(self.seed_text) < SEED_DIGITS:
                self.seed_text += ch
                return True
            if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.seed_focus = False
                return True
            return False
        if pygame.K_1 <= e.key <= pygame.K_5:
            self.toggle(ROSTER[e.key - pygame.K_1])
            return True
        if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.start()
            return True
        if e.key == pygame.K_BACKSPACE and self.picks:
            self.picks.pop()
            return True
        return False

    # ---------------------------------------------------------------- drawing
    def draw(self, dst: pygame.Surface, now: float):
        self.app.renderer.draw_backdrop(now)                    # the meadow behind the menu, slowly circling
        dim = pygame.Surface((K.LOGICAL_W, K.LOGICAL_H), pygame.SRCALPHA)
        dim.fill((8, 14, 30, 120))
        dst.blit(dim, (0, 0))

    def draw_ui(self, out: pygame.Surface, k: float, now: float):
        app, hud = self.app, self.app.hud
        c = Canvas(out, k)
        mouse = (int(app.mouse_logical[0]), int(app.mouse_logical[1])) if app.mouse_logical else None
        c.text("CHOOSE YOUR TEAM", K.LOGICAL_W / 2, 21, (255, 255, 255), 15, 700, "m", True)
        c.text("GROUND ZERO", 12, 11, K.GLASS_ACCENT, 8, 700, "l", True)
        c.text(f"PICK {MAX_UNITS} OF {len(ROSTER)}: THE FIRST YOU CLICK TAKES THE FIRST SPAWN SLOT", K.LOGICAL_W / 2, 42, (232, 240, 255), 7.4, 500, "m", True)
        for rect, unit_type in zip(self.card_rects, ROSTER):
            self._card(c, rect, unit_type, mouse, now)
        self._ai_panel(c)
        self._seed_panel(c, now)
        self._difficulty_panel(c, mouse)
        self._start_button(c, mouse)
        age = now - self.message_t0
        if self.message and age < 3.0:
            c.text(self.message, K.LOGICAL_W / 2, 338, K.GLASS_ACCENT, 8.5, 600, "m", True)
        c.text("1-5 pick units    RIGHT-CLICK or BACKSPACE undo    ENTER start    I pixel scaling    F11 fullscreen",
               K.LOGICAL_W / 2, 351, (232, 240, 255), 6.8, 500, "m", True)

    def _card(self, c: Canvas, rect: pygame.Rect, unit_type: UnitType, mouse, now: float):
        hud = self.app.hud
        picked = unit_type in self.picks
        hover = mouse is not None and rect.collidepoint(mouse)
        full = not picked and len(self.picks) >= MAX_UNITS
        fill = (30, 46, 48, 178) if (picked or hover) and not full else K.GLASS
        c.glass(tuple(rect), fill, (255, 255, 255, 80) if hover and not full else K.GLASS_EDGE, K.GLASS_RADIUS)
        if picked:
            c.rrect((rect.x + .7, rect.y + .7, rect.w - 1.4, rect.h - 1.4), K.HL_SELECT, K.GLASS_RADIUS, 1.8)
        hud.well(c, rect.x + 6, rect.y + 6, 44)
        pic = self.app.art.icon(unit_type, Side.HUMAN, c.size(44))
        if full:
            pic = pic.copy()
            pic.set_alpha(110)
        c.image(pic, rect.x + 6, rect.y + 6 + (0.7 if picked and int(now * 3) % 2 else 0))
        c.text(str(ROSTER.index(unit_type) + 1), rect.right - 8, rect.y + 10, DIM, 7.5, 500, "r")
        c.text(NAMES[unit_type].upper(), rect.x + 56, rect.y + 14, (255, 255, 255) if picked else TXT, 9.5, 600)
        c.text(f"HP {MAX_HP[unit_type]}", rect.x + 56, rect.y + 27, DIM, 7.8)
        c.text(f"MOVE {MOVE[unit_type]}", rect.x + 56, rect.y + 38, DIM, 7.8)
        c.line((rect.x + 8, rect.y + 58), (rect.right - 8, rect.y + 58), (255, 255, 255, 34), 0.7)
        for i, line in enumerate(c.wrap(ATTACK_TEXT[unit_type], rect.w - 16, 7.8)[:7]):
            c.text(line, rect.x + 8, rect.y + 67 + i * 10, DIM, 7.8)
        if picked:
            n = self.picks.index(unit_type) + 1
            badge = (rect.x + 14, rect.bottom - 13)
            c.circle(badge, 8, (24, 52, 108))
            c.circle(badge, 8, K.HL_SELECT, 1)
            c.text(str(n), badge[0], badge[1], (255, 255, 255), 8.5, 600, "m")
            c.text(f"SLOT {n}", rect.x + 28, rect.bottom - 13, K.HL_SELECT, 8, 600)

    def _ai_panel(self, c: Canvas):
        hud = self.app.hud
        hud.panel(c, tuple(RECT_AI), "AI TEAM", K.AI["main"])
        team = self.ai_team()
        for i, unit_type in enumerate(team):
            x = RECT_AI.x + 8 + i * 58
            hud.well(c, x, RECT_AI.y + 20, 36)
            hud.icon(c, unit_type, Side.AI, x, RECT_AI.y + 20, 36)
            c.text(NAMES[unit_type][:3].upper(), x + 18, RECT_AI.y + 63, TXT, 7.5, 600, "m")
        note = "Default team (no seed)." if self.seed is None else "Random team from the seed."
        c.text(note, RECT_AI.x + 8, RECT_AI.y + 74, DIM, 7.5)

    def _seed_panel(self, c: Canvas, now: float):
        hud = self.app.hud
        hud.panel(c, tuple(RECT_SEED), "SEED")
        field = RECT_SEED_FIELD
        c.rrect(tuple(field), (0, 0, 0, 90), 5)
        c.rrect(tuple(field), K.GLASS_ACCENT if self.seed_focus else (255, 255, 255, 50), 5, 0.9)
        shown = self.seed_text or "none"
        c.text(shown, field.x + 6, field.centery, TXT if self.seed_text else (128, 142, 132), 8, 600)
        if self.seed_focus and int(now * 2) % 2 == 0:
            cx = field.x + 6 + (c.width(self.seed_text, 8, 600) if self.seed_text else 0)
            c.rrect((cx + 1.5, field.y + 3, 1, field.h - 6), K.GLASS_ACCENT, 0.5)
        btn = RECT_SEED_RANDOM
        mouse = self.app.mouse_logical
        hover = mouse is not None and btn.collidepoint((int(mouse[0]), int(mouse[1])))
        hud.pill_button(c, tuple(btn), "RANDOM", hover)
        for i, line in enumerate(c.wrap("The seed fixes the AI team and the airstrike luck, so a match can be replayed. Click the box and type digits.", RECT_SEED.w - 16, 7.4)[:4]):
            c.text(line, RECT_SEED.x + 8, RECT_SEED.y + 49 + i * 9, DIM, 7.4)

    def _difficulty_panel(self, c: Canvas, mouse):
        hud = self.app.hud
        hud.panel(c, tuple(RECT_DIFF), "DIFFICULTY")
        for rect, name in zip(self.diff_rects, DIFFICULTIES):
            on = self.difficulty == name
            hover = mouse is not None and rect.collidepoint(mouse)
            c.glass(tuple(rect), (60, 90, 70, 200) if on else (30, 48, 50, 190) if hover else (22, 34, 36, 150),
                    K.HL_SELECT if on else (255, 255, 255, 80) if hover else K.GLASS_EDGE, rect.h / 2, False)
            c.text(name.upper(), rect.centerx, rect.centery, (255, 255, 255) if on else TXT, 7.8, 600, "m")
        for i, line in enumerate(c.wrap("Search depth: easy 1, normal 2, hard 3 actions ahead.", RECT_DIFF.w - 16, 7.4)[:4]):
            c.text(line, RECT_DIFF.x + 8, RECT_DIFF.y + 51 + i * 9, DIM, 7.4)

    def _start_button(self, c: Canvas, mouse):
        rect = RECT_START
        hover = self.ready and mouse is not None and rect.collidepoint(mouse)
        fill = (52, 130, 84, 235) if hover else (42, 104, 68, 220) if self.ready else (22, 30, 32, 130)
        c.glass(tuple(rect), fill, (170, 245, 190, 150) if hover else (120, 200, 140, 110) if self.ready else K.GLASS_EDGE, rect.h / 2)
        label = "START MATCH" if self.ready else f"PICK {MAX_UNITS - len(self.picks)} MORE"
        c.text(label, rect.centerx, rect.centery, (255, 255, 255) if self.ready else (130, 144, 134), 9, 700, "m")
