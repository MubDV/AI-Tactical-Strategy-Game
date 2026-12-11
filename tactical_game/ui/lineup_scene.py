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
from . import font
from .gamedata import ATTACK_TEXT, MAX_HP, MOVE, NAMES, ROSTER

DIM = K.TEXT_DIM
TXT = K.TEXT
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
        app, hud = self.app, self.app.hud
        app.renderer.draw_backdrop(now)                         # the meadow behind the menu, slowly circling
        dim = pygame.Surface((K.LOGICAL_W, K.LOGICAL_H), pygame.SRCALPHA)
        dim.fill((8, 14, 30, 120))
        dst.blit(dim, (0, 0))
        mouse = (int(app.mouse_logical[0]), int(app.mouse_logical[1])) if app.mouse_logical else None
        hud.text(dst, "CHOOSE YOUR TEAM", K.LOGICAL_W // 2, 14, (255, 255, 255), 2, "midtop")
        hud.text(dst, "GROUND ZERO", 10, 6, K.ACCENT)
        hud.text(dst, f"PICK {MAX_UNITS} OF {len(ROSTER)}: THE FIRST YOU CLICK TAKES THE FIRST SPAWN SLOT", K.LOGICAL_W // 2, 38, DIM, anchor="midtop")
        for rect, unit_type in zip(self.card_rects, ROSTER):
            self._card(dst, rect, unit_type, mouse, now)
        self._ai_panel(dst)
        self._seed_panel(dst, now)
        self._difficulty_panel(dst, mouse)
        self._start_button(dst, mouse)
        age = now - self.message_t0
        if self.message and age < 3.0:
            hud.text(dst, self.message, K.LOGICAL_W // 2, 296 + 36, K.ACCENT, anchor="midtop")
        hud.text(dst, "1-5 pick units    RIGHT-CLICK or BACKSPACE undo    ENTER start    I pixel scaling    F11 fullscreen",
                 K.LOGICAL_W // 2, 347, (200, 214, 245), anchor="midtop")

    def _card(self, dst, rect: pygame.Rect, unit_type: UnitType, mouse, now: float):
        hud = self.app.hud
        picked = unit_type in self.picks
        hover = mouse is not None and rect.collidepoint(mouse)
        full = not picked and len(self.picks) >= MAX_UNITS
        P = K.HUMAN
        bg = (26, 38, 70) if picked else (22, 32, 58) if hover and not full else K.PANEL
        pygame.draw.rect(dst, (0, 0, 6), rect.move(1, 1), border_radius=4)
        pygame.draw.rect(dst, bg, rect, border_radius=4)
        edge = K.HL_SELECT if picked else (110, 140, 210) if hover and not full else K.PANEL_EDGE
        pygame.draw.rect(dst, edge, rect, 2 if picked else 1, border_radius=4)
        plate = pygame.Rect(rect.x + 6, rect.y + 6, 44, 44)
        pygame.draw.rect(dst, (12, 18, 36), plate, border_radius=3)
        pygame.draw.rect(dst, P["deep"], plate, 1, border_radius=3)
        icon = self.app.art.icon(unit_type, Side.HUMAN, 40)
        if full:
            icon = icon.copy()
            icon.set_alpha(110)
        dst.blit(icon, (plate.x + 2, plate.y + 2 + (1 if picked and int(now * 3) % 2 else 0)))
        hud.text(dst, str(ROSTER.index(unit_type) + 1), rect.right - 7, rect.y + 5, (92, 108, 150), anchor="topright")
        hud.text(dst, NAMES[unit_type].upper(), rect.x + 56, rect.y + 10, (255, 255, 255) if picked else TXT)
        hud.text(dst, f"HP {MAX_HP[unit_type]}", rect.x + 56, rect.y + 22, DIM)
        hud.text(dst, f"MOVE {MOVE[unit_type]}", rect.x + 56, rect.y + 33, DIM)
        pygame.draw.line(dst, K.PANEL_EDGE_DIM, (rect.x + 6, rect.y + 56), (rect.right - 7, rect.y + 56))
        for i, line in enumerate(font.wrap(ATTACK_TEXT[unit_type], rect.w - 14)[:7]):
            hud.text(dst, line, rect.x + 7, rect.y + 61 + i * 10, DIM)
        if picked:
            n = self.picks.index(unit_type) + 1
            badge = (rect.x + 10, rect.bottom - 12)
            pygame.draw.circle(dst, (24, 52, 108), badge, 8)
            pygame.draw.circle(dst, K.HL_SELECT, badge, 8, 1)
            hud.text(dst, str(n), badge[0], badge[1] - 3, (255, 255, 255), anchor="midtop")
            hud.text(dst, f"SLOT {n}", rect.x + 24, rect.bottom - 15, K.HL_SELECT)

    def _ai_panel(self, dst):
        hud = self.app.hud
        hud.panel(dst, tuple(RECT_AI), "AI TEAM", K.AI["main"])
        team = self.ai_team()
        for i, unit_type in enumerate(team):
            x = RECT_AI.x + 8 + i * 58
            plate = pygame.Rect(x, RECT_AI.y + 20, 36, 36)
            pygame.draw.rect(dst, (12, 18, 36), plate, border_radius=3)
            pygame.draw.rect(dst, K.AI["deep"], plate, 1, border_radius=3)
            dst.blit(self.app.art.icon(unit_type, Side.AI, 32), (plate.x + 2, plate.y + 2))
            hud.text(dst, NAMES[unit_type][:3].upper(), plate.centerx, RECT_AI.y + 60, TXT, anchor="midtop")
        note = "Default team (no seed)." if self.seed is None else "Random team from the seed."
        hud.text(dst, note, RECT_AI.x + 8, RECT_AI.y + 72, DIM)

    def _seed_panel(self, dst, now: float):
        hud = self.app.hud
        hud.panel(dst, tuple(RECT_SEED), "SEED")
        field = RECT_SEED_FIELD
        pygame.draw.rect(dst, (10, 14, 28), field, border_radius=3)
        pygame.draw.rect(dst, K.ACCENT if self.seed_focus else K.PANEL_EDGE, field, 1, border_radius=3)
        shown = self.seed_text or "none"
        hud.text(dst, shown, field.x + 5, field.y + 5, TXT if self.seed_text else (90, 100, 130))
        if self.seed_focus and int(now * 2) % 2 == 0:
            cx = field.x + 5 + (font.text_width(self.seed_text) if self.seed_text else 0)
            pygame.draw.rect(dst, K.ACCENT, (cx + 1, field.y + 3, 1, 9))
        btn = RECT_SEED_RANDOM
        mouse = self.app.mouse_logical
        hover = mouse is not None and btn.collidepoint((int(mouse[0]), int(mouse[1])))
        pygame.draw.rect(dst, (36, 52, 96) if hover else (26, 38, 72), btn, border_radius=3)
        pygame.draw.rect(dst, K.ACCENT if hover else K.PANEL_EDGE, btn, 1, border_radius=3)
        hud.text(dst, "RANDOM", btn.centerx, btn.y + 5, TXT, anchor="midtop")
        for i, line in enumerate(font.wrap("The seed fixes the AI team and the airstrike luck, so a match can be replayed. Click the box and type digits.", RECT_SEED.w - 16)[:4]):
            hud.text(dst, line, RECT_SEED.x + 8, RECT_SEED.y + 44 + i * 9, DIM)

    def _difficulty_panel(self, dst, mouse):
        hud = self.app.hud
        hud.panel(dst, tuple(RECT_DIFF), "DIFFICULTY")
        for rect, name in zip(self.diff_rects, DIFFICULTIES):
            on = self.difficulty == name
            hover = mouse is not None and rect.collidepoint(mouse)
            pygame.draw.rect(dst, (40, 60, 110) if on else (36, 52, 96) if hover else (26, 38, 72), rect, border_radius=3)
            pygame.draw.rect(dst, K.HL_SELECT if on else K.ACCENT if hover else K.PANEL_EDGE, rect, 2 if on else 1, border_radius=3)
            hud.text(dst, name.upper(), rect.centerx, rect.y + 6, (255, 255, 255) if on else TXT, anchor="midtop")
        for i, line in enumerate(font.wrap("Search depth: easy 1, normal 2, hard 3 actions ahead.", RECT_DIFF.w - 16)[:4]):
            hud.text(dst, line, RECT_DIFF.x + 8, RECT_DIFF.y + 46 + i * 9, DIM)

    def _start_button(self, dst, mouse):
        hud = self.app.hud
        rect = RECT_START
        hover = self.ready and mouse is not None and rect.collidepoint(mouse)
        base = (36, 96, 60) if hover else (28, 72, 48) if self.ready else (22, 28, 44)
        pygame.draw.rect(dst, (0, 0, 6), rect.move(1, 1), border_radius=4)
        pygame.draw.rect(dst, base, rect, border_radius=4)
        pygame.draw.rect(dst, (150, 240, 170) if hover else (96, 190, 120) if self.ready else K.PANEL_EDGE_DIM, rect, 1, border_radius=4)
        label = "START MATCH" if self.ready else f"PICK {MAX_UNITS - len(self.picks)} MORE"
        hud.text(dst, label, rect.centerx, rect.y + 9, (255, 255, 255) if self.ready else (90, 100, 130), anchor="midtop")
