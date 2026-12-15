"""The interface panels around the board (layout from Team Supporting Document 7.3), in the soft glass style.

Everything is drawn through a `Canvas` (canvas.py) in the logical 640x360 units, at the window's own resolution, with
the Fredoka font. The places and sizes of the panels, the buttons and the unit cards are the same as before, so the
clicks (`unit_button_rects`, `buttons`) did not move.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import pygame

from . import constants as K
from . import font
from .art import Art, team_palette
from .canvas import Canvas
from .gfx import mix, new_surface
from tactical_game.domain import Direction, Side, Terrain, UnitType, Unit
from tactical_game.state import GameState
from .gamedata import (ATTACK_TEXT, BASES, HOLD_ACTIONS, MAX_HP, MOVE, NAMES, PLY_LIMIT, WIN_POINTS, is_base, terrain_at)
from .view import View

DIM = K.GLASS_DIM
TXT = K.GLASS_TEXT
BRIGHT = (255, 255, 255)
WELL = K.GLASS_WELL
EMPTY = K.GLASS_EMPTY
R = K.GLASS_RADIUS
BLUE_L, RED_L = K.HUMAN["light"], K.AI["light"]
TERRAIN_COLOR = {Terrain.OPEN: (104, 168, 78), Terrain.COVER: (52, 112, 64), Terrain.WALL: (170, 154, 130)}


@dataclass
class Button:
    key: str
    label: str
    rect: pygame.Rect
    enabled: bool = True
    hotkey: str = ""


def hp_color(frac: float):
    return (96, 214, 110) if frac > 0.6 else (244, 200, 70) if frac > 0.3 else (240, 86, 78)


class Hud:
    def __init__(self, art: Art):
        self.art = art
        self.hud_hidden = False                                  # set by the match scene: the HUD is hidden for a clean picture

    # ---------------------------------------------------------------- building blocks
    def panel(self, dst, rect, title: Optional[str] = None, accent=None, radius: float = R, fill=None, shadow: bool = True):
        c = Canvas.of(dst)
        x, y, w, h = rect
        c.glass(rect, fill or K.GLASS, K.GLASS_EDGE, min(radius, h / 2), shadow)
        if title:
            if accent:
                c.rrect((x + 6, y + 7, 2.5, 8), accent, 1)
            c.text(title, x + (12 if accent else 7), y + 11, DIM, 7, 600)

    def text(self, dst, s, x, y, color=TXT, size=8, weight=500, anchor="l", halo=False):
        """`y` is the middle of the line; `anchor` 'l', 'm' or 'r'."""
        return Canvas.of(dst).text(s, x, y, color, size, weight, anchor, halo)

    def bar(self, dst, x, y, w, h, frac, color=None):
        c = Canvas.of(dst)
        frac = max(0.0, min(1.0, frac))
        c.rrect((x, y, w, h), EMPTY, h / 2)
        if frac > 0:
            c.rrect((x, y, max(h, w * frac), h), color or hp_color(frac), h / 2)

    def side_icon(self, dst, side: Side, cx: float, cy: float, r: float = 4):
        """The team mark: a ring in the team colour (blue yours, red the AI's), like the ring under each unit."""
        Canvas.of(dst).circle((cx, cy), r + .3, team_palette(side)["main"], 2.2)

    def well(self, dst, x, y, size=36):
        Canvas.of(dst).rrect((x, y, size, size), WELL, 6)

    def icon(self, dst, unit_type, side, x, y, size=36):
        c = Canvas.of(dst)
        c.image(self.art.icon(unit_type, side, c.size(size)), x, y)

    def pill_button(self, dst, rect, label, hover=False, enabled=True, hotkey="", down=False, fill=None):
        c = Canvas.of(dst)
        x, y, w, h = rect
        y += 0.8 if down else 0
        f = fill or ((30, 48, 50, 190) if hover else (22, 34, 36, 178)) if enabled else (22, 30, 32, 120)
        c.glass((x, y, w, h), f, (255, 255, 255, 90) if hover else K.GLASS_EDGE, h / 2)
        col = BRIGHT if hover else TXT if enabled else (120, 134, 124)
        c.text(label, x + w / 2 - (6 if hotkey else 0), y + h / 2, col, 8.5, 600, "m")
        if hotkey:
            c.rrect((x + w - 18, y + h / 2 - 6, 12, 12), WELL, 3)
            c.text(hotkey, x + w - 12, y + h / 2, DIM, 7.5, 600, "m")

    # ---------------------------------------------------------------- top bar
    def top_bar(self, dst, state: GameState, view: View, now: float):
        c = Canvas.of(dst)
        side = state.side_to_move
        P = team_palette(side)
        c.glass((6, 4, 108, 21), (*P["main"], 242), (255, 255, 255, 60), 10.5)
        c.circle((19, 14.5), 4, (255, 255, 255))
        c.circle((19, 14.5), 1.8, P["main"])
        if view.result is not None:
            label = "MATCH OVER"
        elif side == Side.HUMAN:
            label = "YOUR TURN"
        else:
            label = "AI THINKING" if view.ai_thinking else "AI TURN"
        c.text(label, 29, 14.5, BRIGHT, 9, 600)
        self.panel(c, (182, 3, 276, 24), radius=12)
        self._score_block(c, 194, Side.HUMAN, state)
        c.text("VS", 320, 14.5, DIM, 7.5, 600, "m")
        self._score_block(c, 346, Side.AI, state)
        self.panel(c, (532, 3, 102, 24), radius=12)
        c.text("ACTION", 545, 10, DIM, 6.5, 600)
        c.text(f"{state.ply} / {PLY_LIMIT}", 545, 19, TXT, 8.5, 600)
        self._gear(c, 620, 15, now)

    def _score_block(self, dst, x, side: Side, state: GameState):
        c = Canvas.of(dst)
        P = team_palette(side)
        i = 0 if side == Side.HUMAN else 1
        pts = state.points[i]
        self.side_icon(c, side, x, 10.5, 4)
        name = "YOU" if side == Side.HUMAN else "AI"
        c.text(name, x + 8, 10.5, BLUE_L if side == Side.HUMAN else RED_L, 8.5, 600)
        c.text(f"{pts}/{WIN_POINTS}", x + 8 + c.width(name, 8.5, 600) + 5, 10.5, TXT, 8.5)
        for k in range(WIN_POINTS):                                         # ten point cells
            c.rrect((x + 8 + k * 6, 18, 4.6, 4), P["main"] if k < pts else EMPTY, 1.4)
        # capture pips: this side is trying to capture the other base
        hold, done = state.capture_progress[i], state.base_captured[i]
        c.text("CAP", x + 74, 10.5, DIM, 7)
        for k in range(HOLD_ACTIONS):
            filled = done or k < hold
            col = (255, 214, 84) if done else P["main"]
            c.rrect((x + 74 + k * 7, 18, 5.6, 4), col if filled else EMPTY, 1.4)

    def _gear(self, dst, cx, cy, now, col=DIM):
        c = Canvas.of(dst)
        for k in range(8):
            a = k * math.pi / 4
            c.line((cx + math.cos(a) * 3.5, cy + math.sin(a) * 3.5), (cx + math.cos(a) * 6.5, cy + math.sin(a) * 6.5), col, 2.0)
        c.circle((cx, cy), 4.6, col, 2.4)

    # ---------------------------------------------------------------- left column
    def unit_button_rects(self) -> List[pygame.Rect]:
        x, y, w, h = K.RECT_LEFT
        bh = 54
        return [pygame.Rect(x, y + i * (bh + 4), w, bh) for i in range(3)]

    def left_column(self, dst, state: GameState, view: View, mouse, now: float):
        c = Canvas.of(dst)
        humans = sorted(state.living_units(Side.HUMAN), key=lambda u: u.id)
        for i, rect in enumerate(self.unit_button_rects()):
            u = humans[i] if i < len(humans) else None
            self._unit_button(c, rect, u, i, view, mouse, now)
        self.panel(c, (6, 212, 118, 92), "LEGEND")
        rows = [("move", "Reachable"), ("attack", "Attack target"), ("burrow", "Burrow landing"),
                ("you", "You (ring)"), ("ai", "AI (ring)"), ("facing", "Tank facing")]
        for k, (kind, label) in enumerate(rows):
            y = 234 + k * 11.8
            self._mark(c, kind, 18, y)
            c.text(label, 29, y, TXT, 7.8)

    def _mark(self, c: Canvas, kind, x, y):
        if kind in ("move", "attack", "burrow"):
            col = {"move": K.HL_MOVE, "attack": K.HL_ATTACK, "burrow": K.HL_BURROW}[kind]
            c.rrect((x - 6, y - 3.5, 12, 7), (*col, 115), 2.2)
            c.rrect((x - 6, y - 3.5, 12, 7), col, 2.2, 1.0)
        elif kind == "you":
            self.side_icon(c, Side.HUMAN, x, y, 4)
        elif kind == "ai":
            self.side_icon(c, Side.AI, x, y, 4)
        else:
            c.poly([(x, y - 4), (x + 4, y + 1), (x + 1.4, y + 1), (x + 1.4, y + 4), (x - 1.4, y + 4), (x - 1.4, y + 1), (x - 4, y + 1)], BLUE_L)

    def _unit_button(self, dst, rect, u: Optional[Unit], index, view: View, mouse, now):
        c = Canvas.of(dst)
        hover = u is not None and rect.collidepoint(mouse) if mouse else False
        sel = u is not None and view.selected == u.id
        fill = (30, 46, 48, 176) if hover and not sel else K.GLASS
        c.glass(tuple(rect), fill, (255, 255, 255, 80) if hover and not sel else K.GLASS_EDGE, R)
        if sel:
            c.rrect((rect.x + .7, rect.y + .7, rect.w - 1.4, rect.h - 1.4), K.HL_SELECT, R, 1.8)
        if u is None:
            c.text("DEFEATED", rect.centerx, rect.centery, (170, 120, 124), 8, 600, "m")
            return
        self.well(c, rect.x + 5, rect.y + 6)
        bob = 0.7 if sel and int(now * 3) % 2 else 0
        self.icon(c, u.unit_type, u.side, rect.x + 5, rect.y + 6 + bob)
        c.text(NAMES[u.unit_type].upper(), rect.x + 46, rect.y + 10, BRIGHT if sel else TXT, 9, 600)
        c.text(str(index + 1), rect.right - 8, rect.y + 10, DIM, 7.5, anchor="r")
        mx = MAX_HP[u.unit_type]
        c.text(f"HP {u.hp}/{mx}", rect.x + 46, rect.y + 22, DIM, 7.5)
        self.bar(c, rect.x + 46, rect.y + 30, 65, 4.5, u.hp / mx)
        c.text(f"MOVE {MOVE[u.unit_type]}", rect.x + 46, rect.y + 43, DIM, 7.5)

    # ---------------------------------------------------------------- right column
    def right_column(self, dst, state: GameState, view: View, now: float):
        c = Canvas.of(dst)
        focus = self._focus_unit(state, view)
        self._unit_card(c, (516, 36, 118, 112), focus, state)
        self._terrain_card(c, (516, 152, 118, 64), view)
        self._ai_panel(c, (516, 220, 118, 108), state, view, now)

    def _focus_unit(self, state: GameState, view: View) -> Optional[Unit]:
        if view.hover is not None:
            u = state.unit_at(view.hover)
            if u:
                return u
        return state.unit(view.selected) if view.selected else None

    def _unit_card(self, dst, rect, u: Optional[Unit], state: GameState):
        c = Canvas.of(dst)
        x, y, w, h = rect
        if u is None:
            self.panel(c, rect, "UNIT")
            for i, line in enumerate(c.wrap("Hover a unit to see its stats, or click one of yours.", w - 14, 7.8)):
                c.text(line, x + 7, y + 26 + i * 10, DIM, 7.8)
            return
        P = team_palette(u.side)
        self.panel(c, rect, "UNIT", P["main"])
        c.text("YOURS" if u.side == Side.HUMAN else "ENEMY", x + w - 7, y + 11, P["light"], 7, 600, "r")
        self.well(c, x + 6, y + 19)
        self.icon(c, u.unit_type, u.side, x + 6, y + 19)
        c.text(NAMES[u.unit_type].upper(), x + 47, y + 24, BRIGHT, 9, 600)
        mx = MAX_HP[u.unit_type]
        c.text(f"HP {u.hp}/{mx}", x + 47, y + 36, TXT, 7.5)
        self.bar(c, x + 47, y + 44, 63, 4.5, u.hp / mx)
        c.text(f"MOVE {MOVE[u.unit_type]}", x + 7, y + 63, TXT, 8, 600)
        if u.unit_type == UnitType.TANK:
            arrow = {Direction.N: "N", Direction.E: "E", Direction.S: "S", Direction.W: "W"}[u.facing]
            c.text(f"FACING {arrow}", x + w - 7, y + 63, K.GLASS_ACCENT, 8, 600, "r")
        elif u.unit_type == UnitType.BOMBER:
            used = state.airstrike_used[0 if u.side == Side.HUMAN else 1]
            c.text("AIR USED" if used else "AIR READY", x + w - 7, y + 63, (160, 166, 160) if used else K.GLASS_ACCENT, 8, 600, "r")
        for i, line in enumerate(c.wrap(ATTACK_TEXT[u.unit_type], w - 14, 7.6)[:4]):
            c.text(line, x + 7, y + 77 + i * 8.6, DIM, 7.6)

    def _terrain_card(self, dst, rect, view: View):
        c = Canvas.of(dst)
        x, y, w, h = rect
        self.panel(c, rect, "TERRAIN")
        cell = view.hover
        if cell is None:
            c.text("Hover a cell.", x + 7, y + 31, DIM, 7.8)
            return
        t = terrain_at(cell)
        base = is_base(cell)
        name = {Terrain.OPEN: "OPEN GROUND", Terrain.COVER: "FOREST COVER", Terrain.WALL: "ROCKS"}[t]
        effect = {Terrain.OPEN: "No effect.", Terrain.COVER: "Hits on this cell do 1 less damage.",
                  Terrain.WALL: "Blocks movement and shots."}[t]
        if base is not None:
            name = "YOUR BASE" if base == Side.HUMAN else "ENEMY BASE"
            effect = "HQ on cover. Hold it 3 actions to capture."
        cx, cy = x + 21, y + 28
        c.poly([(cx - 14, cy), (cx, cy - 7), (cx + 14, cy), (cx, cy + 7)], TERRAIN_COLOR[t])
        c.text(name, x + 40, y + 23, BRIGHT, 7.5, 600)
        c.text(f"CELL {cell[0]},{cell[1]}", x + 40, y + 33, DIM, 7)
        for i, line in enumerate(c.wrap(effect, w - 14, 7.5)[:2]):
            c.text(line, x + 7, y + 47 + i * 8.6, DIM, 7.5)

    def _ai_panel(self, dst, rect, state: GameState, view: View, now: float):
        c = Canvas.of(dst)
        x, y, w, h = rect
        self.panel(c, rect, "AI", K.AI["main"])
        yy = y + 26
        if view.ai_thinking:
            c.text("Thinking" + "." * (1 + int(now * 3) % 3), x + 7, yy, K.GLASS_ACCENT, 8, 600)
            return
        if not view.ai_lines:
            for line in c.wrap("Waiting for your move.", w - 14, 8):
                c.text(line, x + 7, yy, TXT, 8)
                yy += 10
            return
        for i, raw in enumerate(view.ai_lines):                 # explain(): chose, expected reply, score, terms, search size
            col = TXT if i == 0 else DIM
            for line in c.wrap(raw, w - 14, 7.4):
                if yy > y + h - 6:
                    return
                c.text(line, x + 7, yy, col, 7.4)
                yy += 8.8
            yy += 2

    # ---------------------------------------------------------------- message line and buttons
    NOTICE_SECONDS = 3.5

    def message_line(self, dst, view: View, now: float):
        """Notices and errors for a few seconds; otherwise the last action of each side (YOU / AI)."""
        c = Canvas.of(dst)
        rect = K.RECT_MESSAGE
        self.panel(c, rect, radius=rect[3] / 2)
        notice = view.message and (now - view.message_t0 < self.NOTICE_SECONDS or view.result is not None)
        if notice or not view.last_action:
            col = {"info": TXT, "warn": K.GLASS_ACCENT, "error": (255, 140, 128)}[view.message_kind]
            msg = view.message or "Click one of your units."
            age = now - view.message_t0
            if age < 0.25:                                # fade-in so new messages are noticed
                col = mix((120, 134, 126), col, age / 0.25)
            lines = c.wrap(msg, rect[2] - 24, 8)[:2]
            mid = rect[1] + rect[3] / 2
            for i, line in enumerate(lines):
                c.text(line, rect[0] + rect[2] / 2, mid + (i - (len(lines) - 1) / 2) * 9, col, 8 if len(lines) == 1 else 7.6, 500, "m")
            return
        age = now - view.log_t0
        for i, (side, tag, tcol) in enumerate(((Side.HUMAN, "YOU", K.TRAIL_HUMAN), (Side.AI, "AI", K.TRAIL_AI))):
            text = view.last_action.get(side, "no action yet")
            line = c.wrap(text, rect[2] - 56, 7.6)[0] if text else ""
            col = TXT if text != "no action yet" else (130, 144, 134)
            if age < 0.25 and side == view.last_side:
                col = mix((120, 134, 126), col, age / 0.25)
            y = rect[1] + 6.5 + i * 9.5
            c.text(tag, rect[0] + 14, y, tcol, 7.2, 600)
            c.text(line, rect[0] + 40, y, col, 7.6)

    def buttons(self, state: GameState, view: View) -> List[Button]:
        x, y, w, h = K.RECT_BUTTONS
        sel = state.unit(view.selected) if view.selected else None
        mine = view.result is None and state.side_to_move == Side.HUMAN
        defs = []
        if sel is not None and sel.unit_type == UnitType.BOMBER and not state.airstrike_used[0]:
            defs.append(("airstrike", "CANCEL AIM" if view.mode == "airstrike" else "AIRSTRIKE", "A", mine))
        if view.pass_only:
            defs.append(("pass", "PASS", "P", mine))
        defs.append(("hud", "HIDE HUD", "H", True))
        defs.append(("restart", "RESTART", "R", True))
        bw, gap = 100, 10
        total = len(defs) * bw + (len(defs) - 1) * gap
        x0 = x + (w - total) // 2
        return [Button(k, label, pygame.Rect(x0 + i * (bw + gap), y + 3, bw, h - 6), en, hk)
                for i, (k, label, hk, en) in enumerate(defs)]

    def draw_buttons(self, dst, buttons: List[Button], mouse, pressed: bool):
        for b in buttons:
            hover = mouse is not None and b.rect.collidepoint(mouse) and b.enabled
            self.pill_button(dst, tuple(b.rect), b.label, hover, b.enabled, b.hotkey, hover and pressed)

    def hidden_note(self, dst, age: float):
        """With the HUD hidden: a short reminder that fades away, so a recording stays clean."""
        if age < 3.0:
            Canvas.of(dst).text("H shows the HUD again", 320, 352, (225, 236, 255), 8, 500, "m", True,
                                int(255 * (1.0 - max(0.0, age - 2.0))))

    def hint_line(self, dst):
        c = Canvas.of(dst)
        c.glass((96, 332, 448, 25), K.GLASS, K.GLASS_EDGE, 8, False)
        c.text("CLICK select / act    RIGHT-CLICK or ESC cancel    1-3 pick unit    A airstrike    R restart", 320, 339.5, TXT, 6.6, 500, "m")
        c.text("DRAG pan    RIGHT-DRAG orbit    WHEEL zoom    H hide HUD    0 reset view    F12 photo    F11 fullscreen", 320, 350, TXT, 6.6, 500, "m")

    def debug_overlay(self, dst, lines):
        w = max(font.text_width(l) for l in lines) + 8
        s = new_surface(w, len(lines) * 10 + 4)
        s.fill((0, 0, 0, 170))
        dst.blit(s, (2, 32))
        for i, l in enumerate(lines):
            font.draw(dst, l, (6, 34 + i * 10), (120, 255, 160))

    # ---------------------------------------------------------------- all together
    def draw(self, dst, state: GameState, view: View, mouse, now: float, pressed: bool = False):
        c = Canvas.of(dst)
        self.top_bar(c, state, view, now)
        self.left_column(c, state, view, mouse, now)
        self.right_column(c, state, view, now)
        self.message_line(c, view, now)
        self.draw_buttons(c, self.buttons(state, view), mouse, pressed)
        self.hint_line(c)
