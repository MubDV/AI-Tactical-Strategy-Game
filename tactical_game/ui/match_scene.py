"""The match screen: the board, the HUD and the camera, driven by a real `GameState`.

The UI is read-only. Highlights come from the rules side (`pathfinding.reachable_cells` for now, and
`rules.legal_actions` when Person 2 pushes it). Nothing here decides what is legal or changes the state.
"""
from __future__ import annotations

from typing import Optional

import pygame

from tactical_game.domain import Side
from tactical_game.pathfinding import reachable_cells
from tactical_game.state import GameState, initial_state

from . import constants as K
from . import projection as P
from .camera import smoothstep
from .gamedata import NAMES, cell_of, position_of
from .ground import HAVE_NUMPY
from .projection import grid_to_screen, screen_to_grid
from .view import Options, View


def _count(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


class MatchScene:
    def __init__(self, app, human_lineup: tuple, ai_lineup: tuple, seed: int = 0, difficulty: str = "normal",
                 front_view: bool = False):
        self.app = app
        self.human_lineup, self.ai_lineup, self.seed, self.difficulty = human_lineup, ai_lineup, seed, difficulty
        self.state: GameState = initial_state(human_lineup, ai_lineup, seed)
        self.view = View()
        # camera: 0 = diamond view, 1 = front view. `cam_t` moves towards `cam_target` over VIEW_SECONDS and is eased.
        self.cam_target = 0.0
        self.cam_t = 0.0
        self._cam_last = None
        if front_view and HAVE_NUMPY:
            self.cam_target = self.cam_t = 1.0
        P.set_blend(smoothstep(self.cam_t))
        self.view.say("Click one of your units.", 0.0)

    # ---------------------------------------------------------------- the camera (diamond view <-> front view)
    def toggle_view(self):
        if not HAVE_NUMPY:
            self.view.say("Changing the view needs numpy: pip install numpy", self.app.now(), "warn")
            return
        self.cam_target = 1.0 - self.cam_target
        self.view.say("Front view. Press V to go back to the diamond view." if self.cam_target else "Diamond view.", self.app.now())

    def update_camera(self, now: float):
        """Moves the shared camera a little towards the wanted view (called once per frame)."""
        dt = 0.0 if self._cam_last is None else max(0.0, min(0.1, now - self._cam_last))
        self._cam_last = now
        step = dt / K.VIEW_SECONDS
        if self.cam_t < self.cam_target:
            self.cam_t = min(self.cam_target, self.cam_t + step)
        elif self.cam_t > self.cam_target:
            self.cam_t = max(self.cam_target, self.cam_t - step)
        P.set_blend(smoothstep(self.cam_t))

    @property
    def front_view(self) -> bool:
        return self.cam_target >= 0.5

    # ---------------------------------------------------------------- selection
    def restart(self):
        self.state = initial_state(self.human_lineup, self.ai_lineup, self.seed)
        self.view = View()
        self.view.say("Position reset.", self.app.now())

    def human_units(self):
        return sorted(self.state.living_units(Side.HUMAN), key=lambda u: u.id)

    def select(self, uid: Optional[str]):
        self.view.selected = uid
        self.view.options = None
        if uid:
            u = self.state.unit(uid)
            moves = {cell_of(p): steps for p, steps in reachable_cells(self.state, uid).items()}
            self.view.options = Options(moves=moves)
            self.view.say(f"{NAMES[u.unit_type]} selected: {_count(len(moves), 'move')}.", self.app.now())

    def click_cell(self, cell):
        now = self.app.now()
        unit_here = self.state.unit_at(position_of(cell))
        sel = self.state.unit(self.view.selected) if self.view.selected else None
        opts = self.view.options
        if sel and opts and cell in opts.moves:
            self.view.say("Moves are made by the rules engine (rules.py), which is not in the project yet.", now, "warn")
            return
        if unit_here and unit_here.side == Side.HUMAN:
            self.select(unit_here.id)
        elif sel:
            self.select(None)
            self.view.say("Selection cleared.", now)

    # ---------------------------------------------------------------- input
    def handle_click(self, lx: float, ly: float):
        now = self.app.now()
        pt = (int(lx), int(ly))
        hud = self.app.hud
        for b in hud.buttons(self.state, self.view):
            if b.rect.collidepoint(pt) and b.enabled:
                if b.key == "restart":
                    self.restart()
                elif b.key == "view":
                    self.toggle_view()
                elif b.key == "airstrike":
                    self.view.say("Airstrike aiming arrives with the rules engine.", now, "warn")
                return
        for i, rect in enumerate(hud.unit_button_rects()):
            if rect.collidepoint(pt):
                self._select_by_index(i)
                return
        cell = screen_to_grid(lx, ly)
        if cell is not None:
            self.click_cell(cell)

    def handle_right_click(self):
        if self.view.selected:
            self.select(None)
            self.view.say("Selection cleared.", self.app.now())

    def _select_by_index(self, i: int):
        humans = self.human_units()
        if i < len(humans):
            self.select(humans[i].id)

    def handle_key(self, e) -> bool:
        if e.key == pygame.K_ESCAPE:
            if self.view.selected:
                self.select(None)
                self.view.say("Selection cleared.", self.app.now())
                return True
            return False
        if e.key == pygame.K_r:
            self.restart()
        elif e.key == pygame.K_v:
            self.toggle_view()
        elif e.key in (pygame.K_1, pygame.K_2, pygame.K_3):
            self._select_by_index(e.key - pygame.K_1)
        else:
            return False
        return True

    # ---------------------------------------------------------------- frame
    def hover_cell(self):
        m = self.app.mouse_logical
        return None if m is None else screen_to_grid(*m)

    def draw(self, dst: pygame.Surface, now: float):
        app = self.app
        self.update_camera(now)
        app.hud.front_view = self.front_view
        app.hud.can_change_view = HAVE_NUMPY
        self.view.hover = self.hover_cell()
        self.view.prune(now)
        app.renderer.draw(dst, self.state, self.view, now)
        mouse = (int(app.mouse_logical[0]), int(app.mouse_logical[1])) if app.mouse_logical else None
        app.hud.draw(dst, self.state, self.view, mouse, now, app.mouse_down)

