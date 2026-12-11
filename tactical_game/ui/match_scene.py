"""The match screen: the board, the HUD and the camera, driven by a real `GameState`.

The UI never decides what is legal and never changes the state itself. Highlights are built from
`rules.legal_actions` (through the match controller), a click plays one of those actions through
`rules.apply_action`, and the AI's reply comes back from the controller (which runs the search on a
worker thread). This file only turns clicks into actions and what happened into animation.
"""
from __future__ import annotations

from typing import Optional

import pygame

from tactical_game.domain import Action, ActionKind, RuleViolation, Side
from tactical_game.pathfinding import reachable_cells
from tactical_game.state import GameState

from . import constants as K
from . import projection as P
from .controller import MatchController, Played, describe, result_text
from .gamedata import NAMES, cell_of, position_of
from .projection import grid_to_screen, screen_to_grid
from .photo import PhotoMode, drag_deltas
from .result_pane import ResultPane
from .view import Flash, FloatText, Ghost, Options, Slide, Strike, Trail, View

RESULT_DELAY = 0.9            # seconds between the last action and the end panel, so the final hit is seen
HURT = (255, 96, 88)          # floating damage on your own units
DEALT = (255, 226, 120)       # floating damage on the enemy


def _count(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


class MatchScene:
    uses_world = True                                               # the app shows the renderer's 3D picture behind the HUD
    native_shot = True                                              # F12 re-renders that picture at the screenshot size

    def __init__(self, app, human_lineup: tuple, ai_lineup: tuple, seed: int = 0, difficulty: str = "hard",
                 front_view: bool = False, controller: Optional[MatchController] = None):
        self.app = app
        self.human_lineup, self.ai_lineup, self.seed, self.difficulty = human_lineup, ai_lineup, seed, difficulty
        self.ctl = controller or MatchController(human_lineup, ai_lineup, seed, difficulty)
        self.result_pane = ResultPane()
        self.over_at: Optional[float] = None
        self._stall_shown: Optional[str] = None
        self.view = View()
        self.photo = PhotoMode(front_view)                          # the camera rig: V swaps the views, C is photo mode (free camera)
        self._drag = None                                           # (button, dragged?) while a photo-mode mouse drag is on
        self._cam_last = None
        P.set_camera(self.photo.update(0.0))
        self.view.say("Click one of your units.", 0.0)

    @property
    def state(self) -> GameState:
        return self.ctl.state

    def close(self):
        self.ctl.close()

    # ---------------------------------------------------------------- the camera (diamond view <-> front view, photo mode)
    def toggle_view(self):
        """V: diamond view <-> front view (the camera glides; in photo mode it glides between the same two views)."""
        self.photo.leaving = False if self.photo.active else self.photo.leaving
        self.photo.go_preset(not self.photo.at_front)
        front = self.photo.at_front
        self.view.say("Front view. Press V to go back to the diamond view." if front else "Diamond view.", self.app.now())

    def toggle_photo(self):
        """C / PHOTO MODE button: a free camera that orbits, tilts, zooms and pans while the game keeps running."""
        now = self.app.now()
        ph = self.photo
        if ph.active and not ph.leaving:
            ph.hud_hidden = False
            ph.leave(ph.at_front)
            self.view.say("Photo mode off.", now)
        else:
            ph.enter(P.CAM)
            self.view.say("Photo mode: arrows orbit and tilt, +/- zoom, Shift+arrows pan, H hides the HUD.", now)

    def update_camera(self, now: float):
        """Moves the shared camera a little towards its target (called once per frame)."""
        dt = 0.0 if self._cam_last is None else max(0.0, min(0.1, now - self._cam_last))
        self._cam_last = now
        if self.photo.active:
            self._photo_keys(dt)
        P.set_camera(self.photo.update(dt))

    @property
    def front_view(self) -> bool:
        return self.photo.at_front

    def _photo_keys(self, dt: float):
        """Held keys move the free camera (arrows: orbit and tilt; Shift + arrows: pan; + and -: zoom)."""
        try:
            keys = pygame.key.get_pressed()
            shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        except pygame.error:                                          # no display yet (headless tests)
            return
        self.photo.held_keys(dt, keys, shift)

    def photo_event(self, e) -> bool:
        """Mouse for photo mode: wheel zooms, right-drag orbits and tilts, middle-drag pans. A right click without a drag
        still clears the selection. Returns True when the event was used up."""
        ph = self.photo
        if not ph.active:
            return False
        if e.type == pygame.MOUSEWHEEL:
            ph.zoom(1.14 ** e.y)
            return True
        if e.type == pygame.MOUSEBUTTONDOWN and e.button in (2, 3):
            self._drag = [e.button, False, 0.0]
            return True
        if e.type == pygame.MOUSEMOTION and self._drag is not None:
            dx, dy = drag_deltas(e.rel[0], e.rel[1], self.app.viewport.scale)
            self._drag[2] += abs(dx) + abs(dy)
            if self._drag[2] > 3.0:
                self._drag[1] = True
            if self._drag[1]:
                if self._drag[0] == 3:
                    ph.orbit(dyaw=-dx * 0.0085, dpitch=dy * 0.006)
                else:
                    k = 1.0 / (26.0 * ph.cur[2])
                    ph.pan_screen(-dx * k, dy * k)
            return False
        if e.type == pygame.MOUSEBUTTONUP and e.button in (2, 3) and self._drag is not None and self._drag[0] == e.button:
            dragged = self._drag[1]
            self._drag = None
            if e.button == 3 and not dragged:
                self.handle_right_click()
            return True
        return False

    # ---------------------------------------------------------------- restart / leave
    def restart(self):
        self.ctl.close()
        self.ctl = MatchController(self.human_lineup, self.ai_lineup, self.seed, self.difficulty)
        self.over_at = None
        self.view = View()
        self.view.say("Position reset.", self.app.now())

    def to_lineup(self):
        from .lineup_scene import LineupScene
        self.app.change_scene(LineupScene(self.app, list(self.human_lineup), str(self.seed) if self.seed else "", self.difficulty))

    # ---------------------------------------------------------------- selection and highlights
    def human_units(self):
        return sorted(self.state.living_units(Side.HUMAN), key=lambda u: u.id)

    def _options_for(self, uid: str, aiming: bool = False) -> Options:
        """Highlights for one unit, built from the legal actions (never worked out here)."""
        opts = Options()
        steps = reachable_cells(self.state, uid)                    # only to show how many steps a move takes
        for a in self.ctl.legal_actions():
            if a.unit_id != uid or a.target is None:
                continue
            c = cell_of(a.target)
            if aiming:
                if a.kind == ActionKind.AIRSTRIKE:
                    opts.strike.add(c)
                    opts.actions[c] = a
            elif a.kind == ActionKind.MOVE:
                opts.moves[c] = steps.get(a.target, 1)
                opts.burrows.discard(c)
                opts.actions[c] = a                                  # a plain move wins over a 1-cell burrow
            elif a.kind == ActionKind.ATTACK:
                opts.attacks.add(c)
                opts.actions[c] = a
            elif a.kind == ActionKind.BURROW and c not in opts.moves:
                opts.burrows.add(c)
                opts.actions.setdefault(c, a)
        return opts

    def select(self, uid: Optional[str], quiet: bool = False):
        self.view.selected = uid
        self.view.options = None
        self.view.mode = "normal"
        if not uid:
            return
        u = self.state.unit(uid)
        if u is None:
            self.view.selected = None
            return
        if not self.ctl.human_to_move:
            if not quiet:
                self.view.say(f"{NAMES[u.unit_type]} selected. Wait for the AI's move.", self.app.now())
            return
        self.view.options = self._options_for(uid)
        o = self.view.options
        if not quiet:
            parts = [_count(len(o.moves), "move")]
            if o.attacks:
                parts.append(_count(len(o.attacks), "target"))
            if o.burrows:
                parts.append(_count(len(o.burrows), "burrow"))
            self.view.say(f"{NAMES[u.unit_type]} selected: " + ", ".join(parts) + ".", self.app.now())

    def aim_airstrike(self):
        """Switch the selected Bomber to aiming (or back)."""
        now = self.app.now()
        sel = self.state.unit(self.view.selected) if self.view.selected else None
        if self.view.mode == "airstrike":
            self.select(sel.id if sel else None)
            return
        if sel is None or not self.ctl.human_to_move:
            self.view.say("Select your Bomber first.", now, "warn")
            return
        opts = self._options_for(sel.id, aiming=True)
        if not opts.strike:
            self.view.say("No airstrike available for this unit.", now, "warn")
            return
        self.view.options, self.view.mode = opts, "airstrike"
        self.view.say("Aim the airstrike: click a centre. 3 random squares of its 3x3 area are hit, friends too.", now)

    # ---------------------------------------------------------------- playing actions
    def act(self, action: Action):
        now = self.app.now()
        try:
            played = self.ctl.play(action)
        except RuleViolation as err:
            self.view.say(str(err), now, "error")
            return
        self.apply_effects(played, now)
        self.select(None)

    def apply_effects(self, played: Played, now: float):
        """Turn what happened into slides, floating damage, flashes and one line of text."""
        fx = describe(played)
        v = self.view
        if fx.mover:
            uid, a, b = fx.mover
            dist = abs(a[0] - b[0]) + abs(a[1] - b[1])
            v.slides[uid] = Slide([a, b], now, min(0.45, 0.13 + 0.07 * dist))
        for h in fx.hits:
            sx, sy = grid_to_screen(h.unit.pos.row, h.unit.pos.col, 1.1)
            v.texts.append(FloatText(f"-{h.damage}", HURT if h.unit.side == Side.HUMAN else DEALT, (sx, sy - 6), now, 1.0))
            v.flashes.append(Flash(h.unit.id, now))
            if h.died:
                v.ghosts.append(Ghost(h.unit, now))
        for c in fx.strike_cells:
            v.strikes.append(Strike(c, now))
        a = played.action
        if a.kind != ActionKind.PASS and a.unit_id:
            src = played.before.unit(a.unit_id)
            if src is not None and a.target is not None:
                v.trails.append(Trail(played.side, cell_of(src.pos), (a.target.row, a.target.col), now))
        text = fx.text + (f"  +{fx.points_gained} points" if fx.points_gained > 0 else "")
        v.last_action[played.side] = text
        v.log_t0, v.last_side = now, played.side
        if self.ctl.over:
            head, _ = result_text(self.state.result)
            v.say(head + "!  " + text, now)

    # ---------------------------------------------------------------- input
    def click_cell(self, cell):
        now = self.app.now()
        if self.ctl.over:
            return
        if not self.ctl.human_to_move:
            self.view.say("The AI is thinking. Wait for its move.", now, "warn")
            return
        opts = self.view.options
        if opts and cell in opts.actions:
            self.act(opts.actions[cell])
            return
        sel = self.state.unit(self.view.selected) if self.view.selected else None
        if self.view.mode == "airstrike":
            self.view.say("Pick one of the highlighted cells, or press A to cancel the aim.", now, "warn")
            return
        unit_here = self.state.unit_at(position_of(cell))
        if unit_here and unit_here.side == Side.HUMAN:
            self.select(unit_here.id)
        elif unit_here and sel:
            self.view.say(f"{NAMES[sel.unit_type]} cannot hit that unit from here.", now, "warn")
        elif sel:
            self.select(None)
            self.view.say("Selection cleared.", now)

    def handle_click(self, lx: float, ly: float):
        now = self.app.now()
        pt = (int(lx), int(ly))
        hud = self.app.hud
        if self.ctl.over and self._result_visible(now):
            key = self.result_pane.hit(pt)
            if key == "again":
                self.restart()
                return
            if key == "lineup":
                self.to_lineup()
                return
        for b in hud.buttons(self.state, self.view):
            if b.rect.collidepoint(pt) and b.enabled:
                if b.key == "restart":
                    self.restart()
                elif b.key == "photo":
                    self.toggle_photo()
                elif b.key == "airstrike":
                    self.aim_airstrike()
                elif b.key == "pass":
                    self.act(Action.pass_turn())
                return
        for i, rect in enumerate(hud.unit_button_rects()):
            if rect.collidepoint(pt):
                self._select_by_index(i)
                return
        cell = self.pick_cell(lx, ly)
        if cell is not None:
            self.click_cell(cell)

    def handle_right_click(self):
        if self.view.mode == "airstrike":
            self.aim_airstrike()
        elif self.view.selected:
            self.select(None)
            self.view.say("Selection cleared.", self.app.now())

    def _select_by_index(self, i: int):
        humans = self.human_units()
        if i < len(humans):
            self.select(humans[i].id)

    def handle_key(self, e) -> bool:
        if self.ctl.over and self._result_visible(self.app.now()):
            if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE, pygame.K_r):
                self.restart()
                return True
            if e.key == pygame.K_l:
                self.to_lineup()
                return True
        if e.key == pygame.K_ESCAPE:
            if self.view.mode == "airstrike":
                self.aim_airstrike()
                return True
            if self.view.selected:
                self.select(None)
                self.view.say("Selection cleared.", self.app.now())
                return True
            return False
        if e.key == pygame.K_r:
            self.restart()
        elif e.key == pygame.K_v:
            self.toggle_view()
        elif e.key == pygame.K_c:
            self.toggle_photo()
        elif self.photo.active and e.key == pygame.K_h:
            self.photo.toggle_hud(self.app.now())
        elif self.photo.active and e.key in (pygame.K_0, pygame.K_KP0, pygame.K_BACKSPACE):
            self.photo.leaving = False
            self.photo.reset()
        elif e.key == pygame.K_a:
            self.aim_airstrike()
        elif e.key == pygame.K_p:
            if self.view.pass_only:
                self.act(Action.pass_turn())
        elif e.key in (pygame.K_1, pygame.K_2, pygame.K_3):
            self._select_by_index(e.key - pygame.K_1)
        else:
            return False
        return True

    # ---------------------------------------------------------------- frame
    def pick_cell(self, lx: float, ly: float):
        """The cell a click at this screen point means. The ground cell under the point wins when it has an action (a move, an
        attack, a strike); otherwise a unit's body is picked, so a unit can be clicked on its head as well as on its feet."""
        cell = screen_to_grid(lx, ly)
        opts = self.view.options
        if cell is not None and opts and cell in opts.actions:
            return cell
        best = None
        for uid, (x0, y0, x1, y1) in self.app.renderer.unit_boxes.items():
            if x0 <= lx <= x1 and y0 <= ly <= y1:
                u = self.state.unit(uid)
                if u is None:
                    continue
                d = (lx - (x0 + x1) / 2) ** 2 + (ly - (y0 + y1) / 2) ** 2
                if best is None or d < best[0]:
                    best = (d, cell_of(u.pos))
        return best[1] if best else cell

    def hover_cell(self):
        m = self.app.mouse_logical
        return None if m is None else self.pick_cell(*m)

    def _result_visible(self, now: float) -> bool:
        return self.over_at is not None and now - self.over_at >= RESULT_DELAY

    def update(self, now: float):
        """Let the AI's search run and play its reply when it is ready (once per frame)."""
        played = self.ctl.update(now, animating=bool(self.view.slides))
        if played is not None:
            self.apply_effects(played, now)
            if self.view.selected:
                self.select(self.view.selected, quiet=True)           # cells changed under the selection
            if self.ctl.must_pass():
                self.view.say("You have no moves left: press PASS.", now, "warn")
        if self.ctl.over and self.over_at is None:
            self.over_at = now
            self.select(None)
        v = self.view
        if self.ctl.stalled and self._stall_shown is not self.ctl.stalled:
            self._stall_shown = self.ctl.stalled
            v.say(self.ctl.stalled + " Press R to restart.", now, "error")
        v.ai_thinking = self.ctl.thinking and not self.ctl.stalled
        v.ai_lines = self.ctl.ai_lines
        v.result = self.state.result
        v.pass_only = self.ctl.must_pass()

    def draw(self, dst: pygame.Surface, now: float):
        app = self.app
        self.update_camera(now)
        self.view.prune(now)
        self.update(now)
        app.hud.photo = self.photo.active and not self.photo.leaving
        app.hud.can_photo = True
        self.view.hover = self.hover_cell()
        app.renderer.draw(dst, self.state, self.view, now)
        mouse = (int(app.mouse_logical[0]), int(app.mouse_logical[1])) if app.mouse_logical else None
        if self.photo.active and self.photo.hud_hidden:                 # clean picture for recording
            app.hud.hidden_note(dst, now - self.photo.hud_hidden_at)
            return
        app.hud.draw(dst, self.state, self.view, mouse, now, app.mouse_down)
        if self.ctl.over and self._result_visible(now):
            self.result_pane.draw(dst, app.hud, self.state.result, self.state, mouse, app.mouse_down, now)
