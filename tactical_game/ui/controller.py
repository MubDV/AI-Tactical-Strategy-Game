"""Q8: the match controller. It owns the game state, applies actions through the rules engine, and
runs the AI's turn through the worker.

It has no drawing code. The match scene asks it for the legal actions, hands it the human's chosen
action, and calls `update` every frame to let the AI's reply arrive. `describe` turns what happened
into plain data (who moved, who was hit, which squares an airstrike landed on) that the scene animates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from tactical_game import rules
from tactical_game.ai.search import SearchResult, explain
from tactical_game.domain import Action, ActionKind, GameResult, Reason, RuleViolation, Side, Unit
from tactical_game.state import GameState, initial_state

from .ai_worker import AIWorker
from .gamedata import NAMES, Cell, cell_of

# Task sheet Q4 and Supporting Document 6.7: Easy = depth 1, Normal = 2, Hard = 3 (the default)
DEPTH_BY_DIFFICULTY = {"easy": 1, "normal": 2, "hard": 3}
MIN_THINK_SECONDS = 0.5          # the AI never answers faster than this, so the player can follow what happened


@dataclass(frozen=True)
class Played:
    """One action that was played: who, what, and the state before and after."""
    side: Side
    action: Action
    before: GameState
    after: GameState


@dataclass(frozen=True)
class Hit:
    unit: Unit                   # the unit as it was before the hit
    damage: int
    died: bool


@dataclass(frozen=True)
class Effects:
    """What the scene should animate for one played action."""
    mover: Optional[Tuple[str, Cell, Cell]]      # unit id, from, to
    hits: Tuple[Hit, ...]
    strike_cells: Tuple[Cell, ...]               # the 3 squares an airstrike really hit
    points_gained: int
    text: str                                    # one line for the message log


def describe(played: Played) -> Effects:
    a, before, after, side = played.action, played.before, played.after, played.side
    who = "You" if side == Side.HUMAN else "AI"
    owner = "Your" if side == Side.HUMAN else "AI"
    mover = None
    unit = before.unit(a.unit_id) if a.unit_id else None
    name = NAMES[unit.unit_type] if unit else ""

    hits: List[Hit] = []
    for u in before.units:
        now = after.unit(u.id)
        hp = now.hp if now is not None else 0
        if hp < u.hp:
            hits.append(Hit(u, u.hp - hp, now is None))

    strike_cells: Tuple[Cell, ...] = ()
    if a.kind in (ActionKind.MOVE, ActionKind.BURROW):
        mover = (a.unit_id, cell_of(unit.pos), (a.target.row, a.target.col))
        verb = "moved" if a.kind == ActionKind.MOVE else "burrowed"
        text = f"{owner} {name} {verb} to ({a.target.row},{a.target.col})."
    elif a.kind == ActionKind.ATTACK:
        h = hits[0] if hits else None
        victim = NAMES[h.unit.unit_type] if h else "nothing"
        text = f"{owner} {name} hit the {victim}" + (f" for {h.damage}." if h else ".")
        if h and h.died:
            text = text[:-1] + " and destroyed it."
    elif a.kind == ActionKind.AIRSTRIKE:
        strike_cells = tuple(cell_of(c) for c in rules.airstrike_squares(before, a.target))
        if hits:
            parts = [f"{'your' if h.unit.side == Side.HUMAN else 'enemy'} {NAMES[h.unit.unit_type]} -{h.damage}"
                     for h in hits]
            text = f"{owner} airstrike at ({a.target.row},{a.target.col}) hit: " + ", ".join(parts) + "."
        else:
            text = f"{owner} airstrike at ({a.target.row},{a.target.col}) hit nothing."
    else:
        text = f"{who} passed."
    gained = after.points_of(side) - before.points_of(side)
    return Effects(mover, tuple(hits), strike_cells, gained, text)


def result_text(result: GameResult) -> Tuple[str, str]:
    """(headline, reason line) for the end screen."""
    if result.winner == Side.HUMAN:
        head = "YOU WIN"
    elif result.winner == Side.AI:
        head = "AI WINS"
    else:
        head = "DRAW"
    reason = {Reason.POINTS: "First to the points target.",
              Reason.ELIMINATION: "Every enemy unit was destroyed.",
              Reason.PLY_LIMIT: "The action limit was reached: higher score decides."}.get(result.reason, "")
    return head, reason


class MatchController:
    def __init__(self, human_lineup: tuple, ai_lineup: tuple, seed: int = 0, difficulty: str = "hard",
                 worker: Optional[AIWorker] = None):
        self.human_lineup, self.ai_lineup, self.seed, self.difficulty = human_lineup, ai_lineup, seed, difficulty
        self.depth = DEPTH_BY_DIFFICULTY.get(difficulty, DEPTH_BY_DIFFICULTY["hard"])
        self.worker = worker or AIWorker()
        self.state: GameState = initial_state(human_lineup, ai_lineup, seed)
        self.history: List[Played] = []
        self.ai_result: Optional[SearchResult] = None       # the AI's last search, for the panel
        self.ai_lines: List[str] = []
        self.ai_error: Optional[str] = None
        self.stalled: Optional[str] = None                   # set when the AI failed; nothing is played until a restart
        self.thinking_since: Optional[float] = None
        self._waiting: Optional[GameState] = None            # the state the search was started on
        self._answer: Optional[SearchResult] = None
        self._legal_for: Optional[GameState] = None
        self._legal: Tuple[Action, ...] = ()

    # ---------------------------------------------------------------- reading
    @property
    def over(self) -> bool:
        return self.state.is_terminal()

    @property
    def human_to_move(self) -> bool:
        return not self.over and self.state.side_to_move == Side.HUMAN

    @property
    def thinking(self) -> bool:
        return not self.over and self.state.side_to_move == Side.AI

    def legal_actions(self) -> Tuple[Action, ...]:
        """The legal actions of the side to move (the UI never works these out itself)."""
        if self._legal_for is not self.state:
            self._legal = tuple(rules.legal_actions(self.state))
            self._legal_for = self.state
        return self._legal

    def must_pass(self) -> bool:
        la = self.legal_actions()
        return self.human_to_move and len(la) == 1 and la[0].kind == ActionKind.PASS

    # ---------------------------------------------------------------- the human's action
    def play(self, action: Action) -> Played:
        """Apply an action for the side to move. Raises RuleViolation (message for the UI) if illegal."""
        before, side = self.state, self.state.side_to_move
        after = rules.apply_action(before, action)
        self.state = after
        played = Played(side, action, before, after)
        self.history.append(played)
        if after.is_terminal():
            self.worker.cancel()
        return played

    # ---------------------------------------------------------------- the AI's turn
    def update(self, now: float, animating: bool = False) -> Optional[Played]:
        """Call every frame. Starts the AI's search when it is the AI's turn and plays its reply when ready.
        Returns the Played action on the frame the AI moves, otherwise None."""
        if not self.thinking or self.stalled:
            return None
        if self._waiting is not self.state:
            self._waiting, self._answer, self.ai_error = self.state, None, None
            self.thinking_since = now
            self.worker.request(self.state, self.depth)
        if self._answer is None:
            out = self.worker.poll()
            if out is not None:
                kind, value = out
                if kind == "ok":
                    self._answer = value
                else:                                          # the search crashed
                    return self._stall(f"The AI search failed ({type(value).__name__}: {value}).")
        if self._answer is None or animating or now - (self.thinking_since or now) < MIN_THINK_SECONDS:
            return None
        answer, self._answer = self._answer, None
        lines = explain(answer)                                  # panel is short: chose, reply, score, size, then the terms
        self.ai_result = answer
        self.ai_lines = lines[:3] + lines[-1:] + lines[3:-1] if len(lines) > 4 else lines
        try:
            return self.play(answer.action)
        except RuleViolation as err:                           # never play something else in its place
            return self._stall(f"The AI chose an illegal action and it was rejected ({err}).")

    def _stall(self, message: str) -> None:
        self.stalled = message
        self.ai_result, self.ai_lines = None, [message, "Press R to restart."]
        return None

    # ---------------------------------------------------------------- end
    def close(self):
        self.worker.close()
