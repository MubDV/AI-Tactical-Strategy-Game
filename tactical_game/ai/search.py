"""Minimax and alpha-beta search with explanations (Q25-Q30).

The side to move at the root is the maximizing side.

Airstrike (Q29) is an APPROXIMATION: the random squares are never rolled
inside the search. The strike deals no damage in the tree
(rules.apply_action_expected) and a bonus based on the EXPECTED damage is
added to the score at the end of the line.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Optional

from tactical_game import rules
from tactical_game.domain import Action, ActionKind, SearchCancelled, Side
from tactical_game.state import GameState
from tactical_game.ai.evaluation import Evaluator, terminal_score

MIN_DEPTH, MAX_DEPTH = 1, 6
AIRSTRIKE_MIN_GAIN = 3.0        # strike only if expected net damage is at least this
AIRSTRIKE_BONUS_WEIGHT = 4.0    # score per point of expected net damage
EXPLAIN_TOP_TERMS = 3


# ---------------------------------------------------------------- Q25

@dataclass(frozen=True)
class SearchConfig:
    """Settings for one search."""

    depth: int = 3                      # counts actions; the root action is depth 1
    use_alpha_beta: bool = True
    airstrike_min_gain: float = AIRSTRIKE_MIN_GAIN
    cancel_event: Optional[threading.Event] = None


@dataclass(frozen=True)
class SearchResult:
    """What a search found and how much work it did."""

    action: Action
    score: float
    depth: int
    nodes: int                  # every state entered, including the root
    leaf_nodes: int
    generated_actions: int
    cutoffs: int
    elapsed_ns: int
    principal_variation: list   # best line: our move, expected reply, ...
    leaf_terms: dict            # weighted terms at the end of that line


# ---------------------------------------------------------------- Q29

def airstrike_net_gain(state: GameState, action: Action) -> float:
    """Expected enemy HP lost minus expected friendly HP lost."""
    expected = rules.airstrike_expected_damage(state, action)
    gain = 0.0
    for unit_id, damage in expected.items():
        gain += -damage if state.unit(unit_id).side is state.side_to_move else damage
    return gain


def candidate_actions(state: GameState, min_gain: float = AIRSTRIKE_MIN_GAIN) -> list:
    """Q26: the stable order of rules.legal_actions, without poor airstrikes."""
    legal = list(rules.legal_actions(state))
    good = [a for a in legal
            if a.kind is not ActionKind.AIRSTRIKE
            or airstrike_net_gain(state, a) >= min_gain]
    return good or legal        # never leave a side with no move at all


# ---------------------------------------------------------------- Q27, Q28

class _Search:
    """One search: holds the counters while minimax or alpha-beta runs.

    Both methods return (score, best line from here, weighted terms at its end).
    """

    def __init__(self, config: SearchConfig, evaluator: Evaluator) -> None:
        self.config = config
        self.evaluator = evaluator
        self.nodes = 0
        self.leaf_nodes = 0
        self.generated_actions = 0
        self.cutoffs = 0

    # ------------------------------------------------ shared by both searches

    def _visit(self, state: GameState, depth: int, ply: int, root: Side,
               bonus: float) -> Optional[tuple]:
        """Count this state. Return its result if the search stops here."""
        event = self.config.cancel_event
        if event is not None and event.is_set():
            raise SearchCancelled()
        self.nodes += 1
        if state.result is not None:                    # match over: bonus ignored
            self.leaf_nodes += 1
            return terminal_score(state, ply, root), [], {}
        if depth == 0:                                  # looked far enough: estimate
            self.leaf_nodes += 1
            terms = self.evaluator.weighted_terms(state, root)
            return sum(terms.values()) + bonus, [], terms
        return None

    def _actions(self, state: GameState) -> list:
        actions = candidate_actions(state, self.config.airstrike_min_gain)
        self.generated_actions += len(actions)
        return actions

    def _child(self, state: GameState, action: Action, root: Side,
               bonus: float) -> tuple:
        """The next state (dice never rolled) and the airstrike bonus so far."""
        if action.kind is ActionKind.AIRSTRIKE:
            gain = AIRSTRIKE_BONUS_WEIGHT * airstrike_net_gain(state, action)
            bonus += gain if state.side_to_move is root else -gain
        return rules.apply_action_expected(state, action), bonus

    # ------------------------------------------------ Q27: plain minimax

    def minimax(self, state: GameState, depth: int, ply: int, root: Side,
                bonus: float) -> tuple:
        """Look at every branch."""
        stop = self._visit(state, depth, ply, root, bonus)
        if stop is not None:
            return stop
        maximizing = state.side_to_move is root
        best = -math.inf if maximizing else math.inf
        best_line, best_terms = [], {}
        for action in self._actions(state):
            child, child_bonus = self._child(state, action, root, bonus)
            score, line, terms = self.minimax(child, depth - 1, ply + 1,
                                              root, child_bonus)
            if (score > best) if maximizing else (score < best):    # ties: keep first
                best, best_line, best_terms = score, [action] + line, terms
        return best, best_line, best_terms

    # ------------------------------------------------ Q28: alpha-beta

    def alphabeta(self, state: GameState, depth: int, alpha: float, beta: float,
                  ply: int, root: Side, bonus: float) -> tuple:
        """Minimax that skips branches which cannot change the result."""
        stop = self._visit(state, depth, ply, root, bonus)
        if stop is not None:
            return stop
        maximizing = state.side_to_move is root
        best = -math.inf if maximizing else math.inf
        best_line, best_terms = [], {}
        for action in self._actions(state):
            child, child_bonus = self._child(state, action, root, bonus)
            score, line, terms = self.alphabeta(child, depth - 1, alpha, beta,
                                                ply + 1, root, child_bonus)
            if (score > best) if maximizing else (score < best):    # ties: keep first
                best, best_line, best_terms = score, [action] + line, terms
            if maximizing:
                alpha = max(alpha, best)    # the most the root side can already force
            else:
                beta = min(beta, best)      # the least the opponent can already force
            if alpha >= beta:
                self.cutoffs += 1
                break
        return best, best_line, best_terms


def _run(state: GameState, config: SearchConfig,
         evaluator: Optional[Evaluator]) -> SearchResult:
    if state.result is not None:
        raise ValueError("cannot search a finished match")
    if not MIN_DEPTH <= config.depth <= MAX_DEPTH:
        raise ValueError(f"depth must be {MIN_DEPTH} to {MAX_DEPTH}")

    started = time.perf_counter_ns()
    search = _Search(config, evaluator or Evaluator())
    root = state.side_to_move                       # the maximizing side
    if config.use_alpha_beta:
        score, line, terms = search.alphabeta(state, config.depth, -math.inf,
                                              math.inf, 0, root, 0.0)
    else:
        score, line, terms = search.minimax(state, config.depth, 0, root, 0.0)
    return SearchResult(
        action=line[0], score=score, depth=config.depth, nodes=search.nodes,
        leaf_nodes=search.leaf_nodes, generated_actions=search.generated_actions,
        cutoffs=search.cutoffs, elapsed_ns=time.perf_counter_ns() - started,
        principal_variation=line, leaf_terms=terms)


def choose_action_minimax(state: GameState, config: SearchConfig = SearchConfig(),
                          evaluator: Optional[Evaluator] = None) -> SearchResult:
    """Choose with plain minimax."""
    return _run(state, replace(config, use_alpha_beta=False), evaluator)


def choose_action_alphabeta(state: GameState, config: SearchConfig = SearchConfig(),
                            evaluator: Optional[Evaluator] = None) -> SearchResult:
    """Choose with alpha-beta pruning."""
    return _run(state, replace(config, use_alpha_beta=True), evaluator)


def choose_action(state: GameState, depth: int,
                  cancel_event: Optional[threading.Event] = None) -> SearchResult:
    """What the game calls."""
    return choose_action_alphabeta(
        state, SearchConfig(depth=depth, cancel_event=cancel_event))


# ---------------------------------------------------------------- Q30

def _action_text(action: Action) -> str:
    if action.kind is ActionKind.PASS:
        return "Pass"
    cell = f"({action.target.row},{action.target.col})"
    words = {ActionKind.MOVE: "moves to", ActionKind.ATTACK: "attacks",
             ActionKind.AIRSTRIKE: "airstrikes", ActionKind.BURROW: "burrows to"}
    return f"{action.unit_id} {words[action.kind]} {cell}"


def explain(result: SearchResult) -> list[str]:
    """Short lines for the game's AI panel."""
    line = result.principal_variation
    reply = _action_text(line[1]) if len(line) > 1 else "none looked at"
    lines = [f"Chose: {_action_text(result.action)}",
             f"Expected reply: {reply}",
             f"Score {result.score:+.0f} at depth {result.depth}"]
    top = sorted(result.leaf_terms.items(), key=lambda item: abs(item[1]),
                 reverse=True)[:EXPLAIN_TOP_TERMS]
    if top:
        lines.append(", ".join(f"{name.title()} {value:+.0f}" for name, value in top))
    else:
        lines.append("This line ends the match")
    lines.append(f"{result.nodes} states, {result.cutoffs} cutoffs, "
                 f"{result.elapsed_ns / 1e9:.2f} s")
    return lines
