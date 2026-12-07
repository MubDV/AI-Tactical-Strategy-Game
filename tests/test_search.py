"""Search tests (Q33). Run from the project folder: python -m pytest"""

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tactical_game import rules
from tactical_game.domain import (Action, ActionKind, GameResult, Position, Reason,
                                  SearchCancelled, Side)
from tactical_game.ai.benchmark import (build_scenarios, plot_benchmark,
                                        random_playout_states, run_benchmark,
                                        save_results)
from tactical_game.ai.selfplay import run_selfplay, save_selfplay, tune_weights
from tactical_game.ai.evaluation import (TERMINAL_WIN_SCORE, Evaluator,
                                         max_heuristic_bound, terminal_score)
from tactical_game.ai.search import (AIRSTRIKE_MIN_GAIN, MAX_DEPTH, airstrike_net_gain, SearchConfig, candidate_actions,
                                     choose_action, choose_action_alphabeta,
                                     choose_action_minimax, explain)
from ai_helpers import A, BOMBER, SCOUT, SNIPER, TANK, unit

STATES = random_playout_states(20, seed=3)


def assert_same(state, depth):
    slow = choose_action_minimax(state, SearchConfig(depth=depth))
    fast = choose_action_alphabeta(state, SearchConfig(depth=depth))
    assert (fast.action, fast.score) == (slow.action, slow.score)
    assert fast.nodes <= slow.nodes


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("state", STATES)
def test_alphabeta_matches_minimax(state, depth):
    assert_same(state, depth)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_alphabeta_matches_minimax_with_airstrike(depth):
    state = build_scenarios()["airstrike_available"]
    assert any(a.kind is ActionKind.AIRSTRIKE for a in candidate_actions(state))
    assert_same(state, depth)


def test_terminal_scores_beat_any_estimate():
    assert max_heuristic_bound() < TERMINAL_WIN_SCORE - MAX_DEPTH


def test_evaluation_is_bounded_and_symmetric():
    evaluator, bound = Evaluator(), max_heuristic_bound()
    for state in random_playout_states(300, seed=5, max_plies=150):
        score = evaluator.evaluate(state, Side.HUMAN)
        assert score == -evaluator.evaluate(state, Side.AI)
        assert abs(score) <= bound


@pytest.mark.parametrize("state", STATES)
def test_action_is_legal_and_state_unchanged(state):
    before = hash(state)
    result = choose_action(state, 2)
    assert rules.is_legal(state, result.action)
    assert hash(state) == before


def test_search_never_rolls_the_dice(monkeypatch):
    def forbidden(*args):
        raise AssertionError("search must use apply_action_expected")
    state = build_scenarios()["airstrike_available"]
    monkeypatch.setattr(rules, "apply_action", forbidden)
    choose_action(state, 2)


def test_cancel_event_stops_the_search():
    event = threading.Event()
    event.set()
    with pytest.raises(SearchCancelled):
        choose_action(STATES[0], 3, event)


def test_explanation_lines_are_short():
    lines = explain(choose_action(build_scenarios()["mid_game"], 2))
    assert lines and all(len(line) <= 60 for line in lines)


# ------------------------------------------- positions with an obvious move
# (Supporting Document 6.10)

def position(*units, **extra):
    """A hand-made position with the AI to move."""
    return rules.make_state(units=list(units), side_to_move=A, **extra)


def test_takes_the_winning_capture():
    # The AI scout has held the human base twice; one more action wins.
    state = position(unit("H1", TANK, 0, 0), unit("A1", SCOUT, 4, 1),
                     unit("A2", SNIPER, 7, 7), points=(0, 2),
                     capture_progress=(0, 2))
    result = choose_action(state, 2)
    assert rules.apply_action(state, result.action).result.winner is Side.AI


def test_kills_the_almost_dead_unit():
    state = position(unit("H1", SNIPER, 3, 4, hp=1), unit("H2", TANK, 0, 0),
                     unit("A1", SCOUT, 3, 3))
    assert choose_action(state, 2).action == Action.attack("A1", Position(3, 4))


def test_steps_out_of_the_tank_line():
    # The human tank faces east and can hit the AI scout two cells ahead.
    state = position(unit("H1", TANK, 3, 0), unit("A1", SCOUT, 3, 2),
                     unit("A2", SNIPER, 7, 7))
    assert "A1" in rules.threatened_units(state, Side.AI)
    after = rules.apply_action(state, choose_action(state, 2).action)
    assert "A1" not in rules.threatened_units(after, Side.AI)


def test_does_not_airstrike_its_own_cluster():
    state = position(unit("H1", SCOUT, 4, 4), unit("H2", TANK, 0, 0),
                     unit("A1", BOMBER, 3, 5), unit("A2", SCOUT, 3, 3),
                     unit("A3", TANK, 3, 4))
    own_cluster = Action.airstrike("A1", Position(3, 4))     # 3 friends, 1 enemy
    assert rules.is_legal(state, own_cluster)
    assert own_cluster not in candidate_actions(state)
    assert choose_action(state, 2).action != own_cluster


class CancelAfter:
    """Behaves like a cancel event that gets set while the search is running."""

    def __init__(self, checks):
        self.left = checks

    def is_set(self):
        self.left -= 1
        return self.left < 0


def test_cancel_during_the_search_stops_it_at_once():
    event = CancelAfter(50)
    with pytest.raises(SearchCancelled):
        choose_action(STATES[0], 3, event)
    assert event.left == -1          # no further positions were visited


# ------------------------------------------- Q24, Q25, Q29

def finished(winner):
    """Anything with a .result is enough for terminal_score."""
    return SimpleNamespace(result=GameResult(winner, Reason.POINTS))


def test_faster_wins_and_slower_losses_are_preferred():
    assert terminal_score(finished(A), 1, A) > terminal_score(finished(A), 3, A)
    assert terminal_score(finished(Side.HUMAN), 3, A) > terminal_score(finished(Side.HUMAN), 1, A)
    assert terminal_score(finished(None), 2, A) == 0


def test_finished_match_and_bad_depth_are_refused():
    over = replace(STATES[0], result=GameResult(None, Reason.PLY_LIMIT))
    with pytest.raises(ValueError):
        choose_action(over, 2)
    with pytest.raises(ValueError):
        choose_action(STATES[0], MAX_DEPTH + 1)


def airstrike_states(count):
    """Playout positions where the side to move has a worthwhile airstrike."""
    found = [s for s in random_playout_states(1500, seed=9, max_plies=40)
             if any(a.kind is ActionKind.AIRSTRIKE for a in candidate_actions(s))]
    assert len(found) >= count
    return found[:count]


def test_alphabeta_matches_minimax_on_more_airstrike_positions():
    for state in airstrike_states(5):
        assert_same(state, 2)


# ------------------------------------------- Q30, Q31, Q32

def test_explanation_names_move_reply_and_terms():
    for state in STATES:
        result = choose_action(state, 2)
        lines = explain(result)
        assert lines[0].startswith("Chose:") and lines[1].startswith("Expected reply:")
        assert result.principal_variation[0] == result.action
        assert all(len(line) <= 60 for line in lines)


def test_benchmark_writes_csv_files_and_chart(tmp_path):
    scenarios = build_scenarios(include_late_game=True)
    rows = run_benchmark(scenarios, depths=(1, 2), repetitions=2)
    assert len(rows) == len(scenarios) * 2 * 2 * 2   # depths, algorithms, repetitions
    paths = save_results(rows, tmp_path)
    assert paths["raw"].exists() and paths["summary"].exists()
    plot_benchmark(paths["raw"], tmp_path / "chart.png")
    assert (tmp_path / "chart.png").exists()


def test_selfplay_ends_and_is_reproducible(tmp_path):
    first = run_selfplay(games=2, depth=1, seed=4)
    assert first == run_selfplay(games=2, depth=1, seed=4)
    assert {r.first_side for r in first} == {"HUMAN", "AI"}
    paths = save_selfplay(first, tmp_path)
    assert paths["games"].exists() and paths["summary"].exists()


def test_tuning_logs_every_trial(tmp_path):
    log_path = tmp_path / "tuning.csv"
    _, log = tune_weights(games=2, depth=1, log_path=log_path)
    assert len(log) > 0
    assert len(log_path.read_text().splitlines()) == len(log) + 1
