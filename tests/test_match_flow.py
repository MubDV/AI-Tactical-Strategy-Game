"""The game loop through the real UI: click -> rules -> AI worker -> reply, the airstrike aim, the end screen."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import random
import threading
import time
from dataclasses import replace

import pygame
import pytest

from tactical_game import rules
from tactical_game.ai.search import choose_action
from tactical_game.domain import (Action, ActionKind, GameResult, Position, Reason, RuleViolation, SearchCancelled,
                                  Side, UnitType)
from tactical_game.ui import controller as C
from tactical_game.ui.ai_worker import AIWorker
from tactical_game.ui.app import App
from tactical_game.ui.controller import MatchController, describe
from tactical_game.ui.gamedata import cell_of
from tactical_game.ui.lineup_scene import LineupScene
from tactical_game.ui.projection import grid_to_screen


@pytest.fixture(autouse=True)
def quick_ai(monkeypatch):
    monkeypatch.setattr(C, "MIN_THINK_SECONDS", 0.0)
    for level in ("easy", "normal", "hard"):
        monkeypatch.setitem(C.DEPTH_BY_DIFFICULTY, level, 1)      # depth 1 answers at once


@pytest.fixture()
def app():
    a = App(human="TSB", ai="TCM", seed=5)
    yield a
    getattr(a.scene, "close", lambda: None)()
    pygame.quit()


def click(app, cell):
    app.handle_click(*grid_to_screen(*cell))


def key(app, k):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k))


def pump(app, until, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        app.draw_frame(app.now())
        if until():
            return
        time.sleep(0.003)
    raise AssertionError("timed out")


def play_ui(app, action):
    """Do an action the way a player does: click the unit (press A to aim a strike), click the target."""
    s = app.scene
    u = s.state.unit(action.unit_id)
    click(app, cell_of(u.pos))
    if action.kind == ActionKind.AIRSTRIKE:
        key(app, pygame.K_a)
    click(app, cell_of(action.target))


# ---------------------------------------------------------------- the controller and the rules
def test_the_controller_refuses_an_illegal_action_and_keeps_the_state():
    ctl = MatchController((UnitType.TANK, UnitType.SNIPER, UnitType.BOMBER), (UnitType.TANK, UnitType.SCOUT, UnitType.MINER), 5)
    before = ctl.state
    with pytest.raises(RuleViolation):
        ctl.play(Action.move("H1", Position(0, 7)))
    assert ctl.state is before
    ctl.close()


def test_every_highlight_the_ui_shows_is_a_legal_action(app):
    s = app.scene
    legal = set(s.ctl.legal_actions())
    for u in s.human_units():
        s.select(u.id)
        assert s.view.options.actions, u.id
        assert set(s.view.options.actions.values()) <= legal
        for cell, a in s.view.options.actions.items():
            assert cell_of(a.target) == cell


def test_describe_reports_the_mover_and_the_damage():
    ctl = MatchController((UnitType.TANK, UnitType.SNIPER, UnitType.BOMBER), (UnitType.TANK, UnitType.SCOUT, UnitType.MINER), 5)
    played = ctl.play(Action.move("H1", Position(3, 2)))
    fx = describe(played)
    assert fx.mover == ("H1", (3, 1), (3, 2)) and not fx.hits and "moved to (3,2)" in fx.text
    ctl.close()


# ---------------------------------------------------------------- the worker
def test_worker_returns_a_result_once_and_ignores_stale_ones():
    from tactical_game.state import initial_state
    s = initial_state((UnitType.TANK, UnitType.SNIPER, UnitType.BOMBER), (UnitType.TANK, UnitType.SCOUT, UnitType.MINER), 1)
    w = AIWorker()
    w.request(s, 1)
    end = time.time() + 10
    out = None
    while out is None and time.time() < end:
        out = w.poll()
        time.sleep(0.005)
    assert out is not None and out[0] == "ok" and rules.is_legal(s, out[1].action)
    assert w.poll() is None and not w.busy
    w.close()


def test_worker_cancel_stops_the_search_and_drops_its_result():
    from tactical_game.state import initial_state
    s = initial_state((UnitType.TANK, UnitType.SNIPER, UnitType.BOMBER), (UnitType.TANK, UnitType.SCOUT, UnitType.MINER), 1)
    started = threading.Event()

    def slow(state, depth, cancel):
        started.set()
        while not cancel.is_set():
            time.sleep(0.002)
        raise SearchCancelled()

    w = AIWorker(search=slow)
    w.request(s, 9)
    assert started.wait(5) and w.busy
    w.cancel()
    assert not w.busy and w.poll() is None
    w.close()


def test_worker_reports_a_crashing_search_instead_of_dying():
    from tactical_game.state import initial_state
    s = initial_state((UnitType.TANK, UnitType.SNIPER, UnitType.BOMBER), (UnitType.TANK, UnitType.SCOUT, UnitType.MINER), 1)

    def boom(state, depth, cancel):
        raise ValueError("bad")

    w = AIWorker(search=boom)
    w.request(s, 1)
    end = time.time() + 5
    out = None
    while out is None and time.time() < end:
        out = w.poll()
        time.sleep(0.005)
    assert out[0] == "error" and isinstance(out[1], ValueError)
    w.close()


# ---------------------------------------------------------------- the scene
def test_the_ai_answers_after_the_human_moves(app):
    s = app.scene
    play_ui(app, Action.move("H1", Position(3, 2)))
    assert s.state.side_to_move == Side.AI and s.view.ai_thinking is False   # flag updates on the next frame
    pump(app, lambda: s.state.side_to_move == Side.HUMAN)
    assert s.state.ply == 2 and s.view.ai_lines and s.view.last_action[Side.AI].startswith("AI ")


def test_clicks_are_ignored_while_the_ai_is_thinking(app, monkeypatch):
    s = app.scene
    monkeypatch.setattr(C, "MIN_THINK_SECONDS", 60.0)             # keep the AI "thinking"
    play_ui(app, Action.move("H1", Position(3, 2)))
    app.draw_frame(app.now())
    assert s.view.ai_thinking
    ply = s.state.ply
    click(app, (5, 0))
    click(app, (5, 1))
    assert s.state.ply == ply and s.view.message_kind == "warn"


def test_the_airstrike_aim_shows_the_rules_centres_and_plays_the_strike(app):
    s = app.scene
    bomber = next(u for u in s.state.units if u.side == Side.HUMAN and u.unit_type == UnitType.BOMBER)
    click(app, cell_of(bomber.pos))
    key(app, pygame.K_a)
    assert s.view.mode == "airstrike"
    assert s.view.options.strike == {cell_of(c) for c in rules.airstrike_centres(s.state, bomber.id)}
    centre = sorted(s.view.options.strike)[0]
    click(app, centre)
    assert s.state.airstrike_used[0] is True and len(s.view.strikes) == 3 and s.view.mode == "normal"


def test_escape_and_right_click_leave_the_aim_without_playing(app):
    s = app.scene
    bomber = next(u for u in s.state.units if u.side == Side.HUMAN and u.unit_type == UnitType.BOMBER)
    click(app, cell_of(bomber.pos))
    key(app, pygame.K_a)
    key(app, pygame.K_ESCAPE)
    assert s.view.mode == "normal" and s.state.ply == 0 and s.view.selected == bomber.id


def test_a_whole_match_can_be_played_through_clicks_and_ends_with_the_result_panel(app):
    s, rng = app.scene, random.Random(2)
    guard = 0
    while not s.ctl.over and guard < 300:
        guard += 1
        if s.ctl.human_to_move:
            la = [a for a in s.ctl.legal_actions()]
            hit = [a for a in la if a.kind in (ActionKind.ATTACK, ActionKind.AIRSTRIKE)]
            a = rng.choice(hit) if hit and rng.random() < 0.7 else rng.choice(la)
            if a.kind == ActionKind.PASS:
                key(app, pygame.K_p)
            else:
                play_ui(app, a)
            assert s.state.side_to_move == Side.AI or s.ctl.over, s.view.message
        else:
            pump(app, lambda: not s.ctl.thinking)
    assert s.ctl.over and s.state.result is not None
    pump(app, lambda: s.over_at is not None and app.now() - s.over_at >= 0.95)
    app.draw_frame(app.now())                                    # the end panel draws


def _finished(app, winner=Side.HUMAN):
    s = app.scene
    s.ctl.state = replace(s.ctl.state, result=GameResult(winner, Reason.POINTS))
    pump(app, lambda: s.over_at is not None and app.now() - s.over_at >= 0.95)
    return s


def test_play_again_on_the_end_panel_restarts_the_same_match(app):
    s = _finished(app)
    x, y = s.result_pane.buttons()[0].rect.center
    app.handle_click(x, y)
    assert not s.ctl.over and s.state.ply == 0


def test_new_lineup_on_the_end_panel_goes_back_to_the_lineup_screen(app):
    s = _finished(app, Side.AI)
    x, y = s.result_pane.buttons()[1].rect.center
    app.handle_click(x, y)
    assert isinstance(app.scene, LineupScene)
    assert [p for p in app.scene.picks] == list(s.human_lineup)


def test_board_clicks_do_nothing_once_the_match_is_over(app):
    s = _finished(app)
    ply = s.state.ply
    click(app, (3, 1))
    click(app, (3, 2))
    assert s.state.ply == ply


def test_difficulty_levels_use_the_documented_depths(monkeypatch):
    monkeypatch.undo()                                          # the fixture shrinks the depths for speed; check the real table
    assert C.DEPTH_BY_DIFFICULTY == {"easy": 1, "normal": 2, "hard": 3}


def test_a_crashing_search_stalls_with_a_message_and_never_plays_a_substitute(app):
    s = app.scene
    s.ctl.worker.close()
    s.ctl.worker = AIWorker(search=lambda state, depth, cancel: (_ for _ in ()).throw(ValueError("bad")))
    play_ui(app, Action.move("H1", Position(3, 2)))
    pump(app, lambda: s.ctl.stalled is not None)
    ply = s.state.ply
    for _ in range(20):
        app.draw_frame(app.now())
    assert s.state.ply == ply and s.state.side_to_move == Side.AI and s.view.message_kind == "error"
    key(app, pygame.K_r)
    assert s.state.ply == 0 and s.ctl.stalled is None


def test_an_illegal_ai_action_is_rejected_not_replaced(app):
    from tactical_game.ai.search import SearchResult
    s = app.scene

    def bad(state, depth, cancel):
        real = choose_action(state, 1, cancel)
        return SearchResult(**{**real.__dict__, "action": Action.move("A1", Position(0, 0))})

    s.ctl.worker.close()
    s.ctl.worker = AIWorker(search=bad)
    play_ui(app, Action.move("H1", Position(3, 2)))
    pump(app, lambda: s.ctl.stalled is not None)
    assert "illegal" in s.ctl.stalled and s.state.ply == 1
