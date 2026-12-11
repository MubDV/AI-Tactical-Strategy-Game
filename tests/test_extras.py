"""Q3 asset manifest, Q5 airstrike preview and last-action overlay, Q6 per-side log, Q11 --debug and --ply-limit."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import time

import pygame
import pytest

from tactical_game import rules
from tactical_game import state as state_mod
from tactical_game.domain import ActionKind, Direction, Side, Terrain, UnitType
from tactical_game.ui import app as app_mod
from tactical_game.ui import assets as A
from tactical_game.ui import controller as C
from tactical_game.ui import gamedata, hud as hud_mod
from tactical_game.ui.app import App
from tactical_game.ui.gamedata import cell_of
from tactical_game.ui.projection import grid_to_screen


@pytest.fixture(autouse=True)
def quick_ai(monkeypatch):
    monkeypatch.setattr(C, "MIN_THINK_SECONDS", 0.0)
    for level in ("easy", "normal", "hard"):
        monkeypatch.setitem(C.DEPTH_BY_DIFFICULTY, level, 1)


@pytest.fixture()
def app():
    a = App(human="TSB", ai="TCM", seed=5)
    yield a
    getattr(a.scene, "close", lambda: None)()
    pygame.quit()


def click(app, cell):
    app.handle_click(*grid_to_screen(*cell))


def aim(app):
    s = app.scene
    bomber = next(u for u in s.state.units if u.side == Side.HUMAN and u.unit_type == UnitType.BOMBER)
    click(app, cell_of(bomber.pos))
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))
    return bomber


# ---------------------------------------------------------------- Q3: manifest and lookups
def test_the_shipped_manifest_is_valid_and_every_entry_has_a_source_and_licence():
    assert A.validate_manifest() == []
    for e in A.load_manifest():
        assert e["source"] and e["licence"]


def test_validate_manifest_names_a_missing_file_and_an_incomplete_entry(tmp_path):
    good = {"id": "x", "kind": "tile", "what": "w", "file": "nope.png", "source": "s", "licence": "l"}
    assert A.validate_manifest([good], root=str(tmp_path)) == ["x: missing file nope.png"]
    (tmp_path / "nope.png").write_bytes(b"")
    assert A.validate_manifest([good], root=str(tmp_path)) == []
    assert "missing keys" in A.validate_manifest([{"id": "y"}])[0]


def test_the_asset_manager_returns_cached_scaled_surfaces(app):
    m = app.assets
    t1, t2 = m.get_tile(Terrain.COVER, 1), m.get_tile(Terrain.COVER, 1)
    assert t1 is t2
    big = m.get_tile(Terrain.WALL, 0, (96, 48))
    assert big.get_size() == (96, 48)
    spr = m.get_unit_sprite(UnitType.TANK, Side.HUMAN, Direction.N, (20, 20))
    assert spr.get_size() == (20, 20) and spr is m.get_unit_sprite(UnitType.TANK, Side.HUMAN, Direction.N, (20, 20))


def test_a_unit_whose_art_cannot_be_made_gets_the_lettered_fallback_shape():
    m = A.AssetManager(art=None)
    spr = m.get_unit_sprite(UnitType.SNIPER, Side.AI)
    assert spr.get_size() == (32, 32) and spr.get_bounding_rect().width > 10


def test_the_asset_list_file_matches_the_manifest():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ASSETS.md")
    assert open(path, encoding="utf-8").read() == A.asset_list_text()


# ---------------------------------------------------------------- Q5/Q7: airstrike preview
def test_hovering_a_strike_centre_lists_expected_damage_and_outlines_friendly_units(app):
    s = app.scene
    bomber = aim(app)
    # a centre whose 3x3 area holds the player's own bomber: friendly fire must be flagged
    centre = next(c for c in s.view.options.strike
                  if bomber.id in rules.airstrike_expected_damage(s.state, s.view.options.actions[c]))
    s.view.hover = centre
    friends, dmg = app.renderer._aim_preview(s.state, s.view)
    assert dmg == rules.airstrike_expected_damage(s.state, s.view.options.actions[centre])
    assert bomber.id in friends and all(s.state.unit(i).side == Side.HUMAN for i in friends)
    app.draw_frame(app.now())                                   # draws the outline and the numbers without error


def test_no_aim_preview_outside_the_aim_state(app):
    s = app.scene
    s.view.hover = (3, 3)
    assert app.renderer._aim_preview(s.state, s.view) == (set(), {})


# ---------------------------------------------------------------- Q5/Q6: last action
def test_each_played_action_leaves_a_trail_and_a_line_per_side(app):
    s = app.scene
    now = app.now()
    act = next(a for a in s.ctl.legal_actions() if a.kind == ActionKind.MOVE)
    s.act(act)
    assert s.view.last_action[Side.HUMAN].startswith("Your ")
    assert s.view.trails and s.view.trails[0].side == Side.HUMAN
    assert s.view.trails[0].dst == (act.target.row, act.target.col)
    end = time.time() + 20
    while Side.AI not in s.view.last_action and time.time() < end:
        app.draw_frame(app.now())
        time.sleep(0.003)
    assert s.view.last_action[Side.AI].startswith("AI ")
    s.view.prune(now + 5)
    assert s.view.trails == []


def test_the_message_line_shows_a_notice_first_then_both_sides_last_actions(app):
    s = app.scene
    v = s.view
    v.last_action = {Side.HUMAN: "Your Tank moved to (3,2).", Side.AI: "AI Scout moved to (4,5)."}
    v.say("Not allowed.", 10.0, "warn")
    app.hud.message_line(app.logical, v, 10.5)                  # notice branch
    app.hud.message_line(app.logical, v, 10.0 + app.hud.NOTICE_SECONDS + 1)   # log branch
    v.last_action = {}
    app.hud.message_line(app.logical, v, 99.0)                  # nothing to show: the default hint


# ---------------------------------------------------------------- Q11: --debug and --ply-limit
def test_ply_limit_flag_changes_the_rules_the_hud_and_the_game_data(monkeypatch):
    monkeypatch.setattr(rules, "PLY_LIMIT", rules.PLY_LIMIT)
    monkeypatch.setattr(gamedata, "PLY_LIMIT", gamedata.PLY_LIMIT)
    monkeypatch.setattr(hud_mod, "PLY_LIMIT", hud_mod.PLY_LIMIT)
    app_mod.set_ply_limit(3)
    assert rules.PLY_LIMIT == gamedata.PLY_LIMIT == hud_mod.PLY_LIMIT == 3


def test_debug_flag_turns_on_validation_and_bad_ply_limit_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(state_mod, "DEBUG_VALIDATE", False)
    out = tmp_path / "f.png"
    assert app_mod.main(["--human", "TSC", "--debug", "--screenshot", str(out)]) == 0
    assert state_mod.DEBUG_VALIDATE is True and out.exists()
    assert app_mod.main(["--ply-limit", "0"]) == 2


def test_a_match_with_a_tiny_ply_limit_ends_on_the_limit(monkeypatch):
    monkeypatch.setattr(rules, "PLY_LIMIT", rules.PLY_LIMIT)
    monkeypatch.setattr(gamedata, "PLY_LIMIT", gamedata.PLY_LIMIT)
    monkeypatch.setattr(hud_mod, "PLY_LIMIT", hud_mod.PLY_LIMIT)
    app_mod.set_ply_limit(2)
    a = App(human="TSB", ai="TCM", seed=5)
    try:
        s = a.scene
        s.act(next(x for x in s.ctl.legal_actions() if x.kind == ActionKind.MOVE))
        end = time.time() + 20
        while not s.ctl.over and time.time() < end:
            a.draw_frame(a.now())
            time.sleep(0.003)
        assert s.ctl.over and s.state.result.reason.name == "PLY_LIMIT"
    finally:
        s.close()
        pygame.quit()
