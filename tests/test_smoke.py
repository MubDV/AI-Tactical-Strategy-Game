"""Headless smoke tests: the UI builds on the real domain, draws both scenes, and the selection and lineup flow behave."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from tactical_game.domain import Position, Side, Terrain, UnitType
from tactical_game.state import initial_state
from tactical_game.ui import constants as K
from tactical_game.ui.app import App, parse_lineup
from tactical_game.ui.gamedata import cell_of, terrain_at
from tactical_game.ui.lineup_scene import LineupScene
from tactical_game.ui.match_scene import MatchScene
from tactical_game.ui.projection import grid_to_screen


@pytest.fixture()
def app():
    """An app that starts straight in a match (Tank, Sniper, Bomber vs Tank, Scout, Miner)."""
    a = App(human="TSB", ai="TCM")
    yield a
    pygame.quit()


@pytest.fixture()
def lineup_app():
    a = App()
    yield a
    pygame.quit()


def click_cell(app, cell):
    app.handle_click(*grid_to_screen(*cell))


def test_frame_draws_and_the_logical_surface_has_the_right_size(app):
    app.draw_frame(1.0)
    assert app.logical.get_size() == (K.LOGICAL_W, K.LOGICAL_H)
    # a 3D picture sits behind the HUD, at twice the logical size, and it is not blank where the board is
    assert app.world_surface is not None and app.world_surface.get_size() == (K.LOGICAL_W * K.WORLD_SCALE, K.LOGICAL_H * K.WORLD_SCALE)
    x, y = grid_to_screen(4, 4)
    px = app.world_surface.get_at((int(x * K.WORLD_SCALE), int(y * K.WORLD_SCALE)))[:3]
    assert px != app.art.bg_plain.get_at((int(x), int(y)))[:3] and px[1] > px[0]            # lawn green


def test_match_state_is_the_real_initial_state_with_six_units_in_the_spawn_slots(app):
    s = app.scene.state
    assert s.ply == 0 and s.side_to_move == Side.HUMAN
    assert {u.id: cell_of(u.pos) for u in s.units} == {
        "H1": (3, 1), "H2": (5, 0), "H3": (4, 0), "A1": (4, 6), "A2": (2, 7), "A3": (3, 7)}
    assert {u.hp for u in s.units if u.unit_type == UnitType.TANK} == {12}
    assert terrain_at((4, 1)) == Terrain.COVER and terrain_at((2, 2)) == Terrain.WALL


@pytest.mark.parametrize("bad", ["TT", "TSX", "TST1", ""])
def test_bad_lineups_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_lineup(bad)


def test_selecting_a_unit_lights_up_its_real_reachable_cells(app):
    click_cell(app, (3, 1))
    m = app.scene
    assert m.view.selected == "H1" and m.view.options is not None
    assert (3, 2) in m.view.options.moves
    assert (2, 2) not in m.view.options.moves            # wall
    assert (3, 1) not in m.view.options.moves            # own cell


def test_walls_and_units_are_not_reachable(app):
    click_cell(app, (5, 0))                              # Sniper, move 2
    moves = set(app.scene.view.options.moves)
    assert (4, 0) not in moves and (3, 1) not in moves   # occupied by friends
    assert (5, 2) not in moves                           # wall
    assert (5, 1) in moves


def test_a_click_on_a_highlighted_move_plays_exactly_the_rules_engine_action(app):
    from tactical_game import rules
    from tactical_game.domain import Action
    before = app.scene.state
    click_cell(app, (3, 1))
    click_cell(app, (3, 2))                              # a highlighted move: the UI hands it to the rules, which apply it
    expected = rules.apply_action(before, Action.move("H1", Position(3, 2)))
    assert app.scene.state == expected
    assert app.scene.state.ply == 1 and app.scene.state.side_to_move == Side.AI


def test_right_click_and_escape_cancel_selection(app):
    click_cell(app, (3, 1))
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert app.scene.view.selected is None
    click_cell(app, (3, 1))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(5, 5)))
    assert app.scene.view.selected is None


def test_number_keys_select_units_and_restart_resets(app):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_2))
    assert app.scene.view.selected == "H2"
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
    assert app.scene.view.selected is None
    assert app.scene.state == initial_state(app.scene.human_lineup, app.scene.ai_lineup, app.scene.seed)


def test_window_resize_keeps_clicks_on_the_right_cell(app):
    app.window = pygame.display.set_mode((1920, 1000), pygame.RESIZABLE)
    app.update_viewport()
    vp = app.viewport
    lx, ly = grid_to_screen(3, 1)
    wx, wy = lx * vp.scale + vp.x, ly * vp.scale + vp.y
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(wx, wy), rel=(0, 0), buttons=(0, 0, 0)))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(wx, wy)))
    assert app.scene.view.selected == "H1"


def test_screenshot_writes_a_png(app, tmp_path):
    out = tmp_path / "shot.png"
    app.screenshot(str(out), frames=3)
    assert out.exists() and out.stat().st_size > 5000


# ---------------------------------------------------------------- Q4: the lineup scene
def press(app, key, unicode=""):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode=unicode))


def test_the_app_opens_on_the_lineup_screen_and_it_draws(lineup_app):
    assert isinstance(lineup_app.scene, LineupScene)
    lineup_app.draw_frame(1.0)
    assert lineup_app.logical.get_size() == (K.LOGICAL_W, K.LOGICAL_H)


def test_picking_three_units_in_click_order_and_starting_the_match(lineup_app):
    sc = lineup_app.scene
    for key in (pygame.K_4, pygame.K_1, pygame.K_5):                  # Bomber, Tank, Miner
        press(lineup_app, key)
    assert sc.picks == [UnitType.BOMBER, UnitType.TANK, UnitType.MINER] and sc.ready
    press(lineup_app, pygame.K_RETURN)
    assert isinstance(lineup_app.scene, MatchScene)
    units = {u.id: u.unit_type for u in lineup_app.scene.state.units}
    assert [units["H1"], units["H2"], units["H3"]] == [UnitType.BOMBER, UnitType.TANK, UnitType.MINER]


def test_a_fourth_pick_is_refused_and_a_picked_card_toggles_off(lineup_app):
    sc = lineup_app.scene
    for key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
        press(lineup_app, key)
    assert len(sc.picks) == 3 and UnitType.BOMBER not in sc.picks
    press(lineup_app, pygame.K_2)
    assert sc.picks == [UnitType.TANK, UnitType.SCOUT]


def test_start_does_nothing_until_three_are_picked(lineup_app):
    press(lineup_app, pygame.K_1)
    press(lineup_app, pygame.K_RETURN)
    assert isinstance(lineup_app.scene, LineupScene)


def test_clicking_cards_and_the_start_button_works_with_the_mouse(lineup_app):
    from tactical_game.ui.lineup_scene import RECT_START
    sc = lineup_app.scene
    for rect in sc.card_rects[:3]:
        lineup_app.handle_click(*rect.center)
    assert len(sc.picks) == 3
    lineup_app.handle_click(*RECT_START.center)
    assert isinstance(lineup_app.scene, MatchScene)


def test_seed_typing_sets_the_ai_team_and_the_seed_of_the_match(lineup_app):
    from tactical_game.state import ai_lineup
    from tactical_game.ui.lineup_scene import RECT_SEED_FIELD
    sc = lineup_app.scene
    assert sc.ai_team() == ai_lineup(None)                           # no seed: the default AI team
    lineup_app.handle_click(*RECT_SEED_FIELD.center)
    for ch in "42x":
        press(lineup_app, getattr(pygame, f"K_{ch}"), ch)             # the letter is ignored
    assert sc.seed_text == "42" and sc.seed == 42
    assert sc.ai_team() == ai_lineup(42)
    press(lineup_app, pygame.K_BACKSPACE)
    assert sc.seed_text == "4"
    for key in (pygame.K_1, pygame.K_2, pygame.K_3):                  # digits go to the seed while it is focused
        press(lineup_app, key, chr(key))
    assert sc.picks == []
    sc.seed_focus = False
    for key in (pygame.K_1, pygame.K_2, pygame.K_3):
        press(lineup_app, key)
    press(lineup_app, pygame.K_RETURN)
    assert lineup_app.scene.seed == 4123


def test_difficulty_is_chosen_and_passed_to_the_match(lineup_app):
    sc = lineup_app.scene
    lineup_app.handle_click(*sc.diff_rects[2].center)
    assert sc.difficulty == "hard"
    for key in (pygame.K_1, pygame.K_2, pygame.K_3):
        press(lineup_app, key)
    press(lineup_app, pygame.K_RETURN)
    assert lineup_app.scene.difficulty == "hard"


def test_right_click_removes_the_last_pick(lineup_app):
    for key in (pygame.K_1, pygame.K_2):
        press(lineup_app, key)
    lineup_app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(5, 5)))
    assert lineup_app.scene.picks == [UnitType.TANK]


# ---------------------------------------------------------------- the view change (diamond <-> front)
def run_frames(app, seconds, start=1.0):
    n = int(seconds * 60) + 2
    for i in range(n):
        app.draw_frame(start + i / 60)
    return start + n / 60


def test_photo_button_exists_and_the_v_key_toggles_the_target(app):
    assert any(b.key == "photo" for b in app.hud.buttons(app.scene.state, app.scene.view))
    assert not app.scene.photo.at_front
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v, mod=0, unicode="v"))
    assert app.scene.photo.at_front
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v, mod=0, unicode="v"))
    assert not app.scene.photo.at_front


def test_the_camera_glides_to_the_front_view_and_back(app):
    from tactical_game.ui import projection
    app.draw_frame(1.0)
    app.scene.toggle_view()
    seen = set()
    t = 1.0
    for i in range(int(K.VIEW_SECONDS * 60) + 60):
        t += 1 / 60
        app.draw_frame(t)
        seen.add(round(projection.CAM.pitch, 2))
    assert projection.CAM.is_front and len(seen) > 10                     # it passed through many in-between angles
    app.scene.toggle_view()
    for i in range(int(K.VIEW_SECONDS * 60) + 60):
        t += 1 / 60
        app.draw_frame(t)
    assert not projection.CAM.is_front


def test_clicks_pick_the_right_cell_in_the_front_view(app):
    app.scene.toggle_view()
    run_frames(app, 2.5)
    cx, cy = grid_to_screen(3, 1)
    app.handle_click(cx, cy)
    assert app.scene.view.selected == "H1"
    target = sorted(app.scene.view.options.moves)[0]
    app.handle_click(*grid_to_screen(*target))
    assert app.scene.view.selected is None or app.scene.state.unit("H1").pos == Position(3, 1)   # the UI does not move units itself


def test_a_unit_can_be_clicked_on_its_body_not_only_its_feet(app):
    app.draw_frame(1.0)
    box = app.renderer.unit_boxes["H1"]
    x, y = (box[0] + box[2]) / 2, box[1] + (box[3] - box[1]) * 0.25          # the upper body
    assert app.scene.pick_cell(x, y) == cell_of(app.scene.state.unit("H1").pos)
    app.handle_click(x, y)
    assert app.scene.view.selected == "H1"


def test_front_view_draws_every_kind_of_thing_without_errors(app):
    app.scene.toggle_view()
    t = run_frames(app, 2.0)
    app.scene.select("H1")
    for i in range(10):
        app.draw_frame(t + i / 60)
    app.scene.view.slides["H2"] = __import__("tactical_game.ui.view", fromlist=["Slide"]).Slide([(5, 0), (5, 1)], t, 0.3)
    for i in range(30):
        app.draw_frame(t + 1 + i / 60)
    assert app.logical.get_size() == (K.LOGICAL_W, K.LOGICAL_H)


def test_front_view_screenshot_flag_writes_a_png(tmp_path):
    from tactical_game.ui.app import main
    out = tmp_path / "front.png"
    assert main(["--view", "front", "--screenshot", str(out)]) == 0
    assert out.exists() and out.stat().st_size > 1000
    pygame.quit()
