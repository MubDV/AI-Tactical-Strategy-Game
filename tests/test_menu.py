"""The loading screen and main menu: what they draw, how they hand over to the lineup, and that the logo ships."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from tactical_game.ui.app import App
from tactical_game.ui.lineup_scene import LineupScene
from tactical_game.ui.menu_scene import HIT, LOAD_SECONDS, RECT_PLAY, RECT_QUIT, LoadingScene, MenuScene


@pytest.fixture()
def app():
    a = App()
    yield a
    pygame.quit()


def frame(app, now):
    app.draw_frame(now)
    return app.compose(1)


def test_the_loading_screen_hands_over_to_the_menu_when_the_bar_is_full(app):
    app.change_scene(LoadingScene(app))
    frame(app, 10.0)
    assert app.scene.logo.image is not None
    frame(app, 10.0 + LOAD_SECONDS + 0.2)
    assert isinstance(app.scene, MenuScene)


def test_a_click_skips_the_loading_screen(app):
    app.change_scene(LoadingScene(app))
    frame(app, 1.0)
    app.handle_click(5, 5)
    assert isinstance(app.scene, MenuScene)


def test_the_menu_animates_in_and_play_opens_the_lineup(app):
    app.change_scene(MenuScene(app))
    for t in (1.0, 1.0 + HIT / 2, 1.0 + HIT + 0.1, 4.0):
        frame(app, t)
    assert app.world_surface is not None
    app.handle_click(*RECT_PLAY.center)
    assert isinstance(app.scene, LineupScene)


def test_an_early_click_only_skips_the_drop_and_quit_stops_the_app(app):
    app.change_scene(MenuScene(app))
    frame(app, 1.0)
    app.handle_click(*RECT_QUIT.center)
    assert app.running and isinstance(app.scene, MenuScene)
    frame(app, 1.1)
    app.handle_click(*RECT_QUIT.center)
    assert not app.running
