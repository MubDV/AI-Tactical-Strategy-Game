"""The gear's menu: resume, restart and exit to the main menu."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from tactical_game.ui import pause_menu
from tactical_game.ui.app import App
from tactical_game.ui.menu_scene import MenuScene


@pytest.fixture()
def app():
    a = App(human="TSB", ai="TCM")
    a.draw_frame(1.0)
    yield a
    pygame.quit()


def click(app, key):
    rect = next(r for k, _, r in pause_menu.button_rects() if k == key)
    app.handle_click(*rect.center)


def open_menu(app):
    app.handle_click(*pause_menu.GEAR_RECT.center)
    app.draw_frame(1.1)
    assert app.scene.paused


def test_the_gear_opens_the_menu_and_resume_closes_it(app):
    scene = app.scene
    open_menu(app)
    click(app, "resume")
    assert not scene.paused and app.scene is scene


def test_game_keys_are_ignored_while_open_and_escape_closes(app):
    open_menu(app)
    rig_hidden = app.scene.rig.hud_hidden
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h, unicode="h", mod=0))
    assert app.scene.rig.hud_hidden == rig_hidden and app.scene.paused
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, unicode="", mod=0))
    assert not app.scene.paused


def test_restart_gives_a_fresh_match(app):
    old = app.scene.ctl
    open_menu(app)
    click(app, "restart")
    assert app.scene.ctl is not old and not app.scene.paused and app.scene.state.ply == 0


def test_exit_goes_to_the_main_menu(app):
    open_menu(app)
    click(app, "menu")
    assert isinstance(app.scene, MenuScene)
