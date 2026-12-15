"""The options screen: reachable from the main menu, changes the graphics quality, and says so when the CPU renderer is on."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from tactical_game.ui.app import App
from tactical_game.ui.menu_scene import HIT, RECT_OPTIONS, RECT_PLAY, RECT_QUIT, MenuScene
from tactical_game.ui.options_scene import RECT_BACK, SEG_RECTS, OptionsScene


def pretend_gpu(renderer):
    """Give the CPU renderer the quality API the graphics-card renderer has (only the options screen uses it)."""
    renderer.gpu, renderer.quality, renderer.triangles = True, "high", 2_860_000

    def set_quality(name):
        renderer.quality = name
        return name
    renderer.set_quality = set_quality


@pytest.fixture()
def app():
    a = App()
    yield a
    pygame.quit()


def frame(app, now):
    app.draw_frame(now)
    return app.compose(1)


def open_options(app):
    app.change_scene(MenuScene(app))
    frame(app, 1.0)
    frame(app, 4.0)
    menu = app.scene
    app.handle_click(*RECT_OPTIONS.center)
    assert isinstance(app.scene, OptionsScene)
    return menu


def test_the_menu_buttons_do_not_overlap_and_options_opens_the_options_screen(app):
    assert not RECT_OPTIONS.colliderect(RECT_QUIT)
    assert not RECT_PLAY.colliderect(RECT_OPTIONS) and not RECT_PLAY.colliderect(RECT_QUIT)
    open_options(app)
    frame(app, 5.0)


def test_the_o_key_opens_options_and_back_returns_to_the_same_menu(app):
    app.change_scene(MenuScene(app))
    frame(app, 1.0)
    menu = app.scene
    assert menu.handle_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_o))
    assert isinstance(app.scene, OptionsScene)
    app.handle_click(*RECT_BACK.center)
    assert app.scene is menu                                    # the same menu, so the logo does not drop again


def test_escape_and_enter_go_back(app):
    menu = open_options(app)
    app.scene.handle_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert app.scene is menu
    app.handle_click(*RECT_OPTIONS.center)
    app.scene.handle_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
    assert app.scene is menu


def test_on_the_cpu_renderer_the_quality_buttons_do_nothing_and_the_screen_still_draws(app):
    open_options(app)
    assert not app.scene.available and app.scene.quality is None
    app.handle_click(*SEG_RECTS[0].center)
    assert isinstance(app.scene, OptionsScene)
    frame(app, 6.0)


def test_clicking_a_quality_changes_the_renderer(app):
    pretend_gpu(app.renderer)
    open_options(app)
    assert app.scene.available and app.scene.quality == "high"
    for rect, name in zip(SEG_RECTS, ("low", "medium", "high")):
        app.handle_click(*rect.center)
        assert app.renderer.quality == name
    frame(app, 6.0)


def test_arrow_keys_step_the_quality_and_stop_at_the_ends(app):
    pretend_gpu(app.renderer)
    open_options(app)
    left = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT)
    right = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)
    for want in ("medium", "low", "low"):
        app.scene.handle_key(left)
        assert app.renderer.quality == want
    for want in ("medium", "high", "high"):
        app.scene.handle_key(right)
        assert app.renderer.quality == want
