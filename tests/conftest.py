import pytest

from tactical_game.ui import projection
from tactical_game.ui.camera import default_camera


@pytest.fixture(autouse=True)
def default_camera_between_tests():
    """Every test starts (and leaves the shared camera) in the diamond view."""
    projection.set_camera(default_camera())
    yield
    projection.set_camera(default_camera())
