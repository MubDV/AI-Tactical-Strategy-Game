"""Projection and picking (Q2). The functions here use the current camera (see camera.py).

A board cell (row, col) sits at x = col - 3.5 (East), y = 3.5 - row (North) in tiles. The shared camera `CAM` is a real
3D perspective camera; picking intersects the ray under the mouse with the ground plane, so it is exact at every
camera setting (the diamond view, the front view and everything photo mode can reach).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

from .camera import Camera, diamond_camera
from .constants import BOARD_N

CAM: Camera = diamond_camera()


def set_camera(cam: Camera) -> Camera:
    """Install the camera every drawing and picking function uses."""
    global CAM
    CAM = cam
    return CAM


def grid_to_screen(row: float, col: float, z: float = 0.0) -> Tuple[float, float]:
    """Pixel position of the centre of tile (row, col) (floats are fine, used for slides), z tiles above the ground."""
    return CAM.ground(row, col, z)


def tile_polygon(row: int, col: int, z: float = 0.0):
    """The four corners of a tile on the ground, as screen points."""
    g = CAM.ground
    return [g(row - 0.5, col - 0.5, z), g(row - 0.5, col + 0.5, z), g(row + 0.5, col + 0.5, z), g(row + 0.5, col - 0.5, z)]


def screen_to_grid(x: float, y: float) -> Optional[Tuple[int, int]]:
    """The tile under a screen point, or None off the board (exact inverse of `grid_to_screen`)."""
    rc = CAM.inverse(x, y)
    if rc is None:
        return None
    row, col = math.floor(rc[0] + 0.5), math.floor(rc[1] + 0.5)
    if 0 <= row < BOARD_N and 0 <= col < BOARD_N:
        return row, col
    return None


def depth_key(row: float, col: float) -> Tuple[float, float]:
    """Painter order: smaller draws first (farther from the camera)."""
    return CAM.depth(row, col)
