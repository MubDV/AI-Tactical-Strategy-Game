"""The camera (Q2): a real 3D perspective camera that orbits the board.

World coordinates are in tiles, centred on the board: x to the East, y to the North, z up. A board cell (row, col) sits
at x = col - 3.5, y = 3.5 - row. The camera looks at a point on the ground (the board centre plus the pan), from a
distance, at a yaw (0 = from the south looking north, 45 = from the south-east: the diamond view) and a pitch (the
elevation above the ground). Zoom changes the focal length, so it never changes the perspective of the models.

Because the ground is a plane, the map from the ground to the screen has an exact inverse (a ray meets the plane z = 0),
which is what picking uses at every camera setting. All screen results are in the 640x360 logical pixels of the HUD.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from . import constants as K

HALF = (K.BOARD_N - 1) / 2.0
YAW_ISO = math.radians(45.0)
PITCH_ISO = math.radians(38.0)
YAW_FRONT = 0.0
PITCH_FRONT = math.radians(61.0)
ZOOM_FRONT = 1.14
PITCH_MIN_DEG, PITCH_MAX_DEG = 12.0, 89.0                     # photo mode limits (almost along the ground .. almost straight down)
ZOOM_MIN, ZOOM_MAX = 0.5, 3.6
NEAR = 0.8
HAVE_NUMPY = True                                             # kept for older callers: numpy is required now


def smoothstep(x: float) -> float:
    x = 0.0 if x < 0.0 else 1.0 if x > 1.0 else x
    return x * x * (3.0 - 2.0 * x)


class Camera:
    def __init__(self, yaw: float = YAW_ISO, pitch: float = PITCH_ISO, zoom: float = 1.0,
                 pan: Tuple[float, float] = (0.0, 0.0), dist: Optional[float] = None, focal: Optional[float] = None,
                 centre: Optional[Tuple[float, float]] = None, target_z: float = 0.0):
        self.yaw, self.pitch, self.zoom = float(yaw), float(pitch), float(zoom)
        self.pan = (float(pan[0]), float(pan[1]))
        self.dist = K.CAM_DIST if dist is None else dist
        self.focal = (K.CAM_PX_PER_TILE * K.CAM_DIST if focal is None else focal) * self.zoom
        self.cx, self.cy = (K.CAM_CX, K.CAM_CY) if centre is None else centre
        self.still = False                                     # set by photo.py when the camera has stopped moving
        sy, cyaw, sp, cp = math.sin(self.yaw), math.cos(self.yaw), math.sin(self.pitch), math.cos(self.pitch)
        self.target = np.array([self.pan[0], self.pan[1], target_z], dtype=np.float64)
        self.fwd = np.array([-sy * cp, cyaw * cp, -sp])
        self.right = np.array([cyaw, sy, 0.0])
        self.up = np.cross(self.right, self.fwd)
        self.pos = self.target - self.fwd * self.dist
        self.is_front = self.pitch > (PITCH_ISO + PITCH_FRONT) / 2

    # ---------------------------------------------------------------- projection
    def key(self) -> tuple:
        return (round(self.yaw, 4), round(self.pitch, 4), round(self.zoom, 4), round(self.pan[0], 3), round(self.pan[1], 3),
                round(self.dist, 2), round(self.cx, 1), round(self.cy, 1))

    def project(self, pts, scale: float = 1.0):
        """World points (N, 3) -> screen x, y (logical pixels times `scale`) and the depth along the view direction."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 3) - self.pos
        zf = p @ self.fwd
        xr = p @ self.right
        yu = p @ self.up
        zs = np.maximum(zf, 1e-6)
        k = self.focal / zs
        return (self.cx + xr * k) * scale, (self.cy - yu * k) * scale, zf

    def ground(self, row: float, col: float, z: float = 0.0) -> Tuple[float, float]:
        """Screen position of a board point (row, col) at height z (in tiles)."""
        x, y = col - HALF, HALF - row
        px, py, pz = x - self.pos[0], y - self.pos[1], z - self.pos[2]
        zf = px * self.fwd[0] + py * self.fwd[1] + pz * self.fwd[2]
        if zf < 1e-6:
            zf = 1e-6
        k = self.focal / zf
        return (self.cx + (px * self.right[0] + py * self.right[1]) * k,
                self.cy - (px * self.up[0] + py * self.up[1] + pz * self.up[2]) * k)

    def inverse(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        """The (row, col) of the ground point under a screen point, or None above the horizon."""
        a, b = (x - self.cx) / self.focal, -(y - self.cy) / self.focal
        d = self.fwd + self.right * a + self.up * b
        if d[2] > -1e-9:
            return None
        t = -self.pos[2] / d[2]
        gx, gy = self.pos[0] + d[0] * t, self.pos[1] + d[1] * t
        return HALF - gy, gx + HALF

    def depth(self, row: float, col: float) -> Tuple[float, float]:
        """Painter order: smaller draws first (farther from the camera)."""
        d = np.array([col - HALF, HALF - row, 0.0]) - self.pos
        return (-float(d @ d), 0.0)

    def tile_px(self, row: float, col: float) -> float:
        """Width in logical pixels of a tile at this cell."""
        (x0, y0), (x1, y1) = self.ground(row, col - 0.5), self.ground(row, col + 0.5)
        return math.hypot(x1 - x0, y1 - y0)

    def height_px(self, row: float, col: float, z: float) -> float:
        """How many logical pixels a point z tiles above the ground sits above the ground point."""
        return self.ground(row, col)[1] - self.ground(row, col, z)[1]

    def lies_on_board(self, x: float, y: float) -> bool:
        r = self.inverse(x, y)
        return r is not None and -0.5 <= r[0] <= K.BOARD_N - 0.5 and -0.5 <= r[1] <= K.BOARD_N - 0.5


def front_camera() -> Camera:
    return Camera(YAW_FRONT, PITCH_FRONT, ZOOM_FRONT)


def diamond_camera() -> Camera:
    return Camera(YAW_ISO, PITCH_ISO, 1.0)
