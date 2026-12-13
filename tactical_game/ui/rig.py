"""The camera rig: one free camera that is always on, for playing and for recording a trailer.

The camera glides smoothly towards a target (yaw, pitch, zoom, pan). The keys and the mouse move the target: drag to pan,
right-drag to orbit and tilt, the wheel to zoom, the arrow keys to orbit and tilt, Shift + arrows to pan, + and - to zoom,
0 to come back to the start view. The HUD can be hidden (H) for a clean picture. The board stays clickable at every angle
because picking uses the camera's exact inverse.
"""
from __future__ import annotations

import math
from typing import Tuple

from .camera import PITCH_ISO, PITCH_MAX_DEG, PITCH_MIN_DEG, YAW_ISO, ZOOM_MAX, ZOOM_MIN, ZOOM_START, Camera

START = (YAW_ISO, PITCH_ISO, ZOOM_START)
TAU = math.tau

YAW_SPEED = 1.3                     # radians per second while a key is held
PITCH_SPEED = 0.9
ZOOM_SPEED = 1.7                    # zoom changes by e^(1.7) per second
PAN_SPEED = 4.5                     # tiles per second at zoom 1
SMOOTH = 9.0                        # how quickly the camera follows its target (per second)
PAN_LIMIT = 9.0                     # how far the look-at point may leave the middle of the island
MOUSE_YAW, MOUSE_PITCH = 0.0085, 0.006       # radians per logical pixel dragged
DRAG_PIXELS = 4.0                            # a press that moves less than this is a click, not a drag
WHEEL_STEP = 1.14


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _near(angle: float, ref: float) -> float:
    """`angle` shifted by whole turns to be as close as possible to `ref`."""
    return angle + TAU * round((ref - angle) / TAU)


class CameraRig:
    def __init__(self, start_zoom: float = ZOOM_START):
        self.start_zoom = start_zoom
        self.hud_hidden = False
        self.hud_hidden_at = 0.0
        # target and current camera: yaw, pitch (radians), zoom, pan x (East), pan y (North) in tiles
        self.tgt = [YAW_ISO, PITCH_ISO, start_zoom, 0.0, 0.0]
        self.cur = list(self.tgt)
        self.settled = True

    # ---------------------------------------------------------------- input
    def orbit(self, dyaw: float = 0.0, dpitch: float = 0.0):
        self.tgt[0] += dyaw
        self.tgt[1] = _clamp(self.tgt[1] + dpitch, math.radians(PITCH_MIN_DEG), math.radians(PITCH_MAX_DEG))

    def zoom(self, factor: float):
        self.tgt[2] = _clamp(self.tgt[2] * factor, ZOOM_MIN, ZOOM_MAX)

    def pan_screen(self, right: float, away: float):
        """Move the look-at point by `right` tiles to the screen's right and `away` tiles away from the viewer."""
        yaw = self.cur[0]
        c, s = math.cos(yaw), math.sin(yaw)
        self.tgt[3] = _clamp(self.tgt[3] + right * c - away * s, -PAN_LIMIT, PAN_LIMIT)       # screen right = (cos, sin) in (East, North)
        self.tgt[4] = _clamp(self.tgt[4] + right * s + away * c, -PAN_LIMIT, PAN_LIMIT)       # screen away  = (-sin, cos)

    def pan_world(self, dx: float, dy: float):
        """Move the look-at point by (dx East, dy North) tiles."""
        self.tgt[3] = _clamp(self.tgt[3] + dx, -PAN_LIMIT, PAN_LIMIT)
        self.tgt[4] = _clamp(self.tgt[4] + dy, -PAN_LIMIT, PAN_LIMIT)

    def snap(self):
        """Let the camera jump to its target (used while dragging, so the picture follows the mouse exactly)."""
        self.cur = list(self.tgt)

    def reset(self):
        yaw, pitch, _ = START
        self.tgt = [_near(yaw, self.cur[0]), pitch, self.start_zoom, 0.0, 0.0]

    def held_keys(self, dt: float, k, shift: bool):
        """Keys that are held down (`k` is pygame.key.get_pressed()); called once per frame."""
        import pygame as pg
        x = (1 if k[pg.K_RIGHT] else 0) - (1 if k[pg.K_LEFT] else 0)
        y = (1 if k[pg.K_UP] else 0) - (1 if k[pg.K_DOWN] else 0)
        if shift:
            if x or y:
                d = PAN_SPEED * dt / self.cur[2]
                self.pan_screen(x * d, y * d)
        else:
            if x:
                self.orbit(dyaw=x * YAW_SPEED * dt)
            if y:
                self.orbit(dpitch=y * PITCH_SPEED * dt)
        z = (1 if (k[pg.K_EQUALS] or k[pg.K_PLUS] or k[pg.K_KP_PLUS] or k[pg.K_PAGEUP]) else 0) \
            - (1 if (k[pg.K_MINUS] or k[pg.K_KP_MINUS] or k[pg.K_PAGEDOWN]) else 0)
        if z:
            self.zoom(math.exp(z * ZOOM_SPEED * dt))

    # ---------------------------------------------------------------- frame
    def update(self, dt: float) -> Camera:
        """Move the camera towards its target and return it (marked `still` once it has arrived)."""
        a = 1.0 - math.exp(-SMOOTH * dt) if dt > 0 else 0.0
        moving = False
        for i in range(5):
            d = self.tgt[i] - self.cur[i]
            tol = 1e-3 if i < 2 else 2e-3
            if abs(d) > tol:
                self.cur[i] += d * a
                moving = True
            else:
                self.cur[i] = self.tgt[i]
        yaw, pitch, zoom, px, py = self.cur
        self.settled = not moving
        cam = Camera(yaw, pitch, zoom, (px, py))
        cam.still = not moving
        return cam

    def toggle_hud(self, now: float):
        self.hud_hidden = not self.hud_hidden
        self.hud_hidden_at = now


def drag_deltas(dx_px: float, dy_px: float, scale: float) -> Tuple[float, float]:
    """Window pixels dragged -> logical pixels."""
    s = scale if scale > 0 else 1.0
    return dx_px / s, dy_px / s
