"""Photo mode: a free camera for looking at the match from any side (and for recording a trailer).

The game keeps running while photo mode is on, and the board stays clickable, because picking uses the free
camera's exact inverse. The camera moves smoothly towards a target (yaw, pitch, zoom, pan) that the keys and the
mouse change. `V` still switches between the diamond view and the front view; here it glides the free camera
between those two presets.
"""
from __future__ import annotations

import math
from typing import Tuple

from . import constants as K
from .camera import (HALF, PITCH_MAX_DEG, PITCH_MIN_DEG, ZOOM_MAX, ZOOM_MIN, Camera, _PITCH_ISO, _YAW_ISO)

DIAMOND = (_YAW_ISO, _PITCH_ISO)
FRONT = (0.0, math.radians(K.TOP_PITCH_DEG))
TAU = math.tau

YAW_SPEED = 1.3                     # radians per second while a key is held
PITCH_SPEED = 0.9
ZOOM_SPEED = 1.7                    # zoom changes by e^(1.7) per second
PAN_SPEED = 4.5                     # tiles per second at zoom 1
SMOOTH = 9.0                        # how quickly the camera follows its target (per second)
PAN_LIMIT = HALF + 1.5
MOUSE_YAW, MOUSE_PITCH = 0.0085, 0.006       # radians per logical pixel dragged
MOUSE_PAN = 1.0 / 26.0                       # tiles per logical pixel at zoom 1
WHEEL_STEP = 1.14


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _near(angle: float, ref: float) -> float:
    """`angle` shifted by whole turns to be as close as possible to `ref`."""
    return angle + TAU * round((ref - angle) / TAU)


class PhotoMode:
    def __init__(self):
        self.active = False
        self.leaving = False
        self.hud_hidden = False
        self.hud_hidden_at = 0.0
        # target and current camera: yaw, pitch (radians), zoom, pan x, pan y (world tiles)
        self.tgt = [DIAMOND[0], DIAMOND[1], 1.0, 0.0, 0.0]
        self.cur = list(self.tgt)

    # ---------------------------------------------------------------- start / stop
    def enter(self, cam: Camera):
        self.cur = [cam.yaw, cam.pitch, cam.zoom, cam.pan[0], cam.pan[1]]
        self.tgt = list(self.cur)
        self.active, self.leaving = True, False

    def leave(self, front: bool):
        """Glide back to a normal view; `active` turns off when the camera has arrived."""
        self.go_preset(front)
        self.leaving = True

    def go_preset(self, front: bool):
        yaw, pitch = FRONT if front else DIAMOND
        self.tgt = [_near(yaw, self.cur[0]), pitch, 1.0, 0.0, 0.0]

    @property
    def at_front(self) -> bool:
        """Whether the nearest of the two presets is the front view."""
        return self.tgt[1] > (DIAMOND[1] + FRONT[1]) / 2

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
        self.tgt[3] = _clamp(self.tgt[3] + right * c - away * s, -PAN_LIMIT, PAN_LIMIT)       # screen right = (cos, -sin) in (X, Y)
        self.tgt[4] = _clamp(self.tgt[4] - right * s - away * c, -PAN_LIMIT, PAN_LIMIT)       # screen away  = (-sin, -cos)

    def reset(self):
        self.go_preset(self.at_front)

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
                self.orbit(dyaw=-x * YAW_SPEED * dt)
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
        if self.leaving and not moving:
            self.active = False
            self.leaving = False
        cam = Camera(0.0, yaw, pitch, zoom, (px, py))
        cam.free = True
        cam.still = not moving
        return cam

    def toggle_hud(self, now: float):
        self.hud_hidden = not self.hud_hidden
        self.hud_hidden_at = now


def drag_deltas(dx_px: float, dy_px: float, scale: float) -> Tuple[float, float]:
    """Window pixels dragged -> logical pixels."""
    s = scale if scale > 0 else 1.0
    return dx_px / s, dy_px / s
