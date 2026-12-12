"""A small software 3D renderer for low-poly models: place meshes in the world, light them, sort them, fill the polygons.

Flat shaded faces, back faces dropped, objects and faces painted far to near. The polygons are filled by pygame's own
(C) polygon routine, so this stays fast enough for a game: a few thousand faces per frame. Lighting is a fixed warm sun
plus a cool ambient, so a placed model is lit once and a still camera costs only the projection and the fill.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pygame

from .camera import NEAR, Camera
from .look import grade_rgb
from .models import Mesh

SUN = np.array([0.50, 0.40, 0.76])
SUN = SUN / np.linalg.norm(SUN)                          # direction towards the sun (North-East, fairly high: golden hour)
FILL_DIR = np.array([-0.55, -0.45, 0.35])
FILL_DIR = FILL_DIR / np.linalg.norm(FILL_DIR)
AMBIENT = np.array([0.55, 0.60, 0.68])
SUN_COLOR = np.array([0.62, 0.52, 0.36])
FILL_COLOR = np.array([0.10, 0.12, 0.16])
SHADOW_DIR = (-SUN[0] / SUN[2], -SUN[1] / SUN[2])         # ground offset of a shadow per tile of height


def shade(N, C, relz, tint: float = 0.0):
    ndl = np.clip(N @ SUN, 0.0, 1.0)
    fill = np.clip(N @ FILL_DIR, 0.0, 1.0)
    k = AMBIENT + SUN_COLOR * ndl[:, None] + FILL_COLOR * fill[:, None]
    ao = 0.80 + 0.20 * np.clip(relz / 0.30, 0.0, 1.0)
    out = grade_rgb(C * k * ao[:, None])
    if tint:
        out = out * (1.0 - tint) + 255.0 * tint
    return out


class Part:
    """One placed, lit model: world vertices, faces, final colours and what the sorter needs."""
    __slots__ = ("V", "F", "C", "N", "CEN", "D", "center", "track", "key", "B")

    def __init__(self, V, F, C, N, CEN, D, center, track=False, key=None, B=None):
        self.V, self.F, self.C, self.N, self.CEN, self.D = V, F, C, N, CEN, D
        self.center, self.track, self.key = center, track, key
        self.B = np.zeros(len(F)) if B is None else B


def place(mesh: Mesh, x: float, y: float, z: float = 0.0, yaw: float = 0.0, scale: float = 1.0, tint: float = 0.0,
          fog: Optional[Tuple[Sequence[float], float]] = None, track: bool = False, key=None,
          lift_centre: Optional[float] = None) -> Part:
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    V = (mesh.V.astype(np.float64) * scale) @ R.T + np.array([x, y, z])
    N = mesh.N.astype(np.float64) @ R.T
    CEN = V[mesh.F].mean(axis=1)
    col = shade(N, mesh.C.astype(np.float64), CEN[:, 2] - z, tint)
    if mesh.E.any():                                            # glowing faces keep their own colour
        col = np.where(mesh.E[:, None], np.clip(mesh.C.astype(np.float64) * (1.0 + 0.6 * tint), 0, 255), col)
    if fog is not None:
        col = col * (1.0 - fog[1]) + np.asarray(fog[0], dtype=np.float64) * fog[1]
    col = np.clip(col, 0, 255).astype(np.uint8)
    center = np.array([x, y, z + (mesh.top * scale * 0.5 if lift_centre is None else lift_centre)])
    return Part(V, mesh.F, col, N, CEN, mesh.D, center, track, key, mesh.B.astype(np.float64) * scale)


class Batch:
    def __init__(self):
        self.parts: List[Part] = []

    def add(self, part: Part):
        self.parts.append(part)

    def extend(self, parts):
        self.parts.extend(parts)

    def draw(self, surf: pygame.Surface, cam: Camera, ws: float = 1.0, track_out: Optional[dict] = None):
        """Paint everything far to near. `track_out` receives {key: (x0, y0, x1, y1)} (logical px) for tracked parts."""
        parts = self.parts
        if not parts:
            return
        offs, n = [], 0
        for p in parts:
            offs.append(n)
            n += len(p.V)
        V = np.vstack([p.V for p in parts])
        F = np.vstack([p.F + o for p, o in zip(parts, offs)])
        C = np.vstack([p.C for p in parts])
        N = np.vstack([p.N for p in parts])
        CEN = np.vstack([p.CEN for p in parts])
        D = np.concatenate([p.D for p in parts])
        B = np.concatenate([p.B for p in parts])
        OBJ = np.concatenate([np.full(len(p.F), i, dtype=np.int32) for i, p in enumerate(parts)])
        centers = np.array([p.center for p in parts])
        sx, sy, zf = cam.project(V, 1.0)
        fv = CEN - cam.pos
        front = ((N * fv).sum(axis=1) < 0.0) | D
        ok = front & (zf[F].min(axis=1) > NEAR)
        d_obj = ((centers - cam.pos) ** 2).sum(axis=1)
        d_face = np.sqrt((fv * fv).sum(axis=1)) - B               # a bias makes a face count as nearer than it is
        idx = np.nonzero(ok)[0]
        if len(idx):
            order = idx[np.lexsort((-d_face[idx], -d_obj[OBJ[idx]]))]
            Fo = F[order]
            pts = np.rint(np.stack([sx[Fo], sy[Fo]], axis=-1) * ws).astype(np.int32)
            draw = pygame.draw.polygon
            for p, c in zip(pts.tolist(), C[order].tolist()):
                draw(surf, c, p)
        if track_out is not None:
            for p, o in zip(parts, offs):
                if p.track:
                    px, py = sx[o:o + len(p.V)], sy[o:o + len(p.V)]
                    track_out[p.key] = (float(px.min()), float(py.min()), float(px.max()), float(py.max()))


# ---------------------------------------------------------------- units
def _local(x, y, yaw, dx, dy):
    c, s = math.cos(yaw), math.sin(yaw)
    return x + dx * c - dy * s, y + dx * s + dy * c


def unit_parts(utype, side, x: float, y: float, yaw: float, now: float = 0.0, phase: float = 0.0, scale: float = 1.0,
               tint: float = 0.0, hop: float = 0.0, sink: float = 0.0, key=None, track: bool = True) -> List[Part]:
    """The lit 3D parts of one unit standing at world (x, y), turned by `yaw` (0 = facing East)."""
    from . import models as M
    kind = M.UNIT_KINDS[utype.name]
    sd = 1 if getattr(side, "name", "") == "HUMAN" or side == 1 else 2
    mesh = M.unit_mesh(kind, sd)
    z = -sink
    if kind == "bomber":
        z += M.UNIT_LIFT["bomber"] * scale + 0.05 * math.sin(now * 3.0 + phase)
        top = 0.5
    else:
        z += hop
        top = None
    parts = [place(mesh, x, y, z, yaw, scale, tint, track=track, key=key, lift_centre=top)]
    if kind == "bomber":
        hub = 0.81 * scale
        parts.append(place(M.rotor_mesh(now * 26.0 + phase), x, y, z + hub, yaw, scale, tint, lift_centre=hub + 0.4))
        tx, ty = _local(x, y, yaw, -1.08 * scale, 0.06 * scale)
        parts.append(place(M.tail_rotor_mesh(now * 30.0 + phase), tx, ty, z + 0.56 * scale, yaw, scale, tint, lift_centre=0.4))
    return parts
