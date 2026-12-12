"""Draws the board (3D) and everything laid over it.

`render_world(ws)` paints the meadow, the props and the units as real 3D models seen through the shared camera (see
projection.py / camera.py) onto a surface `ws` times the logical size. `draw(dst, ...)` then adds the flat overlays (HP bars,
floating damage, reticles, trails) onto the logical overlay surface. The app puts the two together when it presents a frame.

Nothing here decides anything about the game: it reads the `GameState` and the `View` and draws them.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from tactical_game import rules
from tactical_game.domain import ActionKind, Direction, Side, Unit, UnitType
from tactical_game.state import GameState

from . import constants as K
from . import font
from . import look as L
from . import models as M
from . import projection as P
from .art import Art, team_palette
from .gamedata import BASES, MAX_HP, airstrike_area, cell_of
from .gfx import new_surface
from .scene3d import Batch, place, unit_parts
from .view import View
from .world import World, cell_xy, shadow_polygon

MOVE_INTERNAL = 2.0                                         # ... and at most 2x while the camera is moving (the picture is scaled up)
MAX_INTERNAL = 3.0                                          # never fill polygons at more than 3x the logical size (1920x1080)
HL_STYLE = {"move": (K.HL_MOVE, 88, 235), "attack": (K.HL_ATTACK, 104, 235), "burrow": (K.HL_BURROW, 96, 235)}
SHADOW_COL = (20, 44, 28, 120)
SHADOW_BOX = {UnitType.TANK: (0.36, 0.5), UnitType.SNIPER: (0.17, 0.8), UnitType.SCOUT: (0.16, 0.75),
              UnitType.MINER: (0.18, 0.8), UnitType.BOMBER: (0.30, 0.1)}
HEAD = {UnitType.TANK: 0.62, UnitType.SNIPER: 0.9, UnitType.SCOUT: 0.86, UnitType.MINER: 0.92, UnitType.BOMBER: 1.62}   # tiles above the feet


def hp_color(frac: float):
    if frac > 0.6:
        return (96, 214, 110)
    if frac > 0.3:
        return (244, 200, 70)
    return (240, 86, 78)


def _facing_yaw(d: Direction) -> float:
    dr, dc = d.value
    return math.atan2(-dr, dc)


def _turn(cur: float, target: float, step: float) -> float:
    d = (target - cur + math.pi) % math.tau - math.pi
    return cur + max(-step, min(step, d))


class BoardRenderer:
    def __init__(self, art: Optional[Art] = None):
        self.art = art
        self.world = World()
        self.world_surf: Optional[pygame.Surface] = None
        self.unit_boxes: Dict[str, Tuple[float, float, float, float]] = {}      # unit id -> body box (logical px)
        self._bg: Dict[tuple, tuple] = {}
        self._yaw: Dict[str, float] = {}
        self._yaw_t: Optional[float] = None
        self._frame = None
        self._aim_cache = (None, None, {})
        self._danger: set = set()
        self.out_scale = float(K.WORLD_SCALE)                   # the world picture is made at this many times the logical size
        self.motes = L.Motes()
        self._last_key = None
        self._moved_at = -1e9
        self._glow = None
        self._glow_n = 0

    # ---------------------------------------------------------------- what is where
    @staticmethod
    def unit_pos(u: Unit, view: View, now: float) -> Tuple[float, float]:
        if u.id in view.slides:
            return view.slides[u.id].position(now)
        return float(u.pos.row), float(u.pos.col)

    def _prep(self, state: GameState, view: View, now: float):
        dt = 0.0 if self._yaw_t is None else max(0.0, min(0.1, now - self._yaw_t))
        self._yaw_t = now
        step = max(dt * 14.0, 0.0)
        for u in state.units:
            pos = self.unit_pos(u, view, now)
            if u.unit_type == UnitType.TANK:
                target = _facing_yaw(u.facing)
            elif u.id in view.slides:
                nxt = view.slides[u.id].position(now + 0.04)
                dr, dc = nxt[0] - pos[0], nxt[1] - pos[1]
                target = math.atan2(-dr, dc) if abs(dr) + abs(dc) > 1e-4 else self._yaw.get(u.id, 0.0)
            else:
                target = self._yaw.get(u.id, 0.0 if u.side == Side.HUMAN else math.pi)
            cur = self._yaw.get(u.id)
            self._yaw[u.id] = target if cur is None else (_turn(cur, target, step) if step else cur)
        self._danger, self._aim_dmg = self._aim_preview(state, view)

    # ---------------------------------------------------------------- the 3D picture
    SS = 1.5                                                    # supersampling when the picture is still (anti-aliasing)

    def _quality(self, cam) -> bool:
        """Full quality (supersampled, with bloom) once the camera has been still for a moment; lighter while it moves."""
        key = cam.key()
        t = time.monotonic()
        if self._last_key is not None and key != self._last_key:
            self._moved_at = t
        self._last_key = key
        return t - self._moved_at > 0.3

    def render_world(self, ws: Optional[float] = None, cam=None, empty: bool = False, hq: Optional[bool] = None) -> pygame.Surface:
        """The 3D picture at `ws` times the logical size. `empty` gives the bare meadow (no units, no highlights) for the menus.
        `hq` forces (True) or forbids (False) the supersampled, bloomed version; by default it follows the camera."""
        state, view, now = self._frame if not empty else (None, None, self._yaw_t_menu)
        cam = cam or P.CAM
        ws = float(self.out_scale if ws is None else ws)
        if hq is None:
            hq = self._quality(cam)
        # the scale the polygons are really filled at: capped so big windows stay fast, and lower while the camera moves
        wi = min(ws * self.SS, MAX_INTERNAL) if hq else min(ws, MOVE_INTERNAL)
        size_o = (round(K.LOGICAL_W * ws), round(K.LOGICAL_H * ws))
        size_i = (round(K.LOGICAL_W * wi), round(K.LOGICAL_H * wi))
        key = cam.key()
        cached = self._bg.get(size_i)
        if cached is None or cached[0] != key:
            if len(self._bg) > 4:
                self._bg.clear()
            surf = pygame.Surface(size_i).convert()
            self.world.draw_background(surf, cam, wi, fine=hq)
            self._bg[size_i] = (key, surf)
        out = self._bg[size_i][1].copy()
        if not empty:
            self._ground_fx(out, state, view, now, cam, wi, hq)
        self.motes.draw(out, cam, wi, now)
        batch = Batch()
        batch.extend(self.world.dynamic_parts(cam))
        flag_t = now
        for side, cell in BASES.items():                         # the waving flags on the cabins
            x, y = cell_xy(*cell)
            batch.add(place(M.flag_mesh(team_palette(side)["main"], flag_t + (0.0 if side == Side.HUMAN else 1.3)), x, y, 0.0,
                            yaw=0.0 if side == Side.HUMAN else math.pi))
        for u in (state.units if not empty else ()):
            x, y = self._xy(self.unit_pos(u, view, now))
            batch.extend(self._parts_for(u, (x, y), view, now))
        for g in (view.ghosts if not empty else ()):
            k = min(1.0, (now - g.t0) / g.life)
            x, y = self._xy((float(g.unit.pos.row), float(g.unit.pos.col)))
            batch.extend(unit_parts(g.unit.unit_type, g.unit.side, x, y, self._yaw.get(g.unit.id, 0.0), now,
                                    scale=max(0.08, 1.0 - 0.9 * k), tint=0.6 * (1 - k), sink=0.35 * k, track=False))
        boxes: Dict[str, tuple] = {}
        batch.draw(out, cam, wi, track_out=boxes)
        if not empty:
            self.unit_boxes = boxes
        if out.get_size() != size_o:
            out = pygame.transform.smoothscale(out, size_o)      # box-filtered down to the output size: the anti-aliasing
        L.apply_vignette(out)
        if hq:                                                    # the glow changes slowly: remake it every third frame
            self._glow_n = (self._glow_n + 1) % 3
            if self._glow is None or self._glow.get_size() != size_o or self._glow_n == 0:
                self._glow = L.make_glow(out)
            L.add_glow(out, self._glow)
        return out

    _yaw_t_menu = 0.0

    def draw_backdrop(self, now: float):
        """The menus: the bare meadow seen from a slowly circling camera."""
        from .camera import Camera
        self._yaw_t_menu = now
        cam = Camera(math.radians(30.0) + now * 0.06, math.radians(24.0), 0.62, (0.0, 0.0))
        self.world_surf = self.render_world(self.out_scale, cam, empty=True)
        return self.world_surf

    @staticmethod
    def _xy(pos) -> Tuple[float, float]:
        return cell_xy(pos[0], pos[1])

    def _parts_for(self, u: Unit, xy, view: View, now: float):
        phase = (sum(map(ord, u.id)) % 7) * 0.9
        sliding = u.id in view.slides
        hop = 0.0
        if sliding and u.unit_type not in (UnitType.TANK, UnitType.BOMBER):
            hop = 0.07 * abs(math.sin(now * 20.0 + phase))
        tint = 0.0
        if any(f.unit_id == u.id for f in view.flashes):
            tint = 0.7
        elif view.selected == u.id:
            tint = 0.10 + 0.06 * math.sin(now * 6.0)
        elif view.hover is not None and view.hover == cell_of(u.pos) and not sliding:
            tint = 0.10
        return unit_parts(u.unit_type, u.side, xy[0], xy[1], self._yaw.get(u.id, 0.0), now, phase, 1.0, tint, hop, key=u.id)

    def _poly(self, cam, pts_xy, z, ws):
        P3 = np.c_[np.asarray(pts_xy, dtype=np.float64), np.full(len(pts_xy), z)]
        sx, sy, zf = cam.project(P3, ws)
        return [(int(round(a)), int(round(b))) for a, b in zip(sx, sy)] if zf.min() > 0.5 else None

    @staticmethod
    def _fx_poly(out: pygame.Surface, pts, fill=None, border=None, bw: int = 1):
        """A translucent polygon (and outline) laid on `out`, painted on a small patch the size of the shape, not the screen."""
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        W, H = out.get_size()
        x0, y0 = max(0, min(xs) - bw - 1), max(0, min(ys) - bw - 1)
        x1, y1 = min(W, max(xs) + bw + 2), min(H, max(ys) + bw + 2)
        if x1 <= x0 or y1 <= y0:
            return
        patch = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
        local = [(x - x0, y - y0) for x, y in pts]
        if fill is not None:
            pygame.draw.polygon(patch, fill, local)
        if border is not None:
            pygame.draw.polygon(patch, border, local, bw)
        out.blit(patch, (x0, y0))

    def _tile_fx(self, layer, cam, ws, cell, color, fill_a, border_a=255, rim=2.0, inset=0.04):
        x, y = cell_xy(*cell)
        h = 0.5 - inset
        pts = self._poly(cam, [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)], 0.012, ws)
        if pts is None:
            return
        self._fx_poly(layer, pts, (*color, int(fill_a)), (*color, int(max(0, min(255, border_a)))), max(1, int(round(rim * ws))))

    def _ground_fx(self, layer, state: GameState, view: View, now: float, cam, ws: float, fine: bool = True):
        """Everything that lies on the ground: the unit shadows, highlights, markers and the tank's arrow."""
        for u in state.units:
            x, y = self._xy(self.unit_pos(u, view, now))
            self._shadow(layer, cam, ws, u, x, y, fine)
        opts = view.options
        hover = view.hover
        pulse = 0.5 + 0.5 * math.sin(now * 5.0)
        if opts:
            for cell in opts.moves:
                self._tile_fx(layer, cam, ws, cell, K.HL_MOVE, 88, 185 + 70 * pulse)
            for cell in opts.burrows:
                self._tile_fx(layer, cam, ws, cell, K.HL_BURROW, 96, 185 + 70 * pulse)
            for cell in opts.attacks:
                self._tile_fx(layer, cam, ws, cell, K.HL_ATTACK, 104, 200 + 55 * pulse)
            for cell in opts.strike:
                self._tile_fx(layer, cam, ws, cell, K.HL_STRIKE, 70, 170 + 60 * pulse)
            if opts.strike and hover in opts.strike:
                for cell in airstrike_area(hover):
                    self._tile_fx(layer, cam, ws, cell, K.HL_ATTACK, 120, 215 + 40 * pulse)
        for k in view.strikes:
            fade = 1.0 - (now - k.t0) / k.life
            self._tile_fx(layer, cam, ws, k.cell, (255, 236, 200), 200 * fade, 255 * fade, rim=3.0)
        sel_unit = state.unit(view.selected) if view.selected else None
        if sel_unit:
            self._tile_fx(layer, cam, ws, cell_of(sel_unit.pos), K.HL_SELECT, 46, 210 + 45 * pulse, rim=3.0)
        if hover is not None:
            self._tile_fx(layer, cam, ws, hover, K.HL_HOVER, 34, 230)
        for u in state.units:
            x, y = self._xy(self.unit_pos(u, view, now))
            self._marker(layer, cam, ws, u, x, y, view.selected == u.id, u.id in self._danger)
            if u.unit_type == UnitType.TANK:
                self._arrow(layer, cam, ws, u, x, y)

    def _shadow(self, layer, cam, ws, u: Unit, x, y, fine: bool = True):
        """A soft cast shadow with a little contact shading under the feet."""
        r, h = SHADOW_BOX[u.unit_type]
        shapes = []
        if u.unit_type == UnitType.BOMBER:
            lift = M.UNIT_LIFT["bomber"]
            from .scene3d import SHADOW_DIR
            sx_, sy_ = x + SHADOW_DIR[0] * lift, y + SHADOW_DIR[1] * lift
            pts = self._poly(cam, shadow_polygon(sx_, sy_, r, h, 0.7), 0.008, ws)
            if pts:
                shapes.append((pts, (176, 190, 208)))
        else:
            ring = self._poly(cam, L.ellipse_pts(x, y, r * 1.7, r * 1.7, 12), 0.006, ws)
            if ring:
                shapes.append((ring, L.CONTACT_MUL))
            pts = self._poly(cam, shadow_polygon(x, y, r, h, 0.8), 0.008, ws)
            if pts:
                shapes.append((pts, L.SHADOW_MUL))
        L.soft_multiply(layer, shapes, max(3, int(round(1.8 * ws))), fine=fine)

    def _marker(self, layer, cam, ws, u: Unit, x, y, selected: bool, danger: bool):
        """Colour-blind-safe team mark on the ground: humans a ring, the AI a diamond."""
        Pal = team_palette(u.side)
        rr = 0.40
        if u.side == Side.HUMAN:
            ring = [(x + rr * math.cos(a), y + rr * math.sin(a)) for a in np.linspace(0, math.tau, 20, endpoint=False)]
        else:
            ring = [(x + rr * 1.1, y), (x, y + rr * 1.1), (x - rr * 1.1, y), (x, y - rr * 1.1)]
        pts = self._poly(cam, ring, 0.02, ws)
        if not pts:
            return
        col = K.HL_DANGER if danger else (255, 255, 255) if selected else Pal["main"]
        wd = max(1, int(round(3 * ws)))
        self._fx_poly(layer, pts, (*Pal["main"], 60), (*Pal["deep"], 255), wd)
        self._fx_poly(layer, pts, None, (*col, 255), max(1, int(round(1.5 * ws))))

    def _arrow(self, layer, cam, ws, u: Unit, x, y):
        dr, dc = u.facing.value
        fx, fy = dc, -dr
        px, py = -fy, fx
        Pal = team_palette(u.side)

        def pt(a, b):
            return (x + fx * a + px * b, y + fy * a + py * b)

        head = self._poly(cam, [pt(0.78, 0), pt(0.54, 0.17), pt(0.54, -0.17)], 0.025, ws)
        if head:
            self._fx_poly(layer, head, (*Pal["deep"], 255))
            inner = self._poly(cam, [pt(0.72, 0), pt(0.57, 0.11), pt(0.57, -0.11)], 0.03, ws)
            if inner:
                self._fx_poly(layer, inner, (255, 255, 255, 255))

    # ---------------------------------------------------------------- overlays (logical resolution)
    def draw(self, dst: pygame.Surface, state: GameState, view: View, now: float):
        """Prepare the 3D frame for the app and draw the flat overlays on `dst` (the transparent logical surface)."""
        self._frame = (state, view, now)
        self._prep(state, view, now)
        self.world_surf = self.render_world(self.out_scale)
        opts = view.options
        if opts:
            for cell in opts.attacks:
                self._reticle(dst, cell, now)
        self._capture_pips(dst, state)
        self._trails(dst, view, now)
        for u in state.units:
            self._hp_bar(dst, u, view, now)
        for uid, dmg in self._aim_dmg.items():
            u = state.unit(uid)
            if u is None:
                continue
            x, y = P.grid_to_screen(u.pos.row, u.pos.col)
            col = K.HL_DANGER if u.side == Side.HUMAN else (255, 214, 120)
            label = font.render(f"-{dmg:.1f}", col, 1, (0, 0, 0))
            r = label.get_rect(midtop=(int(x), int(y) + 8))
            pill = new_surface(r.w + 4, r.h + 2)
            pill.fill((8, 10, 20, 200))
            dst.blit(pill, (r.x - 2, r.y - 1))
            dst.blit(label, r)
        for t in view.texts:
            k = (now - t.t0) / t.life
            x, y = t.pos
            y -= 16 * (1 - (1 - k) ** 2)
            s = font.render(t.text, t.color, 2, (0, 0, 0))
            if k > 0.6:
                s = s.copy()
                s.set_alpha(int(255 * (1 - (k - 0.6) / 0.4)))
            dst.blit(s, s.get_rect(midbottom=(int(x), int(y))))

    def head_screen(self, u: Unit, view: View, now: float) -> Tuple[float, float]:
        pos = self.unit_pos(u, view, now)
        return P.grid_to_screen(pos[0], pos[1], HEAD[u.unit_type] + 0.1)

    def _hp_bar(self, dst, u: Unit, view: View, now: float):
        cx, ty = self.head_screen(u, view, now)
        cx, top = int(round(cx)), int(round(ty))
        hov = view.hover is not None and view.hover == cell_of(u.pos) and u.id not in view.slides
        sel = view.selected == u.id
        w, h = 22, 5
        x = cx - w // 2
        mx = MAX_HP[u.unit_type]
        frac = max(0.0, min(1.0, u.hp / mx))
        Pal = team_palette(u.side)
        pygame.draw.rect(dst, (8, 10, 20), (x - 1, top - 1, w + 2, h + 2))
        pygame.draw.rect(dst, (38, 44, 66), (x, top, w, h))
        fill = max(1, int(round(w * frac))) if u.hp > 0 else 0
        col = hp_color(frac)
        if fill:
            pygame.draw.rect(dst, col, (x, top, fill, h))
            pygame.draw.rect(dst, (255, 255, 255), (x, top, fill, 1))
            pygame.draw.rect(dst, tuple(int(v * 0.6) for v in col), (x, top + h - 1, fill, 1))
        pygame.draw.rect(dst, Pal["main"], (x - 3, top - 1, 2, h + 2))
        if mx <= 12:
            for i in range(1, mx):
                dx = int(round(w * i / mx))
                if 0 < dx < w:
                    pygame.draw.line(dst, (8, 10, 20), (x + dx, top), (x + dx, top + h - 1), 1)
        if hov or sel:
            font.draw(dst, f"{u.hp}/{mx}", (cx, top - 9), (255, 255, 255), shadow=(0, 0, 0), anchor="midtop")
        if sel:
            by = int(top - 12 + round(math.sin(now * 6.0) * 2))
            pygame.draw.polygon(dst, (10, 12, 24), [(cx - 5, by - 1), (cx + 5, by - 1), (cx, by + 6)])
            pygame.draw.polygon(dst, K.HL_SELECT, [(cx - 4, by), (cx + 4, by), (cx, by + 4)])

    def _aim_preview(self, state: GameState, view: View):
        """While aiming and hovering a legal centre: (ids of friendly units inside the 3x3 area, {unit id: expected damage})."""
        opts, hover = view.options, view.hover
        if not opts or not opts.strike or hover not in opts.strike:
            return set(), {}
        act = opts.actions.get(hover)
        if act is None or act.kind != ActionKind.AIRSTRIKE:
            return set(), {}
        if self._aim_cache[0] is not state or self._aim_cache[1] != hover:
            self._aim_cache = (state, hover, rules.airstrike_expected_damage(state, act))
        exp = self._aim_cache[2]
        friends = {uid for uid in exp if (state.unit(uid) is not None and state.unit(uid).side == Side.HUMAN)}
        return friends, exp

    def _trails(self, dst, view: View, now: float):
        """Dashed line from the acting unit to its target for about a second, for both sides."""
        for t in view.trails:
            k = (now - t.t0) / t.life
            (x0, y0), (x1, y1) = P.grid_to_screen(*t.src, 0.55), P.grid_to_screen(*t.dst, 0.55)
            col = K.TRAIL_HUMAN if t.side == Side.HUMAN else K.TRAIL_AI
            n = max(1, int(math.hypot(x1 - x0, y1 - y0) // 6))
            layer = new_surface(*dst.get_size())
            for i in range(0, n, 2):
                a, b = i / n, min(1.0, (i + 1) / n)
                pygame.draw.line(layer, (*col, 255), (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b), 2)
            pygame.draw.circle(layer, (*col, 255), (int(x1), int(y1)), 3)
            layer.set_alpha(int(255 * (1 - max(0.0, (k - 0.6) / 0.4))))
            dst.blit(layer, (0, 0))

    def _reticle(self, dst, cell, now):
        cx, cy = P.grid_to_screen(*cell, 0.5)
        r = max(0.6, P.CAM.tile_px(*cell) / 48.0)
        cx, cy = int(cx), int(cy)
        g = int(round((5 + math.sin(now * 8.0)) * r))
        col = (255, 236, 230)
        for dx in (-1, 1):
            pygame.draw.line(dst, col, (cx + dx * (g + int(4 * r)), cy), (cx + dx * (g + int(9 * r)), cy), 1)
        for dy in (-1, 1):
            pygame.draw.line(dst, col, (cx, cy + dy * (g // 2 + int(2 * r))), (cx, cy + dy * (g // 2 + int(5 * r))), 1)
        pygame.draw.circle(dst, col, (cx, cy), 1)

    def _capture_pips(self, dst, state: GameState):
        """Three pips beside each base that fill as the hold count rises (spec 7.6)."""
        for side in (Side.HUMAN, Side.AI):
            base = BASES[side]
            holder = Side.AI if side == Side.HUMAN else Side.HUMAN
            hold = state.capture_progress[0 if holder == Side.HUMAN else 1]
            done = state.base_captured[0 if holder == Side.HUMAN else 1]
            cx, cy = P.grid_to_screen(*base, 0.0)
            r = max(0.7, P.CAM.tile_px(*base) / 48.0)
            Pal = team_palette(holder)
            x0, y0 = int(cx) - 14, int(cy + 15 * r)
            pill = pygame.Rect(x0 - 3, y0 - 3, 34, 10)
            pygame.draw.rect(dst, (12, 18, 38), pill, border_radius=3)
            pygame.draw.rect(dst, Pal["deep"] if not done else (150, 120, 40), pill, 1, border_radius=3)
            for k in range(3):
                filled = done or k < hold
                col = (255, 214, 84) if done else Pal["main"]
                pygame.draw.rect(dst, col if filled else (36, 44, 70), (x0 + k * 10, y0, 9, 4))
                if filled:
                    pygame.draw.rect(dst, Pal["light"] if not done else (255, 244, 180), (x0 + k * 10, y0, 9, 1))
