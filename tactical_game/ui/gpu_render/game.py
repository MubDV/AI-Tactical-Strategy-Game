"""The game on the GPU renderer: the live board, its units and effects, and the window that shows them.

`GpuBoard` stands in for the CPU `BoardRenderer` (same methods, same overlays' meaning), `Stage` is the OpenGL picture,
and `GpuWindow` puts that picture on screen with the 640x360 HUD on top. The match itself is untouched: everything here
only reads the `GameState` and the `View`, and uses the game's own camera, so clicks land exactly as before.
"""
from __future__ import annotations

import math
import time

import moderngl
import numpy as np
import pygame

from tactical_game.domain import ActionKind, Side, UnitType

from .. import constants as K
from .. import font
from .. import projection as P
from ..art import team_palette
from ..camera import Camera
from ..cpu_render.renderer import BoardRenderer, _facing_yaw, _turn, hp_color
from ..gamedata import BASES, MAX_HP, WALLS, airstrike_area, cell_of
from ..gfx import new_surface
from ..scaling import compute_viewport
from . import scene as S
from . import shaders as SH
from . import tank as TK
from . import troops as TR
from .effects import Effects, MAX_ITEMS
from .renderer import ANIM, Renderer, mat

SOFTWARE = ("llvmpipe", "softpipe", "swiftshader", "gdi generic", "microsoft basic")
QUALITIES = ("low", "medium", "high")
KINDS = {UnitType.TANK: "tank", UnitType.SNIPER: "sniper", UnitType.SCOUT: "scout", UnitType.BOMBER: "bomber",
         UnitType.MINER: "miner"}
PAINT = {Side.HUMAN: "blue", Side.AI: "red"}
BOULDER_REACH, BOULDER_TOP = 0.50, 0.95      # how wide a boulder is in tiles, and the height a shot passes over it
SIZE = {"tank": 0.98, "sniper": 1.05, "scout": 1.05, "bomber": 1.05, "miner": 1.05}
HEAD = {"tank": 1.06, "sniper": 0.84, "scout": 1.04, "bomber": 0.94, "miner": 0.94}      # where the health bar sits
TILE_MOVE, TILE_ATTACK, TILE_BURROW, TILE_STRIKE, TILE_BLAST = 1, 2, 3, 4, 5
DOT = {Side.HUMAN: (0.35, 0.75, 2.2), Side.AI: (2.2, 0.35, 0.25)}
FIT = np.zeros((4, 4))                       # a "sun matrix" that puts everything outside the shadow map (for icons)
FIT[0, 3], FIT[3, 3] = 10.0, 1.0


def view_projection(cam: Camera, size, rect, near=0.5, far=150.0):
    """The game camera as an OpenGL matrix: a point lands on exactly the window pixel the HUD's own maths gives.
    `size` is the whole window, `rect` = (x, y, scale) where the 640x360 logical picture sits inside it."""
    w, h = size
    x0, y0, s = rect
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = cam.right, cam.up, cam.fwd
    view[:3, 3] = -view[:3, :3] @ cam.pos
    m = np.zeros((4, 4))
    m[0, 0], m[0, 2] = 2 * s * cam.focal / w, 2 * (x0 + cam.cx * s) / w - 1
    m[1, 1], m[1, 2] = 2 * s * cam.focal / h, 1 - 2 * (y0 + cam.cy * s) / h
    m[2, 2], m[2, 3] = (far + near) / (far - near), -2 * far * near / (far - near)
    m[3, 2] = 1.0
    return m @ view


COPY_FS = """
#version 330
uniform sampler2D u_tex;
void main() { gl_FragDepth = texelFetch(u_tex, ivec2(gl_FragCoord.xy), 0).r; }
"""


class Stage(Renderer):
    """The island with whatever units the match says, where it says."""

    def __init__(self, ctx, quality="high"):
        super().__init__(ctx, S.Scene("island", game=True), quality)
        for m in self.models:
            m["fade"] = 1 if m["name"].startswith(("pine", "cabin", "bush", "tree")) else 0
        self.tilt = 0.30
        # the scenery's shadows are drawn once into their own map; each frame the units are added to a copy of it
        self.still_tex = ctx.depth_texture(self.shadow_tex.size)
        self.still_tex.compare_func = ""
        self.still_fbo = ctx.framebuffer(depth_attachment=self.still_tex)
        self.p_copy = ctx.program(vertex_shader=SH.QUAD_VS, fragment_shader=COPY_FS)
        self.copy = ctx.vertex_array(self.p_copy, [])
        self.units, self.head, self.muzzle, self.box = {}, {}, {}, {}
        for utype, kind in KINDS.items():
            for side, paint in PAINT.items():
                geo = TK.tank(paint) if kind == "tank" else TR.troop(kind, paint)
                name = f"unit_{kind}_{paint}"
                model = self._model(name, geo, np.zeros((1, 8), "f4"), True)
                model["anim"] = ANIM[kind]
                self.units[(utype, side)] = model
                size = SIZE[kind]
                V = geo.V * size
                front = V[V[:, 0] > V[:, 0].max() - 0.02 * size]
                self.muzzle[utype] = front.mean(axis=0)
                lo, hi = V.min(axis=0), V.max(axis=0)
                if kind == "tank":                                        # without the aerial
                    hi[2] = 0.78
                self.box[utype] = (lo, hi)
                self.head[utype] = HEAD[kind]
        self.p_fx = ctx.program(vertex_shader=SH.FX_VS, fragment_shader=SH.FX_FS)
        self.fx_buf = ctx.buffer(reserve=MAX_ITEMS * 12 * 4, dynamic=True)
        self.fx_vao = ctx.vertex_array(self.p_fx, [(self.fx_buf, "3f 3f 1f 1f 4f/i", "i_a", "i_b", "i_size", "i_kind", "i_col")])
        self.drawn = []                  # this frame's units: (key, x, y, z, size, yaw, tint, seconds since it fired)
        self.fx_rows = np.zeros((0, 12), "f4")
        self._cast = None

    # ------------------------------------------------------------ what differs from the plain renderer
    def _camera(self, size, view):
        cam, rect = view
        self.haze_start = cam.dist - 0.5 - max(0.0, 0.58 - cam.zoom) * 30.0        # zoomed far out: a soft fog
        return view_projection(cam, size, rect), cam.pos

    def _write_unit(self, d):
        key, x, y, z, size, yaw, tint, _shot = d
        self.units[key]["ins"].write(np.array((x, y, z, size, yaw, *tint), "f4").tobytes())

    def _shadows(self):
        if self.shadows_dirty:
            self.still_fbo.use()
            self.still_fbo.clear(depth=1.0)
            self._set(self.p_shadow, "u_light", mat(self.light))
            self._set(self.p_shadow, "u_time", 0.0)
            self._casters()
            self.shadows_dirty, self._cast = False, None
        cast = tuple((d[0], *(round(v, 3) for v in d[1:6])) for d in self.drawn)
        if cast == self._cast:
            return
        self._cast = cast
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        self.still_tex.use(0)
        self.p_copy["u_tex"].value = 0
        self.copy.render(vertices=3)
        self._set(self.p_shadow, "u_light", mat(self.light))
        self._set(self.p_shadow, "u_time", 0.0)
        for d in self.drawn:
            self._write_unit(d)
            self.units[d[0]]["shadow"].render(instances=1)

    def _after_scene(self, vp, eye, now):
        ctx = self.ctx
        self._set(self.p_mesh, "u_fade", 0)
        for d in self.drawn:
            m = self.units[d[0]]
            self._write_unit(d)
            self._set(self.p_mesh, "u_anim", m["anim"])
            self._set(self.p_mesh, "u_idle", 1.0 if self.idle else 0.0)
            self._set(self.p_mesh, "u_shot", d[7])
            self._set(self.p_mesh, "u_kind", m["kind"])
            self._set(self.p_mesh, "u_wrap", m["wrap"])
            self._set(self.p_mesh, "u_grain", m["grain"])
            m["vao"].render(instances=1)
        rows = self.fx_rows
        if len(rows):
            self.fx_buf.write(rows.tobytes())
            self._set(self.p_fx, "u_view_proj", mat(vp))
            self._set(self.p_fx, "u_eye", tuple(eye))
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            self.msaa.depth_mask = False
            self.fx_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(rows))
            self.msaa.depth_mask = True
            ctx.disable(moderngl.BLEND)

    def board(self, on, tiles=None, marks=None, faces=None, count=0, hover=None, sel=None, rings=(), see=()):
        """What the ground shader paints this frame (also used on the grass, so both programs get it)."""
        ring = np.zeros((6, 4), "f4")
        for i, r in enumerate(rings[:6]):
            ring[i] = r
        spots = np.zeros((10, 2), "f4")
        for i, p in enumerate(see[:10]):
            spots[i] = p
        for p in (self.p_terrain, self.p_mesh):
            self._set(p, "u_board", 1 if on else 0)
            self._set(p, "u_ring", ring.tobytes())
            self._set(p, "u_marks", count)
            self._set(p, "u_tile", (np.zeros((64, 4), "f4") if tiles is None else tiles).tobytes())
            self._set(p, "u_mark", (np.zeros((10, 4), "f4") if marks is None else marks).tobytes())
            self._set(p, "u_face", (np.zeros((10, 2), "f4") if faces is None else faces).tobytes())
            self._set(p, "u_hover", (0.0, 0.0, 0.0, 0.0) if hover is None else (hover[0], hover[1], 1.0, 0.0))
            self._set(p, "u_sel", (0.0, 0.0, 0.0, 0.0) if sel is None else (sel[0], sel[1], 1.0, 0.0))
        self._set(self.p_mesh, "u_see", spots.tobytes())
        self._set(self.p_mesh, "u_nsee", min(10, len(see)))

    # ------------------------------------------------------------ a unit's picture for the HUD
    def portrait(self, utype, side, size, yaw_cam, pitch, focal_per_px, target_z=0.40, centre_y=0.52):
        """One unit on a transparent background, as a pygame surface of size x size."""
        ctx = self.ctx
        big = size * 4
        cam = Camera(yaw_cam, pitch, 1.0, dist=9.0, focal=big * focal_per_px, centre=(big / 2, big * centre_y),
                     target_z=target_z)
        vp = view_projection(cam, (big, big), (0.0, 0.0, 1.0))
        col = ctx.renderbuffer((big, big), 4, dtype="f4")
        dep = ctx.depth_renderbuffer((big, big))
        fbo = ctx.framebuffer([col], dep)
        fbo.use()
        fbo.clear(0, 0, 0, 0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.board(False)
        p = self.p_mesh
        for name, value in (("u_view_proj", mat(vp)), ("u_light", mat(FIT)), ("u_eye", tuple(cam.pos)),
                            ("u_sun_dir", self._icon_sun(cam)), ("u_time", 0.0), ("u_shadow", 0), ("u_shadow_taps", 1),
                            ("u_haze_start", 1000.0), ("u_fade", 0)):
            self._set(p, name, value)
        self.shadow_tex.use(0)
        m = self.units[(utype, side)]
        m["ins"].write(np.array((0, 0, 0, SIZE[KINDS[utype]], math.pi if side == Side.AI else 0.0, 1, 1, 1), "f4").tobytes())
        for name, value in (("u_anim", 0), ("u_idle", 0.0), ("u_shot", -1.0), ("u_kind", m["kind"]), ("u_wrap", 0.35),
                            ("u_grain", m["grain"])):
            self._set(p, name, value)
        m["vao"].render(instances=1)
        a = np.frombuffer(fbo.read(components=4, dtype="f4"), "f4").reshape(big, big, 4)[::-1]
        for t in (fbo, col, dep):
            t.release()
        self._cast = None
        a = a.reshape(size, 4, size, 4, 4).mean(axis=(1, 3))                      # smooth edges (colour is premultiplied)
        alpha = a[..., 3]
        rgb = a[..., :3] / np.maximum(alpha[..., None], 1e-4)
        rgb = np.where(rgb < 0.72, rgb, 0.72 + 0.28 * (1.0 - np.exp(-(rgb - 0.72) / 0.45)))
        rgb = np.clip(rgb, 0, 1) ** (1 / 2.2)
        rgba = (np.dstack((rgb, np.clip(alpha, 0, 1))) * 255 + 0.5).astype(np.uint8)
        return pygame.image.frombuffer(rgba.tobytes(), (size, size), "RGBA").copy()

    @staticmethod
    def _icon_sun(cam):
        d = -cam.fwd * 0.55 + cam.right * 0.75 + np.array((0.0, 0.0, 0.55))         # from the viewer's right and above
        return tuple(d / np.linalg.norm(d))


class GpuBoard(BoardRenderer):
    """`BoardRenderer` for the GPU picture."""

    gpu = True
    start_zoom = 0.90                               # the match opens a little closer than the CPU picture

    def __init__(self, art, ctx, quality="high"):
        super().__init__(art)
        self.ctx = ctx
        self.stage = Stage(ctx, quality)
        self.fx = Effects()
        self.world_surf = self                      # the app only asks "is there a 3D picture behind the HUD?"
        self._cam = None
        self._view = None
        self._reset()

    def _reset(self):
        self.fx.clear()
        self._yaw.clear()
        self._aim = {}                              # unit id -> (yaw to face, until)
        self._fired = {}                            # unit id -> when it shoots
        self._burrow = {}                           # unit id -> (start, duration)

    @property
    def quality(self):
        return self.stage.quality

    def cycle_quality(self):
        self.stage.set_quality(QUALITIES[(QUALITIES.index(self.stage.quality) + 1) % 3])
        return self.stage.quality

    # ------------------------------------------------------------ pictures for the HUD
    def icon(self, utype, side, size):
        yaw = math.radians(52.0) + (math.pi if side == Side.AI else 0.0)
        return self.stage.portrait(utype, side, size, yaw, math.radians(22.0), 7.4 if utype == UnitType.TANK else 9.6)

    def side_view(self, utype, size):
        """The tank that drives along the loading bar."""
        return self.stage.portrait(utype, Side.HUMAN, size, math.radians(14.0), math.radians(16.0), 6.6, 0.40, 0.55)

    # ------------------------------------------------------------ what just happened
    @staticmethod
    def _world(cell_or_pos):
        return np.array((cell_or_pos[1] - 3.5, 3.5 - cell_or_pos[0], 0.0))

    def _muzzle(self, unit, yaw):
        m = self.stage.muzzle[unit.unit_type]
        c, s = math.cos(yaw), math.sin(yaw)
        base = self._world(cell_of(unit.pos))
        return base + (m[0] * c - m[1] * s, m[0] * s + m[1] * c, m[2]), np.array((c, s, 0.0))

    def on_action(self, played, happened, view, now):
        """Schedule the effects for a played action. Returns the seconds until its hits land (the numbers wait for it)."""
        if view is not self._view:
            self._view = view
            self._reset()
        a, fx = played.action, self.fx
        unit = played.before.unit(a.unit_id) if a.unit_id else None
        if unit is None or a.target is None:
            return 0.0
        src, dst = cell_of(unit.pos), (a.target.row, a.target.col)
        here, there = self._world(src), self._world(dst)
        delay = 0.0
        if a.kind == ActionKind.MOVE:
            slide = view.slides.get(unit.id)
            dur = slide.duration if slide else 0.3
            steps = max(1, abs(src[0] - dst[0]) + abs(src[1] - dst[1]))
            for i in range(steps * 2):
                k = i / (steps * 2)
                fx.dust(here + (there - here) * k, now + dur * k, 3 if unit.unit_type == UnitType.TANK else 2, 0.07)
            for i in range(1, steps * 4):
                fx.move_dot(here + (there - here) * (i / (steps * 4)), now + dur * i / (steps * 4), DOT[unit.side])
        elif a.kind == ActionKind.BURROW:
            dur = 0.75
            slide = view.slides.get(unit.id)
            if slide:
                slide.duration = dur
            self._burrow[unit.id] = (now, dur)
            fx.dirt(here, now)
            for i in range(1, 7):
                fx.dirt(here + (there - here) * (i / 7), now + dur * (0.2 + 0.6 * i / 7), 3)
            fx.dirt(there, now + dur * 0.78, 22)
            fx.shake(now + dur * 0.78, 2.0, 0.2)
        elif a.kind == ActionKind.ATTACK:
            yaw = math.atan2(there[1] - here[1], there[0] - here[0])
            if unit.unit_type == UnitType.TANK:
                yaw = _facing_yaw(unit.facing)
            self._aim[unit.id] = (yaw, now + 1.2)
            fire = now + (0.06 if unit.unit_type == UnitType.TANK else 0.20)      # first it turns
            self._fired[unit.id] = fire
            start, ahead = self._muzzle(unit, yaw)
            aim = there + (0.0, 0.0, 0.34)
            delay = self._shot(unit.unit_type, start, ahead, aim, there, fire) - now
        elif a.kind == ActionKind.AIRSTRIKE:
            self._aim[unit.id] = (math.atan2(there[1] - here[1], there[0] - here[0]), now + 1.2)
            self._fired[unit.id] = now + 0.15
            start = here + (0.0, 0.0, 0.62)
            fx.muzzle(start, (0.0, 0.0, 1.0), now + 0.15, 1.4)                      # the flare that calls it in
            fx.tracer(start, start + (0.0, 0.0, 4.5), now + 0.15, 0.35, 0.035, 0.9, (3.8, 0.9, 0.3))
            land = now + 0.80
            for i, cell in enumerate(happened.strike_cells):
                at = self._world(cell)
                t = land + 0.09 * i
                fx.tracer(at + (-1.4, 1.0, 6.5), at + (0, 0, 0.1), t - 0.34, 0.34, 0.055, 1.1, (3.4, 1.7, 0.6))
                fx.blast(at, t, 0.95)
            delay = land + 0.04 - now
        for hit in happened.hits:
            if hit.died:
                fx.blast(self._world(cell_of(hit.unit.pos)), now + delay + 0.05, 0.9)
        return delay

    def _lift(self, start, aim):
        """How much a shot from `start` to `aim` has to arc to clear the boulders under it (0 when none is in the way)."""
        lift = 0.0
        for cell in WALLS:
            rock = self._world(cell)[:2]
            for i in range(1, 40):
                k = i / 40
                p = start + (aim - start) * k
                if math.hypot(*(p[:2] - rock)) < BOULDER_REACH:
                    lift = max(lift, (BOULDER_TOP - p[2]) / (4.0 * k * (1.0 - k)))
        return min(lift, 2.0)

    def _shot(self, utype, start, ahead, aim, ground, t):
        """One unit's attack from `start` to `aim`, leaving at time `t`. Returns when it arrives."""
        fx = self.fx
        side = np.array((-ahead[1], ahead[0], 0.0))
        lift = self._lift(start, aim)
        if utype == UnitType.TANK:
            land = t + 0.14
            fx.muzzle(start, ahead, t, 1.7)
            fx.tracer(start, aim, t, 0.14, 0.050, 0.7, arc=lift)
            fx.hit(aim, land, 1.3)
            fx.dust(ground, land, 10, 0.14, 1.5)
            fx.ring(ground, land, 0.75)
            fx.shake(t, 2.5, 0.18)
            fx.shake(land, 4.0)
        elif utype == UnitType.SNIPER:
            land = t + 0.05
            fx.muzzle(start, ahead, t, 1.0)
            fx.beam(start, aim, t, 0.42, 0.022, (2.6, 2.3, 1.6), arc=lift)
            fx.tracer(start, aim, t, 0.06, 0.040, 1.2, (4.0, 3.4, 2.0), arc=lift)
            fx.hit(aim, land, 0.95)
            fx.shake(land, 1.5, 0.15)
        elif utype == UnitType.SCOUT:
            land = t + 0.07
            for i, off in enumerate((-0.07, 0.06, -0.01)):
                fx.muzzle(start, ahead, t + 0.11 * i, 0.75)
                fx.tracer(start, aim + side * off + (0, 0, off), t + 0.11 * i, 0.07, 0.030, 0.45)
                fx.hit(aim + side * off, land + 0.11 * i, 0.5)
        elif utype == UnitType.BOMBER:
            land = t + 0.34
            fx.muzzle(start, ahead, t, 1.2)
            fx.smoke(start - ahead * 0.55, t, 8, 0.09, (0.45, 0.40, 0.33), 0.55, 0.25, 0.6, 0.8)    # back blast
            fx.tracer(start, aim, t, 0.34, 0.050, 0.28, (3.8, 1.7, 0.5), arc=max(0.30, lift))
            fx.trail(start, aim, t, 0.34, arc=max(0.30, lift))
            fx.blast(ground, land, 0.75)
        else:                                                   # the miner's drill, up close
            land = t + 0.22
            tip = ground + (-ahead[0] * 0.24, -ahead[1] * 0.24, 0.34)
            for i in range(8):
                fx.sparks(tip, t + 0.08 * i, 7, 1.7, size=0.018, life=0.3)
                fx.flash(tip, t + 0.08 * i, 0.11, life=0.07)
            fx.smoke(tip, land, 6, 0.08, (0.30, 0.24, 0.17))
            fx.shake(land, 2.0, 0.4)
        return land

    # ------------------------------------------------------------ the frame
    def _turns(self, state, view, now):
        dt = 0.0 if self._yaw_t is None else max(0.0, min(0.1, now - self._yaw_t))
        self._yaw_t = now
        for u in state.units:
            cur = self._yaw.get(u.id)
            aim = self._aim.get(u.id)
            if u.unit_type == UnitType.TANK:
                target = _facing_yaw(u.facing)
            elif u.id in view.slides:
                a, b = view.slides[u.id].path[0], view.slides[u.id].path[-1]
                target = math.atan2(-(b[0] - a[0]), b[1] - a[1]) if a != b else (cur or 0.0)
            elif aim and now < aim[1]:
                target = aim[0]
            else:
                target = cur if cur is not None else (0.0 if u.side == Side.HUMAN else math.pi)
            self._yaw[u.id] = target if cur is None else (_turn(cur, target, dt * 14.0) if dt else cur)
        self._danger, self._aim_dmg = self._aim_preview(state, view)

    def _placed(self, u, view, now):
        """Where a unit is this frame: x, y, z."""
        row, col = self.unit_pos(u, view, now)
        x, y, z = col - 3.5, 3.5 - row, 0.0
        if u.id in view.slides:
            b = self._burrow.get(u.id)
            if b and now < b[0] + b[1]:
                k = max(0.0, min(1.0, (now - b[0]) / b[1]))
                z = -1.25 * min(1.0, math.sin(math.pi * k) * 1.5)
            elif u.unit_type != UnitType.TANK:
                z = 0.07 * abs(math.sin(now * 20.0 + len(u.id)))
        return x, y, z

    def _tiles(self, view):
        tiles = np.zeros((64, 4), "f4")

        def put(cell, colour, style):
            tiles[(7 - cell[0]) * 8 + cell[1]] = (colour[0] / 255, colour[1] / 255, colour[2] / 255, style)

        opts = view.options
        if opts:
            for c in opts.moves:
                put(c, K.HL_MOVE, TILE_MOVE)
            for c in opts.burrows:
                put(c, K.HL_BURROW, TILE_BURROW)
            for c in opts.attacks:
                put(c, K.HL_ATTACK, TILE_ATTACK)
            for c in opts.strike:
                put(c, K.HL_STRIKE, TILE_STRIKE)
            if opts.strike and view.hover in opts.strike:
                for c in airstrike_area(view.hover):
                    put(c, K.HL_ATTACK, TILE_BLAST)
        return tiles

    def draw(self, dst, state, view, now):
        """Get the 3D frame ready and draw the flat overlays on `dst` (the transparent logical surface)."""
        if view is not self._view:
            self._view = view
            self._reset()
        self._turns(state, view, now)
        sx, sy = self.fx.shake_at(now)
        cam = P.CAM
        if sx or sy:
            cam = Camera(cam.yaw, cam.pitch, cam.zoom, cam.pan, dist=cam.dist, centre=(cam.cx + sx, cam.cy + sy))
            P.set_camera(cam)                           # the overlays shake with the picture (the scene resets it next frame)

        drawn, marks, faces, see = [], np.zeros((10, 4), "f4"), np.zeros((10, 2), "f4"), []
        for i, u in enumerate(state.units[:10]):
            x, y, z = self._placed(u, view, now)
            flash = any(f.unit_id == u.id and f.t0 <= now for f in view.flashes)
            glow = 1.0
            if view.selected == u.id:
                glow = 1.20 + 0.12 * math.sin(now * 6.0)
            elif view.hover is not None and view.hover == cell_of(u.pos) and u.id not in view.slides:
                glow = 1.18
            tint = (2.9, 2.3, 2.0) if flash else (glow, glow, glow)
            fired = self._fired.get(u.id)
            shot = now - fired if fired is not None and now - fired < 1.6 else -1.0
            key = (u.unit_type, u.side)
            drawn.append((key, x, y, z, SIZE[KINDS[u.unit_type]], self._yaw[u.id], tint, shot))
            flags = (1 if view.selected == u.id else 0) | (2 if u.id in self._danger else 0)
            marks[i] = (x, y, 1.0 if u.side == Side.AI else 0.0, flags)
            if u.unit_type == UnitType.TANK:
                dr, dc = u.facing.value
                faces[i] = (dc, -dr)
            see.append((x, y))
        for g in view.ghosts:                                   # just killed: still standing until the hit, then it sinks
            k = max(0.0, min(1.0, (now - g.t0) / g.life))
            x, y = g.unit.pos.col - 3.5, 3.5 - g.unit.pos.row
            yaw = self._yaw.get(g.unit.id, 0.0 if g.unit.side == Side.HUMAN else math.pi)
            tint = (1.0, 1.0, 1.0) if k == 0.0 else (2.2 * (1 - k) + 0.15, 1.2 * (1 - k) + 0.1, 0.9 * (1 - k) + 0.08)
            drawn.append(((g.unit.unit_type, g.unit.side), x, y, -0.55 * k,
                          SIZE[KINDS[g.unit.unit_type]] * (1.0 - 0.55 * k), yaw, tint, -1.0))

        sel = state.unit(view.selected) if view.selected else None
        hover = None if view.hover is None else self._world(view.hover)[:2]
        rings = list(self.fx.rings_at(now))
        self.stage.drawn = drawn
        self.stage.board(True, self._tiles(view), marks, faces, min(10, len(state.units)), hover,
                         None if sel is None or sel.id in view.slides else self._world(cell_of(sel.pos))[:2], rings, see)
        self.stage.fx_rows = self.fx.instances(now, cam.pos)
        self._cam = cam

        # ------------------------------------------------ overlays (logical resolution)
        self._boxes(state, view, now, cam)
        self._capture_pips(dst, state)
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
            pygame.draw.rect(dst, (8, 10, 20, 210), r.inflate(8, 4), border_radius=5)
            dst.blit(label, r)
        for t in view.texts:
            k = (now - t.t0) / t.life
            if k < 0.0:
                continue
            x, y = t.pos
            y -= 18 * (1 - (1 - k) ** 2)
            s = font.render(t.text, t.color, 2, (0, 0, 0))
            if k > 0.6:
                s = s.copy()
                s.set_alpha(int(255 * (1 - (k - 0.6) / 0.4)))
            dst.blit(s, s.get_rect(midbottom=(int(x), int(y))))

    def _boxes(self, state, view, now, cam):
        """Each unit's screen box, so it can be clicked on its body as well as on its tile."""
        boxes = {}
        for u in state.units:
            x, y, z = self._placed(u, view, now)
            lo, hi = self.stage.box[u.unit_type]
            yaw = self._yaw.get(u.id, 0.0)
            c, s = math.cos(yaw), math.sin(yaw)
            pts = [(x + px * c - py * s, y + px * s + py * c, z + pz)
                   for px in (lo[0], hi[0]) for py in (lo[1], hi[1]) for pz in (lo[2], hi[2])]
            sx, sy, _ = cam.project(pts)
            w = (sx.max() - sx.min()) * 0.12                    # the corners of the box are mostly air
            boxes[u.id] = (float(sx.min() + w), float(sy.min()), float(sx.max() - w), float(sy.max()))
        self.unit_boxes = boxes

    def head_screen(self, u, view, now):
        x, y, z = self._placed(u, view, now)
        px, py, _ = P.CAM.project((x, y, max(0.0, z) + self.stage.head[u.unit_type]))
        return float(px[0]), float(py[0])

    def _hp_bar(self, dst, u, view, now):
        b = self._burrow.get(u.id)
        if b and u.id in view.slides:
            return                                             # under the ground
        cx, ty = self.head_screen(u, view, now)
        cx, top = int(round(cx)), int(round(ty)) - 4
        hov = view.hover is not None and view.hover == cell_of(u.pos) and u.id not in view.slides
        sel = view.selected == u.id
        w, h = 20, 3
        x = cx - w // 2 + 3
        mx = MAX_HP[u.unit_type]
        frac = max(0.0, min(1.0, u.hp / mx))
        pal = team_palette(u.side)
        pygame.draw.rect(dst, (10, 12, 22, 180), (x - 7, top - 1, w + 9, h + 2), border_radius=2)
        pygame.draw.rect(dst, pal["light"], (x - 5, top, 3, h))
        fill = max(1, int(round(w * frac))) if u.hp > 0 else 0
        col = hp_color(frac)
        pygame.draw.rect(dst, (52, 58, 80, 220), (x, top, w, h), border_radius=2)
        if fill:
            pygame.draw.rect(dst, col, (x, top, fill, h), border_radius=2)
            pygame.draw.line(dst, tuple(min(255, v + 80) for v in col), (x, top), (x + fill - 1, top))
        if mx <= 12:
            for i in range(1, mx):
                dx = int(round(w * i / mx))
                if 0 < dx < w:
                    pygame.draw.line(dst, (10, 12, 22, 180), (x + dx, top + 1), (x + dx, top + h - 1), 1)
        if hov or sel:
            font.draw(dst, f"{u.hp}/{mx}", (cx, top - 10), (255, 255, 255), shadow=(0, 0, 0), anchor="midtop")
        if sel:
            by = int(top - 21 + round(math.sin(now * 6.0) * 2))
            pygame.draw.polygon(dst, (10, 12, 24), [(cx - 6, by - 1), (cx + 6, by - 1), (cx, by + 7)])
            pygame.draw.polygon(dst, K.HL_SELECT, [(cx - 4, by), (cx + 4, by), (cx, by + 5)])

    def draw_backdrop(self, now, zoom=0.62, centre=None):
        """The menus: the bare island seen from a slowly circling camera."""
        self._cam = Camera(math.radians(30.0) + now * 0.06, math.radians(24.0), zoom, (0.0, 0.0), centre=centre)
        self.stage.drawn, self.stage.fx_rows = [], np.zeros((0, 12), "f4")
        self.stage.board(False)
        self.unit_boxes = {}

    def render_into(self, target, size, rect, now):
        self.stage.render(target, size, (self._cam or P.CAM, rect), now)


def swatch(colour):
    """The legend's sample of a highlight: a rounded tile like the ones painted on the board."""
    s = new_surface(K.TW, K.TH)
    r = s.get_rect().inflate(-6, -2)
    pygame.draw.rect(s, (*colour, 110), r, border_radius=r.h // 4)
    pygame.draw.rect(s, (*colour, 255), r, max(2, K.TH // 8), border_radius=r.h // 4)
    return s


class GpuWindow:
    """The OpenGL window: the 3D picture, then the logo layer and the HUD laid over it."""

    def __init__(self, size, any_card=False):
        for attr, value in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                            (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
                            (pygame.GL_SWAP_CONTROL, 0)):
            pygame.display.gl_set_attribute(attr, value)
        self.surface = pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE, vsync=0)
        self.ctx = moderngl.create_context(require=330)
        self.card = self.ctx.info["GL_RENDERER"]
        if not any_card and any(word in self.card.lower() for word in SOFTWARE):
            raise RuntimeError(f"no graphics card to draw with ({self.card})")
        ctx = self.ctx
        self.p_top = ctx.program(vertex_shader=SH.TEXT_VS, fragment_shader=SH.TEXT_FS)
        self.p_hud = ctx.program(vertex_shader=SH.TEXT_VS, fragment_shader=SH.HUD_FS)
        self.q_top, self.q_hud = ctx.vertex_array(self.p_top, []), ctx.vertex_array(self.p_hud, [])
        self._tex = {}
        self._layer = None

    def _texture(self, name, surf):
        size = surf.get_size()
        tex = self._tex.get(name)
        if tex is None or tex.size != size:
            if tex is not None:
                tex.release()
            tex = self._tex[name] = self.ctx.texture(size, 4)
            tex.repeat_x = tex.repeat_y = False
        tex.write(pygame.image.tobytes(surf, "RGBA"))
        return tex

    def _lay(self, prog, quad, tex, size, rect):
        (w, h), (x, y, rw, rh) = size, rect
        tex.use(0)
        prog["u_tex"].value = 0
        prog["u_rect"].value = (-1 + 2 * x / w, 1 - 2 * (y + rh) / h, 2 * rw / w, 2 * rh / h)
        quad.render(moderngl.TRIANGLE_STRIP, vertices=4)

    def compose(self, target, size, viewport, board, logical, draw_top, now):
        """The whole picture into `target` (the window, or an off-screen buffer for a screenshot)."""
        ctx, vp = self.ctx, viewport
        size = (max(1, size[0]), max(1, size[1]))            # a minimised window can report nothing
        target.viewport = (0, 0, *size)
        if board is not None:
            board.render_into(target, size, (vp.x, vp.y, vp.scale), now)
        else:
            target.use()
            ctx.clear(4 / 255, 6 / 255, 12 / 255)
        target.use()
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        if draw_top is not None:                             # the menu's logo, at up to 1280x720
            k = min(2.0, vp.scale)
            want = (max(1, int(K.LOGICAL_W * k)), max(1, int(K.LOGICAL_H * k)))
            if self._layer is None or self._layer.get_size() != want:
                self._layer = pygame.Surface(want, pygame.SRCALPHA)
            self._layer.fill((0, 0, 0, 0))
            draw_top(self._layer, want[0] / K.LOGICAL_W, now)
            tex = self._texture("top", self._layer)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._lay(self.p_top, self.q_top, tex, size, (vp.x, vp.y, vp.w, vp.h))
        tex = self._texture("hud", logical)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.p_hud["u_scale"].value = float(vp.scale)
        self._lay(self.p_hud, self.q_hud, tex, size, (vp.x, vp.y, vp.w, vp.h))
        ctx.disable(moderngl.BLEND)

    def capture(self, size, viewport, board, logical, draw_top, now):
        """The picture at `size`, as a pygame surface."""
        ctx = self.ctx
        buf = ctx.renderbuffer(size, 3)
        fbo = ctx.framebuffer([buf])
        self.compose(fbo, size, viewport, board, logical, draw_top, now)
        pic = pygame.image.frombuffer(fbo.read(components=3), size, "RGB")
        pic = pygame.transform.flip(pic, False, True)
        fbo.release()
        buf.release()
        return pic
