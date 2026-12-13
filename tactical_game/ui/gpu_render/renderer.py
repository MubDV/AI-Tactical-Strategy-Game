"""Draws the scene with OpenGL: shadow map, instanced models and grass, sky, glow, colour grade."""
from __future__ import annotations

import math

import moderngl
import numpy as np

from . import meshes as M
from . import scene as S
from . import shaders as SH

SHADOW_SIZE = 4096
TAPS = {"low": 6, "medium": 14, "high": 26}
SAMPLES = {"low": 1, "medium": 4, "high": 4}
ANIM = {"tank": 1, "miner": 2, "scout": 3, "sniper": 4, "bomber": 5}      # which small movements a unit makes


def look_at(eye, target):
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, (0.0, 0.0, 1.0))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov_y, aspect, near, far):
    t = 1.0 / math.tan(fov_y / 2.0)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = t / aspect, t
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(half_x, half_y, near, far):
    m = np.eye(4)
    m[0, 0], m[1, 1] = 1.0 / half_x, 1.0 / half_y
    m[2, 2], m[2, 3] = -2.0 / (far - near), -(far + near) / (far - near)
    return m


def mat(m):
    return m.T.astype("f4").tobytes()


class View:
    """The orbit camera."""

    def __init__(self, mode="meadow"):
        self.mode = mode
        self.reset()

    def reset(self):
        if self.mode == "showroom":                                 # close to the units
            self.yaw, self.pitch, self.dist, self.fov = 0.0, math.radians(31.0), 9.0, math.radians(30.0)
            self.target = np.array((0.0, 0.0, 0.40))
        elif self.mode == "meadow":                                 # the reference picture's own camera
            self.yaw, self.pitch, self.dist, self.fov = S.REF["yaw"], S.REF["pitch"], S.REF["dist"], S.REF["fov"]
            self.target = np.array(S.REF["target"], float)
        else:
            self.yaw, self.pitch, self.dist, self.fov = S.HEADING, math.radians(31.0), 17.0, math.radians(33.0)
            self.target = np.r_[S.FORWARD * 0.35, 0.0]

    def eye(self):
        fwd = np.array([-math.sin(self.yaw), math.cos(self.yaw)])
        flat = math.cos(self.pitch) * self.dist
        return self.target + np.array([-fwd[0] * flat, -fwd[1] * flat, math.sin(self.pitch) * self.dist])

    def orbit(self, dx, dy):
        self.yaw -= dx * 0.006
        self.pitch = min(math.radians(80), max(math.radians(8), self.pitch + dy * 0.004))

    def pan(self, dx, dy, height):
        k = 2 * math.tan(self.fov / 2) * self.dist / max(1, height)
        fwd = np.array([-math.sin(self.yaw), math.cos(self.yaw), 0.0])
        right = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        self.target += -right * dx * k + fwd * dy * k / max(0.35, math.sin(self.pitch))
        self.target[:2] = np.clip(self.target[:2], -6, 6)

    def zoom(self, steps):
        self.dist = min(45.0, max(4.0, self.dist * 0.9 ** steps))


class Renderer:
    def __init__(self, ctx, scene, quality="high"):
        self.ctx, self.scene = ctx, scene
        prog = lambda v, f: ctx.program(vertex_shader=v, fragment_shader=f)                       # noqa: E731
        self.p_mesh = prog(SH.MESH_VS, SH.MESH_FS)
        self.p_terrain = prog(SH.TERRAIN_VS, SH.TERRAIN_FS)
        self.p_shadow = prog(SH.SHADOW_VS, SH.SHADOW_FS)
        self.p_sky = prog(SH.QUAD_VS, SH.SKY_FS)
        self.p_bright = prog(SH.QUAD_VS, SH.BRIGHT_FS)
        self.p_blur = prog(SH.QUAD_VS, SH.BLUR_FS)
        self.p_final = prog(SH.QUAD_VS, SH.FINAL_FS)
        self.quads = {p: ctx.vertex_array(p, []) for p in (self.p_sky, self.p_bright, self.p_blur, self.p_final)}

        d = 0.78 * S.RIGHT + 0.42 * S.FORWARD                                 # a low sun from the right and a little behind
        d /= np.linalg.norm(d)
        el = math.radians(31.0)
        self.sun = np.array([d[0] * math.cos(el), d[1] * math.cos(el), math.sin(el)])
        middle = np.zeros(3) if scene.mode == "meadow" else np.array([0.0, 0.0, -3.5])      # the island hangs low
        view = look_at(middle + self.sun * 30.0, middle)
        self.light = ortho(*((15.0, 11.0) if scene.mode == "meadow" else (11.0, 10.5)), 8.0, 55.0) @ view

        self.shadow_tex = ctx.depth_texture((SHADOW_SIZE, SHADOW_SIZE))
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.repeat_x = self.shadow_tex.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)

        ao = (np.clip(scene.ao, 0, 1) * 255).astype("u1")
        self.ao_tex = ctx.texture((S.AO_SIZE, S.AO_SIZE), 1, ao.tobytes())
        self.ao_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.ao_tex.repeat_x = self.ao_tex.repeat_y = False

        V, F = scene.terrain()
        self.terrain_faces = len(F)
        self.terrain = ctx.vertex_array(self.p_terrain, [(ctx.buffer(V.tobytes()), "3f 3f", "in_pos", "in_nrm")],
                                        index_buffer=ctx.buffer(F.tobytes()), index_element_size=4)
        self.models = [self._model(n, scene.meshes[n], np.array(items, "f4"), n not in scene.no_shadow)
                       for n, items in scene.items.items()]
        self.quality = None
        self.show_units = True
        self.idle, self.fired = True, None          # idle motion on or off; when the units last fired
        self.haze_start, self.tilt = 16.5, 0.6       # where the haze begins (tiles from the camera); blur at top and bottom
        self.plants = []
        self.set_quality(quality)
        self.size = None
        self._targets = []

    def _model(self, name, geo, inst, casts):
        verts, faces = geo.packed()
        vbo, ibo = self.ctx.buffer(verts.tobytes()), self.ctx.buffer(faces.tobytes())
        ins = self.ctx.buffer(inst.tobytes())
        main = self.ctx.vertex_array(
            self.p_mesh, [(vbo, "3f 3f 3f 1f", "in_pos", "in_nrm", "in_col", "in_sway"),
                          (ins, "3f 1f 1f 3f/i", "i_pos", "i_scale", "i_yaw", "i_tint")],
            index_buffer=ibo, index_element_size=4, skip_errors=True)
        shadow = self.ctx.vertex_array(
            self.p_shadow, [(vbo, "3f 24x 1f", "in_pos", "in_sway"), (ins, "3f 1f 1f 12x/i", "i_pos", "i_scale", "i_yaw")],
            index_buffer=ibo, index_element_size=4) if casts else None
        if name.startswith(("unit_tank", "tank_")):
            kind, wrap, grain = 3, 0.12, 0.0
        elif name.startswith(("pine", "tree", "bush", "tuft", "flower")):
            kind, wrap, grain = 1, 0.55, 0.0
        elif name.startswith(("rock", "stone", "cabin", "pole", "island", "islet")):
            kind, wrap, grain = 2, 0.22, 0.05
        else:
            kind, wrap, grain = 0, 0.15, 0.0
        anim = ANIM.get(name.removeprefix("unit_").split("_")[0], 0)
        return dict(name=name, anim=anim, vao=main, shadow=shadow, ins=ins, count=len(inst), tris=len(faces) * len(inst), kind=kind, wrap=wrap,
                    grain=grain)

    def set_quality(self, quality):
        if quality == self.quality:
            return
        self.quality = quality
        for m in self.plants:
            m["vao"].release()
        tufts, flowers = self.scene.grass(quality)
        self.plants = [self._model(f"tuft{v}", M.tuft(v), inst, False) for v, inst in tufts.items()]
        self.plants += [self._model(f"flower{c}", M.flower(S.FLOWER_COLOURS[c]), inst, False) for c, inst in flowers.items()]
        self.shadows_dirty = True
        self.size = None

    @property
    def triangles(self):
        return self.terrain_faces + sum(m["tris"] for m in self.models + self.plants)

    def _resize(self, size):
        if size == self.size:
            return
        for t in self._targets:
            t.release()
        ctx, (w, h) = self.ctx, size
        samples = min(SAMPLES[self.quality], ctx.max_samples)
        samples = samples if samples > 1 else 0
        col = ctx.renderbuffer(size, 4, samples=samples, dtype="f2")
        dep = ctx.depth_renderbuffer(size, samples=samples)
        self.msaa = ctx.framebuffer([col], dep)
        self.hdr_tex = ctx.texture(size, 4, dtype="f2")
        self.hdr = ctx.framebuffer([self.hdr_tex])
        small = (max(1, w // 4), max(1, h // 4))
        self.small = small
        self.bloom_tex = [ctx.texture(small, 4, dtype="f2") for _ in range(2)]
        self.bloom = [ctx.framebuffer([t]) for t in self.bloom_tex]
        self.soft_tex = [ctx.texture(small, 4, dtype="f2") for _ in range(2)]
        self.soft = [ctx.framebuffer([t]) for t in self.soft_tex]
        for t in [self.hdr_tex] + self.bloom_tex + self.soft_tex:
            t.repeat_x = t.repeat_y = False
        self._targets = [self.msaa, col, dep, self.hdr, self.hdr_tex, *self.bloom, *self.bloom_tex, *self.soft, *self.soft_tex]
        self.size = size

    @staticmethod
    def _set(prog, name, value):
        if name in prog:
            if isinstance(value, bytes):
                prog[name].write(value)
            else:
                prog[name].value = value

    def _camera(self, size, view):
        """The view-projection matrix and where the camera is."""
        eye = view.eye()
        return perspective(view.fov, size[0] / size[1], 0.5, 120.0) @ look_at(eye, view.target), eye

    def _casters(self):
        """Draw everything that casts a shadow into the bound shadow map."""
        for m in self.models:
            if m["shadow"] is not None and (self.show_units or not m["name"].startswith("unit_")):
                m["shadow"].render(instances=m["count"])

    def _shadows(self):
        if not self.shadows_dirty:                   # nothing that casts a shadow moves much, so it is drawn once
            return
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        self._set(self.p_shadow, "u_light", mat(self.light))
        self._set(self.p_shadow, "u_time", 0.0)
        self._casters()
        self.shadows_dirty = False

    def _after_scene(self, vp, eye, now):
        """For things drawn over the scenery, with the same camera, before the glow (the game's units and effects)."""

    def render(self, target, size, view, now):
        ctx = self.ctx
        self._resize(size)
        vp, eye = self._camera(size, view)
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)

        self._shadows()

        self.msaa.use()
        self.msaa.clear(0, 0, 0, 1, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST)
        self._set(self.p_sky, "u_inv", mat(np.linalg.inv(vp)))
        self._set(self.p_sky, "u_eye", tuple(eye))
        self._set(self.p_sky, "u_sun_dir", tuple(self.sun))
        self._set(self.p_sky, "u_time", now)
        self._set(self.p_sky, "u_meadow", 1.0 if self.scene.mode == "meadow" else 0.0)
        self.quads[self.p_sky].render(vertices=3)
        ctx.enable(moderngl.DEPTH_TEST)

        self.shadow_tex.use(0)
        self.ao_tex.use(1)
        for p in (self.p_mesh, self.p_terrain):
            self._set(p, "u_view_proj", mat(vp))
            self._set(p, "u_light", mat(self.light))
            self._set(p, "u_eye", tuple(eye))
            self._set(p, "u_sun_dir", tuple(self.sun))
            self._set(p, "u_time", now)
            self._set(p, "u_shadow", 0)
            self._set(p, "u_ao", 1)
            self._set(p, "u_shadow_taps", TAPS[self.quality])
            self._set(p, "u_haze_start", self.haze_start)
        self.terrain.render()
        turn = 0
        for m in self.models + self.plants:
            if not self.show_units and m["name"].startswith("unit_"):
                continue
            shot = -1.0
            if m["anim"] and self.fired is not None:      # one after another, so each can be seen
                shot, turn = now - self.fired - 0.22 * turn, turn + 1
            self._set(self.p_mesh, "u_anim", m["anim"])
            self._set(self.p_mesh, "u_idle", 1.0 if self.idle else 0.0)
            self._set(self.p_mesh, "u_shot", shot)
            self._set(self.p_mesh, "u_kind", m["kind"])
            self._set(self.p_mesh, "u_wrap", m["wrap"])
            self._set(self.p_mesh, "u_grain", m["grain"])
            self._set(self.p_mesh, "u_fade", m.get("fade", 0))
            m["vao"].render(instances=m["count"])

        self._after_scene(vp, eye, now)
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.copy_framebuffer(self.hdr, self.msaa)
        w, h = size
        self.bloom[0].use()
        self.hdr_tex.use(0)
        self._set(self.p_bright, "u_tex", 0)
        self._set(self.p_bright, "u_texel", (1.0 / w, 1.0 / h))
        self.quads[self.p_bright].render(vertices=3)
        for _ in range(2):
            for src, dst, step in ((0, 1, (1.6 / self.small[0], 0.0)), (1, 0, (0.0, 1.6 / self.small[1]))):
                self.bloom[dst].use()
                self.bloom_tex[src].use(0)
                self._set(self.p_blur, "u_tex", 0)
                self._set(self.p_blur, "u_step", step)
                self.quads[self.p_blur].render(vertices=3)
        self.soft[0].use()                                                    # the whole picture, softened
        self.hdr_tex.use(0)
        self._set(self.p_blur, "u_tex", 0)
        self._set(self.p_blur, "u_step", (1.0 / self.small[0], 0.0))
        self.quads[self.p_blur].render(vertices=3)
        self.soft[1].use()
        self.soft_tex[0].use(0)
        self._set(self.p_blur, "u_step", (0.0, 1.0 / self.small[1]))
        self.quads[self.p_blur].render(vertices=3)
        target.use()
        self.hdr_tex.use(0)
        self.bloom_tex[0].use(1)
        self.soft_tex[1].use(2)
        self._set(self.p_final, "u_soft", 2)
        self._set(self.p_final, "u_tilt", self.tilt)
        self._set(self.p_final, "u_tex", 0)
        self._set(self.p_final, "u_bloom", 1)
        self.quads[self.p_final].render(vertices=3)
