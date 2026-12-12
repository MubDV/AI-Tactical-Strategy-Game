"""The GPU render window:  python -m tactical_game.ui.gpu_render   (not used by the game yet)."""
from __future__ import annotations

import argparse
import math
import sys
import time

import moderngl
import pygame

from . import shaders as SH
from .renderer import Renderer, View
from .showroom import Showroom
from .scene import Scene

HELP = "left-drag pan   right-drag orbit   wheel zoom   SPACE spin   M meadow/island   U show units   T close-up   F fire   I idle on/off   1 2 3 quality   0 reset   H hide text   F11 full   F12 photo   ESC quit"


class Overlay:
    """The text box, drawn by pygame and shown as a picture on top."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=SH.TEXT_VS, fragment_shader=SH.TEXT_FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.font = pygame.font.Font(None, 30)
        self.small = pygame.font.Font(None, 22)
        self.tex = None

    def set(self, lines):
        imgs = [(self.small if i == len(lines) - 1 else self.font).render(t, True, c) for i, (t, c) in enumerate(lines)]
        surf = pygame.Surface((max(i.get_width() for i in imgs) + 20, sum(i.get_height() + 3 for i in imgs) + 12), pygame.SRCALPHA)
        surf.fill((10, 14, 26, 170))
        y = 8
        for img in imgs:
            surf.blit(img, (10, y))
            y += img.get_height() + 3
        if self.tex is not None:
            self.tex.release()
        self.tex = self.ctx.texture(surf.get_size(), 4, pygame.image.tobytes(surf, "RGBA"))

    def draw(self, size):
        w, h = self.tex.size
        self.tex.use(0)
        self.prog["u_rect"].value = (-1 + 16 / size[0], 1 - 2 * (h + 8) / size[1], 2 * w / size[0], 2 * h / size[1])
        self.ctx.enable(moderngl.BLEND)
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        self.ctx.disable(moderngl.BLEND)


def main():
    ap = argparse.ArgumentParser(prog="python -m tactical_game.ui.gpu_render")
    ap.add_argument("--frames", type=int, default=0, help="close after this many frames and print the speed")
    ap.add_argument("--quality", choices=("low", "medium", "high"), default="high")
    args = ap.parse_args()
    if sys.platform == "win32":                       # real pixels, not Windows' stretched ones
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    pygame.init()
    for attr, value in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                        (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE), (pygame.GL_SWAP_CONTROL, 0)):
        pygame.display.gl_set_attribute(attr, value)
    desk = pygame.display.get_desktop_sizes()[0]
    pygame.display.set_mode((min(1600, desk[0] - 80), min(900, desk[1] - 120)), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE, vsync=0)
    pygame.display.set_caption("Ground Zero: GPU render")
    ctx = moderngl.create_context(require=330)
    gpu = ctx.info["GL_RENDERER"]
    print("Graphics card in use:", gpu)
    renderer, view, overlay = Renderer(ctx, Scene("meadow"), args.quality), View("meadow"), Overlay(ctx)
    renderer.show_units = False                          # opens like the reference picture; U brings the units in
    built = {"meadow": (renderer, view)}

    show, spin, running = True, False, True
    idle = True
    start = last = mark = time.perf_counter()
    frames = total = 0
    fps, stale = 0.0, True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.MOUSEWHEEL:
                view.zoom(e.y)
            elif e.type == pygame.MOUSEMOTION and e.buttons[2]:
                view.orbit(*e.rel)
            elif e.type == pygame.MOUSEMOTION and (e.buttons[0] or e.buttons[1]):
                view.pan(*e.rel, pygame.display.get_window_size()[1])
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    renderer.set_quality({pygame.K_1: "low", pygame.K_2: "medium", pygame.K_3: "high"}[e.key])
                    stale = True
                elif e.key == pygame.K_m:                        # the other setting, built the first time it is asked for
                    mode = "island" if view.mode == "meadow" else "meadow"
                    if mode not in built:
                        built[mode] = (Renderer(ctx, Scene(mode), renderer.quality), View(mode))
                    quality, units, (renderer, view) = renderer.quality, renderer.show_units, built[mode]
                    renderer.show_units = units
                    renderer.set_quality(quality)
                    stale = True
                elif e.key == pygame.K_t:                        # the units close up, and back
                    mode = "meadow" if view.mode == "showroom" else "showroom"
                    if mode not in built:
                        built[mode] = (Renderer(ctx, Showroom() if mode == "showroom" else Scene(mode), renderer.quality), View(mode))
                    quality, (renderer, view) = renderer.quality, built[mode]
                    renderer.set_quality(quality)
                    stale = True
                elif e.key == pygame.K_u:
                    renderer.show_units = not renderer.show_units
                    renderer.shadows_dirty = True
                elif e.key == pygame.K_f:                        # every unit fires once
                    renderer.fired = time.perf_counter() - start
                elif e.key == pygame.K_i:                        # idle motion off and on, to compare the speed
                    idle = not idle
                    stale = True
                elif e.key == pygame.K_h:
                    show = not show
                elif e.key == pygame.K_SPACE:
                    spin = not spin
                elif e.key == pygame.K_0:
                    view.reset()
                elif e.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
                elif e.key == pygame.K_F12:
                    size = pygame.display.get_window_size()
                    pic = pygame.image.frombuffer(ctx.screen.read(viewport=(0, 0, *size), components=3), size, "RGB")
                    pygame.image.save(pygame.transform.flip(pic, False, True), time.strftime("gpu_render_%H%M%S.png"))
        now = time.perf_counter()
        if spin:
            view.yaw += (now - last) * math.radians(14)
        last = now
        size = pygame.display.get_window_size()
        ctx.screen.viewport = (0, 0, *size)
        renderer.idle = idle
        renderer.render(ctx.screen, size, view, now - start)
        frames += 1
        total += 1
        if now - mark >= 0.5 or stale:
            if not stale:
                fps, mark, frames = frames / (now - mark), now, 0
            lines = [(f"FPS {fps:.0f}" if fps else "FPS ...", (255, 255, 255)),
                     (f"{gpu}", (150, 240, 170) if "NVIDIA" in gpu else (255, 190, 90)),
                     (f"{size[0]}x{size[1]}   {renderer.triangles / 1e6:.2f}M triangles   quality {renderer.quality.upper()}   idle {'ON' if idle else 'OFF'}", (210, 220, 240))]
            if "NVIDIA" not in gpu:
                lines.append(("Not on the NVIDIA card: Windows Settings > Display > Graphics > add python.exe > High performance", (255, 190, 90)))
            lines.append((HELP, (170, 184, 214)))
            overlay.set(lines)
            stale = False
        if show:
            overlay.draw(size)
        pygame.display.flip()
        if args.frames and total >= args.frames:
            print(f"{total} frames, {total / (time.perf_counter() - start):.1f} fps at {size[0]}x{size[1]}")
            running = False
    pygame.quit()


if __name__ == "__main__":
    main()
