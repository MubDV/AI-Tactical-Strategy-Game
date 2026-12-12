"""Save one picture without a window:  python -m tactical_game.ui.gpu_render.still out.png [quality] [width height]"""
import os
import sys
import time

import moderngl
import pygame

from .renderer import Renderer, View
from .scene import Scene


def main():
    mode = "island" if "--island" in sys.argv else "meadow"
    if "--island" in sys.argv:
        sys.argv.remove("--island")
    out = sys.argv[1] if len(sys.argv) > 1 else "gpu_still.png"
    quality = sys.argv[2] if len(sys.argv) > 2 else "high"
    size = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1456, 819)
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception:
        ctx = moderngl.create_standalone_context(require=330, backend="egl")
    t = time.time()
    r = Renderer(ctx, Scene(mode), quality)
    if "NOUNITS" in os.environ:
        r.show_units = False
    fbo = ctx.simple_framebuffer(size, components=3)
    built = time.time() - t
    r.render(fbo, size, View(mode), 2.0)
    data = fbo.read(components=3)
    print(f"{r.triangles / 1e6:.2f}M triangles; built in {built:.1f}s, drawn in {time.time() - t - built:.1f}s")
    pygame.image.save(pygame.transform.flip(pygame.image.frombuffer(data, size, "RGB"), False, True), out)


if __name__ == "__main__":
    main()
