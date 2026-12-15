"""Window, main loop and the scene switch (loading -> menu -> lineup -> match)."""
from __future__ import annotations

if __package__ in (None, ""):                 # started as a plain file (e.g. a Run button): make the package importable
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
    from tactical_game.ui.app import main as _main
    raise SystemExit(_main())

import argparse
import os
import sys
import time
from typing import Optional

import pygame

from tactical_game import rules
from tactical_game import state as state_mod
from tactical_game.search import explain

from . import constants as K
from .art import Art
from .assets import ASSET_DIR, AssetManager
from .gamedata import LETTERS
from .canvas import reset as canvas_reset
from .hud import Hud
from .lineup_scene import LineupScene
from .match_scene import MatchScene
from .menu_scene import LoadingScene
from .cpu_render.renderer import BoardRenderer
from .scaling import Viewport, compute_viewport, window_to_logical

TITLE = "Ground Zero"
_BY_LETTER = {v: k for k, v in LETTERS.items()}


def parse_lineup(text: str) -> tuple:
    """'TSB' -> (TANK, SNIPER, BOMBER). Three distinct letters from T S C B M."""
    text = text.upper()
    if len(text) != 3 or len(set(text)) != 3 or any(ch not in _BY_LETTER for ch in text):
        raise ValueError(f"lineup must be three distinct letters from TSCBM, got {text!r}")
    return tuple(_BY_LETTER[ch] for ch in text)


class App:
    """The window, the main loop and the scenes (lineup -> match). Scenes draw into `self.logical`."""

    def __init__(self, scale: int = 2, human: Optional[str] = None, ai: Optional[str] = None, seed: int = 0,
                 graphics: str = "cpu", quality: str = "high"):
        """`graphics`: "auto" uses the graphics card if it can and the CPU renderer if not; "cpu"; "gpu" insists."""
        human_lineup = parse_lineup(human) if human else None       # bad letters fail before a window opens
        ai_lineup = parse_lineup(ai or "TCM") if human else None
        if graphics != "cpu" and sys.platform == "win32":            # real pixels, not Windows' stretched ones
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        pygame.init()
        canvas_reset()
        self._brand()                                                # before set_mode, or the pygame snake shows
        self.size = (K.LOGICAL_W * scale, K.LOGICAL_H * scale)
        self.gpu = self._open_gpu(graphics)                          # None: draw with the CPU
        if self.gpu is None:
            self.window = pygame.display.set_mode(self.size, pygame.RESIZABLE)
        else:
            self.window = self.gpu.surface
        self.logical = pygame.Surface((K.LOGICAL_W, K.LOGICAL_H), pygame.SRCALPHA)     # board overlays (transparent)
        self._ui = None                                                                # panels and text, see draw_ui
        self.world_surface = None             # the 3D picture behind it (set by the match scene each frame)
        self.clock = pygame.time.Clock()
        self.integer_scale = self.gpu is None                        # the GPU picture fills the window at any size
        self.fullscreen = False
        self.debug = False
        self.want_shot = False                # F12: save the next frame to screenshots/
        self.verbose = False                  # --debug: print frame times and the AI timing line
        self._frame_ms: list = []
        self._last_ai_result = None
        self.art = Art()
        self.renderer = self._make_renderer(quality)
        self.art.warm_up()
        self.assets = AssetManager(self.art)
        for problem in self.assets.problems:                    # Q3: name anything the manifest lists but cannot find
            print("asset warning:", problem, file=sys.stderr)
        self.hud = Hud(self.art)
        self.viewport: Viewport = compute_viewport(*self.window.get_size(), self.integer_scale)
        self.renderer.out_scale = max(2.0, min(3.0, self.viewport.scale))
        self.mouse_logical: Optional[tuple] = None
        self.mouse_down = False
        self.running = True
        self.t0 = time.perf_counter()
        self.scene = None
        if human_lineup:
            self.start_match(human_lineup, ai_lineup, seed)
        else:
            self.change_scene(LineupScene(self))

    # ---------------------------------------------------------------- the window and the renderer
    def _brand(self):
        pygame.display.set_caption(TITLE)
        icon_path = os.path.join(ASSET_DIR, "icon.png")
        if os.path.isfile(icon_path):
            pygame.display.set_icon(pygame.image.load(icon_path))

    def _open_gpu(self, graphics):
        if graphics == "cpu" or (graphics == "auto" and pygame.display.get_driver() in ("dummy", "offscreen")):
            return None
        try:
            from .gpu_render.game import GpuWindow
            desk = pygame.display.get_desktop_sizes()[0]
            fit = max(1.0, min(desk[0] * 0.9 / K.LOGICAL_W, desk[1] * 0.86 / K.LOGICAL_H))
            scale = max(self.size[0] / K.LOGICAL_W, int(fit * 2) / 2)
            return GpuWindow((int(K.LOGICAL_W * scale), int(K.LOGICAL_H * scale)), any_card=graphics == "gpu")
        except Exception as err:                                     # no moderngl, no OpenGL 3.3, or no card
            self._no_gpu(err)
            return None

    def _no_gpu(self, err):
        print(f"graphics: using the CPU renderer ({err})", file=sys.stderr)
        pygame.display.quit()                                        # drop the OpenGL window before making a plain one
        pygame.display.init()
        self._brand()

    def _make_renderer(self, quality):
        if self.gpu is not None:
            try:
                from .gpu_render.game import GpuBoard, swatch
                self._splash()
                board = GpuBoard(self.art, self.gpu.ctx, quality)
                self.art.render = board.icon
                for name, colour in (("move", K.HL_MOVE), ("attack", K.HL_ATTACK), ("burrow", K.HL_BURROW)):
                    self.art.hl[name] = swatch(colour)
                print(f"graphics: {self.gpu.card}")
                return board
            except Exception as err:
                self.gpu = None
                self._no_gpu(err)
                self.window = pygame.display.set_mode(self.size, pygame.RESIZABLE)
        return BoardRenderer(self.art)

    def _splash(self):
        """Something to look at while the island is built (a second or two)."""
        from .canvas import Canvas
        picture = pygame.Surface((K.LOGICAL_W, K.LOGICAL_H), pygame.SRCALPHA)

        def words(out, k, now):
            Canvas(out, k).text("Loading...", K.LOGICAL_W / 2, K.LOGICAL_H / 2, (255, 255, 255), 11, 600, "m")
        pygame.event.pump()
        size = pygame.display.get_window_size()
        self.gpu.compose(self.gpu.ctx.screen, size, compute_viewport(*size, False), None, picture, None, 0.0, words)
        pygame.display.flip()

    # ---------------------------------------------------------------- scenes
    def change_scene(self, scene):
        old = self.scene
        if old is not None and old is not scene and hasattr(old, "close"):
            old.close()                                   # stops a running AI search
        self.scene = scene

    def start_match(self, human_lineup: tuple, ai_lineup: tuple, seed: int = 0, difficulty: str = "hard"):
        self.change_scene(MatchScene(self, human_lineup, ai_lineup, seed, difficulty))

    # ---------------------------------------------------------------- time and mapping
    def now(self) -> float:
        return time.perf_counter() - self.t0

    def window_size(self):
        return pygame.display.get_window_size() if self.gpu else self.window.get_size()

    def update_viewport(self):
        self.viewport = compute_viewport(*self.window_size(), self.integer_scale)
        self.renderer.out_scale = max(2.0, min(3.0, self.viewport.scale))        # draw the world at about the window's own size

    # ---------------------------------------------------------------- events
    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.gpu:
            pygame.display.toggle_fullscreen()                   # keeps the OpenGL window and all that is in it
            self.update_viewport()
            return
        if self.fullscreen:
            self._windowed_size = self.window.get_size()
            self.window = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.window = pygame.display.set_mode(getattr(self, "_windowed_size", self.size), pygame.RESIZABLE)
        self.update_viewport()

    def handle_click(self, lx: float, ly: float):
        self.scene.handle_click(lx, ly)

    def handle_event(self, e):
        if e.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            self.mouse_logical = window_to_logical(*e.pos, self.viewport)
            if e.type != pygame.MOUSEMOTION and e.button == 1:
                self.mouse_down = e.type == pygame.MOUSEBUTTONDOWN
        camera_event = getattr(self.scene, "camera_event", None)
        if camera_event is not None and e.type in (pygame.MOUSEWHEEL, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
            if camera_event(e):
                return
        if e.type == pygame.QUIT:
            self.running = False
        elif e.type == pygame.VIDEORESIZE:
            if not self.gpu:
                self.window = pygame.display.get_surface()
            self.update_viewport()
        elif e.type == pygame.MOUSEBUTTONDOWN:
            if e.button == 1 and self.mouse_logical is not None:
                self.scene.handle_click(*self.mouse_logical)
            elif e.button == 3:
                self.scene.handle_right_click()
        elif e.type == pygame.KEYDOWN:
            if self.scene.handle_key(e):
                return
            if e.key == pygame.K_ESCAPE and self.fullscreen:
                self.toggle_fullscreen()
            elif e.key == pygame.K_i:
                self.integer_scale = not self.integer_scale
                self.update_viewport()
            elif e.key == pygame.K_F11:
                self.toggle_fullscreen()
            elif e.key == pygame.K_g and self.gpu:
                msg = f"Graphics quality: {self.renderer.cycle_quality().upper()}"
                print(msg, flush=True)
                view = getattr(self.scene, "view", None)
                if view is not None:
                    view.say(msg, self.now())
            elif e.key == pygame.K_F1:
                self.debug = not self.debug
            elif e.key == pygame.K_F12:
                self.want_shot = True

    # ---------------------------------------------------------------- frame
    def draw_frame(self, now: float):
        self.logical.fill((0, 0, 0, 0))
        self.world_surface = None
        self.scene.draw(self.logical, now)
        if getattr(self.scene, "uses_world", False):
            self.world_surface = self.renderer.world_surf
        if self.want_shot:
            self.want_shot = False
            self.save_shot(now)
        if self.debug:
            fps = self.clock.get_fps()
            mouse = (int(self.mouse_logical[0]), int(self.mouse_logical[1])) if self.mouse_logical else None
            lines = [f"FPS {fps:5.1f}", "WINDOW {}x{}  SCALE {:.2f}".format(*self.window_size(), self.viewport.scale),
                     f"MOUSE {mouse}  SCENE {type(self.scene).__name__}"]
            self.hud.debug_overlay(self.logical, lines)

    def save_shot(self, now: float, folder: str = "screenshots", scale: int = 3):
        """F12: the current picture (without the debug overlay) as a PNG, three times the logical size (1920x1080)."""
        import datetime
        import os
        path = None
        try:
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, datetime.datetime.now().strftime("ground_zero_%Y%m%d_%H%M%S_%f")[:-3] + ".png")
            pygame.image.save(self.compose(scale), path)
            msg, kind = f"Saved {path}", "info"
        except (OSError, pygame.error) as err:
            msg, kind = f"Could not save the screenshot: {err}", "warn"
        view = getattr(self.scene, "view", None)
        if view is not None and not getattr(getattr(self.scene, "rig", None), "hud_hidden", False):
            view.say(msg, now, kind)
        print(msg, flush=True)
        return path if kind == "info" else None

    def compose(self, scale: int, size=None) -> pygame.Surface:
        """The finished picture at `scale` times the logical size (or `size`): the 3D world drawn natively at that size when
        a match is on screen, with the HUD and overlays (drawn at the logical size) on top, enlarged without smoothing."""
        w, h = size or (K.LOGICAL_W * scale, K.LOGICAL_H * scale)
        if self.gpu:
            board = self.renderer if self.world_surface is not None else None
            return self.gpu.capture((w, h), compute_viewport(w, h, False), board, self.logical,
                                    getattr(self.scene, "draw_top", None), self.now(),
                                    getattr(self.scene, "draw_ui", None))
        out = pygame.Surface((w, h))
        if self.world_surface is not None:
            ws = self.world_surface
            if ws.get_size() != (w, h):
                if w == K.LOGICAL_W * 3 and getattr(self.scene, "native_shot", False):
                    ws = self.renderer.render_world(3, hq=True)                # F12: a true 1920x1080 render, full quality
                elif w % ws.get_width() == 0 and h % ws.get_height() == 0:
                    ws = pygame.transform.scale(ws, (w, h))
                else:
                    ws = pygame.transform.smoothscale(ws, (w, h))
            out.blit(ws, (0, 0))
        else:
            out.fill((4, 6, 12))
        over = self.logical
        if over.get_size() != (w, h):
            over = pygame.transform.scale(over, (w, h))                      # nearest neighbour: keeps pixels sharp
        draw_top = getattr(self.scene, "draw_top", None)
        if draw_top is not None:                          # the logo: drawn at this size, so it stays sharp
            draw_top(out, w / K.LOGICAL_W, self.now())
        out.blit(over, (0, 0))
        draw_ui = getattr(self.scene, "draw_ui", None)
        if draw_ui is not None:                           # the panels and text: drawn at this size too
            if self._ui is None or self._ui.get_size() != (w, h):
                self._ui = pygame.Surface((w, h), pygame.SRCALPHA)
            self._ui.fill((0, 0, 0, 0))
            draw_ui(self._ui, w / K.LOGICAL_W, self.now())
            out.blit(self._ui, (0, 0))
        return out

    def present(self):
        if self.gpu:
            board = self.renderer if self.world_surface is not None else None
            self.gpu.compose(self.gpu.ctx.screen, self.window_size(), self.viewport, board, self.logical,
                             getattr(self.scene, "draw_top", None), self.now(), getattr(self.scene, "draw_ui", None))
            pygame.display.flip()
            return
        vp = self.viewport
        self.window.fill((4, 6, 12))
        self.window.blit(self.compose(1, (vp.w, vp.h)), (vp.x, vp.y))
        pygame.display.flip()

    def report_debug(self, dt: float):
        """--debug: frame times once per second, and the AI's timing line after each of its searches."""
        self._frame_ms.append(dt * 1000.0)
        if len(self._frame_ms) >= K.FPS:
            ms = self._frame_ms
            print(f"[debug] frame ms  avg {sum(ms) / len(ms):5.1f}  max {max(ms):5.1f}  over {len(ms)} frames", flush=True)
            self._frame_ms = []
        ctl = getattr(self.scene, "ctl", None)
        res = getattr(ctl, "ai_result", None)
        if res is not None and res is not self._last_ai_result:
            self._last_ai_result = res
            print(f"[debug] AI ply {ctl.state.ply}: {explain(res)[-1]}", flush=True)

    def run(self):
        while self.running:
            frame_start = time.perf_counter()
            self.update_viewport()                       # window may have been resized or maximised
            if not pygame.mouse.get_focused():
                self.mouse_logical = None
            for e in pygame.event.get():
                self.handle_event(e)
            self.draw_frame(self.now())
            self.present()
            if self.verbose:
                self.report_debug(time.perf_counter() - frame_start)
            self.clock.tick(K.FPS)
        if hasattr(self.scene, "close"):
            self.scene.close()
        canvas_reset()
        pygame.quit()

    # ---------------------------------------------------------------- headless screenshot (for README and tests)
    def screenshot(self, path: str, frames: int = 8, scale: int = 2, mouse=None, click=None, now=1.0):
        """Render without opening a window loop; writes the 640x360 picture scaled by `scale`."""
        if mouse is not None:
            self.mouse_logical = mouse
        if click is not None:
            self.mouse_logical = click
            self.handle_click(*click)
        for i in range(frames):
            self.draw_frame(now + i / 60.0)
        pygame.image.save(self.compose(scale), path)


def set_ply_limit(n: int):
    """--ply-limit N. The rules, the HUD counter and the end-panel text read the module-level copies, so set each one."""
    from . import gamedata, hud
    rules.PLY_LIMIT = gamedata.PLY_LIMIT = hud.PLY_LIMIT = n


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tactical_game", description="Ground Zero")
    ap.add_argument("--human", help="skip the lineup screen: your lineup, three distinct letters from T S C B M")
    ap.add_argument("--ai", default="TCM", help="AI lineup when --human is given (default TCM)")
    ap.add_argument("--seed", type=int, default=0, help="match seed when --human is given (default 0)")
    ap.add_argument("--scale", type=int, default=2, help="initial window scale (default 2 = 1280x720)")
    ap.add_argument("--debug", action="store_true",
                    help="validate every state change in the rules (DEBUG_VALIDATE), print frame times and the AI timing line")
    ap.add_argument("--ply-limit", type=int, metavar="N", help="end the match after N actions instead of 200 (to test the ply-limit ending)")
    ap.add_argument("--screenshot", metavar="PNG", help="render one frame to a PNG and exit (no window needed)")
    ap.add_argument("--cpu", action="store_true", help="draw with the CPU renderer even if there is a graphics card")
    ap.add_argument("--gpu", action="store_true", help="draw with OpenGL, whatever the card")
    ap.add_argument("--quality", choices=("low", "medium", "high"), default="high",
                    help="GPU picture quality (G changes it while playing)")
    args = ap.parse_args(argv)
    if args.ply_limit is not None:
        if args.ply_limit < 1:
            print("error: --ply-limit must be at least 1", file=sys.stderr)
            return 2
        set_ply_limit(args.ply_limit)
    if args.debug:
        state_mod.DEBUG_VALIDATE = True
    try:
        graphics = "gpu" if args.gpu else "cpu" if args.cpu or args.screenshot else "auto"
        app = App(args.scale, args.human, args.ai, args.seed, graphics, args.quality)
    except ValueError as err:
        print("error:", err, file=sys.stderr)
        return 2
    app.verbose = args.debug
    if args.screenshot:
        app.screenshot(args.screenshot)
        return 0
    if not args.human:
        app.change_scene(LoadingScene(app))          # loading screen and main menu come before the lineup
    app.run()
    return 0
