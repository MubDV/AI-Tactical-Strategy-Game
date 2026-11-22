# Tactical Strategy Game: UI (lineup screen and board on the real game state)

Person 1's part: a working window, the isometric projection and picking, the lineup screen, and the board
drawn from the real `GameState` (Person 2's `domain`, `config`, `board`, `state`), with a polished HUD shell. All art is drawn by code, so there are no asset
files to install. Everything follows Section 7 of the Team Supporting Document.

## Run it

```
pip install -r requirements.txt      # pygame, numpy and pytest
python -m tactical_game              # opens a 1280x720 window on the lineup screen
python -m tactical_game --human TSC --ai BMT --seed 7     # skip the lineup screen
python -m tactical_game --view front                 # start in the front view
python launcher.py                   # easiest: works from any folder, offers to install pygame/numpy, keeps errors on screen
play.bat                             # Windows: double-click (or run it) to start the game
python -m tactical_game --screenshot board.png      # one frame to a PNG, no window needed
python -m pytest -q                   # 70 tests (run from this folder)
```

Lineups are three distinct letters from T S C B M (Tank, Sniper, Scout, Bomber, Miner).
Python 3.11 or newer, pygame 2.5 or newer.

## Controls

| Input | Action |
| --- | --- |
| Lineup screen: click cards or keys 1 to 5 | Pick 3 units (click order = spawn slot); right-click or Backspace undoes; Enter or the button starts |
| Click your unit, or keys 1 to 3 | Select it; its reachable cells (green) light up. Targets and burrow landings come with `rules.py` |
| Click a highlighted cell | Nothing yet: moves are made by the rules engine, which is not in the project yet |
| Right-click, Esc, or click empty ground | Clear the selection |
| R | Reset the position |
| I | Toggle integer scaling (sharp pixels) or fill-the-window scaling |
| V or the VIEW button | Change view: the camera glides from the diamond view up to a steep front view (and back) |
| F11 / F1 | Fullscreen / debug overlay (fps, mouse, cell) |

## What is done

| Milestone | Where | Check |
| --- | --- | --- |
| M1 window, logical surface, letterbox, clock | `ui/app.py`, `ui/scaling.py` | `tests/test_scaling.py`: round trip for 7 window sizes, clicks on the black bars are rejected |
| M2 projection and picking | `ui/camera.py`, `ui/projection.py` | `tests/test_projection.py` and `tests/test_camera.py`: all 64 cells round trip at every camera angle, points just inside each diamond edge, outside points give None, painter order, N/E/S/W directions on screen |
| M3 board from the real state | `ui/gamedata.py`, `ui/renderer.py`, `ui/art*.py` | `tests/test_smoke.py`: six units in the final spawn slots, a frame draws, screenshots work |
| Q4 lineup screen | `ui/lineup_scene.py` | `tests/test_smoke.py`: pick order, 4th pick refused, seed typing, difficulty, start |
| M4 (partly) selection and highlights | `ui/match_scene.py` | Reachable cells come from `pathfinding.reachable_cells`; the UI never changes the state |
| M6 preview (HUD shell) | `ui/hud.py` | Layout rectangles from Section 7.3 live in `ui/constants.py` |

## Files

```
tactical_game/
  __main__.py          python -m tactical_game
  ui/
    constants.py       every number: sizes, layout rectangles, palette (change values here only)
    camera.py          the one camera behind both views: diamond (yaw 45) and front (steep pitch + a little perspective), exact inverse
    projection.py      grid <-> screen, picking and painter order through the current camera
    ground.py          the board ground for any camera angle (warps the tile textures), soil slab, shadow
    scaling.py         letterbox viewport and window <-> logical mouse mapping
    gamedata.py        the only place that converts Position <-> (row, col) and reads numbers from config
    art.py             caches sprites, highlights, markers
    art_terrain.py     grass, forest floor, rock floor, board slab, mountains, pines, HQ and flag
    art_units.py       five unit types x two teams (Tank has four facings), helicopter rotor
    art_top.py         front-view sprites: Tank, Bomber, HQ and mountains redrawn from above; crisp scaling for the rest
    font.py            built-in 5x7 pixel font (no font file, no licence)
    gfx.py             colour maths, isometric box, outline helpers
    renderer.py        painter-order drawing, highlights, HP bars, floating text, props that fade when they hide something
    hud.py             top bar, unit buttons, legend, unit and terrain cards, AI panel, message line, buttons
    view.py            hover, selection, slide animation, floating text
    app.py             window, main loop, scene switch (lineup -> match), screenshot mode
    lineup_scene.py    Q4: pick 3 units, seed, difficulty, start
    match_scene.py     the board, HUD and camera on a real GameState
tests/
```

## Look and feel decisions

* Humans stand on a circle ring and the AI on a diamond ring, so the teams differ by shape and not only by colour.
* Tall props (mountains, trees) fade to see-through when a unit or a highlighted cell is hidden behind them.
* Every wall and tree is drawn from the same painter order as the units, so a unit walks behind a mountain and in front of a tree correctly.
* HP bars show one divider per hit point. Hover a unit to see its HP number.
* The Tank draws its barrel in its facing direction and an arrow at its feet. Facing follows the final rule: a diagonal destination faces east or west by the column change.
* The 640x360 surface is scaled with nearest neighbour; integer scale is the default so every pixel is the same size.

## Next step (milestone M4): the rules engine

The UI already runs on Person 2's `domain`, `board`, `config`, `state` and `pathfinding`. What is missing is `rules.py`:

1. In `MatchScene.select`, build `Options` from `rules.legal_actions(state)` filtered to the selected unit (MOVE destinations
   become `moves`, ATTACK targets become `attacks`, BURROW landings become `burrows`) instead of `reachable_cells`.
2. In `MatchScene.click_cell`, send the matching `Action` to the controller (Q8) and animate the unit with the `Slide` that is already there.
3. Keep the UI read-only: it never decides legality itself.

Art can be swapped later (M9) by replacing `art_terrain.py` and `art_units.py`; the renderer only needs a `(surface, anchor)` pair per sprite.

## The two views

The default is the diamond view, drawn exactly as before. Press **V** (or the VIEW button) and the camera glides up and round
into the front view: North is up, East is right, and the far edge of the board is a little narrower than the near edge. Standing
figures, pines and bushes are the same art scaled to the smaller tiles; the Tank, Bomber, HQ and mountains are redrawn from
above and cross-fade in during the move. Clicking works at every moment of the animation because picking uses the camera's
exact inverse.

Knobs (all in `ui/constants.py`): `TOP_PITCH_DEG` (camera elevation of the front view, 30 is the diamond view, 90 is straight down),
`TOP_PERSPECTIVE`, `TOP_TILE` (tile size), `TOP_CY` (vertical position), `TOP_SLAB` (soil thickness) and `VIEW_SECONDS`.
The change-view animation needs numpy; without it the game still runs in the diamond view and the button says so.
