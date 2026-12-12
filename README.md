# Ground Zero

An AI tactical strategy game. A human plays against an AI on an 8x8
board in a low-poly 3D meadow: three units each, capture the enemy base or score 10 points. The AI uses minimax with alpha-beta pruning
and explains its choices on screen. Every model is built by code, so there are no asset files to install.

| Part | Read | Code |
| --- | --- | --- |
| Rules, units, data structures (Person 2) | [docs/RULES.md](docs/RULES.md) | `tactical_game/rules.py`, `config.py`, `state.py`, `board.py`, `pathfinding.py`, `domain.py` |
| AI, benchmark and balance results (Person 3) | [docs/AI.md](docs/AI.md), [results/RESULTS.md](results/RESULTS.md) | `tactical_game/search.py`, `evaluation.py`, `selfplay.py`, `benchmark.py` |
| UI and integration (Person 1) | this file | `tactical_game/ui/` |
| Asset list with source and licence | [ASSETS.md](ASSETS.md) | `tactical_game/ui/assets/manifest.json` |

The UI never decides legality: it draws what `rules.legal_actions` returns, plays the clicked action with `rules.apply_action`,
and shows a `RuleViolation` as a message. Everything follows Section 7 of the Team Supporting Document.

## Run it

```
pip install -r requirements.txt      # pygame, numpy and pytest
python -m tactical_game              # opens a 1280x720 window on the lineup screen
python -m tactical_game --human TSC --ai BMT --seed 7     # skip the lineup screen
python -m tactical_game --view front                 # start in the front view
python launcher.py                   # easiest: works from any folder, offers to install pygame/numpy, keeps errors on screen
play.bat                             # Windows: double-click (or run it) to start the game
python -m tactical_game --screenshot board.png      # one frame to a PNG, no window needed
python -m tactical_game --debug                      # check every state change in the rules; print frame times and the AI timing line
python -m tactical_game --ply-limit 6                # end the match after 6 actions (to see the action-limit ending)
python -m pytest -q                   # 292 tests, about 3 minutes (the AI self-play tests are the slow ones)
```

### One-file app (no Python needed)

* **Windows:** open the **Actions** tab on GitHub, run **Build Windows exe** (it also runs on every push to `main`), and download
  `GroundZero-windows` from the run page. Or build it yourself on a Windows machine with Python: double-click `build_exe.bat`
  and take `dist\GroundZero.exe`.
* **Linux / macOS:** `./build_exe.sh` gives `dist/GroundZero`.
* The recipe is `packaging/tactical_game.spec`; the app name is set at its top.

Lineups are three distinct letters from T S C B M (Tank, Sniper, Scout, Bomber, Miner).
Python 3.11 or newer, pygame 2.5 or newer.

## Controls

| Input | Action |
| --- | --- |
| Lineup screen: click cards or keys 1 to 5 | Pick 3 units (click order = spawn slot); right-click or Backspace undoes; Enter or the button starts |
| Click your unit, or keys 1 to 3 | Select it; green = move, red = attack target, purple = burrow landing (all from `rules.legal_actions`) |
| Click a highlighted cell | Play that action (move, attack or burrow). Then the AI answers |
| A, or the AIRSTRIKE button (Bomber selected) | Aim the airstrike: click a centre; 3 random squares of its 3x3 area are hit, friends too. Hover a centre to see the 3x3 area, the expected damage per unit and a red outline on your own units inside it |
| P, or the PASS button | Pass (only offered when you have nothing else to do) |
| End panel: Enter or R / L | Play again with the same lineup / back to the lineup screen |
| Right-click, Esc, or click empty ground | Clear the selection (or leave the airstrike aim) |
| R | Reset the position |
| I | Toggle integer scaling (sharp pixels) or fill-the-window scaling |
| V | Change view: the camera glides from the diamond view up to a steep front view (and back) |
| C or the PHOTO MODE button | Photo mode (free camera, see below). The game keeps running and you can keep playing |
| F12 | Save the current picture to `screenshots/` (1920x1080) |
| F11 / F1 | Fullscreen / debug overlay (fps, mouse, cell) |

## What is done

| Milestone | Where | Check |
| --- | --- | --- |
| M1 window, logical surface, letterbox, clock | `ui/app.py`, `ui/scaling.py` | `tests/test_scaling.py`: round trip for 7 window sizes, clicks on the black bars are rejected |
| M2 projection and picking | `ui/camera.py`, `ui/projection.py` | `tests/test_projection.py` and `tests/test_camera.py`: all 64 cells round trip at every camera angle, points just inside each tile corner, outside points give None, painter order, N/E/S/W directions on screen, zoom and pan keep the models the same shape |
| M3 board from the real state | `ui/gamedata.py`, `ui/renderer.py`, `ui/world.py`, `ui/models.py`, `ui/scene3d.py` | `tests/test_smoke.py`, `tests/test_3d.py`: six units in the final spawn slots, a frame draws, every model is well formed and draws in both team colours, screenshots work |
| Q4 lineup screen | `ui/lineup_scene.py` | `tests/test_smoke.py`: pick order, 4th pick refused, seed typing, difficulty, start |
| M4 selection, highlights and playing actions | `ui/match_scene.py` | `tests/test_match_flow.py`: every highlight is a legal action, a click plays exactly `rules.apply_action`, illegal actions are refused, the state is never changed by the UI |
| Q7 input flow (move, attack, burrow, airstrike aim, pass) | `ui/match_scene.py` | `tests/test_match_flow.py`: airstrike centres equal `rules.airstrike_centres`, escape leaves the aim, clicks are ignored while the AI thinks |
| Q8 match controller | `ui/controller.py` | `tests/test_match_flow.py`: illegal action keeps the state, `describe` reports mover and damage |
| Q9 AI worker thread | `ui/ai_worker.py` | `tests/test_match_flow.py`: result arrives once, cancel drops a stale result, a crashing search is reported |
| Q6 AI panel and turn banner | `ui/hud.py` | The panel shows `explain()` of the AI's last search; the banner says AI THINKING while it runs |
| Q10 end panel | `ui/result_pane.py` | `tests/test_match_flow.py`: a whole match is played through clicks, play again and new lineup work |
| Q5 airstrike preview and last-action overlay | `ui/renderer.py`, `ui/match_scene.py` | `tests/test_extras.py`: hover numbers equal `rules.airstrike_expected_damage`, friendly units are flagged, every action leaves a dashed trail for about a second, struck squares are outlined |
| Q6 message line | `ui/hud.py` | `tests/test_extras.py`: notices for a few seconds, then the last action of each side (YOU / AI) |
| Q3 asset manifest | `ui/assets.py`, `ui/assets/manifest.json`, `ASSETS.md` | `tests/test_extras.py`: manifest valid, a missing file is named, tiles and unit pictures are cached and scaled with nearest neighbour, lettered fallback shape |
| Q11 `--debug`, `--ply-limit N`, asset list | `ui/app.py` | `tests/test_extras.py`: validation switches on, the limit reaches the rules, the HUD and the end panel, a match ends on the limit |
| M6 preview (HUD shell) | `ui/hud.py` | Layout rectangles from Section 7.3 live in `ui/constants.py` |

## Files

```
tactical_game/
  __main__.py          python -m tactical_game
  ui/
    constants.py       every number: sizes, layout rectangles, palette (change values here only)
    look.py            finishing touches: colour grade, soft shadows, vignette, bloom, clouds, drifting pollen
    objmodel.py        loads OBJ models (colourless, named materials) from ui/assets/models, with the code-built models as fallback
    camera.py          the 3D perspective camera (yaw, pitch, zoom, pan) with an exact ground-plane inverse for picking
    photo.py           the camera rig: smooth glide between the two views, and photo mode (free camera)
    projection.py      grid <-> screen, picking and painter order through the current camera
    scaling.py         letterbox viewport and window <-> logical mouse mapping
    gamedata.py        the only place that converts Position <-> (row, col) and reads numbers from config
    models.py          the low-poly 3D models: pines, trees, bushes, boulders, cabins with flags, the five units
    scene3d.py         the small software 3D renderer: lighting, back-face culling, depth sorting, polygon fill
    world.py           the meadow: checkered lawn, props on the board, scenery around it, sky, hills, shadows, flowers
    art.py             HUD highlight swatches and the unit icons (rendered from the 3D models)
    art_terrain.py     48x24 terrain swatches for the HUD legend and the plain menu backdrop
    font.py            built-in 5x7 pixel font (no font file, no licence)
    gfx.py             colour maths and outline helpers
    renderer.py        draws the 3D picture (props and units sorted together), ground highlights and shadows, HP bars, floating text
    hud.py             top bar, unit buttons, legend, unit and terrain cards, AI panel, message line, buttons
    view.py            hover, selection, slide animation, floating text
    app.py             window, main loop, scene switch (lineup -> match), screenshot mode
    lineup_scene.py    Q4: pick 3 units, seed, difficulty, start
    match_scene.py     the board, HUD and camera on a real GameState; clicks become actions
    controller.py      owns the state, plays actions through rules.py, runs the AI's turn, describes what happened
    ai_worker.py       the search on a background thread (request, poll, cancel)
    result_pane.py     the end-of-match panel
    assets.py          asset manifest check, cached tile / unit lookups, lettered fallback shape
    assets/manifest.json   every asset with its source and licence (ASSETS.md is the readable list)
  rules.py             Person 2: legal actions, applying actions, capture and outcome
  search.py, evaluation.py, selfplay.py, benchmark.py   Person 3: search (minimax, alpha-beta), evaluation, self-play, benchmark
tests/
```

## Look and feel decisions

* Humans stand on a circle ring and the AI on a diamond ring, so the teams differ by shape and not only by colour.
* Everything on the board is a real 3D model placed in the world, never a flat picture that follows the camera. Orbiting, tilting,
  zooming or panning only moves the camera: a unit keeps its size, shape and the way it faces.
* One fixed warm sun lights every model (flat shaded, so the low-poly facets show) and throws the soft long shadows to the lower left.
* Walls are big faceted boulders with grass caps, cover is a stand of stacked-cone pines, and each base is a wooden cabin with a team flag
  (blue for you, red for the AI). Units face the way they walk; the Tank faces its real facing.
* HP bars show one divider per hit point. Hover a unit to see its HP number. A unit can be clicked on its body, not only its feet.
* The 3D picture is drawn at the window's own size (2x to 3x the HUD's 640x360) and the HUD is drawn on top at 640x360, so the models are sharp and the text stays blocky.
* Once the camera has been still for a moment the picture is drawn at 1.5x and scaled down (smooth edges) and gets a soft bloom; while the camera moves
  it drops to the cheaper version so orbiting stays smooth. Shadows are soft, with a little shading where things meet the ground, and there is a colour
  grade, a light vignette, clouds and drifting pollen.

## Art

Everything is built by code (see `ASSETS.md` for the list with source and licence), so there is nothing to install. Real models can be dropped in
as OBJ files: `ui/assets/models/README.md` says how to name them and which material names to use. Each file replaces the code-built model of the
same name; delete it and the code-built one comes back.

## The two views

The default is the diamond view. Press **V** and the camera glides up and round into the front view: North is up, East is right.
The models are the same in both; only the camera moves. Clicking works at every moment because picking intersects the mouse ray
with the ground, which is exact for any camera.

Knobs (all in `ui/constants.py`): `CAM_DIST`, `CAM_PX_PER_TILE`, `CAM_CX` / `CAM_CY` (where the board sits), `WORLD_SCALE` (the 3D
picture is drawn at least this many times the HUD size; the window size raises it up to 3) and `VIEW_SECONDS`. The two presets are at the top of `ui/photo.py`.

## Photo mode

Press **C** (or the PHOTO MODE button) for a free camera. The match keeps running, the AI keeps thinking, and you can still click
tiles and units, because picking uses the free camera's exact inverse. Press **C** again to glide back to the nearest of the two views.

| Control | What it does |
|---|---|
| Arrow keys, or right-mouse drag | Orbit (left / right) and tilt (up / down) |
| Shift + arrows, or middle-mouse drag | Pan |
| + / - / Page Up / Page Down, or the mouse wheel | Zoom |
| V | Glide between the diamond view and the front view |
| 0 or Backspace | Reset to the nearest of the two views |
| H | Hide / show the HUD (a clean picture for recording) |
| F12 | Save a 1920x1080 picture to `screenshots/` |

A right click without a drag still clears the selection. Limits and speeds are at the top of `ui/photo.py`.
