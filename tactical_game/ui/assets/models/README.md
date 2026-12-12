# 3D model files (OBJ)

Drop a `.obj` here and the game uses it instead of the code-built model of the same name. Delete it and the code-built
model comes back. Flags and everything that animates stay in code.

## File names

| Model | File | Notes |
|---|---|---|
| Tank, Sniper, Scout, Miner, Bomber | `tank.obj`, `sniper.obj`, `scout.obj`, `miner.obj`, `bomber.obj` | one file per unit, facing +X |
| Bomber | `bomber.obj` | a soldier with a launcher, one file, facing +X |
| Cabin | `house.obj` | door on the +X side |
| Pine, round tree, bush | `pine.obj`, `round_tree.obj`, `bush.obj` | `pine_0.obj`, `pine_1.obj`... add variants |
| Boulder, pebble, tuft, hill | `boulder.obj` (grass cap), `boulder_plain.obj`, `pebble.obj`, `tuft.obj`, `hill_soft.obj`, `hill_rocky.obj` | |

## How to build one (Blender)

- Units: 1 unit = 1 tile (a soldier is about 0.9 tall, a tank about 0.6). The model stands on z = 0, centred on x = y = 0.
- Export OBJ with **Forward = +X, Up = +Z**, "Materials" on, "Triangulate" off (quads are fine), normals off.
- Keep it low-poly: about 300-1,500 triangles per model (the picture is filled by the CPU, about 1 ms per 1,000).
- Give every part a **material name from the list below**. Do not paint real colours: the game colours the model.
  Materials ending in `_2s` are drawn double-sided (leaves, flags).

## Material names

Team: `team`, `team_dark`, `team_light`, `team_deep` (blue for you, red for the AI).
Natural: `foliage`, `foliage_dark`, `foliage_light`, `leaf`, `grass`, `moss`, `flower`, `trunk`, `rock`, `rock_dark`, `rock_light`.
Building: `stone`, `stone_dark`, `plaster`, `wood`, `wood_light`, `wood_dark`, `roof`, `window`.
Machines and people: `metal`, `metal_light`, `dark`, `rubber`, `glass`, `skin`, `cloth`, `boot`, `gold`, `white`, `red`, `orange`.
Anything else uses the colour (`Kd`) written in the `.mtl` file; a face with no material is a plain grey.

## Check it

`python -m tactical_game.ui.cpu_render.objmodel export some_folder` writes the code-built models out as OBJ files, a starting point to
open in Blender. Every file added here must be listed in `../manifest.json` with its source and licence.
