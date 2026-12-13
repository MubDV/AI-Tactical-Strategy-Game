# Rules engine (Person 2: `domain`, `config`, `board`, `state`, `pathfinding`, `rules`)

The rules engine is the only code that decides what is legal. The UI draws what `legal_actions` returns and the AI searches
over it, so the three parts can never disagree about the game.

## The match

* 8x8 board, two sides (human and AI), three units each, picked from five types.
* One **action** per turn: move, attack, burrow (Miner), airstrike (Bomber) or pass. A pass is only legal when nothing else is.
* Walls (2,2), (2,5), (5,2), (5,5) block movement and normal attacks (a hit needs a clear line; only touching a boulder's corner is fine). Airstrikes are not blocked.
* Cover cells reduce every hit by 1 (never below 1). Both bases are cover.
* **Capture:** a side holds when one of its units stands on the enemy base. Each of its own actions while holding adds 1; at 3 it
  scores 8 points once. Leaving the base resets the count.
* A kill scores 2. First to **10 points** wins; a side with no units loses; after **200 actions** the higher score wins (equal is a draw).
* Human base (4,1), AI base (3,6). Spawn slots are filled in lineup order.

## Units (`config.PROFILES`)

| Unit | HP | Move | Attack | Special |
| --- | --- | --- | --- | --- |
| Tank | 12 | 2 | 10 damage, range 2 | Faces the way it last moved |
| Sniper | 5 | 2 | range 5: 1 damage up to distance 2, 2 up to 4, 3 up to 5 | |
| Scout | 8 | 3 | 3 damage, range 1 | |
| Bomber | 6 | 2 | missile, 5 damage, range 2 | **Airstrike:** pick a centre within 4; 3 random squares of its 3x3 area take 6 damage, friends too. Once per side per match |
| Miner | 7 | 1 | 3 damage, range 1 | **Burrow:** 1 or 2 cells in a straight line, under walls and units, landing on an empty open cell |

Every number lives in `config.py` and nowhere else. Rule values are frozen; changing one needs all three people to agree.

## Data structures

| Thing | Where | Why |
| --- | --- | --- |
| `Position`, `Unit`, `Action`, `GameResult` | `domain.py` | Frozen dataclasses: hashable, safe to share, equal when equal |
| `GameState` | `state.py` | Immutable "photo" of the match. `apply_action` returns a new one, so the AI can search without undoing moves |
| `PROFILES` (dict `UnitType -> UnitProfile`) | `config.py` | O(1) lookup of any unit's stats |
| `Board` (tuple of terrain rows) | `board.py` | Read-only map: terrain, walls, cover, bases |
| Breadth-first search | `pathfinding.py` | `reachable_cells` (units block) and `shortest_distance` (terrain only, used by the AI's heuristic) |

## Rules API (`rules.py`)

`initial_state`, `ai_lineup`, `make_state`, `legal_actions`, `is_legal`, `apply_action`, `apply_action_expected`, `attack_targets`,
`threatened_units`, `reachable_cells`, `shortest_distance`, `burrow_destinations`, `airstrike_centres`, `airstrike_area`,
`airstrike_squares`, `airstrike_expected_damage`, `can_airstrike`, `check_outcome`, `facing_after_move`, `damage_for`, `apply_cover`, `update_capture`.

* `apply_action` rolls the airstrike's three squares from the state's seed and strike counter, so the same state always gives the same squares and a match replays exactly.
* `apply_action_expected` is for the search only: an airstrike rolls no dice and deals no damage, it just marks the strike used and passes the turn. The search scores the strike with `airstrike_expected_damage`, so it never sees the real random outcome.
* An illegal action raises `RuleViolation` with a reason; the state is never changed.

## Tests

`python -m pytest tests/test_rules.py tests/test_contract.py` (set `DEBUG_VALIDATE` in `state.py`, or run the game with `--debug`,
to check the invariants after every action). `python bench_rules.py` prints the speed of `legal_actions` and `apply_action`.
