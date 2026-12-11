# The AI (Person 3: `evaluation`, `search`, `selfplay`, `benchmark`)

The AI picks one action for the side to move by looking a few actions ahead with minimax and alpha-beta pruning, and can
explain its choice in five lines (the UI shows them in the AI panel).

## How it works

* **Search** (`search.py`): minimax and alpha-beta over `rules.legal_actions` and `rules.apply_action_expected`. The side to move at the
  root maximises. Depth counts actions, so depth 3 is "my move, your reply, my move". Alpha-beta returns the same move as plain
  minimax with far fewer states (checked by the tests and by the benchmark below).
* **Candidates:** `candidate_actions` keeps the stable order of `rules.legal_actions` and drops airstrikes that are not worth it.
* **Airstrike** is an approximation: the random squares are never rolled inside the search. The strike deals no damage in the tree,
  and a bonus based on `rules.airstrike_expected_damage` (which counts friendly fire) is added to the score. The AI strikes only if
  the expected net damage is at least `AIRSTRIKE_MIN_GAIN`.
* **Evaluation** (`evaluation.py`): a weighted sum of five terms: `points`, `health`, `progress` (capture), `distance` (to the enemy base, with
  `pathfinding.shortest_distance`) and `safety` (units standing on cover minus units the enemy can hit, with `rules.threatened_units`). A win scores 10,000 minus the plies
  from the root, so a quicker win is better.
* **Cancel:** a search takes a `threading.Event`; the UI sets it when the player restarts, and the search raises `SearchCancelled`.
* **Difficulty in the game:** Easy depth 1, Normal depth 2, Hard depth 3.
* `explain(result)` gives five lines: the chosen move, the expected reply, the score and depth, the three biggest evaluation terms, and the work done (states, cutoffs, seconds).

## Results

`python run_benchmark.py` runs five fixed positions at depths 1 to 4 with both algorithms, five repetitions each, and writes the raw
and summary CSV files and `benchmark.png` to `results/`. `python run_balance.py` plays AI against AI (varied lineups, alternating who
moves first) and writes `selfplay_games.csv` and `selfplay_summary.csv`; `--tune` tunes the evaluation weights and writes `tuning_log.csv`.
The numbers are in `results/` and summarised in `results/RESULTS.md`.

## Tests

`python -m pytest tests/test_search.py`
