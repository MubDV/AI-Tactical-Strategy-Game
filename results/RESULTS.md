# Benchmark and balance results

Run on the final code (rules, search and evaluation as merged on `main`) on a 2-core machine with no GPU.
Regenerate with `python run_benchmark.py` and `python run_balance.py`; everything here is in this folder.

## Q31 benchmark: minimax against alpha-beta

Five fixed positions (opening, mid game, base under attack, defended base, airstrike available), depths 1 to 4, both algorithms,
3 repetitions each (the script default is 5; this run used 3 because depth-4 minimax takes about two minutes a position).
The table shows the median. `benchmark_raw.csv` has every run; `benchmark.png` plots states and time against depth (log scale).

| Position | Depth | Minimax states | Alpha-beta states | Fewer states | Minimax time | Alpha-beta time |
| --- | --- | --- | --- | --- | --- | --- |
| airstrike_available | 1 | 35 | 35 | 1.0x | 0.01 s | 0.01 s |
| airstrike_available | 2 | 886 | 340 | 2.6x | 0.12 s | 0.05 s |
| airstrike_available | 3 | 26,981 | 3,921 | 6.9x | 4.69 s | 0.70 s |
| airstrike_available | 4 | 843,151 | 31,184 | 27.0x | 125.93 s | 4.92 s |
| base_under_attack | 1 | 30 | 30 | 1.0x | 0.01 s | 0.01 s |
| base_under_attack | 2 | 900 | 495 | 1.8x | 0.13 s | 0.08 s |
| base_under_attack | 3 | 24,803 | 5,180 | 4.8x | 3.38 s | 0.70 s |
| base_under_attack | 4 | 757,667 | 56,376 | 13.4x | 111.30 s | 8.14 s |
| defended_base | 1 | 25 | 25 | 1.0x | 0.00 s | 0.00 s |
| defended_base | 2 | 687 | 290 | 2.4x | 0.10 s | 0.04 s |
| defended_base | 3 | 16,940 | 2,730 | 6.2x | 2.26 s | 0.37 s |
| defended_base | 4 | 517,494 | 36,257 | 14.3x | 77.65 s | 5.36 s |
| mid_game | 1 | 27 | 27 | 1.0x | 0.01 s | 0.01 s |
| mid_game | 2 | 781 | 136 | 5.7x | 0.11 s | 0.02 s |
| mid_game | 3 | 23,430 | 1,892 | 12.4x | 3.55 s | 0.29 s |
| mid_game | 4 | 700,846 | 14,076 | 49.8x | 104.29 s | 2.23 s |
| opening | 1 | 25 | 25 | 1.0x | 0.00 s | 0.00 s |
| opening | 2 | 602 | 205 | 2.9x | 0.08 s | 0.03 s |
| opening | 3 | 15,305 | 2,306 | 6.6x | 2.16 s | 0.33 s |
| opening | 4 | 390,064 | 18,271 | 21.3x | 53.56 s | 2.48 s |

* **Same answer, far fewer states.** In all 20 position-and-depth cells both algorithms chose the same action with the same score.
* Alpha-beta looks at 4.8x to 12.4x fewer states than minimax at depth 3, and 13.4x to 49.8x fewer at depth 4. The saving grows with depth.
* Alpha-beta takes 0.29 to 0.70 s at depth 3 (the Hard difficulty) and 2.2 to 8.1 s at depth 4, so depth 4 is too slow for play on this machine.
* Branching: about 25.8 legal actions per position on average (median 25, maximum 36), measured on 20 random playout positions.

## Q32 balance check: AI against AI, 200 games

Depth 2 for both sides, varied lineups, seeded random opening actions, the first mover alternated, `validate_invariants()` after every
action. All 200 games ended without an error. Files: `selfplay_games.csv` (one row per game) and `selfplay_summary.csv`.

| Result | Value |
| --- | --- |
| Human-side wins / AI-side wins / draws | 89 / 80 / 31 |
| First mover's share of decided games | 96 of 169 = 0.57 |
| Average length | 105.5 actions |
| How games ended | 104 capture and points, 15 elimination, 81 action limit |

| Unit | Win rate (240 games each) |
| --- | --- |
| Sniper | 0.53 |
| Tank | 0.44 |
| Scout | 0.40 |
| Bomber | 0.39 |
| Miner | 0.35 |

* No unit dominates: the Sniper is the highest and the Miner the lowest, the same order as the prototype in Section 4 of the Team
  Supporting Document (Sniper 0.52 to 0.55, Miner 0.38 to 0.40).
* The first-mover share (0.57) is a little above the prototype's 0.47 to 0.54, but one 200-game run is noisy, so it is not a sign of a
  rush. It is the number to watch if rule values are ever reopened.
* This is a sanity check, not proof of balance: both sides are the same AI at depth 2, and a person may use a unit better or worse.
* No rule value was changed. Values are frozen at G3; changing one needs all three people to agree.
