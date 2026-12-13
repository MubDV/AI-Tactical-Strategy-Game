# Benchmark and balance results

Run on the final code (rules, search and evaluation as merged on `main`) on a 2-core machine with no GPU,
with walls (boulders) blocking normal attacks.
Regenerate with `python run_benchmark.py` and `python run_balance.py`; everything here is in this folder.

## Q31 benchmark: minimax against alpha-beta

Five fixed positions (opening, mid game, base under attack, defended base, airstrike available), depths 1 to 4, both algorithms,
3 repetitions each (the script default is 5; this run used 3 because depth-4 minimax takes about two minutes a position).
The table shows the median. `benchmark_raw.csv` has every run; `benchmark.png` plots states and time against depth (log scale).

| Position | Depth | Minimax states | Alpha-beta states | Fewer states | Minimax time | Alpha-beta time |
| --- | --- | --- | --- | --- | --- | --- |
| airstrike_available | 1 | 34 | 34 | 1.0x | 0.01 s | 0.01 s |
| airstrike_available | 2 | 831 | 330 | 2.5x | 0.13 s | 0.06 s |
| airstrike_available | 3 | 24,563 | 3,769 | 6.5x | 4.77 s | 0.74 s |
| airstrike_available | 4 | 755,260 | 28,580 | 26.4x | 135.61 s | 5.05 s |
| base_under_attack | 1 | 29 | 29 | 1.0x | 0.01 s | 0.01 s |
| base_under_attack | 2 | 866 | 483 | 1.8x | 0.15 s | 0.08 s |
| base_under_attack | 3 | 23,160 | 5,000 | 4.6x | 3.72 s | 0.80 s |
| base_under_attack | 4 | 700,851 | 58,888 | 11.9x | 117.81 s | 10.11 s |
| defended_base | 1 | 25 | 25 | 1.0x | 0.01 s | 0.01 s |
| defended_base | 2 | 687 | 289 | 2.4x | 0.11 s | 0.05 s |
| defended_base | 3 | 16,688 | 2,942 | 5.7x | 2.62 s | 0.46 s |
| defended_base | 4 | 509,485 | 35,418 | 14.4x | 83.59 s | 5.83 s |
| mid_game | 1 | 27 | 27 | 1.0x | 0.01 s | 0.01 s |
| mid_game | 2 | 778 | 133 | 5.8x | 0.13 s | 0.03 s |
| mid_game | 3 | 23,149 | 1,690 | 13.7x | 4.09 s | 0.31 s |
| mid_game | 4 | 687,081 | 11,622 | 59.1x | 117.02 s | 2.04 s |
| opening | 1 | 25 | 25 | 1.0x | 0.00 s | 0.00 s |
| opening | 2 | 601 | 171 | 3.5x | 0.08 s | 0.03 s |
| opening | 3 | 15,251 | 2,042 | 7.5x | 2.13 s | 0.30 s |
| opening | 4 | 387,378 | 11,353 | 34.1x | 53.69 s | 1.63 s |

* **Same answer, far fewer states.** In all 20 position-and-depth cells both algorithms chose the same action with the same score.
* Alpha-beta looks at 4.6x to 13.7x fewer states than minimax at depth 3, and 11.9x to 59.1x fewer at depth 4. The saving grows with depth.
* Alpha-beta takes 0.30 to 0.80 s at depth 3 (the Hard difficulty) and 1.6 to 10.1 s at depth 4, so depth 4 is too slow for play on this machine.
* Branching: about 26.2 legal actions per position on average (median 27, maximum 37), measured on 20 random playout positions.

## Q32 balance check: AI against AI, 200 games

Depth 2 for both sides, varied lineups, seeded random opening actions, the first mover alternated, `validate_invariants()` after every
action. All 200 games ended without an error. Files: `selfplay_games.csv` (one row per game) and `selfplay_summary.csv`.

| Result | Value |
| --- | --- |
| Human-side wins / AI-side wins / draws | 59 / 92 / 49 |
| First mover's share of decided games | 76 of 151 = 0.50 |
| Average length | 129.4 actions |
| How games ended | 91 capture and points, 1 elimination, 108 action limit |

| Unit | Win rate (240 games each) |
| --- | --- |
| Sniper | 0.45 |
| Scout | 0.40 |
| Tank | 0.39 |
| Bomber | 0.35 |
| Miner | 0.29 |

* No unit dominates: the Sniper is the highest and the Miner the lowest, as in the prototype in Section 4 of the Team
  Supporting Document. All rates are lower than the prototype's (Sniper 0.52 to 0.55, Miner 0.38 to 0.40) because more games
  are drawn now that walls block attacks.
* The first-mover share (0.50) is inside the prototype's 0.47 to 0.54.
* Games run longer: more than half (108 of 200) reach the 200-action limit and only 1 ends by elimination.
* The AI-side seat won more often than the human-side seat (92 against 59). Both are the same AI, so this is worth watching.
* This is a sanity check, not proof of balance: both sides are the same AI at depth 2, and a person may use a unit better or worse.
* No rule value was changed. Values are frozen at G3; changing one needs all three people to agree.
