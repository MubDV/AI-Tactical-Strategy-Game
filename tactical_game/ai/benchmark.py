"""Benchmark: plain minimax against alpha-beta (Q31)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import pandas as pd

from tactical_game import rules
from tactical_game.config import PROFILES
from tactical_game.domain import Direction, Position, Side, Unit, UnitType
from tactical_game.state import GameState, initial_state
from tactical_game.ai.search import (SearchConfig, SearchResult, candidate_actions,
                                     choose_action_alphabeta, choose_action_minimax)

DEFAULT_DEPTHS = (1, 2, 3, 4)
DEFAULT_REPETITIONS = 5
ALGORITHMS = {"minimax": choose_action_minimax, "alphabeta": choose_action_alphabeta}

T, S, C, B, M = (UnitType.TANK, UnitType.SNIPER, UnitType.SCOUT,
                 UnitType.BOMBER, UnitType.MINER)


# ------------------------------------------------------------- positions

def _units(side: Side, specs: list) -> list:
    """specs: (unit type, row, col) in id order, all at full HP."""
    prefix, facing = ("H", Direction.E) if side is Side.HUMAN else ("A", Direction.W)
    return [Unit(f"{prefix}{n}", side, kind, Position(row, col),
                 PROFILES[kind].max_hp, facing)
            for n, (kind, row, col) in enumerate(specs, start=1)]


def _position(human: list, ai: list, side_to_move: Side = Side.AI,
              points: tuple = (0, 0), capture_progress: tuple = (0, 0)) -> GameState:
    return rules.make_state(
        units=_units(Side.HUMAN, human) + _units(Side.AI, ai),
        side_to_move=side_to_move, points=points,
        capture_progress=capture_progress)


def build_scenarios(include_late_game: bool = False) -> dict[str, GameState]:
    """The five fixed positions of Supporting Document 6.9 (late game optional)."""
    scenarios = {
        "opening": _position([(T, 3, 1), (S, 5, 0), (C, 4, 0)],
                             [(T, 4, 6), (S, 2, 7), (C, 3, 7)],
                             side_to_move=Side.HUMAN),
        "mid_game": _position([(T, 3, 2), (S, 4, 2), (C, 2, 3)],
                              [(T, 3, 4), (S, 3, 5), (C, 4, 4)]),
        "base_under_attack": _position([(C, 3, 6), (T, 3, 3), (S, 5, 3)],
                                       [(T, 3, 4), (S, 1, 6), (M, 4, 6)],
                                       capture_progress=(1, 0)),
        "defended_base": _position([(C, 3, 4), (T, 4, 3), (M, 4, 4)],
                                   [(T, 3, 6), (C, 4, 5), (S, 3, 7)]),
        "airstrike_available": _position([(T, 3, 2), (C, 3, 3), (S, 4, 3)],
                                         [(B, 3, 5), (S, 1, 6), (T, 5, 6)]),
    }
    if include_late_game:
        scenarios["late_game"] = _position([(C, 2, 3), (S, 5, 1)],
                                           [(C, 4, 4), (M, 2, 6)], points=(8, 8))
    return scenarios


def random_playout_states(count: int, seed: int, max_plies: int = 70) -> list[GameState]:
    """``count`` unfinished positions reached by random but repeatable play."""
    rng = random.Random(seed)
    types = list(UnitType)
    states, game = [], 0
    while len(states) < count:
        state = initial_state(tuple(rng.sample(types, 3)), tuple(rng.sample(types, 3)),
                              seed * 1000 + game, rng.choice(list(Side)))
        for _ in range(rng.randrange(0, max_plies)):
            if state.result is not None:
                break
            state = rules.apply_action(state, rng.choice(rules.legal_actions(state)))
        if state.result is None:
            states.append(state)
        game += 1
    return states


# ------------------------------------------------------------- running

def _row(name: str, depth: int, algorithm: str, result: SearchResult) -> dict:
    action = result.action
    target = "" if action.target is None else f"({action.target.row},{action.target.col})"
    return {"scenario": name, "depth": depth, "algorithm": algorithm,
            "action": f"{action.kind.name} {action.unit_id or ''} {target}".strip(),
            "score": result.score, "nodes": result.nodes,
            "cutoffs": result.cutoffs, "elapsed_ns": result.elapsed_ns}


def run_benchmark(scenarios: dict[str, GameState], depths: Sequence[int] = DEFAULT_DEPTHS,
                  repetitions: int = DEFAULT_REPETITIONS) -> list[dict]:
    """Warm up once, then paired runs in alternating order. One row per run."""
    rows = []
    for name, state in scenarios.items():
        if len(rules.legal_actions(state)) <= 1:
            continue                                    # nothing to choose
        for depth in depths:
            config = SearchConfig(depth=depth)
            for choose in ALGORITHMS.values():
                choose(state, config)                   # warm-up, not recorded
            for repetition in range(repetitions):
                order = list(ALGORITHMS)
                if repetition % 2:
                    order.reverse()
                results = {a: ALGORITHMS[a](state, config) for a in order}
                slow, fast = results["minimax"], results["alphabeta"]
                if (slow.action, slow.score) != (fast.action, fast.score):
                    raise AssertionError(f"{name} depth {depth}: searches disagree")
                rows.extend(_row(name, depth, a, results[a]) for a in order)
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Median, mean and n per scenario, depth and algorithm."""
    table = pd.DataFrame(rows)
    grouped = table.groupby(["scenario", "depth", "algorithm"])[["nodes", "elapsed_ns"]]
    return grouped.agg(["median", "mean", "count"])


def save_results(rows: list[dict], out_dir: str | Path) -> dict[str, Path]:
    """Write the raw CSV and the summary CSV; return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"raw": out / "benchmark_raw.csv", "summary": out / "benchmark_summary.csv"}
    pd.DataFrame(rows).to_csv(paths["raw"], index=False)
    summarize(rows).to_csv(paths["summary"])
    return paths


def plot_benchmark(csv_path: str | Path,
                   image_path: Optional[str | Path] = None) -> str | Path:
    """Nodes and time against depth for both algorithms, log scale."""
    import matplotlib
    matplotlib.use("Agg")                    # draw to a file, no window
    import matplotlib.pyplot as plt

    table = pd.read_csv(csv_path)
    medians = table.groupby(["algorithm", "depth"])[["nodes", "elapsed_ns"]].median()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, column in zip(axes, ("nodes", "elapsed_ns")):
        for algorithm in ALGORITHMS:
            series = medians.loc[algorithm][column]
            axis.plot(series.index, series.values, marker="o", label=algorithm)
        axis.set_xlabel("depth")
        axis.set_ylabel(f"median {column}")
        axis.set_yscale("log")
        axis.legend()
    figure.tight_layout()
    image_path = image_path or Path(csv_path).with_suffix(".png")
    figure.savefig(image_path, dpi=150)
    plt.close(figure)
    return image_path


def measure_branching(states: list[GameState]) -> dict[str, float]:
    """How many moves the search considers per position."""
    counts = pd.Series([len(candidate_actions(s)) for s in states])
    return {"mean": float(counts.mean()), "median": float(counts.median()),
            "max": int(counts.max())}
