"""bench_rules.py  (Q22, Phase 2 timing)

Times legal_actions and apply_action over 10,000 random states and prints the cost per call.
Tell Person 3 the numbers. Run:  python bench_rules.py
"""

import random
import time

from tactical_game import state as state_mod
from tactical_game.domain import Side, UnitType
from tactical_game.rules import apply_action, legal_actions


def collect_states(count: int, seed: int = 1) -> list:
    """Play random games and keep every state we pass through, until we have `count`."""
    rng = random.Random(seed)
    states = []
    game = 0
    while len(states) < count:
        lineup_h = tuple(rng.sample(list(UnitType), 3))
        lineup_a = tuple(rng.sample(list(UnitType), 3))
        state = state_mod.initial_state(lineup_h, lineup_a, seed=game)
        game += 1
        while not state.is_terminal() and len(states) < count:
            states.append(state)
            state = apply_action(state, rng.choice(legal_actions(state)))
    return states


def main() -> None:
    states = collect_states(10_000)

    start = time.perf_counter()
    all_actions = [legal_actions(s) for s in states]
    legal_time = time.perf_counter() - start

    rng = random.Random(2)
    pairs = [(s, rng.choice(a)) for s, a in zip(states, all_actions)]
    start = time.perf_counter()
    for s, a in pairs:
        apply_action(s, a)
    apply_time = time.perf_counter() - start

    n = len(states)
    print(f"states: {n}")
    print(f"legal_actions : {legal_time / n * 1e6:.1f} microseconds per call")
    print(f"apply_action  : {apply_time / n * 1e6:.1f} microseconds per call")
    print(f"mean legal actions per state: {sum(len(a) for a in all_actions) / n:.1f}")


if __name__ == "__main__":
    main()
