"""state.py  (Q15)

GameState = one photo of the whole match at one moment.
It is frozen: to "change" the game we build a NEW GameState (Q20 will do this).

initial_state() builds the very first photo. ai_lineup() picks the AI's 3 units.

Import order stays one way:  domain.py -> config.py -> board.py -> state.py
"""

import random
from dataclasses import dataclass
from typing import Optional

from tactical_game.board import Board
from tactical_game.config import GameConfig, PROFILES
from tactical_game.domain import Direction, GameResult, Position, Side, Unit, UnitType

# Debug switch. When True, validate_invariants() is run after state changes.
# It is False by default because it would slow the AI search down.
DEBUG_VALIDATE = False

# Units per side = number of spawn slots in the config (so the "3" is not typed again).
MAX_UNITS = len(GameConfig.HUMAN_SPAWNS)

# The AI's lineup when no seed is given.
DEFAULT_AI_LINEUP = (UnitType.TANK, UnitType.SNIPER, UnitType.SCOUT)


def side_index(side: Side) -> int:
    """Position of a side inside a per-side pair: HUMAN is 0, AI is 1."""
    return 0 if side == Side.HUMAN else 1


# ---------------------------------------------------------------------------
# GAMESTATE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GameState:
    terrain: Board                                  # the map (Q14)
    units: tuple                                    # living Units, sorted by id
    side_to_move: Side = Side.HUMAN
    # "Per side" values are pairs: (human value, AI value). Use the helper methods below.
    points: tuple = (0, 0)
    capture_progress: tuple = (0, 0)                # own actions spent on the enemy base
    base_captured: tuple = (False, False)           # a base can be captured only once
    airstrike_used: tuple = (False, False)          # one airstrike per side
    ply: int = 0                                    # actions played so far
    seed: int = 0                                   # makes airstrike randomness repeatable
    strike_counter: int = 0                         # airstrikes so far
    result: Optional[GameResult] = None             # None while the match is on

    def __post_init__(self) -> None:
        # Always keep units as a tuple sorted by id, so equal positions look identical.
        # The class is frozen, so normal assignment is blocked. object.__setattr__ is the
        # one allowed trick, used only here while the object is being created.
        sorted_units = tuple(sorted(self.units, key=lambda unit: unit.id))
        object.__setattr__(self, "units", sorted_units)

    # --- Looking up units ---

    def unit(self, unit_id: str) -> Optional[Unit]:
        """The living unit with this id (for example "H1"), or None (dead or unknown)."""
        for unit in self.units:
            if unit.id == unit_id:
                return unit
        return None

    def unit_at(self, pos: Position) -> Optional[Unit]:
        """The living unit standing on this cell, or None."""
        for unit in self.units:
            if unit.pos == pos:
                return unit
        return None

    def living_units(self, side: Side) -> tuple:
        """All living units of one side. (Dead units are already removed.)"""
        return tuple(unit for unit in self.units if unit.side == side)

    # --- Reading the per-side pairs ---

    def points_of(self, side: Side) -> int:
        return self.points[side_index(side)]

    def capture_progress_of(self, side: Side) -> int:
        return self.capture_progress[side_index(side)]

    def base_captured_of(self, side: Side) -> bool:
        return self.base_captured[side_index(side)]

    def airstrike_used_of(self, side: Side) -> bool:
        return self.airstrike_used[side_index(side)]

    # --- Match status ---

    def is_terminal(self) -> bool:
        """True if the match is over."""
        return self.result is not None

    # --- Safety check (tests and debug mode only) ---

    def validate_invariants(self) -> None:
        """Check facts that must always be true. Raises ValueError if one is broken."""
        seen_cells = set()
        seen_ids = set()
        count = {Side.HUMAN: 0, Side.AI: 0}

        for unit in self.units:
            if unit.id in seen_ids:
                raise ValueError(f"Two units share the id {unit.id}")
            seen_ids.add(unit.id)

            if not self.terrain.is_inside(unit.pos):
                raise ValueError(f"Unit {unit.id} is off the board: {unit.pos}")
            if not self.terrain.is_passable(unit.pos):
                raise ValueError(f"Unit {unit.id} is on a wall: {unit.pos}")
            if unit.pos in seen_cells:
                raise ValueError(f"Two units share the cell {unit.pos}")
            seen_cells.add(unit.pos)

            max_hp = PROFILES[unit.unit_type].max_hp
            if not (1 <= unit.hp <= max_hp):
                raise ValueError(f"Unit {unit.id} has hp {unit.hp}, allowed 1 to {max_hp}")

            count[unit.side] += 1

        for side, number in count.items():
            if number > MAX_UNITS:
                raise ValueError(f"{side.name} has {number} units, the limit is {MAX_UNITS}")

        for value in self.points:
            if value < 0:
                raise ValueError("Points cannot be negative")


# ---------------------------------------------------------------------------
# BUILDING THE STARTING POSITION
# ---------------------------------------------------------------------------

def _check_lineup(lineup: tuple, name: str) -> None:
    """A lineup must be MAX_UNITS different UnitTypes."""
    if len(lineup) != MAX_UNITS:
        raise ValueError(f"{name} lineup must have {MAX_UNITS} unit types")
    for unit_type in lineup:
        if not isinstance(unit_type, UnitType):
            raise ValueError(f"{name} lineup has something that is not a UnitType: {unit_type}")
    if len(set(lineup)) != len(lineup):
        raise ValueError(f"{name} lineup must not repeat a unit type")


def _make_side_units(lineup: tuple, spawns: tuple, prefix: str, facing: Direction) -> list:
    """Create one side's units. The first type goes to the first spawn slot, and so on."""
    units = []
    for number, (unit_type, spawn) in enumerate(zip(lineup, spawns), start=1):
        units.append(Unit(
            id=f"{prefix}{number}",                 # H1, H2, H3 or A1, A2, A3
            side=Side.HUMAN if prefix == "H" else Side.AI,
            unit_type=unit_type,
            pos=spawn,
            hp=PROFILES[unit_type].max_hp,          # everyone starts at full hp
            facing=facing,
        ))
    return units


def initial_state(human_lineup: tuple, ai_lineup: tuple, seed: int,
                  first_side: Side = Side.HUMAN) -> GameState:
    """The starting position of a match."""
    _check_lineup(human_lineup, "Human")
    _check_lineup(ai_lineup, "AI")

    # Human units start facing east, AI units start facing west (towards the enemy).
    human_units = _make_side_units(human_lineup, GameConfig.HUMAN_SPAWNS, "H", Direction.E)
    ai_units = _make_side_units(ai_lineup, GameConfig.AI_SPAWNS, "A", Direction.W)

    state = GameState(
        terrain=Board.default(),
        units=tuple(human_units + ai_units),
        side_to_move=first_side,
        seed=seed,
    )
    if DEBUG_VALIDATE:
        state.validate_invariants()
    return state


def ai_lineup(seed: Optional[int]) -> tuple:
    """The AI's lineup. No seed: always Tank, Sniper, Scout. With a seed: a repeatable random pick."""
    if seed is None:
        return DEFAULT_AI_LINEUP
    generator = random.Random(seed)                 # same seed always gives the same picks
    return tuple(generator.sample(list(UnitType), MAX_UNITS))

