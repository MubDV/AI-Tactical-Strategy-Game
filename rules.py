"""rules.py  (Q17 attack zones, damage, cover  and  Q18 special abilities)

attack_targets is the ONE place that knows who can hit whom.
The rules, the UI highlights and the AI's safety score all call it,
so they can never disagree.

There is no line of sight: walls and units in between never block an attack.
Walls only block movement.

Import order stays one way:  domain -> config -> board -> state -> pathfinding -> rules
"""

import random

from board import Board
from config import PROFILES, GameConfig
from domain import Action, ActionKind, Direction, Position, Side, Terrain, UnitType
from state import GameState

_ALL_DIRECTIONS = (Direction.N, Direction.E, Direction.S, Direction.W)


def attack_targets(state: GameState, unit_id: str) -> list:
    """Positions of the enemy units this unit could hit right now, sorted by (row, col).

    Tank   : the 1st or 2nd cell straight ahead in its facing direction.
    Sniper : any enemy at Manhattan distance 1 to its range.
    Scout, Miner, Bomber missile : straight lines in the four directions,
             as far as the unit's attack_range (1 for Scout and Miner, 2 for Bomber).
    """
    unit = state.unit(unit_id)
    if unit is None:
        raise ValueError(f"No living unit with id {unit_id}")

    reach = PROFILES[unit.unit_type].attack_range
    targets = []

    if unit.unit_type == UnitType.SNIPER:
        # A diamond shape: look at every enemy and measure the distance.
        for other in state.units:
            if other.side != unit.side:
                distance = unit.pos.manhattan(other.pos)
                if 1 <= distance <= reach:
                    targets.append(other.pos)
    else:
        # Straight lines. The Tank only looks the way it faces.
        if unit.unit_type == UnitType.TANK:
            directions = (unit.facing,)
        else:
            directions = _ALL_DIRECTIONS

        for direction in directions:
            cell = unit.pos
            for _ in range(reach):                 # step 1, then step 2 (if reach is 2)
                cell = cell.step(direction)        # we do NOT stop at walls or units
                enemy = state.unit_at(cell)
                if enemy is not None and enemy.side != unit.side:
                    targets.append(cell)

    targets.sort(key=lambda pos: (pos.row, pos.col))
    return targets


def damage_for(attacker_type: UnitType, distance: int) -> int:
    """Base damage of a hit (before cover). Only the Sniper depends on the distance."""
    profile = PROFILES[attacker_type]
    if not profile.damage_bands:
        return profile.damage                      # Tank, Scout, Bomber missile, Miner

    if distance < 1:
        raise ValueError(f"Distance must be at least 1, got {distance}")
    for max_distance, damage in profile.damage_bands:
        if distance <= max_distance:
            return damage
    raise ValueError(f"{attacker_type.name} cannot hit at distance {distance}")


def apply_cover(board: Board, damage: int, target_cell: Position) -> int:
    """Cover reduces a hit by 1, but never below 1."""
    if board.terrain_at(target_cell) == Terrain.COVER:
        return max(1, damage - 1)
    return damage


def threatened_units(state: GameState, side: Side) -> list:
    """Ids of side's units that at least one enemy can attack right now, sorted."""
    threatened = set()
    for attacker in state.units:
        if attacker.side == side:
            continue                               # only enemies of `side` attack it
        for cell in attack_targets(state, attacker.id):
            victim = state.unit_at(cell)
            threatened.add(victim.id)
    return sorted(threatened)


# ---------------------------------------------------------------------------
# Q18: special abilities (Miner burrow, Bomber airstrike, Tank facing)
# ---------------------------------------------------------------------------

def burrow_destinations(state: GameState, unit_id: str) -> list:
    """Cells a Miner can burrow to, sorted by (row, col). Not a Miner: empty list.

    The Miner lands exactly 1 or 2 cells away in a straight line (N, E, S, W).
    Cells in between may hold walls or units (it goes under them).
    The landing cell must be on the board, not a wall, and empty.
    It may be the enemy base.
    """
    unit = state.unit(unit_id)
    if unit is None:
        raise ValueError(f"No living unit with id {unit_id}")
    if unit.unit_type != UnitType.MINER:
        return []

    destinations = []
    for direction in _ALL_DIRECTIONS:
        cell = unit.pos
        for _ in range(GameConfig.BURROW_RANGE):
            cell = cell.step(direction)        # we pass over whatever is in between
            if state.terrain.is_passable(cell) and state.unit_at(cell) is None:
                destinations.append(cell)      # on the board, not a wall, nobody there

    destinations.sort(key=lambda pos: (pos.row, pos.col))
    return destinations


def can_airstrike(state: GameState, side: Side) -> bool:
    """True if the side has a living Bomber and has not used its airstrike yet."""
    if state.airstrike_used_of(side):
        return False
    return any(unit.side == side and unit.unit_type == UnitType.BOMBER
               for unit in state.units)


def airstrike_centres(state: GameState, unit_id: str) -> list:
    """Cells this Bomber may aim at, sorted by (row, col). Empty if it cannot strike.

    Every on-board cell within AIRSTRIKE_RANGE (Manhattan) of the Bomber, wall cells included.
    """
    unit = state.unit(unit_id)
    if unit is None:
        raise ValueError(f"No living unit with id {unit_id}")
    if unit.unit_type != UnitType.BOMBER or not can_airstrike(state, unit.side):
        return []

    strike_range = PROFILES[UnitType.BOMBER].airstrike_range
    centres = []
    for row in range(len(state.terrain.terrain)):
        for col in range(len(state.terrain.terrain[0])):
            cell = Position(row, col)
            if unit.pos.manhattan(cell) <= strike_range:
                centres.append(cell)
    return centres                              # the loops already give (row, col) order


def _airstrike_area(board: Board, centre: Position) -> list:
    """The 3x3 area around the centre, clipped to the board (4 to 9 squares)."""
    if not board.is_inside(centre):
        raise ValueError(f"Airstrike centre is off the board: {centre}")

    radius = GameConfig.AIRSTRIKE_RADIUS
    area = []
    for row in range(centre.row - radius, centre.row + radius + 1):
        for col in range(centre.col - radius, centre.col + radius + 1):
            cell = Position(row, col)
            if board.is_inside(cell):
                area.append(cell)               # wall squares count too
    return area


def airstrike_squares(state: GameState, centre: Position) -> list:
    """The 3 distinct squares an airstrike on this centre really hits, sorted by (row, col).

    The pick is random but repeatable: the generator is seeded from
    (state.seed, state.strike_counter), so the same state and centre always give the same squares.
    """
    area = _airstrike_area(state.terrain, centre)
    generator = random.Random(f"{state.seed}:{state.strike_counter}")
    chosen = generator.sample(area, GameConfig.AIRSTRIKE_HITS)
    chosen.sort(key=lambda pos: (pos.row, pos.col))
    return chosen


def airstrike_expected_damage(state: GameState, action: Action) -> dict:
    """{unit_id: expected damage} of an AIRSTRIKE action, without rolling any dice.

    Every square in the area has a 3-in-N chance of being struck (N = squares in the area).
    A unit standing in the area takes that chance times the damage after cover.
    Friends and enemies are both included.
    """
    if action.kind != ActionKind.AIRSTRIKE:
        raise ValueError("airstrike_expected_damage needs an AIRSTRIKE action")

    area = _airstrike_area(state.terrain, action.target)
    chance = GameConfig.AIRSTRIKE_HITS / len(area)
    strike_damage = PROFILES[UnitType.BOMBER].airstrike_damage

    expected = {}
    for unit in state.units:
        if unit.pos in area:
            damage = apply_cover(state.terrain, strike_damage, unit.pos)
            expected[unit.id] = chance * damage
    return expected


def facing_after_move(origin: Position, dest: Position) -> Direction:
    """The Direction a Tank faces after moving from origin to dest.

    Straight move: that direction.
    Diagonal (both row and column change): East or West, by the column change.
    """
    row_change = dest.row - origin.row
    col_change = dest.col - origin.col

    if row_change == 0 and col_change == 0:
        raise ValueError("A move must change the position")

    if row_change == 0:                         # moved along a row
        return Direction.E if col_change > 0 else Direction.W
    if col_change == 0:                         # moved along a column
        return Direction.S if row_change > 0 else Direction.N
    return Direction.E if col_change > 0 else Direction.W    # diagonal
