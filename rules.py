"""rules.py  (Q17 so far: attack zones, damage and cover)

attack_targets is the ONE place that knows who can hit whom.
The rules, the UI highlights and the AI's safety score all call it,
so they can never disagree.

There is no line of sight: walls and units in between never block an attack.
Walls only block movement.

Import order stays one way:  domain -> config -> board -> state -> pathfinding -> rules
"""

from board import Board
from config import PROFILES
from domain import Direction, Position, Side, Terrain, UnitType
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
    raise ValueError(f"{attacker_type.name} cannot hit at distance {distance}") # If none of the above conditions is true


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
