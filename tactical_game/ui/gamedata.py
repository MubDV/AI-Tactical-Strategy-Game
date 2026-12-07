"""Read-only facts the UI needs, taken from the real domain and config (Person 2's files).

The drawing code works with cells written as (row, col) tuples, because that is what the projection
and the camera use. The game itself uses `Position`. This file is the one place that converts, and
it holds the numbers the UI shows (HP, move range, win points) by reading `config`, never by copying them.
"""
from __future__ import annotations

from typing import Optional, Tuple

from tactical_game.board import Board
from tactical_game.config import PROFILES, GameConfig
from tactical_game.domain import BOARD_SIZE, Direction, Position, Side, Terrain, UnitType
from tactical_game.rules import _airstrike_area      # the rules' own 3x3 area; ask Person 2 to make it public

Cell = Tuple[int, int]                       # (row, col), each 0-7, row 0 at the top

BOARD_N = BOARD_SIZE
WIN_POINTS = GameConfig.WIN_POINTS
PLY_LIMIT = GameConfig.PLY_LIMIT
HOLD_ACTIONS = GameConfig.HOLD_ACTIONS

MAX_HP = {t: p.max_hp for t, p in PROFILES.items()}
MOVE = {t: p.move_range for t, p in PROFILES.items()}

NAMES = {UnitType.TANK: "Tank", UnitType.SNIPER: "Sniper", UnitType.SCOUT: "Scout",
         UnitType.BOMBER: "Bomber", UnitType.MINER: "Miner"}
LETTERS = {UnitType.TANK: "T", UnitType.SNIPER: "S", UnitType.SCOUT: "C", UnitType.BOMBER: "B", UnitType.MINER: "M"}
ATTACK_TEXT = {
    UnitType.TANK: "Hits the 1st or 2nd cell straight ahead. Turns only by moving.",
    UnitType.SNIPER: "Hits any enemy within 5 cells. Weaker up close.",
    UnitType.SCOUT: "Hits an adjacent enemy.",
    UnitType.BOMBER: "Missile 1-2 cells in a line. One airstrike per match.",
    UnitType.MINER: "Hits an adjacent enemy. Burrows 1-2 cells.",
}
ROSTER = (UnitType.TANK, UnitType.SNIPER, UnitType.SCOUT, UnitType.BOMBER, UnitType.MINER)

BOARD = Board.default()


def cell_of(p: Position) -> Cell:
    return (p.row, p.col)


def position_of(c: Cell) -> Position:
    return Position(c[0], c[1])


def facing_index(d: Direction) -> int:
    """N, E, S, W -> 0, 1, 2, 3 (the order the sprite code uses)."""
    return (Direction.N, Direction.E, Direction.S, Direction.W).index(d)


BASES = {Side.HUMAN: cell_of(GameConfig.HUMAN_BASE), Side.AI: cell_of(GameConfig.AI_BASE)}
WALLS = frozenset(cell_of(p) for p in GameConfig.WALLS)
COVER = frozenset(cell_of(p) for p in GameConfig.COVER) - frozenset(BASES.values())   # bases are drawn separately


def terrain_at(c: Cell) -> Terrain:
    return BOARD.terrain_at(position_of(c))


def is_base(c: Cell) -> Optional[Side]:
    for side, b in BASES.items():
        if b == c:
            return side
    return None


def airstrike_area(centre: Cell) -> list:
    """The cells an airstrike centred here can reach (3x3, clipped to the board), as (row, col). From the rules."""
    return [cell_of(p) for p in _airstrike_area(position_of(centre))]
