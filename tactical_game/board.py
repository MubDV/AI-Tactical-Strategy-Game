"""board.py  (Q14)

The Board is only the MAP: which cell is open, wall or cover.
It does not know about units, turns or points (that is GameState, Q15).

Why a separate file? Board.default() needs GameConfig, and config.py already
imports domain.py. So the Board cannot live in domain.py (circular import).
Import order stays one way:  domain.py -> config.py -> board.py
"""

from dataclasses import dataclass
from typing import Optional

from tactical_game.config import GameConfig
from tactical_game.domain import Position, Side, Terrain


@dataclass(frozen=True)
class Board:
    terrain: tuple          # tuple of tuples of Terrain, read it as terrain[row][col]
    human_base: Position
    ai_base: Position

    def __post_init__(self) -> None:
        # Safety check: every row must have the same length (a proper grid).
        if len(self.terrain) == 0:
            raise ValueError("Board has no rows")
        width = len(self.terrain[0])
        for row in self.terrain:
            if len(row) != width:
                raise ValueError("All board rows must have the same length")

    # --- Building a board ---

    @staticmethod
    def default(config: Optional[GameConfig] = None) -> "Board":
        """Build the baseline map from GameConfig (or from a config you pass in)."""
        if config is None:
            config = GameConfig()

        rows = []
        for row in range(config.BOARD_SIZE):
            cells = []
            for col in range(config.BOARD_SIZE):
                pos = Position(row, col)
                if pos in config.WALLS:
                    cells.append(Terrain.WALL)
                elif pos in config.COVER:
                    cells.append(Terrain.COVER)
                else:
                    cells.append(Terrain.OPEN)
            rows.append(tuple(cells))       # each row becomes a tuple

        return Board(tuple(rows), config.HUMAN_BASE, config.AI_BASE)

    # --- Questions about the map ---

    def is_inside(self, pos: Position) -> bool:
        """True if the cell is on this board."""
        return 0 <= pos.row < len(self.terrain) and 0 <= pos.col < len(self.terrain[0])

    def terrain_at(self, pos: Position) -> Terrain:
        """What is on this cell? Asking about a cell off the board is a bug, so it raises."""
        if not self.is_inside(pos):
            raise ValueError(f"Cell is off the board: {pos}")
        return self.terrain[pos.row][pos.col]

    def is_passable(self, pos: Position) -> bool:
        """Can a unit walk here? Off the board and walls are not passable."""
        if not self.is_inside(pos):
            return False
        return self.terrain[pos.row][pos.col] != Terrain.WALL

    def base_of(self, side: Side) -> Position:
        """The base cell of the given side."""
        if side == Side.HUMAN:
            return self.human_base
        return self.ai_base
