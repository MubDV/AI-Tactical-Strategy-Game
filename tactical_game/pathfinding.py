"""pathfinding.py  (Q16)

Two pure functions that answer "where can I walk?" and "how far is it?".
Pure = they only READ their inputs and return an answer. They never change the state.

Both use BFS (breadth-first search): explore the board in rings, first all cells
1 step away, then 2 steps, then 3, and so on. The first time BFS reaches a cell,
it got there by the shortest route.

Neighbours are always tried in the fixed order N, E, S, W (Position.neighbors does this),
so the same input always gives the same output.

Import order stays one way:  domain -> config -> board -> state -> pathfinding
"""

from collections import deque
from typing import Optional

from tactical_game.board import Board
from tactical_game.config import PROFILES
from tactical_game.domain import Position
from tactical_game.state import GameState


def reachable_cells(state: GameState, unit_id: str) -> dict:
    """Cells the unit can move to this turn: {Position: steps}.

    Rules: at most move_range steps, every step costs 1, walls block,
    cells with any living unit block. The unit's own cell is not included.
    """
    unit = state.unit(unit_id)
    if unit is None:
        raise ValueError(f"No living unit with id {unit_id}")

    move_range = PROFILES[unit.unit_type].move_range
    occupied = {other.pos for other in state.units}      # cells with a living unit

    distance = {unit.pos: 0}                  # distance map, also our "visited" list
    queue = deque([unit.pos])                 # cells waiting to be explored

    while queue:
        current = queue.popleft()             # take the OLDEST cell in the line
        if distance[current] == move_range:
            continue                          # at the limit: do not explore further

        for neighbor in current.neighbors():  # N, E, S, W
            if neighbor in distance:
                continue                      # already found
            if not state.terrain.is_passable(neighbor):
                continue                      # wall
            if neighbor in occupied:
                continue                      # another unit is standing there
            distance[neighbor] = distance[current] + 1
            queue.append(neighbor)

    del distance[unit.pos]                    # the starting cell is not a destination
    return distance


def shortest_distance(board: Board, start: Position, goal: Position) -> Optional[int]:
    """Number of steps of the shortest walk from start to goal, or None if impossible.

    Only terrain matters (walls block). Units are ignored. No range limit.
    """
    if not board.is_passable(start) or not board.is_passable(goal):
        return None                           # off the board or on a wall
    if start == goal:
        return 0

    distance = {start: 0}
    queue = deque([start])

    while queue:
        current = queue.popleft()
        for neighbor in current.neighbors():
            if neighbor in distance or not board.is_passable(neighbor):
                continue
            distance[neighbor] = distance[current] + 1
            if neighbor == goal:
                return distance[neighbor]     # first time we reach it is the shortest way
            queue.append(neighbor)

    return None                               # the queue ran out: goal cannot be reached
