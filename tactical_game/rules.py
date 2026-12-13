"""rules.py  (Q17 to Q21 and make_state from Q22)

Q17 : attack_targets, damage_for, apply_cover, threatened_units
Q18 : special abilities (burrow, airstrike, Tank facing)
Q19 : legal_actions, is_legal
Q20 : apply_action, apply_action_expected
Q21 : capture, scoring and outcomes
Q22 : make_state (builds any hand-made position for tests)

attack_targets is the ONE place that knows who can hit whom.
The rules, the UI highlights and the AI's safety score all call it,
so they can never disagree.

Walls (boulders) block movement and normal attacks: a hit needs a clear line from the attacker
to the target (shot_blocked). Units in between never block, and an airstrike comes from above.

Import order stays one way:  domain -> config -> board -> state -> pathfinding -> rules
"""

import random
from dataclasses import replace
from typing import Optional

from tactical_game import state as state_mod            # we read state_mod.DEBUG_VALIDATE when we need it
from tactical_game.board import Board
from tactical_game.config import GameConfig, PROFILES
from tactical_game.domain import (BOARD_SIZE, Action, ActionKind, Direction, GameResult, Position,
                    Reason, RuleViolation, Side, Terrain, Unit, UnitType)
from tactical_game.pathfinding import reachable_cells, shortest_distance   # shortest_distance: the AI's heuristic calls it
from tactical_game.state import GameState, ai_lineup, initial_state, side_index   # the Rules API in the contract lists these here

# The ply limit lives here as a module variable so the --debug flag (--ply-limit N)
# and the tests can make it short. By default it is the number from GameConfig.
PLY_LIMIT = GameConfig.PLY_LIMIT

_ALL_DIRECTIONS = (Direction.N, Direction.E, Direction.S, Direction.W)


def shot_blocked(board: Board, start: Position, end: Position) -> bool:
    """True when a wall stands between two cells.

    The line from the centre of `start` to the centre of `end` must not cross a wall's square.
    Only touching its corner does not block. Everything is counted in half cells, so whole numbers.
    """
    dr, dc = end.row - start.row, end.col - start.col
    for row in range(min(start.row, end.row), max(start.row, end.row) + 1):
        for col in range(min(start.col, end.col), max(start.col, end.col) + 1):
            if board.terrain_at(Position(row, col)) != Terrain.WALL:
                continue
            # which side of the line each corner of the wall's square is on
            sides = [dc * (2 * (row - start.row) + i) - dr * (2 * (col - start.col) + j)
                     for i in (-1, 1) for j in (-1, 1)]
            if min(sides) < 0 < max(sides):
                return True
    return False


def attack_targets(state: GameState, unit_id: str) -> list:
    """Positions of the enemy units this unit could hit right now, sorted by (row, col).

    Tank   : the 1st or 2nd cell straight ahead in its facing direction.
    Sniper : any enemy at Manhattan distance 1 to its range.
    Scout, Miner, Bomber missile : straight lines in the four directions,
             as far as the unit's attack_range (1 for Scout and Miner, 2 for Bomber).
    A wall in the way blocks the hit, for every unit.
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
                if 1 <= distance <= reach and not shot_blocked(state.terrain, unit.pos, other.pos):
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
                cell = cell.step(direction)        # units do not stop the shot, walls do
                enemy = state.unit_at(cell)
                if enemy is not None and enemy.side != unit.side and not shot_blocked(state.terrain, unit.pos, cell):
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


# ===========================================================================
# Q18: SPECIAL ABILITIES (burrow, airstrike, Tank facing)
# ===========================================================================

def _living_unit(state: GameState, unit_id: str) -> Unit:
    """The living unit with this id. Asking for a dead or unknown unit is a bug, so it raises."""
    unit = state.unit(unit_id)
    if unit is None:
        raise ValueError(f"No living unit with id {unit_id}")
    return unit


def _sort_cells(cells: list) -> list:
    """Sort positions by (row, col) so every list we return has a stable order."""
    return sorted(cells, key=lambda pos: (pos.row, pos.col))


def burrow_destinations(state: GameState, unit_id: str) -> list:
    """Cells a Miner can burrow to, sorted by (row, col). Other unit types get [].

    The Miner goes 1 or 2 cells in a straight line (N, E, S, W). The tunnel passes
    under walls and units, but the LANDING cell must be on the board, not a wall
    and empty. Landing on the enemy base is allowed (it starts a capture).
    """
    unit = _living_unit(state, unit_id)
    if unit.unit_type != UnitType.MINER:
        return []

    landings = []
    for direction in _ALL_DIRECTIONS:
        cell = unit.pos
        for _ in range(GameConfig.BURROW_RANGE):       # 1 cell away, then 2 cells away
            cell = cell.step(direction)
            if not cell.in_bounds():
                break                                  # past the edge, the next one is off too
            if state.terrain.is_passable(cell) and state.unit_at(cell) is None:
                landings.append(cell)
    return _sort_cells(landings)


def can_airstrike(state: GameState, side: Side) -> bool:
    """True if the side has a living Bomber and has not used its one airstrike."""
    has_bomber = any(unit.side == side and unit.unit_type == UnitType.BOMBER
                     for unit in state.units)
    return has_bomber and not state.airstrike_used_of(side)


def airstrike_centres(state: GameState, unit_id: str) -> list:
    """Cells this Bomber can pick as the centre of an airstrike, sorted by (row, col).

    Every on-board cell within AIRSTRIKE_RANGE (Manhattan) of the Bomber.
    Not a Bomber, or the side cannot strike: [].
    legal_actions, the UI preview and the AI all call this one function.
    """
    unit = _living_unit(state, unit_id)
    if unit.unit_type != UnitType.BOMBER or not can_airstrike(state, unit.side):
        return []

    reach = PROFILES[UnitType.BOMBER].airstrike_range
    centres = []
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            cell = Position(row, col)
            if unit.pos.manhattan(cell) <= reach:
                centres.append(cell)
    return centres                                     # row-major loop is already sorted


def facing_after_move(origin: Position, dest: Position) -> Direction:
    """The Direction a Tank faces after moving from origin to dest.

    Straight move: that direction. Diagonal destination (one step in each axis):
    east or west by the column change.
    """
    row_change = dest.row - origin.row
    col_change = dest.col - origin.col
    if row_change == 0 and col_change == 0:
        raise ValueError("A move must change the position")
    if col_change == 0:                                # straight up or down
        return Direction.N if row_change < 0 else Direction.S
    return Direction.E if col_change > 0 else Direction.W   # straight sideways or diagonal


def airstrike_area(centre: Position) -> list:
    """The 3x3 area around the centre, clipped to the board (4 to 9 cells), row-major."""
    area = []
    for row_change in (-1, 0, 1):
        for col_change in (-1, 0, 1):
            cell = Position(centre.row + row_change, centre.col + col_change)
            if cell.in_bounds():
                area.append(cell)
    return area


_airstrike_area = airstrike_area            # the old private name still works


def airstrike_squares(state: GameState, centre: Position) -> list:
    """The 3 squares an airstrike really hits, sorted by (row, col).

    The 3x3 area is clipped to the board (wall squares count, a hit on a wall hits
    nothing). Then 3 different squares are picked with a Random seeded from
    (state.seed, state.strike_counter), so the same state always gives the same squares.
    """
    area = _airstrike_area(centre)
    generator = random.Random(f"{state.seed}:{state.strike_counter}")   # string seed is repeatable
    return _sort_cells(generator.sample(area, 3))


def airstrike_expected_damage(state: GameState, action: Action) -> dict:
    """{unit_id: expected damage} of an AIRSTRIKE action, without rolling any dice.

    N = number of on-board squares in the area. Each square is hit with chance 3 in N,
    so a unit in the area expects (3 / N) * damage. Cover reduces the damage by 1.
    Friends and enemies are both listed. Person 3's search uses this.
    """
    if action.kind != ActionKind.AIRSTRIKE:
        raise ValueError("airstrike_expected_damage needs an AIRSTRIKE action")

    area = _airstrike_area(action.target)
    chance = 3 / len(area)
    base_damage = PROFILES[UnitType.BOMBER].airstrike_damage

    expected = {}
    for cell in area:
        victim = state.unit_at(cell)
        if victim is not None:
            expected[victim.id] = apply_cover(state.terrain, base_damage, cell) * chance
    return expected


# ===========================================================================
# Q19: LEGAL ACTIONS
# ===========================================================================

def legal_actions(state: GameState) -> list:
    """Every legal Action for the side to move.

    Stable order: units by id, then kind (MOVE, ATTACK, AIRSTRIKE, BURROW),
    then target row, then target column. PASS is returned only when there is
    nothing else to do. A finished match returns an empty list.
    """
    if state.is_terminal():
        return []

    actions = []
    for unit in state.units:                           # units are already sorted by id
        if unit.side != state.side_to_move:
            continue

        unit_actions = []
        for cell in reachable_cells(state, unit.id):
            unit_actions.append(Action.move(unit.id, cell))
        for cell in attack_targets(state, unit.id):
            unit_actions.append(Action.attack(unit.id, cell))
        for cell in burrow_destinations(state, unit.id):
            unit_actions.append(Action.burrow(unit.id, cell))
        for cell in airstrike_centres(state, unit.id):
            unit_actions.append(Action.airstrike(unit.id, cell))

        unit_actions.sort(key=lambda a: (a.kind.value, a.target.row, a.target.col))
        actions.extend(unit_actions)

    if not actions:
        return [Action.pass_turn()]
    return actions


def is_legal(state: GameState, action: Action) -> bool:
    """True if the action is one of legal_actions(state)."""
    return action in legal_actions(state)


# ===========================================================================
# Q21: CAPTURE, SCORING AND OUTCOMES  (written before Q20 because Q20 calls it)
# ===========================================================================

def _other(side: Side) -> Side:
    return Side.AI if side == Side.HUMAN else Side.HUMAN


def update_capture(state: GameState, acting_side: Side) -> GameState:
    """Update capture progress, capture points and base_captured after an action.

    Runs once for each side. A side "holds" when one of ITS units stands on the
    ENEMY base. Own unit on own base is not a holder.
      - not holding, or already captured that base : progress 0
      - holding and it was this side's own action  : progress + 1 (the move onto
        the base is the first one, PASS counts too)
      - holding and the opponent just acted        : progress unchanged
    At HOLD_ACTIONS: award CAPTURE_POINTS once, mark captured, reset progress.
    """
    points = list(state.points)
    progress = list(state.capture_progress)
    captured = list(state.base_captured)

    for side in (Side.HUMAN, Side.AI):
        i = side_index(side)
        enemy_base = state.terrain.base_of(_other(side))
        standing = state.unit_at(enemy_base)
        holds = standing is not None and standing.side == side

        if not holds or captured[i]:
            progress[i] = 0
        elif side == acting_side:
            progress[i] += 1
        # else: the opponent acted, progress stays as it is

        if progress[i] >= GameConfig.HOLD_ACTIONS:
            points[i] += GameConfig.CAPTURE_POINTS
            captured[i] = True
            progress[i] = 0

    return replace(state, points=tuple(points), capture_progress=tuple(progress),
                   base_captured=tuple(captured))


def check_outcome(state: GameState) -> Optional[GameResult]:
    """The GameResult if the match is over, else None. Checked in this order:
    elimination, points >= WIN_POINTS, ply limit (higher points wins, equal is a draw).
    """
    human_units = len(state.living_units(Side.HUMAN))
    ai_units = len(state.living_units(Side.AI))
    if human_units == 0 and ai_units == 0:
        return GameResult(None, Reason.ELIMINATION)    # cannot really happen, kept for safety
    if ai_units == 0:
        return GameResult(Side.HUMAN, Reason.ELIMINATION)
    if human_units == 0:
        return GameResult(Side.AI, Reason.ELIMINATION)

    human_points = state.points_of(Side.HUMAN)
    ai_points = state.points_of(Side.AI)

    if human_points >= GameConfig.WIN_POINTS or ai_points >= GameConfig.WIN_POINTS:
        return GameResult(_higher(human_points, ai_points), Reason.POINTS)

    if state.ply >= PLY_LIMIT:
        return GameResult(_higher(human_points, ai_points), Reason.PLY_LIMIT)

    return None


def _higher(human_points: int, ai_points: int) -> Optional[Side]:
    """The side with more points, or None for a tie."""
    if human_points > ai_points:
        return Side.HUMAN
    if ai_points > human_points:
        return Side.AI
    return None


# ===========================================================================
# Q20: APPLY ACTION
# ===========================================================================

def _why_illegal(state: GameState, action: Action) -> str:
    """A short message for the UI that says why an action was refused."""
    if state.is_terminal():
        return "The match is over."
    if action.kind == ActionKind.PASS:
        return "You can only pass when you have no other action."
    unit = state.unit(action.unit_id)
    if unit is None:
        return f"Unit {action.unit_id} is not on the board."
    if unit.side != state.side_to_move:
        return f"It is not {unit.id}'s turn."
    return f"{action.kind.name} to ({action.target.row},{action.target.col}) is not legal for {unit.id}."


def _deal_damage(units: dict, target: Unit, damage: int) -> bool:
    """Hurt a unit inside the working dict. Returns True if it died (and removes it)."""
    new_hp = target.hp - damage
    if new_hp <= 0:
        del units[target.id]
        return True
    units[target.id] = target.with_hp(new_hp)
    return False


def _apply(state: GameState, action: Action, expected: bool) -> GameState:
    """Shared code of apply_action and apply_action_expected (action is already checked)."""
    side = state.side_to_move
    me = side_index(side)

    units = {unit.id: unit for unit in state.units}    # a working copy, the state is not touched
    points = list(state.points)
    airstrike_used = list(state.airstrike_used)
    strike_counter = state.strike_counter

    if action.kind == ActionKind.MOVE:
        actor = units[action.unit_id]
        moved = actor.with_pos(action.target)
        if actor.unit_type == UnitType.TANK:
            moved = moved.with_facing(facing_after_move(actor.pos, action.target))
        units[actor.id] = moved

    elif action.kind == ActionKind.BURROW:
        actor = units[action.unit_id]
        units[actor.id] = actor.with_pos(action.target)

    elif action.kind == ActionKind.ATTACK:
        actor = units[action.unit_id]
        victim = units[state.unit_at(action.target).id]
        damage = damage_for(actor.unit_type, actor.pos.manhattan(victim.pos))
        damage = apply_cover(state.terrain, damage, victim.pos)
        if _deal_damage(units, victim, damage):
            points[me] += GameConfig.KILL_POINTS

    elif action.kind == ActionKind.AIRSTRIKE:
        airstrike_used[me] = True
        if not expected:                               # the search never rolls the dice
            base_damage = PROFILES[UnitType.BOMBER].airstrike_damage
            for cell in airstrike_squares(state, action.target):
                victim = state.unit_at(cell)
                if victim is None or victim.id not in units:
                    continue                           # empty square or a wall
                damage = apply_cover(state.terrain, base_damage, cell)
                died = _deal_damage(units, victim, damage)
                if died and victim.side != side:       # killing your own unit scores nothing
                    points[me] += GameConfig.KILL_POINTS
            strike_counter += 1

    # ActionKind.PASS changes nothing here. It still counts as an action below.

    new_state = replace(
        state,
        units=tuple(units.values()),
        points=tuple(points),
        airstrike_used=tuple(airstrike_used),
        strike_counter=strike_counter,
        ply=state.ply + 1,
    )
    new_state = update_capture(new_state, side)

    result = check_outcome(new_state)
    if result is not None:
        new_state = replace(new_state, result=result)  # match over: side_to_move stays
    else:
        new_state = replace(new_state, side_to_move=_other(side))

    if state_mod.DEBUG_VALIDATE:
        new_state.validate_invariants()
    return new_state


def apply_action(state: GameState, action: Action) -> GameState:
    """Play one action and return the NEW state. The old state is never changed.

    Raises RuleViolation (with a message for the UI) if the action is not legal.
    """
    if not is_legal(state, action):
        raise RuleViolation(_why_illegal(state, action))
    return _apply(state, action, expected=False)


def apply_action_expected(state: GameState, action: Action) -> GameState:
    """Same as apply_action, for SEARCH ONLY. An AIRSTRIKE rolls no dice and deals no
    damage: it only marks the strike used, adds 1 to the ply and passes the turn.
    That way the AI can never see the real random outcome.
    """
    if not is_legal(state, action):
        raise RuleViolation(_why_illegal(state, action))
    return _apply(state, action, expected=True)


# ===========================================================================
# Q22: make_state (hand-made positions for tests and for the benchmark scenarios)
# ===========================================================================

def make_state(units, side_to_move: Side = Side.HUMAN, points: tuple = (0, 0),
               capture_progress: tuple = (0, 0), base_captured: tuple = (False, False),
               airstrike_used: tuple = (False, False), ply: int = 0, seed: int = 0,
               strike_counter: int = 0, result: Optional[GameResult] = None) -> GameState:
    """Build any position by hand and check it with validate_invariants()."""
    state = GameState(
        terrain=Board.default(),
        units=tuple(units),
        side_to_move=side_to_move,
        points=tuple(points),
        capture_progress=tuple(capture_progress),
        base_captured=tuple(base_captured),
        airstrike_used=tuple(airstrike_used),
        ply=ply,
        seed=seed,
        strike_counter=strike_counter,
        result=result,
    )
    state.validate_invariants()
    return state
