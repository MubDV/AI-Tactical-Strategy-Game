"""test_rules.py  (Q22)  Run with:  pytest test_rules.py"""

import random

import pytest

from tactical_game import rules
from tactical_game import state as state_mod
from tactical_game.domain import (Action, ActionKind, Direction, GameResult, Position, Reason,
                    RuleViolation, Side, Unit, UnitType)
from tactical_game.config import PROFILES
from tactical_game.rules import (airstrike_centres, airstrike_expected_damage, airstrike_squares,
                   apply_action, apply_action_expected, apply_cover, attack_targets,
                   burrow_destinations, can_airstrike, check_outcome, damage_for,
                   facing_after_move, is_legal, legal_actions, make_state,
                   threatened_units)

H, A = Side.HUMAN, Side.AI
TANK, SNIPER, SCOUT, BOMBER, MINER = (UnitType.TANK, UnitType.SNIPER, UnitType.SCOUT,
                                      UnitType.BOMBER, UnitType.MINER)
E, W, N, S = Direction.E, Direction.W, Direction.N, Direction.S


def U(uid, unit_type, row, col, hp=None, facing=E):
    """Short way to build a unit. Side comes from the id letter. Full hp by default."""
    side = H if uid[0] == "H" else A
    return Unit(uid, side, unit_type, Position(row, col),
                PROFILES[unit_type].max_hp if hp is None else hp, facing)


def P(row, col):
    return Position(row, col)


def first_action(state, unit_id, kind):
    """The first legal action of this unit with this kind."""
    for action in legal_actions(state):
        if action.unit_id == unit_id and action.kind == kind:
            return action
    raise AssertionError(f"{unit_id} has no legal {kind.name}")


# ---------------------------------------------------------------------------
# Q17: attack zones
# ---------------------------------------------------------------------------

def test_tank_hits_first_and_second_cell_ahead_only():
    state = make_state([U("H1", TANK, 0, 0, facing=E), U("A1", SCOUT, 0, 2),
                        U("A2", SCOUT, 1, 0), U("A3", MINER, 7, 7)])
    assert attack_targets(state, "H1") == [P(0, 2)]          # 2nd cell ahead; (1,0) is sideways


def test_tank_cannot_hit_behind():
    state = make_state([U("H1", TANK, 3, 3, facing=E), U("A1", SCOUT, 3, 2), U("A2", MINER, 7, 7)])
    assert attack_targets(state, "H1") == []


def test_no_line_of_sight_for_tank_through_wall():
    # wall at (2,2): the Tank at (2,1) still hits the enemy at (2,3)? That is 2 cells ahead.
    state = make_state([U("H1", TANK, 2, 1, facing=E), U("A1", SCOUT, 2, 3), U("A2", MINER, 7, 7)])
    assert attack_targets(state, "H1") == [P(2, 3)]


def test_sniper_range_cap_and_bands():
    state = make_state([U("H1", SNIPER, 0, 0), U("A1", SCOUT, 0, 5), U("A2", SCOUT, 0, 6),
                        U("A3", MINER, 4, 1)])
    assert attack_targets(state, "H1") == [P(0, 5), P(4, 1)]  # distance 5 and 5; (0,6) is 6, too far
    assert [damage_for(SNIPER, d) for d in (1, 2, 3, 4, 5)] == [1, 1, 2, 2, 3]
    with pytest.raises(ValueError):
        damage_for(SNIPER, 6)


def test_scout_and_miner_adjacent_only():
    for unit_type in (SCOUT, MINER):
        state = make_state([U("H1", unit_type, 3, 3), U("A1", SCOUT, 3, 4),
                            U("A2", SCOUT, 4, 4), U("A3", SCOUT, 3, 5)])
        assert attack_targets(state, "H1") == [P(3, 4)]


def test_bomber_missile_two_cells_straight():
    state = make_state([U("H1", BOMBER, 3, 3), U("A1", SCOUT, 3, 5), U("A2", SCOUT, 4, 4),
                        U("A3", SCOUT, 0, 3)])
    assert attack_targets(state, "H1") == [P(3, 5)]


def test_cover_reduces_by_one_minimum_one():
    state = make_state([U("H1", SCOUT, 0, 0), U("A1", SCOUT, 7, 7)])
    assert apply_cover(state.terrain, 5, P(3, 3)) == 4        # (3,3) is cover
    assert apply_cover(state.terrain, 1, P(3, 3)) == 1        # never below 1
    assert apply_cover(state.terrain, 5, P(0, 0)) == 5        # open cell


def test_threatened_units():
    state = make_state([U("H1", SCOUT, 3, 3), U("H2", MINER, 0, 0), U("A1", SCOUT, 3, 4),
                        U("A2", MINER, 7, 7)])
    assert threatened_units(state, H) == ["H1"]
    assert threatened_units(state, A) == ["A1"]


# ---------------------------------------------------------------------------
# Q18: special abilities
# ---------------------------------------------------------------------------

def test_tank_facing_straight_and_diagonal():
    assert facing_after_move(P(3, 3), P(2, 3)) == N
    assert facing_after_move(P(3, 3), P(5, 3)) == S
    assert facing_after_move(P(3, 3), P(3, 1)) == W
    assert facing_after_move(P(3, 3), P(2, 4)) == E           # diagonal: by column change
    assert facing_after_move(P(3, 3), P(4, 2)) == W
    with pytest.raises(ValueError):
        facing_after_move(P(3, 3), P(3, 3))


def test_tank_facing_changes_only_on_a_move():
    state = make_state([U("H1", TANK, 3, 3, facing=E), U("A1", SCOUT, 3, 5), U("A2", MINER, 7, 7)])
    after_attack = apply_action(state, Action.attack("H1", P(3, 5)))
    assert after_attack.unit("H1").facing == E
    after_move = apply_action(state, Action.move("H1", P(2, 4)))   # diagonal up-right
    assert after_move.unit("H1").facing == E
    state_w = make_state([U("H1", TANK, 3, 3, facing=E), U("A1", MINER, 7, 7)])
    assert apply_action(state_w, Action.move("H1", P(4, 2))).unit("H1").facing == W


def test_burrow_under_wall_and_unit():
    # Miner at (2,1). Wall at (2,2). Enemy at (3,1).
    state = make_state([U("H1", MINER, 2, 1), U("A1", SCOUT, 3, 1), U("A2", MINER, 7, 7)])
    cells = burrow_destinations(state, "H1")
    assert P(2, 2) not in cells                    # wall: cannot land
    assert P(2, 3) in cells                        # 2 cells east, under the wall
    assert P(3, 1) not in cells                    # occupied
    assert P(4, 1) in cells                        # 2 cells south, under the enemy


def test_burrow_board_edge_and_other_types():
    state = make_state([U("H1", MINER, 0, 0), U("H2", SCOUT, 3, 3), U("A1", MINER, 7, 7)])
    assert burrow_destinations(state, "H1") == [P(0, 1), P(0, 2), P(1, 0), P(2, 0)]
    assert burrow_destinations(state, "H2") == []


def test_burrow_onto_enemy_base_allowed_not_onto_occupied():
    state = make_state([U("H1", MINER, 3, 4), U("A1", SCOUT, 7, 7)])
    assert P(3, 6) in burrow_destinations(state, "H1")
    blocked = make_state([U("H1", MINER, 3, 4), U("A1", SCOUT, 3, 6)])
    assert P(3, 6) not in burrow_destinations(blocked, "H1")


def test_airstrike_centres_limited_by_range():
    state = make_state([U("H1", BOMBER, 0, 0), U("A1", SCOUT, 7, 7)])
    centres = airstrike_centres(state, "H1")
    assert P(0, 4) in centres and P(2, 2) in centres
    assert P(0, 5) not in centres and P(3, 2) not in centres   # distance 5
    assert all(P(0, 0).manhattan(c) <= 4 for c in centres)
    assert airstrike_centres(state, "A1") == []


def test_airstrike_once_per_side():
    state = make_state([U("H1", BOMBER, 3, 3), U("A1", SCOUT, 7, 7)], airstrike_used=(True, False))
    assert not can_airstrike(state, H) and airstrike_centres(state, "H1") == []


def test_airstrike_squares_clip_distinct_and_repeatable():
    state = make_state([U("H1", BOMBER, 0, 0), U("A1", SCOUT, 7, 7)], seed=42)
    corner = airstrike_squares(state, P(0, 0))                  # only 4 squares exist here
    assert len(corner) == 3 and len(set(corner)) == 3
    assert all(c.in_bounds() and c.manhattan(P(0, 0)) <= 2 for c in corner)
    assert airstrike_squares(state, P(3, 3)) == airstrike_squares(state, P(3, 3))
    other = make_state([U("H1", BOMBER, 0, 0), U("A1", SCOUT, 7, 7)], seed=42, strike_counter=1)
    # different counter is allowed to give a different pick; at least it must stay valid
    assert len(airstrike_squares(other, P(3, 3))) == 3


def test_airstrike_expected_damage_chance_and_cover():
    state = make_state([U("H1", BOMBER, 0, 0), U("A1", SCOUT, 3, 3),   # cover cell
                        U("A2", SCOUT, 3, 4)])                         # open cell
    expected = airstrike_expected_damage(state, Action.airstrike("H1", P(3, 3)))
    assert expected["A1"] == pytest.approx(5 * 3 / 9)           # 6 minus cover
    assert expected["A2"] == pytest.approx(6 * 3 / 9)
    corner = airstrike_expected_damage(
        make_state([U("H1", BOMBER, 0, 0), U("A1", SCOUT, 0, 1)]), Action.airstrike("H1", P(0, 0)))
    assert corner["A1"] == pytest.approx(6 * 3 / 4)             # 4 squares at the corner


# ---------------------------------------------------------------------------
# Q19: legal actions
# ---------------------------------------------------------------------------

def test_legal_actions_order_is_stable_and_complete():
    state = make_state([U("H1", MINER, 3, 3), U("H2", SCOUT, 0, 0), U("A1", SCOUT, 3, 4)])
    actions = legal_actions(state)
    assert actions == legal_actions(state)
    assert {a.unit_id for a in actions} == {"H1", "H2"}
    keys = [(a.unit_id, a.kind.value, a.target.row, a.target.col) for a in actions]
    assert keys == sorted(keys)
    kinds = {a.kind for a in actions if a.unit_id == "H1"}
    assert kinds == {ActionKind.MOVE, ActionKind.ATTACK, ActionKind.BURROW}
    assert all(is_legal(state, a) for a in actions)


def test_pass_only_when_forced_and_finished_match_is_empty():
    normal = make_state([U("H1", SCOUT, 0, 0), U("A1", SCOUT, 7, 7)])
    assert Action.pass_turn() not in legal_actions(normal)
    assert not is_legal(normal, Action.pass_turn())
    no_units = make_state([U("A1", SCOUT, 7, 7)])               # human to move but has nothing
    assert legal_actions(no_units) == [Action.pass_turn()]
    done = make_state([U("H1", SCOUT, 0, 0), U("A1", SCOUT, 7, 7)],
                      result=GameResult(H, Reason.POINTS))
    assert legal_actions(done) == []


def test_only_side_to_move_and_alive_units_can_act():
    state = make_state([U("H1", SCOUT, 0, 0), U("A1", SCOUT, 7, 7)])
    assert not is_legal(state, Action.move("A1", P(7, 6)))      # AI unit, human to move
    assert not is_legal(state, Action.move("H9", P(0, 1)))      # unit does not exist


def test_airstrike_in_legal_actions_only_when_allowed():
    state = make_state([U("H1", BOMBER, 3, 3), U("A1", SCOUT, 7, 7)])
    assert any(a.kind == ActionKind.AIRSTRIKE for a in legal_actions(state))
    used = make_state([U("H1", BOMBER, 3, 3), U("A1", SCOUT, 7, 7)], airstrike_used=(True, False))
    assert not any(a.kind == ActionKind.AIRSTRIKE for a in legal_actions(used))


# ---------------------------------------------------------------------------
# Q20: apply_action
# ---------------------------------------------------------------------------

def test_move_changes_position_ply_and_side():
    state = make_state([U("H1", SCOUT, 0, 0), U("A1", SCOUT, 7, 7)])
    new = apply_action(state, Action.move("H1", P(0, 3)))
    assert new.unit("H1").pos == P(0, 3) and new.ply == 1 and new.side_to_move == A
    assert state.unit("H1").pos == P(0, 0) and state.ply == 0  # old state untouched


def test_attack_with_cover_and_kill_points():
    state = make_state([U("H1", SCOUT, 3, 2), U("A1", SCOUT, 3, 3, hp=8), U("A2", MINER, 7, 7)])
    hit = apply_action(state, Action.attack("H1", P(3, 3)))     # 3 damage minus cover = 2
    assert hit.unit("A1").hp == 6 and hit.points_of(H) == 0
    weak = make_state([U("H1", SCOUT, 3, 2), U("A1", SCOUT, 3, 3, hp=2), U("A2", MINER, 7, 7)])
    kill = apply_action(weak, Action.attack("H1", P(3, 3)))
    assert kill.unit("A1") is None and kill.points_of(H) == 2   # 2 damage kills hp 2, +2 points


def test_burrow_moves_the_miner():
    state = make_state([U("H1", MINER, 2, 1), U("A1", SCOUT, 7, 7)])
    assert apply_action(state, Action.burrow("H1", P(2, 3))).unit("H1").pos == P(2, 3)


def test_illegal_action_raises_and_leaves_state_alone():
    state = make_state([U("H1", SCOUT, 0, 0), U("A1", SCOUT, 7, 7)])
    before = repr(state)
    for bad in (Action.move("H1", P(7, 7)), Action.pass_turn(), Action.move("A1", P(7, 6))):
        with pytest.raises(RuleViolation):
            apply_action(state, bad)
    assert repr(state) == before


def test_real_airstrike_hits_friend_and_foe_and_is_repeatable():
    units = [U("H1", BOMBER, 3, 3), U("H2", SCOUT, 4, 3, hp=1), U("A1", SCOUT, 4, 4, hp=1),
             U("A2", SCOUT, 3, 4, hp=1)]
    state = make_state(units, seed=7)
    action = Action.airstrike("H1", P(4, 4))
    first = apply_action(state, action)
    assert first == apply_action(state, action)                 # same seed and counter, same result
    assert first.airstrike_used_of(H) and first.strike_counter == 1
    squares = airstrike_squares(state, P(4, 4))
    killed_enemies = sum(1 for uid in ("A1", "A2") if first.unit(uid) is None)
    assert first.points_of(H) == 2 * killed_enemies             # friend deaths score nothing
    for uid in ("H2", "A1", "A2"):
        victim = state.unit(uid)
        assert (first.unit(uid) is None) == (victim.pos in squares)


def test_expected_airstrike_deals_no_damage_and_rolls_no_dice():
    state = make_state([U("H1", BOMBER, 3, 3), U("A1", SCOUT, 3, 4), U("A2", MINER, 7, 7)], seed=3)
    new = apply_action_expected(state, Action.airstrike("H1", P(3, 4)))
    assert new.unit("A1").hp == 8 and new.airstrike_used_of(H)
    assert new.ply == 1 and new.side_to_move == A and new.strike_counter == 0
    assert new.points_of(H) == 0
    move = Action.move("H1", P(3, 2))
    assert apply_action_expected(state, move) == apply_action(state, move)


# ---------------------------------------------------------------------------
# Q21: capture, scoring, outcomes
# ---------------------------------------------------------------------------

def capture_setup():
    """Human Scout next to the AI base (3,6), a free human Tank, one far AI Miner."""
    return make_state([U("H1", SCOUT, 3, 5), U("H2", TANK, 0, 0), U("A1", MINER, 7, 7)])


def test_capture_progress_counts_only_own_actions_and_scores_once():
    s = apply_action(capture_setup(), Action.move("H1", P(3, 6)))
    assert s.capture_progress_of(H) == 1                        # the move onto the base is the first
    s = apply_action(s, first_action(s, "A1", ActionKind.MOVE))
    assert s.capture_progress_of(H) == 1                        # opponent acted: unchanged
    s = apply_action(s, first_action(s, "H2", ActionKind.MOVE))
    assert s.capture_progress_of(H) == 2
    s = apply_action(s, first_action(s, "A1", ActionKind.MOVE))
    s = apply_action(s, first_action(s, "H2", ActionKind.MOVE))
    assert s.points_of(H) == 8 and s.base_captured_of(H) and s.capture_progress_of(H) == 0
    assert not s.is_terminal()
    # after the capture, standing on the base scores nothing more
    for _ in range(3):
        s = apply_action(s, first_action(s, "A1", ActionKind.MOVE))
        s = apply_action(s, first_action(s, "H2", ActionKind.MOVE))
    assert s.points_of(H) == 8 and s.capture_progress_of(H) == 0


def test_progress_resets_when_holder_leaves_and_pass_counts():
    s = apply_action(capture_setup(), Action.move("H1", P(3, 6)))
    s = apply_action(s, first_action(s, "A1", ActionKind.MOVE))
    s = apply_action(s, Action.move("H1", P(3, 5)))              # leaves the base
    assert s.capture_progress_of(H) == 0
    only_scout = make_state([U("H1", SCOUT, 3, 6), U("A1", MINER, 7, 7)], capture_progress=(1, 0))
    assert apply_action(only_scout, Action.move("H1", P(3, 5))).capture_progress_of(H) == 0
    # a forced PASS is a normal action: it adds 1 to the ply
    forced = make_state([U("A1", MINER, 7, 7)], side_to_move=H)
    assert apply_action(forced, Action.pass_turn()).ply == 1


def test_own_unit_on_own_base_is_not_a_holder():
    state = make_state([U("H1", SCOUT, 4, 1), U("H2", MINER, 0, 0), U("A1", MINER, 7, 7)])
    s = apply_action(state, Action.move("H2", P(0, 1)))
    assert s.capture_progress == (0, 0)


def test_kill_points_and_ten_point_win_by_capture():
    state = make_state([U("H1", SCOUT, 3, 6), U("H2", SCOUT, 3, 3), U("A1", MINER, 3, 4, hp=3),
                        U("A2", MINER, 7, 7)], points=(0, 0), capture_progress=(2, 0))
    s = apply_action(state, Action.attack("H2", P(3, 4)))        # kill: +2 points, progress 3: +8
    assert s.points_of(H) == 10 and s.is_terminal()
    assert s.result == GameResult(H, Reason.POINTS)
    assert s.side_to_move == H                                   # no switch after the end


def test_elimination_win():
    state = make_state([U("H1", SCOUT, 3, 3), U("A1", MINER, 3, 4, hp=1)])
    s = apply_action(state, Action.attack("H1", P(3, 4)))
    assert s.result == GameResult(H, Reason.ELIMINATION) and legal_actions(s) == []


def test_ply_limit_higher_score_wins_equal_is_draw():
    old = rules.PLY_LIMIT
    rules.PLY_LIMIT = 10
    try:
        ahead = make_state([U("H1", SCOUT, 0, 0), U("A1", MINER, 7, 7)], points=(2, 0), ply=9)
        s = apply_action(ahead, Action.move("H1", P(0, 1)))
        assert s.result == GameResult(H, Reason.PLY_LIMIT)
        level = make_state([U("H1", SCOUT, 0, 0), U("A1", MINER, 7, 7)], ply=9)
        s = apply_action(level, Action.move("H1", P(0, 1)))
        assert s.result == GameResult(None, Reason.PLY_LIMIT)
        behind = make_state([U("H1", SCOUT, 0, 0), U("A1", MINER, 7, 7)], points=(0, 2), ply=9)
        assert apply_action(behind, Action.move("H1", P(0, 1))).result.winner == A
    finally:
        rules.PLY_LIMIT = old


def test_check_outcome_none_while_match_goes_on():
    assert check_outcome(make_state([U("H1", SCOUT, 0, 0), U("A1", SCOUT, 7, 7)])) is None


# ---------------------------------------------------------------------------
# Property test: random playouts
# ---------------------------------------------------------------------------

def test_random_playouts_never_change_input_and_keep_invariants():
    rng = random.Random(2026)
    types = list(UnitType)
    for game in range(30):
        human = tuple(rng.sample(types, 3))
        ai = tuple(rng.sample(types, 3))
        state = state_mod.initial_state(human, ai, seed=game, first_side=rng.choice([H, A]))
        for _ in range(120):
            if state.is_terminal():
                break
            actions = legal_actions(state)
            assert actions, "a running match must always have an action"
            action = rng.choice(actions)
            before = repr(state)
            new = apply_action(state, action)
            assert repr(state) == before                          # input untouched
            new.validate_invariants()
            assert new.ply == state.ply + 1
            state = new
