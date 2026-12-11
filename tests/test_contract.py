"""The Rules API in the Task Assignment Sheet, checked by name: every call a teammate makes exists on `rules`."""
from tactical_game import pathfinding, rules, state
from tactical_game.domain import Position, Side, UnitType


def test_rules_exposes_the_whole_contract():
    for name in ("initial_state", "ai_lineup", "make_state", "legal_actions", "is_legal", "apply_action",
                 "apply_action_expected", "attack_targets", "threatened_units", "reachable_cells", "shortest_distance",
                 "burrow_destinations", "airstrike_centres", "airstrike_squares", "airstrike_area",
                 "airstrike_expected_damage", "can_airstrike", "check_outcome", "facing_after_move"):
        assert callable(getattr(rules, name)), name


def test_the_reexports_are_the_real_functions():
    assert rules.initial_state is state.initial_state
    assert rules.ai_lineup is state.ai_lineup
    assert rules.shortest_distance is pathfinding.shortest_distance


def test_ai_lineup_default_and_seeded():
    assert rules.ai_lineup(None) == (UnitType.TANK, UnitType.SNIPER, UnitType.SCOUT)
    a, b = rules.ai_lineup(7), rules.ai_lineup(7)
    assert a == b and len(set(a)) == 3


def test_initial_state_places_each_side_and_shortest_distance_sees_the_walls():
    s = rules.initial_state((UnitType.TANK, UnitType.SNIPER, UnitType.BOMBER), rules.ai_lineup(None), 0)
    assert s.side_to_move == Side.HUMAN and len(s.units) == 6
    board = s.terrain
    assert rules.shortest_distance(board, Position(4, 1), Position(4, 1)) == 0
    assert rules.shortest_distance(board, Position(4, 1), Position(3, 6)) is not None


def test_airstrike_area_is_public_and_clipped_to_the_board():
    assert len(rules.airstrike_area(Position(4, 4))) == 9
    assert len(rules.airstrike_area(Position(0, 0))) == 4
    assert rules._airstrike_area is rules.airstrike_area
