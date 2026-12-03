from rsp_nav.cmd_gate import gate

LIMITS, DEAD = [-0.10, 0.18, 0.08, 0.5], [0.02, 0.05]


def test_inside_range_is_unchanged():
    assert gate((0.15, 0.0, 0.2), LIMITS, DEAD) == (0.15, 0.0, 0.2)


def test_clamped_to_trained_range():
    assert gate((0.5, -0.3, -2.0), LIMITS, DEAD) == (0.18, -0.08, -0.5)
    assert gate((-0.5, 0.0, 0.0), LIMITS, DEAD)[0] == -0.10


def test_small_command_is_zero():
    assert gate((0.01, 0.01, 0.04), LIMITS, DEAD) == (0.0, 0.0, 0.0)


def test_small_speed_with_a_turn_is_kept():
    assert gate((0.01, 0.0, 0.3), LIMITS, DEAD) == (0.01, 0.0, 0.3)


def test_teleop_wins_while_fresh_then_nav_returns():
    from rsp_nav.cmd_gate import pick
    assert pick(10.0, 9.9, 9.95, 0.3, 0.5, False) == "teleop"
    assert pick(10.0, 9.5, 9.95, 0.3, 0.5, False) == "nav"
    assert pick(10.0, 9.5, 9.0, 0.3, 0.5, False) == "none"
    assert pick(10.0, None, None, 0.3, 0.5, False) == "none"
    assert pick(10.0, 9.9, 9.95, 0.3, 0.5, True) == "stop"
