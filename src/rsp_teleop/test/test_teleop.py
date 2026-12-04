from rsp_teleop.core import JoyMap, StopLatch, hold_command, joy_command, key_command

M = JoyMap()


def joy(lx=0.0, ly=0.0, rx=0.0, l1=False, r1=False, select=False, start=False):
    axes = [lx, ly, rx, 0.0, 0.0, 0.0, 0.0, 0.0]
    b = [0] * 15
    b[6], b[7], b[10], b[11] = int(l1), int(r1), int(select), int(start)
    return axes, b


def test_nothing_without_the_dead_man():
    held, cmd = joy_command(*joy(ly=1.0, rx=1.0), M)
    assert not held and cmd == (0.0, 0.0, 0.0)


def test_full_stick_is_the_policy_limit_with_r1_and_half_without():
    _, fast = joy_command(*joy(ly=1.0, lx=-1.0, rx=1.0, l1=True, r1=True), M)
    assert fast == (0.18, -0.08, 0.5)
    _, slow = joy_command(*joy(ly=-1.0, l1=True), M)
    assert slow == (-0.05, 0.0, 0.0)        # backward limit 0.10, slow 0.5


def test_dead_zone_starts_from_zero():
    _, cmd = joy_command(*joy(ly=0.08, l1=True, r1=True), M)
    assert cmd == (0.0, 0.0, 0.0)
    _, cmd = joy_command(*joy(ly=0.11, l1=True, r1=True), M)
    assert 0 < cmd[0] < 0.003


def test_stop_latch_counts_presses():
    latch = StopLatch(10, 11)
    assert latch.update(joy(select=True)[1]) is True
    assert latch.update(joy(select=True)[1]) is None       # still held
    assert latch.update(joy()[1]) is None
    assert latch.update(joy(start=True)[1]) is False
    assert not latch.stopped


def test_keys_step_and_clip():
    lim = (-0.10, 0.18, 0.08, 0.5)
    c = (0.0, 0.0, 0.0)
    for _ in range(10):
        c = key_command(c, "w", lim)
    assert c == (0.18, 0.0, 0.0)
    c = key_command(c, "a", lim)                      # WASD: a turns left
    assert c == (0.18, 0.0, 0.1)
    c = key_command(c, "Q", lim)                      # q steps left; caps lock does not matter
    assert c == (0.18, 0.02, 0.1)
    assert key_command(c, " ", lim) == (0.0, 0.0, 0.0)
    assert key_command(c, "z", lim) == c


def test_hold_moves_only_while_the_key_repeats():
    lim = (-0.10, 0.18, 0.08, 0.5)
    assert hold_command({"w": 10.0}, 10.3, 1.0, lim) == (0.18, 0.0, 0.0)     # held (repeat within 0.6 s)
    assert hold_command({"w": 10.0}, 10.7, 1.0, lim) == (0.0, 0.0, 0.0)      # let go
    assert hold_command({"s": 10.0}, 10.1, 1.0, lim) == (-0.10, 0.0, 0.0)    # backward: the policy's -0.10
    assert hold_command({"w": 10.0, "d": 10.0}, 10.1, 0.4, lim) == (0.072, 0.0, -0.2)   # forward + turn right, 40 %
    assert hold_command({"q": 10.0, "e": 10.0}, 10.1, 1.0, lim) == (0.0, 0.0, 0.0)      # opposite keys cancel
    assert hold_command({"x": 10.0}, 10.1, 1.0, lim) == (0.0, 0.0, 0.0)
