import numpy as np

from rsp_arm.motion import joint_move, max_speed_of, resample


def test_joint_move_ends_on_the_goal_within_the_speed():
    q0, q1 = np.zeros(5), np.array([0.5, -1.0, 0.3, 0.0, 0.2])
    Q = joint_move(q0, q1, 0.5, 20.0)
    assert np.allclose(Q[-1], q1)
    assert max_speed_of(np.vstack([q0, Q]), 20.0) <= 0.5 * 1.02
    assert len(Q) >= 1.0 / 0.5 * 20                # 1 rad at 0.5 rad/s takes at least 2 s


def test_joint_move_to_where_it_is_is_one_row():
    Q = joint_move(np.ones(5), np.ones(5), 0.5, 20.0)
    assert Q.shape == (1, 5) and np.allclose(Q[0], 1.0)


def test_resample_keeps_the_end():
    Q = resample([0.0, 0.33, 1.01], np.array([[0.0], [1.0], [2.0]]), 10.0)
    assert np.isclose(Q[0, 0], 0.0) and np.isclose(Q[-1, 0], 2.0)
    assert len(Q) == 12
