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


def test_lead_index_holds_the_last_row():
    from rsp_arm.motion import lead_index
    assert [lead_index(i, 4, 6) for i in range(6)] == [4, 5, 5, 5, 5, 5]
    assert [lead_index(i, 0, 3) for i in range(3)] == [0, 1, 2]


def test_lattice_puts_the_tip_nearer_than_rounding_each_joint():
    import math
    from pathlib import Path

    from rsp_arm.kinematics import Arm
    from rsp_arm.motion import lattice_pulses
    urdf = Path(__file__).resolve().parents[2] / "rsp_description" / "urdf" / "rospider.urdf"
    arm = Arm(urdf, tool=(0.014, 0.0, 0.127))
    pulse = math.radians(240) / 1000
    rng = np.random.default_rng(0)
    Q = np.array([[rng.uniform(-0.3, 0.3), rng.uniform(-0.9, -0.4), rng.uniform(-1.6, -1.2), rng.uniform(-0.4, -0.2), 0.0]
                  for _ in range(40)])
    L = lattice_pulses(arm, Q, pulse)
    assert np.allclose(L, np.round(L))                                  # whole pulses
    assert np.abs(L - Q / pulse).max() <= 1.0 + 1e-9                    # each joint within one pulse
    err = lambda P: np.mean([np.linalg.norm(arm.pose(p * pulse)[:3] - arm.pose(q)[:3]) for p, q in zip(P, Q)])  # noqa: E731
    assert err(L) < 0.8 * err(np.round(Q / pulse))          # 0.47 vs 0.72 mm on these 40 poses (12/03)
