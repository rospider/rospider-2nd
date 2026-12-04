#!/usr/bin/env python3
"""Does sending the arm's targets ahead of time make a pass smoother? (board-plan.md 10)

The bus takes whole pulses (servo_controller_msgs ServoPosition.position is uint16) and a move
time; the servo moves from where it is to the target over that time. Two ways to send a planned
pass (20 Hz targets):

  now   every tick the pulse of the target for NOW, move time one tick (0.05 s): what
        rsp_arm did until 12/03. At 10 mm/s a joint changes one pulse every 0.11-0.14 s, so the
        servo moves one pulse in 0.05 s and waits: stop-go at 7-9 Hz.
  lead  every tick the pulse of the target `lead` seconds AHEAD, move time `lead`: the servo is
        always on its way to the next pulse.

Servo model (not measured on the arm servos): on each command it moves linearly in time from
where it is to the target over the move time; what it can hold is `res` pulses apart (1 = the
command resolution; 0.1 = a finer internal control, the favourable case); commands arrive
`delay` late; optional dead band: a command less than `db` pulses away is ignored.

Pass: the simulator's work piece (as tools/gap_feasibility.py), laser tool, 10 mm/s, 150 mm.
Metrics over the pass, of the tool tip from forward kinematics at 1 kHz:
  speed sd    standard deviation of the tip speed along the seam [mm/s] (smoothness)
  stopped     share of the time the tip moves slower than 3 mm/s (the visible stop-go)
  side rms    across the seam, from the planned line [mm]
  lag         mean distance behind the plan along the seam [mm]

  ./rospider shell "cd /home/dev/rospider && PYTHONPATH=src/rsp_arm python3 tools/arm_interp_sim.py"
"""
import math
from pathlib import Path

import numpy as np

from rsp_arm.gap import pose, seam_gap
from rsp_arm.kinematics import Arm
from rsp_arm.motion import lattice_pulses, lead_index
from rsp_arm.seam import Seam
from rsp_arm.weld import PASS, WeldParams, plan_weld

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "src" / "rsp_description" / "urdf" / "rospider.urdf"
SERVOS = ROOT / "src" / "rsp_description" / "config" / "servos_arm.yaml"
PULSE = math.radians(240.0) / 1000
RATE, DT = 20.0, 0.001


def simulate(Q, lead: float, res: float, delay: float, db: float, rng, pulses=None):
    """Joint angles at 1 kHz for the planned rows Q (one per 1/RATE s), sent `now` (lead 0) or ahead.
    pulses: the whole pulses to send per row (default: each joint rounded on its own)."""
    n_tick = len(Q)
    k = int(round(lead * RATE))
    move = lead if lead > 0 else 1.0 / RATE
    P = Q / PULSE if pulses is None else pulses          # planned pulses
    steps = int((n_tick / RATE + lead + 0.5) / DT)
    x = np.round(P[0] / res) * res                       # servo starts where the plan starts
    x0, tgt, t0 = x.copy(), x.copy(), np.zeros(5)
    T = np.full(5, move)
    out = np.zeros((steps, 5))
    arrivals = [(i / RATE + delay + rng.uniform(0, 0.005), np.round(P[lead_index(i, k, n_tick)])) for i in range(n_tick)]
    a = 0
    for s in range(steps):
        t = s * DT
        while a < len(arrivals) and arrivals[a][0] <= t:
            cmd = arrivals[a][1]
            take = np.abs(cmd - x) >= db if db > 0 else np.ones(5, bool)
            x0 = np.where(take, x, x0)
            tgt = np.where(take, cmd, tgt)
            t0 = np.where(take, t, t0)
            a += 1
        frac = np.clip((t - t0) / T, 0.0, 1.0)
        x = np.round((x0 + (tgt - x0) * frac) / res) * res
        out[s] = x * PULSE
    return out


def metrics(tool, seam, Qs, Q_plan):
    tips = np.array([pose(tool, q)[:3, 3] for q in Qs])
    g = [seam_gap(seam, p) for p in tips]
    along = np.array([x.along for x in g])
    side = np.array([x.side for x in g])
    plan_along = np.array([seam_gap(seam, pose(tool, q)[:3, 3]).along for q in Q_plan])
    t_plan = np.arange(len(Q_plan)) / RATE
    t = np.arange(len(Qs)) * DT
    inside = (t >= t_plan[0] + 0.5) & (t <= t_plan[-1] - 0.5)     # leave out the ends
    w = int(0.02 / DT)                                              # speed over 20 ms windows
    v = np.abs(along[w:] - along[:-w]) / (w * DT) * 1e3
    vin = v[inside[w:]]
    lag = np.interp(t[inside], t_plan, plan_along) - along[inside]
    return {"speed_sd": float(vin.std()), "stopped": float((vin < 3.0).mean()),
            "side_rms": float(np.sqrt(np.mean(side[inside] ** 2)) * 1e3), "lag": float(lag.mean() * 1e3)}


def main():
    s2 = math.sqrt(0.5)
    a, b = np.array([0.36, -0.075, -0.05]), np.array([0.36, 0.075, -0.05])
    seam = Seam(a, b, (b - a) / np.linalg.norm(b - a), (np.array([0, 0, 1.0]), np.array([-1.0, 0, 0])),
                np.array([-s2, 0, s2]), 90.0, 0.0, 100)
    tool = Arm(URDF, tool=(0.014, 0.0, 0.1571 - 0.08 + 0.05)).clamp_to_servos(SERVOS)
    plan = plan_weld(tool, seam, WeldParams(standoff=0.0, rate=RATE))
    Q = plan.Q[plan.phase == PASS]
    print(f"pass: {len(Q)} targets, {len(Q) / RATE:.1f} s; plan ok={plan.ok}")
    print(f"{'servo model':34s} {'send':22s} {'speed sd':>9s} {'stopped':>8s} {'side rms':>9s} {'lag':>6s}")
    L = lattice_pulses(tool, Q, PULSE)
    for res, db, label in ((1.0, 0, "1-pulse steps"), (0.1, 0, "finer inside"), (1.0, 2, "1-pulse steps, dead band 2")):
        for lead, lat in ((0.0, False), (0.2, False), (0.0, True), (0.2, True)):
            r = [metrics(tool, seam, simulate(Q, lead, res, 0.03, db, np.random.default_rng(s), L if lat else None), Q)
                 for s in range(3)]
            m = {k: np.mean([x[k] for x in r]) for k in r[0]}
            name = ("now (0.05 s)" if lead == 0 else f"lead {lead:.1f} s") + (" +lattice" if lat else "")
            print(f"{label:34s} {name:22s} {m['speed_sd']:8.1f}  {100 * m['stopped']:6.0f} %  {m['side_rms']:8.2f}  {m['lag']:5.1f}")


if __name__ == "__main__":
    main()
