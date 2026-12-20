"""A pass along a fillet seam with the arm's tip: plan and judge (numpy only).

No welding happens; the tip of the tool (the gripper's end, or a rod in it) follows the seam
`standoff` out of the corner at a steady speed, with the tool coming in between the two faces.

Plan (ideas from the user's weld planners, pac2026 weld/sim.py and irc2026 weldbot/weld_planner.py:
phases, approach along the tool, a settle pause before the pass, a search over torch angles when
the standard one cannot be reached, "unreachable -> do not move"):

  seam (base_link frame)  ->  travel direction (as given, or the reverse if only that is reachable)
    -> tool pitch: the bisector's own if the whole pass can be reached with it, else the nearest
       reachable one in 5 deg steps (reported as the work-angle error)
    -> tip targets: approach line, settle, the pass at `speed`, retract line
    -> joint angles for every sample, each solved from the one before

The arm has five joints: the tool axis always lies in the vertical plane through joint1's axis
and the tip, so only its pitch can be chosen. Off the robot's centre line the tool is therefore
turned about the vertical relative to the seam's cross-section; `angles()` reports how far.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .follow import plan as ik_path
from .follow import seed
from .kinematics import Arm
from .seam import Seam

MOVE, SETTLE, PASS, RETRACT = 0, 1, 2, 3


@dataclass
class WeldParams:
    speed: float = 0.010          # tip speed along the seam [m/s]
    rate: float = 20.0            # joint commands per second
    standoff: float = 0.003       # tip to the seam, out of the corner [m]
    approach: float = 0.035       # straight approach and retract [m]
    approach_speed: float = 0.020
    settle: float = 0.4           # pause at the start of the pass [s]
    end_margin: float = 0.005     # the pass starts and ends this far inside the seam's ends [m]
    pitch_step_deg: float = 5.0
    pitch_search_deg: float = 30.0
    max_joint_step: float = 0.15  # between two samples [rad]; more means the solution jumped
    max_speed: float = 0.6        # rad/s of any joint between two targets: faster steps are split (_retime)
    coarse: int = 10              # the first try of each pitch uses every coarse-th point of the pass
    full_tries: int = 6           # candidates solved on the whole pass, best of the coarse try first
    soft_pitch_deg: float = 0.0   # > 0: the pitch is free within this of the candidate's (Arm.ik_soft), 12/20
    direction: str = "any"        # "a_to_b": only from seam.a to seam.b (12/20 user: always left to right)


@dataclass
class WeldPlan:
    ok: bool
    reason: str
    Q: np.ndarray                 # (N, 5) joint angles
    tip: np.ndarray               # (N, 3) tip targets, base_link
    phase: np.ndarray             # (N,) MOVE / SETTLE / PASS / RETRACT
    pitch: float                  # tool pitch used [rad]
    pitch_wanted: float           # the bisector's [rad]
    reversed: bool                # the pass runs from seam.b to seam.a
    reach: float                  # share of the pass that could be solved with the best try

    @property
    def duration(self) -> float:
        return float(len(self.Q))


def _line(a, b, step: float) -> np.ndarray:
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    return a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)


def tool_axis(arm: Arm, q) -> np.ndarray:
    """Unit vector along the tool, toward its tip, in base_link."""
    return arm.fk(q)[1][:, 2]


def angles(seam: Seam, axis: np.ndarray) -> tuple[float, float]:
    """Work-angle error and travel angle [deg] of a tool axis at a fillet seam.
    work: angle between the tool (seen along the seam) and the bisector, 0 = between the faces.
    travel: lean of the tool along the seam, 0 = square to it."""
    back = -np.asarray(axis, float)                     # from the tip back along the tool
    along = float(back @ seam.direction)
    cross = back - along * seam.direction
    c = float(np.clip(cross @ seam.bisector / max(np.linalg.norm(cross), 1e-12), -1.0, 1.0))
    return math.degrees(math.acos(c)), math.degrees(math.asin(max(-1.0, min(1.0, along))))


def plan_weld(arm: Arm, seam: Seam, params: WeldParams | None = None, q_start=None) -> WeldPlan:
    """Joint trajectory for one pass. `seam` is in base_link. When the plan is not ok, nothing in
    it should be sent to the arm; `reason` says what was out of reach."""
    pr = params or WeldParams()
    wanted = math.asin(float(np.clip(seam.bisector[2], -1.0, 1.0)))   # tool this far below horizontal
    steps = int(round(pr.pitch_search_deg / pr.pitch_step_deg))
    pitches = [wanted + math.radians(pr.pitch_step_deg) * k for k in sorted(range(-steps, steps + 1), key=abs)]
    # Coarse to fine (site-plan.md S6: the full search took minutes for a seam off the middle): every
    # direction x pitch is tried on every `coarse`-th point of the pass first; the full pass is solved
    # only for the candidates in the order of that try, until one is good.
    best, cands, lines = None, [], {}
    for rev in ((False,) if pr.direction == "a_to_b" else (False, True)):
        a, b = (seam.b, seam.a) if rev else (seam.a, seam.b)
        d = (b - a) / np.linalg.norm(b - a)
        a, b = a + pr.end_margin * d, b - pr.end_margin * d
        off = pr.standoff * seam.bisector
        lines[rev] = _line(a + off, b + off, pr.speed / pr.rate)
        sub = lines[rev][::pr.coarse] if len(lines[rev]) > 2 * pr.coarse else lines[rev]
        for pitch in pitches:
            if not 0.0 < pitch < math.pi / 2:
                continue
            Qc, okc = ik_path(arm, sub, pitch, seed(arm, sub[0], pitch), pr.soft_pitch_deg)
            cands.append((-float(okc.mean()), abs(pitch - wanted), rev, pitch))
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    approach_failed = 0
    for neg_share, _, rev, pitch in cands[:pr.full_tries]:
        weld = lines[rev]
        Q, ok = ik_path(arm, weld, pitch, seed(arm, weld[0], pitch), pr.soft_pitch_deg)
        jump = np.abs(np.diff(Q, axis=0)).max() if len(Q) > 1 else 0.0
        good = bool(ok.all() and jump < pr.max_joint_step)
        share = float(ok.mean())
        if good:
            # approach and retract: straight back along the tool at the first / last point of the pass. A
            # candidate whose approach or retract is out of reach gives way to the next (s7_full1: the
            # first good pass had no approach and the plan failed with other pitches untried)
            out0, out1 = -tool_axis(arm, Q[0]), -tool_axis(arm, Q[-1])
            app = _line(weld[0] + pr.approach * out0, weld[0], pr.approach_speed / pr.rate)
            ret = _line(weld[-1], weld[-1] + pr.approach * out1, pr.approach_speed / pr.rate)
            Qa, oka = ik_path(arm, app[::-1], pitch, Q[0], pr.soft_pitch_deg)
            Qa, oka = Qa[::-1], oka[::-1]
            Qr, okr = ik_path(arm, ret, pitch, Q[-1], pr.soft_pitch_deg)
            if not (oka.all() and okr.all()):
                approach_failed += 1
                good = False
        if best is None or (good, share, -abs(pitch - wanted)) > (best[0], best[1], -abs(best[2] - wanted)):
            best = (good, share, pitch, rev, weld, Q, (Qa, app, Qr, ret) if good else None)
        if good:
            break
    if best is None:                                     # no pitch in (0, 90 deg) to try at all
        return WeldPlan(False, f"no tool pitch to try near the wanted {math.degrees(wanted):.0f} deg", np.zeros((0, 5)),
                        np.zeros((0, 3)), np.zeros(0, int), wanted, wanted, False, 0.0)
    good, share, pitch, rev, weld, Qw, ar = best
    empty = WeldPlan(False, "", np.zeros((0, 5)), np.zeros((0, 3)), np.zeros(0, int), pitch, wanted, rev, share)
    if not good:
        empty.reason = (f"the pass is out of reach: {share * 100:.0f} % of it can be solved at the best tool pitch "
                        f"({math.degrees(pitch):.0f} deg, wanted {math.degrees(wanted):.0f}) in either direction"
                        + (f"; {approach_failed} passes that could be solved had no approach or retract" if approach_failed else ""))
        return empty
    Qa, app, Qr, ret = ar
    n_settle = int(round(pr.settle * pr.rate))
    tip = np.concatenate([app, np.repeat(weld[:1], n_settle, axis=0), weld, ret])
    Q = np.concatenate([Qa, np.repeat(Qw[:1], n_settle, axis=0), Qw, Qr])
    phase = np.concatenate([np.full(len(app), MOVE), np.full(n_settle, SETTLE), np.full(len(weld), PASS),
                            np.full(len(ret), RETRACT)])
    if q_start is not None:                              # joint move from where the arm is to the approach
        q_start = np.asarray(q_start, float)
        # 0.6 rad/s at most at the PEAK: the quintic below peaks at 1.875 x its mean speed (s6_deck4: sized on the
        # mean it asked for 1.13 rad/s and arm_node refused the whole pass)
        n = max(2, int(math.ceil(np.abs(Q[0] - q_start).max() * 1.875 / 0.6 * pr.rate)))
        s = np.linspace(0.0, 1.0, n)
        s = 10 * s**3 - 15 * s**4 + 6 * s**5             # starts and ends at rest
        Qm = q_start + s[:, None] * (Q[0] - q_start)
        Q = np.concatenate([Qm, Q])
        tip = np.concatenate([np.array([arm.fk(q)[0] for q in Qm]), tip])
        phase = np.concatenate([np.full(n, MOVE), phase])
    # No step faster than max_speed (s7_sens2: a far, off-centre seam planned at 35 deg had a 1.12 rad/s step
    # where the solution swung on the approach, and arm_node refused the whole pass): such steps are split
    # into straight joint-space sub-steps. The path is the same, only slower there.
    Q, tip, phase = _retime(Q, tip, phase, pr.max_speed / pr.rate)
    return WeldPlan(True, "", Q, tip, phase, pitch, wanted, rev, 1.0)


def _retime(Q, tip, phase, dq_max: float):
    rows_q, rows_t, rows_p = [Q[0]], [tip[0]], [phase[0]]
    for i in range(1, len(Q)):
        n = int(math.ceil(np.abs(Q[i] - Q[i - 1]).max() / dq_max))
        for k in range(1, max(1, n) + 1):
            f = k / max(1, n)
            rows_q.append(Q[i - 1] + f * (Q[i] - Q[i - 1]))
            rows_t.append(tip[i - 1] + f * (tip[i] - tip[i - 1]))
            rows_p.append(phase[i])
    return np.array(rows_q), np.array(rows_t), np.array(rows_p)


def score(seam_true: Seam, tip_xyz: np.ndarray, axis: np.ndarray, t: np.ndarray, standoff: float) -> dict:
    """How a pass went, from where the tip really was (rows of the PASS phase only):
    side error across the seam, distance out of the corner against the standoff, how much of
    the seam was covered (tip within 2 mm of the line it should be on), speed, tool angles."""
    v, bis = seam_true.direction, seam_true.bisector
    side = np.cross(v, bis)
    rel = np.asarray(tip_xyz, float) - seam_true.a
    along, cross, off = rel @ v, rel @ side, rel @ bis - standoff
    L = seam_true.length
    near = np.hypot(cross, off) < 0.002
    bins = np.zeros(max(1, int(round(L / 0.0005))), bool)          # the seam in 0.5 mm pieces
    for i in np.flatnonzero(near[:-1] & near[1:]):                  # covered between two good samples
        lo, hi = sorted((along[i], along[i + 1]))
        bins[max(0, int(lo / 0.0005)):min(len(bins), int(hi / 0.0005) + 1)] = True
    speed = np.abs(np.diff(along)) / np.maximum(np.diff(t), 1e-9)
    wa = np.array([angles(seam_true, a) for a in axis])
    return {
        "side_rms_mm": float(np.sqrt(np.mean(cross**2)) * 1000), "side_max_mm": float(np.abs(cross).max() * 1000),
        "side_mean_mm": float(cross.mean() * 1000),
        "off_mean_mm": float(off.mean() * 1000), "off_rms_mm": float(np.sqrt(np.mean(off**2)) * 1000),
        "off_min_mm": float((off + standoff).min() * 1000),
        "cover_pct": float(bins.mean() * 100), "along_mm": (float(along.min() * 1000), float(along.max() * 1000)),
        "speed_mean_mm_s": float(speed.mean() * 1000) if len(speed) else 0.0,
        "speed_sd_mm_s": float(speed.std() * 1000) if len(speed) else 0.0,
        "work_err_deg": float(wa[:, 0].mean()), "work_err_max_deg": float(wa[:, 0].max()),
        "travel_max_deg": float(np.abs(wa[:, 1]).max()),
    }


def view_pose(cam: Arm, target, min_dist: float = 0.31, max_miss: float = 0.02, down_deg=(10.0, 80.0),
              step: float = 0.1, clear=(0.02, 0.17)):
    """Arm angles [joint1..joint4] from which the camera (an Arm whose tip is the camera's optical
    frame, z forward) looks at `target` (base_link): the optical axis passes within `max_miss` of
    it, between `down_deg` below the horizontal, and of those the pose FARTHEST from the target
    wins. The depth camera sees nothing nearer than 0.3 m and sits on the arm, so the seam can
    only be measured with the arm drawn back and up. `clear` = (x, z) in base_link the camera
    must stay ahead of and above: lower and further back it looks at the robot's own body and
    arm (seen in the simulator, 11/30; a rule of thumb, not a visibility test). A seam 0.33 m
    ahead and 0.05 m below base_link's origin is seen from 0.36 m; at base_link's height from
    0.33 m; 0.30 m ahead from under 0.30 m. Returns (q, miss [m], distance [m]), or None when no
    pose is at least `min_dist` away."""
    target = np.asarray(target, float)
    lo, hi = cam.lower[:4], cam.upper[:4]
    best = None
    q1_0 = math.atan2(target[1], target[0] - cam.steps[0][1][0])
    for q2 in np.arange(lo[1], hi[1] + 1e-9, step):
        for q3 in np.arange(lo[2], hi[2] + 1e-9, step):
            for q4 in np.arange(lo[3], hi[3] + 1e-9, step):
                q = np.array([q1_0, q2, q3, q4])
                p, R = cam.fk(q)
                z = R[:, 2]
                rel = target - p
                d = float(rel @ z)
                down = math.degrees(math.asin(max(-1.0, min(1.0, -z[2]))))
                miss = float(np.linalg.norm(rel - d * z))
                if d < min_dist or miss > max_miss or not down_deg[0] <= down <= down_deg[1]:
                    continue
                if p[0] < clear[0] or p[2] < clear[1]:
                    continue
                if best is None or d > best[2]:
                    best = (q, miss, d)
    return best
