#!/usr/bin/env python3
"""choi's AprilTag leg alignment (rospider-rl rl/deploy/weld_run.py --align auto), run our way (12/20).

Their code is not changed: this imports their weld_run from a copy of their deploy folder, patches three things and
calls their main() with the same arguments.

1. Faster (user: "마커 기반으로 맞출 때 저쪽보다 약간 빠르게"): every leg move's time is divided by ALIGN_SPEED
   (default 1.3). Their moves: body shift max(0.8 s, d / 30 mm/s, dpsi / 6 deg/s), tripod re-step 0.9 s a group;
   at 1.3: 0.62 s min, 39 mm/s, 7.8 deg/s, 0.69 s. Step sizes (20 mm, 4 deg, foot lift 30 mm), tolerances and the
   stall check after every move (40 pulses) stay theirs.
2. Our stance (user: "너무 높게 움직이고 있어", "용접 기본자세를 기반으로 움직이게", "안 넘어지게"): their stand is
   their walking policy's default pose (femur -0.44 rad, legs nearly straight, tall). ALIGN_POSE (a policy.json with
   default_joint_pos; weld_tag_walk.sh gives our policy_r1i, the dashboard's 기본자세 we weld in, femur +0.76,
   tibia -0.65, low) replaces it in stand.STAND_POSE and legik.STAND_POSE, and legik's foot home (NOMINAL) and body
   height (STAND_HB) are recomputed from it; --base-height is set to that body height; the turn per step goes
   4 -> 2.5 deg (ALIGN_STEP_DEG; our feet are wider apart). Empty: their stance.
3. No sitting at the end (user: "앉아서 토크 풀지마", "앉으면서 틀어져"): after their run the legs and the arm keep
   their torque where they are, so our stack (whose driver never moves a servo by itself) takes over standing. Only
   if a leg did not follow (their stall check) or got too hot do their sit and torque release run as before.

    python3 align_fast.py <their deploy folder> [weld_run.py arguments...]
"""
import os
import sys

if len(sys.argv) < 2 or not os.path.isfile(os.path.join(sys.argv[1], "weld_run.py")):
    sys.exit("usage: align_fast.py <folder with weld_run.py> [weld_run.py arguments...]")
D = os.path.abspath(sys.argv.pop(1))
SPEED = float(os.environ.get("ALIGN_SPEED", "1.3"))
POSE = os.path.abspath(os.environ["ALIGN_POSE"]) if os.environ.get("ALIGN_POSE") else ""
SIT = os.environ.get("ALIGN_SIT", "0") == "1"
if not 0.5 <= SPEED <= 2.0:
    sys.exit(f"ALIGN_SPEED {SPEED} outside 0.5..2.0")
sys.path.insert(0, D)
os.chdir(D)
sys.argv[0] = os.path.join(D, "weld_run.py")

import numpy as np  # noqa: E402

import weld_run as R  # noqa: E402

S, L = R.S, R.L

# 1. faster leg moves
_go = R.LegMover._go


def _go_fast(self, f0, f1, seconds, label, swing=()):
    return _go(self, f0, f1, seconds / SPEED, label, swing)


R.LegMover._go = _go_fast

# 2. our stance
if POSE:
    pose = S.load_pose(POSE)
    S.STAND_POSE.clear()
    S.STAND_POSE.update(pose)
    L.STAND_POSE.update({n: pose[n] for n in L.STAND_POSE})
    L.NOMINAL = L.feet_of(L.stand_q())
    L.STAND_HB = float(-np.mean([p[2] for p in L.NOMINAL.values()]))
    hb = f"{L.STAND_HB:.3f}"
    if "--base-height" in sys.argv:
        sys.argv[sys.argv.index("--base-height") + 1] = hb
    else:
        sys.argv += ["--base-height", hb]
    # our feet stand wider: a 4 deg turn plus a 20 mm push took a foot 36 mm from home (limit 35) -> 2.5 deg a step
    R.LegMover.STEP_PSI = float(np.radians(float(os.environ.get("ALIGN_STEP_DEG", "2.5"))))
    print(f"[align_fast] stance from {POSE}: body {L.STAND_HB * 1000:.0f} mm above the feet", flush=True)

# 3. keep standing unless something went wrong
FAILED = []


def _watch(cls, name):
    f = getattr(cls, name)

    def g(self, *a, **k):
        r = f(self, *a, **k)
        bad = (r is False) if name in ("check_temp", "stand") else bool(r)
        if bad:
            FAILED.append(f"{cls.__name__}.{name}")
        return r
    setattr(cls, name, g)


_watch(R.LegMover, "_verify")
_watch(R.LegHold, "check_temp")
_watch(R.LegHold, "stand")
_leg_sit, _leg_rel, _arm_rel = R.LegHold.sit, R.LegHold.release, R.ArmIO.release


def _keep(orig, what):
    def g(self, *a, **k):
        if SIT or FAILED:
            return orig(self, *a, **k)
        if what == "legs":
            print("[align_fast] legs stay standing, torque held (no sit)", flush=True)
    return g


R.LegHold.sit = _keep(_leg_sit, "legs")
R.LegHold.release = _keep(_leg_rel, "")
R.ArmIO.release = _keep(_arm_rel, "")

print(f"[align_fast] leg moves x{SPEED:.2f} faster than weld_run's own; "
      f"{'sit at the end' if SIT else 'no sit at the end unless a leg fails'}", flush=True)
sys.exit(R.main())
