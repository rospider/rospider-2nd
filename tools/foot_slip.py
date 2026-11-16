#!/usr/bin/env python3
"""How much do the stance feet really move over the ground? (docs/design/v5-plan.md F1)

Leg odometry assumes the feet on the ground stand still. From a recording of
rl/scripts/record_odom.py (true foot positions and contact forces) this prints, per command,
the body velocity that an odometry with perfect kinematics would report, for three choices of
"feet on the ground":

  contact   the feet whose contact force is above --force [1 N]         (the best any rule can do)
  loaded    the feet above --load [x mean force of a foot in stance]     (firmly loaded only)
  phase     the tripod the gait phase says is down (what the robot can know)

estimate = true body velocity - mean velocity of the chosen feet over the ground, so the error
shown is slip (or swing motion wrongly counted), not kinematics, timing or servo resolution.

  python3 tools/foot_slip.py data/outputs/v5/odom/rec.npz
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("rec")
ap.add_argument("--force", type=float, default=1.0)
ap.add_argument("--load", type=float, default=0.5)
ap.add_argument("--skip", type=float, default=2.0)
args = ap.parse_args()
d = np.load(args.rec, allow_pickle=False)
dt, per, k0 = float(d["dt"]), int(d["per"]), int(args.skip / float(d["dt"]))
feet = [str(f) for f in d["feet"]]
fw, ff, yaw, pos, ph = d["foot_w"][k0:], d["foot_f"][k0:], d["yaw"][k0:], d["pos_w"][k0:], d["phase"][k0:]
vf = np.diff(fw[..., :2], axis=0) / dt                     # foot velocity over the ground, world
vb = np.diff(pos[..., :2], axis=0) / dt
c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])


def body(v):                                              # world xy -> heading frame
    return np.stack([c[..., None] * v[..., 0] + s[..., None] * v[..., 1],
                     -s[..., None] * v[..., 0] + c[..., None] * v[..., 1]], axis=-1) if v.ndim == 4 else \
        np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], axis=-1)


vf_b, vb_b = body(vf), body(vb)
f = np.minimum(ff[:-1], ff[1:])                           # in contact at both ends of the tick
tri_a = np.array([n in ("end_RF", "end_RR", "end_LM") for n in feet])
print(f"{'command':14s} {'true vx':>8s} {'true vy':>8s} | {'contact':>8s} {'loaded':>8s} {'phase A':>8s} {'phase B':>8s}  "
      f"(error of the speed along the walk, % of the true speed) | {'feet down':>9s} {'slip mm/s':>9s}")
for g, test in enumerate(d["tests"]):
    sl = slice(g * per, (g + 1) * per)
    tv = vb_b[:, sl].mean(axis=(0, 1))
    speed = np.linalg.norm(tv)
    if speed < 0.01:
        continue
    along = tv / speed
    mean_f = f[:, sl][f[:, sl] > args.force].mean()
    out = []
    sel_phase = [np.where(np.sin(ph[:-1, sl])[..., None] > 0, tri_a, ~tri_a),
                 np.where(np.sin(ph[:-1, sl])[..., None] > 0, ~tri_a, tri_a)]
    for sel in (f[:, sl] > args.force, f[:, sl] > args.load * mean_f, *sel_phase):
        w = sel.astype(float)
        n = w.sum(axis=-1)
        ok = n > 0
        vfeet = (vf_b[:, sl] * w[..., None]).sum(axis=2)[ok] / n[ok][:, None]
        out.append(-(vfeet.mean(axis=0) @ along) / speed * 100)       # estimate - true, along the walk
    down = (f[:, sl] > args.force).sum(axis=-1).mean()
    slip = np.linalg.norm(vf_b[:, sl], axis=-1)[f[:, sl] > args.force].mean() * 1000
    print(f"{str(test):14s} {tv[0]:8.3f} {tv[1]:8.3f} | {out[0]:8.1f} {out[1]:8.1f} {out[2]:8.1f} {out[3]:8.1f}"
          f"{'':67s} | {down:9.2f} {slip:9.1f}")
print("phase A / B: tripod RF+RR+LM down while sin(phase) > 0, or the other way round; the lower one is the gait's convention")
