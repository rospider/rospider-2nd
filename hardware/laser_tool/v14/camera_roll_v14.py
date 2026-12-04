#!/usr/bin/env python3
"""How much of the arm's depth camera picture the v14 end effector hides, over the wrist roll (joint5).

Same camera model as make_laser_v14.py (depth_cam_frame, 640 x 400, HFOV 1.288 rad). Parts at OFF, pointer in.
Writes v14_camera_roll.png and v14_camera_roll.json. Run in the Isaac container like make_laser_v14.py.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
p = HERE / "make_laser_v14.py"
G = {"__file__": str(p), "__name__": "camroll"}
sys.argv = sys.argv[:1]
exec(compile(p.read_text().split("# 1. moving parts over the range")[0], str(p), "exec"), G)
import cv2  # noqa: E402

T_arm, tris_of, at, Q_OFF = G["T_arm"], G["tris_of"], G["at"], G["Q_OFF"]
parts = [G["body"], G["cover"], at(G["jaw"] + G["nub"], Q_OFF), at(G["arm_B"], Q_OFF), G["bush"], G["bracket"], G["pointer_p"], G["servo"], G["cable"]]
scene = np.concatenate([tris_of(m) for m in parts])
W, H, HFOV = 640, 400, 1.288
FPX = W / 2 / math.tan(HFOV / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2
ex = G["Z_FRONT"] + 1.6
out, imgs = {}, []
for q5 in (-1.7, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
    C = np.linalg.inv(T_arm("depth_cam_frame", q5)) @ T_arm("gripper_link", q5)
    P = scene.reshape(-1, 3) / 1000.0
    Tc = (P @ C[:3, :3].T + C[:3, 3] / 1000.0).reshape(-1, 3, 3)
    Tc = Tc[(Tc[:, :, 2] > 0.005).all(1)]
    uv = np.stack([FPX * Tc[:, :, 0] / Tc[:, :, 2] + CX, FPX * Tc[:, :, 1] / Tc[:, :, 2] + CY], -1)
    mask = np.zeros((H, W), np.uint8)
    for t in np.round(uv).astype(np.int32):
        cv2.fillConvexPoly(mask, t, 1)
    sp = (C[:3, :3] @ np.array([0, 0, ex + 50.0]) + C[:3, 3]) / 1000.0
    u = (FPX * sp[0] / sp[2] + CX, FPX * sp[1] / sp[2] + CY)
    seen = 0 <= u[0] < W and 0 <= u[1] < H and not mask[int(u[1]), int(u[0])]
    out[f"{q5:+.1f}"] = {"hidden_pct": round(float(mask.mean() * 100), 1), "spot_50mm_in_view_and_not_hidden": bool(seen)}
    img = np.full((H, W, 3), 255, np.uint8); img[mask.astype(bool)] = (43, 121, 232)
    if 0 <= u[0] < W and 0 <= u[1] < H:
        cv2.circle(img, (int(u[0]), int(u[1])), 5, (40, 160, 40) if seen else (0, 0, 220), -1)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (120, 120, 120), 1)
    cv2.putText(img, f"joint5 {q5:+.1f} rad: {out[f'{q5:+.1f}']['hidden_pct']} %", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    imgs.append(img)
grid = np.vstack([np.hstack(imgs[i:i + 4]) for i in (0, 4)])
cv2.imwrite(str(HERE / "v14_camera_roll.png"), cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2)))
(HERE / "v14_camera_roll.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
