#!/usr/bin/env python3
"""Train and check the seam keypoint model (YOLO pose) on the pictures of weld_seam_data.py.

  ./rospider rl rl/scripts/weld_seam_train.py [--epochs 60] [--name seam1] [--eval_only]

ultralytics is not in the Isaac image; it is installed next to the project with
  pip install --no-deps --target data/pydeps ultralytics ultralytics-thop py-cpuinfo polars polars-runtime-32
(inside the Isaac container; torch, torchvision and OpenCV are the image's). Nothing of Isaac runs here.

Check on the validation pictures (what matters for following the seam is the LINE, so besides the
points' own error the distance of the true points from the line fitted to the predicted ones is
reported): `SEAM_EVAL ...`. Output: data/outputs/weld/yolo/<name>/, weights/best.pt in it.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "data/pydeps"))
sys.path.insert(0, str(REPO / "src/rsp_arm"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from rsp_arm.seam_image import fit_line  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/outputs/weld/seamdata")
ap.add_argument("--name", default="seam1")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--eval_only", action="store_true")
a = ap.parse_args()
out = REPO / "data/outputs/weld/yolo"
best = out / a.name / "weights/best.pt"
if not a.eval_only:
    model = YOLO(str(out / "yolo11n-pose.pt"))        # downloaded there on the first run
    model.train(data=str(REPO / a.data / "data.yaml"), epochs=a.epochs, imgsz=640, batch=a.batch, project=str(out),
                name=a.name, exist_ok=True, workers=4, degrees=5.0, mosaic=0.5, close_mosaic=10, plots=False, verbose=False)

model = YOLO(str(best))
imgs = sorted((REPO / a.data / "images/val").glob("*.jpg"))
pt_err, line_err, miss, false_pos, n_pos, n_neg, ms = [], [], 0, 0, 0, 0, []
for f in imgs:
    lab = (REPO / a.data / "labels/val" / (f.stem + ".txt")).read_text().split()
    im = cv2.imread(str(f))
    h, w = im.shape[:2]
    r = model.predict(im, verbose=False, conf=0.5)[0]
    ms.append(r.speed["inference"])
    found = len(r.boxes) > 0
    if not lab:
        n_neg += 1
        false_pos += found
        continue
    n_pos += 1
    if not found:
        miss += 1
        continue
    k = int(r.boxes.conf.argmax())
    kp = r.keypoints.xy[k].cpu().numpy()
    gt = np.array(lab[5:], float).reshape(-1, 3)[:, :2] * [w, h]
    pt_err.append(np.linalg.norm(kp - gt, axis=1).mean())
    p0, n = fit_line(kp)
    line_err.append(np.abs((gt - p0) @ n).max())
pt_err, line_err = np.array(pt_err), np.array(line_err)
print(f"SEAM_EVAL {a.name}: {len(imgs)} validation pictures; seam missed in {miss}/{n_pos}, found where there is none in "
      f"{false_pos}/{n_neg}; point error mean {pt_err.mean():.1f} px (95 % {np.percentile(pt_err, 95):.1f}); true points off the "
      f"fitted line: median {np.median(line_err):.2f} px, 95 % {np.percentile(line_err, 95):.2f}, worst {line_err.max():.1f}; "
      f"inference {np.median(ms):.1f} ms", flush=True)
