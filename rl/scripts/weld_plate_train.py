#!/usr/bin/env python3
"""Train and check the weld plate detector (YOLO detect, class `weld_plate`) on the pictures of
weld_jig_data.py (<out>_det). 12/12.

  ./rospider rl rl/scripts/weld_plate_train.py [--data data/outputs/weld/jigdata_det] [--name plate1]
      [--epochs 40] [--eval_only] [--export]

What it is for: the robot walks up to the jig and has to know where the plate is before the seam
model is useful (the seam is small and often hidden from far away; the plate is big). The box
centre steers the walk and the arm's first look; the seam model (weld_seam_train.py) then finds
the line. ultralytics as in weld_seam_train.py (data/pydeps). Output data/outputs/weld/yolo/<name>/.

Check on the validation pictures: `PLATE_EVAL ...` with misses, false finds, and the IoU of the
best box with the true one.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "data/pydeps"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/outputs/weld/jigdata_det")
ap.add_argument("--name", default="plate1")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--eval_only", action="store_true")
ap.add_argument("--export", action="store_true", help="also write weights/best.onnx")
a = ap.parse_args()
out = REPO / "data/outputs/weld/yolo"
best = out / a.name / "weights/best.pt"
if not a.eval_only:
    model = YOLO(str(out / "yolo11n.pt"))                 # downloaded there on the first run
    model.train(data=str(REPO / a.data / "data.yaml"), epochs=a.epochs, imgsz=640, batch=a.batch, project=str(out),
                name=a.name, exist_ok=True, workers=4, degrees=5.0, mosaic=0.5, close_mosaic=10, plots=False, verbose=False)


def iou(p, q):
    lo, hi = np.maximum(p[:2], q[:2]), np.minimum(p[2:], q[2:])
    inter = np.prod(np.clip(hi - lo, 0, None))
    return inter / (np.prod(p[2:] - p[:2]) + np.prod(q[2:] - q[:2]) - inter)


model = YOLO(str(best))
imgs = sorted((REPO / a.data / "images/val").glob("*.jpg"))
ious, miss, false_pos, n_pos, n_neg, ms = [], 0, 0, 0, 0, []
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
    cx, cy, bw, bh = (float(v) for v in lab[1:5])
    gt = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    ious.append(max(iou(b, gt) for b in r.boxes.xyxy.cpu().numpy()))
ious = np.array(ious)
print(f"PLATE_EVAL {a.name} on {a.data}: {len(imgs)} validation pictures; plate missed in {miss}/{n_pos}, found where "
      f"there is none (or not enough of it to label) in {false_pos}/{n_neg}; IoU median {np.median(ious):.3f}, "
      f"5 % {np.percentile(ious, 5):.3f}; inference {np.median(ms):.1f} ms", flush=True)
if a.export:
    path = model.export(format="onnx", imgsz=640, dynamic=False, simplify=False)
    print(f"PLATE_EXPORT {path}", flush=True)
