#!/usr/bin/env python3
"""Run the weld seam YOLO (default: jigseam3, ONNX) on pictures, a folder, a video or a camera, and draw the seam
with its start S (the left end) and end E (the right end); a "cut" end is where the picture cuts the seam.
No ROS and no robot: numpy, opencv-python and onnxruntime only (pip install numpy opencv-python onnxruntime).

  python3 tools/seam_yolo_run.py data/outputs/weld/realdata/images/val          # a folder of pictures
  python3 tools/seam_yolo_run.py photo.jpg --show                                 # one picture, in a window
  python3 tools/seam_yolo_run.py clip.mp4 --out out.mp4                           # a video, drawn into out.mp4
  python3 tools/seam_yolo_run.py 0 --show                                         # camera 0, live (q quits)
  python3 tools/seam_yolo_run.py pics/ --model yolo_jigseam2.onnx --conf 0.5      # another model, threshold

The model file: the repo's data/outputs/weld/yolo/jigseam3/weights/best.onnx, or yolo_jigseam3.onnx from the
board-2026-12-20 release. Output: pictures drawn into --out (a folder for pictures, a file for a video; default
data/outputs/seam_yolo_run/<time>/), one JSON line per picture on stdout (score, S/E and whether each is cut).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "rsp_arm"))
from rsp_arm.seam_yolo import SeamYolo, draw_seam  # noqa: E402

PICS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                             "data/outputs/weld/yolo/jigseam3/weights/best.onnx")


def line(name, r, e, ms):
    d = {"src": name, "ms": ms, "seam": r is not None}
    if r is not None:
        d.update(conf=round(float(r.conf), 3), kconf_min=round(float(np.min(r.kconf)), 3),
                 start=[int(v) for v in e.start], start_cut=e.start_cut, end=[int(v) for v in e.end], end_cut=e.end_cut)
    print(json.dumps(d), flush=True)


def run_one(yolo, bgr, name, edge):
    t0 = time.time()
    r = yolo(bgr)
    ms = int(1000 * (time.time() - t0))
    out = bgr.copy()
    e = draw_seam(out, r, f"{ms} ms", edge=edge)
    line(name, r, e, ms)
    return out, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="a picture, a folder of pictures, a video file, or a camera number (0, 1, ...)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--conf", type=float, default=0.3, help="least box score (the robot uses 0.3)")
    ap.add_argument("--edge", type=float, default=60.0, help="an end this near the border along the line is 'cut' [px]")
    ap.add_argument("--out", default="", help="folder (pictures) or file (video); default data/outputs/seam_yolo_run/<time>")
    ap.add_argument("--show", action="store_true", help="show each result in a window (q or Esc quits)")
    a = ap.parse_args()

    if not os.path.isfile(a.model):
        sys.exit(f"no model {a.model} (get yolo_jigseam3.onnx from the board-2026-12-20 release and pass --model)")
    yolo = SeamYolo(a.model, conf=a.conf)
    print(f"model {os.path.normpath(a.model)}, providers {yolo.sess.get_providers()}", file=sys.stderr)
    out = a.out or os.path.join("data/outputs/seam_yolo_run", time.strftime("%m%d_%H%M%S"))

    def show(img):
        if not a.show:
            return True
        cv2.imshow("seam yolo", img)
        return cv2.waitKey(1 if live else 0) & 0xFF not in (ord("q"), 27)

    src = a.source
    live = src.isdigit()
    if live or (os.path.isfile(src) and not src.lower().endswith(PICS)):          # camera or video
        cap = cv2.VideoCapture(int(src) if live else src)
        if not cap.isOpened():
            sys.exit(f"cannot open {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        vw, n, found = None, 0, 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            img, r = run_one(yolo, bgr, f"{src}#{n}", a.edge)
            n, found = n + 1, found + (r is not None)
            if not live or a.out:
                if vw is None:
                    path = out if out.lower().endswith((".mp4", ".avi")) else out + ".mp4"
                    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
                vw.write(img)
            if not show(img):
                break
        if vw is not None:
            vw.release()
            print(f"{found}/{n} frames with a seam -> {path}", file=sys.stderr)
        return 0

    files = ([os.path.join(src, f) for f in sorted(os.listdir(src)) if f.lower().endswith(PICS)]
             if os.path.isdir(src) else [src])
    if not files:
        sys.exit(f"no pictures in {src}")
    os.makedirs(out, exist_ok=True)
    found = 0
    for f in files:
        bgr = cv2.imread(f)
        if bgr is None:
            print(json.dumps({"src": f, "error": "cannot read"}), flush=True)
            continue
        img, r = run_one(yolo, bgr, f, a.edge)
        found += r is not None
        cv2.imwrite(os.path.join(out, os.path.basename(f)), img)
        if not show(img):
            break
    print(f"{found}/{len(files)} pictures with a seam -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
