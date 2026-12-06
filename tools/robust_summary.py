#!/usr/bin/env python3
"""Table of tools/robust_check.sh results (12/05): python3 tools/robust_summary.py <folder> -> <folder>/summary.md

Stairs: pass rate per riser height, the mean over the seeds (and its spread, min..max); 'fell' the mean fall rate
over all heights. Flat: fall rate over the 17 commands, and how well the body velocity follows the command
(mean |body velocity - command| over the straight and sideways commands, m/s)."""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
stairs = defaultdict(lambda: defaultdict(list))          # (ckpt, cond) -> height mm -> [pass]
fell = defaultdict(list)
side = defaultdict(list)
for f in sorted(D.glob("*_stairs_s*.txt")):
    m = re.match(r"(.+)_([a-z0-9]+)_stairs_s(\d+)$", f.stem)
    if not m:
        continue
    key = (m.group(1), m.group(2))
    for line in f.read_text().splitlines():
        kv = dict(re.findall(r"(\w+)=([-\d.]+)", line))
        if "value" in kv:
            stairs[key][round(float(kv["value"]) * 1000)].append(float(kv["pass"]))
            fell[key].append(float(kv["fell"]))
            side[key].append(float(kv["side"]))
flat = {}
for f in sorted(D.glob("*_flat.txt")):
    m = re.match(r"(.+)_([a-z0-9]+)_flat$", f.stem)
    rows = []
    for line in f.read_text().splitlines():
        parts = line.split()
        nums = re.findall(r"[-\d.]+|nan", line)
        if not parts or parts[0] in ("command", "vx", "tau", "residual") or len(nums) < 13:
            continue
        name = line[:16].strip()
        vals = [float(x) for x in line[16:].split()[:13]]
        rows.append((name, vals))
    if not rows:
        continue
    fl = [v[5] for _, v in rows]
    err = []
    for name, v in rows:
        mm = re.match(r"(fwd|back|side)\s+([-+]?[\d.]+)", name)
        if mm and "hold" not in name:
            want = float(mm.group(2))
            if mm.group(1) == "back":
                err.append(abs(v[8] + abs(want)))
            elif mm.group(1) == "side":
                err.append(abs(v[9] - want))
            else:
                err.append(abs(v[8] - want))
    flat[(m.group(1), m.group(2))] = (sum(fl) / len(fl), max(fl), sum(err) / max(len(err), 1), len(rows))

keys = sorted(set(stairs) | set(flat), key=lambda k: (k[1], k[0]))
heights = sorted({h for k in stairs for h in stairs[k]})
out = ["# robust_check summary", "",
       "Stairs: pass rate per riser (mean of seeds, [min..max]); fell = mean rate of the body touching the ground (base_link > 1 N), side = left the lane. "
       "Flat: mean / worst fall rate over the commands, mean |velocity error| m/s.", "",
       "| cond | ckpt | " + " | ".join(f"{h} mm" for h in heights) + " | body touched | side | seeds | flat fell (worst) | flat vel err | cmds |",
       "| --- | --- | " + " | ".join("---" for _ in heights) + " | --- | --- | --- | --- | --- | --- |"]
for k in keys:
    cells = []
    for h in heights:
        v = stairs.get(k, {}).get(h, [])
        cells.append(f"{sum(v) / len(v):.3f} [{min(v):.2f}..{max(v):.2f}]" if len(v) > 1 else (f"{v[0]:.3f}" if v else "-"))
    fe = fell.get(k, [])
    ns = len(stairs.get(k, {}).get(heights[0], [])) if heights else 0
    fl = flat.get(k)
    out.append(f"| {k[1]} | {k[0]} | " + " | ".join(cells)
               + f" | {sum(fe) / len(fe):.3f} | {sum(side[k]) / len(side[k]):.3f} | {ns} | " if fe
               else f"| {k[1]} | {k[0]} | " + " | ".join(cells) + " | - | - | 0 | ")
    out[-1] += (f"{fl[0]:.3f} ({fl[1]:.2f}) | {fl[2]:.3f} | {fl[3]} |" if fl else "- | - | - |")
(D / "summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
