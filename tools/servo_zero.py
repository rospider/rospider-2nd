#!/usr/bin/env python3
"""Joint zero check from one read of the leg servos. Runs on the PC; it reads files only.

  ssh ubuntu@192.168.55.1 'timeout 60 python3 -' < tools/jetson/read_servos.py > read.txt
  python3 tools/servo_zero.py read.txt --pose stance

For every leg joint: the pulse read, the angle that pulse means with the servo table
(src/rsp_description/config/servos.yaml), the angle of the reference pose, the difference in
degrees and pulses, and the `offset` that would remove the difference.

What the reference has to be. `--pose stance` is the standing pose of hardware.yaml, which was
itself read from the vendor's joint states (commanded values). Against it the difference is
"how far the servo is from where it was told to go" (load, deadband, play), not a zero error.
A zero error needs a pose that is known mechanically: e.g. the leg held against a square or a
printed jig, with the angles of that pose in a YAML file ({joint: rad}) given as --pose FILE.
Only then copy the offsets into servos.yaml.
"""
import argparse
import math
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/rsp_policy_runner"))
from rsp_policy_runner.servo_map import ServoMap  # noqa: E402


def read_pulses(path) -> dict[int, float]:
    """Lines `id joint position ...` of tools/jetson/read_servos.py; lines without a number are skipped."""
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        f = line.split()
        if len(f) >= 3 and f[0].isdigit() and f[2].lstrip("-").isdigit():
            out[int(f[0])] = float(f[2])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("read", help="output of tools/jetson/read_servos.py")
    ap.add_argument("--pose", default="stance", help="'stance' (hardware.yaml) or a YAML file {joint: rad}")
    ap.add_argument("--servos", default=str(ROOT / "src/rsp_description/config/servos.yaml"))
    ap.add_argument("--hardware", default=str(ROOT / "src/rsp_description/config/hardware.yaml"))
    a = ap.parse_args()
    sm = ServoMap.load(a.servos)
    pose = (yaml.safe_load(open(a.hardware))["stance"] if a.pose == "stance" else yaml.safe_load(open(a.pose)))
    pulses = read_pulses(a.read)
    offsets = sm.offsets_from_pose(pulses, pose)
    print(f"{'joint':16s} {'id':>3s} {'pulse':>6s} {'read rad':>9s} {'pose rad':>9s} {'diff deg':>9s} {'offset':>7s}")
    for n in sm.names:
        sid = sm.servo_id(n)
        if n not in offsets:
            print(f"{n:16s} {sid:3d}  no reading or not in the pose")
            continue
        rad = sm.pulse_to_rad(n, pulses[sid])
        print(f"{n:16s} {sid:3d} {pulses[sid]:6.0f} {rad:9.3f} {pose[n]:9.3f} {math.degrees(rad - pose[n]):9.2f} {offsets[n]:7.1f}")
    worst = max((abs(v) for v in offsets.values()), default=0.0)
    print(f"\nlargest difference {worst:.1f} pulses = {math.degrees(worst * sm.rad_per_tick):.2f} deg "
          f"({len(offsets)} of {len(sm.names)} joints)")
    print("\n# offsets for servos.yaml (copy only if the pose was known mechanically)")
    print(yaml.safe_dump({n: round(v) for n, v in offsets.items()}, sort_keys=False))


if __name__ == "__main__":
    main()
