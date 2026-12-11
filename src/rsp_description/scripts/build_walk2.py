#!/usr/bin/env python3
"""Walking model 2: the laser tool v18 on the arm, the arm fixed in walking pose 2 (2026-12-11).

  ./rospider shell "python3 /home/dev/rospider/src/rsp_description/scripts/build_walk2.py"
  -> src/rsp_description/urdf/rospider_walk2.urdf, then (Isaac container)
     ./rospider rl rl/scripts/import_urdf.py --urdf rospider_walk2   -> data/usd/rospider_walk2.usd

Input: urdf/rospider_laser_v18.urdf (scripts/add_laser_tool.py v18: rospider.urdf with the gripper replaced
by the printed laser tool) and config/hardware.yaml arm_walk2_pulses. The arm and the jaw are fixed and
merged the same way as rospider_walk.urdf (build_models.build_walk), so the walking task sees the same 18 leg
joints; only the mass, the inertia and the collision shapes of the body change.
rospider_walk.urdf (r1, r1n) stays as it was.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_models as bm  # noqa: E402

PKG = bm.PKG


def main():
    hw = yaml.safe_load((PKG / 'config/hardware.yaml').read_text())
    src = PKG / 'urdf/rospider_laser_v18.urdf'
    reference = ET.parse(src).getroot()
    hw2 = dict(hw, arm_walk_pulses=hw['arm_walk2_pulses'])
    walk, angles = bm.build_walk(reference, hw2)
    total = bm.total_mass(walk)
    zs = bm.foot_heights(walk, hw['stance'])
    bm.write(walk, PKG / 'urdf/rospider_walk2.urdf',
             f'Walking model 2 (laser tool v18, arm in hardware.yaml arm_walk2_pulses) from {src.name}, '
             'built by src/rsp_description/scripts/build_walk2.py. Do not edit.')
    old = ET.parse(PKG / 'urdf/rospider_walk.urdf').getroot()
    print('arm walk pose 2 [rad]: ' + ', '.join(f'{k} {v:+.4f}' for k, v in angles.items()))
    print(f'total {total:.4f} kg (rospider_walk {bm.total_mass(old):.4f}, hardware.yaml total_mass {hw["total_mass"]:.4f})')
    for name, root in (('rospider_walk ', old), ('rospider_walk2', walk)):
        mass, com, _ = bm.read_inertial(bm.Model(root).links['base_link'])
        print(f'  {name}: base_link {mass:.4f} kg, com {np.round(com, 4).tolist()}, '
              f'{len(root.findall("link"))} bodies')
    print(f'stance foot centre below base_link: {np.round(np.array(zs) * 1000, 1).tolist()} mm')


if __name__ == '__main__':
    main()
