#!/usr/bin/env python3
"""Put the printed laser end effector (hardware/laser_tool/v14) on the arm, in the URDF (12/05).

User (12/05): assemble the newly printed v14 (110 g) on the URDF first, then check in the simulation that it
does not block the camera and that the seam can be followed with it.

  python3 src/rsp_description/scripts/add_laser_tool.py [v14|v18]   (ROS container: numpy; default v14)
  -> urdf/rospider_laser_<ver>.urdf, meshes/laser_<ver>/*.stl

12/10: v18 (the current print: wider M2 holes, thicker wrist walls, side rib) is built the same way. Its servo,
shaft, jaw, press face and pointer are v14's (checked below against <ver>_parts.json); only the printed shapes
differ. The mass stays the 110 g weighed on v14 (v18's solid-PLA estimate is 0.9 g more).

From rospider.urdf (every joint free; the model sim_weld.py uses):
  - the gripper's fingers come off (r_link, l_link, l_in/out_link, r_in/out_link and their joints);
  - gripper_link keeps its place on link5 (the v14 STLs are drawn in gripper_link, mm) and gets the tool's
    fixed parts as visual and collision: body, cover, bracket (irc clamp ring + spine), bush, and the
    pointer as a cylinder (dia 13 x 90, on the tool axis, z 10..100 mm). Each collision mesh becomes one
    convex hull in Isaac, so the collision shapes are a little fuller than the parts;
  - r_joint becomes the jaw: revolute about the servo shaft (y), 0 = OFF (pulse 500), 0.25 = ON (560),
    never above ON; the child r_link carries the jaw (arm A + bar + press face) and arm B;
  - frames: laser_exit_link (the pointer's front, z 100 mm) and laser_spot_link (50 mm beyond it, the tip
    the weld plans use).
Mass: the whole tool weighed 110 g (user, 12/05), taken as everything on the wrist disc, servo included
(the parts' estimate with solid PLA was 138.2 g: printed 63.9, servo 36.3, pointer 30, screws 8; 110 g
leaves 35.7 g for the printed parts, i.e. they came out at 55 % of solid). The printed parts' density is
scaled to that; the servo is its case box, the pointer a cylinder, the screws a point mass, as in
make_laser_v14.py. The old gripper (gripper_link with its servo + fingers) was 70 g in rospider.urdf.
"""
import copy
import json
import math
import pathlib
import shutil
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

PKG = pathlib.Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
VER = sys.argv[1] if len(sys.argv) > 1 else 'v14'
SRC = REPO / 'hardware/laser_tool' / VER
MESH_DIR = PKG / 'meshes' / f'laser_{VER}'
URI = f'package://rsp_description/meshes/laser_{VER}/'      # this repo's package (src/rsp_description)
TOTAL_G = 110.0                                     # weighed (user, 12/05)
SERVO_G, POINTER_G, SCREWS_G = 36.3, 30.0, 8.0      # make_laser_v14.py
SERVO_BOX_MM = ((9.8, 47.0), (-13.9, 10.1), (4.3, 30.8))   # v14_parts.json 1_servo_real_mm (case)
SCREWS_AT_MM = (10.0, 0.0, 30.0)
SHAFT_MM = (19.4, 10.1, 17.9)                       # v14_parts.json shaft_mm
JAW_AXIS = (0.0, -1.0, 0.0)                         # make_laser_v14.py SENSE = -1: + lifts the face (-x)
Q_LO, Q_OFF, Q_ON = -0.45, 0.0, 0.25
Z_TAIL, Z_FRONT, LASER_R = 10.0, 100.0, 6.5         # pointer, mm
SPOT_MM = 50.0                                      # the spot the plans put on the seam, beyond the exit
FIXED = ('body', 'cover', 'bracket', 'bush')
MOVING = ('jaw', 'arm_b')
FINGERS = ('l_link', 'l_in_link', 'l_out_link', 'r_in_link', 'r_out_link')


def read_stl(path):
    b = path.read_bytes()
    n = struct.unpack('<I', b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return a['v'].astype(float)                      # (n, 3, 3) mm


def mesh_props(tris):
    """volume [mm3], centre [mm], inertia about the centre per unit density [mm5]"""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    det = np.einsum('ij,ij->i', a, np.cross(b, c))
    vol = det.sum() / 6.0
    com = (det[:, None] * (a + b + c)).sum(0) / (24.0 * vol)
    canon = (np.ones((3, 3)) + np.eye(3)) / 120.0
    A = np.stack([a, b, c], axis=2)                 # columns = vertices
    C = np.einsum('n,nij,jk,nlk->il', det, A, canon, A)
    C = C - vol * np.outer(com, com)
    return vol, com, np.trace(C) * np.eye(3) - C


def combine(parts):
    m = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / m
    inertia = np.zeros((3, 3))
    for pm, pc, pi in parts:
        d = pc - c
        inertia += pi + pm * (d @ d * np.eye(3) - np.outer(d, d))
    return m, c, inertia


def box_inertia(mass, size):
    a, b, c = size
    return mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def f(v):
    return ' '.join(f'{x:.9g}' for x in v)


def set_inertial(link, mass_kg, com_m, inertia_kgm2):
    old = link.find('inertial')
    if old is not None:
        link.remove(old)
    el = ET.Element('inertial')
    ET.SubElement(el, 'origin', xyz=f(com_m), rpy='0 0 0')
    ET.SubElement(el, 'mass', value=f'{mass_kg:.9g}')
    t = inertia_kgm2
    ET.SubElement(el, 'inertia', ixx=f'{t[0, 0]:.9g}', ixy=f'{t[0, 1]:.9g}', ixz=f'{t[0, 2]:.9g}',
                  iyy=f'{t[1, 1]:.9g}', iyz=f'{t[1, 2]:.9g}', izz=f'{t[2, 2]:.9g}')
    link.insert(0, el)


def shape(link, kind, geom_fn, xyz=(0, 0, 0), colour=None):
    el = ET.SubElement(link, kind)
    ET.SubElement(el, 'origin', xyz=f(xyz), rpy='0 0 0')
    geom_fn(ET.SubElement(el, 'geometry'))
    if colour and kind == 'visual':
        mat = ET.SubElement(el, 'material', name=colour[0])
        ET.SubElement(mat, 'color', rgba=colour[1])


def mesh(name):
    return lambda g: ET.SubElement(g, 'mesh', filename=URI + f'{VER}_{name}.stl', scale='0.001 0.001 0.001')


def check_same_mechanism():
    """the constants above are v14's: stop if this version's servo or shaft moved"""
    d = json.loads((SRC / f'{VER}_parts.json').read_text())
    srv = d['1_servo_real_mm']
    got = (tuple(srv['case_x']), tuple(srv['case_y']), tuple(srv['case_z']))
    if tuple(d['shaft_mm']) != SHAFT_MM or got != SERVO_BOX_MM:
        raise SystemExit(f'{VER}: servo box {got} / shaft {d["shaft_mm"]} differ from v14; update the constants first')


def main():
    check_same_mechanism()
    root = ET.parse(PKG / 'urdf/rospider.urdf').getroot()
    links = {l.get('name'): l for l in root.findall('link')}
    joints = {j.get('name'): j for j in root.findall('joint')}
    old_g = sum(float(links[n].find('inertial/mass').get('value')) for n in ('gripper_link', 'r_link') + FINGERS)

    # masses: printed parts at the density that makes the whole 110 g
    props = {n: mesh_props(read_stl(SRC / f'{VER}_{n}.stl')) for n in FIXED + MOVING}
    printed_g = TOTAL_G - SERVO_G - POINTER_G - SCREWS_G
    rho = printed_g / sum(p[0] for p in props.values())          # g / mm3
    solid = 1.24e-3 * sum(p[0] for p in props.values())
    to_si = lambda m_g, c_mm, i_gmm2: (m_g / 1000, np.asarray(c_mm) / 1000, np.asarray(i_gmm2) * 1e-9)  # noqa: E731
    fixed_parts = [(rho * props[n][0], props[n][1], rho * props[n][2]) for n in FIXED]
    sb = np.array(SERVO_BOX_MM)
    fixed_parts.append((SERVO_G, sb.mean(1), box_inertia(SERVO_G, sb[:, 1] - sb[:, 0])))
    Lp = Z_FRONT - Z_TAIL
    fixed_parts.append((POINTER_G, np.array([0, 0, (Z_TAIL + Z_FRONT) / 2]),
                        POINTER_G * np.diag([(3 * LASER_R ** 2 + Lp ** 2) / 12] * 2 + [LASER_R ** 2 / 2])))
    fixed_parts.append((SCREWS_G, np.array(SCREWS_AT_MM), np.zeros((3, 3))))
    mf, cf, If = combine(fixed_parts)
    shaft = np.array(SHAFT_MM)
    jaw_parts = [(rho * props[n][0], props[n][1] - shaft, rho * props[n][2]) for n in MOVING]
    mj, cj, Ij = combine(jaw_parts)

    # remove the fingers
    for n in FINGERS:
        root.remove(links[n])
    for j in list(root.findall('joint')):
        if j.find('child').get('link') in FINGERS:
            root.remove(j)

    g = links['gripper_link']
    for el in g.findall('visual') + g.findall('collision'):
        g.remove(el)
    set_inertial(g, *to_si(mf, cf, If))
    white, black = ('pla_white', '0.92 0.92 0.9 1'), ('pointer_black', '0.05 0.05 0.05 1')
    for n in FIXED:
        shape(g, 'visual', mesh(n), colour=white)
        shape(g, 'collision', mesh(n))
    cyl = lambda geo: ET.SubElement(geo, 'cylinder', radius=f'{LASER_R / 1000:.4f}', length=f'{Lp / 1000:.4f}')  # noqa: E731
    shape(g, 'visual', cyl, (0, 0, (Z_TAIL + Z_FRONT) / 2000), black)
    shape(g, 'collision', cyl, (0, 0, (Z_TAIL + Z_FRONT) / 2000))

    r = links['r_link']
    for el in list(r):
        r.remove(el)
    set_inertial(r, *to_si(mj, cj, Ij))
    for n in MOVING:
        shape(r, 'visual', mesh(n), -shaft / 1000, white)
        shape(r, 'collision', mesh(n), -shaft / 1000)
    rj = joints['r_joint']
    for el in list(rj):
        rj.remove(el)
    ET.SubElement(rj, 'origin', xyz=f(shaft / 1000), rpy='0 0 0')
    ET.SubElement(rj, 'parent', link='gripper_link')
    ET.SubElement(rj, 'child', link='r_link')
    ET.SubElement(rj, 'axis', xyz=f(JAW_AXIS))
    ET.SubElement(rj, 'limit', effort='1.18', lower=f'{Q_LO}', upper=f'{Q_ON}', velocity='5.24')

    for name, z in (('laser_exit_link', Z_FRONT), ('laser_spot_link', Z_FRONT + SPOT_MM)):
        ET.SubElement(root, 'link', name=name)
        j = ET.SubElement(root, 'joint', name=name.replace('_link', '_joint'), type='fixed')
        ET.SubElement(j, 'origin', xyz=f((0, 0, z / 1000)), rpy='0 0 0')
        ET.SubElement(j, 'parent', link='gripper_link')
        ET.SubElement(j, 'child', link=name)

    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for n in FIXED + MOVING:
        shutil.copy2(SRC / f'{VER}_{n}.stl', MESH_DIR / f'{VER}_{n}.stl')
    ET.indent(root, space='  ')
    out = PKG / f'urdf/rospider_laser_{VER}.urdf'
    head = (f'<?xml version="1.0"?>\n<!-- Generated by scripts/add_laser_tool.py from rospider.urdf: the laser end effector '
            f'hardware/laser_tool/{VER} instead of the gripper fingers; tool {TOTAL_G:.0f} g weighed. Do not edit. -->\n')
    out.write_text(head + ET.tostring(root, encoding='unicode') + '\n')

    # check: the jaw at ON brings the press face up to the button (top 7.0 mm, ON presses 0.4 -> face 6.6)
    jt = read_stl(SRC / f'{VER}_jaw.stl').reshape(-1, 3) - shaft
    face = []
    for q in (Q_OFF, Q_ON):
        th = q
        ax = np.array(JAW_AXIS)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        p = jt @ R.T + shaft
        sel = (np.abs(p[:, 1]) < 3.5) & (p[:, 2] > 40) & (p[:, 2] < 65)
        face.append(p[sel, 0].min())
    print(f'wrote {out.relative_to(REPO)}; meshes in {MESH_DIR.relative_to(REPO)}')
    print(f'tool {mf + mj:.1f} g (fixed {mf:.1f}, jaw {mj:.1f}); printed parts {printed_g:.1f} g = {printed_g / solid * 100:.0f} % of '
          f'solid PLA {solid:.1f} g; old gripper + fingers {old_g * 1000:.1f} g')
    print(f'centre of mass (gripper_link, mm): fixed {np.round(cf, 1).tolist()}, whole '
          f'{np.round((mf * cf + mj * (cj + shaft)) / (mf + mj), 1).tolist()}')
    print(f'press face top x: OFF {face[0]:.2f} mm, ON {face[1]:.2f} mm (button top 7.0; want ON ~6.6)')


if __name__ == '__main__':
    main()
