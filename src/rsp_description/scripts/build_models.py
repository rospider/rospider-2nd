#!/usr/bin/env python3
"""Build the ROSpider URDFs from the official Hiwonder description.

Input: third_party/hiwonder-rospider (deps.repos pin), urdf/*.xacro, read as is. All
corrections and hardware values live in this script and config/hardware.yaml, so the
official files stay unmodified.

Outputs (urdf/):
  rospider.urdf       Reference model: every official link and joint (legs, arm, gripper,
                      sensors), official meshes, corrected masses. For ROS tools (RViz,
                      robot_state_publisher, MoveIt) and as the source of the next one.
  rospider_walk.urdf  Simulation and training model: arm and gripper fixed in the walking
                      pose; everything rigidly attached to the body merged into base_link
                      (root); foot bodies end_* kept separate for contact sensing.
  rospider_site.urdf  Construction-site simulation model (docs/design/site-plan.md): as the
                      walking model, but the arm joints joint1..joint5 stay movable; only the
                      gripper is fixed (its fingers come off for the laser tool). Same masses.

Corrections to the official description (details: docs/issues/urdf-audit.md):
  1. end_RM foot origin (the only leg whose foot frame is off the tibia tip).
  2. leg_center_* repeat the whole leg's mass (70.7 g each) -> ~0.
  3. end_* repeat the tibia's mass and mesh (32.3 g each) -> 1 g, sphere collision only.
  4. Servo masses missing (CAD parts only) -> servos added where the CAD shows them.
  5. link3 centre of mass on the wrong side (visual/collision are flipped, inertial not).
  6. Leg and arm masses from the 2026-11-03 teardown; total = measured 3.253 kg.
  7. Joint effort/velocity were placeholders (1, 1) -> servo spec.

Meshes are referenced as package://rospider_description/meshes/... and are not copied
(third_party, 76 MB). Isaac finds them through ROS_PACKAGE_PATH (docker/compose.yaml).

Run in the ROS container (needs xacro, numpy, yaml):
  python3 src/rsp_description/scripts/build_models.py
"""
import copy
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import yaml

PKG = pathlib.Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
OFFICIAL = REPO / 'third_party/hiwonder-rospider/src/simulations/rospider_description'
OFFICIAL_REPO = 'Hiwonder/ROSpider'
MESH_URI = 'package://rospider_description/meshes/'
LEGS = ('LF', 'LM', 'LR', 'RF', 'RM', 'RR')
FEET = tuple(f'end_{leg}' for leg in LEGS)
END_RM_ORIGIN = '0.11519 0.009749 0.001189'   # donghee official_fixed (issue-0008)
TINY_MASS = 1e-4
PULSE_RAD = math.radians(240.0) / 1000.0


# ── small math ─────────────────────────────────────────────────────────────
def vec(text, default='0 0 0'):
    return np.array([float(v) for v in (text or default).split()])


def rpy_to_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p), math.sin(p),
                              math.cos(y), math.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_to_rpy(m):
    pitch = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        return np.array([math.atan2(m[2, 1], m[2, 2]), pitch, math.atan2(m[1, 0], m[0, 0])])
    return np.array([math.atan2(-m[1, 2], m[1, 1]), pitch, 0.0])


def axis_rotation(axis, angle):
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def origin_matrix(element):
    t = np.eye(4)
    if element is not None:
        t[:3, :3] = rpy_to_matrix(vec(element.get('rpy')))
        t[:3, 3] = vec(element.get('xyz'))
    return t


def set_origin(tag_owner, t):
    o = tag_owner.find('origin')
    if o is None:
        o = ET.Element('origin')
        tag_owner.insert(0, o)
    o.set('xyz', ' '.join(f'{v:.9g}' for v in t[:3, 3]))
    o.set('rpy', ' '.join(f'{v:.9g}' for v in matrix_to_rpy(t[:3, :3])))


def box_inertia(mass, size):
    a, b, c = size
    return mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def servo_inertia(mass, size):
    """Orientation-free approximation: isotropic, same trace as the box (donghee)."""
    return np.eye(3) * np.trace(box_inertia(mass, size)) / 3.0


def combine(parts):
    """parts: [(mass, com(3), inertia about com(3x3))] in one frame."""
    m = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / m
    inertia = np.zeros((3, 3))
    for pm, pc, pi in parts:
        d = pc - c
        inertia += pi + pm * (d @ d * np.eye(3) - np.outer(d, d))
    return m, c, inertia


# ── URDF access ────────────────────────────────────────────────────────────
def read_inertial(link):
    inertial = link.find('inertial')
    if inertial is None:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    t = origin_matrix(inertial.find('origin'))
    i = inertial.find('inertia')
    g = lambda k: float(i.get(k))  # noqa: E731
    tensor = np.array([[g('ixx'), g('ixy'), g('ixz')],
                       [g('ixy'), g('iyy'), g('iyz')],
                       [g('ixz'), g('iyz'), g('izz')]])
    r = t[:3, :3]
    return float(inertial.find('mass').get('value')), t[:3, 3], r @ tensor @ r.T


def write_inertial(link, mass, com, tensor):
    old = link.find('inertial')
    if old is not None:
        link.remove(old)
    inertial = ET.Element('inertial')
    ET.SubElement(inertial, 'origin', xyz=' '.join(f'{v:.9g}' for v in com), rpy='0 0 0')
    ET.SubElement(inertial, 'mass', value=f'{mass:.9g}')
    t = tensor
    ET.SubElement(inertial, 'inertia', ixx=f'{t[0, 0]:.9g}', ixy=f'{t[0, 1]:.9g}',
                  ixz=f'{t[0, 2]:.9g}', iyy=f'{t[1, 1]:.9g}', iyz=f'{t[1, 2]:.9g}',
                  izz=f'{t[2, 2]:.9g}')
    link.insert(0, inertial)


def total_mass(root):
    return sum(float(m.get('value')) for m in root.iter('mass'))


class Model:
    def __init__(self, root):
        self.root = root

    @property
    def links(self):
        return {link.get('name'): link for link in self.root.findall('link')}

    @property
    def joints(self):
        return {j.get('name'): j for j in self.root.findall('joint')}

    def child_joint(self, link_name):
        for j in self.root.findall('joint'):
            if j.find('child').get('link') == link_name:
                return j
        return None


# ── 1. official xacro -> URDF ──────────────────────────────────────────────
def expand_official():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for src in (OFFICIAL / 'urdf').glob('*.xacro'):
            text = src.read_text()
            text = text.replace('$(find rospider_description)/urdf/', f'{tmp}/')
            text = text.replace('$(find rospider_description)', str(OFFICIAL))
            (tmp / src.name).write_text(text)
        out = subprocess.run(['xacro', str(tmp / 'rospider.xacro')], check=True,
                             capture_output=True, text=True).stdout
    out = out.replace(f'file://{OFFICIAL}/meshes/', MESH_URI)
    if str(OFFICIAL) in out:
        sys.exit('an official path is left in the URDF')
    return ET.fromstring(out)


# ── 2. reference model ────────────────────────────────────────────────────
def build_reference(root, hw):
    m = Model(root)
    links, joints = m.links, m.joints
    servos = hw['servos']

    # 1. end_RM origin
    joints['end_RM_joint'].find('origin').set('xyz', END_RM_ORIGIN)

    # 5. link3 inertial into the flipped frame its visual and collision use
    mass, com, tensor = read_inertial(links['link3'])
    flip = rpy_to_matrix(vec(links['link3'].find('visual/origin').get('rpy')))
    write_inertial(links['link3'], mass, flip @ com, flip @ tensor @ flip.T)

    def add_servo(parts, model, xyz, scale=1.0):
        s = servos[model]
        parts.append((s['mass'] * scale, np.array(xyz, float),
                      servo_inertia(s['mass'] * scale, s['size'])))

    for leg in LEGS:
        # 2. leg_center: frame only
        lc = links[f'leg_center_{leg}']
        write_inertial(lc, TINY_MASS, np.zeros(3), np.eye(3) * 1e-9)
        for col in lc.findall('collision'):
            lc.remove(col)
        # 3. end: foot sphere, no duplicated tibia mass or mesh
        end = links[f'end_{leg}']
        r = hw['foot_radius']
        write_inertial(end, hw['foot_mass'], np.zeros(3),
                       np.eye(3) * 0.4 * hw['foot_mass'] * r * r)
        for tag in ('visual', 'collision'):
            for e in end.findall(tag):
                end.remove(e)
        col = ET.SubElement(end, 'collision', name=f'end_{leg}_foot')
        ET.SubElement(col, 'origin', xyz='0 0 0', rpy='0 0 0')
        ET.SubElement(ET.SubElement(col, 'geometry'), 'sphere', radius=f'{r}')

    # 6. legs: measured parts (scaled to the measured leg total) + servos where the CAD has them
    leg_servo = servos[hw['joint_servo']['leg']]
    parts_total = sum(hw['leg_parts'].values())
    k = (hw['leg_total'] - 2 * leg_servo['mass'] - hw['foot_mass']) / parts_total
    servo_at = {b['link'].split('_')[0]: b['xyz'] for b in hw['servo_bodies']
                if b['link'] in ('femur_*', 'tibla_*')}
    for leg in LEGS:
        for part in ('coxa', 'femur', 'tibla'):
            link = links[f'{part}_{leg}']
            cad_m, com, tensor = read_inertial(link)
            new_m = hw['leg_parts'][part] * k
            parts = [(new_m, com, tensor * new_m / cad_m)]
            if part in servo_at:
                add_servo(parts, hw['joint_servo']['leg'], servo_at[part])
            write_inertial(link, *combine(parts))

    # 6. arm: CAD links + servos, scaled together to the measured arm mass
    arm_servo_bodies = [b for b in hw['servo_bodies'] if b.get('arm')]
    cad_arm = sum(read_inertial(links[n])[0] for n in hw['arm_links'])
    servo_arm = sum(servos[b['servo']]['mass'] for b in arm_servo_bodies)
    s = hw['arm_total'] / (cad_arm + servo_arm)
    for name in hw['arm_links']:
        mass, com, tensor = read_inertial(links[name])
        parts = [(mass * s, com, tensor * s)]
        for b in arm_servo_bodies:
            if b['link'] == name:
                add_servo(parts, b['servo'], b['xyz'], s)
        write_inertial(links[name], *combine(parts))

    # base_link: CAD body plate + coxa servos + joint1 servo + payload + the rest
    base = links['base_link']
    mass, com, tensor = read_inertial(base)
    parts = [(mass, com, tensor)]
    for b in hw['servo_bodies']:
        if b['link'] == 'base_link':
            add_servo(parts, b['servo'], b['xyz'], s if b.get('arm') else 1.0)
    for p in hw['payload'].values():
        parts.append((p['mass'], np.array(p['xyz'], float), box_inertia(p['mass'], p['size'])))
    write_inertial(base, *combine(parts))
    rest = hw['total_mass'] - total_mass(root)
    if rest <= 0:
        sys.exit(f'parts already exceed the measured total by {-rest:.3f} kg')
    mass, com, tensor = read_inertial(base)
    write_inertial(base, *combine([(mass, com, tensor),
                                   (rest, com.copy(), box_inertia(rest, hw['body_box']))]))

    # 7. joint effort / velocity from the servo spec (stall torque as the URDF limit)
    for name, joint in joints.items():
        limit = joint.find('limit')
        if limit is None or joint.get('type') == 'fixed':
            continue
        model = (hw['joint_servo']['leg'] if name.split('_')[0] in ('coxa', 'femur', 'tibla')
                 else hw['joint_servo'].get(name, hw['joint_servo']['r_joint']))
        limit.set('effort', f"{servos[model]['stall']}")
        limit.set('velocity', f"{servos[model]['velocity']}")
    return rest


# ── 3. walking model ──────────────────────────────────────────────────────
def fix_joint(joint, angle):
    t = origin_matrix(joint.find('origin'))
    axis = joint.find('axis')
    if axis is not None:
        r = np.eye(4)
        r[:3, :3] = axis_rotation(vec(axis.get('xyz')), angle)
        t = t @ r
    set_origin(joint, t)
    joint.set('type', 'fixed')
    for tag in ('axis', 'limit', 'dynamics', 'mimic', 'safety_controller', 'calibration'):
        for e in joint.findall(tag):
            joint.remove(e)


def merge_into_parent(m, joint):
    """Fold the child link of a fixed joint into its parent link."""
    root = m.root
    parent = m.links[joint.find('parent').get('link')]
    child = m.links[joint.find('child').get('link')]
    t = origin_matrix(joint.find('origin'))
    r = t[:3, :3]
    cm, cc, ci = read_inertial(child)
    pm, pc, pi = read_inertial(parent)
    if cm > 0:
        parts = [(cm, r @ cc + t[:3, 3], r @ ci @ r.T)]
        if pm > 0:
            parts.append((pm, pc, pi))
        write_inertial(parent, *combine(parts))
    for tag in ('visual', 'collision'):
        for e in child.findall(tag):
            set_origin(e, t @ origin_matrix(e.find('origin')))
            parent.append(e)
    for j in root.findall('joint'):
        if j.find('parent').get('link') == child.get('name'):
            j.find('parent').set('link', parent.get('name'))
            set_origin(j, t @ origin_matrix(j.find('origin')))
    root.remove(joint)
    root.remove(child)


def build_walk(reference, hw):
    root = copy.deepcopy(reference)
    m = Model(root)
    # root at base_link: drop the massless base_footprint (donghee robot.prepare_urdf)
    root.remove(m.joints['base_joint'])
    root.remove(m.links['base_footprint'])
    # arm and gripper fixed in the walking pose
    angles = {n: (p - 500) * PULSE_RAD for n, p in hw['arm_walk_pulses'].items()}
    for joint in list(root.findall('joint')):
        name = joint.get('name')
        mimic = joint.find('mimic')
        if name in angles:
            fix_joint(joint, angles[name])
        elif mimic is not None:
            fix_joint(joint, float(mimic.get('multiplier', 1)) * angles[mimic.get('joint')])
    # merge every fixed child into its parent, except the feet
    while True:
        fixed = [j for j in root.findall('joint') if j.get('type') == 'fixed'
                 and j.find('child').get('link') not in FEET]
        if not fixed:
            break
        merge_into_parent(m, fixed[0])
    return root, angles


def build_site(reference, hw):
    """the walking model with the arm free: gripper fixed in its walking pose, joint1..5 revolute"""
    root = copy.deepcopy(reference)
    m = Model(root)
    root.remove(m.joints['base_joint'])
    root.remove(m.links['base_footprint'])
    angles = {n: (p - 500) * PULSE_RAD for n, p in hw['arm_walk_pulses'].items()}
    for joint in list(root.findall('joint')):
        name = joint.get('name')
        mimic = joint.find('mimic')
        if name == 'r_joint':
            fix_joint(joint, angles[name])
        elif mimic is not None:
            fix_joint(joint, float(mimic.get('multiplier', 1)) * angles[mimic.get('joint')])
    while True:
        fixed = [j for j in root.findall('joint') if j.get('type') == 'fixed'
                 and j.find('child').get('link') not in FEET]
        if not fixed:
            break
        merge_into_parent(m, fixed[0])
    return root


# ── 4. checks and output ──────────────────────────────────────────────────
def foot_heights(root, stance):
    m = Model(root)
    zs = []
    for leg in LEGS:
        link, t = f'end_{leg}', np.eye(4)
        while link != 'base_link':
            j = m.child_joint(link)
            jt = origin_matrix(j.find('origin'))
            if j.get('type') == 'revolute':
                rot = np.eye(4)
                rot[:3, :3] = axis_rotation(vec(j.find('axis').get('xyz')), stance.get(j.get('name'), 0.0))
                jt = jt @ rot
            t = jt @ t
            link = j.find('parent').get('link')
        zs.append(t[2, 3])
    return zs


def write(root, path, header):
    ET.indent(root, space='  ')
    text = ET.tostring(root, encoding='unicode')
    path.write_text(f'<?xml version="1.0"?>\n<!-- {header} -->\n{text}\n')


def official_commit():
    try:
        return subprocess.run(['git', '-C', str(OFFICIAL), 'rev-parse', '--short', 'HEAD'],
                              check=True, capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unknown'


def main():
    if not OFFICIAL.exists():
        sys.exit(f'{OFFICIAL} missing: run ./rospider deps on the host')
    if shutil.which('xacro') is None:
        sys.exit('xacro not found: run in the ROS container')
    hw = yaml.safe_load((PKG / 'config/hardware.yaml').read_text())
    commit = official_commit()
    reference = expand_official()
    cad_total = total_mass(reference)
    rest = build_reference(reference, hw)
    walk, angles = build_walk(reference, hw)
    site = build_site(reference, hw)

    for name, root in (('reference', reference), ('walk', walk), ('site', site)):
        total = total_mass(root)
        assert abs(total - hw['total_mass']) < 1e-6, (name, total)
    zs = foot_heights(walk, hw['stance'])
    bodies = [link.get('name') for link in walk.findall('link')]
    src = f'{OFFICIAL_REPO} @ {commit}, built by src/rsp_description/scripts/build_models.py. Do not edit.'
    write(reference, PKG / 'urdf/rospider.urdf', f'Reference model from {src}')
    write(walk, PKG / 'urdf/rospider_walk.urdf', f'Walking model (arm fixed) from {src}')
    write(site, PKG / 'urdf/rospider_site.urdf', f'Site model (arm free, gripper fixed) from {src}')
    print(f'site model: {len(site.findall("link"))} bodies, revolute: '
          + ' '.join(j.get('name') for j in site.findall('joint') if j.get('type') == 'revolute'))

    print(f'official {OFFICIAL_REPO} @ {commit}: CAD total {cad_total:.4f} kg')
    print(f'total {hw["total_mass"]:.3f} kg; unmeasured rest in base_link {rest * 1000:.0f} g')
    print('arm walk pose [rad]: ' + ', '.join(f'{k} {v:+.4f}' for k, v in angles.items()))
    print(f'walk model: {len(bodies)} bodies, {sum(1 for j in walk.findall("joint") if j.get("type") == "revolute")} revolute')
    print('  ' + ' '.join(bodies))
    mass, com, _ = read_inertial(Model(walk).links['base_link'])
    print(f'  base_link {mass:.4f} kg, com {np.round(com, 4).tolist()}')
    print(f'stance foot centre below base_link: {np.round(np.array(zs) * 1000, 1).tolist()} mm '
          f'-> base_link {(-np.mean(zs) + hw["foot_radius"]) * 1000:.1f} mm above ground')


if __name__ == '__main__':
    main()
