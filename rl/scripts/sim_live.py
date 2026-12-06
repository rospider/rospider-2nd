#!/usr/bin/env python3
"""The simulator end of the live link to ROS (docs/design/nav-plan.md): one robot in the walled
room of rsp_rl/tasks/room.py, walking with a policy on the velocity command that arrives from ROS.

  ./rospider rl rl/scripts/sim_live.py --ckpt <container path .pt> [--task Rsp-Scratch-v2] \
      [--out <container .npz>] [--video <container .mp4>] [--max_secs 900]

Runs in real time when it can (one policy tick per step_dt of wall clock); with video recording
and --real it runs about 11 % slow. The ROS side therefore runs on simulator time (sim_bridge
publishes /clock).

  sends to 127.0.0.1:47001 (UDP):
     every tick  b"RSP1" + uint32 tick + float64 sim time + float32[]:
       joint targets sent (n), true joint angles (n), gait phase (1), command applied vx vy wz (3),
       true position rel. to the env origin (3), true yaw (1), then per IMU sample of this tick
       8 values: age [s before the end of the tick], gyro in the body (3), orientation w x y z (4)
     per lidar turn  b"RSPS" + float32 age of the last beam, time between beams, time of a turn,
       then the ranges in counter-clockwise order (inf = no return, nan = cut out)
     every tick  b"RSPT" + uint32 tick + float64 sim time + float32[]: joint torque [N m] of the actuator
       model (Isaac Lab applied_torque: PD estimate, clipped to the effort limit), legs in action order,
       then the arm joints (arm_names); for the dashboard's motor map (rsp_dashboard, 12/04)
     every 50 ticks  b"RSPH" + JSON: dt, joint names, lidar position and range, room, start, real
  receives on 127.0.0.1:47002:
     b"RSPC" + float32 vx, vy, wz + uint8 flag (1 = stop the simulator and write the files)
  No command for 0.5 s -> the command is zero (the robot stands).

--real: the sensors as measured on the robot (docs/experiments/2026-11-17-robot-readonly-measurement.md,
docs/design/sensors.md 5), sampled at every physics step (5 ms) inside the policy tick:
  lidar  turns clockwise at 9.94 Hz, 501 beams a turn, every beam at its own time (5 ms steps);
         the array is counter-clockwise, so beam 0 is the last one taken, and the time sent is
         that of the last beam (what ldlidar_stl_ros2 does); the rear 120 deg (120-240 deg) is
         cut out as NaN (arm and body in the way); range noise 10 mm, 2 % of the beams lost,
         the beam plane tilted --lidar_tilt [1 deg] (the datasheet allows 0-2 deg)
  IMU    46 Hz, gyro noise 0.001 rad/s per sample; the orientation is the true one
  policy observation noise as in training
Without --real: one lidar turn and one IMU sample per tick, all taken at the end of the tick.

Ends on the stop flag, at --max_secs, or when nothing has been received for --idle_secs after
the first command. --out: the truth per tick (t, pos, yaw, cmd). --video: a view from above.
"""
import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", default="Rsp-Scratch-v2")
parser.add_argument("--out", default="")
parser.add_argument("--video", default="")
parser.add_argument("--video_every", type=int, default=3, help="one frame every this many ticks")
parser.add_argument("--max_secs", type=float, default=900.0)
parser.add_argument("--idle_secs", type=float, default=60.0)
parser.add_argument("--range_noise", type=float, default=0.01)
parser.add_argument("--real", action="store_true", help="sensors as measured on the robot (see above)")
parser.add_argument("--instant_lidar", action="store_true", help="with --real: the whole turn at the end of the tick (to tell effects apart)")
parser.add_argument("--debug_spin", type=float, default=0.0,
                    help="no ROS: turn in place at this rate [rad/s] for 25 s and print how far each rolling scan is "
                         "turned against a scan taken at the instant of its last beam (LIDARCHK lines)")
parser.add_argument("--climb_test", type=int, default=0,
                    help="no ROS, not in real time: this many climbs of the room's stairs from the --start pose, "
                         "forward at --climb_speed with a heading hold on the TRUE yaw (stiffness 1.0, limit 0.3 rad/s, "
                         "USE 1 PER PROCESS with --seed: climbs after the first one of a process succeed about half as often "
                         "(11/24, cause not found; nav-plan 5.5). tools/climb_test.sh does that. "
                         "as in training). Prints one CLIMB line per trial and CLIMB_END. Needs RSP_ROOM_STAIRS=1")
parser.add_argument("--climb_speed", type=float, default=0.15)
parser.add_argument("--climb_lag", type=float, default=0.0, help="climb_test: the hold sees the yaw this many seconds late")
parser.add_argument("--climb_hz", type=float, default=0.0, help="climb_test: the hold's command is renewed at this rate (0 = every tick)")
parser.add_argument("--climb_stand", type=float, default=2.0, help="climb_test: seconds of standing before the walk")
parser.add_argument("--seed", type=int, default=7, help="simulation seed (observation noise, events); the same seed repeats a climb_test exactly")
parser.add_argument("--imu_hz", type=float, default=46.0)
parser.add_argument("--lidar_tilt", type=float, default=1.0)
parser.add_argument("--start", default="0,0,0", help="start pose relative to room.START: dx,dy [m], yaw [deg][, dz m]")
parser.add_argument("--port_out", type=int, default=47001)
parser.add_argument("--port_in", type=int, default=47002)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
# RSP_GUI=1: the Isaac window, the view following the robot (tools/sim_drive.sh, driving by keyboard);
# needs a display (DISPLAY on the host, ./rospider allows local X11). Otherwise headless.
GUI = os.environ.get("RSP_GUI") == "1"
args.headless = not GUI
ARM_CAM = os.environ.get("RSP_ARM_CAM") == "1"       # site-plan.md S4: arm camera to ROS over TCP, arm targets from ROS
if args.video or ARM_CAM:
    args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "third_party/rospider-rl/rl/source"), str(REPO / "rl/source/rsp_rl")]
import rospider_rl  # noqa: E402,F401
import rsp_rl.tasks  # noqa: E402,F401
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsp_rl.tasks import room  # noqa: E402
SITE_SCENE = os.environ.get("RSP_SCENE") == "site"     # the construction site set (site-plan.md) instead of the room
if SITE_SCENE:
    from rsp_rl.tasks import site as room  # noqa: E402,F811   same names as room.py

play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=1)
if os.environ.get("RSP_SITE_ROBOT") == "1":           # the model with the arm free (site-plan.md S2)
    from rsp_rl.tasks.site_robot import apply_site_robot  # noqa: E402
    apply_site_robot(cfg)
cfg.seed = args.seed
cfg.episode_length_s = args.max_secs + 60.0
cfg.events.push_robot = None
cfg.observations.policy.enable_corruption = args.real
for name in ("base_too_low", "base_contact", "bad_orientation", "off_course"):
    if getattr(cfg.terminations, name, None) is not None:
        setattr(cfg.terminations, name, None)
if getattr(cfg, "curriculum", None) is not None and getattr(cfg.curriculum, "terrain_levels", None) is not None:
    cfg.curriculum.terrain_levels = None
c = cfg.commands.base_velocity
c.resampling_time_range, c.heading_command, c.rel_standing_envs = (1e6, 1e6), False, 0.0
c.debug_vis = False
if hasattr(c, "rel_heading_envs"):
    c.rel_heading_envs = 0.0
if hasattr(c, "pursuit_fraction"):
    c.pursuit_fraction = 0.0
_sx, _sy, _syaw, _sz = ([float(v) for v in args.start.split(",")] + [0.0])[:4]
cfg.events.reset_base.params["pose_range"] = {"x": (_sx, _sx), "y": (_sy, _sy), "z": (_sz, _sz), "yaw": (math.radians(_syaw),) * 2}
corner = room.apply_room(cfg)
LIDAR_HZ, LIDAR_BEAMS, IMU_HZ = 9.94, 501, args.imu_hz
ROLL = args.real and not args.instant_lidar
if args.real:
    cfg.scene.lidar.pattern_cfg.horizontal_res = 360.0 / LIDAR_BEAMS
    a_ = math.radians(args.lidar_tilt) / 2
    cfg.scene.lidar.offset.rot = (math.cos(a_), 0.0, math.sin(a_), 0.0)
if args.video:                             # from above the middle of the room, the whole room in view
    cx, cy = corner[0] + room.ROOM[0] / 2, corner[1] + room.ROOM[1] / 2
    cfg.viewer.resolution = (1280, 720)
    cfg.viewer.origin_type, cfg.viewer.env_index = "env", 0
    _up = room.ROOM[1] - 4.0                  # the room with a full flight is longer
    cfg.viewer.eye, cfg.viewer.lookat = (cx, cy - 2.6 - _up, 6.2 + _up), (cx, cy - 0.1, 0.0)
if GUI and not args.video:                 # behind and above the robot, moving with it
    cfg.viewer.origin_type, cfg.viewer.asset_name, cfg.viewer.env_index = "asset_root", "robot", 0
    cfg.viewer.eye, cfg.viewer.lookat = (-1.1, -0.6, 0.8), (0.3, 0.0, 0.0)
CAM_W, CAM_H, CAM_HFOV, CAM_EVERY = 640, 400, 1.288, int(os.environ.get("RSP_CAM_EVERY", "4"))
if ARM_CAM:
    import isaaclab.sim as sim_utils  # noqa: E402
    from isaaclab.sensors import CameraCfg  # noqa: E402
    _F = 10.0
    # the URDF's depth_cam_frame on link4 (rospider.urdf: link4 -> depth_cam_frame), optical (x right, y down, z ahead)
    cfg.scene.arm_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/link4/arm_cam", update_period=0.0, height=CAM_H, width=CAM_W,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=_F, horizontal_aperture=2 * _F * math.tan(CAM_HFOV / 2), clipping_range=(0.02, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=(-0.04171, 0.0, 0.05932), rot=(0.70710678, 0.0, 0.0, -0.70710678), convention="ros"))
env = gym.make(play, cfg=cfg, render_mode="rgb_array" if args.video else None)
u = env.unwrapped
dev = u.device
if SITE_SCENE and (args.video or ARM_CAM or GUI):  # what the cameras see (materials, props, sky, the ArUco sign); the lidar mesh stays hidden
    env.reset()
    room.spawn_site_visuals(u.scene.env_origins[0].cpu().numpy() + np.array([corner[0], corner[1], 0.0]),
                            "/home/dev/rospider/data/outputs/site/tex")
robot = u.scene["robot"]
lidar = u.scene["lidar"]
act = u.action_manager.get_term("joint_pos")
LEG_IDS = torch.as_tensor(act._joint_ids, device=dev) if not isinstance(act._joint_ids, slice) else torch.arange(robot.num_joints, device=dev)
ARM_NAMES = [n for n in ("joint1", "joint2", "joint3", "joint4", "joint5") if n in robot.joint_names]
ARM_IDS = [robot.joint_names.index(n) for n in ARM_NAMES]
ARM_TARGET = robot.data.default_joint_pos[0, ARM_IDS].clone() if ARM_IDS else None
cam_sock, cam_next_try, cam_sent = None, 0.0, 0
# site-plan.md S6: the weld pass. ROS (sim_bridge, RSPW) says when the arc is on and when the legs hold
# (the policy's output is faded to 0 = the stance over HOLD_S and kept there; the robot's runner
# would stop the gait the same way). The arc and the bead are drawn by weld_fx (only a picture).
ARC, HOLD, hold_h, HOLD_S = False, False, 0.0, 1.0
WELD_VIEW = {"on": False}
fx = None
if SITE_SCENE and ARM_IDS and (ARM_CAM or args.video):
    from rsp_rl.tasks.weld_fx import WeldFx  # noqa: E402
    _o = u.scene.env_origins[0].cpu().numpy() + np.array([corner[0], corner[1], 0.0])
    _z = room.DECK_H + room.SEAM_H
    fx = WeldFx(_o + np.array([room.WELD_C[0] - room.SEAM_LEN / 2, room.SEAM_Y, _z]),
                _o + np.array([room.WELD_C[0] + room.SEAM_LEN / 2, room.SEAM_Y, _z]),
                np.array([0.0, -1.0, 1.0]), tool=[float(v) for v in os.environ.get("RSP_TOOL", "0.014,0,0.1271").split(",")])
    LINK5 = robot.find_bodies("link5")[0][0]
CAM_DUMP = os.environ.get("RSP_CAM_DUMP", "")
if CAM_DUMP:
    os.makedirs(CAM_DUMP, exist_ok=True)
if ARM_CAM:
    import cv2  # noqa: E402
    arm_cam = u.scene["arm_cam"]
    _fx = CAM_W / 2 / math.tan(CAM_HFOV / 2)
    CAM_META = {"w": CAM_W, "h": CAM_H, "fx": _fx, "fy": _fx, "cx": (CAM_W - 1) / 2, "cy": (CAM_H - 1) / 2}


def send_camera(t_sim):
    """one arm camera frame to the ROS node sim_camera (TCP 47011): JPEG colour + PNG uint16 mm depth"""
    global cam_sock, cam_next_try, cam_sent
    if cam_sock is None:
        if time.monotonic() < cam_next_try:
            return
        try:
            cam_sock = socket.create_connection(("127.0.0.1", 47011), timeout=0.2)
            cam_sock.settimeout(1.0)
            print("LIVE camera connected", flush=True)
        except OSError:
            cam_next_try = time.monotonic() + 2.0
            return
    rgb = arm_cam.data.output["rgb"][0, ..., :3].cpu().numpy()
    dep = arm_cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
    dep_mm = np.where(np.isfinite(dep) & (dep > 0) & (dep < 10.0), dep * 1000.0, 0).astype(np.uint16)
    okc, col = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    okd, dpt = cv2.imencode(".png", dep_mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    meta = json.dumps({**CAM_META, "t": t_sim}).encode()
    try:
        cam_sock.sendall(b"RSPI" + struct.pack("<3I", len(meta), len(col), len(dpt)) + meta + col.tobytes() + dpt.tobytes())
        cam_sent += 1
        if CAM_DUMP and cam_sent % 10 == 0:          # a look at what the arm camera sees (RSP_CAM_DUMP=<dir>)
            cv2.imwrite(os.path.join(CAM_DUMP, f"cam_{t_sim:07.2f}.jpg"), rgb[..., ::-1])
    except OSError:
        cam_sock.close()
        cam_sock, cam_next_try = None, time.monotonic() + 2.0
print("ROBOT", os.path.basename(str(cfg.scene.robot.spawn.usd_path)), "action joints", list(act._joint_names),
      "policy obs", u.observation_manager.group_obs_dim.get("policy"), flush=True)
term = u.command_manager.get_term("base_velocity")

sd = torch.load(args.ckpt, map_location=dev, weights_only=False)["model_state_dict"]
n_lin = sum(1 for k in sd if k.startswith("actor.") and k.endswith(".weight"))
layers = []
for i in range(n_lin):
    w = sd[f"actor.{2 * i}.weight"]
    lin = torch.nn.Linear(w.shape[1], w.shape[0]).to(dev)
    lin.weight.data.copy_(w)
    lin.bias.data.copy_(sd[f"actor.{2 * i}.bias"])
    layers += [lin] + ([torch.nn.ELU()] if i < n_lin - 1 else [])
mlp = torch.nn.Sequential(*layers).eval()
mu, sg = sd.get("actor_obs_normalizer._mean"), sd.get("actor_obs_normalizer._std")

rng = np.random.default_rng(7)
h_phys = u.step_dt / cfg.decimation
ang = None                                 # beam angles in the lidar frame, counter-clockwise, 0..2 pi
S = {"k": 0, "j": 0, "imu": [], "scans": [], "next_imu": 0.0, "buf": None, "u": 0.0}
# The IMU's orientation as the robot's IMU filter gives it (site-plan.md S3): roll and pitch from gravity
# (the true ones), yaw INTEGRATED from the noisy gyro with a residual bias (the robot's corrected gyro:
# z bias about 0, here N(0, RSP_IMU_YAW_BIAS [0.0003 rad/s]) per run). RSP_IMU_TRUE_YAW=1: the old way
# (the true orientation), which let the stairs heading hold read the true yaw.
IMU_TRUE_YAW = os.environ.get("RSP_IMU_TRUE_YAW") == "1"
IMU_BIAS_Z = float(np.random.default_rng(args.seed + 1000).normal(0.0, float(os.environ.get("RSP_IMU_YAW_BIAS", "0.0003"))))
if os.environ.get("RSP_IMU_YAW_BIAS_FIX"):              # an exact residual bias [rad/s] (sensitivity runs)
    IMU_BIAS_Z = float(os.environ["RSP_IMU_YAW_BIAS_FIX"])
print(f"IMU yaw model: bias {IMU_BIAS_Z:+.5f} rad/s, scale {float(os.environ.get('RSP_IMU_YAW_SCALE', '0')):+.3f}, "
      f"true yaw {os.environ.get('RSP_IMU_TRUE_YAW') == '1'}", flush=True)
IMU_YAW = {"yaw": None, "t": None}
rng_imu = np.random.default_rng(args.seed + 2000)
IMU_YAW_SCALE = float(os.environ.get("RSP_IMU_YAW_SCALE", "0"))


def _rpy(q):
    w, x, y, z = (float(v) for v in q)
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _imu_integrate(t, q_true, gyro_b, w_world=None):
    """every physics step (200 Hz), as an IMU chip integrates inside: yaw from the body rates (+ bias)"""
    roll, pitch, yaw_true = _rpy(q_true)
    if IMU_YAW["yaw"] is None:
        IMU_YAW["yaw"], IMU_YAW["t"] = yaw_true, t       # the filter starts where the robot stands (relative yaw anyway)
        return
    gx, gy, gz = (float(v) for v in gyro_b)
    yaw_rate = (math.sin(roll) * gy + math.cos(roll) * gz) / max(math.cos(pitch), 1e-3) + IMU_BIAS_Z     # Euler rate from body rates
    if os.environ.get("RSP_IMU_WZ") == "1" and w_world is not None:
        yaw_rate = float(w_world[2]) + IMU_BIAS_Z
    IMU_YAW["yaw"] += yaw_rate * (t - IMU_YAW["t"])
    IMU_YAW["t"] = t
    if os.environ.get("RSP_IMU_DEBUG") == "1" and int(t * 2) != int((t - 0.004) * 2):
        print(f"IMU_DEBUG t {t:6.2f} true {math.degrees(yaw_true):+8.2f} imu {math.degrees(math.atan2(math.sin(IMU_YAW['yaw']), math.cos(IMU_YAW['yaw']))):+8.2f}", flush=True)


IMU_RW = {"e": 0.0, "t": None}


def _imu_quat(t, q_true, gyro_b=None):
    """(w, x, y, z) as the robot's IMU filter gives it: true roll and pitch (gravity); the yaw drifts as a
    6-axis filter's does: true yaw + residual bias x time + a random walk (RSP_IMU_YAW_RW [0.0005 rad/sqrt s]).
    Integrating the simulator's own angular velocity was tried (_imu_integrate, RSP_IMU_INTEGRATE=1): it read
    1.6 % (body rates) to 4.5 % (world z) less than the true turn, cause not found (site-plan.md S3)."""
    if IMU_TRUE_YAW:
        return q_true
    roll, pitch, yaw_true = _rpy(q_true)
    if os.environ.get("RSP_IMU_INTEGRATE") == "1":
        if IMU_YAW["yaw"] is None:
            return q_true
        yaw = IMU_YAW["yaw"]
    else:
        if IMU_RW["t"] is None:
            IMU_RW["t"] = t
        dt_ = max(0.0, t - IMU_RW["t"])
        IMU_RW["e"] += IMU_BIAS_Z * dt_ + rng_imu.normal(0.0, float(os.environ.get("RSP_IMU_YAW_RW", "0.0005")) * math.sqrt(dt_))
        # scale-factor error (RSP_IMU_YAW_SCALE, e.g. 0.02 = the filter's yaw turns 2 % more than the body;
        # default 0): every turn adds that share of itself to the error (sensitivity runs, site-plan.md S3)
        if IMU_RW.get("prev") is not None:
            IMU_RW["e"] += IMU_YAW_SCALE * math.atan2(math.sin(yaw_true - IMU_RW["prev"]), math.cos(yaw_true - IMU_RW["prev"]))
        IMU_RW["prev"] = yaw_true
        IMU_RW["t"] = t
        yaw = yaw_true + IMU_RW["e"]
    IMU_YAW["yaw"] = yaw
    cy_, sy_ = math.cos(yaw / 2), math.sin(yaw / 2)
    cr_, sr_ = math.cos(roll / 2), math.sin(roll / 2)
    cp_, sp_ = math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([cr_ * cp_ * cy_ + sr_ * sp_ * sy_, sr_ * cp_ * cy_ - cr_ * sp_ * sy_,
                     cr_ * sp_ * cy_ + sr_ * cp_ * sy_, cr_ * cp_ * sy_ - sr_ * sp_ * cy_])


def lidar_ranges():
    start = lidar.data.pos_w[0] + quat_apply(lidar.data.quat_w[0:1], lidar.ray_starts[0, 0:1])[0]
    r = (lidar.data.ray_hits_w[0] - start).norm(dim=-1).cpu().numpy()
    return np.where(np.isfinite(r) & (r < room.LIDAR_RANGE), r, np.inf)


def finish_scan(buf, t_end):
    r = buf + rng.normal(0.0, args.range_noise, buf.shape)
    if args.real:
        r[rng.random(r.shape) < 0.02] = np.inf
        r[(ang_sorted > math.radians(120.0)) & (ang_sorted < math.radians(240.0))] = np.nan
    S["scans"].append((t_end, r.astype(np.float32)))


def check_scan(buf, inst, t):
    """Best circular shift [deg] of the rolling scan against the instant one, front-left and front-right halves."""
    n = len(buf)
    out = []
    for name, sel in (("left", slice(5, n // 3)), ("right", slice(2 * n // 3, n - 5))):
        best = min(range(-40, 41), key=lambda sft: np.nanmean(np.abs(np.clip(np.roll(buf, sft)[sel], 0, 8) - np.clip(inst[sel], 0, 8))))
        out.append(f"{name} {best * 360.0 / n:+.2f}")
    wz = float(robot.data.root_ang_vel_b[0, 2])
    print(f"LIDARCHK t={t:.2f} wz={wz:+.2f} rad/s ({math.degrees(wz) * 0.1006:+.2f} deg per turn) shift deg: {' '.join(out)}", flush=True)


def sample():
    """Called after every physics step of a policy tick."""
    j = S["j"]
    S["j"] += 1
    if j >= cfg.decimation:
        return
    t = S["k"] * u.step_dt + (j + 1) * h_phys
    last = j == cfg.decimation - 1
    d = robot.data
    if not IMU_TRUE_YAW and os.environ.get("RSP_IMU_INTEGRATE") == "1":
        _imu_integrate(t, d.root_quat_w[0].cpu().numpy(), d.root_ang_vel_b[0].cpu().numpy(), d.root_ang_vel_w[0].cpu().numpy())
    if args.real:
        if t >= S["next_imu"]:
            S["next_imu"] = max(S["next_imu"] + 1.0 / IMU_HZ, t - 1.0 / IMU_HZ)
            g_ = d.root_ang_vel_b[0].cpu().numpy() + rng.normal(0.0, 0.001, 3)
            g_[2] += IMU_BIAS_Z
            S["imu"].append((t, g_, _imu_quat(t, d.root_quat_w[0].cpu().numpy(), g_ - np.array([0.0, 0.0, IMU_BIAS_Z]))))
    if ROLL:
        r = lidar_ranges()[order]
        u0, u1 = S["u"], (LIDAR_HZ * t) % 1.0      # share of the turn done; the head is at angle 2 pi (1 - u)
        if S["buf"] is None:
            S["buf"] = np.full(len(r), np.inf)
        if u1 >= u0:
            m = (turn > u0) & (turn <= u1)
            S["buf"][m] = r[m]
        else:                                       # the turn ended inside this step
            m = turn > u0
            S["buf"][m] = r[m]
            finish_scan(S["buf"], t)
            if args.debug_spin:
                check_scan(S["buf"], r, t)
            S["buf"] = np.full(len(r), np.inf)
            m = turn <= u1
            S["buf"][m] = r[m]
        S["u"] = u1
    elif last:
        finish_scan(lidar_ranges()[order], t)
    if not args.real and last:
        g_ = d.root_ang_vel_b[0].cpu().numpy()
        S["imu"].append((t, g_, _imu_quat(t, d.root_quat_w[0].cpu().numpy(), g_)))


_scene_update = u.scene.update


def _update(dt):
    _scene_update(dt)
    if ang is not None:
        sample()


u.scene.update = _update

tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
rx.bind(("127.0.0.1", args.port_in))
rx.setblocking(False)
DEST = ("127.0.0.1", args.port_out)

term.vel_command_b[:] = 0.0
obs = env.reset()[0]["policy"]
dt = u.step_dt
dirs = lidar.ray_directions[0]
a_all = torch.atan2(dirs[:, 1], dirs[:, 0]).cpu().numpy() % (2 * math.pi)
order = np.argsort(a_all)
order = order[np.concatenate([[True], np.diff(a_all[order]) > 1e-6])]      # 0 and 360 deg are the same beam
ang_sorted = a_all[order]
turn = 1.0 - ang_sorted / (2 * math.pi)     # when in a turn the clockwise head passes each beam
ang = ang_sorted
print(f"LIVE lidar {len(order)} beams, {ang_sorted[0]:.4f}..{ang_sorted[-1]:.4f} rad, real {args.real}", flush=True)
hello = json.dumps({
    "dt": dt, "joint_names": list(act._joint_names), "arm_names": ARM_NAMES, "lidar_pos": list(room.LIDAR_POS), "lidar_range": room.LIDAR_RANGE,
    "beams": int(len(order)), "lidar_hz": LIDAR_HZ if args.real else 1.0 / dt, "room": list(room.ROOM), "start": list(room.START),
    "boxes": [list(b) for b in room.BOXES], "real": bool(args.real), "task": play, "ckpt": os.path.basename(args.ckpt)}).encode()
if args.climb_test:
    # Climbs only, to count how often the policy gets up THESE stairs under one condition
    # (docs/design/nav-plan.md 5.5). The command is what the ROS side sends on a stairs segment,
    # computed here from the true yaw, optionally late and at a lower rate.
    top = room.STEPS * room.RISER
    yaw0 = math.radians(([float(v) for v in args.start.split(",")] + [0.0])[2])
    n_ok, rows = 0, []
    for trial in range(args.climb_test):
        obs = env.reset()[0]["policy"]
        z0 = float(robot.data.root_pos_w[0, 2])
        hist, wz, result, kk, t_first = [], 0.0, "timeout", 0, None
        limit = int((args.climb_stand + 25.0 + 4.0 * (room.STEPS * room.TREAD + 1.2) / args.climb_speed) / dt)
        while kk < limit:
            d = robot.data
            yaw = float(d.heading_w[0])
            hist.append(yaw)
            walking = kk * dt >= args.climb_stand
            if walking and (args.climb_hz <= 0 or kk % max(1, round(1.0 / (args.climb_hz * dt))) == 0):
                seen = hist[max(0, len(hist) - 1 - round(args.climb_lag / dt))]
                err = math.atan2(math.sin(yaw0 - seen), math.cos(yaw0 - seen))
                wz = max(-0.3, min(0.3, 1.0 * err))
            term.vel_command_b[:] = torch.tensor([[args.climb_speed if walking else 0.0, 0.0, wz if walking else 0.0]], device=dev)
            with torch.no_grad():
                a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2))
            S["k"], S["j"], S["imu"], S["scans"] = kk, 0, [], []
            o, _, term_, trunc_, _ = env.step(a)
            obs = o["policy"]
            kk += 1
            z = float(d.root_pos_w[0, 2]) - z0
            g = d.projected_gravity_b[0]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))
            off = abs(math.degrees(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))))
            if t_first is None and z > 0.05:
                t_first = kk * dt
            if bool(term_[0]) or bool(trunc_[0]) or tilt > 60.0:
                result = "fell"
                break
            if off > 70.0:
                result = "turned"
                break
            if z > top - 0.04 and tilt < 8.0:
                result = "up"
                break
        n_ok += result == "up"
        print(f"CLIMB {trial + 1}: {result} after {kk * dt:.1f} s, height {z:+.2f} m of {top:.2f}, heading off {off:.0f} deg, tilt {tilt:.0f} deg", flush=True)
    print(f"CLIMB_END {n_ok}/{args.climb_test} up; {os.path.basename(args.ckpt)} steps {room.STEPS} x {room.RISER} m, speed {args.climb_speed}, "
          f"real {args.real}, lag {args.climb_lag} s, hold rate {args.climb_hz} Hz, stand {args.climb_stand} s", flush=True)
    os._exit(0)
log = {k: [] for k in ("t", "pos", "yaw", "cmd", "wall")}
cmd = np.zeros(3, dtype=np.float32)
last_cmd_wall, first_cmd, stop = None, False, False
writer = None
k, late, resets = 0, 0, 0
t0 = t_start = time.monotonic()
print(f"LIVE {play} {os.path.basename(args.ckpt)}: tick {dt * 1000:.1f} ms, sending to {DEST}, commands on {args.port_in}", flush=True)
while k * dt < args.max_secs and not stop:
    while True:                            # the newest command wins
        try:
            data = rx.recv(64)
        except BlockingIOError:
            break
        if data[:4] == b"RSPC" and len(data) >= 17:
            vx, vy, wz, flag = struct.unpack("<3fB", data[4:17])
            cmd[:] = (vx, vy, wz)
            last_cmd_wall, first_cmd = time.monotonic(), True
            stop = stop or flag == 1
        elif data[:4] == b"RSPW" and len(data) >= 5:
            ARC, HOLD = bool(data[4] & 1), bool(data[4] & 2)
            WELD_VIEW["rspw"] = time.monotonic()
        elif data[:4] == b"RSPA" and ARM_IDS and len(data) >= 4 + 4 * len(ARM_IDS):
            ARM_TARGET = torch.tensor(struct.unpack(f"<{len(ARM_IDS)}f", data[4:4 + 4 * len(ARM_IDS)]), device=dev)
    now = time.monotonic()
    if last_cmd_wall is None or now - last_cmd_wall > 0.5:
        cmd[:] = 0.0
    if args.debug_spin:
        cmd[:] = (0.0, 0.0, args.debug_spin if k * dt > 3.0 else 0.0)
        stop = k * dt > 25.0
    if first_cmd and now - last_cmd_wall > args.idle_secs:
        print("LIVE no command for the idle time: stopping", flush=True)
        break
    if (ARC or HOLD) and time.monotonic() - WELD_VIEW.get("rspw", 0.0) > 3.0:   # sim_bridge sends them every 0.5 s
        ARC, HOLD = False, False
    if HOLD:
        cmd[:] = 0.0
    term.vel_command_b[:] = torch.tensor(cmd[None, :], device=dev)
    with torch.no_grad():
        a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2))
    hold_h = min(1.0, hold_h + dt / HOLD_S) if HOLD else max(0.0, hold_h - dt / HOLD_S)
    if hold_h > 0.0:
        a = a * (1.0 - hold_h)
    S["k"], S["j"], S["imu"], S["scans"] = k, 0, [], []
    if ARM_IDS:
        robot.set_joint_position_target(ARM_TARGET[None, :], joint_ids=ARM_IDS)
    o, _, term_, trunc_, _ = env.step(a)
    if ARM_CAM and k % CAM_EVERY == 0:
        send_camera((k + 1) * dt)
    obs = o["policy"]
    resets += int(bool(term_[0]) or bool(trunc_[0]))
    d = robot.data
    if fx is not None:
        was = fx.arc_was
        fx.update((k + 1) * dt, dt, d.body_pos_w[0, LINK5].cpu().numpy(), d.body_quat_w[0, LINK5].cpu().numpy(), ARC)
        if k % 4 == 0:
            fx.cool((k + 1) * dt)
        if was and not ARC:
            print(f"WELD_FX t={(k + 1) * dt:.1f} s: {fx.summary()}", flush=True)
    pos = (d.root_pos_w[0] - u.scene.env_origins[0]).cpu().numpy()
    yaw = float(d.heading_w[0])
    t_end = (k + 1) * dt
    imu = [np.concatenate([[t_end - t], g, q]) for t, g, q in S["imu"]]
    vec = np.concatenate([
        getattr(act, "sent", act.processed_actions)[0].detach().cpu().numpy(), d.joint_pos[0, LEG_IDS].cpu().numpy(),
        np.ravel(act.phase[0].detach().cpu().numpy())[:1] if hasattr(act, "phase") else np.zeros(1),
        cmd, pos, [yaw]] + imu).astype(np.float32)
    tx.sendto(b"RSP1" + struct.pack("<Id", k, k * dt) + vec.tobytes(), DEST)
    if ARM_IDS:
        tx.sendto(b"RSPJ" + struct.pack("<Id", k, k * dt) + d.joint_pos[0, ARM_IDS].cpu().numpy().astype(np.float32).tobytes(), DEST)
    tq = d.applied_torque[0, LEG_IDS]
    if ARM_IDS:
        tq = torch.cat([tq, d.applied_torque[0, ARM_IDS]])
    tx.sendto(b"RSPT" + struct.pack("<Id", k, k * dt) + tq.cpu().numpy().astype(np.float32).tobytes(), DEST)
    for t_scan, r in S["scans"]:
        n_b = len(r)
        inc = 1.0 / (LIDAR_HZ * n_b) if ROLL else 0.0
        tx.sendto(b"RSPS" + struct.pack("<3f", t_end - t_scan, inc, 1.0 / LIDAR_HZ if ROLL else dt) + r.tobytes(), DEST)
    if k % 50 == 0:
        tx.sendto(b"RSPH" + hello, DEST)
    log["t"].append(k * dt)
    log["pos"].append(pos.copy())
    log["yaw"].append(yaw)
    log["cmd"].append(cmd.copy())
    log["wall"].append(now - t_start)
    if args.video and fx is not None:      # the weld seen from close by while the legs hold (site-plan.md S6)
        want = hold_h > 0.5
        vc = getattr(u, "viewport_camera_controller", None)
        if want != WELD_VIEW["on"] and vc is not None:
            if want:
                m_ = np.array([corner[0] + room.WELD_C[0], corner[1] + room.SEAM_Y, room.DECK_H + room.SEAM_H])
                # from the robot's LEFT, in front of the wall and above it: the corner and the tool. (The right side
                # has the ArUco sign at +0.42 m: s7_full2's view was the back of the sign.)
                vc.update_view_location(tuple(m_ + np.array([-0.38, -0.22, 0.26])), tuple(m_ + np.array([0.0, -0.03, 0.0])))
            else:
                vc.update_view_location(tuple(cfg.viewer.eye), tuple(cfg.viewer.lookat))
            WELD_VIEW["on"] = want
    if args.video and k % args.video_every == 0:
        frame = env.render()
        if ARM_CAM:                        # what the arm camera sees, in the corner
            ins = arm_cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
            fh, fw = frame.shape[:2]
            iw = fw // 4
            ih = iw * CAM_H // CAM_W
            frame = frame.copy()
            frame[fh - ih - 8:fh - 8, fw - iw - 8:fw - 8, :3] = cv2.resize(ins, (iw, ih))
        if writer is None:
            import imageio_ffmpeg
            h, w_ = frame.shape[:2]
            os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
            writer = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{w_}x{h}", "-r", f"{1 / (dt * args.video_every):.3f}", "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "24", args.video], stdin=subprocess.PIPE)
        writer.stdin.write(frame[..., :3].tobytes())
    k += 1
    if k % 360 == 0:
        print(f"LIVE t={k * dt:6.1f} s wall {time.monotonic() - t_start:6.1f} s late ticks {late} pos {pos[0]:+.2f} {pos[1]:+.2f} "
              f"yaw {math.degrees(yaw):+.0f} cmd {cmd[0]:+.2f} {cmd[1]:+.2f} {cmd[2]:+.2f} resets {resets}", flush=True)
    wait = t0 + k * dt - time.monotonic()  # real time: the next tick starts k * dt after the first
    if wait > 0:
        time.sleep(wait)
    else:
        late += 1
        if wait < -1.0:                    # fell far behind (a stall): do not try to catch up
            t0 -= wait
if writer is not None:
    writer.stdin.close()
    writer.wait()
if args.out:
    np.savez_compressed(args.out, dt=dt, corner=np.array(corner), room=np.array(room.ROOM), boxes=np.array(room.BOXES),
                        start=np.array(room.START), resets=resets, late=late,
                        **{n: np.array(v) for n, v in log.items()})
print(f"LIVE_END ticks {k} sim {k * dt:.1f} s wall {time.monotonic() - t_start:.1f} s late ticks {late} resets {resets} out {args.out}", flush=True)
os._exit(0)
