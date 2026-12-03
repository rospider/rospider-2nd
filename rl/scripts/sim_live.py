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
args.headless = True
if args.video:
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

play = args.task if args.task.endswith("-Play") else args.task + "-Play"
cfg = parse_env_cfg(play, device="cuda:0", num_envs=1)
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
env = gym.make(play, cfg=cfg, render_mode="rgb_array" if args.video else None)
u = env.unwrapped
dev = u.device
robot = u.scene["robot"]
lidar = u.scene["lidar"]
act = u.action_manager.get_term("joint_pos")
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
    if args.real:
        if t >= S["next_imu"]:
            S["next_imu"] = max(S["next_imu"] + 1.0 / IMU_HZ, t - 1.0 / IMU_HZ)
            S["imu"].append((t, d.root_ang_vel_b[0].cpu().numpy() + rng.normal(0.0, 0.001, 3), d.root_quat_w[0].cpu().numpy()))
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
        S["imu"].append((t, d.root_ang_vel_b[0].cpu().numpy(), d.root_quat_w[0].cpu().numpy()))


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
    "dt": dt, "joint_names": list(robot.joint_names), "lidar_pos": list(room.LIDAR_POS), "lidar_range": room.LIDAR_RANGE,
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
    now = time.monotonic()
    if last_cmd_wall is None or now - last_cmd_wall > 0.5:
        cmd[:] = 0.0
    if args.debug_spin:
        cmd[:] = (0.0, 0.0, args.debug_spin if k * dt > 3.0 else 0.0)
        stop = k * dt > 25.0
    if first_cmd and now - last_cmd_wall > args.idle_secs:
        print("LIVE no command for the idle time: stopping", flush=True)
        break
    term.vel_command_b[:] = torch.tensor(cmd[None, :], device=dev)
    with torch.no_grad():
        a = mlp(obs if mu is None else (obs - mu) / (sg + 1e-2))
    S["k"], S["j"], S["imu"], S["scans"] = k, 0, [], []
    o, _, term_, trunc_, _ = env.step(a)
    obs = o["policy"]
    resets += int(bool(term_[0]) or bool(trunc_[0]))
    d = robot.data
    pos = (d.root_pos_w[0] - u.scene.env_origins[0]).cpu().numpy()
    yaw = float(d.heading_w[0])
    t_end = (k + 1) * dt
    imu = [np.concatenate([[t_end - t], g, q]) for t, g, q in S["imu"]]
    vec = np.concatenate([
        getattr(act, "sent", act.processed_actions)[0].detach().cpu().numpy(), d.joint_pos[0].cpu().numpy(),
        np.ravel(act.phase[0].detach().cpu().numpy())[:1] if hasattr(act, "phase") else np.zeros(1),
        cmd, pos, [yaw]] + imu).astype(np.float32)
    tx.sendto(b"RSP1" + struct.pack("<Id", k, k * dt) + vec.tobytes(), DEST)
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
    if args.video and k % args.video_every == 0:
        frame = env.render()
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
