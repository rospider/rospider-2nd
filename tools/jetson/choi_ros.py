#!/usr/bin/env python3
"""Run one of choi's board scripts (rospider-rl rl/deploy: weld_run.py, turn_run.py, ...) through rsp_hw.

    python3 choi_ros.py [--deploy DIR] [--allow-busy] [--dry-run] --script SCRIPT -- <SCRIPT arguments>

The exit code is the script's own. On the Jetson host, next to the running rsp container (host network,
ROS_DOMAIN_ID 10), robot standing in 기본자세 (not walking):
    source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10
    python3 choi_ros.py --deploy ~/deploy --script turn_run.py -- --deg 90 --armed --yes
    python3 choi_ros.py --deploy ~/deploy --script weld_run.py -- --policy policy/weld_A.npz --armed --stay-standing

The script runs unchanged (runpy, as __main__). Its board is swapped at runtime, nothing in rospider-rl is
edited:
  - unload.open_board -> RosBoard (rosboard.py; rsp_hw over ROS). turn_run.py and weld_run.py both open the
    board through unload.open_board, and the busy check lives in RosBoard (it listens to /servo_controller).
  - unload.port_holder -> "" : the scripts refuse to start while something holds /dev/rrc (fuser). Here rsp_hw
    holds it on purpose.
  - turn_run.py integrates the gyro z by polling get_imu() at ~300 Hz, expecting the SDK's 1-slot queue
    (a frame once, then None): RosBoard is opened with imu_queue=True for it. Frames are the board frame in
    g and deg/s like the SDK, so --accel-axes keeps its meaning.
  - rclpy.init / rclpy.shutdown: RosBoard already holds the ROS context, so a script's own init (turn_run
    --imu-topic, weld_run's camera) is skipped when ROS is up, and its shutdown is deferred to the end here
    (else turn_run's finally would cut ROS before it sits down / holds).
Torque: RosBoard only releases when all 18 legs are asked to let go, so turn_run's default --end stand
(stand and hold for weld_run) and weld_run --stay-standing end standing with torque held.
E-stop on the page, or another program commanding the servos, interrupts the script like Ctrl-C (turn_run
puts the lifted feet down and holds; afterwards nothing but "laser off" is sent).
"""
from __future__ import annotations

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DEPLOY = os.environ.get("WELD_DEPLOY", "/home/ubuntu/deploy")
IMU_QUEUE_SCRIPTS = {"turn_run.py", "turn360_stack.py"}     # poll get_imu() as a queue (gyro integration)


def _patch_rclpy(state):
    """keep one ROS context for RosBoard and the script: init only if not up, shutdown only at our end"""
    try:
        import rclpy
    except ImportError:
        return
    real_init, real_shutdown = rclpy.init, rclpy.shutdown

    def init(*a, **k):
        if rclpy.ok():
            return None
        return real_init(*a, **k)

    def shutdown(*a, **k):
        state["shutdown_wanted"] = True

    rclpy.init, rclpy.shutdown = init, shutdown
    state["real_shutdown"] = real_shutdown


def parse(argv):
    o = {"deploy": DEFAULT_DEPLOY, "allow_busy": False, "dry_run": False, "script": None}
    while argv and argv[0] != "--":
        a = argv.pop(0)
        if a == "--deploy":
            o["deploy"] = argv.pop(0)
        elif a == "--script":
            o["script"] = argv.pop(0)
        elif a == "--allow-busy":
            o["allow_busy"] = True
        elif a == "--dry-run":
            o["dry_run"] = True
        elif a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            print(f"unknown option {a} (script options go after --)")
            sys.exit(2)
    if argv and argv[0] == "--":
        argv.pop(0)
    o["args"] = argv
    return o


def run(script, args, deploy, allow_busy=False, dry_run=False):
    path = script if os.path.isabs(script) else os.path.join(deploy, script)
    if "--sim" in args:
        print("--sim needs no board: run the script directly")
        return 2
    if not os.path.isfile(path):
        print(f"[choi_ros] script not found: {path}")
        return 2
    name = os.path.basename(path)
    imu_queue = name in IMU_QUEUE_SCRIPTS
    if dry_run:
        print(f"[choi_ros] dry run: would run {path} {' '.join(args)} (cwd {deploy}) on RosBoard "
              f"(allow_busy={allow_busy}, imu_queue={imu_queue})")
        return 0
    sys.path.insert(0, os.path.dirname(path))
    sys.path.insert(0, deploy)
    sys.path.append(HERE)                       # rosboard.py; after the deploy dir so nothing there is shadowed
    os.chdir(deploy)
    from rosboard import RosBoard
    import unload as U
    try:
        from rsp_deploy import weld as W
        laser_id, laser_off = W.LASER["id"], W.LASER["off"]
    except Exception:
        laser_id = laser_off = None

    holder, state = {}, {}
    _patch_rclpy(state)

    def open_board(_device):
        try:
            holder["b"] = RosBoard(laser_id=laser_id, laser_off=laser_off, allow_busy=allow_busy,
                                   imu_queue=imu_queue, node_name="rsp_choi_board")
            return holder["b"], None
        except Exception as e:
            return None, f"ROS board: {e}"

    U.open_board = open_board
    U.port_holder = lambda _device: ""          # the board is rsp_hw's on purpose
    sys.argv = [path] + list(args)
    rc = 0
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        c = e.code
        rc = 0 if c is None else (c if isinstance(c, int) else 1)
        if not isinstance(c, (int, type(None))):
            print(c)
    finally:
        b = holder.get("b")
        if b is not None:
            b.close()
        rs = state.get("real_shutdown")
        if rs is not None:
            try:
                import rclpy
                if rclpy.ok():
                    rs()
            except Exception:
                pass
    return rc


def main():
    o = parse(sys.argv[1:])
    if not o["script"]:
        print("--script is required (e.g. --script turn_run.py)")
        return 2
    return run(o["script"], o["args"], o["deploy"], o["allow_busy"], o["dry_run"])


if __name__ == "__main__":
    sys.exit(main() or 0)
