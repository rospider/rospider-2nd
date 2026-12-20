#!/usr/bin/env python3
"""Run choi's weld_run.py (rospider-rl rl/deploy) through our board driver instead of opening /dev/rrc.

    python3 weld_ros.py [--deploy DIR] [--allow-busy] -- <weld_run.py arguments>

On the Jetson host, next to the running rsp container (host network, ROS_DOMAIN_ID 10), robot standing in
기본자세 (not walking):
    source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10
    python3 weld_ros.py --deploy ~/deploy -- --policy policy/weld_A.npz --ik-only ... --armed --stay-standing
Checked against rsp_hw on its fake board (tools/jetson/test/weld_ros_fake.sh): moves, reads (6 ms each),
IMU, all-off at the end of --sit-now, the busy refusal, and the page's e-stop freezing --sit-now midway.

weld_run.py opens the controller board itself, so until now the rsp container (whose rsp_hw holds the
board, and which also serves the web page) had to go down first. Here weld_run.py runs unchanged: its
board object is swapped for RosBoard, which speaks to rsp_hw over ROS. rsp_hw keeps the board the whole
time, so nothing is handed over and nothing goes limp in between, and the page stays up.

The board stand-in (RosBoard, its e-stop and busy refusal) lives in rosboard.py; the runtime swap in
choi_ros.py. This is choi_ros.py --script weld_run.py, kept for the old command line.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import choi_ros  # noqa: E402

DEFAULT_DEPLOY = choi_ros.DEFAULT_DEPLOY


def main():
    argv = sys.argv[1:]
    deploy, allow_busy = DEFAULT_DEPLOY, False
    while argv and argv[0] != "--":
        a = argv.pop(0)
        if a == "--deploy":
            deploy = argv.pop(0)
        elif a == "--allow-busy":
            allow_busy = True
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            print(f"unknown option {a} (weld_run options go after --)")
            return 2
    if argv and argv[0] == "--":
        argv.pop(0)
    if "--sim" in argv:
        print("--sim needs no board: run weld_run.py directly")
        return 2
    return choi_ros.run("weld_run.py", argv, deploy, allow_busy)


if __name__ == "__main__":
    sys.exit(main() or 0)
