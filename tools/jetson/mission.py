#!/usr/bin/env python3
"""One mission run on the real robot: S -> stairs -> climb -> turn to the jig -> weld -> turn back (-> descend).

    python3 mission.py [--from STEP] [--to STEP] [--only STEP] [--yes] [--dry-run] [--deploy DIR] [--url URL]

Runs on the Jetson host, next to the running rsp container (dashboard on --url, ROS_DOMAIN_ID 10):
    source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10
    python3 tools/jetson/mission.py --only nav          # first time: one step at a time
    python3 tools/jetson/mission.py --from nav --to weld

Steps (docs/integration/mission-1221.md says which repo/file does what):
  nav        docker exec rsp python3 /maps/go_stairs.py [--init x,y,deg]   (choi, rospider-rl mapping/real_1221/tools)
  climb      python3 tools/jetson/climb_stairs.py --speed .. --yes          (ours)
  turn_top   python3 tools/jetson/choi_ros.py --script turn_run.py -- --deg=<--top-deg> --armed  (choi turn_run.py)
  weld       python3 tools/jetson/choi_ros.py --script weld_run.py -- <--weld-args>               (choi weld_run.py)
  turn_back  same as turn_top with the opposite angle
  descend    climb_stairs.py --down       (off unless --descend; not tried on the robot)
  nav_end    not written yet (placeholder, does nothing)

Between steps it reads the dashboard's /state: the legs must be in 기본자세 (ctl.mode == "stand") and the
battery at least --min-volt (11.1 V; at 10.9 V the board stopped answering on 12/21). A step that exits
non-zero stops the run and prints the --from to resume with. Without --yes it waits for Enter before each step.
Each step's output goes to ~/rsp_ws/run/mission_<time>/<n>_<step>.log, and summary.json is rewritten after
every step. --dry-run prints the commands only (no /state, no logs), and works without the other scripts.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["nav", "climb", "turn_top", "weld", "turn_back", "descend", "nav_end"]
# README_weld.md 0절 (12/21 실물, 판 203·241 mm) + --stay-standing (선 채로 끝내야 turn_back 이 이어받음)
WELD_ARGS = ("--policy policy/weld_A.npz --ik-only --no-correct --backlash auto --cut-mm 150,-90 --stance low "
             "--armed --align auto --align-tol-mm 6 --marker-dict DICT_APRILTAG_36h11 --marker-mm 35 "
             "--markers 2:100:50,3:-100:50 --base-height 0.135 --stay-standing")


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="steps: " + ", ".join(STEPS))
    ap.add_argument("--from", dest="frm", choices=STEPS, default="nav", help="first step (default nav)")
    ap.add_argument("--to", choices=STEPS, default="nav_end", help="last step (default nav_end)")
    ap.add_argument("--only", choices=STEPS, help="run this one step only (overrides --from/--to)")
    ap.add_argument("--yes", action="store_true", help="no Enter before each step (passes --yes to climb/turn too)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--deploy", default=os.path.expanduser("~/deploy"), help="choi's rl/deploy copy (default ~/deploy)")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="dashboard")
    ap.add_argument("--init", default="", help="nav: known start pose x,y,deg on the map (empty = find with lidar)")
    ap.add_argument("--nav-args", default="", help="nav: more go_stairs.py arguments")
    ap.add_argument("--speed", type=float, default=0.07, help="climb/descend speed [m/s]")
    ap.add_argument("--climb-args", default="", help="more climb_stairs.py arguments (e.g. '--dist 2.6 --timeout 90')")
    ap.add_argument("--top-deg", type=float, default=-90.0,
                    help="turn_top angle, left +. Default -90: the jig is right of the top platform (going up), "
                         "mapping/real_1221/README.md 1. Use the angle from the map if you have it")
    ap.add_argument("--turn-args", default="", help="more turn_run.py arguments")
    ap.add_argument("--weld-args", default=WELD_ARGS, help="weld_run.py arguments (default: README_weld.md 0 + --stay-standing)")
    ap.add_argument("--descend", action="store_true", help="also run the descend step (off by default, untested)")
    ap.add_argument("--allow-busy", action="store_true", help="pass --allow-busy to choi_ros.py")
    ap.add_argument("--min-volt", type=float, default=11.1, help="stop below this battery voltage")
    ap.add_argument("--no-state-check", action="store_true", help="skip the /state checks between steps")
    ap.add_argument("--log-root", default=os.path.expanduser("~/rsp_ws/run"))
    return ap.parse_args()


def commands(a):
    """step -> argv list (None = placeholder / skipped)"""
    py = sys.executable or "python3"
    yes = ["--yes"] if a.yes else []
    choi = [py, os.path.join(HERE, "choi_ros.py"), "--deploy", a.deploy] + (["--allow-busy"] if a.allow_busy else [])
    climb = [py, os.path.join(HERE, "climb_stairs.py"), "--speed", str(a.speed), "--url", a.url] \
        + shlex.split(a.climb_args) + yes

    def turn(deg):
        return choi + ["--script", "turn_run.py", "--", f"--deg={deg:g}", "--armed"] + shlex.split(a.turn_args) + yes

    nav = ["docker", "exec"] + (["-it"] if sys.stdin.isatty() else ["-i"]) + ["rsp", "python3", "/maps/go_stairs.py"]
    nav += (["--init", a.init] if a.init else []) + shlex.split(a.nav_args) + yes
    return {
        "nav": nav,
        "climb": climb,
        "turn_top": turn(a.top_deg),
        # weld_run asks y before the laser goes on; that question stays (not given --yes)
        "weld": choi + ["--script", "weld_run.py", "--"] + shlex.split(a.weld_args),
        "turn_back": turn(-a.top_deg),
        "descend": (climb + ["--down"]) if a.descend else None,
        "nav_end": None,
    }


def get_state(url):
    with urllib.request.urlopen(url + "/state", timeout=3) as r:
        return json.loads(r.read() or b"{}")


def check_state(a):
    """None if fine, else why not"""
    try:
        s = get_state(a.url)
    except Exception as e:  # noqa: BLE001
        return f"/state 를 못 읽음: {e}"
    mode = (s.get("ctl") or {}).get("mode")
    v = (s.get("battery") or {}).get("v")
    print(f"  [state] mode={mode} battery={v} V")
    if v is None:
        return "배터리 값 없음 (보드가 응답을 멈췄을 수 있음: 로봇 전원을 껐다 켜기)"
    if v < a.min_volt:
        return f"배터리 {v} V < {a.min_volt} V: 충전 뒤 다시"
    if mode != "stand":
        return f"기본자세가 아님 (mode={mode}): 웹에서 기본자세를 누른 뒤 다시"
    return None


def run_logged(cmd, path):
    """run with the terminal's stdin, copy stdout+stderr to the screen and the log; returns the exit code"""
    with open(path, "wb") as f:
        f.write(("$ " + shlex.join(cmd) + "\n").encode())
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            while True:
                b = os.read(p.stdout.fileno(), 4096)  # chunks, so prompts without a newline show up
                if not b:
                    break
                sys.stdout.buffer.write(b)
                sys.stdout.flush()
                f.write(b)
        except KeyboardInterrupt:
            p.wait()
            return 130
        return p.wait()


def main():
    a = parse()
    if a.only:
        steps = [a.only]
    else:
        i, j = STEPS.index(a.frm), STEPS.index(a.to)
        if i > j:
            sys.exit(f"--from {a.frm} 가 --to {a.to} 보다 뒤")
        steps = STEPS[i:j + 1]
    cmds = commands(a)

    if a.dry_run:
        for n, st in enumerate(steps, 1):
            c = cmds[st]
            why = "(미구현: 자리만)" if st == "nav_end" else "(꺼짐: --descend 로 켬)" if c is None else ""
            print(f"[{n}] {st:9s} {why or shlex.join(c)}")
        print(f"(dry-run) 단계 사이 확인: {a.url}/state mode==stand, battery>={a.min_volt} V")
        return 0

    out = os.path.join(a.log_root, "mission_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    summary = {"started": time.time(), "argv": sys.argv, "steps": [], "result": "running"}

    def save(result):
        summary["result"] = result
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1, ensure_ascii=False)

    def stop(st, why):
        print(f"\n[중단] {st}: {why}\n  이어 하기: python3 {os.path.abspath(__file__)} --from {st}  (로그 {out})")
        save(f"stopped at {st}: {why}")
        return 1

    print(f"로그: {out}")
    for n, st in enumerate(steps, 1):
        c = cmds[st]
        rec = {"step": st, "cmd": c and shlex.join(c)}
        summary["steps"].append(rec)
        if c is None:
            rec["status"] = "skipped"
            print(f"\n[{n}] {st}: " + ("미구현, 건너뜀" if st == "nav_end" else "꺼짐 (--descend), 건너뜀"))
            save("running")
            continue
        if not a.no_state_check:
            why = check_state(a)
            rec["state_before"] = why or "ok"
            if why:
                return stop(st, why)
        print(f"\n[{n}] {st}: {shlex.join(c)}")
        if not a.yes:
            try:
                input("  Enter = 시작, Ctrl-C = 그만 ")
            except (KeyboardInterrupt, EOFError):
                return stop(st, "사람이 멈춤")
        t0 = time.time()
        rc = run_logged(c, os.path.join(out, f"{n}_{st}.log"))
        rec.update(rc=rc, seconds=round(time.time() - t0, 1))
        save("running")
        if rc != 0:
            return stop(st, f"종료 코드 {rc}")
    if not a.no_state_check:
        why = check_state(a)
        if why:
            print(f"[주의] 끝난 뒤 상태: {why}")
            summary["state_after"] = why
    save("ok")
    print(f"\n끝. 요약 {out}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
