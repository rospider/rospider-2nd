#!/usr/bin/env python3
"""rospider-rl train.py, unmodified, with this repository's tasks registered as well.

  ./rospider rl rl/scripts/train.py --task Rsp-Stairs-Directed-v0 --headless ...

All train.py arguments (including Hydra overrides) pass through unchanged.
"""
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RL = REPO / "third_party/rospider-rl/rl"
sys.path[:0] = [str(REPO / "rl/source/rsp_rl"), str(RL / "source"), str(RL)]
import rsp_rl.tasks  # noqa: E402,F401  registers Rsp-* tasks (gymnasium only)

sys.argv[0] = str(RL / "train.py")
runpy.run_path(str(RL / "train.py"), run_name="__main__")
