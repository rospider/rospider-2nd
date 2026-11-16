#!/usr/bin/env bash
# Runs a script from third_party/rospider-rl/rl unmodified, or one of this repository's
# scripts under rl/, inside the Isaac container, with this repository's URDF and with all
# output going to data/.
#
#   rl/scripts/rospider_rl.sh <script under rospider-rl/rl | rl/...> [args...]
#   e.g. rl/scripts/rospider_rl.sh scripts/import_legs_usd.py
#        rl/scripts/rospider_rl.sh train.py --task Rospider-Flat-v0 --headless --max_iterations 10
#        rl/scripts/rospider_rl.sh rl/scripts/train.py --task Rsp-Stairs-Directed-v0 --headless
#
# Environment:
#   RSP_MODEL    rospider_measured (default, measured mass) or rospider_original
#   RSP_WEIGHTS  optional env file of RS_* settings, loaded before the run
#                (e.g. third_party/rospider-rl/rl/results/set_weights.env)
#   RS_*         passed through to rospider-rl as is
set -euo pipefail

REPO="${RSP_REPO:-$HOME/rospider}"
RL="$REPO/third_party/rospider-rl/rl"
DATA="$REPO/data"
MODEL="${RSP_MODEL:-rospider_measured}"
URDF="$REPO/src/rsp_description/urdf/$MODEL.urdf"

[ $# -ge 1 ] || { sed -n "2,17p" "$0"; exit 2; }
[ -d "$RL" ] || { echo "third_party/rospider-rl is missing. Run ./rospider deps on the host." >&2; exit 1; }
[ -f "$URDF" ] || { echo "URDF not found: $URDF" >&2; exit 1; }
case "$1" in
  rl/*) SCRIPT="$REPO/$1" ;;   # this repository's scripts
  *)    SCRIPT="$RL/$1" ;;     # rospider-rl scripts, run unmodified
esac
[ -f "$SCRIPT" ] || { echo "script not found: $1 (rospider-rl script or rl/... in this repository)" >&2; exit 1; }

if [ -n "${RSP_WEIGHTS:-}" ]; then
  w="$RSP_WEIGHTS"; [ -f "$w" ] || w="$REPO/$w"
  [ -f "$w" ] || { echo "RSP_WEIGHTS file not found: $RSP_WEIGHTS" >&2; exit 1; }
  set -a; . "$w"; set +a
fi

# rospider-rl reads and writes ~/class_ws/rospider_rl/{usd,logs}. Point both at data/.
mkdir -p "$DATA/usd" "$DATA/logs" "$HOME/class_ws/rospider_rl"
ln -sfn "$DATA/usd" "$HOME/class_ws/rospider_rl/usd"
ln -sfn "$DATA/logs" "$HOME/class_ws/rospider_rl/logs"

# Model selection: the asset loads ~/class_ws/rospider_rl/usd/$RS_MODEL.usd,
# and import_legs_usd.py converts $RS_URDF to $RS_USD.
export RS_MODEL="$MODEL" RS_URDF="$URDF" RS_USD="$DATA/usd/$MODEL.usd"
export PYTHONDONTWRITEBYTECODE=1   # keep third_party/ free of .pyc files

echo "[rospider_rl] model=$MODEL urdf=${URDF#$REPO/} output=data/ weights=${RSP_WEIGHTS:-none}" >&2
env | grep '^RS_' | sort | sed 's/^/[rospider_rl]   /' >&2

# Isaac Lab writes logs/rsl_rl/<experiment>/ relative to the working directory.
cd "$DATA"
shift
exec "$ISAAC_PY" -u "$SCRIPT" "$@"
