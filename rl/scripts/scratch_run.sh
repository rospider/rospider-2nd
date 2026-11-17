#!/usr/bin/env bash
# From-scratch walking (docs/design/scratch-plan.md, walk_scratch.py): arms clock / pure / sync, two stages each.
#
#   rl/scripts/scratch_run.sh [iterations per stage, default 1500] [arms, default "clock pure"]
#
#   stage 1  forward commands (vx 0.06-0.22, wz +-0.3), from random weights
#   stage 2  all directions (vx -0.10-0.22, vy +-0.08, wz +-0.6), continues stage 1
# After each stage: eval_flat.py, both command sets, 128 robots. Output: data/outputs/scratch/.
cd "$(dirname "$0")/../.."
IT="${1:-1500}"
ARMS="${2:-clock pure}"
OUT=data/outputs/scratch
C=/home/dev/rospider
LOGS=data/logs/rsl_rl/rsp_scratch_v1
mkdir -p $OUT
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
COMMON="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_WEIGHTS= RSP_SERVO_RAMP=1"
ALL="RSP_SCR_VX=-0.10,0.22 RSP_SCR_VY=-0.08,0.08 RSP_SCR_WZ=-0.6,0.6"

latest() {  # newest checkpoint of the newest run that is not a start folder
  local run; run=$(ls -1dt $LOGS/*/ | grep -v '/ws_' | head -1)
  ls -1 "$run"model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}
stage() {  # name "env assignments" [start checkpoint]
  local name="$1" envs="$2" start="${3:-}" resume="" ws new mode
  [ -f $OUT/$name.done ] && return
  if [ -n "$start" ]; then
    [ -f "$start" ] || { say "$name: no start checkpoint $start"; return; }
    ws=$LOGS/ws_$name; mkdir -p $ws; cp "$start" $ws/model_0.pt
    resume="--resume --load_run $(basename $ws) --checkpoint model_0.pt"
  fi
  say "$name: train $IT iterations ${start:+from $start}"
  # shellcheck disable=SC2086
  env $COMMON RSP_ACT_DELAY=1 $envs ./rospider rl rl/scripts/train.py --task Rsp-Scratch-v1 --headless \
    --num_envs 2048 --max_iterations "$IT" --seed 1 $resume > $OUT/train_$name.log 2>&1
  new=$(latest)
  [ -f "$new" ] || { say "$name: training failed, see train_$name.log"; return; }
  cp "$new" $OUT/$name.pt
  say "$name: $(grep -aoE 'Mean action noise std: *[0-9.]+' $OUT/train_$name.log | tail -1), from $new"
  for mode in "" "--more"; do
    # shellcheck disable=SC2086
    env $COMMON $envs ./rospider rl rl/scripts/eval_flat.py --ckpt $C/$OUT/$name.pt --task Rsp-Scratch-v1 \
      --per 128 $mode > $OUT/flat${mode#-}_$name.log 2>&1
    grep -a -A 18 '^command ' $OUT/flat${mode#-}_$name.log > $OUT/flat${mode#-}_$name.txt
  done
  touch $OUT/$name.done
}

for arm in $ARMS; do
  case "$arm" in clock) K="RSP_CLOCK=1" ;; sync) K="RSP_CLOCK=2" ;; *) K="RSP_CLOCK=0" ;; esac
  stage ${arm}_1 "$K"
  stage ${arm}_2 "$K $ALL" $OUT/${arm}_1.pt
done
say "scratch done"
touch $OUT/DONE
