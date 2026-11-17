#!/usr/bin/env bash
# v5 step C pilot (docs/design/v5-plan.md C4): which training setting lets the v4 stage 3 policy
# learn backward and sideways walking without losing the 56 mm set? One seed, short runs; the
# setting that wins is then repeated with three seeds (v5_run.sh).
#
#   rl/scripts/v5_pilot.sh [iterations, default 400]
#
#   name     start noise  schedule                       difference
#   explore  0.10         adaptive, desired_kl 0.005     the v5 defaults
#   fixed    0.10         fixed 1e-4
#   control  0.03         adaptive, desired_kl 0.01      v4's training setting on the v5 task
#   std10    0.10         adaptive, desired_kl 0.005     RSP_LINVEL_STD=0.1 (v4's velocity reward)
#   avg      0.10         adaptive, desired_kl 0.005     + reward on the averaged velocity (round 2)
#   avgflat  0.10         adaptive, desired_kl 0.005     avg with 30 % flat columns
#   roll5    0.10         adaptive, desired_kl 0.005     round 3, from main seed 1: avgflat + averaged
#   roll10   0.10         adaptive, desired_kl 0.005     yaw rate reward 2.0 + flat roll penalty -5 / -10
#   res03    0.10         adaptive, desired_kl 0.005     round 4, from main seed 1: averaged yaw reward +
#   res10    0.10         adaptive, desired_kl 0.005     penalty on the residual on seen flat ground -0.3 / -1.0
#   res10s   0.10         adaptive, desired_kl 0.005     res10 with slopes up to 0.36 (20 deg) instead of 0.21
#
# After each run: flat commands (eval_flat.py, both sets, 128 robots) and the 56 mm set with the
# camera view and without the map (eval_terrain.py, 512 robots, seed 7). Output: data/outputs/v5/pilot.
cd "$(dirname "$0")/../.."
IT="${1:-400}"
OUT=data/outputs/v5/pilot
C=/home/dev/rospider
LOGS=data/logs/rsl_rl/rsp_mixed_v5
START=data/outputs/v4/rounds_stairs/best/s2_model_21578.pt
mkdir -p $OUT data/outputs/v5/start
say() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/log.txt; }
COMMON="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_WEIGHTS= RSP_SERVO_RAMP=1"
TRAIN="RSP_RISER=0.030,0.070 RSP_V4_MIX=0.50,0.10,0.15,0.05,0.20 RS_SET_LO=0.056 RS_SET_HI=0.056 RSP_SCAN_DROP=0.2 RSP_SCAN_BLACKOUT=0.2 RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3 RSP_ACT_DELAY=1 RSP_BODY_W=-15.0"
CAM="RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3"
N010=data/outputs/v5/start/model_21578_n010.pt
[ -f $N010 ] || env RSP_MODEL=rospider_walk RSP_WEIGHTS= ./rospider rl rl/scripts/set_noise.py $C/$START $C/$N010 0.1 >> $OUT/log.txt 2>&1

pilot() {  # name start-checkpoint "env assignments" "train arguments"
  local name="$1" start="$2" envs="$3" targs="$4" ws new
  [ -f $OUT/$name.done ] && return
  ws=$LOGS/ws_pilot_$name; mkdir -p $ws; cp "$start" $ws/model_0.pt
  say "$name: train $IT iterations from $(basename "$start")"
  # shellcheck disable=SC2086
  env $COMMON $TRAIN $envs ./rospider rl rl/scripts/train.py --task Rsp-Mixed-v5 --headless --num_envs 2048 \
    --max_iterations "$IT" --seed 1 --resume --load_run "$(basename $ws)" --checkpoint model_0.pt \
    agent.algorithm.gamma=0.973 agent.algorithm.lam=0.868 $targs > $OUT/train_$name.log 2>&1
  new=$(ls -1dt $LOGS/*/ | grep -v '/ws_' | head -1)
  new=$(ls -1 "$new"model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  [ -f "$new" ] || { say "$name: training failed, see train_$name.log"; return; }
  cp "$new" $OUT/$name.pt
  say "$name: $(grep -aoE 'Mean action noise std: *[0-9.]+' $OUT/train_$name.log | tail -1), evaluating $(basename "$new")"
  for mode in "" "--more"; do
    # shellcheck disable=SC2086
    env $COMMON RSP_SCAN_DROP=0.1 RSP_PRIOR_VY=1 ./rospider rl rl/scripts/eval_flat.py --ckpt $C/$OUT/$name.pt \
      --task Rsp-Flat-v3V --per 128 $mode > $OUT/flat${mode#-}_$name.log 2>&1
    grep -a -A 18 '^command ' $OUT/flat${mode#-}_$name.log > $OUT/flat${mode#-}_$name.txt
  done
  # shellcheck disable=SC2086
  env $COMMON RSP_SCAN_DROP=0.1 RSP_PRIOR_VY=1 $CAM ./rospider rl rl/scripts/eval_terrain.py --ckpt $C/$OUT/$name.pt \
    --kind set --lo 0.056 --hi 0.056 --rows 1 --per_level 512 > $OUT/set_camera_$name.log 2>&1
  # shellcheck disable=SC2086
  env $COMMON RSP_SCAN_DROP=0.1 RSP_PRIOR_VY=1 RSP_SCAN_BLACKOUT=1 ./rospider rl rl/scripts/eval_terrain.py --ckpt $C/$OUT/$name.pt \
    --kind set --lo 0.056 --hi 0.056 --rows 1 --per_level 512 > $OUT/set_blind_$name.log 2>&1
  say "$name: camera $(grep -a '^RESULT' $OUT/set_camera_$name.log | grep -oE 'pass=[0-9.]+') blind $(grep -a '^RESULT' $OUT/set_blind_$name.log | grep -oE 'pass=[0-9.]+')"
  touch $OUT/$name.done
}

pilot explore $N010  "RSP_AVGVEL_W=0"      "agent.algorithm.learning_rate=1e-5 agent.algorithm.desired_kl=0.005"
pilot fixed   $N010  "RSP_AVGVEL_W=0"      "agent.algorithm.learning_rate=1e-4 agent.algorithm.schedule=fixed"
pilot control $START "RSP_AVGVEL_W=0"      "agent.algorithm.learning_rate=1e-5"
pilot std10   $N010  "RSP_LINVEL_STD=0.1 RSP_AVGVEL_W=0" "agent.algorithm.learning_rate=1e-5 agent.algorithm.desired_kl=0.005"
# round 2 (11/16): round 1 left backward at 55 % in all four. Reward on the averaged velocity,
# alone and with more flat columns (30 % instead of 20 %, taken from the narrow set).
EXP="agent.algorithm.learning_rate=1e-5 agent.algorithm.desired_kl=0.005"
pilot avg     $N010  ""                    "$EXP"
pilot avgflat $N010  "RSP_V4_MIX=0.40,0.10,0.15,0.05,0.30" "$EXP"
say "pilot done"
touch $OUT/DONE
# round 3 (11/16): the three main seeds agree: turning on the spot 77-87 %, roll RMS 4.2-4.7 deg at
# forward 0.22 (prior alone 0.14 deg). Continue main seed 1 with the averaged yaw rate reward and a
# roll penalty on flat columns, two strengths.
S1N=data/outputs/v5/start/main_s1_n010.pt
[ -f $S1N ] || env RSP_MODEL=rospider_walk RSP_WEIGHTS= ./rospider rl rl/scripts/set_noise.py $C/data/outputs/v5/main/s1.pt $C/$S1N 0.1 >> $OUT/log.txt 2>&1
FLAT30="RSP_V4_MIX=0.40,0.10,0.15,0.05,0.30"
pilot roll5   $S1N   "$FLAT30 RSP_AVGYAW_W=2.0 RSP_ROLL_W=-5"  "$EXP"
pilot roll10  $S1N   "$FLAT30 RSP_AVGYAW_W=2.0 RSP_ROLL_W=-10" "$EXP"
# round 4 (11/16): the roll penalty moved roll 4.3 -> 3.6 deg and cost the blind set. Penalise the
# cause instead: the residual itself, on flat columns whose map is on (walk_v5.flat_residual).
# res10s also trains on steeper slopes: downhill 25 deg passes 0.81 with the policy, 0.98 without.
pilot res03   $S1N   "$FLAT30 RSP_AVGYAW_W=2.0 RSP_FLATRES_W=-0.3" "$EXP"
pilot res10   $S1N   "$FLAT30 RSP_AVGYAW_W=2.0 RSP_FLATRES_W=-1.0" "$EXP"
pilot res10s  $S1N   "$FLAT30 RSP_AVGYAW_W=2.0 RSP_FLATRES_W=-1.0 RSP_SLOPE=0.36" "$EXP"
