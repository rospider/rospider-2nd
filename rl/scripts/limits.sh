#!/usr/bin/env bash
# How far a walking policy goes: stair riser, rough ground, slopes, blind, flat commands.
# Runs rl/scripts/eval_terrain.py and eval_flat.py over fixed ranges and writes one table.
#
#   rl/scripts/limits.sh <checkpoint (host path)> <output folder> [extra env assignments...]
#   e.g. rl/scripts/limits.sh data/logs/rsl_rl/.../model_N.pt data/outputs/v4/limits_base RSP_SERVO_RAMP=1
#
# Conditions: 18 Hz policy (RSP_DECIMATION=11), front map x 0.22-0.62 m with 10 % of cells
# blanked, no action delay, forward 0.15 m/s with heading hold.
# Fixed method since 11/16 (docs/design/v5-plan.md A1): LIMITS_PER robots per value [512] and
# every seed in LIMITS_SEEDS ["7 17 27"]. limits.tsv has one row per seed; summary.tsv has the
# mean over the seeds and the lowest and highest seed for the pass rate. With 128 robots and one
# seed the standard error of a pass rate near 0.5 was 0.04, as large as the differences judged.
# Extra assignments (e.g. RSP_SERVO_RAMP=1) apply to every run. LIMITS_TASK / LIMITS_FLAT_TASK
# name other tasks than Rsp-Mixed-v4-Play / Rsp-Flat-v3V (the from-scratch policy has its own).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CK="$1"; OUT="$2"; shift 2
case "$CK" in /*) ;; *) CK="$ROOT/$CK" ;; esac
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
[ -f "$CK" ] || { echo "checkpoint not found: $CK" >&2; exit 1; }
mkdir -p "$OUT"
CC="/home/dev/rospider/${CK#$ROOT/}"
BASE="RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_SCAN_DROP=0.1 RSP_WEIGHTS="
CAM="RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3"   # arm 47 deg down, Aurora 930 (docs/design/deployment.md)
T="$OUT/limits.tsv"
PER="${LIMITS_PER:-512}"
SEEDS="${LIMITS_SEEDS:-7 17 27}"
printf 'test\tvalue\tseed\tpass\tfell\tside\tspeed\ttilt_max_deg\ttau_sat\ttau_rms\troll_rms_deg\tpitch_rms_deg\trate_rms_dps\tn\n' > "$T"

run() {  # name kind lo hi rows [env assignments...]
  local name="$1" kind="$2" lo="$3" hi="$4" rows="$5" seed; shift 5
  for seed in $SEEDS; do
    # shellcheck disable=SC2086
    env $BASE "$@" "${EXTRA[@]}" "$ROOT/rospider" rl rl/scripts/eval_terrain.py --ckpt "$CC" --kind "$kind" ${LIMITS_TASK:+--task $LIMITS_TASK} \
      --lo "$lo" --hi "$hi" --rows "$rows" --per_level "$PER" --seed "$seed" > "$OUT/$name.s$seed.log" 2>&1
    grep -a '^RESULT' "$OUT/$name.s$seed.log" | awk -v n="$name" -v sd="$seed" '{delete v; for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]}
      print n"\t"v["value"]"\t"sd"\t"v["pass"]"\t"v["fell"]"\t"v["side"]"\t"v["speed"]"\t"v["tilt_max_deg"]"\t"v["tau_sat"]"\t"v["tau_rms"]"\t"v["roll_rms_deg"]"\t"v["pitch_rms_deg"]"\t"v["rate_rms_dps"]"\t"v["n"]}' >> "$T"
    echo "[$(date '+%F %T')] $name seed $seed: $(grep -ac '^RESULT' "$OUT/$name.s$seed.log") rows" | tee -a "$OUT/log.txt"
  done
}
EXTRA=("$@")

run stairs          set        0.056 0.106 6
run stairs_camera   set        0.036 0.076 3 $CAM
run stairs_blind    set        0.016 0.066 6 RSP_SCAN_BLACKOUT=1
run boxes           boxes      0.010 0.070 6
run noise           noise      0.010 0.070 6
run slope_up        slope_up   0.050 0.470 6
run slope_down      slope_down 0.050 0.470 6
run flat            flat       0 0 1
for seed in $SEEDS; do
  for mode in "" "--more"; do
    # shellcheck disable=SC2086
    env $BASE "${EXTRA[@]}" "$ROOT/rospider" rl rl/scripts/eval_flat.py --ckpt "$CC" --task "${LIMITS_FLAT_TASK:-Rsp-Flat-v3V}" \
      --per 128 --seed "$seed" $mode > "$OUT/flat_commands${mode#-}.s$seed.log" 2>&1
    grep -a -A 18 '^command ' "$OUT/flat_commands${mode#-}.s$seed.log" > "$OUT/flat_commands${mode#-}.s$seed.txt" || true
  done
done
# mean over the seeds; pass also as the lowest and highest seed
awk -F'\t' 'NR>1 {k=$1"\t"$2; if(!(k in c)){o[++m]=k; lo[k]=1; hi[k]=0}
    c[k]++; for(i=4;i<=13;i++) s[k,i]+=$i; if($4<lo[k])lo[k]=$4; if($4>hi[k])hi[k]=$4; n[k]+=$14}
  END {print "test\tvalue\tpass\tpass_min\tpass_max\tfell\tside\tspeed\ttilt_max_deg\ttau_sat\ttau_rms\troll_rms_deg\tpitch_rms_deg\trate_rms_dps\tn\tseeds";
    for(j=1;j<=m;j++){k=o[j]; printf "%s\t%.4f\t%.4f\t%.4f", k, s[k,4]/c[k], lo[k], hi[k];
      for(i=5;i<=13;i++) printf "\t%.4f", s[k,i]/c[k]; printf "\t%d\t%d\n", n[k], c[k]}}' "$T" > "$OUT/summary.tsv"
echo "[$(date '+%F %T')] done" | tee -a "$OUT/log.txt"
touch "$OUT/DONE"
