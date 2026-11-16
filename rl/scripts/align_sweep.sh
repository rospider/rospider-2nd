#!/usr/bin/env bash
# How exactly must the robot be lined up in front of the 56 mm set? Start heading and sideways
# offset are drawn uniformly from +-value; camera-view map, servo ramp, 0.15 m/s + heading hold,
# 256 robots per case.   rl/scripts/align_sweep.sh <checkpoint (host path)> <output folder>
cd "$(dirname "$0")/../.."
CK="/home/dev/rospider/${1#$PWD/}"; OUT="$2"; mkdir -p "$OUT"
T=$OUT/align.tsv; printf 'yaw0_deg\ty0_m\tpass\tfell\tside\tspeed\n' > $T
run() {
  env RSP_MODEL=rospider_walk RSP_DECIMATION=11 RSP_CLEAR_H=0.08 RSP_SCAN_X0=0.42 RSP_SCAN_DROP=0.1 RSP_WEIGHTS= \
      RSP_SERVO_RAMP=1 RSP_SCAN_CAM=0.112,0.227,47,71,48,0.3,3 ./rospider rl rl/scripts/eval_terrain.py --ckpt "$CK" \
      --kind set --lo 0.056 --hi 0.056 --rows 1 --per_level 256 --yaw0 "$1" --y0 "$2" > "$OUT/y$1_o$2.log" 2>&1
  grep -a '^RESULT' "$OUT/y$1_o$2.log" | awk -v y="$1" -v o="$2" '{delete v; for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]}
    printf "%.0f\t%s\t%s\t%s\t%s\t%s\n", y*57.2958, o, v["pass"], v["fell"], v["side"], v["speed"]}' >> $T
}
run 0 0.06; run 0.175 0.06; run 0.35 0.06; run 0.52 0.06; run 0 0.10; run 0 0.15; run 0 0.20; run 0.35 0.15
touch $OUT/DONE
