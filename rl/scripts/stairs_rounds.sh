#!/usr/bin/env bash
# Stair-set training in rounds, run on the host. Each round continues from the last kept
# checkpoint and is evaluated on the stair set (up and down in one terrain).
# A round that collapses is rejected and the next round continues from the last kept
# checkpoint instead, so one collapse costs one round instead of the whole run.
# The best-scoring checkpoint is tracked separately (best_ckpt.txt).
# Based on third_party/rospider-rl/rl/scripts/safe_rounds.sh, minus its machine-specific
# parts (fixed paths, auto commit, shutdown, video).
#
#   rl/scripts/stairs_rounds.sh [rounds] [iterations per round]
#     rounds      default 13 (as in rospider-rl 11/07)
#     iterations  default 1200
#
# Environment:
#   RSP_START_CKPT   checkpoint to continue from (host path). Default: cont_ckpt.txt,
#                    then best_ckpt.txt, then the latest rospider_flat checkpoint.
#   RSP_WEIGHTS      RS_* settings file (default: rospider-rl's final 11/07 settings)
#   RSP_TRAIN_ARGS   extra train.py arguments, e.g. Hydra overrides
#                    "agent.algorithm.entropy_coef=0.001"
#   RSP_OUT          output folder (default data/outputs/stairs_rounds)
#   RSP_DEADLINE     wall-clock time like 10:00. A round that cannot finish before it
#                    is not started.
#   RSP_MAX_FELL     collapse if the mean fall rate reaches this (default 0.6)
#   RSP_MAX_NOISE    collapse if the final action noise std reaches this (default 1.0)
#   RSP_MIN_RATIO    collapse if the score is below this x best score (default 0.25)
#   RSP_MAX_REJECTS  stop after this many rejected rounds in a row (default 3)
#   RSP_EVAL_SECS    evaluation episode length in seconds (default 35, as rospider-rl
#                    used from round s8; 25 s cuts off slower, safer policies on the descent)
#   RSP_TASK         training task (default Rospider-Stairs-v0; Rsp-Stairs-Directed-v0 is
#                    this repository's fixed-direction variant, rl/source/rsp_rl/rsp_rl/tasks)
#   RSP_EVAL         rospider-rl (default): scripts/eval_stairs.py --set
#                    rsp: rl/scripts/eval_set.py, which also measures leaving the set sideways
#   RSP_EVAL_ARGS    extra evaluation arguments, e.g. "--heading_hold" (rsp only)
#   RSP_SCORE_KEY    RESULT key averaged into the score (default full; with rsp use clean,
#                    "crossed without leaving the set sideways")
#   RSP_EXP          experiment folder under data/logs/rsl_rl (default rospider_stairs;
#                    rsp_stairs_v1 for Rsp-Stairs-v1)
#   NUM_ENVS         default 2048
#   RSP_WEIGHTS=""   (set but empty) runs without a weights file, as the v1 tasks need
#
# Score: mean of RSP_SCORE_KEY over the six riser heights (10-50 mm).
# Output: $RSP_OUT/ log.txt, metrics.tsv, rounds.tsv, per-round logs, best/, SUMMARY.md.
# Safe to re-run: finished rounds are skipped. Create $RSP_OUT/STOP to stop after the
# current round.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROUNDS="${1:-13}"
IT="${2:-1200}"
NUM_ENVS="${NUM_ENVS:-2048}"
export RSP_WEIGHTS="${RSP_WEIGHTS-third_party/rospider-rl/rl/results/set_weights.env}"
EXP="${RSP_EXP:-rospider_stairs}"
TRAIN_ARGS="${RSP_TRAIN_ARGS:-}"
MAX_FELL="${RSP_MAX_FELL:-0.6}"
MAX_NOISE="${RSP_MAX_NOISE:-1.0}"
MIN_RATIO="${RSP_MIN_RATIO:-0.25}"
MAX_REJECTS="${RSP_MAX_REJECTS:-3}"
EVAL_SECS="${RSP_EVAL_SECS:-35}"
TASK="${RSP_TASK:-Rospider-Stairs-v0}"
EVAL="${RSP_EVAL:-rospider-rl}"
EVAL_ARGS="${RSP_EVAL_ARGS:-}"
SCORE_KEY="${RSP_SCORE_KEY:-full}"
case "$TASK" in Rospider-*) TRAIN_PY=train.py ;; *) TRAIN_PY=rl/scripts/train.py ;; esac
LOGS="$ROOT/data/logs/rsl_rl"
OUT="${RSP_OUT:-$ROOT/data/outputs/stairs_rounds}"
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
C=/home/dev/rospider   # repository path inside the container
mkdir -p "$OUT/best"
LOG="$OUT/log.txt"
MET="$OUT/metrics.tsv"
RND="$OUT/rounds.tsv"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
host2c() { echo "$C/${1#$ROOT/}"; }
latest_ckpt() {  # newest run of an experiment (warm-start folders excluded), highest model_*.pt
  local d
  d=$(ls -1dt "$LOGS/$1"/*/ 2>/dev/null | grep -v '/ws_' | head -1) || return 1
  [ -n "$d" ] || return 1
  ls -1 "$d"model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}
deadline_epoch() { [ -n "${RSP_DEADLINE:-}" ] && date -d "$RSP_DEADLINE" +%s; }

summary() {
  {
    echo "# Stair-set rounds"
    echo
    echo "- Output: \`${OUT#$ROOT/}\`"
    echo "- Model: ${RSP_MODEL:-rospider_measured}, weights: \`$RSP_WEIGHTS\`, extra args: \`${TRAIN_ARGS:-none}\`"
    echo "- Task: $TASK, iterations per round: $IT, environments: $NUM_ENVS"
    echo "- Evaluation: $EVAL ${EVAL_ARGS:-}, ${EVAL_SECS} s, score = mean $SCORE_KEY"
    echo "- Best: $(cat "$OUT/best_ckpt.txt" 2>/dev/null | xargs -r basename) (score $(cat "$OUT/best_score.txt" 2>/dev/null))"
    echo
    echo "## Rounds"
    echo
    echo "| round | checkpoint | score | $SCORE_KEY 10/18/26/34/42/50 mm | fell avg | noise std | result | side avg |"
    echo "| --- | --- | --- | --- | --- | --- | --- | --- |"
    tail -n +2 "$RND" 2>/dev/null | awk -F'\t' '{printf "| %s | %s | %s | %s | %s | %s | %s | %s |\n",$1,$2,$3,$4,$5,$6,$7,$8}'
  } > "$OUT/SUMMARY.md"
}

CONT="${RSP_START_CKPT:-$(cat "$OUT/cont_ckpt.txt" 2>/dev/null || cat "$OUT/best_ckpt.txt" 2>/dev/null || latest_ckpt rospider_flat)}"
[ -f "$CONT" ] || { say "start checkpoint not found: $CONT"; exit 1; }
BEST="$(cat "$OUT/best_ckpt.txt" 2>/dev/null || echo "$CONT")"
BEST_SCORE="$(cat "$OUT/best_score.txt" 2>/dev/null || echo -1)"
[ -f "$MET" ] || printf 'round\tckpt\tdir\tstep_mm\tok\tfull\tstay\tfell\tclr_min_mm\ttilt_max_deg\tlift_avg_mm\tjv_sat\ttop\tclean\tside\tlat_max_mm\n' > "$MET"
[ -f "$RND" ] || printf 'round\tckpt\tscore\tcrossed\tfell_avg\tnoise_std\tresult\tside_avg\n' > "$RND"
say "stairs rounds: $TASK, $ROUNDS x $IT iter, $NUM_ENVS envs, weights $RSP_WEIGHTS, model ${RSP_MODEL:-rospider_measured}"
say "evaluation: $EVAL ${EVAL_ARGS:-}, score = mean $SCORE_KEY"
env | grep -E '^RSP_(HEADING|RESET_YAW|PROGRESS|LATERAL|LATSPEED|OFFCOURSE|PURSUIT|TERM_W|SET_MIX|MODEL)' | sort | sed 's/^/  /' | tee -a "$LOG"
say "extra train args: ${TRAIN_ARGS:-none}; deadline: ${RSP_DEADLINE:-none}; eval ${EVAL_SECS}s"
say "collapse = fell>=$MAX_FELL or noise>=$MAX_NOISE or score<${MIN_RATIO}x best"
say "continue from $(basename "$CONT"), best so far $(basename "$BEST") score $BEST_SCORE"

rejects=0
round_secs=2400   # first guess for one round including evaluation; updated after each round
for N in $(seq 1 "$ROUNDS"); do
  TAG="s$N"
  [ -f "$OUT/STOP" ] && { say "STOP file found, stopping"; break; }
  [ -f "$OUT/${TAG}_done" ] && continue
  if dl=$(deadline_epoch); then
    left=$(( dl - $(date +%s) ))
    if [ "$left" -lt "$round_secs" ]; then say "deadline: ${left}s left, a round needs ~${round_secs}s, stopping"; break; fi
  fi
  t0=$(date +%s)

  WS="$LOGS/$EXP/ws_${OUT##*/}_$TAG"
  mkdir -p "$WS" && cp "$CONT" "$WS/model_0.pt"
  say "$TAG train $IT iter from $(basename "$CONT")"
  # shellcheck disable=SC2086
  "$ROOT/rospider" rl "$TRAIN_PY" --task "$TASK" --headless --num_envs "$NUM_ENVS" \
    --max_iterations "$IT" --resume --load_run "$(basename "$WS")" --checkpoint model_0.pt $TRAIN_ARGS \
    > "$OUT/train_$TAG.log" 2>&1
  rc=$?
  NEW=$(latest_ckpt "$EXP") || NEW=""
  if [ $rc -ne 0 ] || [ -z "$NEW" ] || [ "$NEW" = "$CONT" ]; then
    say "$TAG training failed (rc=$rc), see train_$TAG.log"; break
  fi
  noise=$(grep -oE 'Mean action noise std: *[0-9.]+' "$OUT/train_$TAG.log" | tail -1 | grep -oE '[0-9.]+$')

  say "$TAG eval $(basename "$NEW") on the stair set"
  if [ "$EVAL" = rsp ]; then
    # shellcheck disable=SC2086
    "$ROOT/rospider" rl rl/scripts/eval_set.py --ckpt "$(host2c "$NEW")" \
      --rows 6 --per_level 128 --secs "$EVAL_SECS" --tag "${OUT##*/}_${TAG}" $EVAL_ARGS > "$OUT/eval_$TAG.log" 2>&1
  else
    "$ROOT/rospider" rl scripts/eval_stairs.py --ckpt "$(host2c "$NEW")" --set --dir up \
      --rows 6 --per_level 128 --secs "$EVAL_SECS" --tag "${OUT##*/}_${TAG}" > "$OUT/eval_$TAG.log" 2>&1
  fi
  grep -E '^RESULT' "$OUT/eval_$TAG.log" > "$OUT/eval_$TAG.result"
  if [ ! -s "$OUT/eval_$TAG.result" ]; then say "$TAG evaluation produced no result, see eval_$TAG.log"; break; fi
  awk -v t="$TAG" -v c="$(basename "$NEW")" '{delete v; for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]}
      print t"\t"c"\t"v["dir"]"\t"v["step_mm"]"\t"v["ok"]"\t"v["full"]"\t"v["stay"]"\t"v["fell"]"\t"\
            v["clr_min_mm"]"\t"v["tilt_max_deg"]"\t"v["lift_avg_mm"]"\t"v["jv_sat"]"\t"\
            v["top"]"\t"v["clean"]"\t"v["side"]"\t"v["lat_max_mm"]}' "$OUT/eval_$TAG.result" >> "$MET"
  read -r score crossed fell side < <(awk -v k="$SCORE_KEY" '{delete v; for(i=2;i<=NF;i++){split($i,a,"="); v[a[1]]=a[2]}
      s+=v[k]; f+=v["fell"]; d+=v["side"]; n++; c=c (n>1?"/":"") sprintf("%.0f", v[k]*100)}
      END{printf "%.4f %s %.3f %.3f\n", s/n, c, f/n, d/n}' "$OUT/eval_$TAG.result")
  cp "$NEW" "$OUT/best/${TAG}_$(basename "$NEW")"

  if awk -v s="$score" -v b="$BEST_SCORE" -v f="$fell" -v n="${noise:-0}" \
       -v mf="$MAX_FELL" -v mn="$MAX_NOISE" -v r="$MIN_RATIO" \
       'BEGIN{exit !(f >= mf || n >= mn || (b > 0 && s < r * b))}'; then
    result="rejected as collapse"
    rejects=$((rejects + 1))
  else
    result="kept"
    rejects=0
    CONT="$NEW"; echo "$NEW" > "$OUT/cont_ckpt.txt"
    if awk -v s="$score" -v b="$BEST_SCORE" 'BEGIN{exit !(s > b)}'; then
      BEST_SCORE="$score"; echo "$score" > "$OUT/best_score.txt"
      BEST="$NEW"; echo "$NEW" > "$OUT/best_ckpt.txt"; result="kept, new best"
    fi
  fi
  say "$TAG score $score $SCORE_KEY% $crossed fell $fell side $side noise ${noise:-?} -> $result"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$TAG" "$(basename "$NEW")" "$score" "$crossed" "$fell" "${noise:-}" "$result" "$side" >> "$RND"
  echo "$NEW" > "$OUT/${TAG}_done"
  summary
  round_secs=$(( $(date +%s) - t0 + 120 ))
  if [ "$rejects" -ge "$MAX_REJECTS" ]; then say "$rejects rejected rounds in a row, stopping"; break; fi
done
summary
say "finished. last kept $(basename "$CONT"), best $(basename "$BEST") score $BEST_SCORE. Summary: ${OUT#$ROOT/}/SUMMARY.md"
