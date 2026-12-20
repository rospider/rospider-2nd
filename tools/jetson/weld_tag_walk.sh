#!/usr/bin/env bash
# [12/20, choi rospider-rl ff9bce4 rl/deploy/weld_yolo_tag 에서 가져옴] AprilTag 두 장으로 다리 자리 맞추기(choi weld_run.py)
# + 우리 weld_follow.sh --tags (YOLO, TensorRT) 를 한 번에 (PC 에서 실행). 로봇이 걷고 팔·레이저가 움직인다: 사용자 지시가 있을 때만.
#   1. 서보 보드를 쓰는 다른 프로그램이 있으면 멈춘다 (우리 rsp 컨테이너는 토크를 그대로 두고 내린다, 카메라는 그대로)
#   2. choi 정렬 코드(weld_run.py, rsp_deploy, weld_B 정책)를 젯슨 ~/rsp_ws/weld/deploy 로 복사 (그쪽 /home/ubuntu/deploy 는 그대로)
#   3. align_fast.py (= choi weld_run.py, 우리 기본자세(r1i)로 서고 다리 움직임 ALIGN_SPEED 배) --survey-only --align auto
#      --align-x-mm $ALIGN_X : 태그를 보며 다리로 옮겨 골 가운데를 몸통 앞 ALIGN_X mm·정면·평행(±4 mm, ±1°)에 두고,
#      팔 거두고 **선 채로 토크 유지** (12/20 사용자: 앉으면 틀어진다. 다리가 스톨·과열이면 그때만 앉음)
#   4. IO=board(기본, 12/20): 건너뜀 -- 용접 프로그램이 보드를 직접 쓰므로 컨테이너를 켜지 않는다(전환 지연 없음).
#      IO=ros: 우리 스택(drive)을 켠다. 드라이버는 켜질 때 서보를 움직이지 않으므로 선 자세 그대로 (토크 안 풂)
#   5. weld_follow.sh --measure yolo --max_len $MAX_LEN(기본 0 = 판 전체) --direction lr : 태그로 골을 다시 재고, 계획(왼쪽 -> 오른쪽,
#      기울기 고정 안 함), 조준, YOLO 로 고치며 긋기
#
#   tools/jetson/weld_tag_walk.sh --plan_only     자리 맞추기까지 하고, 긋기는 계획만 (레이저 안 켬)
#   tools/jetson/weld_tag_walk.sh                 자리 맞추기 + 실제로 긋기
#   ALIGN_X=340 DIST=0.10 ALIGN_SPEED=1.3 J=ubuntu@10.30.13.147  (기본값) — 다른 값은 앞에 붙여서
#   SKIP_ALIGN=1 tools/jetson/weld_tag_walk.sh    자리 맞추기를 건너뛰고 4~5 만
# 판 높이는 정하지 않는다: 태그(골 위 62.5 mm)로 매번 잰다. Ctrl+C: 단계 3 은 weld_run 이 팔·다리를 내리고 끝,
# 단계 5 는 레이저 끄고 팔을 그 자리에 둔다.
set -uo pipefail
cd "$(dirname "$0")/../.."
export J="${J:-ubuntu@10.30.13.147}"
ALIGN_X="${ALIGN_X:-340}"   # 12/20 저녁: 470 은 팔을 다 펴서 도구 25°, 팔이 두 자세 사이를 튐 -> 340 (낮 0.34 m 완주 자리, 도구 45°)
DIST="${DIST:-0.10}"
# 빨리 (사용자: "앞에서 빠르게 빠르게", "검사도 너무 오래 걸려"): 조준 4번·4 mm·0.5 s·2장, 긋기 20 mm/s, 팔 이동 1.5 배
FAST_ARGS="${FAST_ARGS:---aim_iters 4 --aim_tol 0.004 --settle 0.5 --aim_frames 2 --speed 0.02 --slow 1.5}"
TAGS="${TAGS:-2:92.5:63.5,3:-106:63.5}"   # 12/20 사용자 실측: 판 10x40 cm, 스티커 위에서 0.4 cm, 왼쪽에서 7.5~14 / 27.4~33.8 cm -> 가운데 판 가운데 기준 왼쪽 92.5·오른쪽 106 mm, 골 위 63.5 mm
SRC="${DEPLOY_SRC:-local/archive/rospider-rl/rl/deploy}"   # choi의 rospider-rl (git pull 해 둘 것)
SKIP_ALIGN="${SKIP_ALIGN:-0}"
STAND_POSE_JSON="${STAND_POSE_JSON:-data/outputs/board/policy_r1i/policy.json}"   # 정렬 때 설 자세 = 우리 기본자세
IO="${IO:-board}"   # 12/20 사용자: "스택 바꾸면서 지연 없애고 통합": 정렬(choi)과 용접(우리) 모두 보드를 직접 씀, 컨테이너 안 켬. IO=ros 면 예전 방식
MAX_LEN="${MAX_LEN:-0}"   # 12/20 사용자: "끝에서 끝까지": 판 전체(태그 선 40 cm). 예전 기본 0.24
ALIGN_SPEED="${ALIGN_SPEED:-1.3}"   # 12/20 사용자: choi 정렬보다 약간 빠르게 (다리 움직임 시간 / 1.3)
# ALIGN_YES=1: weld_run 의 "다리가 일어선다, y" 확인을 묻지 않음 (사용자가 이미 지시했을 때)
# 12/21 멀리서 걷기 (사용자: "보폭을 좀 늘려서 걷게 하고 가까울 때 세밀하게"): ALIGN_STRIDE_MM(기본 60) 보폭으로
#   ALIGN_FAR_MM(기본 1000) 안이면 걸어 온다. ALIGN_FINE_MM(기본 40) 안에서는 choi 의 세밀 맞추기. ALIGN_TEMP_STOP: 다리 온도
#   멈춤(빈 값 = choi 의 65 C). 팔 온도는 weld_follow 인자 --temp_max 를 뒤에 붙여 준다
# ALIGN_FORCE=1: 팔이 READY 에서 60° 넘게 벗어나도 진행 (--force). 팔은 ALIGN_ARM_DEG_S(기본 15°/s) 이하로 천천히

echo "== 1. 서보 보드 확인 ($J)"
other=$(ssh "$J" "pgrep -af 'ripple_run|wave_res_run|weld_run|align_fast|stairs_run|run_policy|deploy_v' | grep -v pgrep")
if [ -n "$other" ]; then
  echo "다른 프로그램이 로봇을 쓰고 있다 — 그쪽에서 끝낸 뒤 다시:"; echo "$other"; exit 1
fi
if { [ "$SKIP_ALIGN" != 1 ] || [ "$IO" = board ]; } && ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp'; then
  # 12/20 사용자: "자꾸 중간에 전원 껐다 켰다" -> 토크를 풀지 않고 컨테이너만 내린다. 우리 드라이버는 꺼질 때
  # 서보를 건드리지 않아 선 자세 그대로이고, 정렬 코드가 지금 자세에서 기본자세로 이어서 선다.
  echo "  우리 rsp 컨테이너를 내린다 (토크 그대로, 카메라·라이다도 그대로)"
  ssh "$J" "docker rm -f rsp" >/dev/null || exit 1
  sleep 1
fi

echo "== 2. 카메라"
docker/jetson/run.sh sensors "$J" || exit 1

if [ "$SKIP_ALIGN" != 1 ]; then
  echo "== 3. choi 정렬 코드 복사 (젯슨 ~/rsp_ws/weld/deploy, 그쪽 /home/ubuntu/deploy 는 건드리지 않음)"
  WD=/home/ubuntu/rsp_ws/weld/deploy
  [ -f "$STAND_POSE_JSON" ] || { echo "기본자세 파일 없음: $STAND_POSE_JSON"; exit 1; }
  tar --exclude=__pycache__ --exclude=logs -cf - -C "$SRC" weld_run.py stand.py unload.py rsp_deploy policy/weld_B.npz policy/weld_B.json \
      -C "$PWD/tools/jetson/tag" align_fast.py -C "$PWD/$(dirname "$STAND_POSE_JSON")" "$(basename "$STAND_POSE_JSON")" \
    | ssh "$J" "mkdir -p $WD && rm -rf $WD/rsp_deploy && tar -xf - -C $WD" || exit 1
  echo "== 3. 다리로 자리 맞추기 (choi 보다 x${ALIGN_SPEED} 빠르게): 골 가운데를 몸통 앞 ${ALIGN_X} mm, 정면, 평행"
  ssh -tt "$J" "zsh -ic 'cd $WD && ALIGN_POSE=$WD/$(basename "$STAND_POSE_JSON") ALIGN_SPEED=$ALIGN_SPEED ALIGN_STRIDE_MM=${ALIGN_STRIDE_MM:-60} ALIGN_FAR_MM=${ALIGN_FAR_MM:-1000} ALIGN_FINE_MM=${ALIGN_FINE_MM:-40} ALIGN_TEMP_STOP=$ALIGN_TEMP_STOP python3 align_fast.py $WD --policy policy/weld_B.npz --armed --survey-only \
--align auto --align-x-mm $ALIGN_X --marker-dict DICT_APRILTAG_36h11 --marker-mm 35 --markers $TAGS --base-height 0.135 ${ALIGN_YES:+--yes} ${ALIGN_FORCE:+--force}'"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "자리 맞추기가 끝까지 안 됐다 (종료 코드 $rc) — 위 메시지를 보고 로봇을 대강 옮긴 뒤 다시. 긋기는 하지 않는다"; exit $rc
  fi
fi

if [ "$IO" = board ]; then
  echo "== 4. (건너뜀) 우리 스택을 켜지 않는다: 용접 프로그램이 서보 보드를 직접 쓴다 (IO=board)"
elif ! ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp'; then
  echo "== 4. 우리 스택 켜기 (선 채로, 토크 유지)"
  POLICY=policy_r1i docker/jetson/run.sh drive "$J" || exit 1
  # 고정 15 s 대신: 대시보드가 답하면 바로 (용접 프로그램은 드라이버가 명령을 받을 때까지 스스로 기다린다)
  for i in $(seq 1 30); do ssh "$J" "curl -s -m 1 -o /dev/null localhost:8080/state" && break; sleep 1; done
fi

# 정렬 바로 뒤(보드 직접): 팔이 이미 태그를 보고 있으므로 그 자리에서 잼 (고개 숙였다 올리기 없음, 12/20 사용자)
HERE_ARG=""; [ "$SKIP_ALIGN" != 1 ] && [ "$IO" = board ] && HERE_ARG="--tag_view here"
echo "== 5. 태그로 골 재고 YOLO 로 긋기 (--dist $DIST)"
IO="$IO" exec tools/jetson/weld_follow.sh --measure yolo --max_len "$MAX_LEN" --dist "$DIST" --tags "$TAGS" \
  --direction lr --end_margin_mm "${END_MARGIN_MM:-0}" --corr_limit_mm 100 --corr_gate_mm 150 $HERE_ARG $FAST_ARGS "$@"
