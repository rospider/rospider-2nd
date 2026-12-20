#!/usr/bin/env bash
# [12/20, choi rospider-rl ff9bce4 rl/deploy/weld_yolo_tag 에서 가져옴] AprilTag 두 장으로 다리 자리 맞추기(choi weld_run.py)
# + 우리 weld_follow.sh --tags (YOLO, TensorRT) 를 한 번에 (PC 에서 실행). 로봇이 걷고 팔·레이저가 움직인다: 사용자 지시가 있을 때만.
#   1. 서보 보드를 쓰는 다른 프로그램이 있으면 멈춘다 (우리 rsp 컨테이너는 다리 토크 풀고 지운다, 카메라는 그대로)
#   2. choi 정렬 코드(weld_run.py, rsp_deploy, weld_B 정책)를 젯슨 ~/rsp_ws/weld/deploy 로 복사 (그쪽 /home/ubuntu/deploy 는 그대로)
#   3. align_fast.py (= choi weld_run.py, 우리 기본자세(r1i)로 서고 다리 움직임 ALIGN_SPEED 배) --survey-only --align auto
#      --align-x-mm $ALIGN_X : 태그를 보며 다리로 옮겨 골 가운데를 몸통 앞 ALIGN_X mm·정면·평행(±4 mm, ±1°)에 두고,
#      팔 거두고 **선 채로 토크 유지** (12/20 사용자: 앉으면 틀어진다. 다리가 스톨·과열이면 그때만 앉음)
#   4. 우리 스택(drive) 을 켠다. 드라이버는 켜질 때 서보를 움직이지 않으므로 선 자세 그대로 넘어간다 (토크 안 풂)
#   5. weld_follow.sh --measure yolo --max_len 0.24 --dist $DIST : 태그로 골을 다시 재고, 계획, 조준, YOLO 로 고치며 긋기
#
#   tools/jetson/weld_tag_walk.sh --plan_only     자리 맞추기까지 하고, 긋기는 계획만 (레이저 안 켬)
#   tools/jetson/weld_tag_walk.sh                 자리 맞추기 + 실제로 긋기
#   ALIGN_X=470 DIST=0.25 ALIGN_SPEED=1.3 J=ubuntu@10.30.13.147  (기본값) — 다른 값은 앞에 붙여서
#   SKIP_ALIGN=1 tools/jetson/weld_tag_walk.sh    자리 맞추기를 건너뛰고 4~5 만
# 판 높이는 정하지 않는다: 태그(골 위 62.5 mm)로 매번 잰다. Ctrl+C: 단계 3 은 weld_run 이 팔·다리를 내리고 끝,
# 단계 5 는 레이저 끄고 팔을 그 자리에 둔다.
set -uo pipefail
cd "$(dirname "$0")/../.."
export J="${J:-ubuntu@10.30.13.147}"
ALIGN_X="${ALIGN_X:-470}"
DIST="${DIST:-0.25}"
TAGS="${TAGS:-2:100:62.5,3:-100:62.5}"
SRC="${DEPLOY_SRC:-local/archive/rospider-rl/rl/deploy}"   # choi의 rospider-rl (git pull 해 둘 것)
SKIP_ALIGN="${SKIP_ALIGN:-0}"
STAND_POSE_JSON="${STAND_POSE_JSON:-data/outputs/board/policy_r1i/policy.json}"   # 정렬 때 설 자세 = 우리 기본자세
ALIGN_SPEED="${ALIGN_SPEED:-1.3}"   # 12/20 사용자: choi 정렬보다 약간 빠르게 (다리 움직임 시간 / 1.3)
# ALIGN_YES=1: weld_run 의 "다리가 일어선다, y" 확인을 묻지 않음 (사용자가 이미 지시했을 때)

echo "== 1. 서보 보드 확인 ($J)"
other=$(ssh "$J" "pgrep -af 'ripple_run|wave_res_run|weld_run|align_fast|stairs_run|run_policy|deploy_v' | grep -v pgrep")
if [ -n "$other" ]; then
  echo "다른 프로그램이 로봇을 쓰고 있다 — 그쪽에서 끝낸 뒤 다시:"; echo "$other"; exit 1
fi
if [ "$SKIP_ALIGN" != 1 ] && ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp'; then
  echo "  우리 rsp 컨테이너가 켜져 있다: 다리 토크 풀고 지운다 (카메라·라이다는 그대로)"
  ssh "$J" "curl -s -m 5 -X POST localhost:8080/mode -d '{\"do\":\"torque_off\"}'"; echo
  sleep 2
  ssh "$J" "docker rm -f rsp" >/dev/null || exit 1
  sleep 2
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
  ssh -tt "$J" "zsh -ic 'cd $WD && ALIGN_POSE=$WD/$(basename "$STAND_POSE_JSON") ALIGN_SPEED=$ALIGN_SPEED python3 align_fast.py $WD --policy policy/weld_B.npz --armed --survey-only \
--align auto --align-x-mm $ALIGN_X --marker-dict DICT_APRILTAG_36h11 --marker-mm 35 --markers $TAGS --base-height 0.135 ${ALIGN_YES:+--yes}'"
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "자리 맞추기가 끝까지 안 됐다 (종료 코드 $rc) — 위 메시지를 보고 로봇을 대강 옮긴 뒤 다시. 긋기는 하지 않는다"; exit $rc
  fi
fi

echo "== 4. 우리 스택 켜기 (선 채로, 토크 유지)"
if ! ssh "$J" 'docker ps --format "{{.Names}}" | grep -qx rsp'; then
  POLICY=policy_r1i docker/jetson/run.sh drive "$J" || exit 1
  sleep 15
fi

echo "== 5. 태그로 골 재고 YOLO 로 긋기 (--dist $DIST)"
exec tools/jetson/weld_follow.sh --measure yolo --max_len 0.24 --dist "$DIST" --tags "$TAGS" "$@"
