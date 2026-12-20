# 미션 한 번에 돌리기 (12/21): 명기 실물 단계 통합

명기(rospider-rl)가 실물에서 따로 돌리던 단계를 `tools/jetson/mission.py` 하나로 이어 돌립니다.
이 실행기는 젤슨 호스트에서 돌고, 동희 `rsp` 컨테이너(대시보드, AMCL과 Nav2, rsp_hw)는 켜 둔 채로 씁니다.
보드는 처음부터 끝까지 rsp_hw가 잡고 있습니다. 명기 스크립트는 `choi_ros.py`가 보드를 ROS로 바꿔 끼워서 고치지 않고 그대로 돌립니다.
rospider-rl의 고정 커밋은 `deps.repos`에서 `c6b9e66`으로 올렸습니다. 이 커밋에 turn_run.py와 go_stairs.py가 들어 있습니다.

## 흐름

```
S ─nav─▶ 계단 앞 20 cm ─climb─▶ 꼭대기 ─turn_top(-90°)─▶ 지그 정면 ─weld─▶ 선 채로 끝
                                                                         │
E ◀─nav_end(미구현)─ 바닥 ◀─descend(기본 꺼짐)─ 꼭대기 ◀─turn_back(+90°)───┘
   단계 사이마다: /state 확인 (기본자세인지, 배터리 11.1 V 이상인지) → 실패하면 멈추고 --from 을 알려 줌
```

## 단계별 담당

| 단계 | 기본 명령 (mission.py가 부름) | 저장소 · 파일 |
|---|---|---|
| nav | `docker exec rsp python3 /maps/go_stairs.py [--init x,y,도]` | rospider-rl `mapping/real_1221/tools/go_stairs.py` (rsp 컨테이너 안) |
| climb | `climb_stairs.py --speed 0.07` | 2nd `tools/jetson/climb_stairs.py` |
| turn_top | `choi_ros.py --script turn_run.py -- --deg=-90 --armed` | 2nd `tools/jetson/choi_ros.py` + rospider-rl `rl/deploy/turn_run.py` |
| weld | `choi_ros.py --script weld_run.py -- <README_weld 추천 인자> --stay-standing` | 2nd `choi_ros.py` + rospider-rl `rl/deploy/weld_run.py` |
| turn_back | `choi_ros.py --script turn_run.py -- --deg=90 --armed` | turn_top과 같습니다 |
| descend | `climb_stairs.py --down` (`--descend`를 줄 때만) | 2nd `climb_stairs.py` |
| nav_end | 없음 (자리만 있습니다) | 미구현 |

- `--top-deg`의 기본값은 -90입니다. 지그는 올라가며 볼 때 꼭대기 판 오른쪽에 있습니다(real_1221 README 1절). 맵에서 받은 각이 있으면 그 값을 넣습니다.
- weld는 `--weld-args`로 인자를 통째로 바꿀 수 있습니다. turn_back이 이어받을 수 있도록 기본값에 `--stay-standing`을 넣었습니다. 레이저를 켜기 전에 weld_run이 묻는 `y`는 `--yes`를 줘도 그대로 남습니다.
- 명령마다 덧붙일 인자는 `--nav-args`, `--climb-args`, `--turn-args`로 넘깁니다.
- 로그는 `~/rsp_ws/run/mission_<시각>/`에 남습니다. 단계별 출력은 `<n>_<단계>.log`에, 요약은 `summary.json`에 들어갑니다.

## 젤슨 배포

```bash
# 1) 명기 실행기: rospider-rl rl/deploy → ~/deploy  (choi_ros.py --deploy 기본값)
rsync -a third_party/rospider-rl/rl/deploy/ ubuntu@<젤슨>:~/deploy/
# 2) 맵과 go_stairs.py → ~/rsp_ws/maps  (컨테이너 안에서는 /maps)
rsync -a third_party/rospider-rl/mapping/real_1221/maps/ third_party/rospider-rl/mapping/real_1221/tools/go_stairs.py ubuntu@<젤슨>:~/rsp_ws/maps/
# 3) 2nd 젤슨 도구
rsync -a tools/jetson/ ubuntu@<젤슨>:~/rsp_ws/tools/jetson/
```

rsp 컨테이너는 real_1221 README 7절의 `docker run`으로 띄웁니다(`nav:=map map:=/maps/merged_1221_stairs.yaml`).
mission.py는 ROS 환경을 불러온 호스트 셸에서 돌립니다(`source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10`).

## 웹 용접 버튼

대시보드(`/`와 `/control`)의 보행 버튼 옆에 **용접 시작** 버튼이 있습니다. 누르면 확인 창이 뜨고, 확인하면 젯슨 호스트의 `tools/jetson/weld_listener.py`가 `weld_ros.py --deploy ~/deploy -- <mission.py WELD_ARGS> --yes`를 실행합니다.

- 호스트에서 돌리는 까닭: weld_run.py는 `~/deploy`, 호스트 파이썬 패키지, 호스트 카메라 토픽을 씁니다. 컨테이너는 호스트 네트워크를 같이 쓰므로 대시보드가 `127.0.0.1:8092`로 부릅니다. 그래서 `docker run` 마운트는 바꾸지 않았습니다.
- 인자는 mission.py weld 기본값(README_weld 0절 + `--armed --stay-standing`)과 같습니다. weld_run이 터미널에서 묻는 `y` 두 번은 웹 확인 창이 대신하므로 `--yes`로 넘깁니다. stdin은 `/dev/null`이라서, 묻는 곳이 남아 있으면 기다리지 않고 멈춥니다.
- 보행 중, 자세를 바꾸는 중, 비상 정지 중, 이미 용접 중이면 거부합니다. `~/deploy/weld_run.py`나 정책 파일이 없거나 리스너가 꺼져 있으면 그 이유를 화면에 띄웁니다.
- 비상 정지를 누르면 rosboard가 `/rsp/stop`을 받아 멈추고, 대시보드도 리스너에 SIGINT를 보냅니다.
- 상태는 `/state`의 `weld {running, rc, started, log}`에 들어가고, 로그는 `~/rsp_ws/run/weld_<시각>.log`에 남습니다.

배포할 때 할 일은 다음과 같습니다.

1. 위 3)처럼 `tools/jetson/`을 `~/rsp_ws/tools/jetson/`으로 복사합니다. weld_listener.py는 같은 폴더의 mission.py와 weld_ros.py를 씁니다.
2. 호스트에서 ROS 환경을 불러온 뒤 리스너를 켭니다.
   ```bash
   source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=10
   nohup python3 ~/rsp_ws/tools/jetson/weld_listener.py > ~/rsp_ws/run/weld_listener.log 2>&1 &
   ```
3. 대시보드 코드가 바뀌었으므로 새 이미지로 rsp 컨테이너를 다시 띄웁니다. 마운트는 그대로 둡니다.

## 실물에서 처음 돌릴 때

1. `python3 mission.py --dry-run`으로 명령을 눈으로 확인합니다.
2. `--only`로 한 단계씩 돌립니다. 순서는 `nav` → `climb` → `turn_top` → `weld` → `turn_back`입니다. 단계마다 로봇과 로그를 확인합니다.
3. 다 되면 `python3 mission.py --from nav --to weld`로 이어 돌립니다. `--yes`는 그다음에 씁니다.
4. 멈추면 화면에 나온 `--from <단계>`로 이어 갑니다.

## 알려진 위험

- **젤슨 시계가 1970년으로 돌아갑니다.** 전원을 새로 켜면 시계가 1970년에서 시작합니다. 그 상태로 컨테이너가 뜨면 odom이 깨집니다. `timedatectl`에서 synchronized가 yes가 된 뒤에 컨테이너를 켜거나 `docker restart rsp`를 합니다.
- **배터리 전압이 낮으면 보드가 응답하지 않습니다.** 10.9 V에서 다리가 안 움직였고 배터리 값도 사라졌습니다. 이때는 로봇 전원을 껐다 켜야 합니다. 그래서 mission.py는 11.1 V 미만이거나 배터리 값이 없으면 멈춥니다.
- **팔이 라이다를 가립니다.** 팔이 90°로 꺾여 있으면 라이다 점이 줄어 nav가 멈춥니다. nav 전에 팔을 치웁니다.
- **turn_run은 실물에서 검증하지 않았습니다.** turn360은 실물에서 썼지만 choi_ros로 감싼 90° 회전은 실물에서 돌려 보지 않았습니다.
- **climb의 방향 유지는 실물에서 검증하지 않았습니다.** 계단에서 10° 틀어지면 끝에서 약 0.4 m 옆으로 갑니다.
- **내려가기는 검증하지 않았습니다.** 그래서 descend는 기본으로 꺼 두었습니다.

## 확인 상태

동희 지시로 검증은 최소로만 했습니다. 로봇, 젤슨, OMEN, Docker, ROS는 띄우지 않았습니다.

| 항목 | 상태 |
|---|---|
| `mission.py` py_compile, `--help` | 통과 |
| `mission.py --dry-run` (climb_stairs.py와 choi_ros.py가 없어도) 7단계 명령 출력 | 통과 |
| `/state` 확인, 로그와 summary.json 쓰기, 멈춘 뒤 `--from` 안내 | 코드만 있고 돌려 보지 않았습니다 |
| choi_ros.py와 climb_stairs.py 연결 | 약속한 명령줄만 맞췄고 함께 돌려 보지 않았습니다 |
| 실물 nav (go_stairs) | 명기 12/21: Nav2 도착까지 했고, 마지막 맞추기는 가짜 로봇에서만 확인했습니다 |
| 실물 weld (weld_run 단독) | 명기 12/21: 판 203 mm와 241 mm에서 그었습니다. choi_ros로 감싸서는 아직입니다 |
| 실물 turn_top/turn_back, climb, descend, 전체 이어 돌리기 | 아직입니다 |
