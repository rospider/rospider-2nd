# 실물 로봇: 빌드와 노드 구성 (2026-11-24)

시뮬에서 확인한 자율주행 스택([nav-plan.md](nav-plan.md))을 실물 ROSpider에 올리는 방법입니다. 지금까지의 기록(11/05~11/17 젯슨 확인, 11/17 받침대 위 구동, 11/23~24 시뮬 자율주행)을 모아 정했습니다.

**12/03 갱신:** 보드에 올리는 최상위 런치(`board.launch.py`), 조종, 팔 노드, 메인 정책 r1과 단계 B0~B6, A1~A4는 [board-plan.md](board-plan.md)에 있습니다. 아래 R0~R6은 그 바탕입니다.

**이 문서의 내용은 실물에서 돌려 보지 않았습니다.** 11/24에 젯슨은 꺼져 있었고, 로봇을 움직이는 일은 그때마다 사용자의 지시가 있어야 합니다. 실물에서 확인해야 하는 것은 6절에 모았습니다.

## 1. 지금 있는 것

| 항목 | 상태 | 근거 |
| --- | --- | --- |
| 젯슨 | Orin Nano 8GB, L4T R36.4.3, Ubuntu 22.04, ROS 2 Humble(공식 스택), Fast DDS, 도메인 10 | [JETSON_SETUP.md](../jetson/JETSON_SETUP.md) |
| 공식 스택 | 부팅 때 `start_app_node.service`가 `bringup.launch.py`를 띄움: 보드 드라이버, 서보 컨트롤러, 공식 보행, 공식 EKF, 라이다, 깊이 카메라, 조이스틱, 앱, 음성 | 같은 문서, 공식 소스 사본 `local/archive/hiwonder-rospider` |
| 우리 폴더 | `~/rsp_ws`에 패키지 7개와 정책 `clock_3`을 올려 빌드함(11/17). 그 뒤 추가된 `rsp_nav`, `rsp_arm`과 11/18 이후의 변경은 올라가 있지 않음 | [jetson-changes.md](../issues/jetson-changes.md) 7번 |
| 실물에서 해 본 것 | 읽기 전용 실측, 받침대 위에서 평지 정책 2번(9초, 11초) | [2026-11-17 기록](../experiments/2026-11-17-robot-readonly-measurement.md) 16절 |
| 실물에서 안 해 본 것 | 바닥에서 걷기, 다리 주행 거리계, 스캔 수평 맞춤, SLAM, Nav2, 계단 | |
| 시뮬에서 확인한 것 | 실물 센서 조건의 방에서 SLAM + Nav2로 장소 방문, 저장한 지도 + AMCL, 계단 연결 구간 | [nav-plan.md](nav-plan.md) 5절 |
| 고장 | 서보 ID 1(`tibia_LF`)이 읽기에 응답하지 않음(11/17). 움직이는지는 보지 못함 | 11/17 기록 2절, 16.1절 |

## 2. 빌드

### 2.1 정한 방식: 젯슨의 `~/rsp_ws`에 소스를 올려 그 자리에서 빌드

| 결정 | 이유 |
| --- | --- |
| 공식 스택과 같은 호스트 환경(Humble, Python 3.10)에서 `colcon build` | 11/17에 이 방식으로 빌드해 받침대 구동까지 했음. 우리 패키지는 모두 Python이거나 설정 파일뿐이라 젯슨에서 빌드해도 1분 안쪽 |
| 공식 워크스페이스를 먼저 source 하고 그 위에 빌드 | `servo_controller_msgs`, `ros_robot_controller_msgs`가 공식 워크스페이스에 있음. 공식 드라이버의 launch 파일도 거기서 찾음 |
| 기존 파일은 바꾸지 않고 `~/rsp_ws`에만 추가 | 11/17 사용자 지시. `rm -rf ~/rsp_ws`로 전부 되돌아감 |
| Docker 방식([final-plan.md](final-plan.md) 4절)은 뒤로 미룸 | 그 계획은 자체 서보 드라이버(`rsp_hw`)와 호스트 변경 5가지를 전제로 하는데 둘 다 아직 없음. 지금 목표(실물에서 걷기와 자율주행 확인)에는 필요하지 않음. 통합 단계에서 다시 정함 |

### 2.2 순서

```bash
# (PC) 소스와 정책을 올립니다. 젯슨은 USB-C로 연결(192.168.55.1).
J=ubuntu@192.168.55.1
rsync -a --delete --exclude __pycache__ \
  src/rsp_description src/rsp_sensors src/rsp_scan_level src/rsp_odom src/rsp_policy_runner \
  src/rsp_bringup src/rsp_nav src/rsp_sim_io src/rsp_arm  $J:~/rsp_ws/src/
rsync -a data/outputs/scratch_v2/policy_c3  $J:~/rsp_ws/policy/        # 평지 정책 (3절의 표)

# (젯슨) 공식 환경 위에 빌드합니다. 공식 .zshrc가 ROS와 공식 워크스페이스를 source 합니다.
cd ~/rsp_ws && colcon build --symlink-install
source ~/rsp_ws/install/setup.zsh
python3 -m pytest src/rsp_scan_level/test src/rsp_odom/test src/rsp_policy_runner/test -q   # 하드웨어 없이 도는 시험
```

- **시계.** 젯슨의 시계는 부팅마다 2026-03-05나 1970년으로 돌아갑니다. 한 기계 안에서 도는 ROS에는 문제가 없지만, PC에서 RViz로 볼 때는 두 기계의 시각이 달라 TF가 맞지 않습니다. 세션마다 `sudo date -s "$(PC의 시각)"`으로 맞추거나(재부팅하면 사라짐), 파일로 기록해 PC에서 봅니다(아래).
- **PC에서 보기.** 처음에는 실시간 RViz 대신 젯슨에서 `ros2 bag record`로 기록하고 지도 파일과 함께 PC로 가져와 봅니다. 공식 스택은 Fast DDS / 도메인 10이고 PC 컨테이너의 설정과 다르므로, 실시간 연결은 따로 맞춰 본 뒤에 씁니다.
- **필요한 패키지(6절 확인 1).** 공식 스택이 `slam_toolbox`, Nav2, `robot_localization`을 쓰므로 젯슨에 있을 것으로 봅니다. 우리 설정이 쓰는 `nav2_rotation_shim_controller`와 `nav2_regulated_pure_pursuit_controller`가 설치돼 있는지는 확인하지 못했습니다. 없으면 인터넷이 없는 젯슨에 패키지를 넣어야 하고(호스트 변경이라 사용자 확인), 또는 Nav2의 기본 조종기(DWB)로 설정을 바꿉니다.

## 3. 공식 스택과 함께 돌리는 방법

공식 스택 전체를 켜 둔 채로는 자율주행을 돌릴 수 없습니다.

| 문제 | 내용 |
| --- | --- |
| TF 충돌 | 공식 `ekf_filter_node`가 `odom → base_footprint`를 냅니다(11/17 실측). 우리 EKF도 같은 변환을 내야 하고, 한 변환을 두 노드가 내면 Nav2가 쓸 수 없습니다. 공식 EKF의 입력은 공식 보행의 명령이라, 우리 정책으로 걸을 때는 값도 맞지 않습니다 |
| 계산 자원 | 공식 스택만으로 CPU 6코어가 모두 40~55 %, 메모리 4.2 GB(11/17). 음성, 앱, 조이스틱, 시연 노드가 대부분 |
| 안전 | 공식 보행(`move_controller`), 조이스틱, 앱, 9090 포트가 살아 있어 다른 경로로 다리 명령이 들어갈 수 있음 |

**정한 것: 세션을 시작할 때 공식 자동 시작 스택을 내리고, 공식 드라이버만 우리 launch로 다시 띄웁니다** ([vendor_drivers.launch.py](../../src/rsp_bringup/launch/vendor_drivers.launch.py)). 공식 파일은 바꾸지 않고 공식 launch 파일을 그대로 불러 씁니다.

| 띄우는 공식 노드 | 내는 것 |
| --- | --- |
| `ros_robot_controller` (보드) | `/ros_robot_controller/imu_raw`, 배터리, 서보 버스 |
| `imu_calib` + `imu_filter_madgwick` | `/imu` (자세 포함) |
| `servo_controller` | `/servo_controller` 입력, `/controller_manager/joint_states` |
| `robot_state_publisher` (공식 URDF) | TF `base_footprint → base_link → lidar_frame …` |
| LD19 드라이버 + 거리 필터 | `/scan_raw`, `/scan` |
| 깊이 카메라 (`camera:=true`일 때만) | `/depth_cam/...` |

띄우지 않는 것: 공식 EKF와 `odom_publisher`, 공식 보행 `move_controller`, 시작 동작 `init_pose`(동작 `01`), 조이스틱, 앱, rosbridge, 영상 서버, 음성, 팔 기구학.

```bash
# (젯슨) 세션 시작. 공식 스택을 내리는 것은 로봇의 실행 상태를 바꾸는 일이라 그때마다 사용자 확인 뒤에 합니다.
sudo systemctl stop start_app_node.service        # 파일은 바뀌지 않고, 재부팅하면 다시 뜹니다
ros2 launch rsp_bringup vendor_drivers.launch.py  # 드라이버만
```

- **서 있는 로봇의 토크.** 공식 스택을 내려도 서보는 마지막 목표를 유지할 것으로 보지만(보드가 유지), 확인하지 않았습니다. 처음에는 받침대 위에서 합니다.
- **일어서기.** 공식 `init_pose`를 띄우지 않으므로 일어서는 동작은 우리 쪽에 있어야 합니다. 지금은 서보 브리지의 시작 구간(현재 자세에서 2초에 걸쳐 정책의 첫 목표로)뿐이고, 바닥에 엎드린 자세에서 이것으로 일어설 수 있는지는 해 보지 않았습니다. 처음 몇 번은 공식 스택으로 세운 뒤에 내리는 순서로 합니다(6절 확인 4).

## 4. 노드 구성

```text
[공식 드라이버]                    [우리: rsp_bringup robot.launch.py]                 [우리: rsp_nav nav_stack.launch.py]
보드 ─ /imu ────────────────────▶ imu_adapter ─ /rsp/imu ──┬──────────────────────▶ EKF ─ TF odom→base_footprint ─┐
     ─ /controller_manager/      joint_state_adapter       │                         ▲                             │
        joint_states ───────────▶  ─ /rsp/joint_states ─┬──┼─▶ leg_odom ─ /rsp/leg_odom                            ▼
라이다 ─ /scan_raw ─────────────▶ scan_level ───────────┼──┼─ /rsp/scan ─────────▶ slam_toolbox 또는 map_server + AMCL ─ TF map→odom
                                  (IMU로 수평 맞춤)      │  │                                                       │
                                                         ▼  ▼                                                       ▼
서보 ◀─ /servo_controller ─ servo_bridge ◀─ /rsp/joint_targets ─ runner(정책) ◀─ /rsp/cmd_vel ─ cmd_gate ◀─ /cmd_vel ─ Nav2, visit_places(계단 구간)
        (armed일 때만)                                            (enabled일 때만)
```

| 노드 | 패키지 | 하는 일 | 시뮬에서 같은 자리에 있던 것 |
| --- | --- | --- | --- |
| `imu_adapter`, `joint_state_adapter`, `battery_adapter`, `sensor_monitor` | `rsp_sensors` | 공식 토픽을 `/rsp/...`의 표준 메시지로 | `sim_bridge` |
| `scan_level` | `rsp_scan_level` | 스캔을 IMU로 수평에 맞추고 바닥 빔을 버림. `scan_hold`를 받으면 출력을 멈춤(계단) | 같은 노드 |
| `runner` | `rsp_policy_runner` | 보행 정책(ONNX). 입력은 `/rsp/cmd_vel` 하나 | 시뮬레이터 안의 정책 |
| `servo_bridge` | `rsp_policy_runner` | 관절 목표 → 한계 → 펄스 → `/servo_controller` | 시뮬레이터 |
| `leg_odom` | `rsp_odom` | 관절 명령값과 걸음 박자로 다리 주행 거리 | 같은 노드 |
| `cmd_gate` | `rsp_nav` | `/cmd_vel`을 정책이 학습한 범위로 자르고, 작은 명령은 0으로, 0.5초 끊기면 0으로 | `sim_bridge` 안의 같은 처리 |
| `ekf_filter_node` | `robot_localization` | 다리 주행 거리(속도) + IMU 회전 속도 → `odom → base_footprint` | 같은 설정 |
| `slam_toolbox` 또는 `map_server` + `amcl` | | 지도 만들기 또는 저장한 지도에서 위치 추정 | 같은 설정 |
| Nav2 (`planner`, `controller`, `behavior`, `bt_navigator`) | | NavFn + Rotation Shim + RPP, 최고 0.15 m/s | 같은 설정 |
| `visit_places` | `rsp_nav` | 장소 목록을 차례로 가고, 계단 구간을 Nav2 없이 걷고, 층이 바뀌면 지도를 바꿈 | 같은 노드 (`use_truth: false`) |

실행 (모두 `~/rsp_ws`를 source 한 뒤):

```bash
ros2 launch rsp_nav robot_nav.launch.py policy_dir:=$HOME/rsp_ws/policy/policy_c3                      # 지도 만들기
ros2 launch rsp_nav robot_nav.launch.py policy_dir:=... map:=$HOME/rsp_ws/maps/lab.yaml \
     places:=places_lab.yaml start:=home visit_list:=door,desk,home                                    # 저장한 지도에서 장소 방문
ros2 launch rsp_nav robot_nav.launch.py fake:=true                                                     # 하드웨어 없이(대역 로봇) 구성만 확인
```

**11/24 확인:** `fake:=true policy_dir:=.../policy_c3`로 PC의 ROS 컨테이너에서 띄웠습니다. Nav2 노드 4개가 active, `slam_toolbox`가 지도를 내고 TF `map → … → lidar_level`이 이어졌고, `/rsp/scan` 10 Hz, `/rsp/cmd_vel` 20 Hz(`cmd_gate`)가 나왔습니다. `runner`만 죽었는데 PC 컨테이너에 `onnxruntime`이 없어서입니다(젯슨에는 1.22가 있음, 11/07 기록). 대역 로봇은 걷지 않으므로 주행은 확인한 것이 아닙니다.

**다리가 움직이려면 두 가지를 일부러 켜야 합니다.** `runner`는 `enabled: false`, `servo_bridge`는 `armed: false`로 시작합니다([robot.yaml](../../src/rsp_bringup/config/robot.yaml)). 둘을 켜기 전에는 Nav2가 명령을 내도 `/rsp/servo_preview`에 미리 보기 펄스만 나옵니다.

| 결정 | 이유 |
| --- | --- |
| 시뮬과 실물이 `nav_stack.launch.py` 하나를 같이 씀 | 시뮬에서 확인한 설정이 실물에서 도는 설정과 같아야 함. 다른 것은 `use_sim_time`뿐 |
| 속도 명령은 `cmd_gate` 한 곳을 지나 정책으로 감 | 시뮬에서는 이 처리가 `sim_bridge` 안에 있었고 실물에는 없었음. 정책은 0.05 m/s 아래와 학습 범위 밖의 명령을 평가한 적이 없음 |
| 실물에서는 `use_sim_time`을 쓰지 않음 | 시뮬의 시계 문제(시뮬이 벽시계보다 느림, nav-plan 5.2)는 실물에 없음. 대신 드라이버가 붙이는 시각이 측정 시각과 맞는지가 문제(6절 확인 6) |
| 어떤 정책으로 걷는가는 단계마다 다름(5절) | 평지 정책 `policy_c3`는 내보내기와 시뮬 대조가 끝났고 카메라가 필요 없음. 계단 정책(`f15`, `f18`)은 깊이 카메라의 앞 높이 격자와 팔을 숙인 자세가 필요하고 아직 내보내지 않았음 |

## 5. 실물 시험 순서

앞 단계가 통과해야 다음으로 갑니다. 로봇이 움직이는 단계(R2부터)는 그때마다 사용자의 지시로 합니다.

| 단계 | 하는 일 | 로봇 | 통과 기준 |
| --- | --- | --- | --- |
| R0 | 6절의 읽기 전용 확인 | 안 움직임 | 표의 항목이 모두 채워짐 |
| R1 | `~/rsp_ws` 다시 올려 빌드, `fake:=true`로 구성 확인, 공식 드라이버만 띄워 `sensor_monitor`로 주기 확인 | 안 움직임 (공식 스택을 내리는 것은 확인 후) | 모든 스트림 정상, TF `odom → … → lidar_frame`이 하나로 이어짐 |
| R2 | 받침대 위: `policy_c3`로 서기, 제자리 걸음, `cmd_gate`의 정지와 시간 제한 확인 | 받침대 위 | 정지 명령 뒤 0.5초 안에 멈춤 |
| R3 | 바닥: 직진 2 m, 제자리 360° 회전 2번씩. 줄자와 바닥 표시로 실제 이동을 재서 `leg_odom`의 `cmd_ratio`를 맞춤. `body_height` 실측 | 바닥, 사람이 옆에서 | 주행 거리 오차 5 % 안, 회전 오차 5° 안 |
| R4 | 손으로 들고 다니지 않고, 원격 명령으로 방을 한 바퀴 걸으며 SLAM. 지도 저장 | 바닥 | 벽이 겹치지 않는 지도, 출발점으로 돌아왔을 때 추정 위치 0.15 m 안 |
| R5 | 저장한 지도 + AMCL + Nav2로 장소 3곳 방문 (시뮬의 N4) | 바닥 | 3곳 모두 0.15 m 안, 2번 |
| R6 | 계단 | 계단 | **R0~R5를 마친 뒤, 사용자가 정할 때.** 시뮬에서 f18이 6단 16 cm를 32번 중 30번, 18 cm를 24번 중 18번 오름. 18 cm 왕복은 6번 중 1번이라 18 cm 계단은 대상이 아님. 방향 유지가 0.3초 늦으면 16 cm가 16번 중 10번으로 떨어지므로 IMU와 명령 경로의 지연을 먼저 잼 (nav-plan 5.5) |

## 6. 실물에서 먼저 확인할 것 (읽기만)

| # | 확인 | 방법 | 왜 |
| --- | --- | --- | --- |
| 1 | Nav2, slam_toolbox, robot_localization과 조종기 플러그인 2개가 설치돼 있는가 | `ros2 pkg list \| grep -E "nav2_(rotation_shim\|regulated)\|slam_toolbox\|robot_localization\|nav2_amcl"` | 없으면 2.2의 대안 |
| 2 | 공식 launch 파일의 패키지와 파일 이름이 사본과 같은가 | `ros2 pkg prefix ros_robot_controller peripherals servo_controller rospider_description`, 각 `launch/` 목록 | `vendor_drivers.launch.py`는 사본을 보고 썼음 |
| 3 | `~/rsp_ws`에 지금 무엇이 있는가 | `ls ~/rsp_ws/src ~/rsp_ws/policy` | 11/17의 것을 덮어쓰기 전에 |
| 4 | 공식 스택을 내리면 서보 토크와 자세가 어떻게 되는가 | 받침대 위에서, 사용자 확인 뒤 | 3절의 순서를 정함 |
| 5 | 서보 ID 1 | `tools/jetson/read_servos_ros.py` | 응답이 없으면 수리가 먼저 |
| 6 | 라이다 스캔의 시각: 헤더 시각이 마지막 빔의 시각인가, 빔 순서가 뒤집혀 있는가 | 로봇을 손으로 천천히 돌리며 `scan_level`의 출력에서 벽이 휘는지 봄(R3에서) | `stamp_is_end`, `beams_reversed`는 드라이버 소스로만 정했음. 시뮬에서 시각이 11 % 틀렸을 때 방향 추정 오차가 5°였음(nav-plan 5.2) |
| 7 | 라이다가 몸에 가려지는 범위 | `/scan_raw`에서 가까운 값이 계속 나오는 각도 | 시뮬은 뒤쪽 120~240°를 가렸음(11/17 실측) |
| 8 | 걷는 동안 CPU와 메모리 (공식 드라이버 + 우리 스택 + Nav2) | `tegrastats` | 공식 스택 전체일 때의 수치만 있음 |

## 7. 시뮬과 실물이 다른 점

| 시뮬에서 한 것 | 실물에서는 |
| --- | --- |
| 출발 위치와 초기 위치를 시뮬의 참값에서 받음 | 로봇을 바닥에 표시한 출발 자리(`start:=home`)에 놓고 시작. `visit_places`의 `use_truth: false`가 이 방식이고, 시뮬에서도 이 방식으로 돌려 확인함(nav-plan 5.5) |
| 도착 오차를 참값으로 잼 | 바닥 표시와 줄자로 잼. 기록 파일에는 추정 위치만 남음 |
| 넘어짐을 참값(위치가 튐)으로 앎 | IMU 기울기가 60°를 넘은 채 0.5초 가면 넘어진 것으로 보고 주행을 끝냄. 45°를 한 번 넘는 것으로 하면 계단을 정상으로 오르는 중에도 걸림(시뮬 6번 중 3번) |
| 두 층의 지도를 같은 좌표로 맞춤(참값) | 층마다 지도의 좌표가 따로. 계단을 건넌 뒤의 초기 위치는 그 층 지도에 등록한 "계단 출구" 장소 |
| 계단 위쪽 끝이 지도에 빈 곳으로 나옴(라이다가 낭떠러지를 못 봄) | 위층 지도에 계단 끝을 따라 금지선을 그림(`tools/map_keepout.py`). 2D 라이다로는 내려가는 단을 볼 수 없으므로 반드시 필요 |
| 계단에서 방향 유지를 IMU 자세의 yaw로 함. 시뮬의 IMU 자세는 참값 | 실물의 자세는 Madgwick 필터의 출력(자력계 없음). 계단 한 번(20~30초) 동안 yaw가 얼마나 흐르는지 재야 함. 주행 거리계의 yaw(2D EKF)는 몸이 20~30° 숙은 동안 약 15° 틀어져 쓰지 않음 |
| 다리 주행 거리계의 배율은 시뮬에서 잰 값 | R3에서 다시 잼. 바닥 재질에 따라 미끄러짐이 다름 |
| 배터리, 서보 온도 없음 | 걷는 중 전압이 10.6 V까지 내려갔음(11/17, 받침대). `battery_adapter`의 경고를 보고, 10.5 V 아래에서는 멈춤 |
