# 보드에 올리기: 조종 보행, 노드 구조, 계단, 용접 가능성 (2026-12-03)

사용자 지시(12/03): 이제 보드(젯슨)에 올려 실제 보행과 ROS 노드로 작업을 하고 싶다.

1. 조종 가능한 전후진과 방향 전환, 6족 특유의 걸음
2. Nav2가 가능하도록 노드 단위로 관리하는 ROS 2 구조
3. 계단 오르기
4. 깊이 기반 용접이 실제로 가능한지
5. 엔드이펙터와 용접부의 간격을 계산할 수 있는지
6. 용접 엔드이펙터가 정해지지 않았으므로 매니퓰레이터는 가능한지만

**이 문서의 내용은 실물에서 돌려 보지 않았습니다.** 12/03에 젯슨은 연결되어 있지 않았습니다(192.168.55.1 응답 없음). 확인은 시뮬(Isaac), PC의 ROS 컨테이너에서 대역 로봇(`fake:=true`), URDF 기하 계산으로 했습니다. 로봇을 움직이는 단계는 그때마다 사용자의 지시로 합니다.

## 1. 요약

| # | 항목 | 지금 상태 | 근거 | 실물 전에 남은 것 |
| --- | --- | --- | --- | --- |
| 1 | 조종 보행 | **준비됨.** 게임패드(공식 수신기 `/ros_robot_controller/joy`)와 키보드 노드. 보행은 r1 정책(박자 1 Hz 삼각 걸음 + 학습한 관절 목표) | 3절: 실측 서보 조건 평가, 실행 노드 대조 PASS, 대역 로봇에서 조종 → 정책 18.18 Hz → 서보 미리 보기 | 서보 ID 1 무응답 수리, 18개 ID와 방향 재확인 |
| 2 | 노드 구조 | **준비됨.** `board.launch.py` 하나에 부분별 스위치(조종, SLAM/지도, 팔). 조종이 Nav2보다 우선 | 2절, 대역 로봇에서 전부 기동 | 젯슨에 Nav2 조종기 플러그인 2개가 있는지 |
| 3 | 계단 | **r1 하나로 평지와 5.6 cm 계단.** 실측 서보 조건에서 5.6 cm 0.98, 6.6 cm 0.92 (블라인드) | 3절 | 평지(R3) 통과 뒤 사용자가 정할 때 |
| 4 | 깊이 기반 용접 | **검출은 조건부로 가능, 지나가는 동안 깊이는 불가.** 보는 자세에서 카메라–용접선 0.364 m(최소 0.3 m에 여유 6 cm), 화소당 깊이 잡음 약 1.6 mm. 지나갈 때는 도구 끝이 카메라에서 0.2 m라 깊이가 안 나옴 | 5.1절 | 실제 시편(철판)의 깊이 영상: 반사·구조광 구멍 |
| 5 | 간격 계산 | **가능.** 두 방법: (가) 팔 모델로 항상 계산(오차 = 팔 모델 오차, 링크 1 %에 2 mm, 5 %에 11 mm, 불감대 최악 4 mm), (나) 레이저처럼 점을 찍는 도구면 영상 삼각측량(화소당 1.3~1.9 mm, 관절 2~4와 무관) | 5.2절, `rsp_arm/gap.py` | 도구가 정해지면 도구 끝 오프셋과 빔 보정 |
| 6 | 매니퓰레이터 | **가능.** 보는 자세와 45° 통과 경로가 실물 서보의 각도 제한 안에 들어감. 단, 시뮬의 보는 자세는 joint4가 ID 22의 제한 밖이었음(고침) | 5.3절 | 팔 서보 방향·영점, 팔 길이 실측 |

## 2. ROS 2 구조

```text
[공식 드라이버: vendor_drivers.launch.py]        [우리: rsp_bringup board.launch.py, 전부 /rsp 아래]
수신기 ─ /ros_robot_controller/joy ─▶ joy_teleop ─ cmd_vel_teleop ─┐
                                                                  ├▶ cmd_gate ─ cmd_vel ─▶ runner(r1) ─ joint_targets ─▶ servo_bridge ─┐
Nav2, visit_places(계단 구간) ─ /cmd_vel ──────────────────────────┘   (조종 우선, 한계, 시간 제한, stop)                         │
보드 ─ /imu, /controller_manager/joint_states ─▶ 센서 어댑터 ─▶ leg_odom ─▶ EKF ─▶ SLAM 또는 AMCL ─▶ Nav2                          │
라이다 ─ /scan_raw ─▶ scan_level ─────────────────────────────────────────────▲                                                  │
깊이 카메라 ─▶ arm/seam ─ gap, seam_marker, planned ─(execute)▶ arm/arm ─ joint_targets ─▶ arm/arm_servo_bridge ─┐                  │
                    └─(look)▶ goal_joints ─────────────────────▲                                                ▼                  ▼
                                                                                                      /servo_controller (공식 servo_controller)
```

| 부분 | 켜는 법 | 노드 |
| --- | --- | --- |
| 센서, 보행 | 항상 (`policy_dir`가 있으면 보행) | `robot.launch.py`: 어댑터 4개, `scan_level`, `sensor_monitor`, `runner`, `servo_bridge`, `leg_odom` |
| 명령 문 | 항상 | `cmd_gate` |
| 조종 | `teleop:=joy`(기본) / `none` | `joy_teleop`. 키보드는 따로: `ros2 run rsp_teleop key_teleop --ros-args -r __ns:=/rsp` |
| 자율주행 | `nav:=none`(기본) / `slam` / `map map:=...` | `nav_stack.launch.py`(EKF, slam_toolbox 또는 map_server + AMCL, Nav2), `places:=`이면 `visit_places` |
| 팔 | `arm:=true` | `arm.launch.py`: `arm`, `seam`, `arm_servo_bridge` |

```bash
ros2 launch rsp_bringup board.launch.py policy_dir:=$HOME/rsp_ws/policy/policy_r1                 # 손으로 걷기
ros2 launch rsp_bringup board.launch.py policy_dir:=... nav:=slam                                  # 손으로 걸으며 지도
ros2 launch rsp_bringup board.launch.py policy_dir:=... nav:=map map:=... places:=... visit_list:=a,b
ros2 launch rsp_bringup board.launch.py policy_dir:=... arm:=true                                  # + 팔 (미리 보기만)
```

| 정한 것 | 이유 |
| --- | --- |
| 부분마다 스위치가 있는 런치 하나(`board.launch.py`). 기존 `robot_nav.launch.py`는 그대로 둠 | 같은 런치로 손 조종 → 지도 → 자율주행 → 팔 순서로 하나씩 켬. 시뮬에서 쓰는 `nav_stack.launch.py`를 그대로 부름 |
| 조종 입력은 `cmd_gate`의 둘째 입력이고, 0.3초 안에 온 조종 명령이 Nav2보다 이김. 출처를 `source` 토픽으로 냄 | 사람이 언제든 넘겨받을 수 있어야 함. `twist_mux`는 젯슨에 있는지 모르고, 입력이 둘뿐이라 기존 문에 넣음 |
| 게임패드: L1을 누르는 동안만 걷고(데드맨), R1을 같이 누르면 최고 속도, select는 정지(래치), start는 해제. 스틱 배치는 공식 조이스틱 노드와 같음(왼쪽 세로 전후, 가로 옆걸음, 오른쪽 가로 회전) | 손을 떼면 멈춤. 수신기가 끊겨도 0.5초 뒤 멈춤. 공식 앱에 익숙한 사람이 그대로 씀 |
| 스틱 끝 = 정책이 학습한 범위(전진 0.18, 후진 0.10, 옆 0.08 m/s, 회전 0.5 rad/s) | `cmd_gate`의 한계와 같음. 정책은 그 밖을 평가한 적이 없음 |
| 다리 서보로 보내는 것은 런치 인자 `legs_armed:=true` + `ros2 param set /rsp/runner enabled true` 두 가지를 일부러 해야 함. 팔은 `arm_armed:=true` | 지금까지의 원칙 유지. 기본은 미리 보기 펄스만 나옴 |
| 팔 서보 출력은 다리와 같은 `servo_bridge`를 팔 서보 표(`servos_arm.yaml`)로 하나 더 띄움 | 새 코드 없이 같은 보호(한계, 한 틱 이동량, 시작 구간). 팔 속도는 `arm` 노드가 0.4 rad/s로 따로 제한 |
| `board.launch.py`가 부르는 런치 파일은 각자 범위를 닫음(`GroupAction(scoped=True)`) | 12/03 대역 시험에서 `robot.launch.py`의 `urdf`(보행 모델)와 `params`가 팔 런치의 같은 이름 인자로 새어, seam 노드가 팔 카메라 프레임이 없는 모델을 받고 죽었음 |
| 선택 부분의 패키지는 켤 때만 찾음 | `rsp_nav`가 `rsp_bringup`에 의존하므로 반대 의존을 만들지 않음 |

**대역 로봇 확인 (PC ROS 컨테이너, 12/03).** `board.launch.py fake:=true policy_dir:=.../policy_r1 nav:=slam arm:=true`로 띄웠습니다.

- `/rsp` 아래 노드 12개와 Nav2·SLAM 노드가 모두 떴습니다.
- 조종 명령 0.5 m/s → `cmd_gate`가 0.18로 잘라 `cmd_vel`로 냄.
- r1 실행 노드: `joint_targets` 18.18 Hz, 다리 서보 미리 보기 펄스가 나옴, 서보 브리지는 armed=False. (PC 컨테이너에는 onnxruntime이 없어 임시로 설치해서 확인. 젯슨에는 1.22가 있음, 11/07 기록)
- 팔: `goal_pose view_ahead` → 팔 미리 보기 펄스가 천천히 바뀜. `seam/look` → "0.364 m에서 봄", `seam/detect` → 대역 로봇의 깊이 영상(용접선 없음)에서 "평면이 둘 미만"으로 정상 거절.
- 대역 로봇은 걷지 않으므로 주행과 SLAM의 질은 확인한 것이 아닙니다.

## 3. 보행 정책: r1을 그대로 올린다

메인 정책은 r1(`data/outputs/scratch_stairs/r1.pt`, 5.6 cm 블라인드)입니다. r1은 실측 서보 조건(v2: 서보 속도 3.0~3.6 rad/s, 명령 지연 0~2틱, 관절 관측 = 명령값)으로 학습하지 않았고 내보낸 적도 없었습니다. 그래서 먼저 그 조건으로 평가했습니다(`tools/real_servo_check.sh`, 512대 × 시드 7, 블라인드, 전진 0.15 m/s).

| 5.6 cm 세트 단 높이 | 학습 조건 (v1) | 실측 서보 조건 (v2) | v2 넘어짐 |
| --- | --- | --- | --- |
| 16 / 26 / 36 mm | 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 0.98 | 0 / 0.2 / 1.4 % |
| 46 mm | 0.98 | 0.99 | 1.4 % |
| **56 mm** | **0.97** | **0.98** | 1.6 % |
| 66 mm | 0.95 | 0.92 | 7.4 % |

- 평지 명령(전진, 후진, 옆걸음, 대각, 제자리 회전, 호 17가지, 128대 × 15초): v2 조건에서도 넘어짐 0, 속도는 명령의 93~118 %로 v1과 같은 범위입니다. 후진 0.10은 v1 −0.102, v2 −0.093 m/s입니다.
- **결론: 재학습 없이 r1을 올립니다.** 시드 하나라 0.01~0.02 차이는 구분되지 않습니다. 66 mm는 v2에서 낮아지므로 계단은 5.6 cm까지로 둡니다.
- **내보내기:** `data/outputs/board/policy_r1` (관측 730, 18.18 Hz). 실행 노드 대조(`check_runner_parity.py --joints command`, v2 조건) PASS, 관절 목표 차이 최대 6e-8 rad. `policy.json`의 `actuator.training`은 내보낼 때의 변수(v2)이고 r1의 학습 조건이 아니어서 `deploy_note`에 적어 두었습니다.
- **블라인드로 돌림:** `front_scan:=false`(board 기본). 실행 노드는 앞 지도 입력에 0을 넣고, 이것이 학습 때의 블라인드와 같은 값입니다(`walk_v3.py`의 blackout = 0).
- **걸음:** 박자 1 Hz 고정(삼각 걸음 위상, `gait_hz`는 바꾸지 않음. r1은 1 Hz로만 학습). 정지 명령이면 박자가 멈추고 서 있음.
- **팔:** r1은 팔을 걷기 자세(`arm_walk_pulses`)로 고정한 모델로 학습했습니다. 걸을 때는 팔을 `walk` 자세에 둡니다.

## 4. 계단

- 같은 정책, 같은 명령입니다. 계단에서는 전진 0.15 m/s와 방향 유지만 평가했습니다(옆걸음·회전·후진은 계단 위에서 평가하지 않음).
- 손 조종: 계단 앞에서 정면으로 맞추고 L1 + 왼쪽 스틱 위로 천천히. 
- 자율: `visit_places`의 계단 구간(Nav2 없이 IMU 방향 유지로 직진, 층이 바뀌면 지도 바꿈)이 그대로 쓰입니다. 시뮬 결과는 [final-plan.md 8.7](final-plan.md)(6단 × 5.6 cm, 3 / 3).
- 실물에서 모르는 것: Madgwick 자세의 yaw가 계단 한 번 동안 얼마나 흐르는지, 정책이 실물 마찰에서 같은 높이로 발을 드는지. 시험 순서는 6절 B6.

## 5. 용접: 깊이 기반, 간격, 매니퓰레이터

계산은 URDF와 카메라 사양(Deptrum Aurora 930: 0.3~3 m, 정밀도 0.5 m에서 3 mm, 71 × 46°)으로 했습니다(`tools/gap_feasibility.py`). 작업물은 시뮬과 같은 필릿(용접선 `base_link` 앞 0.36 m, 0.05 m 아래, 로봇 앞을 가로질러 150 mm)입니다.

### 5.1 깊이 기반 용접이 실제로 가능한가

| 단계 | 깊이로 되는가 | 근거 |
| --- | --- | --- |
| 지나가기 전에 용접선 찾기 | **된다(조건부).** 팔을 뒤로 젖힌 보는 자세에서 카메라–용접선 0.364 m. 사양상 화소당 잡음 약 1.6 mm이고, 두 평면을 수천 점으로 맞추므로 시뮬(같은 잡음 모형)에서 용접선 오차 0.1~0.5 mm | `view_pose`(실물 서보 제한 안), final-plan 8.2, 8.5 |
| 지나가는 동안 간격 재기 | **안 된다.** 도구 끝(레이저 점 기준)이 카메라 앞 0.18~0.22 m로 최소 거리 0.3 m 안쪽 | `gap_feasibility.py` 2 |
| 지나가는 동안 옆 방향 보정 | 깊이 대신 컬러 영상(YOLO 용접선 + 레이저 점)으로 됨. 시뮬 레이저 점 RMS 1.4~1.8 mm | final-plan 8.5 |

실물에서 깊이 검출을 흔들 수 있는 것(시뮬에 없음):

1. **금속 표면.** 구조광은 반사가 강하거나 검은 표면에서 값이 빠집니다. 첫 시험은 무광 도장한 시편이나 판재로 하고, 실제 철판에서는 `depth_check`로 빈 화소 비율부터 봅니다.
2. **안쪽 모서리의 그림자와 다중 반사.** 투사기와 카메라의 기선(40 mm) 때문에 모서리 근처가 비거나 둥글게 나옵니다. 검출기는 모서리 8 mm 띠를 빼고 평면을 맞추므로 영향이 작을 것으로 보지만 실물 영상으로 확인해야 합니다.
3. **카메라 자세는 팔 명령 각도 + URDF.** 손-눈 보정이 없습니다. 링크 길이가 5 % 틀리면 용접선이 8 mm 틀리게 잡힙니다(시뮬). 팔 길이 실측과, 알려진 위치의 판으로 한 번 검증하는 일이 먼저입니다.
4. **깊이와 컬러의 정렬.** 공식 설정이 깊이에 적외선 카메라의 `camera_info`를 붙입니다(sensors.md 6). 깊이만 쓰는 검출에는 상관없고, 영상과 깊이를 함께 쓸 때 문제입니다.

### 5.2 엔드이펙터와 용접부의 간격을 계산할 수 있는가: 된다

`rsp_arm/gap.py`의 `seam_gap`이 한 점(도구 끝)의 용접선에 대한 위치를 나눕니다: 용접선을 따라(`along`, 양 끝 밖이면 `frac`이 0~1 밖), 옆(`side`), 모서리에서 이등분 방향으로의 거리(`standoff`), 두 면까지의 거리(`faces`). `seam` 노드가 10 Hz로 `gap` 토픽에 냅니다. 도구 끝을 얻는 방법이 둘입니다.

| 방법 | 도구 | 정밀도 (계산) | 무엇에 달렸나 |
| --- | --- | --- | --- |
| (가) 팔 모델 | 아무 도구. 도구 끝 오프셋만 파라미터(`tool`) | 서보 한 눈금(0.24°)에 끝이 1.1~1.4 mm, 불감대 2~3눈금이 같은 쪽으로 겹치면 4.1 mm. 링크 1 % 길면 2.2 mm, 5 %면 10.9 mm | 팔 길이·영점·처짐. 실측과 보정이 필요 |
| (나) 영상 삼각측량 | 표면에 점을 찍는 도구(레이저) | 점이 출구에서 30 / 50 / 70 mm일 때 화소당 1.28 / 1.59 / 1.92 mm. 점 중심을 0.2~0.3 화소로 찾으면 0.4~0.6 mm(추정, 미측정) | 카메라(link4)와 빔(link5) 사이의 짧은 고정 치수와 joint5뿐. 관절 2~4의 각도·길이 오차와 무관(시험으로 확인) |

- (나)의 보정: 카메라에서 출구까지 157 mm의 고정 치수를 URDF로 계산하면 그 부분의 치수 오차가 그대로 들어갑니다(모델 링크를 5 % 늘리면 출구 위치가 4 mm 바뀜). 그래서 빔을 카메라로 직접 잽니다. 평판을 0.3 m 이상에 놓아 깊이로 점의 3D 위치를 여러 거리에서 얻고 직선을 맞추거나(`fit_beam`), 가까운 구간은 판을 자 위에서 5 mm씩 옮기며 "점 화소 ↔ 거리" 표를 만듭니다.
- 깊이로 점의 거리를 직접 재는 방법은 지나가는 거리(0.2 m)에서는 안 됩니다(5.1).
- 엔드이펙터가 정해지면 할 일: `arm.yaml`의 `seam.tool`(link5 기준 끝 오프셋)을 넣고, 점을 찍는 도구면 빔 보정을 한 번 합니다.

### 5.3 매니퓰레이터는 가능한가: 된다(5자유도의 한계 안에서)

| 확인 | 결과 |
| --- | --- |
| 실물 서보 각도 제한 (11/17 실측: ID 19 20~980, 21 50~950, 22 80~980, 23 50~950) | URDF 한계(±2.09 rad)보다 좁음. **시뮬의 보는 자세는 joint4 −2.09 rad(펄스 1)라 ID 22가 못 감.** 제한을 넣어 다시 구하면 joint4 −1.759(펄스 80)에서 0.364 m로 봄(시뮬 0.392 m). 계획기가 이 제한을 쓰게 함(`Arm.clamp_to_servos`, `servos_arm.yaml`의 `limits`) |
| 45° 통과 경로 150 mm | 서보 제한 안에서 계획됨. 관절 범위 joint1 ±0.25, joint2 −0.85~−0.42, joint3 −1.57~−1.21, joint4 −0.38~−0.24 rad |
| 자유도 | 5축이라 도구 축은 늘 joint1을 지나는 수직면 안. 선이 로봇 앞을 가로질러야 하고, 양 끝에서 도구가 11~14° 돎(final-plan 8.2) |
| 팔 부하 | 팔 402 g에서 어깨 토크 약 0.6 N·m(HX-35H의 24 %, 추정). 도구 무게가 정해지면 다시 계산 |
| 열 | 목표와 실제가 몇 펄스 어긋나 멈추면 서보가 계속 힘을 써서 2분에 64 → 67 °C(11/17, ID 19). 작업 뒤에는 목표를 현재 위치로 다시 보내거나 토크를 푸는 절차가 필요 |
| 미확인 | 팔 서보 방향(전부 +1로 둠), 영점, 링크 길이, 팔 서보 속도·불감대 |

## 6. 올리는 순서

`tools/jetson/deploy.sh [정책 폴더] [ssh 대상]`이 `~/rsp_ws`에 패키지 10개와 정책을 rsync하고, 젯슨에서 빌드하고, 하드웨어 없이 도는 시험과 필요한 패키지(slam_toolbox, robot_localization, Nav2 조종기 플러그인 2개, servo_controller_msgs, onnxruntime)를 확인합니다. 공식 파일은 건드리지 않습니다. 기록은 `data/outputs/board/deploy_*.log`.

| 단계 | 하는 일 | 로봇 | 통과 기준 |
| --- | --- | --- | --- |
| B0 | `deploy.sh`. 빠진 패키지 목록 확인. 서보 ID 1 응답, 18개 ID 추적(`trace_servo_ids.py`), coxa RM 방향 | 안 움직임 | 빌드·시험 통과, 빠진 것의 대안 결정 |
| B1 | (사용자 확인 뒤) 공식 자동 시작을 내리고 공식 드라이버만. `board.launch.py` 기본(무장 안 함). 게임패드로 `source`, `cmd_vel`, 다리 미리 보기 펄스 확인 | 안 움직임 | L1을 떼면 0.5초 안에 0, select로 정지 래치 |
| B2 | 받침대: `legs_armed:=true`, `enabled true`. 서기, 제자리, 전후, 회전 | 받침대 | 정지 뒤 0.5초 안에 멈춤, 서보 온도 기록(`run_recorder.py`) |
| B3 | 바닥 손 조종: 직진 2 m, 후진 1 m, 360° 회전, 옆걸음. 줄자로 재서 `leg_odom` `cmd_ratio` 맞춤 | 바닥 | 넘어짐 없음, 주행 거리 오차 5 % 안 |
| B4 | 손 조종 + `nav:=slam`으로 방 한 바퀴, 지도 저장 | 바닥 | robot-stack R4와 같음 |
| B5 | `nav:=map` + 장소 방문 | 바닥 | robot-stack R5와 같음 |
| B6 | 5.6 cm 계단: 손 조종 오르기 → `visit_places` 계단 구간 | 계단 | 사용자가 정할 때 |
| A1 | `arm:=true` 미리 보기: `walk`, `view_ahead` 펄스가 예상과 같은지 | 안 움직임 | 펄스 차이 ±5 안 |
| A2 | (사용자 확인 뒤) `arm_armed:=true`, 몸을 받친 채 `walk` ↔ `view_ahead` 천천히 | 팔만 | 서보 제한·충돌 없음. 팔 길이 실측(관절 사이 거리) |
| A3 | 시편 앞에서 `look` → `detect`. 시편 위치를 자로 재서 검출과 비교 | 팔만 | 용접선 위치 오차 기록(목표 5 mm 안) |
| A4 | `plan` → `planned`를 RViz로 확인. 도구가 정해진 뒤 `execute`를 모서리에서 20 mm 띄운 경로로 먼저 | 팔만 | `gap`의 standoff와 자로 잰 값 비교 |

## 7. 이번에 만든 것

| 파일 | 내용 |
| --- | --- |
| `src/rsp_teleop/` (새 패키지) | `joy_teleop`, `key_teleop`, `core.py`(매핑, 시험 5개), `config/teleop.yaml` |
| `src/rsp_nav/rsp_nav/cmd_gate.py` | 조종 입력 우선(`pick`), `source` 토픽. 시험 1개 추가 |
| `src/rsp_bringup/launch/board.launch.py` | 최상위 런치. `robot.launch.py`에 `armed` 인자 |
| `src/rsp_arm/rsp_arm/gap.py`, `motion.py` | 간격 분해, 삼각측량, 빔 보정 / 관절 이동과 궤적 재표본. 시험 11개 |
| `src/rsp_arm/rsp_arm/arm_node.py`, `seam_node.py`, `launch/arm.launch.py`, `config/arm.yaml` | 팔 노드 둘과 런치 |
| `src/rsp_arm/rsp_arm/kinematics.py` | `clamp_to_servos`: 서보에 저장된 각도 제한으로 관절 범위를 좁힘 |
| `src/rsp_description/config/servos_arm.yaml` | 팔 서보 표(ID 19~23, 방향, 각도 제한) |
| `tools/real_servo_check.sh` | 정책을 학습 조건과 실측 서보 조건으로 블라인드 평가 |
| `tools/gap_feasibility.py` | 5절의 계산 |
| `tools/jetson/deploy.sh` | 젯슨에 올리고 빌드·확인 |
| `data/outputs/board/` | `r1_servo_check/`, `policy_r1/`, `export_r1.log`, `parity_r1.log` |

## 8. 하지 않은 것

- 실물에서 아무것도 돌리지 않았습니다(젯슨 미연결).
- 레이저 점을 영상에서 찾는 노드(시뮬 `sim_weld.py`에만 있음), YOLO 용접선 노드, `run_arm_task` 액션. 도구가 정해진 뒤에 합니다.
- 서서 팔을 쓸 때의 몸 흔들림, 걸은 뒤 몸 바로잡기를 보행 정책으로 하는 것(final-plan 8.6의 한계 그대로).
- r1 평가는 시드 하나입니다.
