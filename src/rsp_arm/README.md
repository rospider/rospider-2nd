# rsp_arm

ROSpider 팔의 기구학과 팔 끝 선 추종입니다(용접선 추종 모사, [final-plan.md](../../docs/design/final-plan.md) 8절). **12/03부터 ROS 노드 둘(`arm`: 자세·궤적, `seam`: 용접선·간격·계획)과 `launch/arm.launch.py`가 있습니다([board-plan.md](../../docs/design/board-plan.md) 2, 5절). 12/17과 12/20에 실물 팔로 지그 용접선 30 cm를 처음부터 끝까지 추종했습니다([final-plan.md](../../docs/design/final-plan.md) 8.30, 8.31, 실행은 [`tools/jetson/weld_follow.sh`](../../tools/jetson/weld_follow.sh)).** 12/01에 필릿 용접선 추종을 Isaac에서 돌렸습니다([final-plan.md 8.2](../../docs/design/final-plan.md)).

| 파일 | 내용 |
| --- | --- |
| `rsp_arm/kinematics.py` | URDF(`rospider.urdf`)에서 읽은 순기구학, 수치 역기구학. 끝점 위치와 도구 숙임 각도(수평 아래로 몇 도)를 제어하고 `joint5`는 주어진 값으로 둠. `Arm.freeze(k, 각도)`(12/10)는 관절 하나를 그 각도에 묶음(2번 관절 서보를 목업으로 바꾼 경우): 나머지 세 관절로 끝점 위치만 맞추고, 숙임 각도는 요청값에서 15° 안이면 받아들임 |
| `rsp_arm/follow.py` | 직선·곡선 경로, 점마다 역기구학, 서보 모형, 추종 시뮬과 오차 계산 |
| `rsp_arm/seam.py` | 깊이 점에서 필릿 용접선(두 면의 교선) 찾기, 깊이 잡음 모형 |
| `rsp_arm/weld.py` | 필릿 한 번 지나가기: 보는 자세, 경로 계획(접근·멈춤·본 구간·후퇴), 채점 |
| `rsp_arm/gap.py` | 도구 끝과 용접선의 간격(따라, 옆, 모서리에서의 거리, 두 면까지), 레이저 점 삼각측량, 빔 보정 (board-plan 5.2) |
| `rsp_arm/motion.py` | 관절 이동(속도 제한), 궤적 재표본, 격자 반올림·앞서 보내기 (board-plan 10) |
| `rsp_arm/arm_node.py`, `seam_node.py` | ROS 노드 (board-plan 2) |
| `rsp_arm/seam_image.py` | 컬러 영상의 용접선(키포인트 → 직선)으로 끝점의 옆 방향 보정량 계산 |
| `rsp_arm/seam_yolo.py` | YOLO pose(ONNX) 실행, 키포인트 → 3D 용접선. 선 양옆 깊이로 두 면을 맞춰 두 면이 만나는 선을 씀(키포인트 자리 깊이는 모서리라 비거나 튐); 키포인트가 그 선에서 4 px 넘게 벗어나면 키포인트 깊이로 (12/20) |
| `rsp_arm/dot_follow.py` | 실물 추종의 측정과 보정 (12/17~20): 레이저 점 후보(`find_spots`)와 반사 거르기(`pick_spot`), 점 삼각측량(`look`), 보정한 빔과 깊이 용접선(`beam_gap`) 또는 YOLO 용접선(`yolo_gap`)의 가장 가까운 점, 보정기(`DotCorrector`) |
| `test/test_seam.py`, `test/test_weld.py`, `test/synth_fillet.py` | 합성 깊이 영상(광선 추적)으로 검출 12개, 계획·채점·영상 보정 6개 |
| [`tools/run_weld_task.sh`](../../tools/run_weld_task.sh) | 걷기 → 계단 → 용접선 추종 → 복귀를 시뮬 세 번으로 이어 돌림 (final-plan 8.6) |
| [`rl/scripts/weld_seam_data.py`](../../rl/scripts/weld_seam_data.py), [`weld_seam_train.py`](../../rl/scripts/weld_seam_train.py) | 용접선 키포인트(YOLO pose) 학습 자료 생성, 학습과 검증 (final-plan 8.3) |
| [`rl/scripts/weld_seam_real_labels.py`](../../rl/scripts/weld_seam_real_labels.py) | 실물 녹화(bag)에서 깊이로 YOLO pose 라벨 자동 생성. 레이저에 가린 곳도 모서리 끝까지 이음, 확인용 겹친 그림 (final-plan 8.31) |
| [`rl/scripts/sim_weld.py`](../../rl/scripts/sim_weld.py) | Isaac에서 검출 → 계획 → 추종 → 채점 (결과는 final-plan 8.2) |
| `test/test_arm.py` | 8개. 전체 55개: `PYTHONPATH=src/rsp_arm python3 -m pytest src/rsp_arm/test` |
| [`tools/jetson/test/test_weld_follow.py`](../../tools/jetson/test/test_weld_follow.py) | 가짜 로봇(합성 지그 깊이, 실제 빔 오프셋)으로 `weld_follow.py` 조준·통과 3개 |
| [`tools/arm_follow_sim.py`](../../tools/arm_follow_sim.py) | 시뮬 실행과 결과표 |

## 용접선 추종의 선택지 (`rl/scripts/sim_weld.py`)

| 인자 | 뜻 |
| --- | --- |
| `--laser` | 봉 대신 [레이저 홀더](../../hardware/laser_tool/README.md). 끝점은 포인터 50 mm 앞의 레이저 점 |
| `--detect depth` (기본) / `yolo` / `nominal` | 지나가기 전: 깊이의 두 평면 교선 / 컬러 영상의 선을 예상 높이 평면에 되쏨 / 보지 않고 예상 위치 |
| `--servo <모델>` `--servo_mode line` / `dot` | 지나가는 동안: 용접선과 계획이 기대한 자리의 차이(팔 모델 필요) / 영상에서 찾은 레이저 점을 용접선 위로(팔 모델 불필요, `--laser` 필요) |
| `--arrive dx,dy,dyaw` | 걸어서 도착한 자리의 오차에서 시작: 보고, 몸을 바로잡고, 다시 봄 |
| `--model_scale 1.05` | 계획에 쓰는 팔 모델을 실제보다 5 % 길게 |

결과 비교는 final-plan 8.5에 있습니다. 지금 가장 나은 조합은 `--laser --detect depth --servo <모델> --servo_mode dot`입니다.

## 정한 것과 이유

- **5자유도라 자세는 숙임 각도 하나만 제어합니다.** `joint1`이 수직축, `joint2`~`joint4`가 한 평면에서 굽히고, `joint5`는 그리퍼를 돌립니다. 끝점의 방향을 다 정할 수는 없습니다.
- **`joint2`~`joint4`는 −y축으로 돕니다.** 앞으로 굽히는 쪽이 음수입니다. 세 관절의 합이 −(90° + 숙임 각도)입니다.
- **역기구학의 시작값은 해석해로 줍니다.** 임의의 시작값에서는 관절 한계(±2.09 rad)에 걸려 풀 수 있는 점도 실패했습니다. 경로를 따라갈 때는 직전 해에서 시작합니다.
- **서보 모형은 다리 서보 실측값(11/17)을 씁니다.** 한 눈금 0.24°, 불감대 2~3눈금, 지연 80 ms입니다. 불감대는 "목표가 불감대보다 멀어져야 움직이고 그만큼 뒤처진다"는 불리한 쪽으로 넣었습니다. 팔 서보(HTS-20H, HX-35H, HX-12H) 자체는 재지 않았습니다.
- **물리는 없습니다.** 중력에 의한 처짐, 링크 유격, 진동은 들어 있지 않습니다.

## 결과 (11/18)

`base_link` 기준 수평면 위의 선, 끝점 속도 10 mm/s, 명령 20 Hz, 불감대 5회 추첨. 단위 mm.

| 경로 (z = 0, 앞쪽 0.22 m) | 조건 | 옆 오차 RMS (평균 / 최악) | 옆 오차 최대 | 높이 오차 RMS | 평균 속도 mm/s |
| --- | --- | --- | --- | --- | --- |
| 직선 200 mm, 가로 | 서보 모형 | 1.19 / 1.96 | 2.74 | 1.05 | 10.0 |
| | + 카메라 보정 | 0.34 / 0.40 | 1.58 | 1.02 | 10.0 |
| | 팔이 5 % 김 | 7.63 / 7.67 | 10.42 | 4.51 | 10.4 |
| | 팔이 5 % 김 + 카메라 | 0.37 / 0.45 | 1.79 | 4.43 | 10.4 |
| 곡선 200 mm (반지름 150 mm) | 서보 모형 | 1.46 / 2.06 | 2.85 | 1.20 | 10.0 |
| | + 카메라 보정 | 0.32 / 0.36 | 1.66 | 1.19 | 10.0 |
| | 팔이 5 % 김 | 6.82 / 6.87 | 9.55 | 4.46 | 10.5 |
| | 팔이 5 % 김 + 카메라 | 0.42 / 0.48 | 2.40 | 4.51 | 10.5 |

- 목표(옆 오차 RMS 5 mm, 속도 10 mm/s ±30 %)는 **팔 길이가 맞으면 카메라 없이도**, **팔 길이가 5 % 틀리면 카메라 보정이 있어야** 넘습니다.
- 카메라 보정은 옆 방향만 고칩니다. 팔 길이가 틀리면 높이 오차 4.5 mm가 그대로 남습니다. 표면에서 끝점까지의 거리는 깊이 값이나 팔 길이 실측으로 따로 맞춰야 합니다.
- 카메라 보정은 "끝점의 옆 오차를 10 Hz, 잡음 0.5 mm로 잰다"고 가정한 것입니다. 영상에서 선을 찾는 부분은 만들지 않았습니다.
- 순간 속도는 눈금 때문에 계단처럼 움직여 표준편차가 2~3 mm/s입니다.

## 닿는 범위 (URDF 링크 길이 기준)

- **가로 직선 200 mm:** 앞쪽 0.20~0.23 m, 높이 −0.03~+0.10 m에서 숙임 70°로 닿습니다. 0.26 m는 50°, 0.29 m는 30°로 눕혀야 합니다.
- **로봇에서 멀어지는 방향의 직선:** 숙임 각도를 고정하면 75~95 mm밖에 안 됩니다. 높이 +0.10 m에서 숙임 50°일 때만 190 mm입니다. 200 mm 선은 로봇이 선과 나란히(선이 로봇 앞을 가로지르게) 서야 합니다.
- 숙임 60° 이상에서 앞쪽 0.20 m보다 가까운 점은 `joint3`이 한계(−2.09 rad)에 걸립니다.

## 아직 없는 것

- 레이저 점·YOLO 용접선을 찾는 ROS 노드, `run_arm_task` 액션 (ROS 노드 `arm`, `seam`은 12/03에 추가)
- 물리 시뮬(Isaac)에서의 확인, 팔 서보 실측, 팔 길이 실측
