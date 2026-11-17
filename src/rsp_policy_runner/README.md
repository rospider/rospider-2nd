# rsp_policy_runner

학습한 v3 / v3V 보행 정책을 ROS 2에서 돌리는 노드입니다. PC와 젯슨에서 같은 코드를 씁니다. **이 패키지는 기본 설정으로 로봇을 움직이지 않습니다.** 정책 노드의 출력은 관절 목표 토픽뿐이고, 서보 브리지는 `armed: true`일 때만 공식 서보 토픽으로 보냅니다(기본은 미리보기 토픽만). 실물 구동은 별도 승인이 필요합니다(`docs/jetson/JETSON_SETUP.md`).

| 파일 | 내용 |
| --- | --- |
| `rsp_policy_runner/core.py` | ROS 없는 핵심: `policy.json` 계약, 삼각보행 사전(학습과 같은 식), 관측 빌더(항목별 이력 5, 오래된 것부터), 안전 제한 |
| `rsp_policy_runner/runner_node.py` | ROS 2 노드. `imu`(base_link), `cmd_vel`, `joint_states`, `front_scan` → `joint_targets` (정책 주기). 토픽은 상대 이름이고 `rsp_bringup`이 `/rsp` 아래에 둠. `residual_scale`로 보정 비율을 실행 중에 바꿈 |
| `rsp_policy_runner/perception.py` | 깊이 점 → 앞 높이 격자(v3V 정책 입력), 중앙선 추종 각속도 명령 |
| `rsp_policy_runner/front_scan_node.py` | ROS 2 노드. `depth` + `camera_info` + `imu` + TF → `front_scan`, `front_scan_unseen`. 격자는 `policy.json`에서 읽음 |
| `rsp_policy_runner/servo_map.py` | 관절각(rad) ↔ 버스 서보 펄스. 표는 `rsp_description/config/servos.yaml`(ID, 방향, 영점 오프셋)에서 읽음 |
| `rsp_policy_runner/servo_bridge.py` | ROS 2 노드. `joint_targets` → 펄스. 기본은 `servo_preview`만, `armed: true`면 `servo_command`(실물에서는 `/servo_controller`로 연결). 시작할 때는 `joint_states`의 현재 자세에서 `start_s`(2초)에 걸쳐 목표로 옮김 |
| `test/test_core.py` | ROS·Isaac 없이 도는 시험 |
| `config/runner.yaml` | 노드만 따로 돌릴 때의 파라미터. 평소 설정은 `rsp_bringup/config/robot.yaml` |

## 정책 파일

`rl/scripts/export_policy.py`가 `policy.onnx`(관측 정규화 포함)와 `policy.json`을 만듭니다. `policy.json`에 관절 순서, 기립 자세, 행동 배율, 사전 보행 상수, 관측 항목 순서·크기·배율·이력, 앞 높이 격자 좌표가 들어 있습니다. 노드는 이 두 파일만 읽고, 관측 차원이 맞지 않으면 시작하지 않습니다.

## 확인 방법

- `python3 -m pytest src/rsp_policy_runner/test` (ROS 컨테이너): 관측 배치·이력, 사전 보행 위상과 방향, 안전 제한, 높이 격자, 합성 깊이 영상 → 격자, 중앙선 명령, 서보 변환과 영점 오프셋, URDF 관절 한계 (10개)
- `./rospider rl rl/scripts/check_runner_parity.py --policy_dir <export> --task Rsp-Stairs-v3`: 시뮬 상태를 이 코드에 넣어 시뮬 관측·관절 목표와 비교. 2026-11-09 v3 평지 모델에서 관측 차이 0(위상 1e-5), 관절 목표 차이 6e-6 rad로 PASS

## 실물에서 아직 확인할 것

- `/imu` 축과 base_link의 관계. 변환은 `rsp_sensors imu_adapter`가 TF로 하고, `imu_static_calib`로 중력 방향을 확인
- `/joint_states`의 관절 이름·부호·영점이 URDF와 같은지 (서보 영점 교정)
- 서보 되읽기 주기와 지연 (`joint_source`)
- 깊이 카메라가 앞 높이 격자를 보는지. 계산으로는 걷기 팔 자세에서 v3V 격자가 한 칸도 안 보입니다(`tools/camera_coverage.py`, `docs/design/deployment.md`)
- coxa RM(ID 12) 방향과, 다리 묶음 재조립 뒤 18개 ID 배치
