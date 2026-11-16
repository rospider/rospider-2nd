# rsp_odom

접촉 센서 없이 다리 기구학과 IMU로 몸 속도를 구해 `robot_localization`에 넣는 패키지입니다. 센서를 읽고 추정값을 발행할 뿐, 로봇을 움직이지 않습니다. 설계와 근거는 [docs/design/v5-plan.md](../../docs/design/v5-plan.md) F절입니다.

**상태(2026-11-16): 통과 기준(주행 거리 오차 5 %)을 아직 넘지 못했습니다.** 전진과 호 주행만 근처이고 후진과 옆걸음은 크게 틀립니다. 원인은 실제 발 미끄러짐으로 확인했습니다: 땅에 닿은 발을 정확히 알아도 4~17 % 틀립니다(11/16, `tools/foot_slip.py`). 수치는 v5-plan.md 6절에 있습니다. 이 상태로 내비게이션에 연결하지 않습니다.

| 파일 | 내용 |
| --- | --- |
| `rsp_odom/core.py` | ROS 없는 핵심. 디딘 발의 변위에서 몸 변위를 구함(`LegOdometry`), 관절마다 읽은 시각으로 보간(`JointTrack`) |
| `rsp_odom/kinematics.py` | URDF에서 다리 정기구학. 학습 쪽 `leg_kin.py`와 같은 코드이고 시험이 둘을 대조함 |
| `rsp_odom/leg_odom_node.py` | ROS 2 노드. `/joint_states`, `/imu`, `/rsp/gait_phase` → `/leg_odom`(twist만), TF `base_footprint → base_link` |
| `config/ekf.yaml` | `robot_localization` 설정 제안. 다리에서 `vx, vy`만, IMU에서 요 각속도만 |
| `test/test_core.py` | ROS·Isaac 없이 도는 시험 8개 |

## 확인 방법

- `python3 -m pytest src/rsp_odom/test` (ROS 컨테이너)
- 시뮬 대조: `./rospider rl rl/scripts/record_odom.py --ckpt <정책> --out <npz>`로 걸음을 기록하고, `python3 tools/eval_leg_odom.py <npz> --mode robin`으로 실제 몸 이동과 비교

## 아직 안 된 것

- 노드와 EKF 설정은 ROS에서 실행해 보지 않았습니다(문법 확인만).
- 서보 드라이버(`rsp_hw`)가 관절마다 읽은 시각을 내보내야 합니다. 지금은 `/joint_states`의 시각 하나를 모든 관절에 씁니다.
