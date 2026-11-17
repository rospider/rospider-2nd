# rsp_bringup

이 저장소의 노드를 공식 스택 옆에서 띄우는 launch와 설정입니다.

**상태(2026-11-16): 대역 로봇으로 전체 실행 확인([tools/check_stack.sh](../../tools/check_stack.sh)). 실물에서는 아직 돌리지 않았습니다. 기본 설정으로는 로봇을 움직이지 않습니다**(`runner.enabled: false`, `servo_bridge.armed: false`).

```bash
ros2 launch rsp_bringup robot.launch.py                       # 센서 계층만
ros2 launch rsp_bringup robot.launch.py policy_dir:=<내보낸 정책 폴더>   # + 보행 정책(꺼진 채, 미리보기만)
ros2 launch rsp_bringup robot.launch.py fake:=true policy_dir:=...       # 로봇 대신 대역 노드
```

| 파일 | 내용 |
| --- | --- |
| `launch/robot.launch.py` | 노드 전부. 인자: `namespace`[rsp], `params`, `interfaces`, `urdf`, `servo_map`, `policy_dir`, `front_scan`, `fake` |
| `config/robot.yaml` | 모든 노드의 파라미터. 노드마다 한 블록. "to measure"는 실측 전의 사양값 |
| `config/interfaces_robot.yaml` | 우리 토픽 → 공식 토픽. **공식 이름을 아는 유일한 파일** |
| `config/fake_robot.yaml` | 대역 노드 설정(서 있는 로봇) |

## 구조

```
공식 스택                         rsp_sensors                    소비 노드 (모두 /rsp 아래)
/imu (imu_link) ───────────────▶ imu_adapter ─▶ /rsp/imu ──────▶ runner, leg_odom, scan_level, front_scan
/controller_manager/joint_states ▶ joint_state_adapter ▶ /rsp/joint_states ▶ runner, leg_odom
/ros_robot_controller/battery ──▶ battery_adapter ▶ /rsp/battery
/scan_raw ──────────────────────▶ scan_level ─▶ /rsp/scan (lidar_level)
/depth_cam/depth/* ─────────────▶ front_scan ─▶ /rsp/front_scan ─▶ runner
/rsp/cmd_vel ───────────────────▶ runner ─▶ /rsp/joint_targets ─▶ servo_bridge ─▶ /rsp/servo_preview
                                                                              └▶ /servo_controller (armed일 때만)
모든 토픽 ──────────────────────▶ sensor_monitor ─▶ /diagnostics
```

- **명령 토픽은 `/rsp/cmd_vel`입니다.** 공식 `/controller/cmd_vel`과 다른 이름이라, 공식 보행과 섞이지 않습니다.
- **다른 입력으로 바꾸기:** `interfaces_robot.yaml`을 복사해 토픽 이름을 바꾸고 `interfaces:=`로 넘깁니다. 노드와 `robot.yaml`은 그대로입니다.
- **센서 하나 빼기:** 해당 노드가 입력을 못 받으면 `sensor_monitor`가 stale로 알리고, 나머지는 계속 돕니다.

## 알아 둘 것

- PC 컨테이너에서 프로세스가 10개를 넘으면 CycloneDDS가 "Failed to find a free participant index"로 실패합니다. `docker/dds/cyclonedds_local.xml`로 한도를 올려 두었습니다(`compose.yaml`의 `CYCLONEDDS_URI`).
- 정책 실행에는 onnxruntime이 필요합니다. 젯슨에는 있고(1.22.0), PC의 ROS 이미지에는 없어 `check_stack.sh`가 `ws/pydeps`에 한 번 설치합니다.
