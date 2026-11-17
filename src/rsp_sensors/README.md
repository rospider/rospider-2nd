# rsp_sensors

센서 계층입니다. 공식 스택이 내는 토픽을 표준 ROS 2 메시지와 표준 좌표계로 바꾸고, 모든 센서의 주기와 상태를 감시하고, 실측과 보정에 쓰는 읽기 전용 도구를 둡니다. **이 패키지의 어떤 노드도 로봇에 명령을 보내지 않습니다.**

센서 목록, 사양, 근거는 [docs/design/sensors.md](../../docs/design/sensors.md)에 있습니다.

**상태(2026-11-16): 단위 시험 9개 통과, 대역 로봇(`rsp_sim_io fake_robot`)으로 전체 실행 확인. 실물에서는 아직 돌리지 않았습니다.**

## 노드

| 실행 파일 | 입력 → 출력 | 하는 일 |
| --- | --- | --- |
| `imu_adapter` | `imu_in` → `imu` (`sensor_msgs/Imu`, base_link) | 보정(자이로 편향, 가속도 행렬과 편향) → TF로 읽은 장착 회전으로 base_link로 변환 → 공분산 |
| `joint_state_adapter` | `joint_states_in` → `joint_states` | 다리 관절만 정해진 순서로, 속도를 채움. 공식 값은 **명령값**이라 `frame_id`에 `commanded`를 적음 |
| `battery_adapter` | `battery_in` (`UInt16` mV) → `battery` (`sensor_msgs/BatteryState`) | 전압, 잔량 비율(전압에 선형) |
| `sensor_monitor` | 설정한 모든 토픽 → `/diagnostics` | 주기, 주기 흔들림, 지연(수신 시각 − 헤더 시각), frame_id. `report`를 주면 YAML로 저장하고 끝남 |

라이다 수평 보정은 [rsp_scan_level](../rsp_scan_level/README.md), 깊이 영상 → 앞 높이 격자는 [rsp_policy_runner](../rsp_policy_runner/README.md)의 `front_scan`이 맡습니다.

## 원칙

- **토픽 이름은 전부 상대 이름입니다.** 공식 토픽과의 연결은 [rsp_bringup](../rsp_bringup/README.md)의 `interfaces_robot.yaml` 한 파일에만 있습니다. 다른 드라이버나 시뮬로 바꿀 때는 그 파일만 바꿉니다.
- **숫자는 설정 파일과 URDF에서 읽습니다.** IMU 장착 회전은 TF(`base_link ← imu_link`), 보정값과 공분산은 `robot.yaml`, 감시할 토픽과 기대 주기도 `robot.yaml`입니다.
- **계산은 `core.py`에 있고 ROS 없이 시험합니다.** 노드는 메시지를 옮기기만 합니다.

## 실측과 보정 도구 (로봇은 서 있기만 하면 됨)

정해진 시간 동안 듣고, YAML을 쓰고, 끝납니다. 절차와 판정 기준은 [sensors.md](../../docs/design/sensors.md)의 "실측과 보정 절차"에 있습니다.

```bash
# IMU: 자이로 편향과 잡음, 가속도 잡음과 크기, 중력 방향(장착 회전 확인)
ros2 run rsp_sensors imu_static_calib --ros-args -r imu_in:=/ros_robot_controller/imu_raw \
    -p duration:=60.0 -p output:=imu.yaml -p params_output:=imu_calib.yaml
# 라이다: 주기, 각도 범위, 유효 빔 비율, 빔별 거리 잡음
ros2 run rsp_sensors scan_check --ros-args -r scan:=/scan_raw -p output:=scan.yaml
# 깊이 카메라: 해상도, CameraInfo의 시야각, 유효 비율, 최소 거리, 잡음
ros2 run rsp_sensors depth_check --ros-args -r depth:=/depth_cam/depth/image_raw \
    -r camera_info:=/depth_cam/depth/camera_info -p output:=depth.yaml
# 모든 센서의 주기와 지연
ros2 run rsp_sensors sensor_monitor --ros-args --params-file <robot.yaml> -p report:=rates.yaml
```

`imu_calib.yaml`은 `imu_adapter`의 파라미터 파일 형식이라 그대로 넘기면 됩니다. 관절 영점은 [tools/servo_zero.py](../../tools/servo_zero.py)로 봅니다.

## 시험

```bash
./rospider shell "cd /home/dev/rospider/src/rsp_sensors && python3 -m pytest -q test"
./rospider shell "bash /home/dev/rospider/tools/check_stack.sh /home/dev/rospider/data/outputs/hz18/policy"
```
