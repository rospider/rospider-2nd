# 시뮬에서 SLAM, 팔 선 추종 (2026-11-18)

사용자 지시(11/18 "sim 상에서 현재 움직임으로 slam이나 nav2 가능한지, 그리퍼로 용접 시뮬레이션도 가능한지" → "진행")로 한 일입니다. 실물과 젯슨은 건드리지 않았습니다.

**결론**

- **SLAM:** 평지 정책 c3로 걷는 움직임에서 2D 라이다 SLAM이 됩니다. 5 × 4 m 방을 두 바퀴(35 m, 280초) 도는 동안 위치 오차 RMS 3.5 cm, 최대 10 cm, 방향 오차 RMS 1.0°입니다. 다리 주행 거리 추정만으로는 경로의 7~8 %, 방향 72~79°가 틀어지는데 SLAM이 이를 바로잡습니다.
- **Nav2:** 아직 돌리지 않았습니다. 시뮬과 ROS를 실시간으로 잇는 연결이 없어서입니다(아래 4절).
- **팔 선 추종:** 서보 모형 계산에서 200 mm 직선·곡선의 옆 오차 RMS 1.2~1.5 mm입니다. 물리 시뮬은 아직입니다. 내용은 [rsp_arm README](../../src/rsp_arm/README.md)와 [final-plan.md 8.1](../design/final-plan.md)에 있습니다.

## 1. 방법

시뮬(Isaac)과 ROS를 실시간으로 잇지 않고, **녹화한 뒤 재생**했습니다. 걸음의 흔들림이 SLAM에 미치는 영향을 보는 데는 이것으로 충분하고, 만들 것이 적습니다.

| 단계 | 무엇 | 파일 |
| --- | --- | --- |
| 방 | 5 × 4 m, 벽 높이 0.4 m, 가운데 칸막이(문 1 m), 상자 3개. 바닥과 벽을 한 메시로 만듦(Isaac Lab의 광선 센서는 정적 메시 하나만 맞힘) | `rl/source/rsp_rl/rsp_rl/tasks/room.py` |
| 라이다 | LD19 자리(`base_link` + (0.1016, 0.0002, 0.0352) m), 한 층 449빔, 12 m, 몸과 같이 기울어짐, 거리 잡음 1 cm | 같은 파일 |
| 녹화 | `Rsp-Scratch-v2` 정책 c3, 로봇 1대. 참 위치를 읽는 경유점 추종기가 전진 0.15 m/s, 회전 ±0.5 rad/s 이내로 조종 | `rl/scripts/record_room.py` |
| 재생 | 녹화를 우리 토픽(`scan_raw`, `imu`, `joint_states`, `gait_phase`, `cmd_vel`)으로 실시간 발행하고 추정 결과를 기록 | `src/rsp_sim_io/rsp_sim_io/room_replay.py` |
| 스택 | `scan_level` → `leg_odom` → EKF → `slam_toolbox`. 실물에서 돌릴 노드 그대로 | `src/rsp_bringup/launch/room_slam.launch.py`, `config/slam_room.yaml` |
| 평가 | 추정 경로를 참 경로에 한 번의 회전·이동으로 겹친 뒤 오차 계산, 그림 | `tools/eval_room_slam.py`, `tools/plot_room_slam.py` |

```bash
env RSP_MODEL=rospider_walk RSP_WEIGHTS= ./rospider rl rl/scripts/record_room.py \
  --ckpt /home/dev/rospider/data/outputs/scratch_v2/c3.pt --out /home/dev/rospider/data/outputs/room/c3_2laps.npz --laps 2
./rospider shell "cd /home/dev/rospider && source ws/install/setup.bash && ros2 launch rsp_bringup room_slam.launch.py \
  file:=/home/dev/rospider/data/outputs/room/c3_2laps.npz out:=/home/dev/rospider/data/outputs/room/c3_2laps_legs_strict"
./rospider shell "cd /home/dev/rospider && python3 tools/eval_room_slam.py data/outputs/room/c3_2laps_legs_strict"
```

## 2. 결과

녹화: 5115틱(281초), 경유점 24개 모두 도착, 넘어짐 0. 경로 35.2 m.

| 주행 거리 | 루프 닫기 | SLAM 위치 오차 RMS / 최대 | SLAM 방향 오차 RMS | 주행 거리만의 끝점 오차 |
| --- | --- | --- | --- | --- |
| 다리 + EKF | 엄격 (채택) | **0.035 / 0.101 m** | 1.0° | 2.55 m (7.3 %), 방향 −72° |
| 다리 + EKF | 끔 | 0.028 / 0.111 m | 0.9° | 2.74 m (7.8 %), 방향 −79° |
| 다리 + EKF | 기본값 | 0.517 / 1.185 m | 2.1° | 2.78 m (7.9 %) |
| 참값 | 엄격 | 0.005 / 0.014 m | 0.3° | 0 |
| 참값 | 끔 | 0.008 / 0.019 m | 0.3° | 0 |
| 참값 | 기본값 | 0.986 / 1.659 m | 1.7° | 0 |

![다리 주행 거리 + 엄격한 루프 닫기](img/2026-11-18-room-slam-legs.png)

- **걸음의 흔들림은 SLAM을 막지 않습니다.** 참값 주행 거리에서 5~8 mm이므로 스캔 수평 보정과 스캔 맞추기 자체는 문제가 없습니다.
- **다리 주행 거리 추정은 여전히 나쁘지만 SLAM에는 쓸 만합니다.** 7~8 % 틀려도 스캔 맞추기가 3.5 cm로 고칩니다. `rsp_odom` README의 "이 상태로 내비게이션에 연결하지 않는다"는 판단은 이 방 크기에서는 완화할 수 있습니다. 벽이 멀거나 특징이 없는 곳(긴 복도, 넓은 공간)에서는 확인하지 않았습니다.
- **방향이 72~79° 틀어지는 것은 따로 봐야 합니다.** EKF의 방향은 자이로 적분인데, 재생에서는 IMU가 정책 주기(18 Hz)로만 나갑니다(실물 46 Hz). 걸을 때의 흔들림이 18 Hz에서 접혀 들어갔을 가능성이 있습니다. 확인하지 않았습니다.

## 3. 겪은 문제

- **라이다 거리의 기준점:** Isaac Lab 광선 센서의 `pos_w`는 붙인 몸통의 위치이고, 장착 오프셋은 `ray_starts`에 들어 있습니다. 거리를 `pos_w`에서 재서 모든 빔이 최대 0.10 m 틀렸습니다. 방 구조로 직접 계산한 거리와 비교해 찾았고, 고친 뒤 차이의 중앙값이 0.8 cm(넣은 잡음 수준)입니다.
- **잘못된 루프 닫기:** `slam_toolbox` 기본값(탐색 3.0 m, 응답 0.35/0.45)에서는 참값 주행 거리로도 1 m 틀렸습니다. 방의 좌우 절반(각 2.45 × 4 m)이 비슷해서 반대쪽 절반과 루프를 닫은 것입니다. 루프 닫기를 끄면 8 mm가 되는 것으로 확인했습니다. `slam_room.yaml`에서 탐색 1.5 m, 응답 0.5/0.65, 사슬 15로 조였습니다. **비슷하게 생긴 공간이 반복되는 실제 장소에서도 같은 일이 생길 수 있습니다.**

![기본 루프 닫기 설정에서의 실패](img/2026-11-18-room-slam-default-loop.png)

- **경로가 상자에 걸림:** 처음 경로는 상자와 0.25 m 떨어져 다리가 걸려 멈췄습니다. 모든 구간을 벽·상자에서 0.4 m 이상 띄웠고, 녹화 스크립트에 22초 동안 못 나아가면 끝내는 검사를 넣었습니다.

## 4. 한계와 다음

- **시뮬 라이다는 한 바퀴를 한순간에 잽니다.** 실물은 0.1초에 걸쳐 돌며 재므로 그동안 몸이 움직인 만큼 스캔이 틀어집니다. `scan_level`은 빔별 시각으로 롤·피치를 보정하지만, 이번 녹화로는 그 부분이 시험되지 않았습니다.
- **녹화는 한 번, 방 하나, 정책 하나입니다.** 다른 시드, 다른 방, 0.22 m/s, 옆걸음·후진은 해 보지 않았습니다.
- **조종은 참 위치로 했습니다.** SLAM 추정으로 조종하면 추정 오차가 경로에 되먹임됩니다. Nav2에서 확인할 부분입니다.
- **Nav2:** 실시간 연결이 필요합니다. Isaac 컨테이너와 ROS 컨테이너가 둘 다 호스트 네트워크를 쓰므로, 시뮬 스크립트가 센서 값을 소켓으로 보내고 `cmd_vel`을 받는 작은 연결을 만들면 됩니다. 재생 노드의 발행 부분은 그대로 쓸 수 있습니다.
- **팔:** Isaac에서 팔이 움직이는 모델로 물리 확인(중력 처짐), 영상에서 선 찾기, ROS 노드.
