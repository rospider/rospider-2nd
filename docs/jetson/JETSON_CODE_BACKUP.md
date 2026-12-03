# 젯슨 코드 복사본 (2026-11-24)

ROSpider 젯슨에 들어 있는 로봇 노드, 텔레옵, 센서 드라이버, 팀 스크립트를 개발 PC로 복사한 기록입니다. 무엇을 받았고 무엇을 뺐는지, 기능별로 어느 코드가 필요한지 이 문서로 알 수 있어야 합니다.

> **요약:** 2026-11-24에 USB(`192.168.55.1`)로 접속해 3,617개 파일, 266 MB를 받았습니다. 젯슨에서는 읽기만 했고 바꾼 것은 없습니다. 텔레옵과 라이다·IMU·깊이 카메라를 돌리는 데 필요한 소스는 모두 들어 있습니다. 받아온 소스를 다른 기기에서 빌드하거나 실행해 보지는 않았습니다.

## 위치

| 항목 | 경로 | 크기 |
| --- | --- | --- |
| 복사본 폴더 | `local/reference/jetson-2026-11-24/` | 266 MB |
| ZIP 백업 | `local/reference/jetson-2026-11-24.zip` | 131 MB |

- ZIP의 SHA-256: `a3800ea827178431eaea2198d34315dd2ea956a81853fa51fefeef088ed05333`
- ZIP은 만든 직후 `unzip -t`로 오류가 없음을 확인했습니다. 심볼릭 링크는 링크 그대로 들어 있습니다.
- `local/`은 `.gitignore`에 있어 저장소에 올라가지 않습니다. 벤더 코드가 팀 저장소 커밋에 섞이지 않게 하려는 것입니다.
- ZIP은 복사본과 같은 디스크에 있습니다. 디스크 고장에 대비하려면 ZIP을 다른 저장 장치로 옮겨 두어야 합니다.

복사본 안의 구조는 젯슨의 경로를 그대로 따릅니다.

| 복사본 안 | 젯슨 원래 위치 |
| --- | --- |
| `home/` | `/home/ubuntu/` |
| `etc-systemd/` | `/etc/systemd/system/` 중 로봇 관련 서비스 9개 |
| `etc-udev/` | `/etc/udev/rules.d/` 전체 |

## 복사 시점의 젯슨 상태

| 항목 | 값 |
| --- | --- |
| L4T | R36.4.3 |
| 벤더 버전 (`~/ros2_ws/.typerc`) | `V1.1.0`, `App_ROS2_1.0`, 2026-03-05 |
| 벤더 `~/ros2_ws` git | 커밋 `b32d9e9` (2025-10-22, `jp6.0`), `git status`에 커밋되지 않은 항목 250개 |
| 기종 설정 | `LIDAR_TYPE=LD19`, `DEPTH_CAMERA_TYPE=aurora`, `MIC_TYPE=xf`, `ROS_DOMAIN_ID=10` |
| 디스크 | 116 GB 중 61 GB 사용 |

부팅 서비스 `start_app_node.service`가 `ros2 launch bringup bringup.launch.py`를 띄워, 복사하는 동안 벤더 노드 전체가 돌고 있었습니다. 서보 컨트롤러, 라이다, IMU, 깊이 카메라, 앱 노드, `rosbridge`, `wifi_manager/remote.py`가 포함됩니다.

## 받은 것

| 복사본 경로 (`home/` 아래) | 내용 | 크기 |
| --- | --- | --- |
| `ros2_ws/src/` | 벤더 패키지 전체. 아래 표 참고 | 119 MB |
| `ros2_ws/`의 숨김 파일 | `.typerc`, `.robotrc`, `.zshrc`, `.virtualrc`, `.update.sh` 등 기종 설정과 스크립트 | |
| `third_party/third_party_ws/src/` | `ldlidar_stl_ros2`, `imu_calib`, `laser_filters`, `web_video_server`, `apriltag_ros`, `teb_local_planner`, `rf2o_laser_odometry`, `sllidar_ros2`, `ascamera_listener` 등 | 24 MB |
| `third_party/aurora_ws/src/` | 깊이 카메라 드라이버 `deptrum-ros-driver-aurora930`과 SDK 라이브러리 | 42 MB |
| `rsp_ws/` | 우리 패키지 `src`(`rsp_bringup`, `rsp_description`, `rsp_odom`, `rsp_policy_runner`, `rsp_scan_level`, `rsp_sensors`, `rsp_sim_io`), `policy`, `run` | 8.1 MB |
| `rl3p/`, `rl_walk.py`, `rl.sh`, `policy_flat_1109.npz`, `rl_logs/` | 홈에 있는 정책 배포 스크립트와 정책 파일 | 9.5 MB |
| `aruco_stop/` | 아루코 정지 노드, 용접 정지 노드, 기록 CSV | 0.5 MB |
| `weld/` | 용접 스크립트(`auto_weld.py`, `rospider_arm.py`, `vision.py`, `weld_line.py`)와 데이터셋 | 20 MB |
| `wifi_manager/` | 핫스팟, 버튼, 장치 찾기, 리모트 서비스 | 0.2 MB |
| `software/` | 서보 도구, 액션 편집기, 색 조정 도구, 라벨링 도구 | 13 MB |
| `large_models/` | 음성·LLM 데모 스크립트와 `speech_pkg` | 31 MB |
| `Desktop/`, `.stop_ros.sh`, `.bashrc`, `.zshrc` | 바탕화면 실행 아이콘과 셸 설정 | |

`rl3p/`, `rl_walk.py`, `aruco_stop/`, `weld/`는 `~/rsp_ws` 밖 홈에 있습니다. 누가 만들었는지는 확인하지 않았습니다.

### 벤더 `ros2_ws/src` 패키지

| 패키지 | 내용 |
| --- | --- |
| `driver` | `ros_robot_controller`(서보 보드), `servo_controller`, `controller`(보행), `kinematics`, `arm_kinematics`, `sdk`와 각 메시지 패키지 |
| `peripherals` | 키보드·조이스틱 텔레옵, 라이다·IMU·깊이 카메라 실행 파일 |
| `bringup` | 부팅 때 전체를 띄우는 `bringup.launch.py` |
| `app` | 앱 연동 노드(라인 추종, 손 제스처, 라이다 제어 등) |
| `slam`, `navigation` | 지도 작성과 내비게이션 실행 파일·설정 |
| `simulations` | `rospider_description`(URDF, 메시)와 시뮬레이션 설정 |
| `interfaces` | 벤더 공용 메시지·서비스 |
| `example`, `competition` | 예제와 대회용 코드 |
| `large_models`, `large_models_examples` | 음성·LLM 연동 노드와 예제 |
| `xf_mic_asr_offline`, `xf_mic_asr_offline_msgs` | 6마이크 음성 인식 |

## 기능별로 필요한 코드

| 기능 | 필요한 코드 | 위치 (`home/` 아래) |
| --- | --- | --- |
| 키보드 텔레옵 | `peripherals/peripherals/teleop_key_control.py` | `ros2_ws/src/` |
| 조이스틱 텔레옵 | `peripherals/peripherals/joystick_control.py` | `ros2_ws/src/` |
| 텔레옵이 쓰는 구동 계층 | `sdk`, `controller`, `servo_controller`, `ros_robot_controller`, `arm_kinematics`, `kinematics`, `interfaces`와 각 메시지 패키지 | `ros2_ws/src/driver/`, `ros2_ws/src/interfaces/` |
| 앱 리모트 | `remote.py`, `remote.service` | `wifi_manager/` |
| 라이다 (LD19) | `ldlidar_stl_ros2`, `laser_filters`, `peripherals/launch/lidar.launch.py` | `third_party/third_party_ws/src/`, `ros2_ws/src/` |
| IMU | `imu_calib`, `peripherals/launch/imu_filter.launch.py` | 위와 같은 두 곳 |
| 깊이 카메라 (Aurora 930) | `deptrum-ros-driver-aurora930`, `peripherals/launch/depth_camera.launch.py` | `third_party/aurora_ws/src/`, `ros2_ws/src/` |
| 마이크 | `xf_mic_asr_offline` | `ros2_ws/src/` |
| 장치 이름 | `/dev/rrc`, `/dev/lidar`, 카메라·마이크 규칙 | `etc-udev/` (복사본 최상위) |
| 자동 기동 | `start_app_node.service` 등 서비스 9개 | `etc-systemd/` (복사본 최상위) |

코드는 장치를 `/dev/rrc`, `/dev/lidar` 같은 이름으로 엽니다. 다른 기기에서 돌리려면 `etc-udev/`의 규칙도 함께 설치해야 합니다.

### 복사본에 없지만 설치하면 되는 것

소스가 아니라 설치 패키지라서 받지 않았습니다. 젯슨에는 모두 설치돼 있습니다.

- **apt ROS 패키지:** `ros-humble-joy`, `imu-filter-madgwick`, `robot-localization`, `rosbridge-server`, `usb-cam`, `slam-toolbox`, `navigation2`, `joint-state-publisher`
- **파이썬 패키지:** `transforms3d`, `pyserial`, `psutil`, `scipy`, `Jetson.GPIO`

## 뺀 것

| 뺀 것 | 크기 | 이유 |
| --- | --- | --- |
| `build/`, `install/`, `log/`, `__pycache__`, `.git` | | 소스에서 다시 만들 수 있음 |
| 5 MB 넘는 파일 | | 대부분 모델(`competition.engine`, `FastSAM-x.pt`, 손 인식 모델)과 음성 라이브러리(`speech.so`), 음성 샘플 |
| `~/third_party/Open3D`, `sherpa-onnx`, `opencv`, `opencv_contrib` | 약 12 GB | 외부 공개 라이브러리 소스와 빌드 |
| `~/third_party/orbbec_ws`, `rtabmap_ws` | 1.3 GB | 외부 공개 소스. 복사 시점에 여기서 나온 노드는 떠 있지 않았음 |
| `~/third_party/yolo`, `~/third_party/data` | | 학습 스크립트, 가중치, 라벨 데이터셋 |
| `~/Downloads` | 0.4 GB | PyTorch 등 설치용 휠 파일 |
| `~/.local`, `~/.ollama`, IDE 원격 서버, `~/.cache` | 약 9 GB | 설치된 패키지, 모델, 캐시 |
| `/opt/ota_package` | 0.2 GB | NVIDIA 펌웨어 갱신 패키지 |

5 MB 제한의 예외로 두 가지는 따로 받았습니다. 없으면 빌드나 URDF 표시가 되지 않기 때문입니다.

- `libdeptrum_stream_aurora900.so.1.1.22` (16 MB, 깊이 카메라 SDK)
- `rospider_description/meshes/body/base_link.STL` (8.6 MB, 로봇 몸체 메시)

`sclidar.launch.py`가 참조하는 `sclidar_ros2`는 젯슨에도 소스가 없습니다. 이 로봇은 LD19 라이다를 쓰므로 필요하지 않습니다.

## 코드가 없다고 확인한 곳

- `/home/hiwonder`, `/home/buildfarm`: 빈 폴더 수준입니다.
- crontab, `/etc/rc.local`, 바탕화면 자동 시작 항목: 없습니다.
- 도커 컨테이너: 없습니다.
- 홈에서 위 폴더 밖에 있는 스크립트: `rl_walk.py`, `rl.sh`, `.stop_ros.sh`뿐이고 모두 받았습니다.
- `/usr/local`: `ultralytics`, `sherpa-onnx`, `jtop` 같은 설치 패키지만 있습니다.

## 받은 방법

1. USB로 연결하고 공장 기본 계정으로 SSH 로그인했습니다(사용자 승인, 2026-11-24). 이 PC의 SSH 키는 젯슨에 등록하지 않았습니다.
2. `rsync -a`로 받았습니다. 젯슨에는 아무것도 쓰지 않았습니다.

```bash
rsync -a --max-size=5M --prune-empty-dirs \
  --exclude='/ros2_ws/build' --exclude='/ros2_ws/install' --exclude='/ros2_ws/log' \
  --exclude='/rsp_ws/build' --exclude='/rsp_ws/install' --exclude='/rsp_ws/log' \
  --exclude='__pycache__' --exclude='.git' --exclude='*.pyc' \
  --relative ubuntu@192.168.55.1:./ros2_ws ubuntu@192.168.55.1:./rsp_ws ... \
  local/reference/jetson-2026-11-24/home/
```

USB 링크 속도는 실측 약 35 MB/s입니다.

## 전체 백업은 하지 않았다

이 복사본은 코드 보존용이며, 젯슨을 그대로 복구할 수 있는 이미지가 아닙니다.

| 범위 | 용량 | 예상 시간 |
| --- | --- | --- |
| 홈 폴더 전체 | 25 GB | 15~25분 |
| 루트 파일시스템 (스왑 10 GB 제외) | 약 51 GB | 30~45분 |
| NVMe 디스크 이미지 | 119 GB | 1시간 이상 |

2026-11-24 기준 개발 PC의 디스크 여유가 16 GB라 어느 것도 들어가지 않습니다. 복구용 이미지를 뜨려면 저장할 곳을 정하고, 젯슨에서 `sudo`를 쓰고, 드라이버를 멈춘 상태에서 뜨는 편이 안전합니다. 드라이버를 멈추는 일은 [젯슨 세팅 문서](JETSON_SETUP.md)의 작업 원칙에 따라 사용자 지시가 있을 때만 합니다.

## 텔레옵·보행만 추린 묶음 (2026-11-24)

사용자 요청으로 위 복사본에서 벤더 텔레옵과 보행에 필요한 코드만 골라 따로 두었습니다. 파일은 고치지 않았습니다.

- 폴더 `local/reference/jetson-teleop-walk-2026-11-24/` (14 MB, 381개 파일)와 같은 이름의 ZIP
- 담은 것: `peripherals`(키보드·조이스틱 텔레옵), `driver/controller`(보행), `kinematics`, `arm_kinematics`, `servo_controller`, `ros_robot_controller`, `sdk`와 각 메시지 패키지, `interfaces`, 동작 그룹 `software/actionset_editor/ActionGroups`
- 고른 기준: 텔레옵 노드와 `move_controller`의 import, 토픽 이름을 읽어 서보 보드까지 이어지는 패키지. 빌드나 실행으로 확인하지 않았습니다.
- 역기구학(`kinematics.so`, `inverse_kinematics.so`, `forward_kinematics.so`)은 ARM64 바이너리뿐이고 소스가 없습니다.
- 묶음 안 `README.md`에 명령이 서보까지 가는 길과 빠진 것을 적었습니다.
- 앱 리모트 쪽도 같은 날 더했습니다: `bringup`, `app`, `web_video_server`, `wifi_manager`의 스크립트와 서비스, `etc-systemd`의 서비스 5개. `wifi_manager/remote.py`는 조종 코드가 아니라 앱이 와이파이 설정을 보내는 TCP 서버(9026)이고, 앱의 조종은 `bringup.launch.py`가 띄우는 `rosbridge`로 들어옵니다. 앱이 쓰는 토픽은 확인하지 못했습니다.
- 와이파이 비밀번호가 든 `wifi_manager/wifi_conf.py`는 이 묶음에서 뺐습니다(공유할 수 있는 묶음이라서). 전체 복사본에는 들어 있으므로 전체 복사본과 그 ZIP은 그대로 공유하지 않습니다.
