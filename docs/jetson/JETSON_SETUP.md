# ROSpider 젯슨 세팅

ROSpider 실물(Ultimate 키트)의 젯슨을 세팅하면서 실제로 진행한 내용을 기록합니다. 처음 보는 팀원도 이 문서로 현재 상태와 다음 단계를 알 수 있어야 합니다.

> **현재 상태 (2026-11-05):** 출시 초기 상태임을 사용자가 확인했습니다. 로봇은 한 번도 움직이지 않았고 바닥에 붙어 있습니다. 사용자가 보드 USB를 연결해 포트 `1-2.4`에 `1a86:55d4`와 `/dev/rrc -> ttyACM0`이 잡혔습니다. 보드 드라이버는 아직 실행되지 않았으므로, 다음 재부팅이나 전원 재투입은 첫 동작 시점이 될 수 있습니다.

## 작업 원칙

- **로봇을 움직이지 않습니다.** 아래 [금지 작업](#금지-작업)을 지킵니다.
- 젯슨에 있던 파일, 설정, 서비스는 바꾸지 않습니다(2026-11-07 사용자 지시: 읽기만).
  - **2026-11-17 변경(사용자 지시):** 기존 코드는 건드리지 않고 추가만 합니다. 우리 것은 새 폴더 `~/rsp_ws`에만 두고 [jetson-changes.md](../issues/jetson-changes.md)에 적습니다.
  - 로봇을 움직이는 일과 드라이버를 끄고 켜는 일은 그때마다 사용자 지시가 있을 때만 합니다. 11/17의 받침대 위 구동 기록은 [실측 문서](../experiments/2026-11-17-robot-readonly-measurement.md) 14절과 16절에 있습니다.
- 젯슨 기록은 이 문서(`docs/jetson/`), 젯슨용 도구는 `tools/jetson/`에 둡니다.
- 젯슨에 들어 있는 코드의 복사본과 목록은 [JETSON_CODE_BACKUP.md](JETSON_CODE_BACKUP.md)에 있습니다(2026-11-24).
- 서보 ID와 다리·관절 위치 표는 [SERVO_MAP.md](SERVO_MAP.md)에 있습니다(2026-12-09에 `setting-jetson/docs/`에서 옮김).

## 기준 문서

[Hiwonder ROSpider 위키, Jetson Orin Nano판](https://docs.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/)을 따릅니다.

| 내용 | 절 |
| --- | --- |
| 전원과 점검 | [1.3.2](https://docs.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/1_ROSpider_User_Manual.html#basic-robot-usage) |
| 원격 접속 | [1.4.2](https://docs.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/1_ROSpider_User_Manual.html#development-environment-setup) |
| 폴더 구조와 자동 시작 서비스 | [1.7](https://docs.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/1_ROSpider_User_Manual.html#system-software-architecture) |
| 이미지 굽기 | [1.9](https://docs.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/1_ROSpider_User_Manual.html#image-burning) |
| 6마이크 설정 | [9.1, 9.3](https://docs.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/9_Voice_Control_Course.html) |
| 이미지와 소스 받는 법 | [부록](https://docs.hiwonder.com/projects/ROSpider/en/jetson-orin-nano-version/docs/Appendix.html) |

### Hiwonder 배포 자료 (2026-11-07 확인)

위키 외에 Hiwonder가 공개한 [ROSpider Resources](https://drive.google.com/drive/folders/1QyAc-yD6L8jeZ0Vc2YKaD2uVBy3EqQrz) Google Drive 폴더가 있습니다. 위키 본문에 나오는 `2. Softwares\...` 같은 경로가 이 폴더 안의 위치입니다.

| 폴더 | 내용 | 젯슨 세팅과의 관계 |
| --- | --- | --- |
| `1. Tutorials` | 위키 각 장의 PDF판(`1. ROSpider User Manual.pdf` 등), `Basic Courses` | 위키와 같은 내용 |
| `2. Softwares` | NoMachine·VNC 설치 파일, 이미지 굽기 도구(DiskGenius, Win32DiskImager), 펌웨어 도구, 가상머신, 앱 | 모두 Windows용. Ubuntu PC에서는 SSH만으로 접속했음 |
| `3. System Image & Source Code` | `Important Notice.pdf` 한 장뿐 | 이미지 파일은 없음 |
| `4. Hardware Materials` | 마이크 어레이, STM32 보드 회로도 | 하드웨어 참고 |

- **시스템 이미지와 소스:** 공개되어 있지 않습니다. 부록에 따르면 주문번호를 적어 `support@hiwonder.com`에 메일로 요청해야 합니다. `Important Notice.pdf`는 받은 이미지와 소스를 개인 용도로만 쓰고 공개 배포하지 말라고 안내합니다. 따라서 받더라도 팀 공개 저장소에 올리지 않습니다.
- **JetPack 설정 문서:** Hiwonder가 JetPack 설치나 Jetson 초기 설정을 따로 설명한 문서는 찾지 못했습니다. 위키는 이미 구워진 이미지를 SSD에 쓰는 방법(1.9)만 안내합니다. `Basic Courses\ROS Controller Tutorial`의 PDF는 ROS 일반 강의입니다.
- **출하 기준과의 비교:** 받은 이미지가 있으면 [아직 모르는 것](#아직-모르는-것)의 출하 상태 비교 기준으로 쓸 수 있습니다.

위키는 키트 등급을 나누어 설명하지 않으므로, 구성품에 맞는 절을 골라 읽습니다.

| 구성품 | 실물 확인 | 볼 절 |
| --- | --- | --- |
| 뎁스카메라 | 확인 (`/depth_cam/*` 토픽) | 4.1, 8.5~8.9 |
| 6마이크 어레이 | 장착 확인 (사용자 확인), 로그인 배너 `MIC: xf` | 9.1, 9.3 |
| 단안 USB 카메라 | 키트에 없는 것으로 조사됨 | 4.2 제외 |

## 확인된 장비 상태

2026-11-05에 SSH 로그인과 USB 정보로 확인한 값입니다.

| 항목 | 값 | 근거 |
| --- | --- | --- |
| 모듈 | Jetson Orin Nano 8GB | SKU `699-13767-0003`, 메모리 7.4Gi |
| L4T | R36.4.3 (JetPack 6.2에 해당) | `/etc/nv_tegra_release` |
| OS | Ubuntu 22.04.5, 커널 5.15.148-tegra | 로그인 배너, `/etc/os-release` |
| 이미지 버전 | `V1.1.0`, `App_ROS2_1.0`, `2026-03-05` | 로그인 배너 |
| 센서 설정 | LiDAR `LD19`, 카메라 `aurora`, 마이크 `xf`, 음성 인식 `online` | 로그인 배너 |
| ROS | `ROS_DOMAIN_ID` 10 | 로그인 배너 |
| DDS (11/7 확인) | 실행 중인 `bringup`은 **Fast DDS(기본값)**, `ROS_LOCALHOST_ONLY=0`. `.typerc` 29행의 CycloneDDS 설정은 주석 처리, `CYCLONEDDS_URI`가 가리키는 `/etc/cyclonedds/config.xml`은 없음 | `/proc/<bringup pid>/environ`, `~/ros2_ws/.typerc` |
| Python 스택 (11/7 확인) | Python 3.10.12, torch 2.7.0(CUDA 사용 가능), onnxruntime-gpu 1.22.0(TensorRT·CUDA·CPU), numpy 1.26.4, CUDA 12.6 | `pip3 list`, `torch.cuda.is_available()` |
| Docker (11/7 확인) | 29.0.2, `nvidia` 런타임 등록(기본은 runc), `ubuntu`가 `docker` 그룹, 이미지 없음 | `docker info`, `docker images` |
| 저장장치 | NVMe 116G 중 61G 사용 | `df -h /` |
| 전력 모드 | `MAXN_SUPER` (모드 2) | `nvpmodel -q` |
| 자동 시작 | `start_app_node.service` 활성화, `bringup.launch.py` 실행 중 | `systemctl status` |
| USB 구성 | 네트워크, 시리얼(`/dev/ttyACM0`), README 드라이브 | `lsusb -t` |
| 시계 | 2026-03-05로, 실제 날짜보다 약 8개월 늦음. 부팅 기록이 `Mar 5 20:02` 또는 1970년으로만 남음 | `date -u`, `last -a` |
| 네트워크 | 핫스팟 `wlan0` 192.168.149.1 켜짐, 유선 꺼짐, 기본 경로는 USB로 연결된 PC 쪽 | `ip -br addr`, `ip route` |
| Tailscale | 1.104.7 설치됨(2026-11-17), `tailscaled` 활성, **로그인 전**(`Logged out`) | `tailscale version`, `tailscale status` |

## 진행 절차

### 1. USB-C로 연결한다 — 완료

젯슨을 USB-C 데이터 케이블로 PC에 연결합니다. Ubuntu PC에서는 위키의 Windows 드라이버 단계가 필요 없었습니다. 다음 값이 나오면 정상입니다.

```bash
lsusb | grep 0955:7020     # NVIDIA L4T 장치
ping -c 3 192.168.55.1     # 젯슨 USB 고정 IP
```

**ADB는 쓰지 않습니다.** USB 인터페이스에 ADB가 없고 위키의 접속 방법도 SSH와 NoMachine이므로, SSH로 접속합니다.

처음 확인했을 때는 USB에 젯슨이 잡히지 않았고, 이후 재확인에서 인식됐습니다. 같은 증상이 나오면 전원, 데이터 케이블, 포트 순서로 확인합니다.

### 2. SSH로 로그인한다 — 완료

위키의 공장 기본 계정 `ubuntu` / `ubuntu`로 사용자가 직접 로그인했습니다. 기본 비밀번호가 바뀌지 않은 상태입니다.

```bash
ssh ubuntu@192.168.55.1
```

### 3. 순정 여부를 확인한다 — 1차 완료

아래 명령은 시스템을 바꾸지 않습니다. 비교할 출하 기준 자료가 없으므로 결과는 "개조 흔적이 있는지"까지만 판단합니다.

```bash
# 시스템
hostname; uptime; cat /etc/os-release | head -3; cat /etc/nv_tegra_release | head -1
free -h; df -h /; nvpmodel -q

# 위키 1.7.2의 폴더 구조와 비교
ls ~ ~/ros2_ws ~/ros2_ws/src

# 설치 이력
grep -E '^(Start-Date|Commandline)' /var/log/apt/history.log

# 자동 시작 서비스와 실행 중인 프로세스
systemctl status start_app_node.service --no-pager
ps -eo pid,etimes,cmd | grep -E 'ros|python' | grep -v grep
```

위키의 폴더 구조는 다음과 같습니다.

- 홈: `ros2_ws`, `third_party_ros2`, `large_models`, `wifi_manager`
- `ros2_ws/src`: `app`, `exapmle`(위키 표기 그대로), `interfaces`, `slam`, `navigation`, `xf_mic_asr_offline`, `xf_mic_asr_offline_msgs`, `peripherals`, `simulations`, `driver`

**1차 점검 결과**

| 항목 | 결과 | 판단 |
| --- | --- | --- |
| 기본 계정 | 비밀번호 그대로 동작 | 출하 상태와 일치 |
| 설치 이력 | 현재 로그의 최근 15건은 2025-11-29~2026-02-09의 ROS 등 개발용 패키지. 이미지 날짜 이후 기록 없음 | 출하 후 apt 설치 흔적 없음 |
| 시스템 업데이트 | 대기 중인 업데이트 880건 | 전체 업그레이드 흔적 없음 |
| 실행 프로세스 | `~/ros2_ws`와 `~/third_party`의 제조사 구성 | 다른 작업 흔적 없음 |
| 폴더 구조 | 위키 항목은 모두 있음. `bringup`, `competition`, `large_models`, `large_models_examples`, `software`, `msc`가 더 있고 `third_party_ros2`는 `third_party` | 위키가 이미지보다 오래됐을 가능성. 확인 필요 |

이 결과로는 apt로 설치하지 않은 소프트웨어와 코드 수정은 알 수 없습니다.

**2차 점검 결과**

| 항목 | 결과 | 판단 |
| --- | --- | --- |
| 시계 | 부팅 시각이 `Mar 5 20:02` 또는 1970년으로 반복 | 시계가 저장되지 않고 재부팅마다 되돌아가는 것으로 보임 (추정). 인터넷이 없어 동기화도 안 됨 |
| 부팅 기록 | `crash` 종료가 여러 번 | 전원 스위치로 끈 흔적으로 보임 (추정) |
| 이전 로그인 | 현재 부팅 직전에 `192.168.149.185`에서 핫스팟으로 SSH 접속 | 팀원 접속인지 확인 필요 |
| apt 로그 | 회전된 로그 없음, 마지막 설치는 2026-02-09 | 출하 후 apt 설치 흔적 없음 |
| git 저장소 | `ros2_ws/src`에서는 `large_models`만, `third_party`에는 7개 | 변경 비교는 이 저장소들에서만 가능 |
| 최근 수정 파일 | 2026-03-05 이후로 표시된 파일 14개 | 시각 확인 필요 |

대상 파일은 `large_models` 설정, `example`과 `large_models_examples`의 집기·내비게이션·추적 코드, 지도 `slam/maps/map_01`, 음성 파일 `vvui_deno.pcm`입니다.

시계가 되돌아가므로 출하 후 수정한 파일도 3월 5일이나 1970년 날짜로 남을 수 있습니다. 그래서 2차 점검의 날짜 조건만으로는 1970년 날짜의 파일을 찾지 못합니다.

**3차 점검 결과**

| 항목 | 결과 | 판단 |
| --- | --- | --- |
| 파일 13개 | 2026-03-05 15:34~18:48, 부팅 기준 시각 20:02 이전 | 이미지 버전 날짜와 같은 날의 수정으로, 출하 전 작업과 일치 |
| `vvui_deno.pcm` | 점검 시각과 같은 21:34 | 실행 중인 음성 노드가 쓰는 파일로 보임 (추정) |
| 1970년 파일 | 출력된 30개는 모두 `GrmBuilld/temp`의 임시 파일 | 출력을 30개로 제한해 나머지는 미확인 |
| `large_models` | 마지막 커밋 2025-10-21 (+0800), 수정 8개, 추적 안 되는 폴더 2개 | 커밋 후 작업 내용이 커밋되지 않은 상태. 작성자는 미확인 |
| `third_party_ws` | 마지막 커밋 2024-07-02 (+0800), 삭제 등 변경 다수 | 원본 저장소 대비 변경. 작성자는 미확인 |
| 상위 git 저장소 | 프롬프트에 `main !216 ?34` 표시 | 위치와 커밋 이력 확인 필요 |

**4차 점검 — 대기**

```bash
cd ~/ros2_ws/src
echo '--- 저장소'; git --no-optional-locks rev-parse --show-toplevel; git --no-optional-locks log -3 --format='%h %ad %s' --date=iso
echo '--- 변경 위치'; git --no-optional-locks status --short | cut -c4- | cut -d/ -f1-2 | sort | uniq -c | sort -rn | head -20
echo '--- 1970년(임시 파일 제외)'; find ~/ros2_ws ~/third_party/third_party_ws ~/wifi_manager ~/Desktop -type f ! -newermt '2000-01-01' -not -path '*/GrmBuilld/*' -not -path '*/__pycache__/*' -not -path '*/log/*' -printf '%TY-%Tm-%Td %TH:%TM  %p\n' 2>/dev/null | sort | head -30
```

`config.py` 같은 파일에는 API 키가 들어 있을 수 있으므로, 내용이나 `git diff`는 공유하지 않습니다. 위 명령은 파일 이름, 시각, 커밋 정보만 출력합니다.

### 4. 6마이크를 확인한다 — 설정 변경 불필요로 보임

마이크 종류는 위키 9.1에서 정하는 값인 `xf`로 이미 설정되어 있어 다시 저장할 필요가 없어 보입니다. 위키 9.3의 iFLYTEK APPID 교체는 오프라인 음성 인식용 절차이고, 현재 음성 인식 설정은 `online`이므로 지금은 진행하지 않습니다.

실제 호출어 응답은 아직 시험하지 않았습니다. 음성 명령이 동작으로 이어지지 않는지 확인한 뒤 시험합니다.

### 5. 서보 값을 읽는다 — 완료

[read_servos.py](../../tools/jetson/read_servos.py)로 읽기 명령만 보냈습니다. ROS 노드를 띄우지 않으므로 대기 중인 `init_pose`를 풀지 않습니다.

```bash
ssh ubuntu@192.168.55.1 'timeout 60 python3 -' < tools/jetson/read_servos.py
```

2026-11-05 결과는 다음과 같습니다.

| 항목 | 값 |
| --- | --- |
| 응답 | 24개 모두 응답 |
| 배터리 | 11,526 mV |
| 서보 전압 | 11.6~11.8 V |
| 서보 온도 | 25~35 °C |
| 토크 | 24개 모두 꺼짐 |

| ID | 위치 | `01` 목표 | 차이 | ID | 위치 | `01` 목표 | 차이 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 250 | 632 | 382 | 13 | 732 | 613 | 119 |
| 2 | 678 | 384 | 294 | 14 | 414 | 386 | 28 |
| 3 | 394 | 305 | 89 | 15 | 6 | 304 | 298 |
| 4 | 637 | 693 | 56 | 16 | 918 | 705 | 213 |
| 5 | 318 | 441 | 123 | 17 | 602 | 560 | 42 |
| 6 | 539 | 561 | 22 | 18 | 398 | 437 | 39 |
| 7 | 195 | 662 | 467 | 19 | 493 | 500 | 7 |
| 8 | 603 | 338 | 265 | 20 | 189 | 720 | 531 |
| 9 | 430 | 284 | 146 | 21 | 362 | 130 | 232 |
| 10 | 689 | 715 | 26 | 22 | 360 | 150 | 210 |
| 11 | 455 | 500 | 45 | 23 | 227 | 500 | 273 |
| 12 | 715 | 496 | 219 | 24 | 368 | 500 | 132 |

통신, 전압, 온도는 이상이 없습니다. 힘을 내는지와 기어 상태는 움직이지 않고는 알 수 없습니다.

**현재 자세에서 `01`을 그대로 실행하면 안 됩니다.** 위치 차이가 최대 531 펄스(약 127°)인데 이를 1초에 움직이므로, 첫 동작은 동작 그룹 대신 시간을 길게 잡아 별도로 설계합니다.

### 6. 그리퍼로 저속 이동을 시험한다 — 1차 완료

[gripper_slow_test.py](../../tools/jetson/gripper_slow_test.py)로 ID 24만 움직였습니다. 2026-11-05 1차 시험에서 목표 368 → 378, 10초를 명령했고, 위치는 약 10초에 걸쳐 368 → 380으로 변했습니다. 시간 지정이 실제로 동작하며, 목표보다 2펄스(약 0.5°) 더 나갔습니다. 움직임이 작아 눈으로는 잘 보이지 않았습니다.

### 7. 다리를 낮은 자세로 보낸다 — 준비 완료, 실물 미실행

[leg_low_pose.py](../../tools/jetson/leg_low_pose.py)는 ROS 없이 다리 서보만 움직입니다. 현재 값으로 계산하면 발이 모두 몸 기준면보다 위에 있어(+12~+82 mm), 먼저 발을 공중에서 정렬하고(`prep`) 그다음 몸을 약 30 mm 듭니다(`low`). 가짜 보드로 정상 흐름과 중단 조건을 시험한 뒤, 2026-11-05에 `prep`을 실물에서 완료했습니다. 첫 시도 중간에 ID 3 온도만 43 °C까지 올랐고, 완료 후에는 ID 3, 4, 8, 9, 18이 40~43 °C였습니다. 이어서 `low`(약 15초), `rest`(약 25초), `release`를 실물에서 완료했습니다. `low` 유지 중 최고 온도가 52 °C까지 빠르게 올랐고 배터리는 10.82 V까지 내려갔으므로, 낮은 자세로 오래 두지 않습니다. `rest` 뒤에도 토크를 켜 둔 동안 온도는 내려가지 않았습니다(53 °C). `xterm`이 필요한 공식 launch는 SSH에서 실행되지 않으므로, 키보드 조종은 `ros2 run peripherals teleop_key_control`을 씁니다 (드라이버 기동 전에는 대기만 함).

**보드 연결 후 첫 부팅 (2026-11-05):** 재부팅 뒤 드라이버가 정상으로 떴고, 다리 값은 공식 `init`과 비슷한 서 있는 자세였습니다. 2~3분 만에 다리 서보가 최고 54 °C까지 올랐고 배터리는 10.6 V였습니다. 팔 ID 19~24에는 토픽 `/ros_robot_controller/bus_servo/set_state`로 토크 해제를 보냈고, 내리기용 `down` 단계를 추가했습니다.

**폰 핫스팟 연결 문제 (2026-11-05):** 핫스팟 `WN-25042732`가 `WPA + TKIP` 전용으로 잡혀 있고, 폰에서는 비밀번호 오류와 연결 실패가 났습니다. `~/wifi_manager/wifi.py`에 연결을 지우고 `WPA + TKIP`으로 다시 만드는 코드가 있어, `nmcli`로 바꾼 설정이 재부팅 때 되돌아가는 것으로 보입니다. 사용자 요청으로 `wifi.py` 163~165행을 `rsn`, `ccmp`, `ccmp`로 바꿨습니다. 원본은 `~/wifi_manager/wifi.py.bak-tkip`에 있습니다. `wifi.service` 재시작 후에도 설정이 유지되고 PC 스캔에서 `WPA2 WPA3`(`pair_ccmp group_ccmp psk sae`)로 보이는 것을 확인했습니다. 실제 재부팅과 폰 접속은 아직 확인하지 않았습니다. 되돌리려면 `cp -p ~/wifi_manager/wifi.py.bak-tkip ~/wifi_manager/wifi.py` 후 `sudo systemctl restart wifi.service`를 실행합니다.

**Tailscale 설치 (2026-11-17):** 사용자 요청으로 설치했습니다. 젯슨에 인터넷이 없어(`wlan0`은 핫스팟, 기본 경로는 USB의 PC 쪽이지만 PC가 NAT을 하지 않음) `apt`나 설치 스크립트를 쓰지 못했고, PC에서 `https://pkgs.tailscale.com/stable/ubuntu/pool/tailscale_1.104.7_arm64.deb`를 받아 저장소 `Packages`의 SHA256(`eed8d2dd…5039f`)과 맞는지 확인한 뒤 `scp`로 옮겨 `sudo dpkg -i`로 설치했습니다. 의존 패키지 `iptables`는 이미 있었습니다. `tailscaled.service`가 활성화되어 부팅 때 자동으로 뜹니다. 설치 전후로 `start_app_node.service`는 `active`였고 재시작하지 않았습니다. apt 저장소와 서명 키는 등록하지 않았으므로 `apt upgrade`로는 갱신되지 않습니다. **로그인은 아직 하지 않았습니다.** `sudo tailscale up`은 젯슨에 인터넷이 있고 시계가 맞아야 동작합니다(현재 시계는 1970년이라 TLS 인증서 검증이 실패합니다). 지우려면 `sudo dpkg --purge tailscale`을 실행합니다.

**토크 해제 주의:** SDK의 `bus_servo_enable_torque(id, 1)`이 힘을 풉니다(`0x0B`). 인자 이름과 반대이며, 제조사 도구의 `unloadBusServo`(`掉电`)가 이 값을 씁니다. `0`(`0x0C`)을 보내면 다리 토크가 꺼지지 않았습니다. 부팅 직후(약 1분)에는 `ros2 topic pub --once`로 보낸 해제가 전달되지 않았고, `-r 2 -t 3`으로 세 번 보내자 적용됐습니다.

**다리 조립 오류 발견 (2026-11-06):** 삼각보행이 이상하다는 보고로 서보 ID와 장착 위치를 확인했습니다. 서 있는 상태에서 공식 배치상 LF인 ID 5(coxa), 3(femur), 1(tibia)의 토크를 풀자, 사용자 확인으로 **coxa는 LF 자리에서, femur와 tibia는 RR 자리에서** 풀렸습니다. 즉 LF용 femur·tibia 서보(ID 3, 1)가 달린 다리 묶음이 RR 자리에 조립되어 있었습니다. 11/3 분해 때 다리를 "부품 3개 + 서보 2개" 단위로 떼어 무게를 쟀으므로, 재조립 때 다리 묶음 자리가 바뀐 것으로 봅니다. 좌우 다리는 서로 거울 형태이고 공식 `config.py`의 방향 값도 좌우가 반대이므로, 바뀐 다리는 반대 방향으로 움직입니다. 이전에 보고된 삼각보행 이상과 좌우 반전 느낌의 유력 원인입니다. 이어서 ID 5, 3, 1의 토크를 다시 걸고(`enable_torque: [1, 0]`, `0x0C`, 위치 명령 없이 현재 자세 고정) ID 16, 14를 풀자 **LF 자리**에서 풀렸습니다. 따라서 LF와 RR의 다리 묶음(femur·tibia 서보 쌍)이 서로 맞바뀐 것이 확정됐고, 맞바꾸기로 바로잡습니다. 다른 다리도 바뀌었을 수 있으므로 재조립 뒤 18개 전부를 [trace_servo_ids.py](../../tools/jetson/trace_servo_ids.py)나 다리별 토크 해제로 다시 확인합니다.

| 자리 | coxa | femur | tibia |
| --- | --- | --- | --- |
| LF 왼쪽 앞 | 5 | 3 | 1 |
| RF 오른쪽 앞 | 6 | 4 | 2 |
| LM 왼쪽 가운데 | 11 | 9 | 7 |
| RM 오른쪽 가운데 | 12 | 10 | 8 |
| LR 왼쪽 뒤 | 17 | 15 | 13 |
| RR 오른쪽 뒤 | 18 | 16 | 14 |

정면은 라이다와 로봇팔이 있는 쪽입니다(공식 URDF에서 라이다 x +102 mm, 팔 x +65 mm, 앞다리 x +105 mm).

**짧은 "삑" 소리의 원인 (2026-11-06):** 소리가 날 때 `/ros_robot_controller/set_buzzer`에 `freq 3000, on_time 0.05, off_time 0.01, repeat 1`이 들어왔습니다. 젯슨 코드에서 이 조합을 보내는 곳은 6마이크 음성 인식 노드 `xf_mic_asr_offline/src/voice_control.cpp`의 `get_record_sound()`뿐입니다(SDK의 같은 줄은 주석 처리됨). 이 함수는 명령어 인식 서비스가 호출될 때, 즉 6마이크가 깨우는 말을 들었다고 판단해 명령어 녹음을 시작할 때 울립니다. 근처 대화를 깨우는 말로 잘못 들은 것으로 보입니다. 배터리는 같은 때 11.04 V로 정상이었습니다. `voice_control_move`는 인식한 음성 명령으로 로봇을 움직일 수 있으므로, 다리 점검 중에는 주의합니다.

**드라이버 종료 사고 (2026-11-06 08:13):** 부저 원인을 찾으면서 `get_state` 서비스에 `get_voltage: 1`을 넣어 호출했고, 공식 노드가 SDK에 없는 `bus_servo_read_voltage`를 불러 `AttributeError`로 `ros_robot_controller`가 종료됐습니다. 이미 알던 문제였는데 지키지 못했습니다. **이 서비스로는 위치와 온도만 읽습니다.** 드라이버가 없는 동안 서보는 마지막 토크 상태를 유지합니다. 이후 토크 조작은 SDK로 직접 하고 결과를 다시 읽는 [torque_release.py](../../tools/jetson/torque_release.py)(`release`/`hold`, 다리 ID만, 드라이버가 실행 중이면 시작 안 함)로 합니다. 08:2x에 이 도구로 ID 5, 3, 1을 풀고 토크 0을 확인했습니다.

**드라이버 수신 스레드 정지 (2026-11-06, 부팅 후 약 4분 43초):** 다리 18개 토크를 풀고 ROS 서비스로 위치를 계속 읽던 중, 공식 SDK `recv_task`가 `RuntimeError: threads can only be started once`로 멈췄습니다. 공식 코드는 `port.read()`가 빈 값을 돌려주면(보드에서 일정 시간 데이터가 오지 않으면) `0000000AAAAAAA`를 출력하고 같은 스레드를 다시 `start()`하려다 실패합니다. 이후 프로세스는 살아 있지만 읽기 서비스는 응답하지 않습니다. 보드가 왜 데이터를 멈췄는지는 모릅니다(USB 순간 끊김, 보드 전원 저하, 잦은 읽기 요청 중 하나로 추정). 복구에는 드라이버 재시작이 필요하고, 재시작하면 부팅 자세 `01`이 실행될 수 있습니다.

**다리 자리 확인 결과 (2026-11-06, LF↔RR 재조립 후):** 다리 18개 토크를 풀고, 사용자가 표 순서대로 관절을 손으로 움직이는 동안 위치를 기록했습니다. LF(5, 3, 1), RF(6, 4, 2), RM(12, 10, 8), RR(18, 16, 14)은 만진 시간대에 그 다리의 ID만 바뀌어 제자리로 판단합니다. LM(11, 9, 7)과 LR(17, 15, 13)은 이 기록만으로는 확정하지 못했지만, 다리별 시간 묶음이 LM 자리 {11, 15, 13}, LR 자리 {17, 9, 7}로 나뉘어 아래 묶음이 바뀐 배치와 맞았습니다. 재부팅 후 다른 서보는 모두 힘이 걸린 상태에서 LM femur(ID 9) 하나만 풀자 **LR 자리**의 femur가 풀려, **LM과 LR의 femur·tibia 묶음이 서로 맞바뀐 것이 확정**됐습니다. LF↔RR과 같은 방식(coxa는 몸통에 그대로, 아래 묶음만 바뀜)입니다. LM은 B조, LR은 A조라서 삼각보행 순서가 엉키는 원인이 됩니다. 같은 쪽이라 거울 방향 문제는 없어 서 있는 자세 값은 정상으로 보였습니다.

**다른 서보를 모두 건 채 하나만 푸는 방법이 가장 확실했습니다.** 여러 개를 풀고 위치를 기록하는 방식은 다리가 함께 흔들려 구분이 흐려졌습니다.

### 8. 읽기 전용 실측 — 1차 완료 (2026-11-17)

로봇을 움직이지 않고 잴 수 있는 값(주기, 지연, IMU, 라이다, 깊이, TF, 서보, 젯슨 자원, 오디오)을 쟀습니다. **전체 결과는 [2026-11-17-robot-readonly-measurement.md](../experiments/2026-11-17-robot-readonly-measurement.md)에 있습니다.**

- **서보 ID 1(`tibia_LF`)이 응답하지 않습니다.** 나머지 23개는 정상으로 읽혔습니다.
- 드라이버가 떠 있을 때는 [read_servos_ros.py](../../tools/jetson/read_servos_ros.py)로, 센서 토픽은 [sensor_snapshot.py](../../tools/jetson/sensor_snapshot.py)로 읽습니다. 둘 다 젯슨에 파일을 남기지 않습니다.
- **`get_state` 서비스에서 `get_voltage`와 `get_torque_state`는 켜지 않습니다.** 둘 다 공식 노드가 SDK에 없는 함수를 불러 드라이버가 죽습니다(`get_torque_state`는 코드로만 확인).
- 응답 없는 서보를 읽어도 드라이버는 멈추지 않았습니다.
- 측정 도중 배터리 문제로 사용자가 전원을 껐습니다. 남은 측정 목록은 위 문서 12절에 있습니다.

### 9. 팔 용접선 추종과 YOLO 화면 — 실물 완주 (2026-12-17, 12/20)

젯슨에는 아무것도 설치하지 않습니다. 매번 PC에서 `rsp` 컨테이너의 `/tmp`로 복사해 실행합니다(재부팅하면 사라짐). 결과는 [final-plan.md](../design/final-plan.md) 8.30, 8.31에 있습니다.

```bash
J=ubuntu@<젯슨>
docker/jetson/run.sh sensors $J                              # 카메라(구동 스택에 없음. 없으면 rgb camera_info가 안 나옴)
POLICY=policy_r1i docker/jetson/run.sh drive $J              # 서보 구동 스택 (사용자 승인 후)
ssh $J "curl -s -X POST localhost:8080/mode -d '{\"do\":\"torque_off\"}'"   # 다리까지 모두 힘 뺌; 팔은 첫 명령에서 다시 힘을 받음
J=$J tools/jetson/weld_follow.sh --record --measure yolo     # 찾기 → 계획 → 조준 → 끝까지, 녹화(~/rsp_ws/rec/weld_<시각>)
J=$J tools/jetson/seam_view.sh                               # http://<젯슨>:8090 에 YOLO 선. 움직이지 않음. 끌 때: ... stop
```

- `weld_follow.sh`는 `src/rsp_arm`, 레이저 도구 URDF, `servos_arm.yaml`, `weld_follow.py`, YOLO 모델(기본 `jigseam2`, `SEAM_MODEL`로 바꿈)을 함께 복사합니다. 기록은 PC `data/outputs/weld_real/run_<시각>.jsonl`, 측정 사진은 `_looks.npz`.
- 녹화는 초당 약 18 MB입니다(12/17: 12분에 13 GB). 젯슨 디스크(116 GB, 12/20 기준 75 % 사용)를 보고 PC로 옮깁니다.
- 젯슨이 배터리로 자주 꺼집니다(12/17 두 번). `/tmp`가 비므로 스크립트는 매번 다시 복사합니다.
- 12/20 저녁부터 `weld_follow.sh`는 기본으로 젯슨 본체(`HOST=1`, `~/rsp_ws/weld`, TensorRT)에서 돕니다. 서보 명령은 그대로 `rsp` 컨테이너 드라이버로 갑니다. 이전처럼 컨테이너에서 돌리려면 `HOST=0`.
- AprilTag 정렬 + 긋기: `J=$J tools/jetson/weld_tag_walk.sh --plan_only`(로봇이 걷습니다, 사용자 승인 후). choi 정렬 코드는 `~/rsp_ws/weld/deploy`에 복사해 돌리고 그쪽 `/home/ubuntu/deploy`는 건드리지 않습니다. 다리 속도 `ALIGN_SPEED`(기본 1.3). [final-plan.md](../design/final-plan.md) 8.32.
- `pkill -f <이름>`을 `ssh`나 `bash -c` 안에서 쓰면 자기 셸의 명령줄에도 맞아 자신을 끕니다. `pkill -f [s]eam_view.py`처럼 씁니다.

## 결정 사항

| 결정 | 이유 |
| --- | --- |
| ADB 대신 SSH를 쓴다 | USB에 ADB 인터페이스가 없고 위키도 SSH와 NoMachine을 안내합니다. |
| `apt upgrade`를 하지 않는다 | 업데이트 880건에 L4T나 ROS 패키지가 섞여 있으면 제조사 구성이 바뀔 수 있습니다. |
| 비밀번호와 핫스팟 설정은 아직 바꾸지 않는다 | 순정 확인이 먼저입니다. 다만 기본값이 위키에 공개되어 있으므로 공용 공간에서 쓰기 전에 변경 여부를 정해야 합니다. |

## 로봇 동작 관련 주의

`move_controller`, `servo_controller`, `joystick_control`, `perform_actions`, `rosbridge_websocket`이 부팅 후 자동으로 실행 중입니다. 작업 중에는 컨트롤러와 앱을 멀리 두고, 핫스팟에 다른 기기가 접속하지 않게 합니다.

**현재 관찰 (2026-11-05):** `/ros_robot_controller/battery`와 `/controller_manager/servo_states`가 나오지 않고 `/dev/rrc`도 없습니다. `ros_robot_controller` 프로세스는 없고, `/controller_manager` 노드는 `servo_controller` 프로세스 안에 떠 있지만 보드 드라이버를 기다리는 것으로 보입니다 (추정). `init_pose` 프로세스도 떠 있습니다. CH340은 `ring_mic -> ttyCH341USB0`이므로 6마이크 시리얼입니다. `sudo dmesg`에는 이번 부팅의 USB 장치 번호 2~8만 차례로 있고, 보드 장치나 연결 오류, 끊김 기록은 없습니다. `lsusb`에는 공식 udev 규칙이 가리키는 보드 USB 장치 `1a86:55d4`가 없고, 뎁스카메라, 6마이크, CH340(`1a86:7523`), 허브는 보입니다. 사용자 확인으로는 보드 LED도 켜져 있습니다.

**로그 근거 (읽기 전용 SSH로 확인):** 이번 부팅의 launch 로그에 `ros_robot_controller`가 시작 직후 종료된 기록이 있고, 같은 오류가 syslog에 `could not open port /dev/rrc`로 남아 있습니다. 커널 로그를 부팅 순서로 보면, 최근 다섯 번(2026-11-05 재부팅 포함)은 `ttyACM`이 없습니다. 그 직전 세 번은 포트 `1-2.2`에 full-speed ACM 장치(보드로 추정)가 잡혔고, 그때는 `1-2.3` 허브가 없었습니다. 지금 `1-2.2`에는 뎁스카메라, `1-2.3`에는 마이크 허브가 있습니다. 유선 MAC이 현재와 같은 `4c:bb:47:27:8f:b6`인 부팅은 최근 8번뿐이고, 그보다 오래된 로그는 다른 MAC이어서 이미지와 함께 복제된 다른 장비의 기록으로 보입니다. 즉 이 젯슨에서 ACM 장치가 잡힌 것은 세 번(각 25~29초 내외의 짧은 부팅)이고, 그 뒤로 배선이 지금 구성으로 바뀌었습니다. 그 장치가 이 로봇의 보드였는지와, 지금 구성에서 보드가 연결된 적이 있는지는 확인되지 않았습니다. 포트 `1-2.4`는 22:36에 뎁스카메라가 잠시 잡혀 정상 동작이 확인됐습니다. 라이다는 `/dev/lidar -> ttyTHS1`로 연결되어 `/scan_raw`가 나옵니다. 공식 코드에서 `init_pose`는 `controller_manager`를, `controller_manager`는 `ros_robot_controller`를 기다리고, `ros_robot_controller`는 `/dev/rrc`로 보드를 엽니다. 그래서 부팅 동작이 실행되지 못해 로봇이 움직이지 않은 것으로 보입니다 (추정).

**제어보드가 연결되는 순간은 동작 위험 시점으로 봅니다.** 보드가 연결된 상태로 부팅하면 공식 설정상 동작 그룹 `01`이 1초 만에 실행되어 몸이 들릴 수 있습니다. 전원 스위치, 배터리, 보드 케이블 조작과 재부팅은 승인 후 받침대 등 대비를 마치고 진행합니다.

## 금지 작업

| 작업 | 이유 |
| --- | --- |
| 앱의 Robot Control, 무선 컨트롤러 조작 | 로봇 또는 서보가 움직임 |
| 위키 1.3.2의 팔 관절 드래그 점검, STM32 제어 점검 | 서보가 움직임 |
| `ros2 topic pub`, `ros2 service call`, 9090 포트로 명령 전송 | 동작 명령이 될 수 있음 |
| 2장 이후 동작 예제 실행 | 로봇이 움직임 |
| `start_app_node.service` 재시작, 재부팅, 전원 재투입 | 보드 연결 상태에서는 부팅 동작 `01`이 실행될 수 있음 (코드 기준 추정) |
| `ros_robot_controller` 단독 실행 | 기다리던 `init_pose`가 풀려 `01`이 실행될 수 있음 (코드 기준 추정) |
| `~/.stop_ros.sh` | ROS 노드 전체가 종료되어 상태가 바뀜 |
| 1.8 이미지 굽기 | 저장장치를 덮어씀 |
| `apt upgrade` | 제조사 구성이 바뀔 수 있음 |

## 아직 모르는 것

- 코드와 설정이 출하 상태 그대로인지 (출하 기준 자료가 없어 흔적만 판단할 수 있습니다.)
- 시계가 재부팅마다 되돌아가는 정확한 원인
- 출하 후 다른 사용자가 있었는지 (현재 부팅 직전에 AP 대역 `192.168.149.185`에서 SSH 접속한 기록이 있습니다. 시계가 1970년이던 때입니다.)

Tailscale의 `orin`은 이 젯슨이 아닙니다. 이 젯슨의 Tailscale은 2026-11-17에 설치만 했고 아직 tailnet에 로그인하지 않았습니다.

## 출처 메모

- 위키 주소와 키트 구성은 `local/archive/rospider`의 git 이력에서 찾았습니다: `git show 'a4881ce^:3-사실과출처/출처-official-wiki.md'`, `git show 'a4881ce^:3-사실과출처/키트비교.md'`
- 아카이브 문서는 Jetson Nano판을 기준으로 적은 곳이 있지만, 이 실물은 Orin Nano이므로 Orin Nano판을 따릅니다.
- 아카이브의 위키 링크 일부는 `docs/`가 `3-사실과출처/`로 잘못 치환되어 있습니다. `docs/`로 바꾸면 열립니다.
