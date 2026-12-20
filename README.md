# ROSpider 개발 환경

ROSpider 팀이 같은 환경에서 시뮬레이션과 강화학습을 할 수 있도록 Docker 환경을 제공합니다.
구조와 설계 이유는 [아키텍처 문서](docs/ARCHITECTURE.md)를 보세요.

> **현재 상태:** ROS 환경, Isaac 환경, 두 환경의 토픽 연결, `./rospider` 명령을 PC 한 대에서 headless로 확인했습니다. GUI 화면과 다른 PC 설치는 아직 시험하지 않았습니다.
>
> **실물 (12/20 기준):** 5.5 cm 세 단 계단 오르기(12/13), 팔 끝 레이저로 지그 용접선 30 cm를 처음부터 끝까지 추종(12/17 깊이, 12/20 컬러 YOLO, 옆 오차 중앙값 4.7 mm). 기록은 [final-plan.md](docs/design/final-plan.md) 8.28~8.31, 젯슨 실행 절차는 [JETSON_SETUP.md](docs/jetson/JETSON_SETUP.md) 9절.

## 빠른 시작

[준비물](#준비물)을 설치한 뒤 아래를 실행합니다.

```bash
./rospider setup          # 호스트 점검, NVIDIA EULA 동의
./rospider deps           # 외부 저장소 받기 (third_party/)
./rospider build ros      # ROS 이미지 빌드
./rospider build isaac    # Isaac 이미지 빌드 (오래 걸립니다)
./rospider doctor --full  # 환경 진단과 실행 시험
```

| 명령 | 하는 일 |
| --- | --- |
| `./rospider shell` | ROS 환경에 들어갑니다 |
| `./rospider isaac` | Isaac 환경에 들어갑니다 |
| `./rospider train <인자>` | Isaac Lab 학습을 실행합니다 |
| `./rospider doctor` | 환경을 진단하고 해결 방법을 알려 줍니다 |

`shell`과 `isaac` 뒤에 명령을 붙이면 들어가지 않고 그 명령만 실행합니다.

## 구성

| 환경 | Python | 포함 내용 | 상태 |
| --- | --- | --- | --- |
| ROS | 3.10 | ROS 2 Humble, Gazebo Fortress, Nav2, MoveIt | 사용 가능 |
| Isaac | 3.11 | Isaac Sim 5.1, Isaac Lab 2.3.1, PyTorch 2.7.0, CUDA 12.8 | 사용 가능 (headless로 확인) |

Python이 두 개인 것은 의도된 구성입니다. Humble은 3.10, Isaac Sim 5.1은 3.11이 필요합니다. [이유 보기](docs/ARCHITECTURE.md#1-python은-310과-311을-둘-다-쓴다)

## 폴더 구조

소스와 생성물을 나눕니다. git은 소스만 추적합니다. [이유 보기](docs/ARCHITECTURE.md#10-소스와-생성물을-나눈다)

```text
rospider/
├── rospider               환경 명령 (./rospider help)
├── deps.repos             외부 저장소 주소와 고정 커밋 (vcstool 형식)
├── colcon_defaults.yaml   colcon 설정 (src/ 전체 + 공식 메시지 패키지 2개)
├── docker/                이미지, compose, 셸 설정, DDS 설정, 젯슨 컨테이너
├── docs/
│   ├── ARCHITECTURE.md    설계 결정
│   ├── design/            설계안 (계단 학습, 센서, 보드, 내비, 최종 계획)
│   ├── experiments/       실험 기록
│   ├── jetson/            젯슨 세팅 기록, 서보 번호표 (SERVO_MAP.md)
│   ├── issues/            문제 기록 (URDF 점검·질량, 젯슨 변경 내역)
│   └── research/          조사 자료 (최종 목표 보고서와 근거 노트, 강화학습·센서 조사)
├── src/                   ROS 2 패키지 (rsp_*)
│   ├── rsp_description/   URDF (측정 질량 반영 모델과 비교용 원본), 하드웨어 값
│   ├── rsp_bringup/       시뮬·실기체 launch와 설정
│   ├── rsp_sim_io/        Isaac Sim에서 공식 토픽 흉내 (서보 모델, 관절 읽기 한계, IMU)
│   ├── rsp_policy_runner/ 학습한 보행 정책(ONNX) 실행 (PC 시뮬과 젯슨 공용)
│   ├── rsp_hw/            제어 보드 드라이버 (서보 버스, IMU, 배터리, 게임패드), 시험용 가짜 보드
│   ├── rsp_sensors/       공식 토픽을 표준 메시지로 바꾸는 어댑터, 주기·상태 감시, 읽기 전용 보정 도구
│   ├── rsp_scan_level/    걷는 중 2D 라이다 스캔 보정 (IMU 기울기, 바닥 맞은 빔 제거)
│   ├── rsp_odom/          발 접촉 센서 없는 다리 오도메트리
│   ├── rsp_nav/           Nav2 설정, 이름 붙인 장소 표, 장소 방문 노드
│   ├── rsp_teleop/        게임패드·키보드 수동 조종
│   ├── rsp_arm/           팔 기구학, 팔 끝으로 선 따라가기 (용접 추종 흉내)
│   └── rsp_dashboard/     조종 웹 페이지와 시연 페이지 (reference/에 시연 페이지 시안)
├── rl/                    학습 계층, Isaac Lab 확장 형식 (ROS 패키지 아님)
│   ├── scripts/           실행 스크립트
│   └── source/rsp_rl/     pip로 설치하는 패키지
├── hardware/              3D 출력 부품 (출력 공차 규칙은 hardware/README.md)
│   ├── laser_tool/        팔 끝 레이저 엔드이펙터, 판별 폴더 v1~v18
│   ├── leg_servo_mock/    다리 서보 HX-35H 자리에 끼우는 돌지 않는 목업
│   └── arm_servo_mock/    팔 2번 관절 HX-35H 자리에 끼우는 돌지 않는 목업 (0 rad)
├── tools/
│   ├── fetch_deps.py      deps.repos대로 외부 저장소 받기
│   ├── *.py               시뮬 결과 분석·그림 (계단, 내비, SLAM, 오도메트리, 견고성)
│   ├── *.sh               시뮬 실행 묶음 (계단, 내비, 용접 과제, 견고성 평가, 스택 점검)
│   └── jetson/            젯슨 서보 읽기·시험·배포 도구, 용접선 추종(weld_follow), AprilTag 정렬+긋기(weld_tag_walk), YOLO 화면(seam_view) (실물을 움직이는 도구 포함, 승인 후 사용)
│
│  아래는 git 제외
├── third_party/           ./rospider deps로 받은 외부 저장소 (고치지 않음)
├── ws/                    colcon 빌드 결과
├── data/                  학습 결과 (USD, 체크포인트, 텐서보드, 평가)
└── local/                 이 PC에만 두는 참고 자료 (기존 저장소, 메모)
```

컨테이너 안에서는 저장소가 `~/rospider`로 보이고, `~/rospider/ws`에서 시작합니다.

## 준비물

- Ubuntu 22.04
- NVIDIA GPU와 드라이버 580
- Docker Engine, Docker Compose, NVIDIA Container Toolkit
- 디스크 여유 공간: ROS 이미지만 약 6GB, Isaac 이미지는 약 36GB (직접 빌드하면 빌드 캐시가 더 필요합니다. 100GB 이상 권장)

### 드라이버 설치

```bash
sudo apt-get update
sudo apt-get install -y nvidia-driver-580-open
sudo reboot
```

재부팅 후 버전을 확인합니다.

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv
```

> `ubuntu-drivers autoinstall`은 쓰지 마세요. 팀 표준이 아닌 595가 설치될 수 있습니다.

자동 업그레이드를 막으려면 설치된 드라이버 패키지를 `apt-mark hold`로 고정합니다.

### Docker 설치

[Docker Engine](https://docs.docker.com/engine/install/ubuntu/)과 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)을 공식 문서대로 설치한 뒤 아래를 실행합니다.

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo usermod -aG docker "$USER"   # 적용하려면 다시 로그인
```

`docker` 그룹은 사실상 root 권한과 같습니다.

컨테이너에서 GPU가 보이는지 확인합니다.

```bash
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

## ROS 환경 사용

```bash
./rospider shell
```

패키지는 `src/`에 넣습니다. 컨테이너는 `~/rospider/ws`에서 시작하고, `colcon build`만 실행하면 [colcon_defaults.yaml](colcon_defaults.yaml) 설정에 따라 `src/`의 모든 패키지와 필요한 공식 메시지 패키지를 빌드합니다. 빌드 결과는 `ws/`에만 생기고, 새 셸을 열면 자동으로 불러옵니다.

```bash
colcon build
source install/setup.bash
```

## Isaac 환경 사용

Isaac Sim을 실행하려면 PC마다 NVIDIA EULA에 동의해야 합니다. `./rospider setup`에서 내용을 확인하고 직접 동의합니다. 동의 기록은 `docker/.env`에 남고, 이 파일은 커밋하지 않습니다.

컨테이너 안에서 Python은 `$ISAAC_PY`로 실행합니다. 아래는 Isaac Lab 예제를 짧게 학습하는 명령입니다.

```bash
./rospider train --task Isaac-Velocity-Flat-Anymal-C-v0 --num_envs 1024 --max_iterations 10
```

결과는 `data/logs/`에 저장됩니다. `pip check`에 나오는 경고 3건은 [알고 있는 경고](docs/ARCHITECTURE.md#7-isaac-lab을-설치할-때-예외를-둔다)입니다.

## ROSpider 학습

학습 코드는 `third_party/rospider-rl`을 고치지 않고 씁니다. `./rospider rl`이 [rl/scripts/rospider_rl.sh](rl/scripts/rospider_rl.sh)를 거쳐 실행합니다. 이 스크립트는 다음을 맞춥니다.

- **로봇 모델:** 실측 URDF(`rospider_measured`)를 씁니다. 원본과 비교하려면 `RSP_MODEL=rospider_original`을 줍니다.
- **결과 위치:** 모두 `data/`에 저장합니다.
- **설정 전달:** 호스트의 `RS_*` 환경변수를 컨테이너로 넘깁니다. `RSP_WEIGHTS`로 설정 파일을 줄 수도 있습니다.

```bash
./rospider deps                                   # third_party/ 받기 (처음 한 번)
./rospider rl scripts/import_legs_usd.py          # URDF → data/usd/rospider_measured.usd
./rospider rl train.py --task Rospider-Flat-v0 --headless --num_envs 2048 --max_iterations 1200
```

평지 학습 뒤에는 실제 계단 세트장 지형으로 이어서 학습합니다. 이 지형은 오르막 4단, 참, 내리막 4단이 한 덩어리입니다. [rl/scripts/stairs_rounds.sh](rl/scripts/stairs_rounds.sh)가 라운드마다 앞 라운드의 마지막 체크포인트에서 이어 학습하고, 세트장 평가까지 합니다. 보상 설정은 rospider-rl의 11/07 최종값(`set_weights.env`)을 씁니다.

```bash
rl/scripts/stairs_rounds.sh 13 1200     # 13라운드 x 1,200 iteration, 결과는 data/outputs/stairs_rounds/
touch data/outputs/stairs_rounds/STOP   # 현재 라운드가 끝나면 멈춤. 다시 실행하면 이어서 진행
```

| `data/` 안 | 내용 |
| --- | --- |
| `usd/` | URDF에서 만든 USD |
| `logs/rsl_rl/<실험>/<날짜>/` | 체크포인트(`model_*.pt`), 텐서보드, 설정 기록 |
| `logs/eval_*.npz` | 계단 평가 결과 |

## Isaac과 ROS 연결

두 환경을 각각 띄우면 ROS 토픽으로 통신합니다. 기본값이 같아 따로 설정할 것은 없습니다.

- **시작 지연:** 렌더링을 쓰는 장면은 첫 스텝까지 1분 가까이 걸릴 수 있고, 그동안 토픽이 나오지 않습니다.
- **시뮬레이션 시간:** Isaac은 실시간에 맞춰 돌지 않습니다. 시뮬레이션 시간을 따라야 하는 ROS 노드는 `/clock`과 `use_sim_time`을 쓰세요.
- **`/clock` 발행:** 시뮬레이션이 재생 중이고 앱이 업데이트될 때 나옵니다. `world.step(render=True)`로 확인했습니다.

## 실기체 연결

기본 설정에서는 ROS와 Gazebo 통신이 이 PC 안에만 머뭅니다. 실기체와 통신하려면 셸 진입 전에 값을 바꿉니다.

```bash
export ROS_LOCALHOST_ONLY=0
export IGN_IP=<이 PC의 IP>
./rospider shell
```

## 문서 규칙

환경을 바꾸는 결정은 [아키텍처 문서](docs/ARCHITECTURE.md)에 이유와 검토한 대안을 함께 남기고, 사용법이 바뀌면 이 문서도 고칩니다.
