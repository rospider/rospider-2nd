# 환경 아키텍처

ROSpider 팀 개발 환경의 구조와, 그렇게 정한 이유를 기록합니다.
설치와 실행 방법은 [README](../README.md)를 보세요.

## 전체 구조

이미지는 두 개이고, Isaac 이미지는 ROS 이미지 위에 쌓입니다. Python은 환경별로 나눕니다.

```text
호스트: Ubuntu 22.04, NVIDIA 드라이버 580, Docker, NVIDIA Container Toolkit
├─ 컨테이너 rospider-ros (이미지 rospider-env:ros)
│    Python 3.10 (시스템)
│    ROS 2 Humble, Gazebo Fortress, Nav2, MoveIt, colcon
│
└─ 컨테이너 rospider-isaac (이미지 rospider-env:isaac)
     Python 3.11 (별도 환경)
     Isaac Sim 5.1, Isaac Lab 2.3.1, PyTorch 2.7.0 + CUDA 12.8, rsl_rl

두 컨테이너는 Python 코드를 공유하지 않고 ROS 토픽(DDS)으로 통신합니다.
```

## 버전

모두 검증 PC에서 확인한 값입니다.

| 구분 | 항목 | 버전 | 상태 |
| --- | --- | --- | --- |
| 호스트 | NVIDIA 드라이버 | `nvidia-driver-580-open` 580.178.04 | ✅ |
| 호스트 | Docker / Compose | 29.9.3 / v5.7.0 | ✅ |
| 호스트 | NVIDIA Container Toolkit | 1.20.1 | ✅ |
| ROS | OS | Ubuntu 22.04.5 | ✅ |
| ROS | ROS 2 | Humble | ✅ |
| ROS | Gazebo | 6.18.0 (Fortress) | ✅ 서버 모드만 |
| ROS | Python | 3.10.12 | ✅ |
| 공통 | 미들웨어 | CycloneDDS | ✅ Isaac과 ROS 양방향 |
| Isaac | Python | 3.11.18 | ✅ |
| Isaac | Isaac Sim | 5.1.0.0 (Kit 107.3.3) | ✅ headless만 |
| Isaac | Isaac Lab | 2.3.1 (`5c2ec81`) | ✅ |
| Isaac | PyTorch / CUDA | 2.7.0+cu128 / 12.8 | ✅ |
| Isaac | `rsl-rl-lib` | 3.0.1 | ✅ |
| Isaac | numpy / packaging | 1.26.0 / 23.0 | ✅ |
| Isaac | tensordict | 0.8.3 | ✅ |

RTX 5070 Laptop에서 headless로 아래를 확인했습니다. GUI는 아직 시험하지 않았습니다.

- 카메라 렌더링(RGB, 깊이)
- Isaac Lab 기본 예제(ANYmal-C 평지, 로봇 1,024대) 10 iteration 학습과 체크포인트 저장. 실행 경로만 확인한 시험이며, 학습 성능을 검증한 것은 아닙니다.

CUDA는 호스트에 따로 설치하지 않습니다. 호스트에는 드라이버만 두고, CUDA 런타임은 PyTorch 패키지와 함께 컨테이너에 들어갑니다.

## 설계 결정

### 1. Python은 3.10과 3.11을 둘 다 쓴다

**이유**

- ROS 2 Humble의 apt 패키지는 Ubuntu 22.04의 Python 3.10에 맞춰 빌드되어 있습니다. `rclpy` 같은 C 확장은 3.11에서 불러올 수 없습니다.
- Isaac Sim 5.1은 Python 3.11 전용입니다.
- 실기체도 Ubuntu 22.04와 Humble을 쓰므로, ROS 쪽을 apt 패키지로 두면 실기체와 같은 배포판을 유지할 수 있습니다.
- Isaac 쪽은 numpy와 packaging 버전이 조금만 어긋나도 깨집니다. 환경을 나누면 ROS 패키지의 의존성과 부딪히지 않습니다.

**검토한 대안**

| 대안 | 채택하지 않은 이유 |
| --- | --- |
| 전부 3.10 | Isaac Sim 5.1을 쓸 수 없습니다. 4.5로 내려야 합니다. |
| 전부 3.11, Humble 소스 빌드 | MoveIt, Nav2, `ros_gz`까지 직접 빌드하고 유지해야 합니다. |
| 전부 3.11, RoboStack(conda) | 실기체와 패키지 구성이 달라지고, Isaac 고정 버전과의 충돌 여부도 미검증입니다. |
| Isaac 내장 ROS만 사용 | Nav2, MoveIt, Gazebo 연동을 대신할 수 없습니다. |

**지켜야 할 규칙**

- Isaac 환경에서는 `/opt/ros/humble/setup.bash`를 source하지 않습니다. 3.10 경로가 섞여 import 오류가 납니다. Isaac 이미지는 `ROSPIDER_ENV=isaac`과 자체 entrypoint를 Dockerfile에 두어, `docker compose`와 `docker run` 어느 쪽으로 띄워도 ROS를 불러오지 않습니다.
- 3.11 환경은 자동 활성화하지 않고 절대 경로로 실행합니다.
- ROS 쪽에서 빌드한 자체 메시지 패키지는 Isaac의 3.11에서 바로 import할 수 없습니다. 필요하면 ROS 쪽 노드를 사이에 둡니다.

### 2. Isaac Sim은 5.1, 드라이버는 580으로 고정한다

**이유**

- 팀 표준 드라이버가 580입니다. NVIDIA는 Isaac Sim 5.1의 Linux 시험 드라이버로 580.65.06을 안내합니다.
- Isaac Sim 6.1의 요구 드라이버는 595.58.03이므로 이 환경에서 고려하지 않습니다.
- 드라이버는 컨테이너로 분리되지 않고 호스트 전체가 공유합니다. 그래서 PC마다 같은 드라이버를 설치해야 합니다.

**지켜야 할 규칙**

- `ubuntu-drivers autoinstall`을 쓰지 않습니다. 595-open이 추천되어 설치될 수 있습니다.
- RTX 5070 Laptop에서는 `-open` 패키지로 검증했습니다.
- 설치 후 `apt-mark hold`로 패키지를 고정합니다.
- 일부 580 빌드는 Isaac Sim 5.1 크래시 사용자 보고가 있으므로, 다른 빌드로 바꾸면 다시 시험합니다.

### 3. 이미지는 두 개로 나누고, 명령어로 환경을 고른다

`Dockerfile`의 `ros`와 `isaac` 스테이지가 각각 이미지가 됩니다. `isaac`은 `ros` 위에 쌓이므로 두 이미지가 레이어를 공유하고, 디스크를 두 배로 쓰지 않습니다.

**이유**

- ROS만 쓰는 사람은 큰 Isaac 이미지를 받지 않아도 됩니다.
- 이미지마다 시작 설정이 하나로 정해집니다. 이미지 하나로 두 환경을 쓰면 실행할 때마다 `ROSPIDER_ENV`와 entrypoint를 바꿔야 해서, 잘못 띄우면 Python 경로가 섞입니다.
- 사용자는 이미지를 직접 고르지 않습니다. 앞으로 만들 `./rospider` 명령이 알맞은 컨테이너를 띄웁니다.

**지켜야 할 규칙**

- Isaac 이미지에도 ROS 파일이 들어 있지만, ROS 작업은 ROS 컨테이너에서 합니다.

NVIDIA 공식 Isaac Sim 이미지는 ROS가 들어 있지 않고, 팀이 검증한 설치 방식도 pip이므로 쓰지 않습니다.

### 4. ROS 통신은 기본적으로 localhost에만 둔다

컨테이너는 DDS 탐색을 위해 `network_mode: host`를 씁니다. 이전에 DDS 멀티캐스트가 LAN으로 나가 네트워크가 끊긴 기록이 있어, 기본값을 `ROS_LOCALHOST_ONLY=1`과 `IGN_IP=127.0.0.1`로 둡니다.

실기체에 연결할 때는 이 두 값을 사용하는 네트워크에 맞게 바꿉니다.

Isaac 서비스도 `ROS_DOMAIN_ID`, `ROS_LOCALHOST_ONLY`, `RMW_IMPLEMENTATION`을 ROS 서비스와 같은 값으로 둡니다. 값이 다르면 두 환경이 서로를 찾지 못하거나 DDS 트래픽이 LAN으로 나갈 수 있습니다. Isaac은 이미지에 설정한 내장 Humble 라이브러리로 통신합니다. 이 구성으로 `/clock`, `JointState`, `Imu`를 ROS 쪽에서, `Twist`와 문자열을 Isaac 쪽에서 수신하는 것을 확인했습니다.

### 5. 버전은 고정한다

- 베이스 이미지는 digest로 고정합니다.
- PyTorch는 `docker/isaac-torch.txt`, CUDA 런타임은 `docker/isaac-cuda.txt`로 고정합니다.
- Python 패키지 전체는 `docker/isaac-lock.txt`로 고정합니다. 시험을 통과한 빌드의 `pip freeze`에서 만들었고, 이 파일로 다시 빌드한 결과가 lock과 정확히 일치하는 것을 확인했습니다.
- Isaac Lab은 태그 v2.3.1의 commit으로 고정합니다.
- `transformers`, `protobuf`, `warp-lang`처럼 Isaac Lab이 상한을 두지 않은 패키지는 lock을 만들 때의 최신판입니다. 팀이 학습에 쓴 환경과는 아직 대조하지 않았습니다.
- apt 패키지는 빌드 시점의 최신판이 설치됩니다. 팀 전체의 버전을 완전히 맞추려면 빌드된 이미지를 공유해야 합니다.

### 6. Isaac Sim을 설치한 뒤 일부 패키지를 교체한다

`docker/Dockerfile`의 `isaac` 스테이지는 아래 순서로 설치합니다. 순서와 옵션은 `rospider-rl`의 `docs/isaac_sim_5.1_설치.md`에 기록된 문제를 따른 것입니다.

| 순서 | 작업 | 이유 |
| --- | --- | --- |
| 1 | `isaacsim[all,extscache]==5.1.0.0` 설치 | 기본 패키지만 설치하면 실행 시점에 확장을 인터넷에서 받으려다 실패할 수 있습니다. |
| 2 | torch, torchvision, torchaudio를 cu128로 강제 교체 | Isaac Sim이 설치하는 CUDA 12.6용 torch에는 RTX 50 계열용 커널(`sm_120`)이 없습니다. 버전 번호가 같아 pip이 교체를 건너뛰므로 강제 옵션이 필요합니다. |
| 3 | CUDA 런타임 패키지 12개를 고정 버전으로 설치 | 2번을 `--no-deps`로 하면 런타임이 12.6에 남아 커널 생성 때 오류가 납니다. |
| 4 | numpy 1.26.0, packaging 23.0으로 고정 | numpy 2.x는 `isaaclab_rl`을, 다른 packaging 버전은 `isaacsim-core`를 깨뜨립니다. |

1~4번을 Docker 레이어 하나에서 실행해, 교체된 CUDA 12.6 패키지가 이미지 크기에 남지 않게 합니다.

### 7. Isaac Lab을 설치할 때 예외를 둔다

| 예외 | 이유 | 남는 영향 |
| --- | --- | --- |
| `starlette`를 0.45.3에서 0.49.1로 올림 | Isaac Lab 2.3.1이 0.49.1을 요구합니다. | Isaac Sim의 `fastapi` 요구(0.46 미만)와 어긋납니다. 학습에는 영향이 없었지만 Isaac Sim의 웹 기능은 시험하지 않았습니다. |
| 빌드할 때만 `setuptools<81` 사용 | `flatdict` 빌드에 `pkg_resources`가 필요합니다. | 실제 환경의 `setuptools`는 그대로입니다. |
| `quadprog` 제거 | Isaac Lab 공식 Docker 이미지도 제거합니다. | `pin-pink`가 요구하는 패키지라 Pink IK 기능을 쓸 때 문제가 될 수 있습니다. |

그래서 `pip check`에 아래 경고 3건이 나옵니다. packaging 23.0 고정에서 오는 `wheel` 경고를 포함해 모두 알고 있는 경고입니다.

```text
pin-pink 3.1.0 requires quadprog, which is not installed.
wheel 0.48.0 has requirement packaging>=24.0, but you have packaging 23.0.
fastapi 0.115.7 has requirement starlette<0.46.0,>=0.40.0, but you have starlette 0.49.1.
```

`docker/isaac-lock.txt`에는 설치 과정에서 필요한 `quadprog==0.1.14`도 들어 있습니다.

### 8. 환경은 `./rospider` 명령으로 다룬다

사용자가 compose 옵션과 Python 경로를 몰라도 되도록 저장소 최상위의 `rospider` 스크립트가 처리합니다.

- **EULA:** `setup`에서 사용자가 `yes`를 직접 입력해야 기록합니다. 동의가 없으면 Isaac 명령은 실행을 거부합니다. 이미지에는 동의 값을 넣지 않습니다.
- **`sudo`:** 스크립트는 `sudo`를 실행하지 않습니다. 호스트 문제는 해결 명령만 안내합니다.
- **`ws/`:** git이 추적하지 않는 폴더라 새로 받으면 없습니다. Docker가 root 소유로 만들지 않도록 스크립트가 먼저 만듭니다. `docker compose`를 직접 쓸 때는 `ws/`를 먼저 만들어야 합니다.
- **`doctor`:** 호스트, 이미지, 패키지 버전, Python 경로 분리를 확인합니다. `--full`을 붙이면 Isaac Sim 실행과 학습 1 iteration까지 시험합니다. 카메라 렌더링과 토픽 연결은 포함하지 않습니다.
- **이미지 배포:** 레지스트리를 아직 정하지 않아 내려받기 명령이 없습니다. 지금은 PC마다 직접 빌드합니다.

## 알려진 제약

- **GPU 사양:** 검증 PC의 RTX 5070 Laptop(VRAM 8GB)은 Isaac Sim 5.1 공식 최소치인 16GB에 못 미칩니다. RAM도 30GB로 공식 최소 32GB보다 적습니다. 640×480 카메라 1대를 렌더링한 단순한 장면에서 VRAM은 약 2.9GB(최고값, 2초 간격 측정)였지만, GUI나 복잡한 장면, 대규모 학습은 부족할 수 있습니다.
- **IOMMU 경고:** 검증 PC에서 Isaac Sim 실행 시 `IOMMU is enabled` 경고가 나옵니다. 시험 중 문제는 없었습니다.
- **첫 렌더링:** 처음 카메라를 쓰면 셰이더 준비 등으로 오래 걸릴 수 있습니다. 120스텝 렌더링에 첫 시험은 91초, 다음 시험은 52초가 걸렸습니다. 첫 시험에서는 바닥 재질이 회색으로 나왔고 다음 시험에서는 파란 격자로 나왔습니다. 재질 로딩 시점 때문으로 보이지만 원인은 확인하지 않았습니다.
- **Isaac 시작 지연:** 렌더링을 쓰는 장면은 첫 스텝까지 시험에서 53초가 걸렸고, 그동안 `/clock`을 포함한 토픽이 나오지 않았습니다. 첫 연결 시험의 `/clock` 실패도 이 구간을 기다리다 끝난 것으로 판단했습니다.
- **디스크:** Isaac 이미지는 35.8GB입니다. 직접 빌드하면 빌드 캐시가 더 쌓입니다. 검증 PC에서는 재빌드를 반복해 캐시가 70GB까지 늘었습니다.
- **인터넷:** 오프라인 환경은 시험하지 않았습니다. 기본 바닥이나 로봇 예제가 온라인 에셋을 쓸 수 있습니다.
- **기존 코드:** `rospider` 저장소의 Isaac 백엔드와 `rl/`은 Isaac Sim 6.1 기준이라 이 환경에서 그대로 돌지 않습니다.
- **기존 스크립트:** `rospider-rl`의 스크립트에는 `/home/choi/...`와 `~/class_ws/...` 경로가 고정되어 있습니다.
- **ROSpider 코드 미검증:** 이 환경의 학습 시험은 Isaac Lab 기본 예제로 했습니다. `rospider-rl`의 코드와 r2 정책은 아직 이 환경에서 실행하지 않았습니다.
- **다른 PC 미검증:** 지금까지의 결과는 모두 검증 PC 한 대에서 나온 것입니다.
