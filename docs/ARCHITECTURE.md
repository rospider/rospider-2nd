# 환경 아키텍처

ROSpider 팀 개발 환경의 구조와, 그렇게 정한 이유를 기록합니다.
설치와 실행 방법은 [README](../README.md)를 보세요.

## 전체 구조

이미지는 두 개이고, Isaac 이미지는 ROS 이미지 위에 쌓입니다. Python은 환경별로 나눕니다.

```text
호스트: Ubuntu 22.04, NVIDIA 드라이버 580, Docker, NVIDIA Container Toolkit
├─ 컨테이너 rospider-env-ros (이미지 rospider-env:ros)
│    Python 3.10 (시스템)
│    ROS 2 Humble, Gazebo Fortress, Nav2, MoveIt, colcon
│
└─ 컨테이너 rospider-env-isaac (이미지 rospider-env:isaac)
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
- **`ws/`:** 빌드 결과와 학습 결과만 두는 폴더로, git이 추적하지 않아 새로 받으면 없습니다. Docker가 root 소유로 만들지 않도록 스크립트가 먼저 만듭니다. `docker compose`를 직접 쓸 때는 `ws/`를 먼저 만들어야 합니다.
- **`doctor`:** 호스트, 이미지, 패키지 버전, Python 경로 분리를 확인합니다. `--full`을 붙이면 Isaac Sim 실행과 학습 1 iteration까지 시험합니다. 카메라 렌더링과 토픽 연결은 포함하지 않습니다.
- **이미지 배포:** 레지스트리를 아직 정하지 않아 내려받기 명령이 없습니다. 지금은 PC마다 직접 빌드합니다.

### 9. 이 저장소가 ROSpider 프로젝트의 새 기준이다

같은 ROSpider 프로젝트이지만, 기존 저장소([rospider/rospider](https://github.com/rospider/rospider), [rospider/rospider-rl](https://github.com/rospider/rospider-rl))는 실물 없이 만들었고 방식이 저장소마다 제각각이었습니다. 이 저장소(`donghee-ai/rospider-dev-setup`)에서 기준을 새로 정하고, 그 기준에 맞는 것만 들여옵니다(2026-11-07 결정).

- **기존 저장소:** `local/archive/`(git 제외)에 두고 참고 자료로 씁니다. 구조를 그대로 따르지 않습니다.
- **들여올 때:** 이 문서의 기준(버전 고정, 절대 경로 없음, 실물에서 확인한 값 우선)을 통과한 코드와 값만 가져오고, 가져온 출처와 커밋을 남깁니다.
- **실물 값:** 질량, 서보 사양, 통신 설정처럼 실물로 확인할 수 있는 값은 실물 확인 결과를 기준으로 삼습니다.

확정한 실물 값은 아래와 같습니다.

| 값 | 기준 | 근거 | 확정 |
| --- | --- | --- | --- |
| 로봇 전체 질량 | **3.253 kg** | 2026-11-03 분해 계측 ([docs/issues/official-urdf-mass-errors.md](issues/official-urdf-mass-errors.md)) | 2026-11-07 |

- 학습에 쓰는 URDF는 링크 질량 합이 이 값과 맞아야 합니다. rospider-rl `649af6b`의 `rospider_real.urdf`는 3.674 kg으로, `leg_center_*` 6개에 다리 질량이 중복(+424 g)되어 기준을 통과하지 못합니다.
- rospider-rl 커밋 메시지의 "3,674 g"은 이 URDF의 합계이고 실측이 아닙니다.
- 이 기준에 맞춘 URDF는 결정 11의 `rospider.urdf`와 `rospider_walk.urdf`입니다(2026-11-08부터). 그 전에 쓴 `rospider_measured.urdf`(3.2561 kg)는 지난 학습 재현용으로만 남깁니다.

기존 저장소와 한 PC에서 함께 써도 섞이지 않도록 이름은 겹치지 않게 둡니다.

| 대상 | 이 저장소의 이름 | 겹치던 이름 |
| --- | --- | --- |
| 컨테이너 | `rospider-env-ros`, `rospider-env-isaac` | `rospider-isaac` |
| 새 ROS 패키지 | `rsp_` 접두어 (예: `rsp_policy_runner`) | `rospider_policy`, `rospider_bringup` 등 |

같은 이름의 ROS 패키지를 겹쳐 source하면 나중 것이 앞의 것을 가리고, 같은 이름의 컨테이너는 동시에 띄울 수 없습니다.

### 10. 소스와 생성물을 나누고, 흔한 배치를 따른다

ROS 2 프로젝트와 Isaac Lab 확장에서 흔히 쓰는 배치를 따릅니다. 처음 보는 사람도 알아보기 쉽고, 다른 로봇이나 프로젝트로 옮겨 쓰기 쉽게 하려는 것입니다(2026-11-07 결정).

| 위치 | 내용 | git |
| --- | --- | --- |
| `src/` | 우리 ROS 2 패키지. 이름은 `rsp_` 접두어 | 추적 |
| `rl/` | 학습 계층. Isaac Lab 확장 템플릿 형식(`source/rsp_rl/` + `setup.py`) | 추적 |
| `tools/` | 보조 스크립트, 젯슨 도구(`tools/jetson/`) | 추적 |
| `docs/` | 설계 결정, 젯슨 기록(`docs/jetson/`), 문제 기록(`docs/issues/`) | 추적 |
| `deps.repos` | 외부 저장소 주소와 고정 커밋 (vcstool 형식) | 추적 |
| `colcon_defaults.yaml` | colcon 기본 설정 | 추적 |
| `third_party/` | `deps.repos`로 받은 외부 저장소. 고치지 않음 | 제외 |
| `ws/` | colcon 빌드 결과(`build/`, `install/`, `log/`) | 제외 |
| `data/` | 학습 결과(USD, 체크포인트, 텐서보드, 평가). 배포할 최종 정책만 따로 골라 공유합니다 | 제외 |
| `local/` | 이 PC에만 두는 참고 자료(기존 저장소, 메모) | 제외 |

- **컨테이너 연결:** 저장소 전체를 `~/rospider` 하나로 연결하고, `~/rospider/ws`에서 시작합니다.
  - 이미지에는 예전 경로 `~/ws`가 시작 폴더로 들어 있습니다. compose의 `working_dir`이 이를 덮어씁니다.
  - 셸 설정(`docker/rospider_env.sh`)은 compose가 이미지 안 사본 위에 연결합니다. 그래서 고쳐도 이미지를 다시 빌드할 필요가 없습니다.
- **colcon:** `colcon_defaults.yaml`이 `src/` 전체와, 우리가 쓰는 공식 메시지 패키지 2개(`servo_controller_msgs`, `ros_robot_controller_msgs`)의 폴더만 찾게 합니다.
  - `src/`에 새 패키지를 넣으면 따로 설정하지 않아도 빌드됩니다.
  - 공식 패키지를 더 쓰려면 그 폴더를 목록에 추가합니다.
- **외부 저장소:** `./rospider deps`가 호스트의 git으로 받습니다.
  - 비공개 저장소도 각자의 git 로그인으로 받을 수 있습니다.
  - 이미 고정 커밋이면 그대로 두고, 로컬 변경이 있으면 건드리지 않고 알려 줍니다.
  - `vcs import third_party < deps.repos`로 받아도 결과는 같습니다.
- **학습 실행:** `./rospider rl`이 `rl/scripts/rospider_rl.sh`로 `third_party/rospider-rl` 스크립트를 고치지 않고 실행합니다(2026-11-08 결정).
  - 실측 URDF를 쓰도록 `RS_MODEL`, `RS_URDF`, `RS_USD`를 정합니다.
  - rospider-rl이 쓰는 `~/class_ws/rospider_rl/{usd,logs}`를 컨테이너 안에서 `data/`로 연결합니다.
  - 작업 폴더를 `data/`로 둬서 Isaac Lab 로그도 `data/logs/`에 쌓이게 합니다.
  - `PYTHONDONTWRITEBYTECODE=1`로 `third_party/`에 캐시 파일이 생기지 않게 합니다.
- **외부 코드를 고칠 일이 생기면:** `third_party/`를 직접 고치지 않습니다. 생성 스크립트(예: `src/rsp_description/scripts/make_urdf.py`)나 감싸는 코드(`rl/source/rsp_rl/rsp_rl/compat/`)로 처리합니다.
- **문제 기록의 공개 범위:** `docs/issues/`의 내용은 비공개 저장소 안에서만 공유합니다. Hiwonder 공식 저장소 같은 외부에는 올리지 않습니다.

### 11. 로봇 모델은 공식 모델 전체에서 만들고, 고친 내용은 생성 스크립트에 둔다

11/07~11/08에 쓴 모델은 rospider-rl이 학습용으로 줄인 다리 모델이었습니다. 이 모델에는 문제가 둘 있었습니다(점검: [docs/issues/urdf-audit.md](issues/urdf-audit.md)). 그래서 Hiwonder 공식 모델 전체를 기준으로 바꿨습니다(2026-11-08 결정).

- 기본 자세가 실물과 달라, 무릎이 아래로 꺾이고 다리가 몸 밑으로 오므려져 있었습니다.
- 팔, 그리퍼, 센서가 없었습니다.

| 항목 | 정한 것 | 이유 |
| --- | --- | --- |
| 입력 | `third_party/hiwonder-rospider`의 공식 xacro를 고치지 않고 읽음 | 공식 모델이 갱신되면 다시 만들 수 있게 |
| 수정 | `src/rsp_description/scripts/build_models.py` 한 곳 | 무엇을 왜 고쳤는지 코드와 문서로 남기기 위해 |
| 하드웨어 값 | `src/rsp_description/config/hardware.yaml`에 출처와 함께 | 실측 > 사양 > CAD 순서로 근거를 남기기 위해 |
| 모델 두 개 | `rospider.urdf`(전체, ROS 도구용), `rospider_walk.urdf`(팔 고정, 학습·시뮬용) | 보행 학습에 팔 관절은 필요 없지만, 팔의 모양·질량·충돌은 필요함 |
| 기립 자세 | 공식 70 mm 자세 | 공식 펌웨어(`build_in_pose.py`)와 같은 자세. 실물 걸음과 같은 기준에서 학습 |
| 메시 | 공식 메시를 `package://rospider_description/`으로 참조. 복사하지 않음 | 76 MB이고 공식 저장소에 라이선스 표기가 없음 |

- **참고한 것:** 동희(`rospider/rospider` `24e7865`)의 공식 URDF 수정(`end_RM`), 서보 위치(CAD 메시에서 찾은 값), 기립 자세, 팔 보행 자세, `base_link` 루트 처리를 가져왔습니다. 질량은 동희의 공시값 3.2 kg 대신 실측값을 씁니다.
- **USD:** `rl/scripts/import_urdf.py`가 만듭니다. Isaac 컨테이너의 `ROS_PACKAGE_PATH`에 공식 패키지 폴더(`third_party/hiwonder-rospider/src/simulations`)를 넣었습니다.
- **관절 구동은 힘(force) 방식:** Isaac Sim 5.1 변환기는 가속도 방식으로 만듭니다. 가속도 방식은 kp에 관절 관성을 곱하므로 서보 토크 한계(2.45 N·m)가 실제 한계로 걸리지 않습니다. 변환 스크립트와 학습 설정 두 곳에서 힘 방식으로 바꿉니다(2026-11-08, [urdf-audit.md](issues/urdf-audit.md) 12번).

### 12. 계단 학습 v1: rospider-rl 환경 위에 새 모델과 옆 이탈 방지를 얹는다

설계와 근거는 [docs/design/stairs-training.md](design/stairs-training.md)에 있습니다(2026-11-08 결정).

- **코드:** `rl/source/rsp_rl/rsp_rl/tasks/`에 있습니다(`walk_asset.py`, `mdp_v1.py`, `stairs_v1.py`, `agents.py`). rospider-rl의 `RospiderStairsEnvCfg`를 상속합니다. 세트장 지형, 6족 보상, 증분 행동은 그대로 씁니다.
- **단계:** `Rsp-Flat-v1`(평지, 방향 무작위)로 시작하고, 같은 관측·행동 공간의 `Rsp-Stairs-v1`(세트장 70 %, 넓은 세트장 15 %, 평지 15 %)로 이어서 학습합니다.
- **옆 이탈 방지:** 중앙선 복귀 명령(pure pursuit), critic에 옆 거리, 옆 거리·옆 속도 벌점, 0.25 m 이탈 종료를 씁니다.
  - 정책은 옆 거리를 보지 않습니다. 실물에서 읽을 수 없기 때문입니다.
  - 실물이 혼자 할 수 있는 것은 IMU 방향 유지입니다. 평가도 이 조건(`--heading_hold`)과, 옆 거리를 아는 바깥 제어가 있는 조건(`--center_hold`)으로 나눠서 봅니다.

## 알려진 제약

- **GPU 사양:** 검증 PC의 RTX 5070 Laptop(VRAM 8GB)은 Isaac Sim 5.1 공식 최소치인 16GB에 못 미칩니다. RAM도 30GB로 공식 최소 32GB보다 적습니다. 640×480 카메라 1대를 렌더링한 단순한 장면에서 VRAM은 약 2.9GB(최고값, 2초 간격 측정)였지만, GUI나 복잡한 장면, 대규모 학습은 부족할 수 있습니다.
- **Isaac 종료 멈춤:** 2026-11-07 URDF import 시험에서 결과를 다 낸 뒤 `app.close()`가 돌아오지 않아 컨테이너를 멈춰야 했습니다. 같은 스크립트가 앞서 세 번은 정상 종료했습니다. rospider-rl 기록에도 같은 증상이 있습니다. 긴 작업은 결과를 먼저 파일로 남기고, 종료에 `timeout`을 둡니다.
- **IOMMU 경고:** 검증 PC에서 Isaac Sim 실행 시 `IOMMU is enabled` 경고가 나옵니다. 시험 중 문제는 없었습니다.
- **첫 렌더링:** 처음 카메라를 쓰면 셰이더 준비 등으로 오래 걸릴 수 있습니다. 120스텝 렌더링에 첫 시험은 91초, 다음 시험은 52초가 걸렸습니다. 첫 시험에서는 바닥 재질이 회색으로 나왔고 다음 시험에서는 파란 격자로 나왔습니다. 재질 로딩 시점 때문으로 보이지만 원인은 확인하지 않았습니다.
- **Isaac 시작 지연:** 렌더링을 쓰는 장면은 첫 스텝까지 시험에서 53초가 걸렸고, 그동안 `/clock`을 포함한 토픽이 나오지 않았습니다. 첫 연결 시험의 `/clock` 실패도 이 구간을 기다리다 끝난 것으로 판단했습니다.
- **디스크:** Isaac 이미지는 35.8GB입니다. 직접 빌드하면 빌드 캐시가 더 쌓입니다. 검증 PC에서는 재빌드를 반복해 캐시가 70GB까지 늘었습니다.
- **인터넷:** 오프라인 환경은 시험하지 않았습니다. 기본 바닥이나 로봇 예제가 온라인 에셋을 쓸 수 있습니다.
- **기존 코드:** `rospider` 저장소의 Isaac 백엔드와 `rl/`은 Isaac Sim 6.1 기준이라 이 환경에서 그대로 돌지 않습니다.
- **기존 스크립트:** `rospider-rl`의 스크립트에는 `/home/choi/...`와 `~/class_ws/...` 경로가 고정되어 있습니다.
- **ROSpider 코드 미검증:** 이 환경의 학습 시험은 Isaac Lab 기본 예제로 했습니다. `rospider-rl`의 코드와 r2 정책은 아직 이 환경에서 실행하지 않았습니다.
- **다른 PC 미검증:** 지금까지의 결과는 모두 검증 PC 한 대에서 나온 것입니다.

### 13. v2 locomotion tasks follow Isaac Lab's Spot task (2026-11-09)

The v1 tasks (incremental action, rospider-rl's reward set) never got past the first riser in eight rounds; the policies kept settling into still postures that some reward term paid for. A scripted open-loop tripod gait crosses the set at 10-25 mm (`rl/scripts/gait_probe.py`), so the model can climb. v2 (`rl/source/rsp_rl/rsp_rl/tasks/walk_v2.py`, `stairs_v2.py`) uses the absolute joint position action and the Spot flat reward set scaled to this robot, with stairs learned from velocity tracking and a terrain curriculum (legged_gym). Details: docs/design/stairs-training.md section 7.

### 14. 최종 목표: 이동, 음성, LLM, 용접선 추종 모사 (2026-11-14)

최종 목표를 아래 넷으로 정했습니다(사용자 결정). 근거 자료는 [reports/ROSpider 용접 추종 음성 LLM 조사.md](../reports/ROSpider%20용접%20추종%20음성%20LLM%20조사.md)이고, 조사 노트는 `research_notes/`에 있습니다. 보고서의 수치는 문서, 코드, 공개 자료에서 온 것이며 실물 측정값은 없습니다.

1. 팔 끝으로 용접선(이음매나 선)을 실제 용접 없이 따라간다.
2. 로봇이 목표 지점까지 스스로 이동한다.
3. 음성 명령을 받는다(한국어 포함).
4. LLM 에이전트로도 조종할 수 있다.

**설계 원칙**

| 원칙 | 이유 |
| --- | --- |
| 층마다 자기 오차를 스스로 흡수한다. 내비게이션은 근처까지만 책임지고, 팔은 도착 후 카메라로 선을 다시 찾는다 | 공식 Nav2 설정의 목표 허용 오차가 0.05~0.15 m이고, 팔 추종은 mm 단위 작업임 |
| 용접선 추종은 "먼저 훑어 경로를 만들고 따라가기"로 한다. 목표 정밀도는 mm 이하가 아니라 수 mm | 서보 한 눈금 0.24°가 팔 길이 300 mm에서 약 1.3 mm. 카메라는 0.5 m에서 3 mm 정밀도, 5~15 fps, 최소 거리 0.3 m |
| LLM은 정해진 고수준 동작(`navigate_to`, `run_arm_task`, `get_status`, `stop`)만 고른다. 실행과 완료 판정은 ROS 2 액션이 한다 | 공개 평가에서 LLM의 순서 오류와 완료 오판이 반복 보고됨. 공식 예제는 모델 출력을 `eval`로 실행함 |
| 정지 명령은 LLM과 네트워크를 거치지 않는다 | 응답 지연과 통신 끊김에 정지가 묶이면 안 됨 |
| Jetson에는 이동, 팔 인지, CPU 음성 인식을 두고 LLM은 보드 밖에 둔다 | 8 GB를 CPU와 GPU가 같이 씀. 동시 실행 시 남는 메모리는 공개 측정값이 없음 |
| 공식 코드는 복사하지 않고 인터페이스와 설정값만 참고해 다시 쓴다 | 공식 저장소에 루트 LICENSE가 없고 25개 패키지 중 21개가 라이선스 미기재. 다리·팔 기구학은 소스 없는 aarch64 바이너리 |

**진행 순서**

| 단계 | 내용 | 끝났다고 볼 기준 |
| --- | --- | --- |
| 0 | 읽기 전용 실측: 메모리, 마이크 채널 구성, 센서 주기, 공개 저장소와 로봇 이미지의 설정 차이 | 보고서 미확인 표의 "로봇에서 확인" 항목이 채워짐 |
| 1 | 이동 스킬: 다리 로봇용 Nav2 설정, 보행 기반 주행 거리 융합, 장소 이름 표, 취소와 피드백이 있는 이동 액션 | 이름 붙은 장소 왕복 성공률과 도착 오차 기록 |
| 2 | 팔 추종 스킬: 자체 팔 기구학, 손-눈 보정, 서서 테이프 직선 추종, 곡선, 영상 보정 | 옆 오차, 이격 거리, 끝점 속도, 서보 온도 기록 |
| 3 | 음성: 한국어 고정 명령, 음성 구간 검출과 스트리밍 인식, 로컬 정지어 | 명령 인식률, 오인식률, 정지 반응 시간 |
| 4 | LLM 에이전트: 1·2단계 액션을 도구로 노출, 검증·확인·기록 계층 | 올바른 동작 선택률 |
| 5 | 통합: "작업대로 가서 선을 따라가" 전체 흐름 | 연속 시연과 실패 유형 기록 |

- 1단계와 2단계는 서로 독립이라 함께 진행할 수 있습니다.
- 실물을 움직이는 단계는 승인이 있어야 합니다. 그 전에는 0단계, 시뮬레이션, 녹음·촬영 자료로 진행합니다.
- 상세 방안(젯슨 세팅, 모터와 추론 제약, 평지·계단 통합 강화학습, 계단과 SLAM 연결)은 [design/final-plan.md](design/final-plan.md)에 있습니다.
- 11/14 추가 확정: 용접은 실제로 하지 않고 선 추종만 합니다. 계단과 험지를 시연 경로에 넣습니다(계단은 2D 지도 위의 연결 구간, 험지는 속도 제한 구역). 젯슨은 출하 이미지 위에 Docker로 세팅하고, 호스트 변경은 5가지로 제한합니다.

### 15. v5: 기준 걸음새, 보상, 센서 융합을 단계별로 고친다 (2026-11-16)

11/15~16 조사(`research_notes/hexapod-rl-sensor-fusion/`)와 v4 실험 기록을 바탕으로 고칠 순서를 정했습니다(사용자 승인 11/16: "문서로 남기고 진행"). 계획과 진행 기록은 [design/v5-plan.md](design/v5-plan.md)에 있습니다.

| 정한 것 | 이유 |
| --- | --- |
| 관측 구조를 안 바꾸는 수정(기준 걸음새의 옆 성분, 보상, 명령 비율)을 먼저 한다 | v4 체크포인트에서 이어서 학습할 수 있고 계단 성능을 바로 비교할 수 있음 |
| 관측 구조를 바꾸는 수정은 한 번에 모아 증류로 옮긴다 | 처음부터 학습은 v1, v2에서 첫 단에 멈춤 |
| 학습에 넣기 전에 민감도(마찰, 지연, 전압, 불감대)를 먼저 잰다 | 같은 서보 계열(SpiderPi)에서 사전 + 잔차 정책이 실물의 높은 마찰에서 제자리 발 구르기로 끝난 선례 |
| 평가는 512대 × 시드 3개로 고정한다 | 128대 × 시드 1개의 표준오차(±0.04)가 판단하려는 차이와 같은 크기였음 |
| 주행 거리는 "명령 속도 × 배율" 대신 디딘 발의 기구학으로 구한다. 스캔은 통째로 버리지 않고 빔마다 거른다 | 정책의 추종 오차와 미끄러짐이 주행 거리에 들어가지 않음. 2° 기울기에서도 4.9 m 앞 빔이 바닥에 닿음 |
| 실물 서보 식별(받침대 위)은 이 승인에 포함하지 않는다 | 로봇을 움직이는 일은 따로 승인받음 |


### 16. 센서 계층: 공식 토픽을 표준 메시지로 바꾸는 얇은 층을 둔다 (2026-11-16)

사용자 지시(11/16): 쓸 수 있는 센서를 모두 정리하고, 실제 사양을 확인하고, 실기기에 적용할 수 있는 코드와 실측·보정 준비까지 마칠 것. ROS 2 구조를 따르고, 하드코딩하지 않고, 모듈을 갈아 끼울 수 있게 하고, 복잡하게 짜지 않을 것. 센서 목록과 사양, 절차는 [design/sensors.md](design/sensors.md)에 있습니다.

| 정한 것 | 이유 |
| --- | --- |
| 공식 스택은 그대로 두고, 그 토픽을 표준 메시지로 바꾸는 `rsp_sensors`를 둔다 | 젯슨을 고치지 않는다는 원칙. 공식 드라이버를 다시 쓰면 같은 시리얼 포트를 두고 다툼 |
| 우리 노드의 토픽은 전부 상대 이름이고 `/rsp` 아래에 둔다. 공식 이름은 `rsp_bringup/config/interfaces_robot.yaml`에만 적는다 | 공식 `/imu`, `/scan`, `/joint_states`와 이름이 겹치지 않음. 드라이버나 시뮬을 바꿀 때 파일 하나만 바꿈 |
| IMU는 `imu_adapter`가 한 번만 base_link로 바꾼다. 소비 노드는 장착 방향을 모른다 | 노드 넷이 각자 `imu_yaw_rad`를 들고 있었음. 회전은 URDF(TF)에서 읽음 |
| 관절 한계는 URDF, 서보 표(ID, 방향, 영점)는 `servos.yaml`, 노드 파라미터는 `robot.yaml`에서 읽는다 | 코드에 있던 관절 한계가 URDF와 달랐음(뒤쪽 tibia 1.35와 1.375) |
| 공식 관절 상태는 명령값으로 다룬다. 정책의 관절 입력은 자기 마지막 목표(`joint_source: command`)를 쓴다 | 공식 스택에는 서보를 읽는 노드가 없음(`servo_controller`가 보낸 값을 그대로 보고). 되읽기 서비스는 한 번에 서보 하나씩이고 일부 항목은 드라이버를 죽임 |
| 계산은 ROS 없는 `core.py`, 노드는 메시지만 옮긴다 | 기존 패키지와 같은 배치. 계산을 로봇 없이 시험할 수 있음 |
| 로봇 없이 전체를 띄우는 대역 노드(`rsp_sim_io fake_robot`)와 `tools/check_stack.sh`를 둔다 | 첫 실행에서 IMU QoS 불일치, DDS 참가자 한도 초과를 잡음. 단위 시험으로는 안 보이는 문제 |
| 실측과 보정 도구는 듣기만 한다. 로봇을 움직여야 하는 항목은 절차에 따로 표시한다 | 로봇을 움직이는 일은 따로 승인받음 |

하지 않은 것: 서보를 직접 읽는 드라이버(공식 드라이버와 포트를 나눠 쓸 수 없음), IMU 6자세 보정(로봇을 손으로 여섯 방향으로 놓아야 함), 마이크 어댑터(공식 토픽이 이미 표준 메시지).
